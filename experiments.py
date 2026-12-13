"""Reproducible, bounded experiments. Entry points are shared by desktop and CLI."""

from copy import deepcopy
from pathlib import Path
import json
from graph import analyze, order, weight_mode, QUANT
from storage import atomic_save


def compare(left, right, batch, seq):
    a, b = (analyze(g, batch, seq) for g in (left, right))

    def layers(g):
        return {
            n["id"]: {k: v for k, v in n.items() if k not in ("x", "y")}
            for n in g["nodes"]
        }

    x, y = layers(left), layers(right)
    return dict(
        models=[left["name"], right["name"]],
        formats=[weight_mode(left), weight_mode(right)],
        delta={k: b[k] - a[k] for k in ("params", "active", "train", "infer", "ops")}
        if not (a["unknown"] or b["unknown"])
        else {},
        changes=[
            dict(id=i, before=x.get(i), after=y.get(i))
            for i in sorted(x.keys() | y.keys())
            if x.get(i) != y.get(i)
        ],
    )


def diagnose(events):
    if not events:
        return []
    grouped = {}
    for e in events:
        k = str(e["id"])
        r = grouped.setdefault(
            k, dict(calls=0, ms=0, output_bytes=0, gradients=[], warnings=[])
        )
        r["calls"] += 1
        r["ms"] += e["ms"]
        r["output_bytes"] += e["bytes"]
        if "grad" in e:
            r["gradients"].append(e["grad"])
        if "routes" in e and min(e["routes"]) == 0:
            r["warnings"] = ["Unused experts in sampled batch"]
    total = sum(v["ms"] for v in grouped.values())
    for r in grouped.values():
        r["time_share"] = r["ms"] / max(total, 1e-12)
        gs = r.pop("gradients")
        if gs:
            r["gradient_range"] = [min(gs), max(gs)]
            if max(gs) > 1000:
                r["warnings"].append("Large output gradient (>1000)")
            if max(gs) < 1e-8:
                r["warnings"].append("Small output gradient (<1e-8)")
    return sorted(
        [dict(node=k, **v) for k, v in grouped.items()], key=lambda v: -v["ms"]
    )


def candidates(job, kind):
    from schedules import default_lr

    for option in {
        "Optimize": [0.25, 1, 4],
        "Formats": QUANT,
        "Research": ["base", "MQA", "Local", "Shared"],
    }[kind]:
        trial = deepcopy(job)
        g = trial["g"]
        if kind == "Optimize":
            trial["lr"] = min(
                1, job.get("lr", default_lr(job.get("optimizer"))) * option
            )
            trial["mode"] = "Training"
            name = f"lr {trial['lr']:.6g}"
        elif kind == "Formats":
            name = option
            for n in g["nodes"]:
                n.pop("quant", None)
            g.update(quant=option, ternary=option == "Ternary")
        else:
            name = option
            if option != "base":
                if trial.get("weights"):
                    continue
                for n in g["nodes"]:
                    if (
                        option == "MQA"
                        and "kv" in n["config"]
                        and n["config"]["kv"] != 1
                    ):
                        n["config"]["kv"] = 1
                        break
                    if option == "Local" and n["kind"] == "Attention":
                        n.update(
                            kind="Local attention",
                            config=dict(heads=n["config"]["heads"], window=8),
                        )
                        break
                    if (
                        option == "Shared"
                        and n["kind"] == "Transformer"
                        and not n["share"]
                    ):
                        n.update(share=True, repeat=max(2, n["repeat"]))
                        break
                else:
                    continue
        yield name, trial


def predict(job, budget):
    from worker import execute
    from telemetry import Sensors

    g = job["g"]
    b = job["batch"]
    s = job["seq"]
    key = "train" if job["mode"] == "Training" else "infer"
    if analyze(g, b, s)["unknown"]:
        raise ValueError("Custom layer costs unavailable")

    def limit(maximum, fn):
        low, high = 0, maximum
        while low < high:
            mid = (low + high + 1) // 2
            try:
                fits = fn(mid) <= budget
            except ValueError:
                fits = False
            if fits:
                low = mid
            else:
                high = mid - 1
        return low

    result = dict(
        estimated_bytes=analyze(g, b, s)[key],
        budget_bytes=budget,
        batch_limit=limit(512, lambda i: analyze(g, i, s)[key]),
        sequence_limit=limit(4096, lambda i: analyze(g, b, i)[key]),
    )
    if result["estimated_bytes"] <= min(budget, 1.5e9):
        pilot = execute(
            **{**job, "steps": 3, "warm": 1, "benchmark": True}, emit=lambda **m: None
        )
        seconds = pilot["ms"] * job["steps"] / 1000
        result.update(
            pilot_ms=pilot["ms"], estimated_seconds=seconds, hardware=pilot["hardware"]
        )
        if pilot["efficiency"]:
            result["estimated_Wh"] = (
                seconds * pilot["rate"] / pilot["efficiency"] / 3600
            )
    return result


def run_task(op, job, options, emit):
    from worker import execute
    from formats import decode, train_tokenizer, convert

    if options.get("target") and any(
        Path(p).resolve() == Path(options["target"]).resolve()
        for p in (job.get("weights"), job.get("tokenizer"), job.get("dataset"))
        if p
    ):
        raise ValueError("Use a new path for the output")
    if op == "Ablate":
        base = dict(job, mode="Inference", benchmark=True, steps=1, warm=0)
        reports = []
        for mask in (None, [options["node"], options.get("head")]):
            r = execute(**base, ablate=mask, emit=lambda **m: None)
            reports.append(r["evaluation"])
        return dict(
            node=options["node"],
            head=options.get("head"),
            baseline=reports[0],
            ablated=reports[1],
            loss_change=reports[1]["loss"] - reports[0]["loss"],
        )
    if op == "Batch search":
        import torch

        low, high = 0, 512
        probes = []
        while low < high:
            mid = (low + high + 1) // 2
            emit(progress=f"Testing batch {mid}")
            try:
                costs = analyze(job["g"], mid, job["seq"])
                if (
                    costs["train"] > 1.5e9
                    or costs["train" if job["mode"] == "Training" else "infer"]
                    > options["budget"]
                ):
                    high = mid - 1
                    continue
                r = execute(
                    **dict(
                        job, benchmark=True, batch=mid, steps=2, warm=1, microbatch=0
                    ),
                    emit=lambda **m: None,
                )
                probes.append(dict(batch=mid, peak=r["peak"], tokens_s=r["tps"]))
                if r["peak"] is None or r["peak"] <= options["budget"]:
                    low = mid
                else:
                    high = mid - 1
            except torch.cuda.OutOfMemoryError:
                high = mid - 1
        return dict(largest_passing_batch=low, probes=probes)
    if op in ("Optimize", "Formats", "Research"):
        rows = []
        for name, trial in candidates(job, op):
            emit(progress=name)
            result = execute(**{**trial, "benchmark": True}, emit=lambda **m: None)
            emit(trial=result, architecture=trial["g"])
            rows.append(
                dict(
                    option=name,
                    validation=result["evaluation"].get("loss"),
                    accuracy=result["evaluation"].get("accuracy"),
                    ms=result["ms"],
                    memory=result["peak"],
                    tokens_s=result["tps"],
                )
            )
        return sorted(
            rows,
            key=lambda x: x["validation"] if x["validation"] is not None else x["ms"],
        )
    if op == "Playground":
        second = options.pop("second", "")
        job.update(mode="Generate", benchmark=True, batch=1, **options)

        def generate(config):
            result = execute(**config, emit=lambda **m: None)
            return dict(
                text=decode(result["tokens"], job.get("tokenizer", "")),
                tokens=result["tokens"],
                top_probabilities=result["probabilities"],
                tokens_s=result["tps"],
            )

        primary = generate(job)
        if second:
            primary["comparison"] = generate(dict(job, weights=second))
        return primary
    if op == "Predict":
        return predict(job, options["budget"])
    if op == "Calibrate":
        from calibration import calibrate

        return calibrate(job, **options)
    if op == "Convert":
        return convert(
            job["g"],
            job.get("weights", ""),
            options["target"],
            job["seq"],
            job["batch"],
            job.get("tokenizer", ""),
            job["seed"],
        )
    if op == "Tokenizer":
        return dict(vocab=train_tokenizer(job["dataset"], **options))
    if op == "Explore":
        from forge_data import Batches

        g = job["g"]
        nodes = order(g)
        import torch

        a = analyze(g, job["batch"], job["seq"])
        data = Batches(
            job["dataset"],
            job["batch"],
            job["seq"],
            nodes[0]["config"].get("vocab"),
            a["rows"][nodes[-1]["id"]]["width"],
            "cpu",
            torch.float32,
            job["validation_batches"],
            job.get("tokenizer", ""),
        )
        x, y = data.get(0)
        return dict(
            dataset=data.key,
            training_batches=data.count,
            validation_batches=job["validation_batches"],
            shape=list(x.shape),
            inputs=x.flatten()[:128].tolist(),
            targets=y.flatten()[:128].tolist(),
        )
    if op == "Filter":
        src = Path(job["dataset"])
        if src.suffix.lower() != ".txt" or src.stat().st_size > 64 * 1024**2:
            raise ValueError("Choose a UTF-8 text dataset up to 64 MiB")
        if src.resolve() == Path(options["target"]).resolve():
            raise ValueError("Choose another output file")
        lines = [
            l
            for l in src.read_text(encoding="utf8").splitlines()
            if options["filter"] in l
        ]
        if not lines:
            raise ValueError("No matching rows")
        atomic_save(options["target"], "\n".join(lines) + "\n")
        return {"lines": len(lines)}
    raise ValueError("Unknown operation")


def roofline(path):
    """Use externally measured traffic and FLOPs, with explicit device and format."""
    import math

    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if not record.get("device") or not record.get("precision"):
        raise ValueError("Provide device and precision")

    def positive(source, k):
        x = float(source[k])
        if not math.isfinite(x) or x <= 0:
            raise ValueError(f"{k} must be finite and positive")
        return x

    peak = positive(record, "peak_flops")
    bandwidth = positive(record, "bandwidth_bytes_s")
    rows = []
    for kernel in record["kernels"]:
        work = positive(kernel, "operations")
        intensity = work / positive(kernel, "dram_bytes")
        ceiling = min(peak, bandwidth * intensity)
        rows.append(
            dict(
                kernel=kernel["name"],
                flops_per_byte=intensity,
                achieved_flops=work / positive(kernel, "seconds"),
                roof_flops=ceiling,
                limiting_roof="memory" if ceiling < peak else "compute",
            )
        )
    if not rows:
        raise ValueError("No kernel measurements")
    return dict(
        device=record["device"],
        precision=record["precision"],
        ridge_flops_per_byte=peak / bandwidth,
        kernels=rows,
    )
