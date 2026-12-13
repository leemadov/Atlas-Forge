"""One isolated process per run. Protocol is newline-delimited JSON."""

import sys, json, statistics, runpy, hashlib, os
from time import perf_counter as clock, sleep
from pathlib import Path
from graph import analyze, order, weight_mode
from storage import check_inputs
from telemetry import Sensors, cpu_name, on_wine

if on_wine():
    # Wine 10 does not implement the NUMA affinity API used by Intel OpenMP.
    import os

    os.environ.setdefault("KMP_AFFINITY", "disabled")
from model import torch, Attention, AtlasModel, F, MoE
from forge_data import Batches
import training, math


def send(**msg):
    print(json.dumps(msg, allow_nan=False), flush=True)


def custom(path, width):
    return runpy.run_path(path)["build"](width)


class Recorder:
    def __init__(self, model, cuda):
        self.events = []
        self.cuda = cuda
        self.handles = []
        for i, blocks in model.blocks.items():
            for block in blocks:
                for m in block.modules():
                    if isinstance(m, (Attention, MoE)):
                        m.capture = True
                self.handles.extend(
                    [
                        block.register_forward_pre_hook(self.start),
                        block.register_forward_hook(self.finish(int(i))),
                    ]
                )

    def mark(self):
        if not self.cuda:
            return clock()
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def start(self, m, args):
        self.begin = self.mark()

    def finish(self, i):
        def hook(m, args, y):
            end = self.mark()
            sample = y.detach().flatten()[:4096].float()
            entry = dict(id=i, shape=list(y.shape), bytes=y.numel() * y.element_size())
            for mod in m.modules():
                if isinstance(mod, Attention):
                    entry["heat"] = mod.weights
                    entry["head"] = mod.head
                    entry["entropy"] = mod.entropy
                if isinstance(mod, MoE):
                    entry["routes"] = mod.routes
            if self.cuda:
                entry["allocated"] = torch.cuda.memory_allocated()
            if y.requires_grad:

                def gradient(grad):
                    entry["grad"] = grad.detach().float().norm()

                y.register_hook(gradient)
            self.events.append((self.begin, end, sample, entry))

        return hook

    def collect(self):
        import numpy as np

        result = []
        for start, end, a, event in self.events:
            values = a.cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite activation at node {event['id']}")
            event["neurons"] = values[:128].tolist()
            hist, edges = np.histogram(values, bins=32)
            event.update(
                ms=start.elapsed_time(end) if self.cuda else (end - start) * 1000,
                hist=hist.tolist(),
                bounds=[float(edges[0]), float(edges[-1])],
                mean=float(values.mean()),
                std=float(values.std()),
            )
            for k in ("heat", "grad", "entropy", "routes"):
                if k in event:
                    event[k] = event[k].tolist()
            if not math.isfinite(event.get("grad", 0)):
                raise ValueError(f"Non-finite gradient at node {event['id']}")
            result.append(event)
        self.events.clear()
        return result


def pace_gpu(start, duty):
    """Include actual scheduler delay in reported step duration."""
    elapsed = clock() - start
    if duty < 100:
        sleep(elapsed * (100 - duty) / duty)
        elapsed = clock() - start
    return elapsed


def execute(
    g,
    mode="Inference",
    batch=2,
    seq=32,
    steps=10,
    warm=3,
    device="CPU",
    precision="FP32",
    benchmark=False,
    profile=False,
    weights="",
    output="",
    dataset="synthetic",
    lr=None,
    schedule=None,
    horizon=100,
    clip=0.0,
    seed=42,
    resume="",
    checkpoint="",
    interval=10,
    prompt="",
    temperature=0.0,
    top_k=10,
    tokenizer="",
    capture_head=0,
    profile_path="",
    validation_batches=1,
    expected_dataset="",
    expected_weights="",
    emit=send,
    cpu_threads=2,
    gpu_memory=100,
    gpu_duty=100,
    optimizer="AdamW",
    ablate=None,
    microbatch=0,
    lora_rank=0,
    recompute=False,
    sdpa=False,
    patience=0,
):
    from schedules import default_lr, default_schedule

    if schedule is None:
        schedule = default_schedule(optimizer)

    if lr is None:
        lr = default_lr(optimizer)
    check_inputs(g, weights)
    if not (
        all(type(x) is int for x in (cpu_threads, gpu_memory, gpu_duty))
        and 1 <= cpu_threads <= 128
        and 1 <= gpu_memory <= 100
        and 1 <= gpu_duty <= 100
        and 1 <= steps <= 100000
        and 0 <= warm <= 1000
        and 1 <= batch <= 512
        and 1 <= seq <= 4096
        and 0 < lr <= 1
        and 0 <= clip <= 1000
        and 1 <= interval
        and 1 <= horizon
        and 0 <= temperature <= 10
        and 1 <= top_k <= 1000
        and 1 <= validation_batches <= 100
    ):
        raise ValueError("Invalid run settings")
    if resume and weights:
        raise ValueError("Detach initial weights before resuming")
    if (checkpoint or resume) and mode != "Training":
        raise ValueError("Checkpoints require Training")
    if checkpoint and (
        Path(checkpoint).resolve()
        in [Path(x).resolve() for x in (dataset, weights, output, tokenizer) if x]
    ):
        raise ValueError("Choose a separate checkpoint file")
    if profile_path and any(
        p and Path(p).resolve() == Path(profile_path).resolve()
        for p in (weights, dataset, tokenizer, output, checkpoint, resume)
    ):
        raise ValueError("Choose a separate profiler path")
    if precision == "FP16" and device != "CUDA":
        raise ValueError("FP16 requires CUDA")
    if mode == "Training" and precision == "FP16":
        raise ValueError("Use FP32 or BF16 for training")

    if profile and on_wine():
        raise ValueError("PyTorch operator profiling requires native Windows or Linux")
    g = {**g, "nodes": order(g)}
    a = analyze(g, batch, seq)
    if a["train"] > 1.5e9 or sum(n["repeat"] for n in g["nodes"]) > 512:
        raise ValueError(
            "Prototype execution limit exceeded. Reduce widths, repeats or batch size."
        )
    cuda = device == "CUDA"
    if cuda and not torch.cuda.is_available():
        raise ValueError(
            "CUDA unavailable. Check NVIDIA driver and CUDA PyTorch build."
        )
    if (
        cuda
        and torch.cuda.get_device_capability()[0] == 12
        and "sm_120" not in torch.cuda.get_arch_list()
    ):
        raise ValueError(
            "Install a Blackwell-capable PyTorch wheel with sm_120 support (CUDA 12.8 or newer)."
        )
    if precision == "BF16" and cuda and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 unavailable")
    torch.set_num_threads(cpu_threads)
    if cuda:
        torch.cuda.set_per_process_memory_fraction(gpu_memory / 100)
    else:
        gpu_duty = gpu_memory = None
    paced = cuda and gpu_duty < 100
    torch.manual_seed(seed)
    dev = device.lower()
    dtype = {"FP32": torch.float32, "BF16": torch.bfloat16, "FP16": torch.float16}[
        precision
    ]
    train = mode == "Training"
    if not all(
        type(v) == int and 0 <= v <= limit
        for v, limit in [(microbatch, 512), (lora_rank, 128), (patience, 1000)]
    ):
        raise ValueError("Invalid training controls")
    if not train:
        microbatch = lora_rank = patience = 0
        recompute = False
    if microbatch > batch:
        raise ValueError("Microbatch exceeds batch size")
    if recompute and a["unknown"]:
        raise ValueError("Recomputation requires built-in layers")
    sdpa = bool(sdpa and benchmark)
    gen = mode == "Generate"
    root = g["nodes"][0]
    vocab = root["config"].get("vocab")
    out = a["rows"][g["nodes"][-1]["id"]]["width"]
    if gen and (not vocab or out != vocab):
        raise ValueError("Generation needs embedding and matching vocabulary output")
    if any(n["config"].get("experts", 1) > 128 for n in g["nodes"]):
        raise ValueError("Prototype supports up to 128 experts per MoE")
    model = AtlasModel(g, custom)
    fingerprint = f"seed {seed}"
    if weights:
        with open(weights, "rb") as file:
            fingerprint = hashlib.file_digest(file, "sha256").hexdigest()
        if weights.lower().endswith(".safetensors"):
            from safetensors.torch import load_file

            state = load_file(weights)
        else:
            state = torch.load(weights, map_location="cpu", weights_only=True)
        from formats import load_state

        model.load_state_dict(load_state(state, g), strict=True)
    model.to(device=dev, dtype=dtype).train(train)
    packed = 0
    if (
        cuda
        and not train
        and os.getenv("ATLAS_PACKED_CUDA") == "1"
        and any(getattr(m, "ternary", False) for m in model.modules())
    ):
        if output:
            raise ValueError("Packed inference cannot overwrite master weights")
        from packed_cuda import enable

        packed = enable(model)
    for m in model.modules():
        if isinstance(m, Attention):
            m.capture_head = capture_head

    if lora_rank:
        training.adapters(model, lora_rank)
    model.recompute = recompute
    for m in model.modules():
        if isinstance(m, Attention):
            m.sdpa = sdpa
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if ablate is not None:
        if mode != "Inference" or not benchmark:
            raise ValueError("Ablation requires inference benchmark")
        node_id, head = ablate
        blocks = model.blocks[str(node_id)]
        if head is None:

            def bypass(module, args, out):
                if args[0].shape != out.shape:
                    raise ValueError("Layer must preserve shape")
                return args[0]

            for block in blocks:
                block.register_forward_hook(bypass)
        else:

            def mask(module, args):
                t = args[0].clone()
                t[..., head * size : (head + 1) * size] = 0
                return (t,)

            attentions = [m for m in blocks.modules() if isinstance(m, Attention)]
            if not attentions or not 0 <= head < attentions[0].heads:
                raise ValueError("Select an attention node and valid zero-based head")
            size = attentions[0].size
            for attention in attentions:
                attention.output.register_forward_pre_hook(mask)
    opts = training.optimizers(model, optimizer, lr) if train else []
    data = Batches(
        dataset, batch, seq, vocab, out, dev, dtype, validation_batches, tokenizer
    )
    if expected_dataset and data.key != expected_dataset:
        raise ValueError("Dataset fingerprint differs from manifest")
    if expected_weights and fingerprint != expected_weights:
        raise ValueError("Weights differ from manifest")
    x, y = data.get(0)
    if prompt and gen:
        from formats import encode

        ids = encode(prompt, tokenizer)[-seq:]
        if not ids or max(ids) >= vocab:
            raise ValueError("Prompt exceeds vocabulary or is empty")
        x = torch.tensor(ids, device=dev).unsqueeze(0).repeat(batch, 1)
    signature = dict(
        graph=training.architecture(g),
        dataset=data.key,
        precision=precision,
        device=device,
        lr=lr,
        clip=clip,
        schedule=schedule,
        horizon=horizon,
        batch=batch,
        seq=seq,
        seed=seed,
        validation_batches=validation_batches,
    )
    if train and optimizer != "AdamW":
        signature["optimizer"] = optimizer
    options = dict(
        lora_rank=lora_rank,
        microbatch=microbatch,
        recompute=recompute,
        sdpa=sdpa,
        patience=patience,
    )
    signature.update({k: v for k, v in options.items() if v})
    offset = 0
    probabilities = []

    def evaluate():
        model.eval()
        with torch.no_grad():
            total = correct = 0
            for j in range(validation_batches):
                tx, ty = data.get(-1 - j)
                if paced:
                    sync()
                    validation_start = clock()
                logits = model(tx)
                total += loss(logits, ty).item()
                correct += (logits.argmax(-1) == ty).float().mean().item()
                if paced:
                    sync()
                    pace_gpu(validation_start, gpu_duty)
                if recorder:
                    recorder.events.clear()
        model.train(train)
        avg = total / validation_batches
        if not math.isfinite(avg):
            raise ValueError("Non-finite validation loss")
        return dict(
            loss=avg,
            accuracy=correct / validation_batches,
            perplexity=math.exp(avg) if vocab and avg < 700 else None,
        )

    def sync():
        if cuda:
            torch.cuda.synchronize()

    def loss(z, t):
        return F.cross_entropy(z.flatten(0, 1).float(), t.flatten())

    def step(inp, update):
        with torch.set_grad_enabled(update):
            if update:
                model.zero_grad(set_to_none=True)
                l = 0
                for chunk, target in zip(
                    inp.split(microbatch or batch), y.split(microbatch or batch)
                ):
                    part = loss(model(chunk), target) * (len(chunk) / len(inp))
                    if not torch.isfinite(part.detach()):
                        raise ValueError("Non-finite training loss")
                    part.backward()
                    l = l + part.detach()
            else:
                z = model(inp)
                l = None
            if update:
                if clip:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), clip, error_if_nonfinite=True
                    )
                for opt in opts:
                    opt.step()
            if gen:
                values, indices = z[:, -1].float().topk(min(top_k, out), dim=-1)
                if temperature:
                    which = torch.multinomial((values / temperature).softmax(-1), 1)
                    token = indices.gather(1, which)
                else:
                    token = indices[:, :1]
                if prompt:
                    probabilities.append(
                        [
                            indices[0, :5].tolist(),
                            z[0, -1].float().softmax(-1)[indices[0, :5]].tolist(),
                        ]
                    )
                return token, l
            return None, l

    # Exercise the actual training path, then restore the starting state.
    if train and warm:
        initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for _ in range(warm):
        if paced:
            sync()
            warm_start = clock()
        step(x, train)
        if paced:
            sync()
            pace_gpu(warm_start, gpu_duty)
    if train and warm:
        model.load_state_dict(initial)
        model.zero_grad(set_to_none=True)
        for opt in opts:
            opt.state.clear()
        del initial
    sync()
    probabilities.clear()
    if resume:
        offset = training.restore(resume, model, opts, signature, cuda)
        with open(resume, "rb") as fp:
            fingerprint = hashlib.file_digest(fp, "sha256").hexdigest()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    sensors = Sensors() if cuda else None

    def power():
        if not cuda:
            return None
        info = sensors.sample()
        uid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
        if uid and str(uid).lower().removeprefix("gpu-") == str(
            info.get("UUID")
        ).lower().removeprefix("gpu-"):
            return info.get("Power")

    recorder = None if benchmark else Recorder(model, cuda)
    if (
        recorder
        and microbatch
        and ((batch + microbatch - 1) // microbatch)
        * sum(n["repeat"] for n in g["nodes"])
        > 128
    ):
        raise ValueError("Reduce microbatch count or use benchmarks")
    if recorder and (
        len(g["nodes"]) > 128 or sum(n["repeat"] for n in g["nodes"]) > 128
    ):
        raise ValueError("Trace limited to 128 layer calls per step")
    hardware = torch.cuda.get_device_name(0) if cuda else cpu_name()
    emit(status=hardware)
    times = []
    losses = []
    tokens = []
    validation = []
    watts = []
    duration = 0
    operations = (
        None if lora_rank or recompute or a["unknown"] or (gen and prompt) else a["ops"]
    )
    if profile:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if cuda:
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        profiler = torch.profiler.profile(
            activities=activities, profile_memory=True, with_flops=True
        )
        profiler.start()
    rates = []
    metrics = {}
    best = float("inf")
    stale = 0
    if profile_path and profile:
        emit(status="Recording profiler timeline")
    for i in range(steps):
        if train:
            rates.append(training.rate(lr, schedule, offset + i, horizon))
            training.set_rate(opts, rates[-1])
        if (offset + i) and not gen and data.count > 1:
            x, y = data.get(offset + i)
        if cuda and (w := power()) is not None:
            watts.append(w)
        sync()
        start = clock()
        token, l = step(x, train)
        sync()
        elapsed = pace_gpu(start, gpu_duty) if paced else clock() - start
        times.append(elapsed)
        duration += elapsed
        if profile and i == min(steps, 3) - 1:
            profiler.stop()
            if profile_path:
                profiler.export_chrome_trace(profile_path)
            emit(
                profile=profiler.key_averages().table(
                    sort_by="self_cpu_time_total", row_limit=15
                )
            )
        if train:
            losses.append(l.item())
            if not math.isfinite(losses[-1]):
                raise ValueError(f"Non-finite loss at step {i + 1}")
            if i == 0 or (i + 1) % 10 == 0 or i == steps - 1:
                with torch.no_grad():
                    model.eval()
                    if recorder:
                        events = recorder.collect()
                    metrics = evaluate()
                    validation.append([i + 1, metrics["loss"]])
                    stale = 0 if metrics["loss"] < best else stale + 1
                    best = min(best, metrics["loss"])
                    if recorder:
                        recorder.events.clear()
                    model.train()
            elif recorder:
                events = recorder.collect()
        elif recorder:
            events = recorder.collect()
        stopping = bool(patience and stale >= patience)
        if stopping:
            steps = i + 1
        if checkpoint and ((i + 1) % interval == 0 or i + 1 == steps):
            training.checkpoint(
                checkpoint, model, opts, signature, offset + i + 1, cuda
            )
        if gen:
            tokens.append(token[0].item())
            x = torch.cat([x, token], dim=1)[:, -seq:]
        if recorder or i % 10 == 0 or i == steps - 1:
            emit(
                step=i + 1,
                elapsed=duration,
                ops=operations,
                events=events if recorder else [],
                loss=losses[-1] if train else None,
                token=tokens[-1] if gen else None,
                speed=batch * (i + 1) * (1 if gen else seq) / duration,
            )
        if stopping:
            break
    if not train and not gen:
        metrics = evaluate()
    if output:
        if lora_rank:
            training.merge_adapters(model)
        import tempfile
        from safetensors.torch import save_file

        with tempfile.NamedTemporaryFile(dir=Path(output).parent, delete=False) as tmp:
            pass
        try:
            save_file(
                {
                    k: v.detach().contiguous().cpu()
                    for k, v in model.state_dict().items()
                },
                tmp.name,
                metadata={"weight_mode": weight_mode(g) + "-master"},
            )
            os.replace(tmp.name, output)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    duration = sum(times)
    rate = operations * steps / duration if operations is not None else None
    result = dict(
        name=g["name"],
        **options,
        trainable=trainable,
        early_stopped=stopping,
        graph_hash=signature["graph"],
        optimizer=optimizer if train else None,
        seed=seed,
        lr=lr,
        schedule=schedule,
        horizon=horizon,
        clip=clip,
        start_step=offset,
        rates=rates,
        evaluation=metrics,
        probabilities=probabilities,
        validation_batches=validation_batches,
        temperature=temperature,
        top_k=top_k,
        trace_enabled=not benchmark,
        mode=mode,
        hardware=hardware,
        cpu_threads=cpu_threads,
        gpu_duty=gpu_duty,
        gpu_memory=gpu_memory,
        packed_projections=packed,
        device=device,
        precision=precision,
        torch=str(torch.__version__),
        batch=batch,
        seq=seq,
        steps=steps,
        warm=warm,
        dataset=data.key,
        weight_mode=weight_mode(g)
        + (" · mixed" if any("quant" in n for n in g["nodes"]) else ""),
        weights=fingerprint,
        seconds=duration,
        ms=1000 * statistics.median(times),
        times=times,
        ttft=times[0] * 1000 if gen else None,
        tokens=tokens,
        tps=batch * steps * (1 if gen else seq) / duration,
        samples=batch * steps / duration,
        rate=rate,
        losses=losses,
        validation=validation,
        vram=torch.cuda.memory_allocated() if cuda else None,
        peak=torch.cuda.max_memory_allocated() if cuda else None,
        efficiency=rate / statistics.mean(watts)
        if not paced and rate and duration >= 1 and len(watts) > 1 and min(watts) > 0
        else None,
    )
    emit(result=result)
    return result


if __name__ == "__main__":
    try:
        job = json.loads(sys.stdin.readline())
        if "operation" in job:
            from experiments import run_task

            send(report=run_task(job.pop("operation"), job, job.pop("options"), send))
        else:
            execute(**job)
    except Exception as e:
        send(error=f"{type(e).__name__} · {e}")
        sys.exit(1)
