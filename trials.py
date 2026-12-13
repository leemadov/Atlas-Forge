"""Sequential, isolated local trials from trusted operator manifests."""

import json, subprocess, sys, time, os
from pathlib import Path
from storage import atomic_save


def queue(path, read_job):
    config = json.loads(Path(path).read_text(encoding="utf8"))
    files = config["jobs"]
    if not isinstance(files, list) or not 1 <= len(files) <= 128:
        raise ValueError("Provide 1 to 128 job paths")
    folder = Path(path).with_suffix(".runs")
    folder.mkdir(exist_ok=False)
    reports = []
    deadline = time.monotonic() + float(config.get("seconds", 86400))
    for i, file in enumerate(files):
        if time.monotonic() >= deadline:
            break
        target = folder / f"{i:03}.json"
        job = read_job(file)
        if any(
            job.get(k) for k in ("operation", "output", "checkpoint", "profile_path")
        ):
            raise ValueError("Queue accepts run manifests without output paths")
        print(f"Trial {i + 1}/{len(files)} · {file}", file=sys.stderr, flush=True)
        record = dict(file=file)
        try:
            proc = subprocess.run(
                [sys.executable, "-B", str(Path(__file__).with_name("worker.py"))],
                input=json.dumps(dict(job, benchmark=True)) + "\n",
                text=True,
                capture_output=True,
                timeout=max(0.01, deadline - time.monotonic()),
                env={**os.environ, "ATLAS_RESTRICTED": "1"},
            )
            msg = json.loads(proc.stdout.splitlines()[-1])
            r = msg["result"]
            record.update(
                loss=r["evaluation"].get("loss"), peak=r["peak"], tokens_s=r["tps"]
            )
            atomic_save(target, json.dumps(dict(job=job, result=r), indent=2))
        except subprocess.TimeoutExpired:
            record.update(error="Time budget exhausted")
        except (ValueError, KeyError, IndexError):
            record.update(error=proc.stdout[-500:] or proc.stderr[-500:])
        reports.append(record)
        eligible = [
            x
            for x in reports
            if x.get("loss") is not None
            and (
                "vram_mib" not in config
                or (x["peak"] is not None and x["peak"] <= config["vram_mib"] * 2**20)
            )
        ]
        summary = dict(
            trials=reports, best=min(eligible, key=lambda x: x["loss"], default=None)
        )
        atomic_save(folder / "summary.json", json.dumps(summary, indent=2))
    if not reports:
        raise ValueError("No trials within budget")
    return summary
