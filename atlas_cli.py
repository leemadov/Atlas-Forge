"""Headless Atlas Forge driver. Paths in a job refer to the current working directory."""

from pathlib import Path
import argparse, json, os, sys, subprocess, re, getpass, datetime
from graph import analyze, preset, hf, order
from storage import atomic_save


def read_job(path):
    job = json.loads(Path(path).read_text(encoding="utf-8"))
    if "nodes" in job:
        job = {"g": job}
    if "model_type" in job:
        job = {"g": hf(job)}
    if "g" not in job:
        job["g"] = preset(job.pop("preset", 0))
    job["g"]["nodes"] = order(job["g"])
    if analyze(job["g"])["unknown"]:
        raise ValueError("CLI jobs require built-in layers")
    return job


def run(job, trace=False):
    from worker import execute
    from experiments import run_task

    options = dict(job)
    messages = []

    def record(**m):
        if trace and m.get("events"):
            messages.extend(
                dict(e, step=m["step"], token=m["token"], loss=m["loss"])
                for e in m["events"]
            )
            del messages[:-2048]

    op = options.pop("operation", None)
    if op:
        return run_task(op, options, options.pop("options", {}), record)
    options["benchmark"] = not trace
    result = execute(**options, emit=record)
    return dict(result=result, g=job["g"], events=messages)


def share(folder, name, report):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", name):
        raise ValueError("Invalid run name")
    path = Path(folder)
    path.mkdir(exist_ok=True, parents=True)
    metadata = dict(
        user=getpass.getuser(),
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        name=name,
    )
    # Exclusive creation prevents accidentally replacing another user's run.
    with (path / (name + ".json")).open("x", encoding="utf-8") as file:
        json.dump(dict(metadata=metadata, report=report), file, allow_nan=False)
    with (path / "activity.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(metadata) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "template",
            "queue",
            "inspect",
            "run",
            "trace",
            "compare",
            "version",
            "slurm",
            "ssh",
            "plugin",
        ],
    )
    parser.add_argument("file")
    parser.add_argument("--other")
    parser.add_argument("--output")
    parser.add_argument("--workspace")
    parser.add_argument("--name")
    parser.add_argument("--host")
    parser.add_argument("--extension")
    args = parser.parse_args()
    if args.command == "template":
        data = dict(
            g=preset(),
            batch=2,
            seq=32,
            steps=10,
            mode="Training",
            dataset="sample",
            device="CPU",
            precision="FP32",
            lr=0.001,
        )
    elif args.command == "queue":
        from trials import queue

        data = queue(args.file, read_job)
    elif args.command == "ssh":
        # Explicit SSH host and existing remote job only. No implicit file upload.
        if (
            not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.@-]*", args.host or "")
            or not re.fullmatch(r"[a-zA-Z0-9_./-]+", args.file)
            or args.file.startswith("-")
        ):
            raise ValueError("Specify a trusted host and a simple remote manifest path")
        subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                args.host,
                "python3",
                "atlas_cli.py",
                "run",
                args.file,
            ],
            check=True,
        )
        return
    elif args.command == "slurm":
        if not re.fullmatch(r"[a-zA-Z0-9_./-]+", args.file) or args.file.startswith(
            "-"
        ):
            raise ValueError("Invalid manifest path")
        subprocess.run(
            ["sbatch", "--wrap", f"python3 atlas_cli.py run {args.file}"], check=True
        )
        return
    else:
        job = read_job(args.file)
        if args.command == "version":
            if Path(args.file).suffix != ".json":
                raise ValueError("Version JSON files only")
            subprocess.run(["git", "add", "--", args.file], check=True)
            subprocess.run(
                [
                    "git",
                    "commit",
                    "-m",
                    "Record Atlas Forge experiment",
                    "--",
                    args.file,
                ],
                check=True,
            )
            return
        if args.command == "plugin":
            if os.getenv("ATLAS_RESTRICTED") == "1":
                raise PermissionError("Plugins disabled")
            import runpy

            data = runpy.run_path(args.extension)["analyze_job"](job)
        elif args.command == "compare":
            from experiments import compare

            data = compare(
                job["g"],
                read_job(args.other)["g"],
                job.get("batch", 2),
                job.get("seq", 32),
            )
        elif args.command == "inspect":
            data = analyze(job["g"], job.get("batch", 2), job.get("seq", 32))
        else:
            os.environ["ATLAS_RESTRICTED"] = "1"
            data = run(job, args.command == "trace")
    if args.workspace:
        share(args.workspace, args.name or Path(args.file).stem, data)
    result = json.dumps(data, indent=2, allow_nan=False)
    if args.command == "template":
        atomic_save(args.file, result)
    elif args.output:
        atomic_save(args.output, result)
    else:
        print(result)


if __name__ == "__main__":
    main()
