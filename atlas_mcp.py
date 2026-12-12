"""Local Atlas Forge MCP server. Only the operator can grant file access."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from typing import Literal, Any
from mcp.server.fastmcp import FastMCP
from graph import analyze, preset, export
from telemetry import Sensors, cpu_name

server = FastMCP(
    "Atlas Forge",
    instructions="Local model tools. Call catalog to discover allowed inputs. Execution uses an isolated restricted worker. Rates estimate forward matrix operations.",
)
graphs = {preset(i)["name"]: preset(i) for i in range(4)}
datasets = {"synthetic": "synthetic", "sample": "sample"}
checkpoints = {"initial": ""}
lock = asyncio.Lock()


def resolve(graph, ternary=None):
    if graph not in graphs:
        raise ValueError("Unknown architecture. Call catalog.")
    g = dict(graphs[graph])
    if ternary is not None:
        g["ternary"] = ternary
    if len(g["nodes"]) > 128 or any(n["kind"] == "Custom" for n in g["nodes"]):
        raise ValueError("MCP accepts up to 128 built-in nodes only")
    return g


@server.tool()
def catalog() -> dict[str, Any]:
    """List operator-approved graph names, dataset IDs and checkpoint IDs."""
    return dict(
        graphs=list(graphs), datasets=list(datasets), checkpoints=list(checkpoints)
    )


@server.tool()
def inspect_graph(
    graph: str = "Atlas Mini",
    batch: int = 2,
    seq: int = 32,
    ternary: bool | None = None,
) -> dict[str, Any]:
    """Validate a graph and return dimensions, parameter counts and estimated forward costs."""
    if not (1 <= batch <= 512 and 1 <= seq <= 4096):
        raise ValueError("Invalid input shape")
    g = resolve(graph, ternary)
    a = analyze(g, batch, seq)
    a["rows"] = {str(k): v for k, v in a["rows"].items()}
    return dict(architecture=g, analysis=a)


@server.tool()
def export_pytorch(graph: str = "Atlas Mini", ternary: bool | None = None) -> str:
    """Return standalone model source without writing files."""
    return export(resolve(graph, ternary))


@server.tool()
def hardware() -> dict[str, Any]:
    """Sample host CPU, memory and NVML sensor data where present."""
    import time

    s = Sensors()
    time.sleep(0.2)
    return dict(cpu=cpu_name(), samples=s.sample(), nvml_error=s.error)


@server.tool()
async def run_model(
    graph: str = "Atlas Mini",
    dataset: str = "synthetic",
    checkpoint: str = "initial",
    mode: Literal["Training", "Inference", "Generate"] = "Inference",
    device: Literal["CPU", "CUDA"] = "CPU",
    precision: Literal["FP32", "BF16"] = "FP32",
    ternary: bool | None = None,
    batch: int = 2,
    seq: int = 32,
    steps: int = 5,
    warm: int = 2,
    trace: bool = False,
) -> dict[str, Any]:
    """Benchmark a model or capture a bounded trace summary. Training is ephemeral. No raw inputs or token sequences are returned."""
    if not (
        1 <= batch <= 64 and 1 <= seq <= 1024 and 1 <= steps <= 100 and 0 <= warm <= 10
    ):
        raise ValueError("Limits: batch 1–64, seq 1–1024, steps 1–100, warm 0–10")
    if dataset not in datasets or checkpoint not in checkpoints:
        raise ValueError("Unknown dataset or checkpoint. Call catalog.")
    g = resolve(graph, ternary)
    a = analyze(g, batch, seq)
    if a["train"] > 512 * 1024**2 or (
        trace and steps * sum(n["repeat"] for n in g["nodes"]) > 256
    ):
        raise ValueError(
            "MCP run exceeds memory or trace limit. Reduce batch, steps or sequence."
        )
    job = dict(
        g=g,
        mode=mode,
        batch=batch,
        seq=seq,
        steps=steps,
        warm=warm,
        device=device,
        precision=precision,
        benchmark=not trace,
        weights=checkpoints[checkpoint],
        dataset=datasets[dataset],
    )
    executable = os.getenv("ATLAS_CUDA_PYTHON") if device == "CUDA" else None
    if executable and not Path(executable).is_absolute():
        raise ValueError("ATLAS_CUDA_PYTHON requires an absolute path")
    async with lock:
        proc = await asyncio.create_subprocess_exec(
            executable or sys.executable,
            "-B",
            "-X",
            "utf8",
            "-u",
            str(Path(__file__).with_name("worker.py").resolve()),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={**os.environ, "ATLAS_RESTRICTED": "1"},
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(json.dumps(job).encode() + b"\n"), timeout=180
            )
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
    summary = []
    result = None
    for line in stdout.splitlines():
        msg = json.loads(line)
        if "error" in msg:
            raise ValueError(
                msg["error"]
                if not any(
                    path and path in msg["error"]
                    for path in [job["weights"], job["dataset"]]
                    if path not in ("sample", "synthetic")
                )
                else "Unable to load approved file"
            )
        if "result" in msg:
            result = msg["result"]
        for e in msg.get("events", []):
            summary.append(
                dict(
                    step=msg["step"],
                    **{
                        k: e[k]
                        for k in ("id", "shape", "mean", "std", "ms", "bytes", "grad")
                        if k in e
                    },
                )
            )
    if result is None or proc.returncode:
        raise RuntimeError("Model worker failed")
    result.pop("tokens", None)
    result["estimated_forward_flops_per_second"] = result.pop("rate")
    return dict(result=result, trace=summary)


def register(args):
    for group, store, allowed in (
        ("graph", graphs, {".json"}),
        ("dataset", datasets, {".txt", ".json", ".safetensors"}),
        ("checkpoint", checkpoints, {".safetensors"}),
    ):
        for spec in getattr(args, group):
            name, sep, value = spec.partition("=")
            path = Path(value).resolve(strict=True)
            if (
                not name
                or not sep
                or name in store
                or not path.is_file()
                or path.suffix.lower() not in allowed
            ):
                raise ValueError(f"Invalid or duplicate {group} alias")
            if group == "graph":
                if path.stat().st_size > 500000:
                    raise ValueError("Graph file too large")
                store[name] = json.loads(path.read_text(encoding="utf8"))
                analyze(resolve(name))
            else:
                store[name] = str(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "graph", "checkpoint"):
        parser.add_argument(
            "--" + key, action="append", default=[], metavar="NAME=PATH"
        )
    register(parser.parse_args())
    server.run(transport="stdio")
