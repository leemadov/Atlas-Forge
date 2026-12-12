"""Reproducible, pickle-free training state."""

import hashlib, json, os, tempfile
from pathlib import Path
from safetensors.torch import save_file, load_file
from safetensors import safe_open
import torch


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def architecture(g):
    return digest(
        [
            g.get("quant", "Dense"),
            g.get("ternary", False),
            [{k: v for k, v in n.items() if k not in ("x", "y")} for n in g["nodes"]],
        ]
    )


from schedules import rate


def checkpoint(path, model, opt, signature, step, cuda):
    target = Path(path)
    tensors = {
        "model." + k: v.detach().contiguous().cpu()
        for k, v in model.state_dict().items()
    }
    tensors["rng"] = torch.get_rng_state()
    if cuda:
        tensors["cuda_rng"] = torch.cuda.get_rng_state()
    for i, fields in opt.state_dict()["state"].items():
        for key, value in fields.items():
            tensors[f"adam.{i}.{key}"] = value.detach().contiguous().cpu()
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as t:
        pass
    try:
        save_file(
            tensors,
            t.name,
            metadata={
                "signature": json.dumps(signature, sort_keys=True),
                "step": str(step),
                "format": "atlas-1",
            },
        )
        os.replace(t.name, target)
    finally:
        Path(t.name).unlink(missing_ok=True)


def restore(path, model, opt, signature, cuda):
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
    if meta.get("format") != "atlas-1" or json.loads(meta["signature"]) != signature:
        raise ValueError(
            "Checkpoint does not match model, dataset or training settings"
        )
    state = load_file(str(path))
    model.load_state_dict(
        {k[6:]: v for k, v in state.items() if k.startswith("model.")}
    )
    saved = opt.state_dict()
    for k, v in state.items():
        if k.startswith("adam."):
            _, index, field = k.split(".")
            saved["state"].setdefault(int(index), {})[field] = v
    opt.load_state_dict(saved)
    torch.set_rng_state(state["rng"])
    if cuda:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return int(meta["step"])
