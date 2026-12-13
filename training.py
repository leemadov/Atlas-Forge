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


def optimizers(model, name, lr):
    if name == "nanoGPT (AdamW)":
        groups = [
            {"params": [], "weight_decay": 0.1},
            {"params": [], "weight_decay": 0.0},
        ]
        for p in model.parameters():
            if p.requires_grad:
                groups[0 if p.ndim >= 2 else 1]["params"].append(p)
        return [torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))]
    if name == "AdamW":
        return [torch.optim.AdamW(model.parameters(), lr=lr)]
    if name == "SGD":
        return [torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True)]
    if name not in ("Muon", "modded-nanoGPT"):
        raise ValueError("Unknown optimizer")
    if not hasattr(torch.optim, "Muon"):
        raise ValueError(
            "Muon requires a PyTorch build with torch.optim.Muon (2.10 or later recommended)"
        )
    output = model.blocks[str(model.nodes[-1]["id"])]
    excluded = set(output.parameters())
    for module in model.modules():
        if isinstance(module, torch.nn.Embedding):
            excluded.add(module.weight)
    matrices, other = [], []
    for p in model.parameters():
        if p.requires_grad:
            (matrices if p.ndim == 2 and p not in excluded else other).append(p)
    if not matrices:
        raise ValueError(
            "Muon needs a hidden matrix such as a Transformer or MoE projection"
        )
    if name == "modded-nanoGPT":
        # PyTorch's match_rms_adamw multiplies by 0.2 * sqrt(max(m,n)).
        # Half the base rate gives the October record's 0.1 * sqrt(max(m,n)).
        muon = torch.optim.Muon(
            matrices,
            lr=lr * 0.5,
            momentum=0.95,
            nesterov=True,
            weight_decay=0,
            adjust_lr_fn="match_rms_adamw",
        )
        muon.param_groups[0]["lr_factor"] = 0.5
        opts = [muon]
        if other:
            opts.append(
                torch.optim.AdamW(other, lr=lr, betas=(0.9, 0.95), weight_decay=0)
            )
        return opts
    opts = [torch.optim.Muon(matrices, lr=lr, adjust_lr_fn="match_rms_adamw")]
    if other:
        opts.append(torch.optim.AdamW(other, lr=lr))
    return opts


def set_rate(opts, lr):
    for opt in opts:
        for group in opt.param_groups:
            group["lr"] = lr * group.get("lr_factor", 1)


def checkpoint(path, model, opts, signature, step, cuda):
    target = Path(path)
    tensors = {
        "model." + k: v.detach().contiguous().cpu()
        for k, v in model.state_dict().items()
    }
    tensors["rng"] = torch.get_rng_state()
    if cuda:
        tensors["cuda_rng"] = torch.cuda.get_rng_state()
    for j, opt in enumerate(opts):
        prefix = "adam" if "optimizer" not in signature else f"opt{j}"
        for i, fields in opt.state_dict()["state"].items():
            for key, value in fields.items():
                tensors[f"{prefix}.{i}.{key}"] = value.detach().contiguous().cpu()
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


def restore(path, model, opts, signature, cuda):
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
    for j, opt in enumerate(opts):
        prefix = "adam" if "optimizer" not in signature else f"opt{j}"
        saved = opt.state_dict()
        for k, v in state.items():
            if k.startswith(prefix + "."):
                _, index, field = k.split(".")
                saved["state"].setdefault(int(index), {})[field] = v
        opt.load_state_dict(saved)
    torch.set_rng_state(state["rng"])
    if cuda:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return int(meta["step"])
