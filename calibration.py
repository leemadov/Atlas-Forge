"""Small-model reference calibration for symmetric per-row INT4 projections."""

from pathlib import Path
import tempfile, os
import torch
from torch.nn import functional as F
from model import AtlasModel, Projection
from forge_data import Batches
from graph import analyze, order
from formats import load_state
from safetensors.torch import load_file, save_file


def row_scale(w):
    return w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 7


def gptq(w, x):
    work = w.clone()
    h = x.T @ x / len(x)
    h.diagonal().add_(h.diagonal().mean().clamp_min(1e-6) * 0.01)
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(h))
    u = torch.linalg.cholesky(inverse, upper=True)
    scale = row_scale(w)
    codes = torch.empty_like(w)
    for i in range(w.size(1)):
        col = work[:, i]
        codes[:, i] = (col / scale[:, 0]).round().clamp(-7, 7)
        error = (col - codes[:, i] * scale[:, 0]) / u[i, i]
        work[:, i:] -= error[:, None] * u[i, i:]
    return codes, scale, torch.ones(w.size(1))


def awq(w, x):
    activation = x.abs().mean(0).clamp_min(1e-5)
    best = None
    for alpha in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        channel = activation.pow(alpha)
        channel /= (channel.min() * channel.max()).sqrt()
        scale = row_scale(w * channel)
        codes = (w * channel / scale).round().clamp(-7, 7)
        error = F.linear(x, codes * scale / channel - w).square().mean().item()
        if best is None or error < best[0]:
            best = (error, codes, scale, channel)
    return best[1:]


def unpack(state):
    for key in list(state):
        if not key.endswith(".int4"):
            continue
        prefix = key[:-5]
        packed = state.pop(key)
        channel = state.pop(prefix + ".channel")
        scale = state.pop(prefix + ".scale")
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)[
            :, : len(channel)
        ]
        state[prefix + ".weight"] = (codes.float() - 7) * scale / channel
    return state


@torch.no_grad()
def calibrate(job, target, algorithm):
    if any(
        Path(target).resolve() == Path(p).resolve()
        for p in (job.get("weights"), job.get("dataset"), job.get("tokenizer"))
        if p
    ):
        raise ValueError("Choose a new calibrated weight path")
    g = dict(job["g"], nodes=order(job["g"]))
    a = analyze(g, job["batch"], job["seq"])
    if a["unknown"] or a["train"] > 512 * 1024**2:
        raise ValueError("Calibration limited to 512 MiB and built-in layers")
    torch.manual_seed(job.get("seed", 42))
    model = AtlasModel(g).eval()
    if job.get("weights"):
        model.load_state_dict(load_state(load_file(job["weights"]), g))
    data = Batches(
        job["dataset"],
        job["batch"],
        job["seq"],
        g["nodes"][0]["config"].get("vocab"),
        a["rows"][g["nodes"][-1]["id"]]["width"],
        "cpu",
        torch.float32,
        job["validation_batches"],
        job.get("tokenizer", ""),
    )
    cache = {}

    def capture(m, inputs):
        x = inputs[0].reshape(-1, m.in_features)
        if x.numel() and len(cache.get(m, [])) < 4:
            cache.setdefault(m, []).append(x[:64].clone())

    handles = []
    for m in model.modules():
        if isinstance(m, Projection):
            if m.in_features > 1024:
                raise ValueError(
                    "Reference calibration supports input widths up to 1024"
                )
            m.quant = "Dense"
            handles.append(m.register_forward_pre_hook(capture))
    for i in range(min(data.count, 4)):
        model(data.get(i)[0])
    for h in handles:
        h.remove()
    state = model.state_dict()
    errors = {}
    for name, m in model.named_modules():
        if m not in cache:
            continue
        w = state.pop(name + ".weight")
        x = torch.cat(cache[m])
        codes, scale, channel = {"GPTQ": gptq, "AWQ": awq}[algorithm](w, x)
        errors[name] = F.linear(x, codes * scale / channel - w).square().mean().item()
        packed = F.pad((codes + 7).byte(), (0, w.size(1) % 2))
        state[name + ".int4"] = packed[:, ::2] | (packed[:, 1::2] << 4)
        state[name + ".channel"] = channel
        state[name + ".scale"] = scale
    if not errors:
        raise ValueError("No projections received calibration samples")
    with tempfile.NamedTemporaryFile(dir=Path(target).parent, delete=False) as t:
        pass
    try:
        save_file(
            state, t.name, metadata={"format": "atlas-int4-v1", "method": algorithm}
        )
        os.replace(t.name, target)
    finally:
        Path(t.name).unlink(missing_ok=True)
    return dict(
        method=algorithm, calibration_mse=errors, bytes=Path(target).stat().st_size
    )
