"""Experimental, opt-in packed inference. Requires Triton in the CUDA worker."""

import torch
import triton
import triton.language as tl
from model import Projection, pack_ternary, ternary_weight


@triton.jit
def _project(x, codes, scales, out, M, N, K: tl.constexpr, BLOCK: tl.constexpr):
    # One program computes one dot product. Ternary codes never expand to a full matrix.
    p = tl.program_id(0)
    row = p // N
    col = p % N
    offsets = tl.arange(0, BLOCK)
    valid = offsets < K
    byte = tl.load(codes + col * ((K + 3) // 4) + offsets // 4, mask=valid, other=0).to(
        tl.int32
    )
    coefficient = ((byte >> ((offsets % 4) * 2)) & 3) - 1
    v = tl.load(x + row * K + offsets, mask=valid, other=0.0).to(tl.float32)
    scale = tl.load(scales + col)
    tl.store(out + p, tl.sum(v * coefficient.to(tl.float32), axis=0) * scale)


class PackedProjection(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        codes, scale = pack_ternary(w.detach())
        self.register_buffer("codes", codes.contiguous())
        self.register_buffer("scale", scale.contiguous())
        self.width = w.shape[1]

    def forward(self, x):
        flat = x.contiguous().reshape(-1, self.width)
        m, n = flat.shape[0], self.codes.shape[0]
        out = x.new_empty((m, n))
        if m:
            _project[(m * n,)](
                flat,
                self.codes,
                self.scale,
                out,
                m,
                n,
                self.width,
                triton.next_power_of_2(self.width),
            )
        return out.reshape(*x.shape[:-1], n)


@torch.no_grad()
def enable(model):
    if model.training:
        raise ValueError("Packed inference requires an evaluation model")
    count = 0
    for name, p in list(model.named_modules()):
        if not isinstance(p, Projection) or p.quant != "Ternary":
            continue
        if p.in_features > 8192 or p.bias is not None:
            raise ValueError("Unsupported packed projection")
        kernel = PackedProjection(p.weight)
        probe = torch.linspace(
            -1, 1, p.in_features, device=p.weight.device, dtype=p.weight.dtype
        ).reshape(1, -1)
        reference = torch.nn.functional.linear(
            probe.float(), ternary_weight(p.weight.float())
        )
        torch.testing.assert_close(
            kernel(probe).float(), reference, atol=0.01, rtol=0.02
        )
        model.set_submodule(name, kernel)
        count += 1
    if not count:
        raise ValueError("Select Ternary for at least one projection")
    return count
