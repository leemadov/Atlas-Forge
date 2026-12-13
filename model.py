"""Atlas Forge | Atlas AI. Input shape [batch, sequence] for token IDs,
or [batch, sequence, 64] for continuous features."""

import math
import torch
from torch import nn
import torch.nn.functional as F


def ternary_weight(weight):
    """Row-wise abs-mean quantization, with a straight-through gradient."""
    with torch.no_grad():
        scale = weight.float().abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
        quantized = ((weight.float() / scale).round().clamp(-1, 1) * scale).to(
            weight.dtype
        )
    return (
        quantized + (weight - weight.detach()) if torch.is_grad_enabled() else quantized
    )


def low_precision(w, mode):
    if mode == "Dense":
        return w
    if mode == "Ternary":
        return ternary_weight(w)
    with torch.no_grad():
        x = w.float()
        if mode == "Binary":
            q = torch.where(x >= 0, 1.0, -1.0) * x.abs().mean(-1, keepdim=True)
        elif mode == "FP8":
            scale = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 448
            q = (x / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
        elif mode == "FP4":
            scale = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 6
            levels = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
            indices = torch.bucketize(
                (x / scale).abs(), (levels[1:] + levels[:-1]) * 0.5
            )
            q = x.sign() * levels[indices] * scale
        else:
            bits = {"INT2": 2, "INT4": 4, "INT8": 8}[mode]
            lo = x.amin(-1, keepdim=True)
            scale = (x.amax(-1, keepdim=True) - lo).clamp_min(1e-8) / (2**bits - 1)
            q = lo + ((x - lo) / scale).round().clamp(0, 2**bits - 1) * scale
    return (
        q.to(w.dtype) + (w - w.detach()) if torch.is_grad_enabled() else q.to(w.dtype)
    )


def pack_ternary(w):
    scale = w.float().abs().mean(-1, keepdim=True).clamp_min(1e-8)
    codes = ((w.float() / scale).round().clamp(-1, 1) + 1).byte()
    a, b, c, d = (
        F.pad(codes, (0, (-w.size(1)) % 4)).reshape(w.size(0), -1, 4).unbind(-1)
    )
    return (a | (b << 2) | (c << 4) | (d << 6)), scale


def unpack_ternary(packed, scale, width):
    bits = torch.stack([(packed >> i) & 3 for i in (0, 2, 4, 6)], -1).flatten(1)[
        :, :width
    ]
    return (bits.float() - 1) * scale


class Projection(nn.Linear):
    ternary = False
    quant = "Dense"

    def forward(self, x):
        out = F.linear(x, low_precision(self.weight, self.quant), self.bias)
        if hasattr(self, "adapter_a"):
            out = out + F.linear(F.linear(x, self.adapter_a), self.adapter_b)
        return out


class Attention(nn.Module):
    def __init__(self, width, heads, kv, causal, rope=False):
        super().__init__()
        self.heads, self.kv, self.size = heads, kv, width // heads
        self.causal, self.rope = causal, rope
        self.query = Projection(width, width, bias=False)
        self.key = Projection(width, kv * self.size, bias=False)
        self.value = Projection(width, kv * self.size, bias=False)
        self.output = Projection(width, width, bias=False)
        self.capture = False
        self.weights = None

    def rotate(self, x):
        freq = 10000 ** (
            -torch.arange(0, self.size, 2, device=x.device).float() / self.size
        )
        angle = torch.outer(torch.arange(x.size(2), device=x.device), freq).repeat(1, 2)
        a, b = x.chunk(2, dim=-1)
        return x * angle.cos().to(x.dtype) + torch.cat((-b, a), -1) * angle.sin().to(
            x.dtype
        )

    def forward(self, x):
        b, s, w = x.shape

        def split(layer):
            return layer(x).view(b, s, -1, self.size).transpose(1, 2)

        q, k, v = map(split, (self.query, self.key, self.value))
        if getattr(self, "qk_norm", False):
            q, k = F.rms_norm(q, (self.size,)), F.rms_norm(k, (self.size,))
        if self.rope:
            q, k = self.rotate(q), self.rotate(k)
        k, v = [y.repeat_interleave(self.heads // self.kv, dim=1) for y in (k, v)]
        if getattr(self, "sdpa", False) and not self.capture:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
            return self.output(y.transpose(1, 2).reshape(b, s, w))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.size)
        if self.causal:
            scores = scores.masked_fill(
                torch.ones(s, s, dtype=torch.bool, device=x.device).triu(1), -torch.inf
            )
        probs = scores.softmax(dim=-1)
        if self.capture:
            self.head = min(getattr(self, "capture_head", 0), self.heads - 1)
            self.weights = probs[0, self.head, :64, :64].detach().clone()
            sample = probs[0, :32, :64].detach().float()
            self.entropy = -(sample * sample.clamp_min(1e-20).log()).sum(-1).mean(-1)
        return self.output((probs @ v).transpose(1, 2).reshape(b, s, w))


class FeedForward(nn.Module):
    def __init__(self, width, hidden, gated=False):
        super().__init__()
        self.up = Projection(width, hidden, bias=False)
        self.gate = Projection(width, hidden, bias=False) if gated else None
        self.down = Projection(hidden, width, bias=False)

    def forward(self, x):
        y = self.up(x)
        if getattr(self, "relu_squared", False):
            return self.down(F.relu(y).square())
        return self.down(F.silu(self.gate(x)) * y if self.gate else F.gelu(y))


class Transformer(nn.Module):
    def __init__(self, width, hidden, heads, kv, causal, llama):
        super().__init__()

        def norm():
            return nn.RMSNorm(width, eps=1e-6) if llama else nn.LayerNorm(width)

        self.norm1, self.norm2 = norm(), norm()
        self.attention = Attention(width, heads, kv, causal, llama)
        self.ff = FeedForward(width, hidden, llama)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.ff(self.norm2(x))


class ModGPT(nn.Module):
    """Small October 2024 style modded-nanoGPT residual block."""

    def __init__(self, width, hidden, heads, kv, causal):
        super().__init__()
        self.norm = nn.RMSNorm(width, elementwise_affine=False)
        self.attention = Attention(width, heads, kv, causal, rope=True)
        self.attention.qk_norm = True
        self.ff = FeedForward(width, hidden)
        self.ff.relu_squared = True
        nn.init.zeros_(self.attention.output.weight)
        nn.init.zeros_(self.ff.down.weight)

    def forward(self, x):
        x = x + self.attention(self.norm(x))
        return x + self.ff(self.norm(x))


class MoE(nn.Module):
    def __init__(self, width, hidden, experts, top):
        super().__init__()
        self.top = top
        self.router = Projection(width, experts, bias=False)
        self.experts = nn.ModuleList(FeedForward(width, hidden) for _ in range(experts))

    def forward(self, x):
        logits = self.router(x)
        values, ids = logits.topk(self.top)
        # A softmax over a single selected logit would freeze the router.
        weights = (
            logits.softmax(-1).gather(-1, ids) if self.top == 1 else values.softmax(-1)
        )
        if getattr(self, "capture", False):
            self.routes = torch.bincount(
                ids.detach().flatten(), minlength=len(self.experts)
            )
        y = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            batch, token, rank = torch.where(ids == i)
            y.index_put_(
                (batch, token),
                expert(x[batch, token]) * weights[batch, token, rank, None],
                accumulate=True,
            )
        return y


class Position(nn.Embedding):
    """Learned absolute positions for a batch of token features."""

    def forward(self, x):
        return x + super().forward(torch.arange(x.size(1), device=x.device))


class StateSpace(nn.Module):
    """Stable diagonal linear recurrence with a learned readout."""

    def __init__(self, width):
        super().__init__()
        self.decay = nn.Parameter(torch.zeros(width))
        self.mix = Projection(width, width, bias=False)

    def forward(self, x):
        carry = torch.zeros_like(x[:, 0])
        a = self.decay.sigmoid()
        output = []
        for token in x.unbind(1):
            carry = a * carry + (1 - a) * token
            output.append(carry)
        return self.mix(torch.stack(output, 1))


class LocalAttention(nn.Module):
    def __init__(self, d, heads, window):
        super().__init__()
        self.block = Attention(d, heads, heads, True)
        self.window = window

    def forward(self, x):
        return torch.cat(
            [self.block(chunk) for chunk in x.split(self.window, dim=1)], 1
        )


class Add(nn.Module):
    def forward(self, x, skip):
        return x + skip


def layer(kind, width_in, config, custom):
    d, c = width_in, config
    if kind == "State space":
        return StateSpace(d)
    if kind == "Local attention":
        return LocalAttention(d, **c)
    if kind == "Position":
        return Position(c["context"], d)
    if kind == "Embedding":
        return nn.Embedding(c["vocab"], c["width"])
    if kind == "Linear":
        return Projection(d, c["width"], bias=False)
    if kind == "Attention":
        return Attention(d, **c)
    if kind == "ModGPT":
        return ModGPT(d, **c)
    if kind == "Transformer":
        return Transformer(d, **c)
    if kind == "Feed forward":
        return FeedForward(d, **c)
    if kind == "MoE":
        return MoE(d, **c)
    if kind == "Residual":
        return Add()
    if kind == "Custom":
        return custom(c["path"], d)
    if kind == "LayerNorm":
        return nn.LayerNorm(d)
    if kind == "RMSNorm":
        return nn.RMSNorm(d, eps=1e-6)
    return {"ReLU": nn.ReLU, "SiLU": nn.SiLU, "GELU": nn.GELU}[kind]()


class AtlasModel(nn.Module):
    def __init__(self, graph=None, custom=None):
        super().__init__()
        graph = graph if graph is not None else ARCHITECTURE
        self.nodes = graph["nodes"]
        self.blocks = nn.ModuleDict()
        widths = {}
        for n in self.nodes:
            i, src = n["id"], n["inputs"]
            d = widths[src[0]] if src else 64
            widths[i] = n["config"].get("width", d)
            count = 1 if n["share"] else n["repeat"]
            self.blocks[str(i)] = nn.ModuleList(
                layer(n["kind"], d, n["config"], custom) for _ in range(count)
            )

        default = "Ternary" if graph.get("ternary") else graph.get("quant", "Dense")
        for n in self.nodes:
            for block in self.blocks[str(n["id"])].modules():
                if isinstance(block, Projection):
                    block.quant = n.get("quant", default)
                    block.ternary = block.quant == "Ternary"

    def forward(self, inputs):
        outputs = {}
        for n in self.nodes:
            src = n["inputs"]
            x = outputs[src[0]] if src else inputs
            skip = [outputs[j] for j in src[1:]]
            blocks = self.blocks[str(n["id"])]
            for step in range(n["repeat"]):
                block = blocks[0 if n["share"] else step]
                if (
                    getattr(self, "recompute", False)
                    and self.training
                    and torch.is_grad_enabled()
                ):
                    from torch.utils.checkpoint import checkpoint

                    x = checkpoint(block, x, *skip, use_reentrant=False)
                else:
                    x = block(x, *skip)
            outputs[n["id"]] = x
        return x
