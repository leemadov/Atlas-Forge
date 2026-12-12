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


class Projection(nn.Linear):
    ternary = False

    def forward(self, x):
        return F.linear(
            x, ternary_weight(self.weight) if self.ternary else self.weight, self.bias
        )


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
        if self.rope:
            q, k = self.rotate(q), self.rotate(k)
        k, v = [y.repeat_interleave(self.heads // self.kv, dim=1) for y in (k, v)]
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.size)
        if self.causal:
            scores = scores.masked_fill(
                torch.ones(s, s, dtype=torch.bool, device=x.device).triu(1), -torch.inf
            )
        probs = scores.softmax(dim=-1)
        if self.capture:
            self.weights = probs[0, 0, :64, :64].detach().clone()
        return self.output((probs @ v).transpose(1, 2).reshape(b, s, w))


class FeedForward(nn.Module):
    def __init__(self, width, hidden, gated=False):
        super().__init__()
        self.up = Projection(width, hidden, bias=False)
        self.gate = Projection(width, hidden, bias=False) if gated else None
        self.down = Projection(hidden, width, bias=False)

    def forward(self, x):
        y = self.up(x)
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


class MoE(nn.Module):
    def __init__(self, width, hidden, experts, top):
        super().__init__()
        self.top = top
        self.router = Projection(width, experts, bias=False)
        self.experts = nn.ModuleList(FeedForward(width, hidden) for _ in range(experts))

    def forward(self, x):
        values, ids = self.router(x).topk(self.top)
        weights = values.softmax(-1)
        y = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            batch, token, rank = torch.where(ids == i)
            y.index_put_(
                (batch, token),
                expert(x[batch, token]) * weights[batch, token, rank, None],
                accumulate=True,
            )
        return y


class Add(nn.Module):
    def forward(self, x, skip):
        return x + skip


def layer(kind, width_in, config, custom):
    d, c = width_in, config
    if kind == "Embedding":
        return nn.Embedding(c["vocab"], c["width"])
    if kind == "Linear":
        return Projection(d, c["width"], bias=False)
    if kind == "Attention":
        return Attention(d, **c)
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

        if graph.get("ternary", False):
            for block in self.modules():
                if isinstance(block, Projection):
                    block.ternary = True

    def forward(self, inputs):
        outputs = {}
        for n in self.nodes:
            src = n["inputs"]
            x = outputs[src[0]] if src else inputs
            skip = [outputs[j] for j in src[1:]]
            blocks = self.blocks[str(n["id"])]
            for step in range(n["repeat"]):
                x = blocks[0 if n["share"] else step](x, *skip)
            outputs[n["id"]] = x
        return x
