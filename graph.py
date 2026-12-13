"""Portable graph format and static cost analysis. No torch import on the UI thread."""

defaults = {
    "Embedding": dict(width=64, vocab=256),
    "Linear": dict(width=64),
    "Transformer": dict(heads=4, kv=4, hidden=256, causal=True, llama=False),
    "Attention": dict(heads=4, kv=4, causal=True),
    "Feed forward": dict(hidden=256),
    "MoE": dict(hidden=128, experts=4, top=2),
    "LayerNorm": {},
    "RMSNorm": {},
    "GELU": {},
    "ReLU": {},
    "SiLU": {},
    "Residual": {},
    "Custom": dict(path=""),
    "Position": dict(context=256),
    "ModGPT": dict(heads=4, kv=4, hidden=256, causal=True),
    "State space": {},
    "Local attention": dict(heads=4, window=16),
}


def node(i, kind, inputs, x=0, y=0, **kwargs):
    return dict(
        id=i,
        kind=kind,
        inputs=inputs,
        x=x,
        y=y,
        repeat=1,
        share=False,
        config={**defaults[kind], **kwargs},
    )


def preset(which=0):
    names = [
        "Atlas Mini",
        "Grouped Query",
        "Micro MLP",
        "Sparse Experts",
        "nanoGPT Mini",
        "modded-nanoGPT Mini",
    ]
    specs = [
        ["Embedding", "LayerNorm", "Attention", "Residual", "Transformer", "Linear"],
        ["Embedding", "Transformer", "RMSNorm", "Linear"],
        ["Linear", "GELU", "Linear", "ReLU", "Linear"],
        ["Embedding", "Attention", "MoE", "LayerNorm", "Linear"],
        ["Embedding", "Position", "Transformer", "LayerNorm", "Linear"],
        ["Embedding", "ModGPT", "RMSNorm", "Linear"],
    ][which]
    nodes = []
    for i, k in enumerate(specs):
        n = node(
            i, k, ([i - 1, 0] if k == "Residual" else [i - 1] if i else []), 0, 100 * i
        )
        if k == "Transformer" and which == 1:
            n["config"]["kv"] = 2
            n["repeat"] = 2
        if k == "ModGPT" or (k == "Transformer" and which == 4):
            n["repeat"] = 4
        if i == len(specs) - 1:
            n["config"]["width"] = 256
        nodes.append(n)
    return dict(version=1, name=names[which], nodes=nodes)


def hf(config):
    if config["model_type"] != "llama":
        raise ValueError("Only standard Llama configs supported")
    d, h, l, v = [
        config[k]
        for k in (
            "hidden_size",
            "num_attention_heads",
            "num_hidden_layers",
            "vocab_size",
        )
    ]
    if (
        config.get("rope_scaling")
        or config.get("rope_theta", 10000) != 10000
        or config.get("attention_bias")
        or config.get("mlp_bias")
        or config.get("tie_word_embeddings")
        or config.get("hidden_act", "silu") != "silu"
        or config.get("head_dim", d // h) != d // h
        or config.get("rms_norm_eps", 1e-6) != 1e-6
    ):
        raise ValueError("Unsupported Llama variant")
    g = preset(1)
    g["name"] = "Llama · config"
    a, b, c, e = g["nodes"]
    a["config"].update(width=d, vocab=v)
    b["repeat"] = l
    b["config"].update(
        heads=h,
        kv=config.get("num_key_value_heads", h),
        hidden=config["intermediate_size"],
        llama=True,
    )
    e["config"]["width"] = v
    return g


def order(g):
    if g["version"] != 1:
        raise ValueError("Unsupported graph version")
    nodes = g["nodes"]
    lookup = {n["id"]: n for n in nodes}
    if (
        not nodes
        or len(lookup) != len(nodes)
        or any(type(i) != int or i < 0 for i in lookup)
    ):
        raise ValueError("Expected unique integer node IDs")
    pending = lookup.copy()
    result = []
    while pending:
        ready = [i for i, n in pending.items() if not pending.keys() & set(n["inputs"])]
        if not ready:
            raise ValueError("Cycle detected. Use Repeat for loops.")
        result.extend(pending.pop(i) for i in ready)
    return result


QUANT = ["Dense", "Ternary", "Binary", "INT2", "INT4", "INT8", "FP4", "FP8"]


def weight_mode(g):
    return "Ternary" if g.get("ternary") else g.get("quant", "Dense")


def analyze(g, b=2, s=32):
    if g.get("quant", "Dense") not in QUANT or any(
        n.get("quant", "Dense") not in QUANT for n in g["nodes"]
    ):
        raise ValueError("Invalid weight format")
    if type(g.get("ternary", False)) != bool:
        raise ValueError("Invalid ternary setting")
    if weight_mode(g) != "Dense" and not any(
        n["kind"]
        in {
            "Linear",
            "Transformer",
            "ModGPT",
            "Attention",
            "Feed forward",
            "MoE",
            "State space",
            "Local attention",
        }
        for n in g["nodes"]
    ):
        raise ValueError("Quantization needs a built-in projection")
    rows = {}
    total = active = ops = acts = 0
    used = set()
    unknown = False
    for n in order(g):
        i, k, c, src, r = [
            n[key] for key in ("id", "kind", "config", "inputs", "repeat")
        ]
        prefix = f"#{i} {k} · "

        def check(ok, msg):
            if not ok:
                raise ValueError(prefix + msg)

        check(k in defaults and c.keys() == defaults[k].keys(), "Invalid configuration")
        check(
            type(r) == int and 1 <= r <= 1024 and type(n["share"]) == bool,
            "Invalid repeat or sharing",
        )
        for key, val in c.items():
            check(
                type(val) == type(defaults[k][key])
                and (type(val) != int or 0 < val <= 1000000),
                key,
            )
        check(all(j in rows for j in src), "Unknown input")
        check(
            len(src) == (2 if k == "Residual" else int(bool(rows))),
            "Connect input ports",
        )
        used.update(src)
        d = rows[src[0]]["width"] if src else 64
        w = c.get("width", d)
        check(
            r == 1 or (w == d and k != "Embedding"),
            "Repeat needs equal input and output shapes",
        )
        p = f = att = 0
        a = None
        if k == "Embedding":
            check(not src, "Embedding requires token input")
            p = c["vocab"] * w
        if k == "Linear":
            p = d * w
            f = 2 * p
        if k == "Position":
            check(s <= c["context"], "Sequence exceeds learned position context")
            p = d * c["context"]
        if k == "State space":
            p = d * d + d
            f = 2 * d * d
        if k == "Local attention":
            h = c["heads"]
            check(d % h == 0, "Width must divide evenly across heads")
            chunks, tail = divmod(s, c["window"])
            area = chunks * c["window"] ** 2 + tail**2
            att = b * h * area
            p = 4 * d * d
            f = 2 * p + 4 * d * area / s
        if k == "Residual":
            check(rows[src[1]]["width"] == d, "Width mismatch")
        if k in ("LayerNorm", "RMSNorm"):
            p = d * (2 if k == "LayerNorm" else 1)
        if k in ("Attention", "Transformer", "ModGPT"):
            h, kv = c["heads"], c["kv"]
            check(
                d % h == 0 and h % kv == 0,
                "Width ÷ heads and heads ÷ KV must be integers",
            )
            check(
                not (c.get("llama") or k == "ModGPT") or d // h % 2 == 0,
                "RoPE needs even head width",
            )
            p = 2 * d * (d + d * kv // h)
            f = 2 * p + 4 * s * d
            att = b * h * s * s
        if k in ("Feed forward", "MoE", "Transformer", "ModGPT"):
            e, t = c.get("experts", 1), c.get("top", 1)
            check(t <= e, "Top K exceeds experts")
            ff = (3 if c.get("llama") else 2) * d * c["hidden"]
            gate = d * e if k == "MoE" else 0
            if k == "Transformer":
                p += d * (2 if c["llama"] else 4)
            a = p + gate + t * ff
            p += gate + e * ff
            f += 2 * (gate + t * ff)
        if k == "Custom":
            check(c["path"].endswith(".py"), "Select a trusted module")
            unknown = True
        copies = 1 if n["share"] else r
        total += p * copies
        active += (a if a != None else p) * copies
        ops += b * s * f * r
        acts += (b * s * (w + c.get("hidden", 0) * c.get("top", 1)) + att) * r
        rows[i] = dict(
            width=w,
            params=p * copies,
            ops=b * s * f * r,
            shape=(b, s, w),
            attention=att,
        )
    if len(set(rows) - used) != 1:
        raise ValueError("Connect all branches to one output")
    return dict(
        rows=rows,
        params=total,
        active=active,
        ops=ops,
        unknown=unknown,
        infer=4 * (total + acts),
        train=16 * total + 4 * acts,
        complexity="O(S²)"
        if any(n["kind"] in ("Attention", "Transformer", "ModGPT") for n in g["nodes"])
        else "O(S)",
    )


def number(x):
    for unit in ("", "K", "M", "G", "T", "P"):
        if abs(x) < 1000 or unit == "P":
            return f"{x:.2f} {unit}"
        x /= 1000


def export(g):
    import pprint
    from pathlib import Path

    if analyze(g)["unknown"]:
        raise ValueError("Standalone export unavailable for custom code")
    graph = {**g, "nodes": order(g)}
    return (
        Path(__file__).with_name("model.py").read_text(encoding="utf8")
        + "\n\nARCHITECTURE = "
        + pprint.pformat(graph, sort_dicts=False)
        + "\n"
    )


def import_python(text):
    """Read a literal Atlas graph or one explicit nn.Sequential declaration. Never execute source."""
    import ast

    tree = ast.parse(text)
    assignments = [s for s in tree.body if isinstance(s, ast.Assign)]
    for s in assignments:
        if any(isinstance(t, ast.Name) and t.id == "ARCHITECTURE" for t in s.targets):
            return ast.literal_eval(s.value)

    def name(call):
        if not isinstance(call, ast.Call):
            return ""
        return ast.unparse(call.func).removeprefix("torch.").removeprefix("nn.")

    seq = [s.value for s in assignments if name(s.value) == "Sequential"]
    if len(seq) != 1 or seq[0].keywords or not seq[0].args:
        raise ValueError(
            "Expected an Atlas export or one explicit nn.Sequential assignment"
        )
    g = dict(version=1, name="Sequential", nodes=[])
    width = 64
    for i, call in enumerate(seq[0].args):
        k = name(call)
        if k not in ("Linear", "Embedding", "LayerNorm", "GELU", "ReLU", "SiLU"):
            raise ValueError(f"Unsupported nn.Sequential item {i + 1}")
        args = [ast.literal_eval(arg) for arg in call.args]
        kwargs = {arg.arg: ast.literal_eval(arg.value) for arg in call.keywords}
        config = {}
        if (
            k == "Linear"
            and len(args) == 2
            and args[0] == width
            and kwargs == {"bias": False}
        ):
            width = args[1]
            config = dict(width=width)
        elif k == "Embedding" and i == 0 and len(args) == 2 and not kwargs:
            width = args[1]
            config = dict(vocab=args[0], width=width)
        elif k == "LayerNorm" and args == [width] and not kwargs:
            pass
        elif k in ("GELU", "ReLU", "SiLU") and not args and not kwargs:
            pass
        else:
            raise ValueError(
                f"Unsupported {k} arguments or width at item {i + 1}. Linear requires bias=False."
            )
        g["nodes"].append(node(i, k, [i - 1] if i else [], 0, i * 100, **config))
    analyze(g)
    return g
