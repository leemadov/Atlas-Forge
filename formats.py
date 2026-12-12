"""Offline tokenizer and model interchange. Never execute repository code."""

import os, json, tempfile
from pathlib import Path


def encode(text, tokenizer=""):
    if not tokenizer:
        return list(text.encode())
    if str(tokenizer).endswith(".model"):
        import sentencepiece as sp

        return sp.SentencePieceProcessor(model_file=str(tokenizer)).encode(text)
    from tokenizers import Tokenizer

    return (
        Tokenizer.from_file(str(tokenizer)).encode(text, add_special_tokens=False).ids
    )


def decode(ids, tokenizer=""):
    if not tokenizer:
        return (
            bytes(ids).decode(errors="replace")
            if all(0 <= i <= 255 for i in ids)
            else str(ids)
        )
    if str(tokenizer).endswith(".model"):
        import sentencepiece as sp

        return sp.SentencePieceProcessor(model_file=str(tokenizer)).decode(ids)
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(tokenizer)).decode(ids)


def train_tokenizer(path, target, size=512):
    if Path(path).resolve() == Path(target).resolve():
        raise ValueError("Choose a separate tokenizer path")
    if target.endswith(".model"):
        import sentencepiece as sp
        import io

        out = io.BytesIO()
        sp.SentencePieceTrainer.train(
            input=str(path),
            model_writer=out,
            model_type="bpe",
            vocab_size=size,
            hard_vocab_limit=False,
            minloglevel=2,
            num_threads=2,
        )
        Path(target).write_bytes(out.getvalue())
        return sp.SentencePieceProcessor(model_file=target).get_piece_size()
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders

    t = Tokenizer(models.BPE(unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train(
        [str(path)],
        trainers.BpeTrainer(
            vocab_size=size,
            special_tokens=["[UNK]"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    t.save(str(target))
    return t.get_vocab_size()


def llama_names(g):
    if [n["kind"] for n in g["nodes"]] != [
        "Embedding",
        "Transformer",
        "RMSNorm",
        "Linear",
    ]:
        raise ValueError("Requires a standard Llama architecture")
    a, b, c, d = g["nodes"]
    if not b["config"]["llama"] or b["share"] or not b["config"]["causal"]:
        raise ValueError("Requires independent causal Llama layers")
    yield f"blocks.{a['id']}.0.weight", "model.embed_tokens.weight", "token_embd.weight"
    yield f"blocks.{c['id']}.0.weight", "model.norm.weight", "output_norm.weight"
    yield f"blocks.{d['id']}.0.weight", "lm_head.weight", "output.weight"
    for i in range(b["repeat"]):
        for atlas, hf, gg in [
            ("attention.query", "self_attn.q_proj", "attn_q"),
            ("attention.key", "self_attn.k_proj", "attn_k"),
            ("attention.value", "self_attn.v_proj", "attn_v"),
            ("attention.output", "self_attn.o_proj", "attn_output"),
            ("ff.up", "mlp.up_proj", "ffn_up"),
            ("ff.gate", "mlp.gate_proj", "ffn_gate"),
            ("ff.down", "mlp.down_proj", "ffn_down"),
            ("norm1", "input_layernorm", "attn_norm"),
            ("norm2", "post_attention_layernorm", "ffn_norm"),
        ]:
            yield (
                f"blocks.{b['id']}.{i}.{atlas}.weight",
                f"model.layers.{i}.{hf}.weight",
                f"blk.{i}.{gg}.weight",
            )


def load_state(state, g):
    if any(k.endswith(".int4") for k in state):
        from calibration import unpack

        return unpack(state)
    if "model.embed_tokens.weight" in state:
        mapping = list(llama_names(g))
        if set(state) != {name for _, name, _ in mapping}:
            raise ValueError("Expected complete unsharded Llama weights")
        return {key: state[name] for key, name, _ in mapping}
    if "rng" in state and any(k.startswith("model.blocks.") for k in state):
        return {k[6:]: v for k, v in state.items() if k.startswith("model.blocks.")}
    if any(k.endswith(".codes") for k in state):
        from model import unpack_ternary

        for key in list(state):
            if key.endswith(".codes"):
                prefix = key[:-6]
                state[prefix + ".weight"] = unpack_ternary(
                    state.pop(key),
                    state.pop(prefix + ".scale"),
                    int(state.pop(prefix + ".width")),
                )
    return state


def write_gguf(model, g, target, tokenizer, seq):
    import gguf, sentencepiece as sp

    if not tokenizer.endswith(".model"):
        raise ValueError("GGUF requires a matching SentencePiece .model")
    tok = sp.SentencePieceProcessor(model_file=tokenizer)
    names = list(llama_names(g))
    emb, block, _, head = g["nodes"]
    v, d = emb["config"]["vocab"], emb["config"]["width"]
    c = block["config"]
    if v != tok.get_piece_size() or head["config"]["width"] != v:
        raise ValueError("Tokenizer vocabulary mismatch")
    w = gguf.GGUFWriter(target, "llama")
    w.add_name(g["name"])
    w.add_embedding_length(d)
    w.add_context_length(seq)
    w.add_block_count(block["repeat"])
    w.add_head_count(c["heads"])
    w.add_head_count_kv(c["kv"])
    w.add_feed_forward_length(c["hidden"])
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_dimension_count(d // c["heads"])
    w.add_tokenizer_model("llama")
    w.add_token_list([tok.id_to_piece(i) for i in range(v)])
    w.add_token_scores([tok.get_score(i) for i in range(v)])
    w.add_token_types(
        [
            2
            if tok.is_unknown(i)
            else 3
            if tok.is_control(i)
            else 6
            if tok.is_byte(i)
            else 1
            for i in range(v)
        ]
    )
    if tok.bos_id() >= 0:
        w.add_bos_token_id(tok.bos_id())
    if tok.eos_id() >= 0:
        w.add_eos_token_id(tok.eos_id())
    if tok.unk_id() >= 0:
        w.add_unk_token_id(tok.unk_id())
    state = model.state_dict()
    for key, _, name in names:
        a = state[key].float().cpu().numpy()
        if name.endswith(("attn_q.weight", "attn_k.weight")):
            heads = c["heads"] if "attn_q" in name else c["kv"]
            a = a.reshape(heads, 2, -1, d).swapaxes(1, 2).reshape(a.shape)
        w.add_tensor(name, a.copy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def convert(g, weights, target, seq=32, batch=1, tokenizer="", seed=42):
    # Keep TorchScript export independent of prior training, tokenizer and Qt state.
    if Path(target).suffix.lower() == ".onnx":
        import subprocess, sys

        command = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve())]
        payload = json.dumps([g, weights, target, seq, batch, tokenizer, seed])
        proc = subprocess.run(
            command, input=payload, encoding="utf-8", capture_output=True, timeout=90
        )
        if proc.returncode:
            raise RuntimeError("ONNX conversion failed. " + proc.stderr[-700:])
        return json.loads(proc.stdout)
    return _convert(g, weights, target, seq, batch, tokenizer, seed)


def _convert(g, weights, target, seq=32, batch=1, tokenizer="", seed=42):
    import torch
    from model import AtlasModel, Projection, low_precision, pack_ternary
    from graph import analyze, order
    from safetensors.torch import save_file, load_file

    g = {**g, "nodes": order(g)}
    a = analyze(g, batch, seq)
    if a["unknown"] or a["train"] > 1.5e9:
        raise ValueError("Requires a small built-in graph")
    if any(
        p and Path(p).resolve() == Path(target).resolve() for p in (weights, tokenizer)
    ):
        raise ValueError("Choose a new export file")
    torch.manual_seed(seed)
    m = AtlasModel(g).eval()
    if weights:
        if not weights.lower().endswith(".safetensors"):
            raise ValueError("Use SafeTensors for conversion")
        m.load_state_dict(load_state(load_file(weights), g))
    suffix = Path(target).suffix.lower()
    with tempfile.NamedTemporaryFile(
        dir=Path(target).parent, suffix=suffix, delete=False
    ) as t:
        pass
    try:
        if suffix == ".safetensors":
            state = m.state_dict()
            for name, mod in m.named_modules():
                if isinstance(mod, Projection):
                    w = state.pop(name + ".weight")
                    state[name + ".codes"], state[name + ".scale"] = pack_ternary(w)
                    state[name + ".width"] = torch.tensor(w.size(1))
            save_file(state, t.name, metadata={"format": "atlas-packed-ternary-v1"})
        else:
            with torch.no_grad():
                for mod in m.modules():
                    if isinstance(mod, Projection):
                        mod.weight.copy_(low_precision(mod.weight, mod.quant))
                        mod.quant = "Dense"
                if suffix == ".onnx":
                    import onnx

                    if any(n["kind"] == "MoE" for n in g["nodes"]):
                        raise ValueError("Conditional MoE export unsupported")
                    x = (
                        torch.zeros(batch, seq, dtype=torch.long)
                        if g["nodes"][0]["kind"] == "Embedding"
                        else torch.zeros(batch, seq, 64)
                    )
                    torch.onnx.export(
                        m,
                        (x,),
                        t.name,
                        input_names=["inputs"],
                        output_names=["outputs"],
                        opset_version=18,
                        dynamo=False,
                    )
                    onnx.checker.check_model(t.name)
                elif suffix == ".gguf":
                    write_gguf(m, g, t.name, tokenizer, seq)
                else:
                    raise ValueError("Expected .onnx, .gguf or .safetensors")
        os.replace(t.name, target)
    finally:
        Path(t.name).unlink(missing_ok=True)
    return dict(file=str(target), bytes=Path(target).stat().st_size)


if __name__ == "__main__":
    import sys
    from telemetry import on_wine

    if on_wine():
        os.environ.setdefault("KMP_AFFINITY", "disabled")
    print(json.dumps(_convert(*json.load(sys.stdin))))
