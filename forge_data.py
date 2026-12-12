"""Deterministic local batches. The last complete batch is reserved for validation."""

import hashlib
import json
from pathlib import Path
import torch

LIMIT = 64 * 1024 * 1024
SAMPLE = (
    "Atlas Forge studies sequences. A transformer predicts the next byte.\n"
    "The sun rises in the east. The sun sets in the west.\n"
    "Zero, one, two, three, four, five, six, seven, eight, nine.\n"
) * 64


class Batches:
    def __init__(
        self,
        dataset,
        batch,
        seq,
        vocab,
        out,
        device,
        dtype,
        validation_batches=1,
        tokenizer="",
    ):
        self.b, self.s, self.vocab, self.device, self.dtype = (
            batch,
            seq,
            vocab,
            device,
            dtype,
        )
        size = batch * seq
        self.n = size
        if dataset == "synthetic":
            rng = torch.Generator().manual_seed(7)

            def sample():
                if vocab:
                    x = torch.randint(vocab, (batch, seq), generator=rng)
                    return x, (x + 1) % out
                x = torch.randn(batch, seq, 64, generator=rng)
                return x, x.argmax(-1) % out

            self.fixed = [
                self.transfer(*sample()) for _ in range(validation_batches + 1)
            ]
            self.key = f"synthetic-v1/7/{vocab or 'features'}/{out}"
            self.count = 1
            return
        if dataset == "sample":
            raw = SAMPLE.encode()
            ext = ".txt"
        else:
            path = Path(dataset)
            ext = path.suffix.lower()
            if ext not in {".txt", ".json", ".safetensors"} or not path.is_file():
                raise ValueError("Choose a local .txt, .json or .safetensors dataset")
            if path.stat().st_size > LIMIT:
                raise ValueError("Dataset limit is 64 MiB")
            raw = path.read_bytes()
        tag = "sample" if dataset == "sample" else ext[1:]
        self.key = (
            f"{tag}-v1/{hashlib.sha256(raw).hexdigest()}/{vocab or 'features'}/{out}"
        )
        if ext == ".safetensors":
            from safetensors.torch import load

            values = load(raw)
            if set(values) != {"inputs", "targets"}:
                raise ValueError("SafeTensors datasets need inputs and targets")
            self.x, self.y = values["inputs"], values["targets"]
            if self.y.ndim != 1 or self.y.dtype != torch.int64:
                raise ValueError("targets must be int64 [N]")
            if vocab:
                if self.x.shape != self.y.shape or self.x.dtype != torch.int64:
                    raise ValueError("Token inputs must be int64 [N]")
            elif (
                self.x.shape != (len(self.y), 64)
                or not self.x.is_floating_point()
                or not torch.isfinite(self.x).all()
            ):
                raise ValueError("Feature inputs must be finite floats [N,64]")
            self.count = len(self.y) // size - validation_batches
        else:
            if not vocab:
                raise ValueError("Text or token datasets need an Embedding input")
            if ext == ".txt":
                raw.decode("utf8")
                tokens = (
                    torch.frombuffer(bytearray(raw), dtype=torch.uint8).long()
                    if raw
                    else torch.empty(0, dtype=torch.long)
                )
            else:
                if len(raw) > 8 * 1024 * 1024:
                    raise ValueError("Token JSON limit is 8 MiB")
                ids = json.loads(raw)
                if type(ids) != list or not all(
                    type(i) == int and 0 <= i < vocab for i in ids
                ):
                    raise ValueError(
                        "Expected a flat JSON array of valid integer token IDs"
                    )
                tokens = torch.tensor(ids, dtype=torch.long)
            if tokenizer and ext == ".txt":
                from formats import encode

                tokens = torch.tensor(
                    encode(raw.decode("utf8"), tokenizer), dtype=torch.long
                )
                self.key += (
                    "/" + hashlib.sha256(Path(tokenizer).read_bytes()).hexdigest()
                )
            self.x, self.y = tokens[:-1], tokens[1:]
            # Leave one position unused so no training target occurs in the held-out input.
            self.count = (len(tokens) - size * validation_batches - 2) // size
        if self.count < 1:
            raise ValueError(
                f"Dataset too short. Need at least {(validation_batches + 1) * size + (0 if ext == '.safetensors' else 2)} positions or a smaller batch / sequence."
            )
        if vocab and (self.x.min() < 0 or self.x.max() >= vocab):
            raise ValueError("Input token outside embedding vocabulary")
        if self.y.min() < 0 or self.y.max() >= out:
            raise ValueError("Target ID outside output width")

    def transfer(self, x, y):
        return x.to(self.device) if self.vocab else x.to(self.device, self.dtype), y.to(
            self.device
        )

    def get(self, i):
        if hasattr(self, "fixed"):
            return self.fixed[-i if i < 0 else 0]
        j = len(self.y) + i * self.n if i < 0 else i % self.count * self.n
        x = self.x[j : j + self.n].reshape(
            self.b, self.s, *(() if self.vocab else (64,))
        )
        return self.transfer(x, self.y[j : j + self.n].reshape(self.b, self.s))
