"""One isolated process per run. Protocol is newline-delimited JSON."""

import sys, json, statistics, runpy, hashlib
from time import perf_counter as clock
from pathlib import Path
from graph import analyze, order
from storage import check_inputs
from telemetry import Sensors, cpu_name, on_wine

if on_wine():
    # Wine 10 does not implement the NUMA affinity API used by Intel OpenMP.
    import os

    os.environ.setdefault("KMP_AFFINITY", "disabled")
from model import torch, Attention, AtlasModel, F


def send(**msg):
    print(json.dumps(msg, allow_nan=False), flush=True)


def custom(path, width):
    return runpy.run_path(path)["build"](width)


class Recorder:
    def __init__(self, model, cuda):
        self.events = []
        self.cuda = cuda
        self.handles = []
        for i, blocks in model.blocks.items():
            for block in blocks:
                for m in block.modules():
                    if isinstance(m, Attention):
                        m.capture = True
                self.handles.extend(
                    [
                        block.register_forward_pre_hook(self.start),
                        block.register_forward_hook(self.finish(int(i))),
                    ]
                )

    def mark(self):
        if not self.cuda:
            return clock()
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def start(self, m, args):
        self.begin = self.mark()

    def finish(self, i):
        def hook(m, args, y):
            end = self.mark()
            sample = y.detach().flatten()[:4096].float()
            entry = dict(id=i, shape=list(y.shape), bytes=y.numel() * y.element_size())
            for mod in m.modules():
                if isinstance(mod, Attention):
                    entry["heat"] = mod.weights
            if y.requires_grad:

                def gradient(grad):
                    entry["grad"] = grad.detach().float().norm()

                y.register_hook(gradient)
            self.events.append((self.begin, end, sample, entry))

        return hook

    def collect(self):
        import numpy as np

        result = []
        for start, end, a, event in self.events:
            values = a.cpu().numpy()
            hist, edges = np.histogram(values, bins=32)
            event.update(
                ms=start.elapsed_time(end) if self.cuda else (end - start) * 1000,
                hist=hist.tolist(),
                bounds=[float(edges[0]), float(edges[-1])],
                mean=float(values.mean()),
                std=float(values.std()),
            )
            for k in ("heat", "grad"):
                if k in event:
                    event[k] = event[k].tolist()
            result.append(event)
        self.events.clear()
        return result


def execute(
    g,
    mode="Inference",
    batch=2,
    seq=32,
    steps=10,
    warm=3,
    device="CPU",
    precision="FP32",
    benchmark=False,
    profile=False,
    weights="",
    output="",
    emit=send,
):
    check_inputs(g, weights)
    if profile and on_wine():
        raise ValueError("PyTorch operator profiling requires native Windows or Linux")
    g = {**g, "nodes": order(g)}
    a = analyze(g, batch, seq)
    if a["train"] > 1.5e9 or sum(n["repeat"] for n in g["nodes"]) > 512:
        raise ValueError(
            "Prototype execution limit exceeded. Reduce widths, repeats or batch size."
        )
    cuda = device == "CUDA"
    if cuda and not torch.cuda.is_available():
        raise ValueError(
            "CUDA unavailable. Check NVIDIA driver and CUDA PyTorch build."
        )
    if (
        cuda
        and torch.cuda.get_device_capability()[0] == 12
        and "sm_120" not in torch.cuda.get_arch_list()
    ):
        raise ValueError(
            "Install a Blackwell-capable PyTorch wheel with sm_120 support (CUDA 12.8 or newer)."
        )
    if precision == "BF16" and cuda and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 unavailable")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    dev = device.lower()
    dtype = {"FP32": torch.float32, "BF16": torch.bfloat16}[precision]
    train = mode == "Training"
    gen = mode == "Generate"
    root = g["nodes"][0]
    vocab = root["config"].get("vocab")
    out = a["rows"][g["nodes"][-1]["id"]]["width"]
    if gen and (not vocab or out != vocab):
        raise ValueError("Generation needs embedding and matching vocabulary output")
    if any(n["config"].get("experts", 1) > 128 for n in g["nodes"]):
        raise ValueError("Prototype supports up to 128 experts per MoE")
    model = AtlasModel(g, custom)
    fingerprint = "seed 42"
    if weights:
        with open(weights, "rb") as file:
            fingerprint = hashlib.file_digest(file, "sha256").hexdigest()
        if weights.lower().endswith(".safetensors"):
            from safetensors.torch import load_file

            state = load_file(weights)
        else:
            state = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    model.to(device=dev, dtype=dtype).train(train)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001) if train else None
    data_rng = torch.Generator().manual_seed(7)

    def data():
        if vocab:
            x = torch.randint(vocab, (batch, seq), generator=data_rng)
            y = (x + 1) % out
        else:
            x = torch.randn(batch, seq, 64, generator=data_rng)
            y = x.argmax(-1) % out
        return x.to(dev) if vocab else x.to(dev, dtype), y.to(dev)

    x, y = data()
    vx, vy = data()

    def sync():
        if cuda:
            torch.cuda.synchronize()

    def loss(z, t):
        return F.cross_entropy(z.flatten(0, 1).float(), t.flatten())

    def step(inp, update):
        with torch.set_grad_enabled(update):
            if update:
                opt.zero_grad(set_to_none=True)
            z = model(inp)
            l = loss(z, y) if update else None
            if update:
                l.backward()
                opt.step()
            return z[:, -1].argmax(-1, keepdim=True) if gen else None, l

    # Exercise the actual training path, then restore the starting state.
    if train and warm:
        initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for _ in range(warm):
        step(x, train)
    if train and warm:
        model.load_state_dict(initial)
        opt.zero_grad(set_to_none=True)
        opt.state.clear()
        del initial
    sync()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    sensors = Sensors() if cuda else None

    def power():
        if not cuda:
            return None
        info = sensors.sample()
        uid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
        if uid and str(uid).lower().removeprefix("gpu-") == str(
            info.get("UUID")
        ).lower().removeprefix("gpu-"):
            return info.get("Power")

    recorder = None if benchmark else Recorder(model, cuda)
    if recorder and (
        len(g["nodes"]) > 128 or sum(n["repeat"] for n in g["nodes"]) > 128
    ):
        raise ValueError("Trace limited to 128 layer calls per step")
    hardware = torch.cuda.get_device_name(0) if cuda else cpu_name()
    emit(status=hardware)
    times = []
    losses = []
    tokens = []
    validation = []
    watts = []
    duration = 0
    operations = None if a["unknown"] else a["ops"]
    if profile:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if cuda:
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        profiler = torch.profiler.profile(
            activities=activities, profile_memory=True, with_flops=True
        )
        profiler.start()
    for i in range(steps):
        if cuda and (w := power()) is not None:
            watts.append(w)
        sync()
        start = clock()
        token, l = step(x, train)
        sync()
        elapsed = clock() - start
        times.append(elapsed)
        duration += elapsed
        if profile and i == min(steps, 3) - 1:
            profiler.stop()
            emit(
                profile=profiler.key_averages().table(
                    sort_by="self_cpu_time_total", row_limit=15
                )
            )
        if train:
            losses.append(l.item())
            if i == 0 or (i + 1) % 10 == 0 or i == steps - 1:
                with torch.no_grad():
                    model.eval()
                    if recorder:
                        events = recorder.collect()
                    validation.append([i + 1, loss(model(vx), vy).item()])
                    if recorder:
                        recorder.events.clear()
                    model.train()
            elif recorder:
                events = recorder.collect()
        elif recorder:
            events = recorder.collect()
        if gen:
            tokens.append(token[0].item())
            x = torch.cat([x[:, 1:], token], dim=1)
        if recorder or i % 10 == 0 or i == steps - 1:
            emit(
                step=i + 1,
                elapsed=duration,
                ops=operations,
                events=events if recorder else [],
                loss=losses[-1] if train else None,
                token=tokens[-1] if gen else None,
                speed=batch * (i + 1) * (1 if gen else seq) / duration,
            )
    if output:
        import os, tempfile
        from safetensors.torch import save_file

        with tempfile.NamedTemporaryFile(dir=Path(output).parent, delete=False) as tmp:
            pass
        try:
            save_file(
                {
                    k: v.detach().contiguous().cpu()
                    for k, v in model.state_dict().items()
                },
                tmp.name,
            )
            os.replace(tmp.name, output)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    duration = sum(times)
    rate = operations * steps / duration if operations is not None else None
    result = dict(
        name=g["name"],
        mode=mode,
        hardware=hardware,
        device=device,
        precision=precision,
        torch=str(torch.__version__),
        batch=batch,
        seq=seq,
        steps=steps,
        warm=warm,
        dataset=f"synthetic-v1/7/{vocab or 'features'}/{out}",
        weights=fingerprint,
        seconds=duration,
        ms=1000 * statistics.median(times),
        times=times,
        ttft=times[0] * 1000 if gen else None,
        tokens=tokens,
        tps=batch * steps * (1 if gen else seq) / duration,
        samples=batch * steps / duration,
        rate=rate,
        losses=losses,
        validation=validation,
        vram=torch.cuda.memory_allocated() if cuda else None,
        peak=torch.cuda.max_memory_allocated() if cuda else None,
        efficiency=rate / statistics.mean(watts)
        if rate and duration >= 1 and len(watts) > 1 and min(watts) > 0
        else None,
    )
    emit(result=result)
    return result


if __name__ == "__main__":
    try:
        execute(**json.loads(sys.stdin.readline()))
    except Exception as e:
        send(error=f"{type(e).__name__} · {e}")
        sys.exit(1)
