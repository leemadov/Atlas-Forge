"""torchrun entry point for data-parallel Atlas training on a trusted cluster."""

import argparse, os, json
from atlas_cli import read_job
from graph import analyze
from schedules import rate, default_lr, default_schedule


def train(job, shard=False):
    if any(
        job.get(k) for k in ("microbatch", "lora_rank", "patience", "recompute", "sdpa")
    ):
        raise ValueError("Memory controls require a local worker")
    import torch
    import torch.distributed as dist
    from model import AtlasModel
    from forge_data import Batches
    from safetensors.torch import save_file
    from formats import load_state

    g = job["g"]
    cuda = job.get("device", "CPU") == "CUDA"
    rank = int(os.environ["LOCAL_RANK"])
    if shard and not cuda:
        raise ValueError("FSDP requires CUDA")
    if cuda:
        torch.cuda.set_device(rank)
    device = torch.device("cuda", rank) if cuda else torch.device("cpu")
    if any(job.get(k) for k in ("checkpoint", "resume", "profile", "operation")):
        raise ValueError("Distributed driver only supports final weight export")
    if job.get("mode") != "Training":
        raise ValueError("Expected Training manifest")
    dist.init_process_group("nccl" if cuda else "gloo")
    try:
        world = dist.get_world_size()
        batch, seq = job.get("batch", 2), job.get("seq", 32)
        if batch % world:
            raise ValueError("Global batch must be divisible by process count")
        costs = analyze(g, batch, seq)
        if costs["unknown"] or costs["train"] > 1.5e9:
            raise ValueError("Unsupported graph size or custom modules")
        torch.manual_seed(job.get("seed", 42))
        model = AtlasModel(g)
        if job.get("weights"):
            from safetensors.torch import load_file

            model.load_state_dict(load_state(load_file(job["weights"]), g))
        dtype = {"FP32": torch.float32, "BF16": torch.bfloat16}[
            job.get("precision", "FP32")
        ]
        model.to(device, dtype)
        if shard:
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

            model = FSDP(model, device_id=device)
        else:
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[rank] if cuda else None
            )
        from training import optimizers, set_rate

        name = job.get("optimizer", "AdamW")
        if shard and name == "nanoGPT (AdamW)":
            raise ValueError("nanoGPT needs original parameter dimensions. Select DDP.")
        if shard and name in ("Muon", "modded-nanoGPT"):
            raise ValueError("Muon requires unsharded matrices. Select DDP.")
        opts = optimizers(
            model if shard else model.module, name, job.get("lr", default_lr(name))
        )
        data = Batches(
            job.get("dataset", "synthetic"),
            batch,
            seq,
            g["nodes"][0]["config"].get("vocab"),
            costs["rows"][g["nodes"][-1]["id"]]["width"],
            "cpu",
            dtype,
            job.get("validation_batches", 1),
            job.get("tokenizer", ""),
        )
        for step in range(job.get("steps", 10)):
            x, y = [t.chunk(world)[dist.get_rank()].to(device) for t in data.get(step)]
            lr = rate(
                job.get("lr", default_lr(name)),
                job.get("schedule", default_schedule(name)),
                step,
                job.get("horizon", 100),
            )
            set_rate(opts, lr)
            model.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(
                model(x).float().flatten(0, 1), y.flatten()
            )
            loss.backward()
            if job.get("clip"):
                if shard:
                    model.clip_grad_norm_(job["clip"])
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), job["clip"])
            for opt in opts:
                opt.step()
            dist.all_reduce(loss.detach())
            if dist.get_rank() == 0:
                print(
                    json.dumps(dict(step=step + 1, loss=loss.item() / world)),
                    flush=True,
                )
        if job.get("output"):
            state = model.state_dict() if shard else model.module.state_dict()
            if dist.get_rank() == 0:
                save_file(
                    {k: v.cpu().contiguous() for k, v in state.items()}, job["output"]
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("--fsdp", action="store_true")
    args = p.parse_args()
    train(read_job(args.manifest), args.fsdp)
