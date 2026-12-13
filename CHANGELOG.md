# Release notes

## 0.4.0 · Developer preview

- Train with gradient accumulation, activation checkpointing, LoRA, early stopping, Lion and Adafactor.
- Compare validation loss after bypassing a layer or masking an attention head.
- Probe batch sizes, benchmark PyTorch SDPA and queue local benchmark jobs.

The Windows x64 package is unsigned and includes a CPU runtime. Extract the entire ZIP before opening Atlas Forge.exe. GPU execution requires a separate compatible PyTorch installation. See the [user guide](README.md) for limitations and [security guidance](SECURITY.md) before opening external models.

## Earlier previews

- 0.3.4 added modded-nanoGPT Mini and a combined Muon and AdamW recipe.
- 0.3.2 and 0.3.3 introduced nanoGPT Mini, Muon, SGD and the nanoGPT AdamW preset.
- 0.3.1 added autosave recovery and resource controls.
- 0.3.0 introduced Workbench, checkpoint training and model conversion.
- 0.2.0 introduced local MCP tools, dataset selection and ternary weights.
- 0.1.0 introduced Studio, Trace, benchmarking and Windows packaging.
