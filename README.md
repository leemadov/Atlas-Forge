# Atlas Forge · Atlas AI

A local PySide6 architecture editor, PyTorch runner, trace viewer and benchmark lab. Python 3.12 recommended. No service, account or network is needed after dependency installation.

[Install from source](#install-from-source) · [First session](#first-session) · [Release notes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## See Atlas Forge in action

![Atlas Forge moves from the Studio graph through a recorded inference trace](docs/media/trace-demo.gif)

The GIF replays two CPU inference steps on synthetic data. Trace shows the selected layer, sampled activations, attention heatmaps and measured layer timings.

| Architecture Studio | Atlas Trace | Training Workbench |
| --- | --- | --- |
| [![Editable Atlas Mini graph in Studio](docs/media/studio.png)](docs/media/studio.png) | [![Attention heatmap and layer timings in Trace](docs/media/trace.png)](docs/media/trace.png) | [![LoRA and microbatch settings in Workbench](docs/media/training.png)](docs/media/training.png) |

## Quick start

Clone the project and follow the [installation instructions](#install-from-source) for your operating system.

```sh
git clone https://github.com/leemadov/Atlas-Forge.git
cd Atlas-Forge
```

1. Open **Studio** and leave Atlas Mini on CPU with FP32 and synthetic data.
2. Select **Run** and open **Trace** to inspect activations and layer timings.
3. Change a layer in Studio and compare runs in **Benchmarks**. Keep input shape, precision and hardware fixed.

The compute counter estimates forward matrix operations per elapsed second. See [Reading measurements](#reading-measurements) before comparing hardware.

## License

Atlas AI publishes the source under the [MIT License](LICENSE). The Atlas AI logo and branding have separate terms. See [distribution notices](NOTICE.md) for branding, fonts, icons and bundled dependencies.

## Windows executable

Extract the entire Windows x64 CPU ZIP to a local folder before running **Atlas Forge.exe**. Keep the app and runtime directories beside it. Python and the CPU build of PyTorch are included. Run diagnostics.bat to test the packaged runtime. The package is unsigned. Verify its SHA-256 digest before running. For NVIDIA execution use the CUDA worker option below or install from source.

This is a developer preview for small local experiments. It has no production certification. Review [security and deployment](SECURITY.md) for restricted mode and storage. Set ATLAS_RESTRICTED=1 to prevent loading custom Python and require SafeTensors. The Windows archive has been exercised under Wine 10. Optional PyTorch operator profiling is disabled under Wine because the profiler can hang on exit. Normal Trace capture works independently. Native Windows and NVIDIA validation are separate checks.

## Training and research tools in 0.4.0

Workbench → Memory controls local training. In Studio set the effective batch size first. Set Microbatch size to split that batch into smaller chunks, weighting each loss by its sample count before a single optimizer step. Zero uses the whole batch. The last chunk may be smaller. Activation recomputation trades additional backward computation for reduced saved activations. Trace still retains diagnostic samples. Validation runs full batches. Architecture estimates and the prototype safety limit remain based on full batches.

For LoRA, attach trusted dense weights, choose a rank from 1 to 128 and train. All built-in projection layers receive adapters with unit scaling. Other weights freeze. Checkpoints retain adapters, optimizer and base model. Models → Train & save weights merges adapters for ordinary inference. Rank zero disables LoRA. This build has no QLoRA. The FLOPS estimate is unavailable with LoRA or recomputation because the graph count excludes their extra operations.

Early stopping counts validation checks without a strictly lower loss. Validation runs on the first, every tenth and last requested step. Zero disables stopping. Stopping retains the last weights and resets patience on a new invocation including resume. The ETA uses timed steps only. Lion uses 0.9 and 0.99 momentum coefficients with no weight decay. Adafactor uses PyTorch defaults with the selected learning rate.

Enable SDPA for benchmarks to let PyTorch choose an available attention backend. Trace uses explicit attention for heatmaps. Memory controls are local worker options. The distributed driver rejects them.

Workbench → Research offers inference ablation. Select a shape-preserving layer in Studio to measure loss with its output replaced by its input. For attention, choose a zero-based head and mask its contribution before the output projection. Both interventions apply across repeats. Ablation uses identical weights and validation data and still executes the underlying computation. Batch search uses a binary search up to 512 within the static budget, with one warmup and two measured full-batch steps per probe. It checks CUDA peak allocation when available. This is a short feasibility test, not a guarantee of long-run stability. CPU budget checks use estimates.

### Local job queue

Use trusted job files. Run `python atlas_cli.py queue queue.json` with a file such as

```json
{"jobs":["baseline.json","candidate.json"],"seconds":3600}
```

Generate individual jobs using `python atlas_cli.py template baseline.json` or export benchmark manifests. Paths are relative to the working directory. The queue runs each benchmark in a separate restricted worker, saves successful reports and a summary to a new queue.runs directory, and ranks by validation loss. Use comparable jobs. An optional vram_mib filters the ranking after measurement. Set gpu_memory in each CUDA job for an allocator cap. Queue jobs cannot specify checkpoint, output, operation or profile_path. Use a fresh queue filename for another run. This CLI queue is intended for benchmarking, not saving trained weights.

### Remaining work

- Training research still includes NorMuon, Sophia, optimizer plugins, quantized adapters and distillation.
- Architecture research still includes MLA, Mamba, hybrid blocks, shared experts, multi-token prediction, adaptive exits, configurable RoPE scaling, native BitNet kernels and reusable subgraphs.
- Further Trace work includes interactive token paths, deeper neuron and training diagnostics, memory fragmentation and native kernel views.
- Hardware work includes offloading, torch.compile, verified hardware-specific low precision and FlashAttention dispatch, electricity costing and tuning recommendations.
- Desktop tooling still includes an editor, terminal, visual project history, remote management, plugin management, online model and dataset browsing and unattended recovery.
- Predict and bounded search remain experimental. A general autonomous optimizer and isolated kernel development environment are unavailable.

## modded-nanoGPT in 0.3.4

For a small local example, open Models → modded-nanoGPT Mini, select Sample text and set Settings → Traced steps to 10. Under Workbench → Train choose **modded-nanoGPT**, set Horizon to 10 and click Start training. Use batch 2, sequence length 32, seed 42, FP32 and no clipping. To train another architecture, select the same optimizer on a graph with hidden matrices.

The preset adapts the [October 2024 distributed Muon run](https://github.com/KellerJordan/modded-nanogpt/tree/master/records/track_1_short/2024-10-17_DistributedMuon) to local PyTorch. It uses AdamW with betas (0.9, 0.95) for embeddings, output and nonmatrix parameters, and Nesterov Muon with momentum 0.95 for hidden matrices. Both use zero weight decay. The base learning rate defaults to 0.0036. Muon gets half the base rate before PyTorch's match_rms_adamw scaling, giving a multiplier of 0.1 times the square root of the larger matrix dimension. Warmdown holds the rate for the first 3650/5100 of the horizon and then decreases it linearly to zero. Set Horizon to the total intended training length including steps after resume.

The editable Mini model uses four ModGPT blocks with rotary positions, QK normalization, squared ReLU, zero-initialized residual projections and causal attention. Atlas uses separate token and output weights, a trainable final RMSNorm, byte tokens and PyTorch's Muon implementation. The upstream speedrun's full training stack and performance claims do not apply. DDP is supported. FSDP is unavailable for Muon. Use the Windows package or a PyTorch build providing torch.optim.Muon.

For CLI jobs use `"preset": 5` and `"optimizer": "modded-nanoGPT"`. MCP accepts `"graph": "modded-nanoGPT Mini"` and the same optimizer name. The original nanoGPT architecture, nanoGPT AdamW recipe and standalone Muon remain independently selectable.

## nanoGPT optimizer preset in 0.3.3

Choose **Workbench → Train → Optimizer → nanoGPT (AdamW)** for any architecture, including Sparse Experts. This implements the [original nanoGPT parameter grouping](https://github.com/karpathy/nanoGPT/blob/master/model.py) and [optimizer defaults](https://github.com/karpathy/nanoGPT/blob/master/train.py). AdamW uses betas (0.9, 0.95), with 0.1 weight decay on rank-two and higher tensors including embeddings, and zero decay on vectors and scalars. Selecting the optimizer sets the editable base learning rate to 0.0006. Atlas schedules, clipping and training duration remain independent. Regular AdamW and Muon are separate choices. The nanoGPT Mini architecture is optional.

Set `"optimizer": "nanoGPT (AdamW)"` in a CLI training manifest or MCP training call. The same preset supports DDP and local checkpoint resume. FSDP flattens the parameters, so use DDP to preserve rank-based grouping.

## Models and optimizers in 0.3.2

In Models, load **nanoGPT Mini** or **Sparse Experts**. Select Sample text or a local dataset, open Workbench → Train, select an optimizer and click Start training. Use Benchmarks in Training mode for controlled comparisons. For a CLI job set `"preset": 4` (nanoGPT Mini) or `"preset": 3` (Sparse Experts), `"mode": "Training"` and `"optimizer": "Muon"`. MCP run_model and start_training accept the model name and optimizer.

- **nanoGPT Mini** is a small Atlas implementation inspired by nanoGPT. It uses byte tokens, learned absolute positions, four independent pre-norm causal Transformer blocks with four heads, GELU, final LayerNorm and an untied output. The default context is 256. Adjust Position → Context alongside the input sequence length. Upstream nanoGPT training scripts and checkpoint formats are separate.
- **Sparse Experts** routes each token to two of four experts. Change MoE → Experts and Top in Studio. Top-1 now uses the selected probability from a full softmax so the router receives gradients. This changes top-1 outputs relative to earlier releases. Higher K uses normalized selected logits. No auxiliary balancing loss is applied.
- **AdamW** remains the default. **Muon** uses torch.optim.Muon for hidden 2-D parameters with match_rms_adamw scaling, plus AdamW for embeddings, the output block and other parameter shapes. Both use the same scheduled base learning rate. Use a build with torch.optim.Muon (included in the Windows CPU runtime). DDP supports Muon, FSDP does not. **SGD** uses Nesterov momentum 0.9. Checkpoints require matching optimizers. Compare optimizers with independent runs, selecting suitable learning rates for each.

## Saving and resource settings in 0.3.1

**Save** (Ctrl+S) writes the architecture and canvas layout to the current Atlas JSON file. The first save asks for a filename. **Save As** (Ctrl+Shift+S) creates a separate copy and switches to it. A dot marks unsaved edits. If the file changed on disk, Save opens the file picker again. Closing or switching architectures asks what to do with pending edits.

**Settings → Autosave recovery copies** writes a separate local JSON draft every 60 seconds by default (5–3600 seconds). After an interruption use **Settings → Recover draft** and save the recovered graph somewhere permanent. Saving or explicitly discarding edits clears the active session draft. Old interrupted sessions remain in the recovery folder until manually removed. Treat those files as private project data. Graphs can contain custom module paths. Weights, training state and dataset contents are separate.

**Resource limits** apply to subsequent local PyTorch runs and benchmarks. GPU compute target (1–100%) adds idle time after synchronized CUDA steps including warm-up and validation. At 50%, each step is followed by a pause of approximately its duration. Bursts can reach full utilization. Setup, other applications and separate distributed jobs are outside the target. CUDA memory cap (1–100%) limits PyTorch allocator memory as a fraction of visible device memory. CUDA contexts and external allocations are outside this limit. Both default to 100%. The Windows CPU runtime requires a CUDA worker to use these settings. Paced results include delays and omit energy efficiency because sparse power samples could mislead. CPU threads controls PyTorch intra-op parallelism. Sensor interval changes live polling frequency from 100 to 5000 ms.

## Workbench in 0.3

**Train.** Choose the optimizer, learning rate, constant, cosine, linear or step decay, schedule horizon, seed and optional gradient norm clipping. In Settings set the number of steps to run. The horizon is measured in total optimizer steps. Linear and cosine rates reach zero at the horizon. Set Checkpoint to a new SafeTensors path for periodic and final atomic saves. Checkpoints include the model, optimizer state, step, random states and a signature of the graph and data settings. For continued training, detach initial weights, restore the same graph and settings and select Resume. Steps now means additional steps. Clear both paths before starting an unrelated run. Checkpointing applies to traced training. Benchmarks start independently.

**Data.** Inspect the selected dataset, filter lines of UTF-8 text to a new file, set the validation batch count or train a local byte-level BPE tokenizer or SentencePiece BPE model. Select the resulting tokenizer.json or .model explicitly. A tokenizer applies to text and prompts. Pre-tokenized JSON and SafeTensors retain their original IDs. Set the embedding and output dimensions to cover the vocabulary. Training uses the selected number of trailing validation batches. Each extra validation batch requires another batch × sequence positions. Accuracy and cross-entropy are computed on the held-out positions. Perplexity is exp(loss) for token models. It is a causal language metric only when the graph is causal and targets are next-token labels.

**Play.** Attach trained weights, use a matching tokenizer and type a prompt. Temperature zero enables greedy decoding. Otherwise sampling uses temperature and top K. An optional second SafeTensors file lets you compare the same architecture at different checkpoints. Reported top probabilities come from the original output distribution. The context rolls at the configured sequence length. Benchmark steps determine generation length. Untrained presets produce arbitrary outputs.

**Research.** Predict estimates batch and sequence limits under a memory budget using static FP32 costs, then times three pilot steps where feasible. Durations extrapolate the median. Energy is omitted unless usable power samples are available. These are estimates, not allocation guarantees. Optimize measures three learning rates. Research tries applicable grouped attention, local windows and shared repeats. Architecture changes require fresh weights. Compare graph computes deltas in parameters, work, memory and layer configurations. Benchmarks stores trials with accuracy, validation loss, perplexity and configuration differences. Traced runs include instrumentation overhead. Restore graph takes a recorded architecture back to Studio. Manifest saves a headless job. Reselect files, including the tokenizer, as needed, and retain the dataset and weight fingerprints. A manifest is a reproducibility aid, not a replacement for a checkpoint.

**Export.** ONNX uses fixed input sizes, with a separate exporter process and structural validation. MoE ONNX is unsupported. GGUF targets the supported Llama graph with a compatible SentencePiece model and FP32 tensors. Verify tokenizer metadata and generation in your target runtime before deployment. Load compatible local Hugging Face Llama config.json from Models, then attach the complete, unsharded model.safetensors and select tokenizer.json or a SentencePiece model. No hosted model downloads or repository code execution are involved. Large foundation models, arbitrary architectures and sharded pretrained weights remain outside the preview.

### Precision, calibration and Trace

Use the projection format menu globally or change Weights in the selected layer's Inspector. Binary, ternary, INT2/4/8, FP4 E2M1 and FP8 E4M3 use quantize/dequantize operations and straight-through gradients. FP16 is a separate CUDA inference precision. Hardware instruction rates and native FP4 throughput are not inferred. State space implements a learned stable diagonal recurrence. Local attention operates in disjoint causal windows, without cross-window keys. The MoE router selects top-K experts per token.

Export can pack projections as two-bit ternary codes and per-row scales. GPTQ and AWQ use small reference implementations for symmetric INT4 post-training calibration. They use up to four batches and up to 64 rows per invocation, with input widths capped at 1024. GPTQ uses damped inverse-Hessian error propagation. AWQ searches channel scales by reconstruction error. Only reached projections are packed. The output is an Atlas SafeTensors layout, not a third-party GPTQ or AWQ checkpoint. Reattach it with Dense selected to avoid applying another quantizer. Ordinary loading expands compressed codes into floating-point weights.

An experimental Triton CUDA inference path is available in a compatible external PyTorch environment with Triton installed. Set ATLAS_PACKED_CUDA=1, choose Ternary and run inference. The worker packs eligible weights and checks each projection against a reference once before timing. Supports bias-free projections with width up to 8192. It uses a direct packed dot product. CPU interpreter testing does not establish GPU compatibility, speed or numerical behavior. No acceleration claim is made.

Trace can display sampled neurons, output gradients, per-head entropy, expert assignment counts, output tensor sizes and CUDA allocator snapshots. Select the heatmap head under Workbench → Export before a run. Local attention reports its last window. Neuron samples are the first 128 flattened values. Non-finite checks on recorded samples and gradients can identify numerical failures. Allocated bytes are device-wide PyTorch snapshots, not per-layer allocations. With advanced profiling enabled, set a timeline path to save a Chrome/Perfetto trace of the first three steps. Compare recordings from Export. For roofline analysis supply real profiler values in JSON with device, precision, peak_flops, bandwidth_bytes_s and a kernels array containing name, operations, dram_bytes and seconds. Use one device and a precision-matched peak. The limiting roof is a theoretical bound, not a diagnosis of actual hardware stalls.

### Headless jobs and collaboration

From source run the following commands. In the portable distribution use runtime/python.exe and app/atlas_cli.py in place of python and atlas_cli.py.

```sh
python atlas_cli.py template job.json
python atlas_cli.py inspect job.json
python atlas_cli.py run job.json --output results.json
python atlas_cli.py trace job.json --output recording.trace.json
python atlas_cli.py compare job.json --other another.json
python atlas_cli.py run job.json --workspace team-runs --name experiment-01
```

The Python entry point is atlas_cli.run(job, trace=False). Jobs accept worker.execute settings. Use trusted manifests only. The optional CLI workspace stores uniquely named reports and activity.jsonl. Govern access with filesystem permissions. This log is editable and no centralized roles, authentication or tamper-resistant auditing are provided. The version command creates a Git commit of one specified JSON file. The plugin command accepts --extension and calls the trusted local module's analyze_job(job). Extensions run with full user permissions and are blocked in restricted mode.

For CPU DDP try `torchrun --standalone --nproc-per-node=2 distributed_train.py job.json`. Use CUDA with one process per GPU for NCCL. Add --fsdp for CUDA sharding. Set a global batch divisible by world size. This driver supports training with optional final output weights only. The ssh command accepts a remote manifest path and --host for a trusted SSH host with Atlas Forge installed in the remote working directory. The slurm command submits an existing job via sbatch. These are explicit remote operations and do not stage files. Run them only on authorized infrastructure. Dockerfile provides a restricted headless CLI entry point. Build with `docker build -t atlas-forge .`, mount input manifests read-only and use --network none for offline runs. GPU, cluster and container deployment require separate validation.


## Picking a dataset

The top toolbar applies to Run and Benchmarks. Select **Synthetic**, **Sample text** or **Open dataset…**. Local files stay on this machine. A model project saves its ternary setting, while dataset selection lasts for the current session. Benchmark history records a SHA-256 fingerprint and weight mode, so renamed files still compare correctly and changed contents trigger a warning.

- **Sample text** is a bundled repeating byte sequence for quick checks.
- **.txt** uses UTF-8 bytes as token IDs with next-byte targets. Start with Atlas Mini or another token model with at least 256 embedding and output entries.
- **.json** accepts a flat array of nonnegative integer IDs with next-token targets. Inputs must fit the embedding vocabulary and targets must fit the output width.
- **.safetensors** accepts exactly two tensors named inputs and targets. Use int64 [N] inputs for token models or floating-point [N,64] for the feature MLP. Targets are int64 [N] class IDs already aligned with the inputs. No automatic shift is applied.

Each training or inference step consumes batch × sequence positions, cycling through complete batches in order. The final complete batch is reserved for validation. For next-token prediction the split excludes a boundary position to prevent target overlap. Supply at least 2 × batch × sequence + 2 positions for text or JSON, or 2 × batch × sequence rows for SafeTensors. Generation takes the first batch as its prompt. Loading and transfers are outside timed steps. The file limit is 64 MiB, or 8 MiB for JSON. For larger datasets use a representative subset.

## Ternary weights and NVIDIA

Choose **Ternary** next to the dataset selector. Built-in linear projections, including attention and expert routing, use per-output-row mean absolute scales. Forward coefficients are rounded and clipped to −1, 0 or +1, then multiplied by those scales. Gradients use a straight-through estimator. Embeddings, normalization and custom modules retain their original computation. Checkpoints retain floating-point master weights. Use the same ternary setting when reloading. Exported Python preserves the setting.

CPU and CUDA use standard PyTorch operations. Matrix multiplication still runs in FP32 or BF16. The experimental opt-in Triton path is described above. No speedup is guaranteed. Timing includes weight quantization. FLOP estimates remain dense forward matrix equivalents and exclude quantization.

The Windows package includes a CPU runtime. To use an existing CUDA installation with the EXE, set ATLAS_CUDA_PYTHON to the absolute path of a trusted python.exe **before launch**. This external worker environment needs a compatible PyTorch CUDA build, numpy, psutil, nvidia-ml-py and safetensors. For example, from PowerShell in the extracted folder run

```powershell
$env:ATLAS_CUDA_PYTHON = "C:\envs\atlas-cuda\Scripts\python.exe"
& $env:ATLAS_CUDA_PYTHON -c "import torch; print(torch.cuda.is_available(),torch.cuda.get_arch_list())"
& ".\Atlas Forge.exe"
```

Select CUDA, Ternary and Training in the toolbar. For RTX 5070 verify that sm_120 is listed. Source installations already running in a CUDA environment can select CUDA directly. The same override applies to MCP CUDA requests.

## Local Model Context Protocol server

The server runs over stdio without a network listener. The client starts a separate process, independent of the GUI. A Windows client configuration for a package extracted to C:\Tools\Atlas Forge is shown below. Replace both paths to match your installation. For source installations use the virtual environment's python and the repository's atlas_mcp.py.

```json
{
  "mcpServers": {
    "atlas-forge": {
      "command": "C:\\Tools\\Atlas Forge\\runtime\\python.exe",
      "args": ["-B", "-X", "utf8", "C:\\Tools\\Atlas Forge\\app\\atlas_mcp.py"]
    }
  }
}
```

By default only the four presets, synthetic data and sample text are available. Append pairs of arguments such as `"--dataset", "corpus=C:\\data\\training.txt"`, `"--graph", "experiment=C:\\models\\graph.json"` or `"--checkpoint", "trained=C:\\models\\trained.safetensors"` to args. Only register trusted inputs. Tools accept aliases, never arbitrary client file paths. No custom Python is permitted. MCP does not save weights or add runs to desktop history. Enable --allow-jobs for background training. Pass --graph-output with an existing directory to allow new graph files. Persistence is off by default.

| Tool | Purpose |
| --- | --- |
| catalog | List allowed aliases |
| inspect_graph | Validate a graph and inspect shapes and costs |
| export_pytorch | Return standalone Python source |
| hardware | Sample local telemetry |
| run_model | Run inference, training or generation with optional trace summaries and diagnostics |
| create_variant | Register a new validated graph in memory, optionally saving under an approved directory |
| compare_graphs | Compare two graph aliases |
| start_training | Launch an ephemeral training job with --allow-jobs |
| training_status | Poll, cancel or forget a background job |

Example arguments for run_model using built-in data

```json
{"graph":"Atlas Mini","dataset":"sample","mode":"Training","device":"CPU","ternary":true,"steps":3,"trace":true}
```

Use trace=false for timing comparisons. MCP runs are serialized and limited to 180 seconds, 100 steps, 10 warm-ups, batch size 64, sequence length 1024, 512 MiB estimated training footprint and 256 recorded calls per trace. Review what the connected MCP client sends to its own model provider before exposing project information.

## Install from source

From the extracted folder on Linux run

```sh
python3 -m venv .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
./run.sh
```

On Windows use PowerShell

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run.bat
```

For NVIDIA use a current driver and replace the CPU wheel command with the [PyTorch installer](https://pytorch.org/get-started/locally/) command for your driver. RTX 5070 requires Blackwell support including sm_120, available in CUDA 12.8 or newer compatible builds. Select CUDA in the toolbar. Monitoring uses NVML physical GPU 0. Execution uses the first CUDA-visible device. If visibility is remapped these can differ. Power efficiency requires matching UUIDs.

Run tests with the virtual environment's Python and `-m unittest -v`. The desktop test uses offscreen Qt by default. Set QT_QPA_PLATFORM=xcb to check a Linux desktop. The CUDA test skips on CPU-only machines.

## First session

1. Open Atlas Mini. Select a block and change its inspector values. Attention uses KV heads equal to query heads for MHA, one for MQA and an intermediate divisor for GQA. Repeat applies a layer multiple times. Share weights reuses one module.
2. Double-click a component to insert after selection, or drag to a free position. Drag a bottom port onto another block to replace its input. Residual accepts a main input followed by a skip input. Right-click to disconnect. Wheel zooms, background drag pans, Ctrl+0 fits, Ctrl+Z undoes and Ctrl+Shift+Z redoes. The graph needs a single source and sink. Cycles are rejected.
3. Choose Inference, Training or Generate and press F5. Trace shows recorded calls. Pause freezes the viewer while execution continues. Click a block to inspect its nearest captured call. Replay advances at 220 ms per call. Live follows the stream and can skip ahead. Stop terminates the worker. Trace JSON contains samples and can be reopened locally.
4. Use Benchmarks to test the current architecture. Choose warm-up and timed step counts. Ctrl-select results to compare, with up to five curves visible. Dots show validation loss. Export all results as CSV or JSON. Results and preferences live under ~/.atlas-forge or ATLAS_HOME.
5. Save your graph with Ctrl+S. Models → Train & save weights writes a SafeTensors checkpoint. Attach it explicitly for later runs. Runs otherwise start from seed 42. Edits clear attached weights. Exported Python provides AtlasModel() and requires only PyTorch. Token inputs have shape [batch, sequence] and dtype long. Continuous inputs have shape [batch, sequence, 64].

## Model compatibility

- Import version 1 graph JSON, Atlas Python exports or an explicit top-level nn.Sequential assignment. The source reader parses literals without running code. Sequential supports Embedding, bias-free Linear with explicit bias=False, LayerNorm(width), GELU, ReLU and SiLU. Other Python programs are unsupported.
- Import local standard Llama config.json for supported Llama graphs. RoPE uses theta 10000 and RMSNorm epsilon 1e-6. A compatible local tokenizer and unsharded SafeTensors weights can be selected separately. Checkpoints must match Atlas state dictionary names and dimensions. Prefer SafeTensors. PyTorch .pt and .pth state dicts use weights_only=True. Use trusted files because malformed data can exhaust resources.
- A Custom node accepts a trusted local Python file defining build(width) returning a shape-preserving nn.Module. Each run requests authorization. It has full user permissions. Cost estimates and standalone export are unavailable for custom code.
- Prototype limits include 128 calls per traced step, 512 calls per benchmark step, 128 experts per MoE and 1.5 GB estimated FP32 training footprint for local runs. Estimates do not guarantee available memory. Large configurations can still be inspected and exported.

## Reading measurements

- The counter is estimated model work per elapsed second. It counts two FLOPs per multiply-add in projections, router, selected experts and full attention score/value products. Elementwise, lookup, softmax, normalization, backward and optimizer operations are excluded. Training divides this forward-only estimate by whole-step time. These numbers do not measure silicon instructions. GPU utilization never enters the formula.
- The display eases toward the cumulative rate of the current run. Last retains the completed or interrupted sample. Click the number for full digits. Hardware groups session totals and peak observed cumulative rates by device and requested precision. Warm-ups and validation are excluded. BF16 can include FP32 operations. Direct hardware FLOPS, theoretical comparison and bandwidth remain unavailable without an appropriate CounterProvider backend.
- Static memory is a rough FP32 budget for parameters and modeled activations. Training adds gradients and two AdamW moments. Active parameters are per token. Shared copies are counted once. Complexity varies sequence length at fixed widths. CUDA memory in benchmarks is PyTorch allocated and peak allocated bytes. Trace shows tensor output bytes per call. The hardware view shows system-wide sensors.
- The Synthetic preset uses deterministic synthetic inputs with a separate validation batch. Training repeats one batch for a small overfit check. Targets are token ID plus one modulo output width or the largest feature index. AdamW uses learning rate 0.001. Training warm-up restores initial weights and optimizer state. Generation greedily predicts token IDs with a fixed sliding context, no cache. TTFT is the first timed decode after warm-up. Tokens/s counts generated tokens for Generate and processed positions otherwise. Step durations use a monotonic clock with CUDA synchronization and exclude token window updates, validation and UI transport. Efficiency divides estimated throughput by sampled board power for matching devices with at least one second of timed work.
- Trace hooks affect timing. GPU layer intervals use CUDA events, CPU layers use a monotonic clock. Histograms sample the first 4096 values. Heatmaps show the first batch and selected head up to 64 × 64. Gradients are output L2 norms. Up to 2048 calls are retained. The optional profiler captures operator statistics for up to three steps. Benchmark mode disables tracing and profiling.

Inter and Lucide are distributed with their licenses under assets.


## Build and contribute

Use Python 3.12, uv 0.13.9 and Zig 0.13.0 on PATH. From a clean checkout run `python packaging/build.py` to build a portable x64 CPU release and SHA-256 file in dist. This downloads CPython and the versions listed in packaging/windows.lock. The Windows workflow builds the package, tests its embedded runtime and checks the actual GUI launcher. Verify results before promoting a build.

Please include a reproducible case and small regression test with fixes. Omit local settings, private models, credentials and benchmark databases. Source code is MIT licensed. See [NOTICE.md](NOTICE.md) for branding and third-party terms.
