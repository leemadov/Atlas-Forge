# Atlas Forge · Atlas AI

A local PySide6 architecture editor, PyTorch runner, trace viewer and benchmark lab. Python 3.12 recommended. No service, account or network is needed after dependency installation.

## Windows executable

Extract the entire Windows x64 CPU ZIP to a local folder before running **Atlas Forge.exe**. Keep the app and runtime directories beside it. Python and the CPU build of PyTorch are included. Run diagnostics.bat to test the packaged runtime. The package is unsigned. Verify its SHA-256 digest before running. For NVIDIA execution use the CUDA worker option below or install from source.

This is a developer preview for small local experiments. It has no production certification. Review [security and deployment](SECURITY.md) for restricted mode and storage. Set ATLAS_RESTRICTED=1 to prevent loading custom Python and require SafeTensors. The Windows archive has been exercised under Wine 10. Optional PyTorch operator profiling is disabled under Wine because the profiler can hang on exit. Normal Trace capture works independently. Native Windows and NVIDIA validation are separate checks.

## Picking a dataset

The top toolbar applies to Run and Benchmarks. Select **Synthetic**, **Sample text** or **Open dataset…**. Local files stay on this machine. A model project saves its ternary setting, while dataset selection lasts for the current session. Benchmark history records a SHA-256 fingerprint and weight mode, so renamed files still compare correctly and changed contents trigger a warning.

- **Sample text** is a bundled repeating byte sequence for quick checks.
- **.txt** uses UTF-8 bytes as token IDs with next-byte targets. Start with Atlas Mini or another token model with at least 256 embedding and output entries.
- **.json** accepts a flat array of nonnegative integer IDs with next-token targets. Inputs must fit the embedding vocabulary and targets must fit the output width.
- **.safetensors** accepts exactly two tensors named inputs and targets. Use int64 [N] inputs for token models or floating-point [N,64] for the feature MLP. Targets are int64 [N] class IDs already aligned with the inputs. No automatic shift is applied.

Each training or inference step consumes batch × sequence positions, cycling through complete batches in order. The final complete batch is reserved for validation. For next-token prediction the split excludes a boundary position to prevent target overlap. Supply at least 2 × batch × sequence + 2 positions for text or JSON, or 2 × batch × sequence rows for SafeTensors. Generation takes the first batch as its prompt. Loading and transfers are outside timed steps. The file limit is 64 MiB, or 8 MiB for JSON. For larger datasets use a representative subset.

## Ternary weights and NVIDIA

Choose **Ternary** next to the dataset selector. Built-in linear projections, including attention and expert routing, use per-output-row mean absolute scales. Forward coefficients are rounded and clipped to −1, 0 or +1, then multiplied by those scales. Gradients use a straight-through estimator. Embeddings, normalization and custom modules retain their original computation. Checkpoints retain floating-point master weights. Use the same ternary setting when reloading. Exported Python preserves the setting.

CPU and CUDA use standard PyTorch operations. Matrix multiplication still runs in FP32 or BF16. There is no packed ternary kernel, guaranteed memory saving or speedup. Timing includes weight quantization. FLOP estimates remain dense forward matrix equivalents and exclude quantization.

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

By default only the four presets, synthetic data and sample text are available. Append pairs of arguments such as `"--dataset", "corpus=C:\\data\\training.txt"`, `"--graph", "experiment=C:\\models\\graph.json"` or `"--checkpoint", "trained=C:\\models\\trained.safetensors"` to args. Only register trusted inputs. Tools accept aliases, never arbitrary client file paths. No custom Python is permitted. MCP does not save weights or add runs to desktop history.

| Tool | Purpose |
| --- | --- |
| catalog | List allowed aliases |
| inspect_graph | Validate a graph and inspect shapes and costs |
| export_pytorch | Return standalone Python source |
| hardware | Sample local telemetry |
| run_model | Run inference, training or generation with optional trace summaries |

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
- Import local standard Llama config.json for architecture only. RoPE uses theta 10000 and RMSNorm epsilon 1e-6. No remote code, tokenizer, pretrained weights or network calls. Checkpoints must match Atlas state dictionary names and dimensions. Prefer SafeTensors. PyTorch .pt and .pth state dicts use weights_only=True. Use trusted files because malformed data can exhaust resources.
- A Custom node accepts a trusted local Python file defining build(width) returning a shape-preserving nn.Module. Each run requests authorization. It has full user permissions. Cost estimates and standalone export are unavailable for custom code.
- Prototype limits include 128 calls per traced step, 512 calls per benchmark step, 128 experts per MoE and 1.5 GB estimated FP32 training footprint for local runs. Estimates do not guarantee available memory. Large configurations can still be inspected and exported.

## Reading measurements

- The counter is estimated model work per elapsed second. It counts two FLOPs per multiply-add in projections, router, selected experts and full attention score/value products. Elementwise, lookup, softmax, normalization, backward and optimizer operations are excluded. Training divides this forward-only estimate by whole-step time. These numbers do not measure silicon instructions. GPU utilization never enters the formula.
- The display eases toward the cumulative rate of the current run. Last retains the completed or interrupted sample. Click the number for full digits. Hardware groups session totals and peak observed cumulative rates by device and requested precision. Warm-ups and validation are excluded. BF16 can include FP32 operations. Direct hardware FLOPS, theoretical comparison and bandwidth remain unavailable without an appropriate CounterProvider backend.
- Static memory is a rough FP32 budget for parameters and modeled activations. Training adds gradients and two AdamW moments. Active parameters are per token. Shared copies are counted once. Complexity varies sequence length at fixed widths. CUDA memory in benchmarks is PyTorch allocated and peak allocated bytes. Trace shows tensor output bytes per call. The hardware view shows system-wide sensors.
- The Synthetic preset uses deterministic synthetic inputs with a separate validation batch. Training repeats one batch for a small overfit check. Targets are token ID plus one modulo output width or the largest feature index. AdamW uses learning rate 0.001. Training warm-up restores initial weights and optimizer state. Generation greedily predicts token IDs with a fixed sliding context, no cache. TTFT is the first timed decode after warm-up. Tokens/s counts generated tokens for Generate and processed positions otherwise. Step durations use a monotonic clock with CUDA synchronization and exclude token window updates, validation and UI transport. Efficiency divides estimated throughput by sampled board power for matching devices with at least one second of timed work.
- Trace hooks affect timing. GPU layer intervals use CUDA events, CPU layers use a monotonic clock. Histograms sample the first 4096 values. Heatmaps show the first batch and first head up to 64 × 64. Gradients are output L2 norms. Up to 2048 calls are retained. The optional profiler captures operator statistics for up to three steps. Benchmark mode disables tracing and profiling.

Inter and Lucide are distributed with their licenses under assets.


## Build and contribute

Use Python 3.12, uv 0.13.9 and Zig 0.13.0 on PATH. From a clean checkout run `python packaging/build.py` to build a portable x64 CPU release and SHA-256 file in dist. This downloads CPython and the versions listed in packaging/windows.lock. The Windows workflow builds the package, tests its embedded runtime and checks the actual GUI launcher. Verify results before promoting a build.

Please include a reproducible case and small regression test with fixes. Omit local settings, private models, credentials and benchmark databases. Source code is MIT licensed. See [NOTICE.md](NOTICE.md) for branding and third-party terms.
