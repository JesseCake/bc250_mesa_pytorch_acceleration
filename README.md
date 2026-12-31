# PyTorch training on the AMD BC-250 via Vulkan

This shows how to train PyTorch models on the GPU of an AMD BC-250 (Cyan Skillfish, gfx1013, RDNA 1.5). It uses **stock upstream PyTorch** and a Vulkan backend called [torchvulkan](https://github.com/zainsharief/torchvulkan). There is no ROCm, no PyTorch fork and no custom PyTorch build.

The BC-250 has no official ROCm support, so in practice this is a "Vulkan-only" GPU. The same approach should work on other GPUs where Mesa's RADV Vulkan driver works but ROCm doesn't. I've only tested the BC-250.

## TL;DR

```bash
# 1. Check the Vulkan driver (RADV must list the BC-250)
./scripts/check-vulkan.sh

# 2. Create a venv with CPU-only torch + torchvulkan (pick a tested pairing)
./scripts/setup-venv.sh ~/.venvs/tv 2.16     # torch 2.16 + torchvulkan 0.3.3
./scripts/setup-venv.sh ~/.venvs/tv215 2.15  # torch 2.15 + torchvulkan 0.3.2

# 3. Use it
source ~/.venvs/tv/bin/activate
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json
python tests/smoke.py                         # device info + correctness check
TORCHVULKAN_STRICT=1 python tests/train_bench.py
```

In your own code it's the usual PyTorch device pattern:

```python
import torch, torchvulkan
model = model.to("vulkan")
x = x.to("vulkan")
```

## Faster torchvulkan for the BC-250 (fork)

Stock torchvulkan works on the BC-250, but its fast kernels assume cooperative-matrix hardware this GPU doesn't have. My fork, [JesseCake/torchvulkan](https://github.com/JesseCake/torchvulkan) (`main`), adds work aimed at GPUs like this one. None of it is BC-250-specific, and the changes are being offered upstream in pieces.

Measured on this board with Stable Diffusion 1.5 (fp16 UNet, rank-32 LoRA, batch 2, 512×512):

| | CPU (fp32, 12 threads) | torchvulkan 0.3.3 | fork |
|---|---|---|---|
| UNet forward + backward | 21.0 s | 1.60 s | **0.89 s** |
| LoRA training step | — | 1.91 s | **0.88 s** |
| Denoising step (image generation) | — | 353 ms | **236 ms** |
| VAE decode | — | 379 ms | **343 ms** |
| [panorama-dream](https://github.com/JesseCake/panorama_dream): 40-update LoRA training | — | 2.02 s/update | **0.92 s/update** |
| panorama-dream: 20-step image | — | 8.3 s | **6.3 s** |

Training losses match stock torchvulkan (update 40: 0.0501 on both). The fork's UNet results are as close to the CPU's fp32 results as stock's are.

What changed:

- **CPU and GPU overlap.** Stock torchvulkan waited for the GPU after every batch of work, so the CPU and GPU took turns. This was the largest single gain.
- **Optimizer and gradient clipping as a few kernels.** AdamW and `clip_grad_norm_` ran one or more kernels per parameter tensor (about 8,500 per step for a LoRA). They now run in a handful of dispatches.
- **Matmul kernels without cooperative matrices:**
  - a register-tiled fp32 kernel and a packed-fp16 kernel, which accumulates in fp32;
  - K-splitting for short, deep products, including ones with a bias;
  - a narrow tile for LoRA-rank products.
- **Attention:**
  - the packed fp16 kernels now cover any head size that's a multiple of 8, up to 128 (SD 1.5 uses 40, 80 and 160);
  - the backward kernel no longer stalls on shared-memory bank conflicts.
- **Tuning cache:** a saved choice is now re-timed when any kernel it chose among changes. Before, upgrading could leave you on a slow, stale choice without any warning.
- **Smaller wins:** convolution, pooling, reductions and batch norm, plus emulated bf16.

### Building the fork

There are no prebuilt wheels, so build it into the venv you'll use. You need:

- Python 3.11+;
- a C++20 compiler (tested with g++ 15);
- CMake 3.18+;
- the Vulkan headers and `glslc` (Ubuntu: `libvulkan-dev glslc`);
- [Slang](https://github.com/shader-slang/slang/releases), with `slangc` on `PATH` (tested with 2026.24.2).

torch has to be in the venv before the build: torchvulkan compiles against it. Build without pip's build isolation, so it uses your CPU-only torch rather than downloading the CUDA one.

```bash
# Slang: unpack a release and put its bin/ on PATH
export PATH=$HOME/opt/slang/bin:$PATH

git clone --recursive https://github.com/JesseCake/torchvulkan
python3 -m venv ~/.venvs/tvfork
~/.venvs/tvfork/bin/pip install "torch==2.16.0" --index-url https://download.pytorch.org/whl/cpu
~/.venvs/tvfork/bin/pip install scikit-build-core setuptools_scm ninja
~/.venvs/tvfork/bin/pip install --no-build-isolation ./torchvulkan

export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json
~/.venvs/tvfork/bin/python tests/smoke.py
```

A full build compiles every shader, which takes a while. To build once and install the result into several venvs, use `pip wheel --no-deps --no-build-isolation -w dist ./torchvulkan` instead of the `pip install` line, then `pip install dist/torchvulkan-*.whl` in each venv. Each venv needs the same torch version the build used.

### Using it with panorama-dream

panorama-dream's `./setup.sh --backend vulkan` installs stock torchvulkan 0.3.3 into its venv. To switch that venv to the fork, install torch 2.16.0 (setup.sh already does) and the build tools into it, then build the fork into it. The example uses panorama-dream's default venv, `.venv` in its folder; if you used `--venv DIR`, use that path instead.

```bash
cd ~/panorama-dream
export PATH=$HOME/opt/slang/bin:$PATH
.venv/bin/pip install scikit-build-core setuptools_scm ninja
.venv/bin/pip install --no-build-isolation --no-deps --force-reinstall ~/torchvulkan   # your clone of the fork
.venv/bin/python -c "import torchvulkan; print(torchvulkan.__version__)"               # 0.3.4.dev..., not 0.3.3
```

Then run panorama-dream as usual (`.venv/bin/python -m panorama_dream --device vulkan ...`). The first training run or image at a new size takes about a minute longer than usual while it tunes kernels and compiles shaders. The results are cached in `~/.cache/torchvulkan`, so later runs start at full speed.

To go back to stock: `.venv/bin/pip install --force-reinstall --no-deps torchvulkan==0.3.3`.

## What was actually needed on this board

Short answer: **almost nothing BC-250-specific.** torchvulkan worked unmodified. Here's what mattered:

### 1. A Mesa RADV driver that supports the BC-250

The GPU has to show up as a real RADV device:

```
deviceName = AMD BC-250 (RADV GFX1013)
driverInfo = Mesa 26.0.3-1ubuntu1
apiVersion = 1.4.335
```

Tested with Mesa 26.0.3 (Ubuntu 26.04 package). Older Mesa versions are untested here. Community reports put first BC-250 support at Mesa 25.1, with 25.3+ recommended. torchvulkan needs Vulkan 1.3 or newer.

### 2. Point the Vulkan loader at RADV only (`VK_DRIVER_FILES`)

```bash
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json
```

There are two reasons:

- **llvmpipe trap.** Mesa also installs `llvmpipe`, a Vulkan driver that runs entirely on the CPU. It *does* advertise `VK_KHR_cooperative_matrix`, so a plain `vulkaninfo | grep cooperative` looks as if the GPU supports it when it doesn't. A backend could also end up training on llvmpipe without telling you. Restricting the loader to RADV rules both out.
- **Get the filename right.** On Ubuntu 26.04 the file is `radeon_icd.json`, not `radeon_icd.x86_64.json` (other distros use that name). With a wrong path the loader finds no driver, and torchvulkan fails with:
  ```
  RuntimeError: torchvulkan [ERROR]: Failed to initialize Vulkan with error code -9.
  ```
  (-9 = `VK_ERROR_INCOMPATIBLE_DRIVER`.) Check `ls /usr/share/vulkan/icd.d/`.

### 3. Match the torch version to torchvulkan exactly

torchvulkan is a compiled C++ extension (it plugs into PyTorch's `PrivateUse1` device slot), so each release is built against one specific torch minor version:

| torchvulkan | torch pin | Linux wheels | Tested on BC-250 |
|---|---|---|---|
| 0.3.3 (2026-12-18) | `>=2.16.0,<2.17` | cp311–cp315 | ✅ torch 2.16.0 |
| 0.2.2 – 0.3.2 | `>=2.15.0,<2.16` | cp311–cp315 | ✅ torch 2.15.0 + 0.3.2 |
| 0.2.0a2 – 0.2.1 | `>=2.10.0` (loose) | cp310–cp314 | ❌ not tested |

The 0.2.0/0.2.1 releases have a loose pin, so pip will pull the newest torch, which very likely won't match the build. Pin both versions explicitly.

### 4. Install CPU-only torch

The default `pip install torch` on Linux pulls in several GB of CUDA libraries you can't use. Use the CPU wheel index:

```bash
pip install "torch>=2.16,<2.17" --index-url https://download.pytorch.org/whl/cpu
pip install torchvulkan==0.3.3
```

torchvulkan provides the GPU; torch's own CPU build is all it needs underneath.

### 5. No cooperative matrix, and it still works

torchvulkan's fastest matmul, conv and attention kernels use `VK_KHR_cooperative_matrix`. RADV only exposes that on RDNA3 (GFX11) and later, so **the BC-250 doesn't get it**. torchvulkan falls back to its non-cooperative-matrix GPU kernels, which still run on the GPU, not the CPU. With `TORCHVULKAN_STRICT=1` (any CPU fallback becomes an error), everything below ran without errors.

### 6. GPU clock governor (speed, and correct results)

The BC-250 needs a userspace GPU clock governor to reach full clocks. This board runs [cyan-skillfish-governor-smu](https://github.com/filippor/cyan-skillfish-governor/tree/smu). It ramps from 500 to its cap within about 150 ms of the GPU getting busy, and held its 2000 MHz cap for a full 2-minute training run (see below). Training works without it, but I didn't measure how much slower stock clocks are.

**Check its voltage, especially with all 40 compute units on.** At the governor's default 960 mV at 2000 MHz, this board gave rare wrong results with nothing in the logs: about 3 in 110,000 operations on the fork, and stock torchvulkan gave a wrong result too when repeating image generation. After raising 2000 MHz to 1000 mV and 1850 MHz to 970 mV, the same tests found none. [How I found it, the settings and a test you can run](https://github.com/JesseCake/hermes_supernova_bc250#rare-wrong-results-finding-a-gpu-voltage-fault) are in my BC-250 setup guide.

## Results

Setup: Ubuntu 26.04, kernel 7.0.0, Mesa 26.0.3 RADV, Python 3.14.4, GPU clock capped at 2000 MHz by the governor. torchvulkan reports ~10.7 GB (9.9 GiB) of device memory (this board boots with `amdgpu.gttsize=14750 ttm.pages_limit=3959290 ttm.page_pool_size=3959290`, which affects how much shared memory the GPU can use).

### Strict-mode training (`tests/train_bench.py`)

Every test ran with `TORCHVULKAN_STRICT=1`: no CPU fallback anywhere.

| Model | torch 2.16 / tv 0.3.3 | torch 2.15 / tv 0.3.2 | CPU (fp32, 6C/12T) |
|---|---|---|---|
| MLP 6M params, batch 256, fp32 | 8.8 ms/step | 10.6 ms/step | 53 ms/step |
| MLP, fp16 autocast | 14.0 ms/step | 13.3 ms/step | — |
| CNN (3× conv+BN, 64×64, batch 64), fp32 | 30.1 ms/step | 30.1 ms/step | 151–167 ms/step |
| CNN, fp16 autocast | 31.5 ms/step | 31.3 ms/step | — |

Losses fall as expected (the MLP memorizes its fixed batch).

### Raw GEMM throughput (`tests/gemm_bench.py`)

| n×n | fp32 | fp16 |
|---|---|---|
| 1024 | 3.9 TFLOPS | 6.7 TFLOPS |
| 2048 | 5.4 TFLOPS | 8.2 TFLOPS |
| 4096 | 5.7 TFLOPS | 7.9 TFLOPS |

fp16 is only about 40% faster than fp32 without cooperative matrix, so fp16 autocast barely helps small models (and adds `GradScaler` overhead).

### Sustained transformer training (`tests/gpt_soak.py`)

A 33.7M-parameter GPT (8 layers, d=512, 8 heads, seq 256, batch 16, vocab 8192) in fp32 with AdamW, run for 2 minutes:

- **~449 ms/step, ~9,100 tokens/s**, steady for the whole run (same on torch 2.15)
- Per step: ~155 ms forward, ~275 ms backward, ~22 ms optimizer, which is about 2 TFLOPS effective
- GPU held **2000 MHz throughout**, 91–102 W, temperature 72 → 77 °C and still rising slowly at the end, below the governor's 85 °C throttle point

Per-op costs (`tests/op_profile.py`, fwd+bwd, B=16, T=256, D=512): Linear 512→2048 8.7 ms, causal SDPA 3.3 ms, LayerNorm 0.8 ms, embedding 1.4 ms. The vocab projection + cross-entropy at V=8192 costs 51 ms, which is the single most expensive op.

### Thermals

The raw GEMM benchmark drew 150 W and hit 85 °C (edge sensor) within about 5 seconds at 2000 MHz. Real training keeps the GPU less busy (about 95 W), and stayed under 80 °C in 2 minutes. Longer runs, and boards with the 40-CU unlock, may run into the throttle point. Watch it with `tools/gpu_sample.py`.

## Gotchas

- **The first run of a new model is slow.** RADV compiles shaders on first use, and the first 10 s of the GPT run averaged 2.6 s/step. Shaders are cached on disk, so later runs start at full speed immediately.
- **`torch.compile`**: torchvulkan doesn't support the default inductor backend. Use eager mode or `backend="aot_eager"` (not tested here).
- **bf16**: `torchvulkan.is_bf16_supported()` returns True, but the device properties report `has_bf16=False`, so it's probably emulated. Not benchmarked.
- **Check for silent CPU fallback** with `TORCHVULKAN_STRICT=1` whenever you try a new model.
- **onnxruntime has no Vulkan execution provider**, so ONNX-based parts of a pipeline (for example, openWakeWord feature extraction) still run on the CPU. Its WebGPU provider (Dawn, which uses Vulkan on Linux) might work but is untested.

## Where this could go

A cheap mining board can now train an image model and paint video with it. This is what that shows so far, and what might come next.

### What works today

Measured on one BC-250 with all 40 compute units on, using the [fork](#faster-torchvulkan-for-the-bc-250-fork) and [panorama-dream](https://github.com/JesseCake/panorama_dream):

| Job | Result |
|---|---|
| Train a Stable Diffusion 1.5 style LoRA from 9 photos | 1800 updates in about 30 minutes |
| GPU memory while training (batch of 2, 512×512) | about 10 GB |
| Paint 15 seconds of video at 512×512 | about 50 minutes |
| The same at 896×512, which is much sharper | about 90 minutes |

It ran for hours at 80-86 °C without crashing, but only gave dependable results once the [GPU voltage was raised](#6-gpu-clock-governor-speed-and-correct-results).

### Memory is the next limit, not speed

The board has 16 GB for everything. Linux sees about 15 GB of it, and the training job above uses nearly 13 GB in total. These would free some up on a single board, cheapest first. **None has been tried here yet:**

- **Gradient checkpointing** recalculates parts of each step instead of storing them. It usually saves a lot of memory and costs perhaps a third more time.
- **A batch of 1 with gradient accumulation** has the same effect on learning as a batch of 2, one tile at a time.
- **8-bit frozen weights.** Only the LoRA needs full precision while training. torchvulkan may not support the formats this needs.

### What might fit

Estimates, not tests:

| Model | Making pictures | Training a LoRA |
|---|---|---|
| Stable Diffusion 1.5 | works | works |
| SDXL at 1024×1024 | should fit | tight; would need checkpointing |
| Flux and other ~12B models | only heavily quantised, and very slow | not on one board |

### More than one board

These boards are cheap enough to own two, and there are three quite different ways to use them:

| Approach | What you gain | Catch |
|---|---|---|
| **A whole job on each** (one trains, one renders) | twice the work done | none, and it works today |
| **Same model on both, averaging what they learn** | speed | a LoRA like ours shares about 76 MB per step. On gigabit Ethernet that takes about 0.7 s, against 0.9 s for the step itself. Sharing every 4 steps might reach about 1.7× |
| **Half the model on each** | **memory: about 30 GB between them** | the boards take turns, so it isn't faster. Only a few MB crosses the network each time, so gigabit may be enough |

The last one is the interesting one, as it's how big models could run on very cheap hardware. It isn't possible out of the box: `torch.distributed` is still on [torchvulkan's to-do list](https://github.com/zainsharief/torchvulkan#readme). A training script could pass the data between boards through the CPU by hand, using PyTorch's Gloo networking, which is included in the CPU build of PyTorch used here.

llama.cpp can already split a language model over two machines with its RPC backend. I [tried it with a Jetson](https://github.com/JesseCake/hermes_supernova_bc250#things-i-tried-that-didnt-pay-off): it worked, but was slower than a smaller model on one board.

### Good next steps

1. Add gradient checkpointing to a real trainer and measure the memory it saves.
2. Try SDXL: pictures first, then a LoRA.
3. Split a model by hand over two boards and see what the network really costs.
4. Run the [repeat test](https://github.com/JesseCake/hermes_supernova_bc250#rare-wrong-results-finding-a-gpu-voltage-fault) on more boards. Mine is only one, and nobody knows how common the voltage problem is.

## Not tested

- torch < 2.15 / torchvulkan < 0.3.2
- Mesa older than 26.0.3
- Runs longer than 2 minutes, large models, multi-hour thermals
- Stock GPU clocks (without the governor), or the stock 24-CU vs unlocked 40-CU configuration (this board runs a CU manager service, but its CU count wasn't confirmed)
- Other torchvulkan alternatives (mistrjirka/pytorch-vulkan, asemptote/torch-vulkan, pytorch_dlprim via OpenCL)

## Files

| Path | What it does |
|---|---|
| `scripts/check-vulkan.sh` | Checks the RADV ICD, device name, Vulkan version, cooperative-matrix status |
| `scripts/setup-venv.sh` | Creates a venv with a tested torch + torchvulkan pairing |
| `tests/smoke.py` | Prints device properties and checks a matmul against the CPU |
| `tests/train_bench.py` | MLP + CNN training, fp32/fp16, Vulkan vs CPU |
| `tests/gemm_bench.py` | Square GEMM TFLOPS, fp32/fp16 |
| `tests/gpt_soak.py` | Sustained GPT training for N seconds, logs ms/step |
| `tests/op_profile.py` | Per-op fwd/bwd timings for transformer building blocks |
| `tools/gpu_sample.py` | Logs GPU clock / power / temperature from hwmon |

To log clocks during a run:

```bash
python3 tools/gpu_sample.py 130 0.5 > clocks.log &   # 130 s at 0.5 s intervals
TORCHVULKAN_STRICT=1 python tests/gpt_soak.py 120
```
