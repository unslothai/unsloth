# Optional inference engines

Unsloth can install and run vLLM or SGLang for local text and image chat. Installation
is opt-in. Select a model, open its run settings, and choose **Inference engine**.
Choose **Install engine** to install and load the selected model. Selecting **Default** returns
to Unsloth's normal backend. Remembered model settings include the engine choice.

**Settings > System > Inference engines** provides installation, cancellation,
repair, removal, and restoration of the previous installation. Unload the model
before changing an installed engine. Installation continues if the panel closes;
if it closes before installation finishes, use **Load model** when you return.
Removing an engine keeps downloaded models and the shared package cache.
Installation progress appears in the shared download panel and returns after
refreshing the page. It shows live package-manager output and expandable details.
Model settings show a brief installation status and a cancel action, without
duplicating the progress bar or live log.
The progress bar stays indeterminate because the installer does not report reliable
byte totals; Unsloth does not invent a percentage, transfer speed or ETA.

## Initial support

This experimental profile requires Linux x86_64, glibc 2.34 or newer, an NVIDIA
GPU with compute capability 8.0 or newer, and driver 580 or newer; vLLM also runs on
AMD GPUs (see [AMD GPUs](#amd-gpus)). It uses
the model's standard chat template and each engine's native model loaders.
Select one or more GPUs in the model settings. With multiple GPUs, choose
**Multi-GPU mode**:

- **Tensor parallel** splits computations within model layers. This is the default
  for existing settings. Unsloth checks head and layer dimensions before unloading
  the current model.
- **Pipeline parallel** places different layers on each GPU. It can reduce
  communication overhead on systems without NVLink. Layer allocation follows the
  engine's default partition; Unsloth does not automatically balance unequal cards.
- **Replicas (data parallel)** distributes requests across GPU workers. Dense
  models need a full model copy and cache on each GPU. Native vLLM data parallelism
  can shard MoE experts across workers, so these are not independent full replicas
  for every architecture.

All selected devices must satisfy the hardware requirements. The engine validates
model and quantization support for the selected mode. These modes use one machine;
combined tensor/pipeline/data configurations are not exposed.
Text and vision architectures are validated by the selected engine. Individual
models can still exceed available memory or require unsupported kernels.

OpenAI chat requests support client-owned tool calls, streamed arguments and tool-result
history. Unsloth can also execute its existing built-in and MCP tools through the
shared approval and execution flow. Native output parsers are selected from the
model's Jinja template syntax; Unsloth does not replace the template. Models with
unrecognized tool syntax remain available for ordinary chat. The pinned SGLang
version can return multiple calls even with `parallel_tool_calls: false`.
Legacy completions and Anthropic endpoints retain their existing GGUF requirement;
exact token counting for tool-enabled prompts is not available.

Structured output (`response_format`) and continuing a cut-off reply are served by the
engine; a reply cut off mid-thought cannot be resumed. LoRA adapters, audio/video input
and reasoning controls are outside this profile. Custom model code uses the
existing trust-remote-code consent setting. Multi-node serving (one model across two or
more machines, for example two DGX Sparks) is not part of this release; every mode above
runs on one machine.
Engine servers honor Unsloth's VRAM budget, capped by the most constrained
selected GPU's measured free-memory fraction, with at least 512 MiB left per GPU for driver allocations.
GPU memory is not treated as a single pool: each device must fit its own shard
and runtime allocations. Training evicts them before allocating
GPU memory. Startup includes model downloads and kernel compilation and can take
several minutes. The UI reports phases without inventing progress percentages.

The load API accepts `engine_parallelism`: `tensor` (default), `pipeline` or `data`.
The selected mode spans `gpu_ids`; the other parallel dimensions stay at one.
For example, `{"engine": "vllm", "gpu_ids": [0, 1], "engine_parallelism": "pipeline"}`
uses two pipeline stages with tensor parallel size one. With one selected GPU, all
parallel sizes are one and the saved mode is retained for later multi-GPU loads.

The existing `tensor_parallel` request switch remains a GGUF setting. Optional
engine load and status responses report `engine_parallelism`, selected GPU IDs,
and whether tensor parallelism is actually active. Remembered model settings and
API auto-loads preserve mode and GPU order. Changing either requires reloading.

## Precision and images

The existing model settings include a **Precision** selector for optional engines:

- **Model default** lets the engine detect the checkpoint's dtype or stored
  quantization, including compatible AWQ, GPTQ, FP8 and BitsAndBytes checkpoints.
- **BF16** and **FP16** choose a 16-bit dtype for an unquantized checkpoint.
- **4-bit** converts an unquantized checkpoint with BitsAndBytes in vLLM
  tensor/data modes, or TorchAO in vLLM pipeline mode and SGLang.
- **INT8** uses the engines' native TorchAO weight-only conversion.
- **FP8** uses vLLM's TorchAO weight-only conversion. SGLang uses native FP8
  conversion on Ada and newer GPUs, or TorchAO weight-only conversion on Ampere.

Available kernels depend on the model and GPUs. Prequantized checkpoints use
**Model default** and are not requantized. Prequantized BitsAndBytes models cannot use
tensor parallelism in these pinned engines. SGLang also cannot split these
prequantized weights across pipeline stages; use replicas or an unquantized
checkpoint with on-load 4-bit conversion instead. Other combinations use the
native loader and retain its model-specific constraints. FP8 conversion on Ampere GPUs and SGLang prequantized BitsAndBytes INT8
use eager execution because their compiled paths are incompatible with these
pinned dependencies. Conversion can need more memory during loading
than the final model occupies. A dependency profile change shows **Update engine**
before loading from the picker.

The load API accepts `engine_precision`: `auto`, `bf16`, `fp16`, `int4`, `int8` or
`fp8`. Remembered settings and status responses preserve the value. Existing API
clients that explicitly send `load_in_4bit: true` without `engine_precision` select
4-bit conversion. Changing precision requires a reload.

Vision models accept text-only chat and OpenAI `image_url` content parts, including
multiple images and images on earlier turns. Unsloth forwards the original image
bytes to the engine, fetching remote URLs itself with the same limits as other backends. The selected model determines its image and context limits.

## Environment and cache design

Engines run in their own processes from environments under the Unsloth home's
`engines` directory. Unsloth never imports engine packages into its own Python
process. Compiler caches, including Triton, are scoped to each engine profile, model,
precision, context and GPU selection to avoid reusing incompatible kernels.
The committed requirements profiles lock versions and wheel hashes for Python 3.13 (the ROCm
lock: Python 3.12).
Each engine has one locked release per PyTorch build it can share, newest first:

| Engine | Release | PyTorch | Lock |
|---|---|---|---|
| vLLM | 0.35.0 | 2.14.1 (CUDA 13.0) | `vllm-linux-cu130-torch214.txt` |
| vLLM | 0.30.0 (fallback) | 2.13.0 (CUDA 13.0) | `vllm-linux-cu130-torch213.txt` |
| vLLM | 0.26.0 | 2.11.0 (CUDA 13.0) | `vllm-linux-cu130.txt` |
| SGLang | 1.0.0 | 2.14.1 (CUDA 13.0) | `sglang-linux-cu130-torch214.txt` |
| SGLang | 0.5.20 (fallback) | 2.13.0 (CUDA 13.0) | `sglang-linux-cu130-torch213.txt` |
| SGLang | 0.5.17 | 2.11.0 (CUDA 13.0) | `sglang-linux-cu130.txt` |
| vLLM on AMD | 0.34.0 | 2.13.0 (ROCm 10.0, bundled) | `vllm-linux-rocm100.txt` |
| vLLM on AMD | 0.30.0 | 2.12.0 (ROCm 7.2) | `vllm-linux-rocm723.txt` |
| vLLM on Apple Silicon (vllm-metal 0.36.0.post1) | 0.36.0 | 2.14.0 | `vllm-macos-metal.txt` |

Unsloth installs the release built on its own PyTorch, so a new install (torch 2.14.1), an earlier
one on torch 2.13 and an existing default install (torch 2.11) all share. Any other PyTorch
(2.10, 2.12, 2.14.0, a CUDA 12 build) gets the release marked fallback in a complete isolated
environment, since no locked release is built on it. Windows hosts install the fallback release
inside WSL.

vLLM 0.35.0 declares `torch==2.14.0`; its lock overrides that to 2.14.1 (a patch release with the
same ABI, checked by a real install and generation on a GPU), the torch SGLang 1.0.0 requires,
so one Unsloth torch serves both engines. The release lists `torch` under `overrides`, and the
install check accepts the overridden pin only for that package.
`security-floors.constraints` lists the lowest versions a lock may name (Pillow, aiohttp, Starlette and
others with critical or high advisories). A shared engine does not reuse an older copy of Unsloth's.
SGLang 1.0.0 declares `pillow<13` because its Rust server copies how Pillow 12 resizes. That server is off
by default and Unsloth never starts it, so the lock overrides the cap to Pillow 13.
vLLM 0.35.0 is built with CUDA 13.2. Its FlashAttention 2 kernels ship sm_80 code plus PTX, so a
Hopper or Blackwell GPU compiles that PTX at run time, which needs an R595 (CUDA 13.2) or newer
driver. With an older driver on such a GPU, Unsloth installs the fallback release (vLLM 0.30.0,
isolated) instead; Ampere and Ada GPUs share vLLM 0.35.0 from driver 580.

FlashInfer 0.7 publishes its prebuilt kernels as one wheel per GPU architecture, which
`flashinfer-kernels.json` does not describe yet, so the vLLM 0.35.0 environment compiles
FlashInfer's kernels on its first launch, as before prebuilt kernels were installed.

The engines cannot share Unsloth's site-packages: they pin Transformers and other
packages at versions Unsloth does not use, and they conflict with each other. They
can share its interpreter, PyTorch and CUDA libraries. When Unsloth runs Python 3.13
and its torch, together with the Triton and NVIDIA packages torch loads, is exactly
the version an engine is locked to, the engine environment uses Unsloth's
interpreter and holds only the locked packages Unsloth lacks or has at another
version. A `.pth` file adds Unsloth's site-packages after the engine's own, so the
engine's pins win and multiprocessing workers see the same packages. A CUDA library torch accepts as a range (nvjitlink)
only has to satisfy every locked package's requirement. Otherwise, for example with
another torch version or CUDA build, the engine gets a complete isolated environment
from the newest lock.

A shared environment records the Unsloth packages it was checked against. If a
Unsloth update changes any of them, or the Python version, the engine reports an
available update, refuses to load until it is repaired, and cannot be rolled back
to an environment built on the old packages. Repair reuses cached downloads.

Installation uses the shared uv cache, honoring `UV_CACHE_DIR` when configured.
Otherwise it reuses the installer's recorded cache path, with Unsloth's own cache
as the fallback.
Copy-on-write clones allow identical cached files to share storage on supporting
filesystems; uv falls back to copies elsewhere. Environments do not hardlink
mutable files into Unsloth's Python environment. Existing installations may use
different Torch or CUDA builds, or may not retain cached wheels, so no fixed disk
savings are promised. Model downloads use Unsloth's configured Hugging Face cache.

An exclusive file lock protects installation and removal across Unsloth processes.
Running engines hold shared leases. A staged environment must pass dependency,
CUDA import and server entry-point checks before an atomic active marker changes.
The dependency check runs in the engine's interpreter, so it covers both layers of a
shared environment: every locked package must resolve to its locked version, with
its requirements met.
Failed or cancelled installations preserve the prior marker. A successful repair
keeps one previous environment for restoration. Explicitly restoring an older
profile allows model loading while still offering the pinned update. That choice
survives restart and failed repairs; a successful update replaces it. Interrupted
jobs are reported after restarting Unsloth.

Servers bind to loopback with a random port and authentication key. Unsloth owns
their process trees, startup cancellation, health checks, streaming cancellation
and GPU handoff. These engines participate in the local model lifecycle. They
are not entries in the external provider registry.

Engine adapters own command lines and startup phases; the orchestrator remains
the source of resident-model state. HTTP response cleanup is shared with the
external OpenAI transport. A bounded async bridge provides synchronous streaming
to the orchestrator without letting a slow consumer buffer unlimited output.
Children are spawned through Unsloth's process-lifetime thread so they survive
the short-lived thread that requested their start.

Controls use the shared Select, Switch and Settings components. New copy lives in the
translation catalog, with explicit English fallback for untranslated locales.

SGLang uses Triton attention and PyTorch sampling in this profile so its default
FlashInfer JIT path does not require a matching system CUDA toolkit. Runtime
executables such as Ninja are resolved from the engine environment first, then from
Unsloth's environment for a shared engine.
For tensor parallelism, SGLang probes GPU peer access and falls back to its
standard collective when peer access is unavailable. Its equal-free-memory
guard is disabled for these managed groups: Unsloth checks every GPU, and SGLang
sizes its cache from the minimum available memory across ranks. This allows
cards with different memory capacities without treating their VRAM as a pool.

## AMD GPUs

vLLM runs on AMD GPUs from vLLM's own ROCm builds. SGLang stays NVIDIA only. Unsloth picks a
ROCm build when its own PyTorch is a ROCm build, or on Linux when the kernel lists an AMD GPU and
no NVIDIA driver is loaded. Which one depends on `/opt/rocm`:

- ROCm 7.2 or a newer 7.x release there (and always in WSL, whose guest gets ROCm 7.2): vLLM 0.30.0
  with the PyTorch 2.12 vLLM publishes for ROCm 7.2 (`vllm-linux-rocm723.txt`). That PyTorch links
  the host's ROCm.
- Anything else, including no ROCm at all: vLLM 0.34.0 with its PyTorch 2.13 for ROCm 10.0
  (`vllm-linux-rocm100.txt`). That PyTorch preloads ROCm 10.0 from the `rocm-sdk-*` wheels in the
  same environment, so `/opt/rocm` is unused. vLLM 0.34 publishes ROCm 10.0 builds only.

On Linux the host needs:

- x86_64 and glibc 2.39 or newer for the ROCm 7.2 build (`manylinux_2_39`, as on Ubuntu 24.04),
  2.35 or newer for the ROCm 10.0 build (its Triton is `manylinux_2_35`, as on Ubuntu 22.04).
- For the ROCm 7.2 build only: ROCm's math libraries in `/opt/rocm` (MIOpen, rocBLAS, hipBLASLt,
  RCCL and the rest), plus Open MPI 4 and libnuma, which that PyTorch also links
  (`libopenmpi3t64 libnuma1` on Ubuntu 24.04).
- A C compiler: Triton builds its HIP driver module when the engine first compiles a kernel.
- Access to `/dev/kfd` (the `render` and `video` groups).
- A GPU whose gfx target vLLM's ROCm kernels are built for: gfx90a, gfx942, gfx950, gfx1100,
  gfx1101, gfx1150, gfx1151, gfx1200 or gfx1201. Unsloth reads the target the GPU presents to
  PyTorch, so an `HSA_OVERRIDE_GFX_VERSION` in Unsloth's environment applies to the engine too.

The engine always gets an isolated environment on a uv-managed CPython 3.12: vLLM publishes its
ROCm build for CPython 3.12 only, and Triton compiles against the interpreter's `Python.h`, which a
distribution's Python lacks without its `-dev` package. Its device mask sets `HIP_VISIBLE_DEVICES`
and `CUDA_VISIBLE_DEVICES` to the same ids (vLLM refuses a mismatch), translated through an
inherited `ROCR_VISIBLE_DEVICES`. The memory budget comes from the engine's own PyTorch instead of
nvidia-smi. Model default, BF16, FP16, INT8 and FP8 work. 4-bit conversion and prequantized
BitsAndBytes checkpoints are refused before the resident model unloads, because vLLM's ROCm build
has no BitsAndBytes.

On Windows the engine runs in Unsloth's WSL distro, as on NVIDIA, on one AMD GPU. Installing it
also installs ROCm 7.2.1 from AMD's apt repository into the distro, plus AMD's prebuilt WSL
packages from `ROCm/librocdxg` v1.2.2: `rocdxg-roct`, the HSA runtime's bridge to the Windows
driver over `/dev/dxg`, and `rocdxg-amd-smi-lib`, through which vLLM detects the GPU. The apt key
and both packages are pinned by sha256. The AMD Windows driver must expose the GPU to WSL. The
engine runs with `HSA_ENABLE_DXG_DETECTION=1`, `LD_LIBRARY_PATH=/opt/rocm-wsl/lib` and
`ROCPROFILER_REGISTER_ENABLED=0`: rocprofiler-sdk, which vLLM's PyTorch links, aborts HIP start-up
without the KFD sysfs topology that WSL lacks. The pool HIP reports under WSL is the dedicated
memory plus a share of the host's RAM, and allocations past what the host can back stall rather
than fail, so Unsloth budgets a discrete card against its dedicated memory and an APU against its
dedicated memory plus 80% of the RAM Windows reports available. When Windows reports neither, the
budget falls back to the WSL VM's available memory, and the load is refused when that cannot be
read either. This was measured on one Strix Halo machine.

## Custom FastFlowLM runtimes

Studio normally provisions FastFlowLM automatically. To use a local runtime on
Windows or Linux x86-64, set either of these in the environment that starts
Studio, then enable the NPU in the app.

- `UNSLOTH_LEMONADE_ARCHIVE` takes the absolute path to a Lemonade embeddable
  archive for the current platform (`.zip` on Windows or `.tar.gz` on Linux).
  Studio uses that build's FastFlowLM download settings.
- `UNSLOTH_FLM_NPU_BIN` takes the absolute path to an extracted
  `flm.exe` or `flm`. Keep its companion files beside it. Use a Lemonade build
  that supports an external FastFlowLM binary, supplying its archive with the
  first option if needed.

For an explicitly configured runtime, Studio checks NPU availability and backend
readiness with Lemonade and lets it download the models. Unset both variables
and restart Studio to return to automatic provisioning.

## AMD ONNX (OGA) models on the NPU

On Windows with an XDNA 2 NPU, the NPU list also shows AMD's ONNX Runtime GenAI
models from Lemonade's `ryzenai-llm` recipe, next to the FastFlowLM ones. They are
AMD's Ryzen AI 1.9 builds (`amd/<name>_rai_1.9.0_npu`) and run on the NPU alone.
The `*-Hybrid` models of Ryzen AI 1.7, which generate on the integrated Radeon GPU,
left Lemonade's catalog; a custom Lemonade archive that still has them lists them.
Models downloaded for Ryzen AI 1.7 need a new download.

They need Studio's private Lemonade server. Where Studio runs FastFlowLM directly
(the default on supported hosts), set `UNSLOTH_NPU_LEMONADE=1` in the environment
that starts Studio, or use a custom Lemonade archive as above. Lemonade downloads them
from Hugging Face into `oga` under the Studio home: `ryzenai-server` opens no path of
260 characters or more, and their file names are long. The first load of one
installs Lemonade's pinned `ryzenai-server`. FastFlowLM's advanced settings
don't apply to them, and Auto context leaves the context to Lemonade's default.
Lemonade's `*-CPU` ONNX builds aren't listed, since GGUF already covers the CPU.
The engine is Windows only, so these models don't show up on Linux.

## Maintaining profiles

Run from the repository root using uv. Seed each output file with `uv pip freeze`
from a default Unsloth install first: uv prefers versions already in the output file,
which keeps each engine's own layer small.

```sh
cd studio/backend/requirements/engines
for lock in vllm-linux-cu130-torch214 vllm-linux-cu130-torch213 vllm-linux-cu130 sglang-linux-cu130-torch214 sglang-linux-cu130-torch213 sglang-linux-cu130; do
  overrides=""
  [ -f $lock.overrides ] && overrides="--overrides $lock.overrides"
  uv pip compile $lock.in --python-version 3.13 --python-platform x86_64-manylinux_2_34 --index-url https://pypi.org/simple --refresh --generate-hashes --excludes $lock.excludes --constraints security-floors.constraints $overrides -o $lock.txt
  python engine_compat.py $lock
done
```

The ROCm locks resolve vLLM's own index beside PyPI; their hashes pin every file, whichever index
serves it:

```sh
uv pip compile vllm-linux-rocm723.in --python-version 3.12 --python-platform x86_64-manylinux_2_39 --extra-index-url https://wheels.vllm.ai/rocm/0.30.0/rocm723 --generate-hashes --constraints security-floors.constraints -o vllm-linux-rocm723.txt
python engine_compat.py vllm-linux-rocm723
uv pip compile vllm-linux-rocm100.in --python-version 3.12 --python-platform x86_64-manylinux_2_35 --extra-index-url https://wheels.vllm.ai/rocm/0.34.0/rocm100 --generate-hashes --constraints security-floors.constraints -o vllm-linux-rocm100.txt
uv pip compile vllm-linux-rocm100.build.in --python-version 3.12 --python-platform x86_64-manylinux_2_35 --generate-hashes -o vllm-linux-rocm100.build.txt
python engine_compat.py vllm-linux-rocm100
```

AMD publishes the `rocm` package (PyTorch's `rocm_sdk` loader) only as an sdist, so the ROCm 10.0
install builds that one package from its hash-pinned sdist with the hash-pinned setuptools in
`vllm-linux-rocm100.build.txt`; every other package stays wheels only.

The Apple Silicon lock pins both projects' GitHub release wheels by URL:

```sh
MACOSX_DEPLOYMENT_TARGET=15.0 uv pip compile --no-config vllm-macos-metal.in --python-version 3.12 --python-platform aarch64-apple-darwin --generate-hashes --constraints security-floors.constraints --override vllm-macos-metal.overrides -o vllm-macos-metal.txt
python engine_compat.py vllm-macos-metal
```

Keep each lock's torch, torchvision, torchaudio and CUDA pins equal to the Unsloth
install it serves, or no installation can share them. `engine_compat.py` also records
each wheel's download size, which the install prompt shows. SGLang's excludes file drops `outlines`,
whose `outlines-core` pin has no Python 3.13 wheel; SGLang only imports it for
`--grammar-backend outlines`. Every lock drops `nvidia-cutlass-dsl-libs-cu12`: CUTLASS DSL loads the newest
CUDA flavour the driver runs, and the engines require driver 580 (CUDA 13).

`engine_releases.py status` lists the newest stable vLLM and SGLang release built on each PyTorch
minor and which of them are locked. When the first release built on a new PyTorch appears (torch
2.15: SGLang's next release pins 2.15.0; vLLM has none yet), `engine_releases.py lock <engine>
<torch> --cuda <flavour>` drafts and compiles its lock from the engine's newest one, with an
`.overrides` file when the release pins another patch of that torch than Unsloth installs, and
prints the `PROFILES` row. PyTorch 2.15 ships CUDA 13.2 builds only, so its rows carry
`"cuda": "cu132"` and the nvcc, nvvm, cccl and crt pins move to CUDA 13.2. Until such a row
exists, a torch 2.15 install gets the fallback release in an isolated environment.

Add a release to `PROFILES` (newest first) and `PYTHON` in `engine_install.py` when
changing the runtime baseline. Move `"fallback": True` to a newer release only when Unsloth's
default install moves to its PyTorch: it is what WSL and every unmatched PyTorch install. SGLang's requirements explicitly pin its required Flash
Attention beta and a Transformers-compatible `kernels` release. Do not enable
prereleases globally. Regeneration must refresh hashes when changing indexes.

Validate installation, failed repair, restoration, streaming usage, cancellation,
process cleanup and training handoff. Test server startup and real generation on
supported hardware: importing an engine alone does not validate its CUDA runtime.
Exact SGLang prompt counting is currently unavailable; generated usage is reported
from the server. Performance and storage savings require separate measurements.

## Server engines

vLLM and SGLang run on Unsloth's own Python stack. Any other engine is a *server engine*:
a local OpenAI-compatible server that Unsloth installs, starts on loopback with a
per-launch key, health-checks and stops. It shares everything else with vLLM and
SGLang: GPU selection and handoff, the engine picker, logs, the Unsloth tool loop,
client-owned tool calls and tool-call healing.

| Engine | Loads | Installed from |
|---|---|---|
| ExLlamaV3 | EXL3 and full-precision checkpoints | TabbyAPI, its server, at a pinned commit in its own environment |
| Strata | GGUF, for the model families Strata ships an engine for | Strata's signed release installer |
| Project Maya | GGUF, EXL3 | not installed: it compiles from source |

The engine picker lists only the engines that load the selected model's format. An
EXL3 checkpoint, which the Default backend cannot read, is offered ExLlamaV3. Server
engines load a model at its stored precision and take none of the multi-GPU,
precision, KV cache or seed options above. Unsloth installs ExLlamaV3 on Linux or Windows x64 with an NVIDIA GPU.
Strata uses its native release on Windows x64 and Linux x86_64.
On Windows and Linux it requires a supported NVIDIA or AMD GPU. For Qwen4-35B-A3B,
the pinned Strata release includes the Qwen4 optimizations and recognizes the
UD-IQ4_XS, UD-IQ3_XXS and UD-Q4_K_XL GGUF builds. Other quantizations may
require the default engine. To use Strata, install it under **Settings > System >
Inference engines**, then select it when loading the GGUF.

Strata limits:
- Pick Qwen4-35B-A3B from the Hub (`unsloth/Qwen4-35B-A3B-GGUF`). Strata 0.2.28 rejects
  a local copy of these files chosen by path ("not a model size Strata knows"). Unsloth loads
  a cached UD-IQ4_XS, UD-IQ3_XXS or UD-Q4_K_XL build by its Hub name, also when an API
  request switches models. Other quantizations, incomplete downloads and copies outside
  the Hugging Face cache are still refused.
- When the build is in the Hugging Face cache, Strata reads it from there. The first load
  downloads Strata's engine (about 0.6 GB) and the draft layer (1.7 GB), and writes
  prepared files: about 27 GB for UD-Q4_K_XL. Later loads reuse them. Without a cached
  copy, Strata downloads its own copy of the build.
- Strata needs the full Unsloth install. A GGUF-only install (`UNSLOTH_NO_TORCH=1`)
  cannot assign a GPU to an engine.

A server you start yourself, including Project Maya, is added under
**Settings > Model providers** as a custom server. Unsloth recognises TabbyAPI, Strata
and Maya from their `/health` reply, reads the served chat template from `/props`,
and then sends their sampling and thinking fields and heals tool calls in the served
model's own format.

### Use a connected chat model from another app

1. In **Settings > Model providers**, enable the model on its server or API provider.
2. As the installation owner, select **Manage API access**. You can also open
   **API > Connected models**.
3. Choose an Unsloth API key and turn on just the models that app needs.
   Use an inference-only key if the app only needs to send requests.
4. In the app, use the base URL on the API page and the same Unsloth key.
   Refresh its model list (`GET /v1/models`) or copy the model ID beside the switch.

Studio forwards requests to the provider using the connection's saved credentials.
Prompts and attachments go to that server and the provider may bill the account.
No local model needs to be loaded. Chat Completions, Responses and Messages work
with these IDs. Subscription sign-ins and decision models are excluded.

Turn the switch off to revoke that key's grant for new requests. Turning off chat
connections on one device does not revoke API access. A replacement API key starts
with no grants. If you change the connection's destination, enable its new ID.

### Tool-call healing

Every self-hosted upstream (managed engines, custom servers, llama.cpp, vLLM, Ollama
and the AMD NPU runtime) gets the same response-side healing as GGUF models: a call a
server's parser leaves in the text becomes a structured call, for declared tools
only, on Chat Completions, Messages and Responses, streamed or not. A call written
inside a leading `<think>` block is never promoted. `auto_heal_tool_calls: false`
turns it off.

### Adding an engine

Add one module that subclasses `ServerEngine` (`core/inference/engine_specs.py`),
calls `register()`, and is imported at the bottom of that file. It supplies the model
formats, `install()`, `command()`, `ready()` and, if the server has one, a token
counter and a `/health` fingerprint. `tests/test_server_engines.py` runs the shared
install, launch, readiness, cancel and stop paths against a stand-in engine and
checks every registered engine against the contract. Start the real server from the
engine's `command()` and run a tool-calling request on supported hardware before
shipping it.
