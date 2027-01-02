# ROCm on RDNA2 APUs (Steam Deck / gfx1033)

Measured findings for AMD RDNA2 integrated GPUs, recorded so the routing decisions in
`install_llama_prebuilt.py` (`has_amd_gpu_without_rocm`, the Linux Vulkan branches) are not
"fixed" back into ROCm by someone who reasonably assumes ROCm must be the fast path.

These results do not carry over to discrete RDNA2 cards, where ROCm reads prompts faster than Vulkan: see
[section 5](#5-discrete-rdna2-rx-6700m--gfx1031).

Hardware: Valve Steam Deck LCD, AMD Van Gogh, `gfx1033`, 8 CU RDNA2, 16 GB LPDDR5
shared, 1 GB default UMA carveout. SteamOS 3 (immutable, no system ROCm).

## Summary

| | verdict |
|---|---|
| GGUF inference via **Vulkan** | **works, fastest** — the shipped default |
| GGUF inference via ROCm | works, but slower than CPU |
| **PyTorch training** via ROCm | **numerically wrong — do not enable** |
| PyTorch training via CPU | correct |

## 1. Inference: Vulkan wins by a wide margin

`llama-bench`, Qwen2.5-0.5B-Instruct Q4_0, `-p 128 -n 64 -ngl 99 -r 2`, one session:

| backend | prompt t/s | generation t/s |
|---|---|---|
| **Vulkan (RADV)** | **1444.80 ± 8.03** | **112.81 ± 18.32** |
| CPU (`-ngl 0`) | 753.08 ± 43.65 | 49.76 ± 2.15 |
| ROCm `gfx103X` prebuilt, via `HSA_OVERRIDE_GFX_VERSION=10.3.0` | 802.06 ± 431.34 | 17.51 ± 1.89 |

ROCm is ~6x slower than Vulkan and ~3x slower than plain CPU, with very unstable prompt
throughput.

**Building llama.cpp from source for the real arch does not help.** Built from the same
source commit with `-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1033` against AMD's native
gfx1033 `rocm-sdk` wheels (device reports `gfx1033 (0x1033)`, no `HSA_OVERRIDE`), all
three measured in one session:

| backend | prompt t/s | generation t/s |
|---|---|---|
| native `gfx1033` (self-built) | 864.60 ± 163.37 | 12.46 ± 0.34 |
| Vulkan (RADV) | 1268.85 ± 1.12 | 62.16 ± 9.99 |
| CPU | 686.43 ± 9.76 | 32.16 ± 0.42 |

Root cause: **108 of 142 gfx1033 rocBLAS Tensile files are named `fallback`** (76%).
AMD ships the arch but never tuned GEMM kernels for it, so "native but untuned" loses to
"foreign but tuned" (`gfx1030`), and both lose to Vulkan. Recompiling cannot synthesise a
tuning library; that needs Tensile's tuning pipeline, which wants far more RAM than the
device has.

Memory is *not* the limitation, so raising the BIOS UMA carveout does not change this:
llama.cpp's ROCm backend reports 8192 MiB (4478 free) via UMA detection and Vulkan
reports 9216 MiB (7361 free), both well past the 1 GB carveout.

## 2. Training: ROCm produces wrong results

Identical seed, init and data; 60 SGD steps on a 64→64→1 MLP with MSE loss:

| stack | CPU final loss | GPU final loss |
|---|---|---|
| rocm7.2 / torch 2.11 (`HSA_OVERRIDE` gfx1030) | 0.1148 | 17.4674 |
| rocm7.1 / torch 2.10 (`HSA_OVERRIDE` gfx1030) | 0.1148 | **-0.7765 → nan** |
| native gfx1033, TheRock torch 2.13 + ROCm 7.15 | 0.1148 | **nan** |

A negative MSE loss is not attainable, and `torch.autograd.gradcheck` fails in float64
on all three ("backward is not reentrant" on the native build — the same inputs and
`grad_output` produce different gradients between runs). The runtime also raises
`HSA_STATUS_ERROR_EXCEPTION` (code `0x1016`) and hangs the GPU queue under load.

Forward math is fine — full-module forward matched CPU to `4.2e-07` and loss to seven
significant figures — so this is specifically the backward pass. Three independent ROCm
versions fail identically, including AMD's own native gfx1033 build, so it is the
hardware/driver rather than a packaging or version problem.

Forward-only inference through PyTorch also disagreed with CPU on 1 of 40 fp32 runs, so
it is not dependable either. CPU is the correct default for the training stack here.

## 3. Two traps when debugging this hardware

* **Without `HSA_OVERRIDE_GFX_VERSION` set, GPU ops segfault** rather than degrading —
  `torch.randn(256, 256, device="cuda") @ itself` dumps core. The device still
  enumerates and `torch.cuda.is_available()` still returns `True`, so nothing warns
  first.
* On the `HSA_OVERRIDE` stacks, **`.item()` can return the previous reduction's value**:
  after `x.sum().item()`, a following `x.max().item()` on the same tensor returns the
  sum. `.cpu().item()` and `float()` are safe. This silently fabricates plausible-looking
  numbers and is easy to mistake for a compute bug. AMD's native gfx1033 build fixes this
  one; the training failures above survive it.

## 4. Why the Vulkan routing covers AMD generally

The Linux Vulkan branch accepts any AMD GPU with no usable ROCm, not just this part.
ROCm supports a short list of AMD hardware — APUs least of all — and many distros ship
Mesa/RADV without ROCm ever being installed, so that population is large and was getting
a CPU-only binary on a GPU host.

Widening it is safe because **the Vulkan bundle is a superset of the CPU bundle**: it
ships the same `libggml-cpu-*.so` variants alongside `libggml-vulkan.so`. With no usable
Vulkan device it enumerates zero devices and runs on the CPU backend — verified by
running `--list-devices` with the Vulkan ICD removed, which lists nothing and exits 0. So
a host that turns out to have no working Vulkan lands exactly where it does today, and
one that does gets its GPU. The numbers above are what justify preferring Vulkan when it
is available.

The probe only runs when there is no usable NVIDIA and no ROCm, so a host where ROCm
works keeps the ROCm branches; the flag cannot divert it. Such a host also resolves to the
`cpu` torch index — `get_torch_index_url` falls back to CPU when an AMD GPU is present
with no ROCm — so it ends up with the CPU training stack plus Vulkan inference, which is
the combination verified end to end on this hardware.

## 5. Discrete RDNA2 (RX 6700M / gfx1031)

The result of section 1 does not hold on a discrete card of the same generation, so do not
extend the APU routing to it. ROCm reads prompts 1.2x to 1.9x as fast as Vulkan. Generation is
closer: Vulkan leads by 9% on a 0.5B model, ROCm by 4% to 16% on the larger ones.

Hardware: laptop with a Radeon RX 6700M (`gfx1031`, 10 GB), Ryzen 9 5900HX (8 cores), 16 GB
DDR4-3200, Windows 11, AMD driver 32.0.21045.35002. Both backends are Unsloth's own
`b13683-mix-5be9c23` prebuilts (`windows-x64-rocm-gfx103X` and `windows-x64-vulkan`).

Same model and `llama-bench` flags as section 1, with `-r 5`:

| backend | prompt t/s | generation t/s |
|---|---|---|
| ROCm | **8099.4 ± 406.9** | 371.9 ± 2.4 |
| Vulkan | 4321.8 ± 115.6 | **403.8 ± 3.1** |
| Vulkan on the CPU's own Radeon graphics | 1003.2 ± 2.9 | 85.0 ± 0.2 |
| CPU (`-dev none -ngl 0`) | 736.1 ± 16.6 | 104.6 ± 1.4 |

On the RX 6700M, Vulkan repeated within 1%. ROCm moved more over four passes: 7726 to 8420 t/s
for the prompt and 348 to 387 t/s for generation, always below Vulkan's.

A 9B model that fits on the card (Qwen3.5-9B Q6_K, `-p 2048 -n 64 -ub 512 -fa 1 -r 3`):

| backend | prompt t/s | generation t/s |
|---|---|---|
| ROCm | **640.6 ± 1.6** | **40.2 ± 0.0** |
| Vulkan | 412.2 ± 2.2 | 37.4 ± 0.3 |

A MoE that does not fit (Qwen4-35B-A3B UD-IQ2_XXS through `llama-server`, 64K context, `q8_0`
KV cache, memory-mapped, no expert cache).

Prompt speed and time to first token for an 8.7K-token prompt, experts of 30 of the 40 layers
on the CPU, mean of 4 requests:

| `--ubatch-size` | ROCm prompt t/s | ROCm first token | Vulkan prompt t/s | Vulkan first token |
|---|---|---|---|---|
| 512 | 235 | 36.9 s | 195 | 44.3 s |
| 1024 | 380 | 22.8 s | 287 | 30.0 s |
| 2048 | **530** | **16.4 s** | 378 | 22.8 s |

Generation by MTP depth, experts of 17 of the 40 layers on the CPU, geometric mean over five
prompts (code, chat, refactor, story, JSON), 200 tokens each, two launches per depth:

| `--spec-draft-n-max` | ROCm t/s | Vulkan t/s |
|---|---|---|
| MTP off | 32.0 | 30.8 |
| 1 | 40.5 | 38.9 |
| **2** (Auto's depth for a spilled Qwen4) | **45.6** | **39.3** |
| 3 | 43.7 | 38.0 |

Depth 3 is slower than MTP off on the story prompt, on both backends.

When testing by hand on a laptop like this one, check `--list-devices` first: Vulkan lists the
CPU's Radeon graphics as `Vulkan0` and the RX 6700M as `Vulkan1`, while ROCm lists only the
RX 6700M.
