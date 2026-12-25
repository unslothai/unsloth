# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pure sd-cli argv builder for stable-diffusion.cpp; no torch, diffusers or subprocess imports, so
tests need no GPU, binary, or model files"""

from __future__ import annotations

import functools
import os
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

from core.inference.family_name_match import model_identity
from core.inference.diffusion_memory import (
    OFFLOAD_GROUP,
    OFFLOAD_MODEL,
    OFFLOAD_NONE,
    OFFLOAD_SEQUENTIAL,
)

# Text-encoder flags per family, in supply order; keyed by DiffusionFamily.name, not sd.cpp.
_TE_FLAGS_BY_FAMILY: dict[str, tuple[str, ...]] = {
    "z-image": ("--llm",),
    "flux.2-klein": ("--llm",),
    "flux.2-dev": ("--llm",),
    "qwen-image": ("--qwen2vl",),
    "qwen-image-edit": ("--qwen2vl",),
    "qwen-image-layered": ("--qwen2vl",),
    # 2.1 conditions on Qwen3-VL via --llm, not --qwen2vl (which enables Qwen2-VL's vision).
    "qwen-image-2.1": ("--llm",),
    # Qwen3-VL-4B through --llm, as qwen-image-2.1.
    "flux.3-klein": ("--llm",),
    "flux.3-klein-base": ("--llm",),
    "krea-2": ("--llm",),
    "minimax-h3-image": ("--llm",),
    "flux.1": ("--clip_l", "--t5xxl"),
    "flux.1-kontext": ("--clip_l", "--t5xxl"),
}


def text_encoder_flags_for_family(family_name: str) -> tuple[str, ...]:
    """sd-cli text-encoder flags for ``family_name`` (empty if unknown)."""
    return _TE_FLAGS_BY_FAMILY.get(family_name, ())


# Qwen-Image-Edit refs at QwenImageEditPlusPipeline's 384 x 384 area (upstream sd.cpp#2433); the pinned
# build clamps sides to 384..560 px (400 vs 196 vision tokens). min == max takes sd.cpp's area branch.
QWEN_EDIT_REF_IMAGE_ARGS = "vlm_size=147456"
QWEN_EDIT_REF_AREA_ENV = "UNSLOTH_SD_CPP_QWEN_EDIT_REF_AREA"
_REF_IMAGE_ARGS_BY_FAMILY: dict[str, str] = {"qwen-image-edit": QWEN_EDIT_REF_IMAGE_ARGS}


def ref_image_args_for_family(family_name: Optional[str], has_refs: bool) -> Optional[str]:
    """sd.cpp ``ref_image_args`` for a run with refs; ``UNSLOTH_SD_CPP_QWEN_EDIT_REF_AREA=0`` disables."""
    if not has_refs:
        return None
    if (os.environ.get(QWEN_EDIT_REF_AREA_ENV) or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    ):
        return None
    return _REF_IMAGE_ARGS_BY_FAMILY.get(family_name or "")


# sd-cli image-gen mode (older txt2img); img2img is the same mode with --init-img.
DEFAULT_MODE = "img_gen"


@dataclass(frozen = True)
class SdCppModelFiles:
    """Resolved on-disk paths for one checkpoint's components. ``diffusion_model`` is required; the
    rest are optional (a bundled single-file checkpoint still builds). None fields are omitted."""

    diffusion_model: str
    vae: Optional[str] = None
    audio_vae: Optional[str] = None
    clip_l: Optional[str] = None
    clip_g: Optional[str] = None
    t5xxl: Optional[str] = None
    llm: Optional[str] = None
    llm_vision: Optional[str] = None
    qwen2vl: Optional[str] = None
    tokenizer: Optional[str] = None
    # Wan2.2 A14B: ``diffusion_model`` is then the low-noise expert.
    high_noise_diffusion_model: Optional[str] = None
    embeddings_connectors: Optional[str] = None


@dataclass(frozen = True)
class SdCppGenParams:
    """Generation parameters, mapped 1:1 onto sd-cli's sampling flags.

    Image-conditioning fields cover the img_gen variants: ``init_img`` + ``strength`` = img2img,
    + ``mask`` = inpaint, ``ref_images`` = FLUX Kontext / Qwen-Image-Edit editing. ``lora_dir`` is
    the LoRA directory; individual LoRAs are ``<lora:name:weight>`` tags in ``prompt``.
    """

    prompt: str
    negative_prompt: Optional[str] = None
    # None: unset, so image runs let sd.cpp derive size; plain txt2img defaults to 1024x1024.
    width: Optional[int] = None
    height: Optional[int] = None
    steps: Optional[int] = None
    cfg_scale: Optional[float] = None
    guidance: Optional[float] = None
    seed: Optional[int] = None
    sampling_method: Optional[str] = None
    scheduler: Optional[str] = None
    batch_count: int = 1
    init_img: Optional[str] = None
    strength: Optional[float] = None
    mask: Optional[str] = None
    ref_images: tuple[str, ...] = ()
    lora_dir: Optional[str] = None
    lora_apply_mode: Optional[str] = None
    # Qwen-Image-Layered layer count; sd.cpp returns layers + 1 images (first = input reconstruction). None = its default 3.
    qwen_image_layers: Optional[int] = None
    rng: Optional[str] = None


@dataclass(frozen = True)
class SdCppVideoGenParams:
    """Video generation parameters for sd-cli's ``vid_gen`` mode.

    Keyframes and Ref2VA references use separate denoiser partitions. Reference videos are
    frame directories, and their WAV soundtracks are paired by index.
    """

    prompt: str
    width: int
    height: int
    num_frames: int
    fps: int = 24
    steps: Optional[int] = None
    cfg_scale: float = 1.0
    seed: Optional[int] = None
    init_img: Optional[str] = None
    end_img: Optional[str] = None
    ref_images: tuple[str, ...] = ()
    ref_videos: tuple[str, ...] = ()
    ref_video_audios: tuple[str, ...] = ()
    ref_audios: tuple[str, ...] = ()
    # 0-based ref_videos index of each ref_video_audios entry; () pairs them by position.
    ref_video_audio_indices: tuple[int, ...] = ()
    flow_shift: Optional[float] = None
    # --audio-flow-shift: builds with sd_cpp_supports_flag(binary, "--audio-flow-shift") only; None = model default.
    audio_flow_shift: Optional[float] = None
    # --sampling-method / --scheduler; None leaves the build's default.
    sample_method: Optional[str] = None
    scheduler: Optional[str] = None
    # Uncompressed AVI (BGR24 + float PCM) so Studio's x264 / AAC export is the only lossy step.
    lossless_output: bool = False


@dataclass(frozen = True)
class SdCppClipParams:
    prompt: str
    width: int
    height: int
    num_frames: int
    fps: int = 24
    steps: Optional[int] = None
    cfg_scale: float = 1.0
    # The high-noise expert's scale of a Wan2.2 A14B pair; sd-cli would otherwise run it at 7.
    high_noise_cfg_scale: Optional[float] = None
    moe_boundary: Optional[float] = None
    negative_prompt: Optional[str] = None
    seed: Optional[int] = None
    flow_shift: Optional[float] = None
    init_img: Optional[str] = None
    end_img: Optional[str] = None
    # How strongly LTX holds a conditioning frame; sd-cli's default is 0.75.
    strength: Optional[float] = None
    sigmas: tuple[float, ...] = ()
    # LTX x2 latent upsampler file: ``width`` / ``height`` are then the first pass, half the clip's size.
    hires_upscaler: Optional[str] = None
    hires_sigmas: tuple[float, ...] = ()
    sample_method: Optional[str] = "euler"
    lossless_output: bool = False
    preview_path: Optional[str] = None


@dataclass(frozen = True)
class SdCppUpscaleParams:
    """Inputs for sd-cli's ESRGAN upscale mode (a separate run mode)."""

    input_image: str
    upscale_model: str
    repeats: int = 1
    tile_size: Optional[int] = None


# Fork patch 0001: Q8_0-only BF16 dequant + cuBLAS for matmuls with >= N rows, not int8 MMQ
# (k-quants are weight-error bound); Ada/Ampere/Orin keep MMQ (2x faster); env read only from
# diffusion GGUF, process-wide, prompt rows stay below; drop once pin has fork patch 0016.
QUANT_CUBLAS_ENV = "GGML_CUDA_QUANT_CUBLAS_MIN_BATCH"
QUANT_CUBLAS_WEIGHT_TYPES = frozenset({"Q8_0"})
_UNQUANTIZED_GGUF_TYPES = frozenset({"F32", "F16", "BF16", "F64", "I8", "I16", "I32", "I64"})


def quant_cublas_min_batch(cuda_cc: tuple[int, int]) -> Optional[int]:
    """Rows from which ``cuda_cc`` takes the BF16 cuBLAS route, or None to keep MMQ."""
    major, minor = int(cuda_cc[0]), int(cuda_cc[1])
    if (major, minor) == (8, 0) or major in (9, 10):
        return 1024
    if major == 12:
        return 4096
    return None


def gguf_quantized_weight_types(path: Optional[str]) -> Optional[frozenset[str]]:
    """Quantized tensor types in the GGUF at ``path``, or None if unreadable. Reads only the mmapped tensor table."""
    if not path or not str(path).lower().endswith(".gguf"):
        return None
    try:
        from gguf import GGUFReader
        reader = GGUFReader(str(path), "r")
        return frozenset(t.tensor_type.name for t in reader.tensors) - _UNQUANTIZED_GGUF_TYPES
    except Exception:  # noqa: BLE001 -- unknown keeps the build's default (MMQ)
        return None


def quant_cublas_env(
    cuda_ccs: Sequence[tuple[int, int]],
    environ: Optional[dict] = None,
    weight_types: Optional[frozenset[str]] = None,
) -> dict[str, str]:
    """Set only if every card sd.cpp may pick agrees and the diffusion GGUF is all Q8_0; a user value wins."""
    import os

    environ = os.environ if environ is None else environ
    if QUANT_CUBLAS_ENV in environ or not cuda_ccs:
        return {}
    if not weight_types or not weight_types <= QUANT_CUBLAS_WEIGHT_TYPES:
        return {}
    rows = {quant_cublas_min_batch(cc) for cc in cuda_ccs}
    if len(rows) != 1 or None in rows:
        return {}
    return {QUANT_CUBLAS_ENV: str(rows.pop())}


# Native speed profiles. default/max: --diffusion-fa + --diffusion-conv-direct (exact); Metal/Vulkan/ROCm get fa only
# (Metal VAE direct conv, every mode, Apple Silicon only: ``metal_vae_conv_direct_decision``).
NATIVE_SPEED_OFF = "off"
NATIVE_SPEED_DEFAULT = "default"
NATIVE_SPEED_MAX = "max"
NATIVE_SPEED_MODES = (NATIVE_SPEED_OFF, NATIVE_SPEED_DEFAULT, NATIVE_SPEED_MAX)


def native_speed_flags(
    speed_mode: Optional[str],
    backend_args: Optional[Sequence[str]] = None,
    accelerator: Optional[str] = None,
    binary: Optional[str] = None,
    metal_vae_conv_direct: bool = False,
) -> list[str]:
    """sd-cli speed flags for a native speed mode (empty for off / None, except the Metal VAE direct conv). Separate
    from offload: ``--diffusion-fa`` is a win in its own right. De-duplicated against offload at the call site.
    ``backend_args``: the other argv flags (``--backend`` picks the device); ``accelerator``: build class or None.
    ``binary``: builds listing ``--conv-direct`` (master-963+) get rejected direct conv explicitly, since omitted = auto.
    ``metal_vae_conv_direct``: the family's VAE takes Metal direct conv by default (``sd_cpp_metal_vae_conv_direct``)."""
    mode = (speed_mode or NATIVE_SPEED_OFF).strip().lower()
    args = backend_args or ()
    user_set = any(f in _CONV_DIRECT_FLAGS for f in args)
    if mode in ("", NATIVE_SPEED_OFF):
        # sd.cpp's auto leaves the Metal VAE on im2col ("no implicit GEMM path"); only that one module changes.
        if (
            not user_set
            and binary
            and _runs_on_apple_metal(args)
            and sd_cpp_supports_conv_direct_mode(binary)
            and rejected_conv_direct_mode(args, accelerator, binary, metal_vae_conv_direct)
            == METAL_VAE_CONV_DIRECT_MODE
        ):
            return ["--conv-direct", METAL_VAE_CONV_DIRECT_MODE]
        return []
    if mode in (NATIVE_SPEED_DEFAULT, NATIVE_SPEED_MAX):
        if not conv_direct_wanted(args, accelerator):
            if not user_set and binary and sd_cpp_supports_conv_direct_mode(binary):
                return [
                    "--diffusion-fa",
                    "--conv-direct",
                    rejected_conv_direct_mode(args, accelerator, binary, metal_vae_conv_direct),
                ]
            return ["--diffusion-fa"]
        return ["--diffusion-fa", "--diffusion-conv-direct"]
    raise ValueError(f"native speed_mode must be one of {NATIVE_SPEED_MODES}, got '{speed_mode}'")


# Flags that already decide direct conv; a user-supplied one wins over the policy.
_CONV_DIRECT_FLAGS = ("--conv-direct", "--diffusion-conv-direct", "--vae-conv-direct")
_VALUED_SPEED_FLAGS = ("--conv-direct",)


def speed_flags_without(speed: Sequence[str], offload: Sequence[str]) -> list[str]:
    """``speed`` minus flags already in ``offload``, keeping a valued flag and its value together."""
    out: list[str] = []
    i = 0
    while i < len(speed):
        flag = speed[i]
        width = 2 if flag in _VALUED_SPEED_FLAGS and i + 1 < len(speed) else 1
        if flag not in offload:
            out += list(speed[i : i + width])
        i += width
    return out


# VAE keeps auto: Vulkan output-checks vs im2col (faster on RADV / AMD Windows), CPU is bit-identical.
# Not HIP: its auto picks implicit GEMM, never faster on gfx1151.
_VAE_CONV_DIRECT_AUTO_BACKENDS = ("vulkan", "cpu")


def _vae_backend(backend_args: Sequence[str], accelerator: Optional[str]) -> Optional[str]:
    """``--vae-on-cpu``, else ``vae=`` beats a bare ``--backend`` default, else ``accelerator``."""
    args = list(backend_args)
    if "--vae-on-cpu" in args:
        return "cpu"
    explicit = default = None
    for spec in (args[i + 1] for i, f in enumerate(args[:-1]) if f == "--backend"):
        for part in str(spec).split(","):
            key, sep, value = part.strip().partition("=")
            if not sep:
                default = key or default
            elif key.strip().lower() == "vae":
                explicit = value.strip()
    return explicit or default or accelerator


def rejected_conv_direct_mode(
    backend_args: Sequence[str] = (),
    accelerator: Optional[str] = None,
    binary: Optional[str] = None,
    metal_vae_conv_direct: bool = False,
) -> str:
    """``off,vae=auto`` for a Vulkan denoiser with a Vulkan/CPU VAE, ``off,vae=on`` for a Metal VAE on Apple Silicon
    with the implicit GEMM Metal CONV_2D (``_metal_vae_conv_direct``), else ``off`` (also the kill switch).
    Module syntax shipped with ``--conv-direct`` itself (sd.cpp #2134)."""
    import os

    forced = (os.environ.get("UNSLOTH_SD_CPP_CONV_DIRECT") or "").strip().lower()
    if forced in ("0", "off", "false", "no"):
        return "off"
    if _runs_on_apple_metal(backend_args):
        on = _metal_vae_conv_direct(backend_args, binary, metal_vae_conv_direct)
        return METAL_VAE_CONV_DIRECT_MODE if on else "off"
    args = list(backend_args)
    diffusion = _diffusion_backend(
        [args[i + 1] for i, f in enumerate(args[:-1]) if f == "--backend"]
    )
    diffusion = (diffusion or accelerator or "").strip().lower().rstrip("0123456789")
    vae = (_vae_backend(args, accelerator) or "").strip().lower().rstrip("0123456789")
    if diffusion == "vulkan" and vae in _VAE_CONV_DIRECT_AUTO_BACKENDS:
        return "off,vae=auto"
    return "off"


# Metal VAE direct conv: unslothai/stable-diffusion.cpp#103 (ggml patches 0072 / 0073) gives ggml-metal an implicit GEMM
# CONV_2D, which sd.cpp's own auto leaves on im2col. On by default for families setting ``sd_cpp_metal_vae_conv_direct``
# (measured on an M5 Max: klein VAE 2.33 -> 0.84 s, 71.65 dB); ``=0`` turns it off, ``=1`` opts other families in,
# ``=force`` skips the build check. Apple Silicon only: Intel Metal CONV_2D was ~5x slower and tripped the watchdog.
METAL_VAE_CONV_DIRECT_ENV = "UNSLOTH_SD_CPP_METAL_VAE_CONV_DIRECT"
METAL_VAE_CONV_DIRECT_MODE = "off,vae=on"
# Unsloth master-982 releases, oldest first, up to the first build with the newest feature; later pins need no entry.
_FORK_982_RELEASES = (
    "d331c66",
    "aba3a1c",
    "ba6ac30",
    "a575c4b",
    "eb0e729",
    "67cba2c",
    "b627f20",
    "2217753",
    "27b9ddc",
    "9455ee1",
    "e9c73ec",
    "6bc0f39",
    "b6ed0ee",
    "9213d05",
    "fb9acea",
    "626b0cc",
    "f22ff38",
    "c4b0713",
    "0c69df2",
    "e027360",
)


def _fork_release_since(binary: Optional[str], first: str) -> bool:
    import re

    tag = _installed_sd_cpp_tag(str(binary)) if binary else None
    m = re.search(r"-u([0-9a-f]+)$", tag or "")
    build = sd_cpp_build_number(tag)
    if m is None or build is None:
        return False
    if build != 982:
        return build > 982
    return m[1] not in _FORK_982_RELEASES[: _FORK_982_RELEASES.index(first)]


def metal_implicit_gemm_conv(binary: Optional[str]) -> bool:
    """Implicit GEMM Metal CONV_2D (fork #103)."""
    return _fork_release_since(binary, "9455ee1")


def vulkan_pageable_offload(binary: Optional[str]) -> bool:
    """Whether Vulkan --offload-to-cpu keeps weights in pageable RAM, not GTT (fork #106, upstream #2450)."""
    return _fork_release_since(binary, "6bc0f39")


def metal_vae_conv_direct_decision(
    backend_args: Sequence[str] = (),
    binary: Optional[str] = None,
    family_default: bool = False,
) -> tuple[bool, str]:
    import os

    forced = (os.environ.get("UNSLOTH_SD_CPP_CONV_DIRECT") or "").strip().lower()
    if forced in ("0", "off", "false", "no"):
        return False, "off: UNSLOTH_SD_CPP_CONV_DIRECT=0"
    opt = (os.environ.get(METAL_VAE_CONV_DIRECT_ENV) or "").strip().lower()
    if opt in ("0", "off", "false", "no"):
        return False, f"off: {METAL_VAE_CONV_DIRECT_ENV}={opt}"
    opted_in = opt in ("1", "on", "true", "yes", "force")
    if not opted_in and not family_default:
        return (
            False,
            f"off: not measured for this model's VAE (set {METAL_VAE_CONV_DIRECT_ENV}=1 to opt in)",
        )
    if not apple_silicon_machine():
        return False, "off: not an Apple Silicon Mac"
    # Paravirtual Metal lacks the simdgroup ops the implicit GEMM kernel needs.
    if opt != "force" and metal_is_paravirtual():
        return False, "off: paravirtual Metal GPU (macOS VM)"
    if (_vae_backend(backend_args, None) or "").strip().lower() == "cpu":
        return False, "off: VAE runs on the CPU"
    if opt != "force" and not metal_implicit_gemm_conv(binary):
        return False, "off: this sd.cpp build lacks the implicit GEMM Metal CONV_2D"
    return (
        True,
        f"on: {'opted in' if opted_in else 'default for this VAE'}, Apple Silicon, VAE on Metal",
    )


_METAL_VAE_CONV_LOGGED: set = set()


def _metal_vae_conv_direct(
    backend_args: Sequence[str],
    binary: Optional[str],
    family_default: bool = False,
) -> bool:
    """True when the VAE runs on Metal and should take direct conv (``metal_vae_conv_direct_decision``); logs once."""
    on, reason = metal_vae_conv_direct_decision(backend_args, binary, family_default)
    if reason not in _METAL_VAE_CONV_LOGGED:
        _METAL_VAE_CONV_LOGGED.add(reason)
        import logging
        logging.getLogger(__name__).info("sd.cpp Metal VAE direct conv: %s", reason)
    return on


def sd_cpp_supports_conv_direct_mode(binary: str) -> bool:
    """True when ``binary --help`` lists ``--conv-direct``. Fails closed (older builds reject the unknown flag)."""
    import os

    try:
        st = os.stat(binary)
    except OSError:
        return False
    return _conv_direct_in_help(str(binary), st.st_size, st.st_mtime_ns)


@functools.lru_cache(maxsize = 16)
def _conv_direct_in_help(binary: str, size: int, mtime_ns: int) -> bool:
    import re

    from core.inference.sd_cpp_backend import _sd_cpp_probe_output

    text = _sd_cpp_probe_output(binary, "--help")
    return text is not None and re.search(r"(?<![\w-])--conv-direct\b", text) is not None


# Builds with per-module --flash-attn (the pinned fork) treat the legacy --diffusion-fa as "--flash-attn
# off,diffusion=on", turning text-encoder flash attention OFF where the binary's own auto turns it on (CPU, CUDA MMA,
# HIP MMA, Metal, Vulkan on NVIDIA RTX; elsewhere a timed probe decides). An LLM encoder then materializes the full
# score matrix. te=auto hands the text encoder back to that per-backend auto, so no backend runs a kernel its own probe
# rejected. The VAE keeps flash attention off, as --diffusion-fa had it. Builds without the module syntax keep
# --diffusion-fa.
LEGACY_DIFFUSION_FA = "--diffusion-fa"
FLASH_ATTN_MODULES = "off,diffusion=on,te=auto"


def sd_cpp_supports_flash_attn_modules(binary: Optional[str]) -> bool:
    """True when ``binary --help`` documents per-module ``--flash-attn`` assignments. Fails closed."""
    import os

    if not binary:
        return False
    try:
        st = os.stat(binary)
    except OSError:
        return False
    return _flash_attn_modules_in_help(str(binary), st.st_size, st.st_mtime_ns)


@functools.lru_cache(maxsize = 16)
def _flash_attn_modules_in_help(binary: str, size: int, mtime_ns: int) -> bool:
    import re

    from core.inference.sd_cpp_backend import _sd_cpp_probe_output

    text = _sd_cpp_probe_output(binary, "--help")
    return (
        text is not None
        and re.search(r"(?<![\w-])--flash-attn\b", text) is not None
        and re.search(r"\bte=(?:on|off)\b", text) is not None
    )


def with_module_flash_attn(flags: Sequence[str], binary: Optional[str]) -> list[str]:
    """``flags`` with ``--diffusion-fa`` replaced by ``--flash-attn off,diffusion=on,te=auto`` on builds that take
    module assignments (one occurrence kept); unchanged otherwise."""
    flags = list(flags)
    if LEGACY_DIFFUSION_FA not in flags or not sd_cpp_supports_flash_attn_modules(binary):
        return flags
    out: list[str] = []
    for f in flags:
        if f == LEGACY_DIFFUSION_FA:
            if "--flash-attn" not in out:
                out += ["--flash-attn", FLASH_ATTN_MODULES]
        else:
            out.append(f)
    return out


# Direct conv loses to im2col here: Vulkan (sd.cpp #2137, 10.9 -> 73.4 s) and HIP (#2085; gfx1151 never faster).
_CONV_DIRECT_SLOW_BACKENDS = ("vulkan", "rocm", "hip")


def conv_direct_wanted(backend_args: Sequence[str] = (), accelerator: Optional[str] = None) -> bool:
    """``UNSLOTH_SD_CPP_CONV_DIRECT`` = 1/0 forces it (Metal too); else off on Metal, and a ``--backend diffusion=``
    pin beats ``accelerator``."""
    import os

    forced = (os.environ.get("UNSLOTH_SD_CPP_CONV_DIRECT") or "").strip().lower()
    if forced in ("1", "on", "true", "yes"):
        return True
    if forced in ("0", "off", "false", "no"):
        return False
    if _runs_on_apple_metal(backend_args):
        return False
    args = list(backend_args)
    target = _diffusion_backend([args[i + 1] for i, f in enumerate(args[:-1]) if f == "--backend"])
    name = (target or accelerator or "").strip().lower().rstrip("0123456789")
    return name not in _CONV_DIRECT_SLOW_BACKENDS


def _diffusion_backend(specs: Sequence[str]) -> Optional[str]:
    """The backend the diffusion module gets from ``--backend`` specs: ``diffusion=`` beats a bare default; None = auto-fit."""
    explicit = default = None
    for spec in specs:
        for part in str(spec).split(","):
            key, sep, value = part.strip().partition("=")
            if not sep:
                default = key or default
            elif key.strip().lower() == "diffusion":
                explicit = value.strip()
    return explicit or default


def _runs_on_apple_metal(backend_args: Sequence[str] = ()) -> bool:
    """True when sd.cpp runs diffusion on Apple Metal (an explicit --backend decides, else Apple
    Silicon not paravirtual); the denoiser keeps im2col, since the scalar CONV_2D tripped the GPU watchdog."""
    import sys

    if sys.platform != "darwin":
        return False
    args = list(backend_args)
    target = _diffusion_backend([args[i + 1] for i, f in enumerate(args[:-1]) if f == "--backend"])
    if target is not None:
        return target.lower() != "cpu"
    return apple_silicon_machine() and not metal_is_paravirtual()


@functools.lru_cache(maxsize = 1)
def apple_silicon_machine() -> bool:
    """True on an Apple Silicon Mac, including an x86_64 Python under Rosetta (``hw.optional.arm64``, as install.sh)."""
    import platform
    import sys

    if sys.platform != "darwin":
        return False
    if platform.machine().lower() in ("arm64", "aarch64"):
        return True
    try:
        import ctypes
        import ctypes.util

        libc = ctypes.CDLL(ctypes.util.find_library("c"))
        value = ctypes.c_int(0)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        if (
            libc.sysctlbyname(
                b"hw.optional.arm64", ctypes.byref(value), ctypes.byref(size), None, 0
            )
            == 0
        ):
            return value.value == 1
    except Exception:  # noqa: BLE001 -- no answer means an Intel Mac
        pass
    return False


def forces_cpu_backend(device: Optional[str]) -> bool:
    """True when an sd.cpp run on resolved ``device`` is placed on the CPU backend (a paravirtual Mac GPU)."""
    return device == "mps" and metal_is_paravirtual()


_METAL_TE_ON_GPU_ENV = "UNSLOTH_DIFFUSION_SD_CPP_METAL_TE_GPU"
_FALSE_TOKENS = ("0", "false", "no", "off")
_TRUE_TOKENS = ("1", "true", "yes", "on")
_metal_te_cpu_latched = False


def metal_te_on_gpu() -> bool:
    """True when a physical Apple Silicon Mac runs the text encoder on Metal (mmapped weights stay file-backed).
    M5 Max, FLUX.2 klein 4B: peak footprint 1.72 GiB on Metal vs 4.96 GiB with --clip-on-cpu. ``=0`` on the env var or
    an encoder abort (``latch_metal_te_on_cpu``) puts it on the CPU."""
    if sys.platform != "darwin" or not apple_silicon_machine() or metal_is_paravirtual():
        return False
    raw = os.environ.get(_METAL_TE_ON_GPU_ENV, "").strip().lower()
    if raw in _FALSE_TOKENS:
        return False
    if raw in _TRUE_TOKENS:
        return True
    return not _metal_te_cpu_latched


def latch_metal_te_on_cpu() -> bool:
    """Keep the text encoder on the CPU for the rest of the process; True when that changes the placement."""
    global _metal_te_cpu_latched
    # Only an explicit =1 pins the encoder on Metal; an unrecognised value leaves the default, rung included.
    if (
        not metal_te_on_gpu()
        or os.environ.get(_METAL_TE_ON_GPU_ENV, "").strip().lower() in _TRUE_TOKENS
    ):
        return False
    _metal_te_cpu_latched = True
    return True


def metal_te_cpu_rung(flags: Sequence[str], error_text: str) -> bool:
    """For callers without the image backend's restart ladder: True when a run with the text encoder on Metal died on
    an op ggml-metal cannot run and the encoder is now latched to the CPU, so a retry's argv carries --clip-on-cpu."""
    flags = list(flags or ())
    return (
        is_ggml_unsupported_op_abort(error_text)
        and "--clip-on-cpu" not in flags
        and _runs_on_apple_metal(flags)
        and latch_metal_te_on_cpu()
    )


@functools.lru_cache(maxsize = 1)
def metal_is_paravirtual() -> bool:
    """True when this Mac's Metal device is Apple's paravirtual GPU (a macOS VM). Reuses the llama.cpp probe."""
    import sys

    if sys.platform != "darwin":
        return False
    try:
        from core.inference.llama_cpp import _metal_device_is_paravirtual
    except Exception:  # noqa: BLE001 -- no probe means no evidence of a VM
        return False
    try:
        return bool(_metal_device_is_paravirtual())
    except Exception:  # noqa: BLE001
        return False


def metal_text_encoder_flags() -> list[str]:
    """Placement flags for sd.cpp on Apple Metal, else nothing.

    A paravirtual GPU gets ``--backend cpu``: the bundled ggml segfaults there on CPU-fallback buffers. Otherwise the
    text encoder runs on Metal or the CPU, as ``metal_te_on_gpu`` decides."""
    if sys.platform != "darwin":
        return []
    if metal_is_paravirtual():
        return list(CPU_BACKEND_FLAGS)
    return [] if metal_te_on_gpu() else ["--clip-on-cpu"]


def metal_placement_flags(offload: Sequence[str]) -> list[str]:
    """``metal_text_encoder_flags()`` minus what ``offload`` already says.

    ``--backend cpu`` is a flag pair: per-item filtering would leave a dangling ``cpu``, so an explicit pin drops it."""
    flags = metal_text_encoder_flags()
    if flags == list(CPU_BACKEND_FLAGS):
        return [] if "--backend" in offload else flags
    return [f for f in flags if f not in offload]


# 1 / 0 forces sd.cpp's --mmap on / off; unset decides from the installed build (``mmap_flags``).
SD_CPP_MMAP_ENV = "UNSLOTH_DIFFUSION_SD_CPP_MMAP"
# Help text of builds whose --mmap still repacks CPU weights (older ones run them unrepacked: slower, other pixels).
CPU_MMAP_REPACK_HELP = "weights the CPU repacks are still loaded"
# leejet/stable-diffusion.cpp#2037 (master-907) maps mmapped weights through Metal device buffers. Older builds accept
# --mmap but hand Metal a CPU buffer it cannot address, so the flag is only safe from this build on.
METAL_MMAP_MIN_BUILD = 907
_INSTALL_RECORD = ".unsloth-sd-cpp-install.json"


# MOSS-Image negative-branch skip, matching diffusion_moss_image.reference_uncond_skip: SFT skips nothing; Base skips
# block 22 while sigma-percent is in 0 .. 0.5 (shift 5: steps 0-12 of 25). Builds without these --extra-sample-args keys
# ignore them and keep sd.cpp's default (block 22 every step); UNSLOTH_MOSS_REFERENCE_SKIP=0 sends nothing.
MOSS_REFERENCE_SKIP_ENV = "UNSLOTH_MOSS_REFERENCE_SKIP"
MOSS_BASE_UNCOND_SKIP_END = 0.5


def moss_is_base_checkpoint(*identities: Optional[str]) -> bool:
    """True when any repo id / folder / filename spells MOSS-Image-Base (separators folded); else the SFT default."""
    for identity in identities:
        folded = "".join(c for c in model_identity(str(identity or "")).lower() if c.isalnum())
        if "mossimagebase" in folded:
            return True
    return False


def moss_uncond_skip_sample_args(*identities: Optional[str]) -> Optional[str]:
    """sd.cpp ``extra_sample_args`` for a MOSS-Image checkpoint, or None for the binary's every-step default."""
    if (os.environ.get(MOSS_REFERENCE_SKIP_ENV) or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    ):
        return None
    if moss_is_base_checkpoint(*identities):
        return f"moss_uncond_skip_start=0,moss_uncond_skip_end={MOSS_BASE_UNCOND_SKIP_END:g}"
    return "moss_uncond_skip=false"


def sd_cpp_build_number(tag: Optional[str]) -> Optional[int]:
    """``N`` of a ``master-N-<sha>[-u<sha>]`` release tag, else None."""
    import re

    m = re.match(r"^master-(\d+)(?:-|$)", str(tag or "").strip())
    return int(m.group(1)) if m else None


@functools.lru_cache(maxsize = 8)
def _installed_sd_cpp_tag(binary: str) -> Optional[str]:
    """Installer's release tag beside binary; None for SD_CLI_PATH, PATH or source builds."""
    import json
    from pathlib import Path

    try:
        path = Path(binary).resolve()
    except Exception:  # noqa: BLE001
        return None
    for parent in list(path.parents)[:3]:
        try:
            with open(parent / _INSTALL_RECORD, "r", encoding = "utf-8") as f:
                rec = json.load(f)
        except (OSError, ValueError):
            continue
        tag = rec.get("tag") if isinstance(rec, dict) else None
        return tag if isinstance(tag, str) and tag else None
    return None


def mac_mmap_flags(binary: Optional[str], extra_args: Optional[Sequence[str]] = None) -> list[str]:
    """``["--mmap"]`` on macOS when ``binary`` maps weights correctly on Metal, else nothing.

    With it, GGUF / safetensors weights stay clean file-backed pages (Metal wraps them in place, the CPU backend reads
    them in place) instead of a second anonymous copy, which on unified memory is the copy that swaps: upstream measured
    a Qwen-Image 2.1 Q4_K_M peak footprint of 10.2 -> 1.4 GB on an M1 Pro, pixel-identical. Fails closed on a build it
    cannot date; ``UNSLOTH_DIFFUSION_SD_CPP_MMAP`` = 1 / 0 forces it either way."""
    import os
    import sys

    if sys.platform != "darwin" or "--mmap" in (extra_args or ()):
        return []
    forced = os.environ.get(SD_CPP_MMAP_ENV, "").strip().lower()
    if forced in ("0", "false", "no", "off"):
        return []
    if forced in ("1", "true", "yes", "on"):
        return ["--mmap"]
    build = sd_cpp_build_number(_installed_sd_cpp_tag(str(binary))) if binary else None
    return ["--mmap"] if build is not None and build >= METAL_MMAP_MIN_BUILD else []


@functools.lru_cache(maxsize = 8)
def _installed_sd_cpp_accelerator(binary: str) -> Optional[str]:
    """The accelerator class (``cpu`` / ``cuda`` / ``vulkan`` / ...) Studio's installer recorded next to ``binary``."""
    import json
    from pathlib import Path

    try:
        path = Path(binary).resolve()
    except Exception:  # noqa: BLE001
        return None
    for parent in list(path.parents)[:3]:
        try:
            with open(parent / _INSTALL_RECORD, "r", encoding = "utf-8") as f:
                rec = json.load(f)
        except (OSError, ValueError):
            continue
        accel = rec.get("accelerator") if isinstance(rec, dict) else None
        return accel if isinstance(accel, str) and accel else None
    return None


def sd_cpp_mmap_keeps_cpu_repack(binary: str) -> bool:
    """True when ``binary --help`` says its --mmap still repacks CPU weights. Fails closed."""
    try:
        st = os.stat(binary)
    except OSError:
        return False
    return _cpu_mmap_repack_in_help(str(binary), st.st_size, st.st_mtime_ns)


@functools.lru_cache(maxsize = 16)
def _cpu_mmap_repack_in_help(binary: str, size: int, mtime_ns: int) -> bool:
    from core.inference.sd_cpp_backend import _sd_cpp_probe_output
    text = _sd_cpp_probe_output(binary, "--help")
    return text is not None and CPU_MMAP_REPACK_HELP in text


def metal_maps_weights(binary: Optional[str], *, to_install: bool = False) -> bool:
    """Whether a Mac runs ``binary`` with --mmap itself; with no binary, ``to_install`` means the pinned install."""
    if binary or not to_install:
        return bool(mac_mmap_flags(binary))
    return os.environ.get(SD_CPP_MMAP_ENV, "").strip().lower() not in ("0", "false", "no", "off")


def gpu_offload_maps_weights(
    binary: Optional[str],
    offload: Sequence[str] = (),
    *,
    to_install: bool = False,
) -> bool:
    """Whether the build maps offloaded weights from disk; no binary plus ``to_install`` answers for the install.
    Modules that ``offload`` runs on the CPU need a build whose --mmap keeps their repack."""
    import sys

    if sys.platform == "darwin":
        return False
    if os.environ.get(SD_CPP_MMAP_ENV, "").strip().lower() in ("0", "false", "no", "off"):
        return False
    if not binary:
        return to_install
    if not sd_cpp_supports_flag(binary, "--mmap"):
        return False
    on_cpu = "--clip-on-cpu" in offload or "--vae-on-cpu" in offload
    return not on_cpu or sd_cpp_mmap_keeps_cpu_repack(binary)


def mmap_flags(
    binary: Optional[str],
    extra_args: Optional[Sequence[str]] = None,
    backend_args: Optional[Sequence[str]] = None,
) -> list[str]:
    """``--mmap`` on macOS Metal-mmap builds and on CPU renders whose --mmap still repacks CPU weights (keeps
    unrepacked weights file-backed: ~4.6 GB vs 13.3 GB anonymous, pixel-identical)."""
    import sys

    if "--mmap" in (backend_args or ()):
        return []
    if sys.platform == "darwin":
        return mac_mmap_flags(binary, extra_args)
    if "--mmap" in (extra_args or ()):
        return []
    forced = os.environ.get(SD_CPP_MMAP_ENV, "").strip().lower()
    if forced in ("0", "false", "no", "off"):
        return []
    if forced in ("1", "true", "yes", "on"):
        return ["--mmap"]
    if not binary:
        return []
    args = [*(backend_args or ()), *(extra_args or ())]
    target = _diffusion_backend([args[i + 1] for i, f in enumerate(args[:-1]) if f == "--backend"])
    on_cpu = (
        target.lower() == "cpu"
        if target is not None
        else _installed_sd_cpp_accelerator(str(binary)) == "cpu"
    )
    return ["--mmap"] if on_cpu and sd_cpp_mmap_keeps_cpu_repack(str(binary)) else []


# Everything on the CPU backend. sd.cpp prefers GPU -> integrated GPU -> CPU and only `--backend` changes which
# backend EXECUTES the graph (`--offload-to-cpu` moves parameters, not compute), so this is the one flag that removes
# ggml-metal entirely.
CPU_BACKEND_FLAGS: tuple[str, ...] = ("--backend", "cpu")

# Negative --max-vram auto-detects free VRAM per device; segments on its own.
GRAPH_CUT_VRAM_FLAGS: tuple[str, ...] = ("--max-vram", "-1")
# Upstream honours --stream-layers only under --offload-to-cpu (diffusion params on CPU); otherwise it warns and ignores the flag.
GRAPH_CUT_STREAM_FLAGS: tuple[str, ...] = ("--stream-layers",)
# The full set, for callers that already offload to CPU.
GRAPH_CUT_AUTO_FLAGS: tuple[str, ...] = GRAPH_CUT_VRAM_FLAGS + GRAPH_CUT_STREAM_FLAGS

# Committed -1 is a placeholder (server signatures compare on it), swapped for a GiB budget at
# launch; 2 GiB reserve covers the child's CUDA context and cuBLAS; other negatives pass through.
GRAPH_CUT_BUDGET_RESERVE_BYTES = 2 << 30
GRAPH_CUT_MIN_BUDGET_BYTES = 1 << 30
GRAPH_CUT_RETRY_SCALE = 0.75
GRAPH_CUT_EXPLICIT_BUDGET_ENV = "UNSLOTH_SD_CPP_EXPLICIT_VRAM_BUDGET"


def explicit_vram_budget_enabled(env: Optional[dict] = None) -> bool:
    """Kill switch: ``UNSLOTH_SD_CPP_EXPLICIT_VRAM_BUDGET=0`` keeps sd.cpp's own "-1" free-VRAM reading."""
    import os

    environ = os.environ if env is None else env
    return str(environ.get(GRAPH_CUT_EXPLICIT_BUDGET_ENV, "")).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def graph_cut_budget_gib(
    free_bytes: Optional[int],
    *,
    reserve_bytes: int = GRAPH_CUT_BUDGET_RESERVE_BYTES,
    scale: float = 1.0,
) -> Optional[float]:
    """``--max-vram`` GiB for ``free_bytes`` free, or None (keep "-1"). Rounded DOWN so it never exceeds the plan."""
    if free_bytes is None:
        return None
    budget = (int(free_bytes) - int(reserve_bytes)) * float(scale)
    if budget < GRAPH_CUT_MIN_BUDGET_BYTES:
        return None
    return int(budget / float(1 << 30) * 100) / 100.0


def _format_gib(value: float) -> str:
    return f"{value:.2f}"


def max_vram_value(flags: Sequence[str]) -> Optional[str]:
    items = list(flags)
    for i, flag in enumerate(items):
        if flag == "--max-vram":
            return items[i + 1] if i + 1 < len(items) else None
    return None


def max_vram_is_auto(value: Optional[str]) -> bool:
    if value is None or "=" in value or "," in value:
        return False
    try:
        return float(value) < 0
    except ValueError:
        return False


def max_vram_is_placeholder(value: Optional[str]) -> bool:
    """Only the committed ``-1``; a computed UMA reserve (``-17.05``) is sd.cpp's to apply, not a placeholder."""
    if not max_vram_is_auto(value):
        return False
    return float(value) == float(GRAPH_CUT_VRAM_FLAGS[1])  # type: ignore[arg-type]


def with_max_vram_budget(
    flags: Sequence[str], budget: "Optional[float | dict[str, float]]"
) -> list[str]:
    """Replace only the ``-1`` placeholder (dict -> ``cuda0=6.25,cuda1=12.50``), never a user or UMA-fit value."""
    out = list(flags)
    if not budget:
        return out
    for i, flag in enumerate(out):
        if flag != "--max-vram" or i + 1 >= len(out) or not max_vram_is_placeholder(out[i + 1]):
            continue
        if isinstance(budget, dict):
            out[i + 1] = ",".join(f"{name}={_format_gib(gib)}" for name, gib in budget.items())
        else:
            out[i + 1] = _format_gib(float(budget))
    return out


def explicit_max_vram_gib(flags: Sequence[str]) -> "Optional[float | dict[str, float]]":
    value = max_vram_value(flags)
    if value is None or max_vram_is_auto(value):
        return None
    try:
        if "=" in value:
            out: dict[str, float] = {}
            for part in value.split(","):
                name, _, gib = part.partition("=")
                out[name.strip()] = float(gib)
            return out
        gib = float(value)
    except ValueError:
        return None
    return gib if gib > 0 else None


def scaled_vram_budget(
    budget: "float | dict[str, float]", scale: float
) -> "Optional[float | dict[str, float]]":
    """``budget * scale`` per device, or None once any device falls below ``GRAPH_CUT_MIN_BUDGET_BYTES``."""
    floor_gib = GRAPH_CUT_MIN_BUDGET_BYTES / float(1 << 30)

    def one(gib: float) -> Optional[float]:
        value = int(float(gib) * float(scale) * 100) / 100.0
        return value if value >= floor_gib else None

    if isinstance(budget, dict):
        out = {name: one(gib) for name, gib in budget.items()}
        if not out or any(v is None for v in out.values()):
            return None
        return out  # type: ignore[return-value]
    return one(float(budget))


# Not the model manager's "cannot make enough memory available": completed renders print it too.
_DEVICE_OOM_MARKERS: tuple[str, ...] = (
    "erroroutofdevicememory",
    "out_of_device_memory",
    "cudaerrormemoryallocation",
    "hiperroroutofmemory",
    "failed to allocate cuda",
    "failed to allocate rocm",
    "failed to allocate vulkan",
    "failed to allocate metal",
    "failed during workspace capacity check",
    "failed during workspace allocation",
    "failed during allocated capacity check",
)
# Bare "out of memory" counts only beside a device API name; host OOM is not cured by a smaller VRAM budget.
_DEVICE_OOM_CONTEXT: tuple[str, ...] = ("cuda", "hip", "rocm", "vulkan", "metal", "ggml_backend")
_HOST_OOM_MARKERS: tuple[str, ...] = (
    "host malloc",
    "host memory",
    "out_of_host_memory",
    "bad_alloc",
    "cannot allocate memory",
)


def is_device_oom_text(text: Optional[str]) -> bool:
    if not text:
        return False
    for line in str(text).lower().splitlines():
        if any(marker in line for marker in _HOST_OOM_MARKERS):
            continue
        if any(marker in line for marker in _DEVICE_OOM_MARKERS):
            return True
        if "out of memory" in line and any(word in line for word in _DEVICE_OOM_CONTEXT):
            return True
    return False


# sd.cpp ``fail_segment`` capacity-check stages (ggml_runner.cpp); "workspace allocation" is an allocator failure.
_SEGMENT_REFUSAL_MARKERS: tuple[str, ...] = (
    "failed during weight preparation",
    "failed during workspace capacity check",
    "failed during allocated capacity check",
)
# Allocator failures on the host RAM that weight preparation stages into, as well as on the device.
_ALLOCATION_FAILURE_MARKERS: tuple[str, ...] = (
    *_HOST_OOM_MARKERS,
    "erroroutofhostmemory",
    "failed to allocate",
    "backend buffer failed",
)
# sd.cpp fills free-512 MiB with cached weights; half leaves room when Windows defers releases.
IMAGE_VRAM_RETRY_SCALE = 0.5


def is_vram_refusal_text(text: Optional[str]) -> bool:
    """sd.cpp's model manager declined a segment for VRAM, and no allocation failed outright (that keeps its error)."""
    lines = str(text or "").lower().splitlines()
    if not any(marker in line for line in lines for marker in _SEGMENT_REFUSAL_MARKERS):
        return False
    return not any(
        "failed during" not in line
        and (
            is_device_oom_text(line)
            or any(marker in line for marker in _ALLOCATION_FAILURE_MARKERS)
        )
        for line in lines
    )


def image_vram_retry_budget(
    planned_free_mib: Optional[Mapping[str, int]], render_devices: Iterable[str] = ()
) -> Optional[str]:
    """``--max-vram`` for the image retry: half of each planned card's free VRAM (``CUDA0=..,CUDA1=..`` for several),
    skipping cards under the floor. None if none qualifies or a ``render_devices`` card does not."""
    planned = dict(planned_free_mib or {})
    budgets: dict[str, float] = {}
    for name, mib in planned.items():
        gib = graph_cut_budget_gib(int(mib) << 20, reserve_bytes = 0, scale = IMAGE_VRAM_RETRY_SCALE)
        if gib is not None:
            budgets[name] = gib
    if not budgets:
        return None
    known = {name.lower() for name in budgets}
    if any(str(device).lower() not in known for device in render_devices):
        return None
    if len(planned) == 1:
        return _format_gib(next(iter(budgets.values())))
    return ",".join(f"{name}={_format_gib(gib)}" for name, gib in budgets.items())


def device_backend_flags(
    device_name: Optional[str],
    offload: Optional[list[str]] = None,
    *,
    te_device: Optional[str] = None,
    vae_device: Optional[str] = None,
) -> list[str]:
    """Pins only modules the offload policy left on GPU, else sd.cpp uses ordinal 0 on mixed boxes; a later device flag would undo --clip-on-cpu."""
    if not device_name:
        return []
    flags = offload or []
    te = "cpu" if "--clip-on-cpu" in flags else (te_device or device_name)
    vae = "cpu" if "--vae-on-cpu" in flags else (vae_device or device_name)
    return ["--backend", f"diffusion={device_name},te={te},vae={vae}"]


def without_device_backend_flags(flags: Sequence[str]) -> list[str]:
    """Strips every --backend pair: sd.cpp concatenates repeats, so a CPU restart needs the pin gone; status and recipe read empty flags as no offload.
    A two-card block split's ``--auto-fit`` / ``--max-vram`` belong to its pin and go with it."""
    items = list(flags)
    split = any(
        f == "--backend" and i + 1 < len(items) and "&" in str(items[i + 1])
        for i, f in enumerate(items)
    )
    # ``--params-backend`` also names a device, so it is stripped with the pin
    paired = (
        ("--backend", "--params-backend", "--auto-fit", "--max-vram")
        if split
        else ("--backend", "--params-backend")
    )
    out: list[str] = []
    skip = False
    for flag in items:
        if skip:
            skip = False
            continue
        if flag in paired:
            skip = True
            continue
        out.append(flag)
    return out


# ggml-metal GGML_ABORTs on an unsupported op, killing sd-server mid-generation.
_GGML_UNSUPPORTED_OP_MARKERS = ("unsupported op", "ggml_abort")


def is_ggml_unsupported_op_abort(message: str) -> bool:
    """Only this abort is retried on CPU; OOM kills, real bugs and corrupt checkpoints are not."""
    text = (message or "").lower()
    return all(marker in text for marker in _GGML_UNSUPPORTED_OP_MARKERS)


# Bare --vae-tiling on CPU = 256 px tiles (slower, colour shift); largest tile host RAM allows.
CPU_VAE_TILE_ENV = "UNSLOTH_SD_CPP_VAE_TILE"
CPU_VAE_TILE_SIZES = (1024, 768, 512)
# Qwen-Image 2.1 measured 3889 MiB per 1024 px tile (worst family) + 30%.
CPU_VAE_DECODE_MIB_PER_MPX = 5120
# Older builds count latent cells (1024 = untiled).
VAE_TILE_PIXELS_HELP = "tile size for vae encode and decode in image pixels"


# A tile covering the image decodes it whole: untiled pixels, faster. Smaller tiles run GroupNorm per tile and shift
# tone on FLUX.2 (klein 4B: 31.3 dB at 1536 px, 25.9 dB at 2048 px vs untiled). sd-server fixes the tile at launch, so a
# measured family gets the largest whole tile the budget holds, then the ladder below. Values: ggml VAE buffer (MiB)
# of one whole decode on an L4; FLUX VAEs grow faster than area past 1536 px, so nothing past 2048 is extrapolated.
_FLUX2_VAE_WHOLE_MIB = ((2048, 17040), (1536, 6336))
_FLUX1_VAE_WHOLE_MIB = ((2048, 17028), (1536, 6336))
# Up to 1024 px the ladder below prices Qwen-Image 2.1's decoder; the FLUX ones need at most 3315 MiB per 1024 px tile on
# a card and 2818 MiB on the CPU, so a card or PC with that much room decodes 1024 px whole. Metal needs up to 6656 MiB.
_FLUX_VAE_SMALL_MIB = ((1024, 3315), (768, 1865), (512, 829))
_FLUX_VAE_SMALL_MIB_CPU = ((1024, 2818), (768, 1586), (512, 705))
_QWEN21_VAE_WHOLE_MIB = ((2048, 15552), (1536, 8748))
WHOLE_VAE_DECODE_MIB: dict[str, tuple[tuple[int, int], ...]] = {
    "flux.2-klein": _FLUX2_VAE_WHOLE_MIB,
    "flux.2-dev": _FLUX2_VAE_WHOLE_MIB,
    "flux.3-klein": _FLUX2_VAE_WHOLE_MIB,
    "flux.3-klein-base": _FLUX2_VAE_WHOLE_MIB,
    "z-image": _FLUX1_VAE_WHOLE_MIB,
    "flux.1": _FLUX1_VAE_WHOLE_MIB,
    "flux.1-kontext": _FLUX1_VAE_WHOLE_MIB,
    "chroma": _FLUX1_VAE_WHOLE_MIB,
    "qwen-image-2.1": _QWEN21_VAE_WHOLE_MIB,
}
# Query-chunked VAE attention (unslothai/stable-diffusion.cpp#113). FLUX.1 shares the mid block, measured on FLUX.2 klein.
# Vulkan rows price unified memory as VRAM + RAM buffers (Windows' 2 GiB buffer cap keeps upsample tensors in RAM).
_FLUX2_VAE_WHOLE_MIB_CHUNKED = ((2048, 11264), (1536, 6336))
_FLUX1_VAE_WHOLE_MIB_CHUNKED = ((2048, 11264), (1536, 6336))
WHOLE_VAE_DECODE_MIB_CHUNKED: dict[str, tuple[tuple[int, int], ...]] = {
    **WHOLE_VAE_DECODE_MIB,
    "flux.2-klein": _FLUX2_VAE_WHOLE_MIB_CHUNKED,
    "flux.2-dev": _FLUX2_VAE_WHOLE_MIB_CHUNKED,
    "flux.3-klein": _FLUX2_VAE_WHOLE_MIB_CHUNKED,
    "flux.3-klein-base": _FLUX2_VAE_WHOLE_MIB_CHUNKED,
    "z-image": _FLUX1_VAE_WHOLE_MIB_CHUNKED,
    "flux.1": _FLUX1_VAE_WHOLE_MIB_CHUNKED,
    "flux.1-kontext": _FLUX1_VAE_WHOLE_MIB_CHUNKED,
    "chroma": _FLUX1_VAE_WHOLE_MIB_CHUNKED,
}
_VULKAN_FLUX2_VAE_WHOLE_MIB = {
    "linux": ((2048, 18440), (1536, 8181)),
    "win32": ((2048, 18440), (1536, 11061)),
}
VULKAN_WHOLE_VAE_FAMILIES = frozenset(
    {"flux.2-klein", "flux.2-dev", "flux.3-klein", "flux.3-klein-base"}
)
# Decoders with group normalization: the FLUX.1 and FLUX.2 VAEs.
GROUP_NORM_VAE_FAMILIES = frozenset(WHOLE_VAE_DECODE_MIB) - {"qwen-image-2.1"}
# Not measured on Metal.
METAL_UNMEASURED_VAE_FAMILIES = frozenset({"flux.3-klein", "flux.3-klein-base"})
# Margin on the measured buffer: the card retries a failed allocation with halved tiles, the CPU has no retry.
GPU_WHOLE_VAE_MARGIN = 1.15
CPU_WHOLE_VAE_MARGIN = 1.3


def vae_attn_chunked(binary: Optional[str]) -> bool:
    return _fork_release_since(binary, "e027360")


def whole_vae_tiles(
    family: Optional[str],
    backend: Optional[str] = None,
    binary: Optional[str] = None,
    platform: Optional[str] = None,
) -> tuple[tuple[int, int], ...]:
    """(tile edge px, MiB) pairs to try before the per-tile ladder for ``family``, largest first; () if unmeasured."""
    import sys

    name = (family or "").strip().lower()
    chunked = vae_attn_chunked(binary)
    where = (backend or "").strip().lower()
    if where == "metal" and name in METAL_UNMEASURED_VAE_FAMILIES:
        return ()
    small: tuple[tuple[int, int], ...] = ()
    if name in GROUP_NORM_VAE_FAMILIES and where != "metal":
        small = _FLUX_VAE_SMALL_MIB_CPU if where == "cpu" else _FLUX_VAE_SMALL_MIB
    if where == "vulkan":
        if not chunked or name not in VULKAN_WHOLE_VAE_FAMILIES:
            return small
        return _VULKAN_FLUX2_VAE_WHOLE_MIB.get(platform or sys.platform, ()) + small
    return (WHOLE_VAE_DECODE_MIB_CHUNKED if chunked else WHOLE_VAE_DECODE_MIB).get(name, ()) + small


def cpu_vae_tile_size(
    spare_mib: Optional[int],
    env: Optional[dict] = None,
    whole_tiles: Sequence[tuple[int, int]] = (),
) -> Optional[int]:
    """Tile edge (px) for the CPU VAE, None = 256 px. Env 0/off keeps 256, a number pins it. ``whole_tiles``
    (``whole_vae_tiles``) are tried first."""
    import os

    forced = ((env if env is not None else os.environ).get(CPU_VAE_TILE_ENV) or "").strip().lower()
    if forced in ("0", "off", "false", "no"):
        return None
    if forced.isdigit() and int(forced) >= 64:
        return int(forced)
    if spare_mib is None:
        return None
    for side, mib in whole_tiles:
        if int(mib * CPU_WHOLE_VAE_MARGIN) <= spare_mib:
            return int(side)
    for size in CPU_VAE_TILE_SIZES:
        if CPU_VAE_DECODE_MIB_PER_MPX * (size / 1024) ** 2 <= spare_mib:
            return size
    return None


# The offload path can decode on the card instead when it has the room. --offload-to-cpu keeps every weight in host
# RAM and copies a model's weights to the card only while it runs; the denoiser's copies are evicted (least recently
# used first) when the decode asks for more than is free, and the copies are dropped when the request ends, so the
# decode has the card's free VRAM. Measured on an L4 (12 vCPU), 1024 px: the whole CUDA decode takes 1.2 s (FLUX.2
# klein 4B) / 2.5 s (Qwen-Image 2.1) against 66 / 109 s for the whole CPU decode, the render's peak VRAM is unchanged
# (the denoiser's peak is higher), and the idle server keeps about 0.5 GB more in its CUDA buffer cache.
GPU_VAE_ENV = "UNSLOTH_SD_CPP_VAE_GPU"
GPU_VAE_TILE_SIZES = (1024, 768, 512, 256)
# MiB of CUDA decode buffer per 1024x1024 tile (direct conv), from whole-decode minus 512 px-tile peaks: Qwen-Image 2.1
# 4459, FLUX.2 3315; + 25%.
GPU_VAE_DECODE_MIB_PER_MPX = 5632


def gpu_vae_tile_size(
    free_mib: Optional[int],
    vae_mib: Optional[int],
    env: Optional[dict] = None,
    whole_tiles: Sequence[tuple[int, int]] = (),
) -> Optional[int]:
    """Tile edge (px) for decoding the offload path's VAE on the card, or None to keep it on the CPU.

    ``free_mib``: card VRAM free after the card reserve (None = unread, keeps the CPU). ``vae_mib``: the VAE file,
    counted twice (its weights may be widened to f32 on the card). Takes the largest tile whose decode buffer fits
    beside them, ``whole_tiles`` (``whole_vae_tiles``) first; sd.cpp still halves the tile if an allocation
    fails. ``UNSLOTH_SD_CPP_VAE_GPU``: 0 / off keeps the VAE on the CPU."""
    forced = ((env if env is not None else os.environ).get(GPU_VAE_ENV) or "").strip().lower()
    if forced in ("0", "off", "false", "no") or free_mib is None:
        return None
    room = int(free_mib) - 2 * max(int(vae_mib or 0), 0)
    for side, mib in whole_tiles:
        if int(mib * GPU_WHOLE_VAE_MARGIN) <= room:
            return int(side)
    for size in GPU_VAE_TILE_SIZES:
        if GPU_VAE_DECODE_MIB_PER_MPX * (size / 1024) ** 2 <= room:
            return size
    return None


# The text encoder follows the VAE onto the card when there is room, its weights staying in host
# RAM; sd.cpp segments it to live free VRAM, prefetching the next segment, then evicts it for the
# denoiser; below GPU_TE_MIN_FREE_MIB free VRAM (after the card reserve) it stays on CPU.
GPU_TE_ENV = "UNSLOTH_SD_CPP_TE_GPU"
GPU_TE_MIN_FREE_MIB = 6000


def gpu_te_fits(free_mib: Optional[int], env: Optional[dict] = None) -> bool:
    """True when the offload path's text encoder may run on the card: ``free_mib`` (card free after the reserve, None =
    unread) is at least ``GPU_TE_MIN_FREE_MIB``. ``UNSLOTH_SD_CPP_TE_GPU``: 0 / off keeps it on the CPU."""
    forced = ((env if env is not None else os.environ).get(GPU_TE_ENV) or "").strip().lower()
    if forced in ("0", "off", "false", "no") or free_mib is None:
        return False
    return int(free_mib) >= GPU_TE_MIN_FREE_MIB


# Families whose offload-load encode measured faster on Metal (weights stay in host RAM); Z-Image did not.
METAL_OFFLOAD_TE_FAMILIES = frozenset({"flux.2-klein", "qwen-image-2.1"})
# About 2.8x the measured klein footprint rise.
METAL_TE_SPARE_MIB = 2048


def metal_te_fits(
    family: Optional[str],
    spare_mib: Optional[int],
    vae_mib: Optional[int],
    tile: Optional[int],
    whole_tiles: Sequence[tuple[int, int]] = (),
    env: Optional[dict] = None,
) -> bool:
    """True when a Metal offload load may encode on the GPU: a ``METAL_OFFLOAD_TE_FAMILIES`` family whose VAE decodes
    on Metal (``tile``), with ``METAL_TE_SPARE_MIB`` of host RAM (``spare_mib``) left beside the VAE and its decode
    buffer. ``UNSLOTH_SD_CPP_TE_GPU``: 0 / off keeps it on the CPU."""
    forced = ((env if env is not None else os.environ).get(GPU_TE_ENV) or "").strip().lower()
    name = (family or "").strip().lower()
    if forced in ("0", "off", "false", "no") or spare_mib is None or not tile:
        return False
    if name not in METAL_OFFLOAD_TE_FAMILIES:
        return False
    whole = dict(whole_tiles)
    if int(tile) in whole:
        decode = int(whole[int(tile)] * GPU_WHOLE_VAE_MARGIN)
    else:
        decode = int(GPU_VAE_DECODE_MIB_PER_MPX * (int(tile) / 1024) ** 2)
    left = int(spare_mib) - 2 * max(int(vae_mib or 0), 0) - decode
    return left >= METAL_TE_SPARE_MIB


def sd_cpp_vae_tile_size_in_pixels(binary: Optional[str]) -> bool:
    """Fails closed."""
    import os

    if not binary:
        return False
    try:
        st = os.stat(binary)
    except OSError:
        return False
    return _vae_tile_pixels_in_help(str(binary), st.st_size, st.st_mtime_ns)


@functools.lru_cache(maxsize = 16)
def _vae_tile_pixels_in_help(binary: str, size: int, mtime_ns: int) -> bool:
    from core.inference.sd_cpp_backend import _sd_cpp_probe_output
    text = _sd_cpp_probe_output(binary, "--help")
    return text is not None and VAE_TILE_PIXELS_HELP in " ".join(text.split())


# Fork #165: tiles share the picture's normalization, at the price of a first pass. Few full-width strips win it back.
VAE_SHARED_NORM_HELP = "tiles are normalized alike"
VAE_SMALL_TILE = 256
VAE_STRIP_OVERLAP = 64
VaeTile = tuple[int, int, Optional[float]]
# ``moss-image``: a FLUX VAE whose whole decode was not measured.
SHARED_NORM_VAE_FAMILIES = GROUP_NORM_VAE_FAMILIES | {"moss-image"}


@functools.lru_cache(maxsize = 16)
def _vae_shared_norm_in_help(binary: str, size: int, mtime_ns: int) -> bool:
    from core.inference.sd_cpp_backend import _sd_cpp_probe_output
    text = _sd_cpp_probe_output(binary, "--help")
    return text is not None and VAE_SHARED_NORM_HELP in " ".join(text.split())


def sd_cpp_vae_tiles_share_norm(binary: Optional[str]) -> bool:
    """Fails closed."""
    try:
        st = os.stat(binary or "")
    except OSError:
        return False
    return _vae_shared_norm_in_help(str(binary), st.st_size, st.st_mtime_ns)


def shared_norm_vae_tile(width: int, height: int, tile: int) -> Optional[VaeTile]:
    """Strips of at most ``tile`` squared pixels, or squares where those would be too thin. None = keep ``tile``."""
    best: Optional[tuple[float, VaeTile]] = None
    for cut, span, wide in ((height, width, True), (width, height, False)):
        most = tile * tile // span // 16 * 16
        if most < VAE_SMALL_TILE:
            continue
        count = max(2, -((VAE_STRIP_OVERLAP - cut) // (most - VAE_STRIP_OVERLAP)))
        side = -(-(cut + VAE_STRIP_OVERLAP * (count - 1)) // (count * 16)) * 16
        cost = count * side / cut
        if best is None or cost < best[0]:
            overlap = round(1 - (cut - side) / ((count - 1) * side), 5)
            best = cost, ((span, side, overlap) if wide else (side, span, overlap))
    if best is not None:
        return best[1]
    side = max(VAE_SMALL_TILE, -(-max(width, height) // 256) * 64)
    return (side, side, None) if side < tile else None


def vae_tile_for_picture(
    flags: Sequence[str],
    family: Optional[str],
    binary: Optional[str],
    width: int,
    height: int,
    whole: bool = True,
) -> Optional[VaeTile]:
    """(w, h, overlap) of the VAE tile for one picture, in px and as a fraction of the tile (None = the engine's
    default). None = the tile of the load's ``flags``. That tile is a square, so what it says is how many pixels fit at
    once: a picture with no more of them (1536x640 in a 1024 px tile) is decoded whole, unless ``whole`` is False. A
    larger one gets ``shared_norm_vae_tile`` where the build keeps its colours."""
    flags, name = list(flags or ()), (family or "").strip().lower()
    whole = whole and name in WHOLE_VAE_DECODE_MIB
    if "--vae-tiling" not in flags or not (whole or name in SHARED_NORM_VAE_FAMILIES):
        return None
    if not sd_cpp_vae_tile_size_in_pixels(binary):
        return None
    try:
        tile = int(flags[flags.index("--vae-tile-size") + 1]) if "--vae-tile-size" in flags else 0
    except (ValueError, IndexError):
        return None
    tile = tile or VAE_SMALL_TILE
    width, height = int(width), int(height)
    if width <= tile and height <= tile:
        return None
    # The engine rounds a tile down to whole latents (8 or 16 px).
    width, height = -(-width // 16) * 16, -(-height // 16) * 16
    if whole and width * height <= tile * tile:
        return width, height, None
    if name in SHARED_NORM_VAE_FAMILIES and sd_cpp_vae_tiles_share_norm(binary):
        return shared_norm_vae_tile(width, height, tile)
    return None


def with_vae_tile(flags: Sequence[str], tile: Optional[VaeTile]) -> list[str]:
    """``flags`` with their VAE tile replaced by ``tile`` (``vae_tile_for_picture``)."""
    out = list(flags or ())
    if tile is None:
        return out
    if "--vae-tile-size" in out:
        at = out.index("--vae-tile-size")
        del out[at : at + 2]
    out += ["--vae-tile-size", f"{tile[0]}x{tile[1]}"]
    return out if tile[2] is None else out + ["--vae-tile-overlap", str(tile[2])]


def offload_flags(
    policy: str,
    *,
    vae_tiling: bool = False,
    diffusion_fa: bool = False,
    vae_on_cpu: bool = True,
    vae_tile_size: Optional[int] = None,
    te_on_cpu: bool = True,
) -> list[str]:
    """vae_on_cpu=False drops only --vae-on-cpu: families whose VAE cannot run on the CPU path, and an offload load
    whose card holds the decode (``gpu_vae_tile_size``). te_on_cpu=False drops --clip-on-cpu (``gpu_te_fits``)."""
    flags: list[str] = []
    fa = diffusion_fa
    tile = vae_tiling
    if policy in (OFFLOAD_GROUP, OFFLOAD_MODEL, OFFLOAD_SEQUENTIAL):
        flags.append("--offload-to-cpu")
        fa = True
    if policy in (OFFLOAD_MODEL, OFFLOAD_SEQUENTIAL):
        if te_on_cpu:
            flags.append("--clip-on-cpu")
        if vae_on_cpu:
            flags.append("--vae-on-cpu")
        tile = True
    if fa:
        flags.append("--diffusion-fa")
    if tile:
        flags.append("--vae-tiling")
    # Stable order, de-duplicated (a forced flag can coincide with a policy one).
    seen: set[str] = set()
    out: list[str] = []
    for f in flags:
        if f not in seen:
            seen.add(f)
            out.append(f)
    # A GPU VAE keeps sd.cpp's halving retry on OOM whatever the starting tile.
    if tile and vae_tile_size:
        out += ["--vae-tile-size", str(int(vae_tile_size))]
    return out


# H3 VAE tiler: --vae-tile-overlap is a minimum overlap fraction (0.5 unset); 0.25 = the reference 64 px layout.
H3_VAE_TILE_OVERLAP = "0.25"


def with_h3_vae_tile_overlap(flags: "tuple[str, ...] | list[str]") -> tuple[str, ...]:
    """``flags`` plus ``--vae-tile-overlap 0.25`` when they tile the VAE and set no overlap, else unchanged."""
    flags = tuple(flags)
    if "--vae-tiling" not in flags or "--vae-tile-overlap" in flags:
        return flags
    return flags + ("--vae-tile-overlap", H3_VAE_TILE_OVERLAP)


# sd-cli's own <lora:NAME:W> pattern; it loads an absolute NAME from anywhere, whatever --lora-model-dir says.
_LORA_TAG_RE = re.compile(r"<lora:([^:>]+):([^>]+)>")


def strip_lora_tags(prompt: str) -> str:
    """Strips LoRA tags to a fixed point so split ones cannot rejoin, plus any dangling <lora:."""
    out, prev = prompt, None
    while prev != out:
        prev = out
        out = _LORA_TAG_RE.sub("", out).replace("<lora:", "")
    if out == prompt:
        return prompt
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def build_sd_cpp_command(
    binary: str,
    files: SdCppModelFiles,
    params: SdCppGenParams,
    *,
    output_path: str,
    offload: Optional[list[str]] = None,
    threads: Optional[int] = None,
    verbose: bool = False,
    extra_args: Optional[list[str]] = None,
) -> list[str]:
    """``extra_args`` go last because sd.cpp's parser is last-wins, so a user can override any flag."""
    if not files.diffusion_model:
        raise ValueError("diffusion_model path is required")
    if not (params.prompt or "").strip():
        raise ValueError("prompt is required")
    if params.mask and not params.init_img:
        raise ValueError("init_img is required when mask is set (inpaint needs a source image)")

    cmd: list[str] = [binary, "--mode", DEFAULT_MODE, "--diffusion-model", files.diffusion_model]
    for flag, value in (
        ("--vae", files.vae),
        ("--clip_l", files.clip_l),
        ("--clip_g", files.clip_g),
        ("--t5xxl", files.t5xxl),
        ("--llm", files.llm),
        ("--llm_vision", files.llm_vision),
        ("--qwen2vl", files.qwen2vl),
        ("--tokenizer", files.tokenizer),
    ):
        if value:
            cmd += [flag, value]

    # Tags are only honoured against a lora_dir the caller filled with validated adapters.
    prompt = params.prompt if params.lora_dir else strip_lora_tags(params.prompt)
    cmd += ["--prompt", prompt]
    if params.negative_prompt:
        cmd += ["--negative-prompt", params.negative_prompt]
    if params.init_img:
        cmd += ["--init-img", params.init_img]
    if params.strength is not None:
        cmd += ["--strength", _fmt_float(params.strength)]
    if params.mask:
        cmd += ["--mask", params.mask]
    for ref in params.ref_images:
        cmd += ["--ref-image", ref]
    if params.qwen_image_layers is not None:
        cmd += ["--qwen-image-layers", str(int(params.qwen_image_layers))]
    # LoRA: the directory to scan; individual LoRAs are <lora:name:w> tags in prompt.
    if params.lora_dir:
        cmd += ["--lora-model-dir", params.lora_dir]
    if params.lora_apply_mode:
        cmd += ["--lora-apply-mode", params.lora_apply_mode]
    # Unset dims are omitted for image-conditioned runs so sd.cpp derives size; txt2img defaults to 1024.
    if params.width is not None or params.height is not None:
        w = int(params.width) if params.width is not None else 1024
        h = int(params.height) if params.height is not None else 1024
        cmd += ["--width", str(w), "--height", str(h)]
    elif not (params.init_img or params.ref_images):
        cmd += ["--width", "1024", "--height", "1024"]
    if params.steps is not None:
        cmd += ["--steps", str(int(params.steps))]
    if params.cfg_scale is not None:
        cmd += ["--cfg-scale", _fmt_float(params.cfg_scale)]
    if params.guidance is not None:
        cmd += ["--guidance", _fmt_float(params.guidance)]
    if params.sampling_method:
        cmd += ["--sampling-method", str(params.sampling_method)]
    if params.scheduler:
        cmd += ["--scheduler", str(params.scheduler)]
    if params.seed is not None:
        cmd += ["--seed", str(int(params.seed))]
    if params.rng:
        cmd += ["--rng", str(params.rng)]
    if params.batch_count and params.batch_count != 1:
        # The runner collects only --output, so a CLI batch drops images; use the server API.
        raise ValueError(
            "sd-cli runs are single-image; use the sdcpp server API for batch generation."
        )

    cmd += ["--output", output_path]
    if threads is not None:
        cmd += ["--threads", str(int(threads))]
    offload = list(offload or [])
    if offload:
        cmd += with_module_flash_attn(offload, binary)
    cmd += metal_placement_flags(offload)
    cmd += mmap_flags(binary, extra_args, offload)
    if verbose:
        cmd += ["-v"]
    if extra_args:
        cmd += list(extra_args)
    return cmd


# Refs are pre-sized; use max (match is not idempotent after the snap); pre-#2177 ignores it.
H3_SIZED_REF_IMAGE_ARGS = "ref_image_size=max"


def _video_command_head(files: SdCppModelFiles, params: Any, binary: str) -> list[str]:
    if params.width <= 0 or params.height <= 0 or params.num_frames <= 0:
        raise ValueError("width, height, and num_frames must be positive")
    return [binary, "--mode", "vid_gen", "--diffusion-model", str(files.diffusion_model)]


def _given_flags(*pairs: tuple[str, Optional[str]]) -> list[str]:
    return [part for flag, value in pairs if value for part in (flag, value)]


def _video_sampling_args(params: Any) -> list[str]:
    cmd = [
        "--cfg-scale",
        _fmt_float(params.cfg_scale),
        "--width",
        str(int(params.width)),
        "--height",
        str(int(params.height)),
        "--rng",
        "cpu",
        "--fps",
        str(int(params.fps)),
        "--video-frames",
        str(int(params.num_frames)),
    ]
    if params.steps is not None:
        cmd += ["--steps", str(int(params.steps))]
    if params.sample_method:
        cmd += ["--sampling-method", str(params.sample_method)]
    return cmd


def _video_command_tail(
    binary: str,
    *,
    output_path: str,
    offload: Optional[list[str]],
    threads: Optional[int],
    verbose: bool,
    extra_args: Optional[list[str]],
) -> list[str]:
    cmd = ["--output", output_path]
    if threads is not None:
        cmd += ["--threads", str(int(threads))]
    offload = list(offload or [])
    if offload:
        cmd += with_module_flash_attn(offload, binary)
    cmd += metal_placement_flags(offload)
    cmd += mmap_flags(binary, extra_args, offload)
    if verbose:
        cmd.append("-v")
    return cmd + list(extra_args or ())


def build_sd_cpp_video_command(
    binary: str,
    files: SdCppModelFiles,
    params: SdCppVideoGenParams,
    *,
    output_path: str,
    offload: Optional[list[str]] = None,
    threads: Optional[int] = None,
    verbose: bool = False,
    extra_args: Optional[list[str]] = None,
) -> list[str]:
    """Build one MiniMax-H3 audio-video ``sd-cli`` command (text-only, or keyframe-conditioned)."""
    if not files.diffusion_model:
        raise ValueError("diffusion_model path is required")
    if not files.vae:
        raise ValueError("MiniMax-H3 video generation requires a video VAE")
    if not files.llm:
        raise ValueError("MiniMax-H3 video generation requires its Qwen3-VL text encoder")
    if not (params.prompt or "").strip():
        raise ValueError("prompt is required")
    cmd = _video_command_head(files, params, binary)
    # Reject incompatible partitions before loading the model.
    if (params.init_img or params.end_img) and (
        params.ref_images or params.ref_videos or params.ref_audios
    ):
        raise ValueError(
            "MiniMax-H3 keyframes and references cannot be combined: they run against "
            "different denoiser partitions."
        )
    _check_ref_video_audio_indices(params)
    cmd += _given_flags(
        ("--vae", files.vae),
        ("--audio-vae", files.audio_vae),
        ("--llm", files.llm),
        ("--llm_vision", files.llm_vision),
        ("--tokenizer", files.tokenizer),
        ("--init-img", params.init_img),
        ("--end-img", params.end_img),
        *(("--ref-image", ref) for ref in params.ref_images),
        ("--ref-image-args", H3_SIZED_REF_IMAGE_ARGS if params.ref_images else None),
        *(("--ref-video", ref) for ref in params.ref_videos),
        *(("--ref-video-audio", ref) for ref in params.ref_video_audios),
        *(("--ref-video-audio-index", str(int(i))) for i in params.ref_video_audio_indices),
        *(("--ref-audio", ref) for ref in params.ref_audios),
    )
    # Video has no LoRA selection, so no prompt tag is legitimate.
    cmd += ["--prompt", strip_lora_tags(params.prompt), *_video_sampling_args(params)]
    if params.scheduler:
        cmd += ["--scheduler", str(params.scheduler)]
    if params.flow_shift is not None:
        cmd += ["--flow-shift", _fmt_float(params.flow_shift)]
    if params.audio_flow_shift is not None:
        cmd += ["--audio-flow-shift", _fmt_float(params.audio_flow_shift)]
    if params.seed is not None:
        cmd += ["--seed", str(int(params.seed))]
    if params.lossless_output:
        cmd.append("--lossless-video")
    return cmd + _video_command_tail(
        binary,
        output_path = output_path,
        offload = offload,
        threads = threads,
        verbose = verbose,
        extra_args = extra_args,
    )


def _sigma_list(sigmas: Sequence[float]) -> list[float]:
    return [float(s) for s in (*sigmas, 0.0)]


def _sigma_arg(sigmas: Sequence[float]) -> str:
    return ",".join(repr(s) for s in _sigma_list(sigmas))


def hires_upscaler_ref(path: str) -> tuple[str, str]:
    """``(folder, name)``: sd.cpp takes the model's name without its extension, looked up in the folder."""
    folder, _, name = path.replace("\\", "/").rpartition("/")
    return folder or ".", name.rpartition(".")[0] or name


def _high_noise_cfg(params: SdCppClipParams) -> float:
    return params.cfg_scale if params.high_noise_cfg_scale is None else params.high_noise_cfg_scale


def _check_clip(params: SdCppClipParams) -> None:
    if not (params.prompt or "").strip():
        raise ValueError("prompt is required")
    if params.width <= 0 or params.height <= 0 or params.num_frames <= 0:
        raise ValueError("width, height, and num_frames must be positive")


def build_sd_cpp_clip_command(
    binary: str,
    files: SdCppModelFiles,
    params: SdCppClipParams,
    *,
    output_path: str,
    offload: Optional[list[str]] = None,
    threads: Optional[int] = None,
    verbose: bool = False,
    extra_args: Optional[list[str]] = None,
) -> list[str]:
    """Build one Wan or LTX ``sd-cli`` command."""
    for value, what in (
        (files.diffusion_model, "diffusion_model path"),
        (files.vae, "video VAE"),
        (files.t5xxl or files.llm, "text encoder"),
    ):
        if not value:
            raise ValueError(f"{what} is required")
    _check_clip(params)
    cmd = _video_command_head(files, params, binary) + _given_flags(
        ("--high-noise-diffusion-model", files.high_noise_diffusion_model),
        ("--vae", files.vae),
        ("--audio-vae", files.audio_vae),
        ("--t5xxl", files.t5xxl),
        ("--llm", files.llm),
        ("--embeddings-connectors", files.embeddings_connectors),
        ("--init-img", params.init_img),
        ("--end-img", params.end_img),
    )
    cmd += ["--prompt", strip_lora_tags(params.prompt)]
    if (params.negative_prompt or "").strip():
        cmd += ["--negative-prompt", strip_lora_tags(params.negative_prompt)]
    cmd += _video_sampling_args(params)
    if files.high_noise_diffusion_model:
        cmd += ["--high-noise-cfg-scale", _fmt_float(_high_noise_cfg(params))]
        if params.sample_method:
            cmd += ["--high-noise-sampling-method", str(params.sample_method)]
        if params.moe_boundary is not None:
            cmd += ["--moe-boundary", _fmt_float(params.moe_boundary)]
    if params.flow_shift is not None:
        cmd += ["--flow-shift", _fmt_float(params.flow_shift)]
    if params.strength is not None and (params.init_img or params.end_img):
        cmd += ["--strength", _fmt_float(params.strength)]
    if params.sigmas:
        cmd += ["--sigmas", _sigma_arg(params.sigmas)]
    if params.hires_upscaler:
        folder, name = hires_upscaler_ref(params.hires_upscaler)
        cmd += ["--hires", "--hires-upscalers-dir", folder, "--hires-upscaler", name]
        if params.hires_sigmas:
            cmd += ["--hires-sigmas", _sigma_arg(params.hires_sigmas)]
    if params.seed is not None:
        cmd += ["--seed", str(int(params.seed))]
    if params.lossless_output:
        cmd.append("--lossless-video")
    if params.preview_path:
        cmd += ["--preview", "proj", "--preview-path", params.preview_path]
    return cmd + _video_command_tail(
        binary,
        output_path = output_path,
        offload = offload,
        threads = threads,
        verbose = verbose,
        extra_args = extra_args,
    )


def build_clip_request(
    files: SdCppModelFiles,
    params: SdCppClipParams,
    *,
    init_image_b64: Optional[str] = None,
    end_image_b64: Optional[str] = None,
    preview: bool = False,
) -> dict:
    """``build_sd_cpp_clip_command`` as an sd-server ``vid_gen`` body (examples/server/api.md). The upscaler folder,
    offload, tiling and rng are server flags."""
    _check_clip(params)
    sample: dict = {"guidance": {"txt_cfg": float(params.cfg_scale)}}
    if params.steps is not None:
        sample["sample_steps"] = int(params.steps)
    if params.sample_method:
        sample["sample_method"] = str(params.sample_method)
    if params.flow_shift is not None:
        sample["flow_shift"] = float(params.flow_shift)
    if params.sigmas:
        sample["custom_sigmas"] = _sigma_list(params.sigmas)
    req: dict = {
        "prompt": strip_lora_tags(params.prompt),
        "width": int(params.width),
        "height": int(params.height),
        "video_frames": int(params.num_frames),
        "fps": int(params.fps),
        "sample_params": sample,
        "output_format": LOSSLESS_SERVER_FORMAT,
    }
    if (params.negative_prompt or "").strip():
        req["negative_prompt"] = strip_lora_tags(params.negative_prompt)
    if files.high_noise_diffusion_model:
        # -1 splits ``sample_steps`` at the boundary, as sd-cli does; the server's own default adds a full second pass.
        high: dict = {"sample_steps": -1, "guidance": {"txt_cfg": float(_high_noise_cfg(params))}}
        if params.sample_method:
            high["sample_method"] = str(params.sample_method)
        req["high_noise_sample_params"] = high
        if params.moe_boundary is not None:
            req["moe_boundary"] = float(params.moe_boundary)
    if init_image_b64:
        req["init_image"] = init_image_b64
    if end_image_b64:
        req["end_image"] = end_image_b64
    if params.strength is not None and (init_image_b64 or end_image_b64):
        req["strength"] = float(params.strength)
    if params.hires_upscaler:
        hires: dict = {"enabled": True, "upscaler": hires_upscaler_ref(params.hires_upscaler)[1]}
        if params.hires_sigmas:
            hires["custom_sigmas"] = _sigma_list(params.hires_sigmas)
        req["hires"] = hires
    if params.seed is not None:
        req["seed"] = int(params.seed)
    if preview:
        req["preview"] = "proj"
    return req


def build_sd_cpp_upscale_command(
    binary: str,
    params: SdCppUpscaleParams,
    *,
    output_path: str,
    verbose: bool = False,
    extra_args: Optional[list[str]] = None,
) -> list[str]:
    """Build the ``sd-cli --mode upscale`` argv (ESRGAN). A distinct run mode: input image + ESRGAN
    model, no prompt or text encoders. ``repeats`` runs the upscaler N times (each a fixed scale)."""
    if not params.input_image:
        raise ValueError("input_image is required for upscale")
    if not params.upscale_model:
        raise ValueError("upscale_model is required for upscale")
    # Reject repeats below 1 explicitly: a truthiness guard would swallow repeats=0 into sd-cli's one-pass default.
    if params.repeats < 1:
        raise ValueError("repeats must be >= 1 for upscale")
    cmd: list[str] = [
        binary,
        "--mode",
        "upscale",
        "--init-img",
        params.input_image,
        "--upscale-model",
        params.upscale_model,
    ]
    if params.repeats != 1:
        cmd += ["--upscale-repeats", str(int(params.repeats))]
    if params.tile_size is not None:
        cmd += ["--upscale-tile-size", str(int(params.tile_size))]
    cmd += ["--output", output_path]
    # Same paravirtual-GPU CPU placement as generation; an explicit --backend in extra_args wins.
    if metal_is_paravirtual() and "--backend" not in (extra_args or ()):
        cmd += list(CPU_BACKEND_FLAGS)
    if verbose:
        cmd += ["-v"]
    if extra_args:
        cmd += list(extra_args)
    return cmd


def build_sd_cpp_server_command(
    binary: str,
    files: SdCppModelFiles,
    *,
    host: str,
    port: int,
    vae_format: Optional[str] = None,
    offload: Optional[list[str]] = None,
    native_speed: Optional[str] = None,
    threads: Optional[int] = None,
    scratch_dir: Optional[str] = None,
    verbose: bool = False,
    extra_args: Optional[list[str]] = None,
    accelerator: Optional[str] = None,
    rng: Optional[str] = None,
    metal_vae_conv_direct: bool = False,
) -> list[str]:
    """Those dir flags all point at ``scratch_dir``, which must exist: sd-server fails on a missing dir."""
    if not files.diffusion_model:
        raise ValueError("diffusion_model path is required")

    cmd: list[str] = [binary, "--diffusion-model", files.diffusion_model]
    for flag, value in (
        ("--high-noise-diffusion-model", files.high_noise_diffusion_model),
        ("--embeddings-connectors", files.embeddings_connectors),
        ("--vae", files.vae),
        # Without it a resident vid_gen server renders a silent clip.
        ("--audio-vae", files.audio_vae),
        ("--clip_l", files.clip_l),
        ("--clip_g", files.clip_g),
        ("--t5xxl", files.t5xxl),
        ("--llm", files.llm),
        ("--llm_vision", files.llm_vision),
        ("--qwen2vl", files.qwen2vl),
        ("--tokenizer", files.tokenizer),
    ):
        if value:
            cmd += [flag, value]
    if vae_format:
        cmd += ["--vae-format", vae_format]
    # A server-wide flag: the request body has no rng field.
    if rng:
        cmd += ["--rng", str(rng)]
    cmd += ["--listen-ip", str(host), "--listen-port", str(int(port))]
    if scratch_dir:
        cmd += [
            "--lora-model-dir",
            scratch_dir,
            "--hires-upscalers-dir",
            scratch_dir,
            "--embd-dir",
            scratch_dir,
        ]
    if threads is not None:
        cmd += ["--threads", str(int(threads))]

    offload = list(offload or [])
    # De-dup speed flags against offload (may already include --diffusion-fa); then the module form of it.
    placement = metal_placement_flags(offload)
    backend_args = [*offload, *placement, *(extra_args or ())]
    speed = speed_flags_without(
        native_speed_flags(native_speed, backend_args, accelerator, binary, metal_vae_conv_direct),
        offload,
    )
    cmd += with_module_flash_attn([*offload, *speed], binary)
    cmd += placement
    cmd += mmap_flags(binary, extra_args, offload)
    if verbose:
        cmd += ["-v"]
    if extra_args:
        cmd += list(extra_args)
    return cmd


def build_img_gen_request(
    *,
    prompt: str,
    negative_prompt: Optional[str] = None,
    width: int = 1024,
    height: int = 1024,
    steps: Optional[int] = None,
    seed: Optional[int] = None,
    batch_count: int = 1,
    sample_method: Optional[str] = None,
    scheduler: Optional[str] = None,
    flow_shift: Optional[float] = None,
    cfg_scale: Optional[float] = None,
    distilled_guidance: Optional[float] = None,
    output_format: str = "png",
    lora: Optional[list[dict]] = None,
    ref_images: Optional[list[str]] = None,
    qwen_image_layers: Optional[int] = None,
    custom_sigmas: Optional[list[float]] = None,
    hires: Optional[dict] = None,
    extra_sample_args: Optional[str] = None,
    ref_image_args: Optional[str] = None,
    preview: Optional[str] = None,
    init_image: Optional[str] = None,
    mask_image: Optional[str] = None,
    strength: Optional[float] = None,
    vae_tile: Optional[VaeTile] = None,
) -> dict:
    """Guidance is split: FLUX distilled values go to distilled_guidance, real CFG scales to txt_cfg."""
    if not str(prompt).strip():
        raise ValueError("prompt is required")

    guidance: dict = {}
    if cfg_scale is not None:
        guidance["txt_cfg"] = float(cfg_scale)
    if distilled_guidance is not None:
        guidance["distilled_guidance"] = float(distilled_guidance)

    sample_params: dict = {}
    if steps is not None:
        sample_params["sample_steps"] = int(steps)
    if sample_method:
        sample_params["sample_method"] = str(sample_method)
    if scheduler:
        sample_params["scheduler"] = str(scheduler)
    if flow_shift is not None:
        sample_params["flow_shift"] = float(flow_shift)
    if custom_sigmas:
        # Same key the server's sample_params parser reads for sd-cli's --sigmas.
        sample_params["custom_sigmas"] = [float(s) for s in custom_sigmas]
    if guidance:
        sample_params["guidance"] = guidance
    if extra_sample_args:
        sample_params["extra_sample_args"] = str(extra_sample_args)

    req: dict = {
        "prompt": prompt,
        "negative_prompt": negative_prompt or "",
        "width": int(width),
        "height": int(height),
        "batch_count": max(1, int(batch_count)),
        "output_format": output_format,
    }
    if seed is not None:
        req["seed"] = int(seed)
    if sample_params:
        req["sample_params"] = sample_params
    # The server resolves lora paths against --lora-model-dir; prompt tags unsupported there.
    if lora:
        req["lora"] = lora
    if init_image:
        req["init_image"] = init_image
        if mask_image:
            req["mask_image"] = mask_image
        if strength is not None:
            req["strength"] = float(strength)
    # Base64 PNGs in model order. Reference conditioning, not img2img.
    if ref_images:
        req["ref_images"] = list(ref_images)
        if ref_image_args:
            req["ref_image_args"] = str(ref_image_args)
    if qwen_image_layers is not None:
        req["qwen_image_layers"] = int(qwen_image_layers)
    if hires:
        req["hires"] = dict(hires)
    if preview:
        req["preview"] = str(preview)
    if vae_tile:
        req["vae_tiling_params"] = {
            "enabled": True,
            "tile_size_w": int(vae_tile[0]),
            "tile_size_h": int(vae_tile[1]),
        }
        if vae_tile[2] is not None:
            req["vae_tiling_params"]["target_overlap"] = float(vae_tile[2])
    return req


def sd_cli_output_paths(output_path: str, num_results: int) -> list[str]:
    """The files one ``sd-cli`` image run writes for ``--output output_path``: the path itself for a
    single result, else ``<stem>_<i><ext>`` from 0 (``examples/cli/main.cpp`` ``save_results``).
    A layered generation is the multi-result case: layers + 1 images from one run."""
    if num_results <= 1:
        return [output_path]
    stem, dot, ext = output_path.rpartition(".")
    if not dot or "/" in ext or "\\" in ext:
        stem, ext = output_path, "png"
    return [f"{stem}_{i}.{ext}" for i in range(num_results)]


H3_SERVER_REFS_ENV = "UNSLOTH_H3_SERVER_REFS"
# sd-cli's --ref-video reader (examples/cli/main.cpp load_images_from_dir): these extensions, byte-ordered names.
_SD_CLI_FRAME_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# "0" = no family --scheduler / flow-shift variants (sd.cpp default schedule).
FAMILY_SCHEDULER_ENV = "UNSLOTH_SD_CPP_FAMILY_SCHEDULER"

# MiniMax-H3's reference recipe: res_multistep (eta 0, one evaluation per step) on the simple schedule. Distilled /
# PDD checkpoints keep Euler on the same schedule (their recipe). "legacy" restores Euler on sd.cpp's discrete grid.
H3_SAMPLER_ENV = "UNSLOTH_H3_SD_CPP_SAMPLER"
H3_SAMPLE_METHOD = "res_multistep"
H3_DISTILLED_SAMPLE_METHOD = "euler"
H3_SCHEDULER = "simple"
# "0" keeps sd.cpp's MJPG AVI (lossy) even on builds with the uncompressed AVI.
H3_LOSSLESS_ENV = "UNSLOTH_H3_SD_CPP_LOSSLESS"
LOSSLESS_SERVER_FORMAT = "avi_raw"


def h3_sd_cpp_sampler(distilled: bool) -> tuple[str, str]:
    """``(sample_method, scheduler)`` for one MiniMax-H3 render on sd.cpp."""
    if os.environ.get(H3_SAMPLER_ENV, "").strip().lower() == "legacy":
        return "euler", "discrete"
    return (H3_DISTILLED_SAMPLE_METHOD if distilled else H3_SAMPLE_METHOD), H3_SCHEDULER


def h3_server_output_format(server_formats: Iterable[str]) -> str:
    """vid_gen ``output_format`` for an sd-server listing ``server_formats``: uncompressed AVI when offered."""
    if h3_lossless_enabled() and LOSSLESS_SERVER_FORMAT in tuple(server_formats or ()):
        return LOSSLESS_SERVER_FORMAT
    return "avi"


def sd_cpp_supports_flag(binary: Optional[str], flag: str) -> bool:
    """True when ``binary --help`` lists ``flag``. Fails closed (older builds reject an unknown flag)."""
    if not binary:
        return False
    try:
        st = os.stat(binary)
    except OSError:
        return False
    return _flag_in_help(str(binary), st.st_size, st.st_mtime_ns, flag)


def sd_cpp_supports_ref_video_audio_index(binary: Optional[str]) -> bool:
    """Explicit soundtrack pairing (``--ref-video-audio-index``)."""
    return sd_cpp_supports_flag(binary, "--ref-video-audio-index")


@functools.lru_cache(maxsize = 32)
def _flag_in_help(binary: str, size: int, mtime_ns: int, flag: str) -> bool:
    import re

    from core.inference.sd_cpp_backend import _sd_cpp_probe_output

    text = _sd_cpp_probe_output(binary, "--help")
    return text is not None and re.search(r"(?<![\w-])" + re.escape(flag) + r"\b", text) is not None


def h3_lossless_enabled() -> bool:
    value = os.environ.get(H3_LOSSLESS_ENV, "").strip().lower()
    return value not in ("0", "false", "no", "off")


def sd_cpp_supports_lossless_video(binary: Optional[str]) -> bool:
    """True when ``binary --help`` lists ``--lossless-video``. Fails closed (older builds reject the unknown flag)."""
    if not binary:
        return False
    try:
        st = os.stat(binary)
    except OSError:
        return False
    return _lossless_video_in_help(str(binary), st.st_size, st.st_mtime_ns)


@functools.lru_cache(maxsize = 16)
def _lossless_video_in_help(binary: str, size: int, mtime_ns: int) -> bool:
    import re

    from core.inference.sd_cpp_backend import _sd_cpp_probe_output

    text = _sd_cpp_probe_output(binary, "--help")
    return text is not None and re.search(r"(?<![\w-])--lossless-video\b", text) is not None


def family_scheduler_enabled() -> bool:
    value = os.environ.get(FAMILY_SCHEDULER_ENV, "").strip().lower()
    return value not in ("0", "false", "no", "off")


def h3_server_refs_enabled() -> bool:
    value = os.environ.get(H3_SERVER_REFS_ENV, "").strip().lower()
    return value not in ("0", "false", "no", "off")


def h3_reference_media_keys(params: "SdCppVideoGenParams") -> tuple[str, ...]:
    keys = []
    if params.ref_videos:
        keys.append("ref_videos")
    if params.ref_video_audios:
        keys.append("ref_video_audios")
    if params.ref_audios:
        keys.append("ref_audios")
    if params.ref_video_audio_indices:
        keys.append("ref_video_audio_indices")
    return tuple(keys)


def h3_server_eligible(params: "SdCppVideoGenParams", *, server_refs: bool = False) -> bool:
    return server_refs or not h3_reference_media_keys(params)


def sd_cli_frame_files(directory: str) -> list[str]:
    entries = [
        entry
        for entry in os.scandir(directory)
        if entry.is_file() and os.path.splitext(entry.name)[1].lower() in _SD_CLI_FRAME_EXTS
    ]
    entries.sort(key = lambda entry: entry.name.encode("utf-8", "surrogateescape"))
    return [entry.path for entry in entries]


def build_vid_gen_request(
    params: "SdCppVideoGenParams",
    *,
    images_b64: Optional[dict[str, str]] = None,
    ref_images_b64: Optional[list[str]] = None,
    output_compression: int = 90,
    ref_videos_b64: Optional[list[list[str]]] = None,
    ref_video_audios_b64: Optional[list[str]] = None,
    ref_audios_b64: Optional[list[str]] = None,
) -> dict:
    """POST body equal to build_sd_cpp_video_command (same pixels per seed); writes AVI, which needs no WebM build; --rng cpu is a server flag passed at spawn."""
    if not (params.prompt or "").strip():
        raise ValueError("prompt is required")
    if params.width <= 0 or params.height <= 0 or params.num_frames <= 0:
        raise ValueError("width, height, and num_frames must be positive")
    inline_refs = {
        "ref_videos": ref_videos_b64,
        "ref_video_audios": ref_video_audios_b64,
        "ref_audios": ref_audios_b64,
    }
    for key in h3_reference_media_keys(params):
        if key in inline_refs and len(inline_refs[key] or ()) != len(getattr(params, key)):
            raise ValueError(f"{key} must be sent inline to the sd-server vid_gen API")
    _check_ref_video_audio_indices(params)
    images = dict(images_b64 or {})
    if (images.get("init_image") or images.get("end_image")) and (
        ref_images_b64 or h3_reference_media_keys(params)
    ):
        raise ValueError(
            "MiniMax-H3 keyframes and references cannot be combined: they run against "
            "different denoiser partitions."
        )
    sample_params: dict = {"guidance": {"txt_cfg": float(params.cfg_scale)}}
    if params.steps is not None:
        sample_params["sample_steps"] = int(params.steps)
    if params.flow_shift is not None:
        sample_params["flow_shift"] = float(params.flow_shift)
    if params.sample_method:
        sample_params["sample_method"] = str(params.sample_method)
    if params.scheduler:
        sample_params["scheduler"] = str(params.scheduler)
    if params.audio_flow_shift is not None:
        sample_params["audio_flow_shift"] = float(params.audio_flow_shift)
    req: dict = {
        "prompt": params.prompt,
        "width": int(params.width),
        "height": int(params.height),
        "video_frames": int(params.num_frames),
        "fps": int(params.fps),
        "sample_params": sample_params,
        "output_format": LOSSLESS_SERVER_FORMAT if params.lossless_output else "avi",
        "output_compression": int(output_compression),
    }
    if params.seed is not None:
        req["seed"] = int(params.seed)
    for key in ("init_image", "end_image"):
        if images.get(key):
            req[key] = images[key]
    if ref_images_b64:
        req["ref_images"] = list(ref_images_b64)
        req["ref_image_args"] = H3_SIZED_REF_IMAGE_ARGS
    for key in h3_reference_media_keys(params):
        if key == "ref_video_audio_indices":
            req[key] = [int(index) for index in params.ref_video_audio_indices]
        else:
            req[key] = [list(item) if key == "ref_videos" else item for item in inline_refs[key]]
    return req


def _check_ref_video_audio_indices(params: "SdCppVideoGenParams") -> None:
    if len(params.ref_video_audios) > len(params.ref_videos):
        raise ValueError("each reference video soundtrack needs a reference video to pair with")
    indices = params.ref_video_audio_indices
    if indices and (
        len(indices) != len(params.ref_video_audios)
        or len(set(indices)) != len(indices)
        or any(not 0 <= int(i) < len(params.ref_videos) for i in indices)
    ):
        raise ValueError("each reference video soundtrack needs its own reference video index")


def _fmt_float(value: float) -> str:
    """Compact float -> str: drop a trailing ``.0`` (``1.0`` -> ``1``) to keep logged commands tidy."""
    f = float(value)
    return str(int(f)) if f.is_integer() else repr(f)
