# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Optional

from .family_profile import profile_table as _profile_table

UNTILED_ENV = "UNSLOTH_VIDEO_VAE_UNTILED"

# Untiled peak: causal Wan costs per latent pixel, LTX-2 per output frame x latent pixel.
_UNTILED = _profile_table("untiled_vae")
_BYTES_PER_LATENT_PIXEL = {
    name: m.bytes_per_latent_pixel
    for name, m in _UNTILED.items()
    if m.bytes_per_latent_pixel is not None
}
_OUTPUT_SCALE = {name: m.output_scale for name, m in _UNTILED.items() if m.output_scale is not None}
_BYTES_PER_FRAME_LATENT_PIXEL = {
    name: m.bytes_per_frame_latent_pixel
    for name, m in _UNTILED.items()
    if m.bytes_per_frame_latent_pixel is not None
}
_TEMPORAL_SCALE = {
    name: m.temporal_scale for name, m in _UNTILED.items() if m.temporal_scale is not None
}
_MARGIN = 1.25
_OOM = object()
_MARGIN_BYTES = 2 * 2**30
_MEASURED_MARGIN = {
    name: m.measured_margin for name, m in _UNTILED.items() if m.measured_margin is not None
}
MEASURED_MARGIN_ENV = "UNSLOTH_VIDEO_VAE_MEASURED_MARGIN"


# nvidia-smi's free bytes for the current decode, Windows only; None: not needed or unreadable.
_WINDOWS_FREE: ContextVar[Optional[int]] = ContextVar(
    "unsloth_video_vae_windows_free", default = None
)


# On the VAE of a Ryzen AI load that fits only with parts left in their files: ROCm's allocator took 1.3 to 1.6 times what
# the decode needs, so each decode runs whole only if the generic allowance is really free then. The kept plan stays whole.
TIGHT_POOL_ATTR = "_unsloth_tight_pool"
# On the VAE of such a load whose text connectors stay in their file too: its tiles get a wider allowance.
TIGHT_TILES_ATTR = "_unsloth_tight_tiles"


def _enabled() -> bool:
    return os.environ.get(UNTILED_ENV, "").strip().lower() not in ("0", "false", "no", "off")


def untiled_decode_bytes(
    family: str,
    latent_shape: tuple,
    itemsize: int = 2,
) -> Optional[int]:
    if len(latent_shape) != 5:
        return None
    batch, _, latent_frames, height, width = (int(x) for x in latent_shape)
    batch, itemsize = max(1, batch), max(2, itemsize)
    per_frame = _BYTES_PER_FRAME_LATENT_PIXEL.get(family)
    if per_frame is not None:
        frames = (max(1, latent_frames) - 1) * _TEMPORAL_SCALE[family] + 1
        return int(per_frame * itemsize / 2 * batch * frames * height * width)
    coef = _BYTES_PER_LATENT_PIXEL.get(family)
    if coef is None:
        return None
    spatial, temporal = _OUTPUT_SCALE[family]
    frames = (max(1, latent_frames) - 1) * temporal + 1
    output = 2 * batch * 3 * frames * height * spatial * width * spatial * itemsize
    return int(coef * itemsize / 2 * batch * height * width + output)


def _uses_measured_margin(family: str, shape: tuple, itemsize: int, device: Any) -> bool:
    """On Windows a near miss spills into system RAM without failing, so nvidia-smi's reading is required."""
    if sys.platform == "win32" and _WINDOWS_FREE.get() is None:
        return False
    return _measured_setup(family, shape, itemsize, device)


def _measured_setup(family: str, shape: tuple, itemsize: int, device: Any) -> bool:
    """A clip no larger or longer than the measured ones, a 16-bit decoder on NVIDIA RTX 30 or newer, not WSL2."""
    if family not in _MEASURED_MARGIN or len(shape) != 5 or itemsize != 2:
        return False
    batch, _, frames, height, width = (int(x) for x in shape)
    max_frames, max_pixels = _UNTILED[family].measured_up_to
    if frames > max_frames or batch * height * width > max_pixels:
        return False
    from .diffusion_memory import _is_wsl2  # noqa: PLC0415

    if _is_wsl2():
        return False
    if os.environ.get(MEASURED_MARGIN_ENV, "").strip().lower() in ("0", "false", "no", "off"):
        return False
    return _nvidia_sm80(device)


def _needed_bytes(family: str, need: int, shape: tuple, itemsize: int, device: Any) -> int:
    if _uses_measured_margin(family, shape, itemsize, device):
        factor, mib = _MEASURED_MARGIN[family]
        return int(need * factor) + mib * 2**20
    return int(need * _MARGIN + _MARGIN_BYTES)


# Two latent frames per decoder call: on NVIDIA sm80+ by default (slower on sm75); "0" off, "force" anywhere.
PAIR_FRAMES_ENV = "UNSLOTH_VIDEO_VAE_WAN_PAIR_FRAMES"
_PAIR_LAYER = "wan_pair_frames"
_PAIR_ATTR = "_unsloth_wan_pair_frames"
_PAIR_MIN_CAPABILITY = (8, 0)


def _pair_frames_enabled(device: Any = None) -> bool:
    raw = os.environ.get(PAIR_FRAMES_ENV, "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw == "force":
        return True
    return _nvidia_sm80(device)


def _nvidia_sm80(device: Any) -> bool:
    if getattr(device, "type", device) != "cuda":
        return False
    try:
        import torch

        from .rocm_bf16 import is_rocm_torch

        if is_rocm_torch(torch):
            return False
        return tuple(torch.cuda.get_device_capability(device)) >= _PAIR_MIN_CAPABILITY
    except Exception:  # noqa: BLE001
        return False


def pair_frames_extra_bytes(
    family: str,
    latent_shape: tuple,
    itemsize: int = 2,
) -> Optional[int]:
    coef = _BYTES_PER_LATENT_PIXEL.get(family)
    if coef is None or len(latent_shape) != 5:
        return None
    batch, _, _, height, width = (int(x) for x in latent_shape)
    return int(coef * max(2, itemsize) / 2 * max(1, batch) * height * width)


def _install_pair_layer(vae: Any) -> bool:
    from . import decode_layers  # noqa: PLC0415

    if decode_layers.find(vae, "_decode", _PAIR_LAYER) is not None:
        return True
    try:
        from . import diffusion_vae_fused  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return False
    if not diffusion_vae_fused.wan_pair_decode_ok(vae):
        return False

    def make(inner: Any, layer: Any) -> Any:
        def _decode(z: Any, *args: Any, **kwargs: Any) -> Any:
            if (
                vae.__dict__.get(_PAIR_ATTR)
                and not getattr(vae, "use_tiling", False)
                and getattr(z, "dim", lambda: 0)() == 5
                and len(args) + len(kwargs) <= 1
                and set(kwargs) <= {"return_dict"}
            ):
                return_dict = args[0] if args else kwargs.get("return_dict", True)
                return diffusion_vae_fused.wan_paired_decode(vae, z, return_dict)
            return inner(z, *args, **kwargs)

        return _decode

    decode_layers.wrap(vae, "_decode", _PAIR_LAYER, make)
    return True


# When untiled does not fit, decode the fewest tiles that fit at the stock overlap.
WIDE_TILES_ENV = "UNSLOTH_VIDEO_VAE_WAN_WIDE_TILES"
_STOCK_TILE = (256, 192)  # diffusers AutoencoderKLWan tile_sample_min / tile_sample_stride


def _wide_tiles_enabled() -> bool:
    return os.environ.get(WIDE_TILES_ENV, "").strip().lower() not in ("0", "false", "no", "off")


# (longest tile, edge tile) latents a family's wide tiles keep; Cosmos3: the Wan@16x seam audit floor.
_WIDE_TILE_FLOOR = {"cosmos3-nano": (16, 8), "cosmos3-edge": (16, 8)}


def _wide_axis(
    length: int, n: int, overlap: int, floor: Optional[tuple]
) -> Optional[tuple[int, int]]:
    if n == 1:
        return length, length
    stride = -(-length // n)
    if floor is None:
        return min(length, stride + overlap), stride
    tile_floor, edge_floor = floor
    if -(-length // stride) != n or length - (n - 1) * stride < edge_floor:
        return None
    return min(length, max(stride + overlap, tile_floor)), stride


def wide_tile_plan(
    family: str,
    latent_shape: tuple,
    ratio: int,
    free: int,
    itemsize: int = 2,
    max_tiles: int = 16,
) -> Optional[tuple[int, int, int, int]]:
    """(min_h, stride_h, min_w, stride_w) in sample px; stride >= size on a single-tile axis: no blend there."""
    coef = _BYTES_PER_LATENT_PIXEL.get(family)
    if coef is None or len(latent_shape) != 5 or ratio <= 0:
        return None
    batch, _, latent_frames, height, width = (int(x) for x in latent_shape)
    spatial, temporal = _OUTPUT_SCALE[family]
    overlap = max(1, (_STOCK_TILE[0] - _STOCK_TILE[1]) // ratio)
    frames = (max(1, latent_frames) - 1) * temporal + 1
    itemsize = max(2, itemsize)
    out_bytes = 2 * max(1, batch) * 3 * frames * height * spatial * width * spatial * itemsize
    best = None
    for n_h in range(1, height + 1):
        for n_w in range(1, width + 1):
            if n_h * n_w > max_tiles or (n_h == 1 and n_w == 1):
                continue
            axis_h = _wide_axis(height, n_h, overlap, _WIDE_TILE_FLOOR.get(family))
            axis_w = _wide_axis(width, n_w, overlap, _WIDE_TILE_FLOOR.get(family))
            if axis_h is None or axis_w is None:
                continue
            (tile_h, stride_h), (tile_w, stride_w) = axis_h, axis_w
            need = coef * itemsize / 2 * max(1, batch) * tile_h * tile_w + out_bytes
            if need * _MARGIN + _MARGIN_BYTES > free:
                continue
            area = (n_h * tile_h) * (n_w * tile_w)
            key = (n_h * n_w, area)
            if best is None or key < best[0]:
                best = (
                    key,
                    (
                        tile_h,
                        stride_h if n_h > 1 else height,
                        tile_w,
                        stride_w if n_w > 1 else width,
                    ),
                )
    if best is None:
        return None
    tile_h, stride_h, tile_w, stride_w = best[1]
    stock_tiles = len(range(0, height, _STOCK_TILE[1] // ratio)) * len(
        range(0, width, _STOCK_TILE[1] // ratio)
    )
    if best[0][0] >= stock_tiles:
        return None
    return tile_h * ratio, stride_h * ratio, tile_w * ratio, stride_w * ratio


def wide_tile_bytes(
    family: str,
    latent_shape: tuple,
    ratio: int,
    plan: tuple,
    itemsize: int = 2,
) -> Optional[int]:
    coef = _BYTES_PER_LATENT_PIXEL.get(family)
    if coef is None or len(latent_shape) != 5 or ratio <= 0 or len(plan) != 4:
        return None
    batch, _, latent_frames, height, width = (int(x) for x in latent_shape)
    spatial, temporal = _OUTPUT_SCALE[family]
    frames = (max(1, latent_frames) - 1) * temporal + 1
    itemsize = max(2, itemsize)
    out_bytes = 2 * max(1, batch) * 3 * frames * height * spatial * width * spatial * itemsize
    tile_h, tile_w = min(height, plan[0] // ratio), min(width, plan[2] // ratio)
    return int(coef * itemsize / 2 * max(1, batch) * tile_h * tile_w + out_bytes)


# Price at compute dtype, as layerwise casting stores weights narrower. "0": use the stored size.
COMPUTE_ITEMSIZE_ENV = "UNSLOTH_VIDEO_VAE_COMPUTE_ITEMSIZE"


def _decoder_itemsize(vae: Any) -> int:
    try:
        size = None
        for param in vae.decoder.parameters():
            if param.is_floating_point():
                size = int(param.element_size())
                break
        if size is None:
            return 4
        if os.environ.get(COMPUTE_ITEMSIZE_ENV, "").strip().lower() in ("0", "false", "no", "off"):
            return size
        from .diffusion_vae_fused import cast_hook_dtypes  # noqa: PLC0415

        for module in vae.decoder.modules():
            dtypes = cast_hook_dtypes(module)
            if dtypes is not None:
                return max(size, int(dtypes[1].itemsize))
        return size
    except Exception:  # noqa: BLE001
        pass
    return 4


MPS_FREE_PROBE_ENV = "UNSLOTH_VIDEO_VAE_MPS_FREE_PROBE"


def _mps_free_bytes() -> Optional[int]:
    if os.environ.get(MPS_FREE_PROBE_ENV, "").strip().lower() in ("0", "false", "no", "off"):
        return None
    try:
        import torch

        from .diffusion_gguf_dense_cache import free_bytes, mps_budget_bytes

        if mps_budget_bytes(int(torch.mps.recommended_max_memory())) <= 0:
            return None
        free = free_bytes("mps")
    except Exception:  # noqa: BLE001
        return None
    return None if free is None else max(0, int(free))


def flushed_mps_free_bytes(device: Any) -> Optional[int]:
    """torch's cached Metal blocks read as used, so flush them before a decode settles for less."""
    from .diffusion_vae_oom import _empty_cache

    _empty_cache(device)
    return _free_bytes(device)


def _free_bytes(device: Any) -> Optional[int]:
    """CUDA adds torch's reusable cache, minus the VRAM Budget reserve; CPU is cgroup-capped."""
    kind = str(getattr(device, "type", device) or "").split(":", 1)[0]
    if kind == "cpu":
        try:
            from .diffusion_memory import _available_system_memory_mib
            mib = _available_system_memory_mib()
        except Exception:  # noqa: BLE001
            return None
        return None if mib is None else max(0, int(mib)) * 2**20
    if kind == "mps":
        return _mps_free_bytes()
    try:
        import torch
        from utils.hardware import rocm_windows_apu_own_memory

        from .diffusion_memory import cuda_reusable_cache_bytes, user_budget_reserve_bytes

        free, total = torch.cuda.mem_get_info(device)
        own = rocm_windows_apu_own_memory(device)
        if own is not None:
            free, total = min(free, own[0]), own[1]
        cached = cuda_reusable_cache_bytes(device)
        return max(0, int(free) + cached - user_budget_reserve_bytes(device, total))
    except Exception:  # noqa: BLE001
        return None


def _limited_free_bytes(device: Any) -> Optional[int]:
    """Free bytes less what a Radeon card's PyTorch limit withholds: a decode planned past it is refused memory."""
    from .rocm_card_room import over_limit_bytes

    free = _free_bytes(device)
    return None if free is None else max(0, free - over_limit_bytes(device))


def decode_free_bytes(device: Any, logger: Any = None) -> Optional[int]:
    """Shared-memory AMD GPUs on Windows may read 0 free with GBs left."""
    free = _limited_free_bytes(device)
    if getattr(device, "type", str(device).split(":")[0]) != "cuda":
        return free
    try:
        from utils.hardware import rocm_windows_apu_free_bytes

        counted = rocm_windows_apu_free_bytes(device)
        if counted is None:
            return free
        import torch

        from .diffusion_memory import cuda_reusable_cache_bytes, user_budget_reserve_bytes

        total = torch.cuda.mem_get_info(device)[1]
        room = (
            counted + cuda_reusable_cache_bytes(device) - user_budget_reserve_bytes(device, total)
        )
    except Exception:  # noqa: BLE001 - the driver's reading stands
        return free
    if free is not None and room <= free:
        return free
    if logger is not None:
        logger.info(
            "video.vae_untiled: Windows counts %d MiB of room for this decode, the driver %s MiB",
            room >> 20,
            "?" if free is None else free >> 20,
        )
    return max(0, room)


# A decode waits this long for nvidia-smi, then keeps the generic allowance.
_SMI_WAIT_S = 3.0
_smi_reader: Optional[threading.Thread] = None


def _smi_free_mib(index: int) -> Optional[int]:
    global _smi_reader
    from .diffusion_device import smi_free_total_mib

    if _smi_reader is not None and _smi_reader.is_alive():
        return None
    answer: list = []
    _smi_reader = threading.Thread(
        target = lambda: answer.append(smi_free_total_mib(index, unreserved = True)[0]),
        name = "vae-smi-free",
        daemon = True,
    )
    _smi_reader.start()
    _smi_reader.join(_SMI_WAIT_S)
    return answer[0] if answer else None


def _windows_free_bytes(device: Any) -> Optional[int]:
    try:
        import torch

        from .diffusion_memory import cuda_reusable_cache_bytes, user_budget_reserve_bytes

        index = getattr(device, "index", None)
        free = _smi_free_mib(torch.cuda.current_device() if index is None else int(index))
        if free is None:
            return None
        total = int(torch.cuda.get_device_properties(device).total_memory)
        reusable = cuda_reusable_cache_bytes(device)
        return max(0, int(free) * 2**20 + reusable - user_budget_reserve_bytes(device, total))
    except Exception:  # noqa: BLE001
        return None


# torch CPU allocator refusals: Windows commit limit, POSIX ENOMEM.
_CPU_ALLOC_REFUSALS = ("not enough memory", "can't allocate memory")


def _is_oom(exc: BaseException) -> bool:
    from .diffusion_batched import is_oom_error

    if is_oom_error(exc):
        return True
    seen = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        msg = str(cur).lower()
        if any(s in msg for s in _CPU_ALLOC_REFUSALS):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _in_chain(fn: Any, target: Any) -> bool:
    for _ in range(16):
        if fn is None:
            return False
        if fn is target:
            return True
        from .decode_layers import next_layer  # noqa: PLC0415

        fn = next_layer(fn)
    return False


# Model CPU offload keeps the denoiser on the card until the VAE's hook runs in decode.
FREE_AFTER_OFFLOAD_ENV = "UNSLOTH_VIDEO_VAE_FREE_AFTER_OFFLOAD"


def _free_after_offload_enabled() -> bool:
    return os.environ.get(FREE_AFTER_OFFLOAD_ENV, "").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _on_device(module: Any) -> bool:
    try:
        first = next(iter(module.parameters()), None)
    except Exception:  # noqa: BLE001
        return False
    return first is not None and first.device.type != "cpu"


def run_offload_hook_first(vae: Any, logger: Any = None) -> bool:
    """Run before the fit check, so it sees the memory the decode will have."""
    if not _free_after_offload_enabled():
        return False
    hook = getattr(vae, "_hf_hook", None)
    if hook is None or "CpuOffload" not in type(hook).__name__:
        return False
    pre_forward = getattr(hook, "pre_forward", None)
    if not callable(pre_forward):
        return False
    prev_model = getattr(getattr(hook, "prev_module_hook", None), "model", None)
    if not (prev_model is not None and _on_device(prev_model)) and _on_device(vae):
        return False
    try:
        pre_forward(vae)
    except Exception as exc:  # noqa: BLE001 - the decode's own hook call still moves them
        if logger is not None:
            logger.debug("video.vae_untiled: offload hook before the fit check failed (%s)", exc)
        return False
    return True


def _decode_device(vae: Any, z: Any) -> Any:
    device = getattr(z, "device", None)
    try:
        vae_device = next(vae.parameters()).device
    except Exception:  # noqa: BLE001
        return device
    if (
        getattr(vae_device, "type", None) == "cuda"
        and getattr(device, "type", None) == "cuda"
        and vae_device != device
    ):
        return vae_device
    return device


# Plans change pixels, so a shape keeps its largest usable one for repeatable seeds. "0": pick on every decode.
STICKY_PLAN_ENV = "UNSLOTH_VIDEO_VAE_STICKY_PLAN"
# A shape's first CUDA plan comes from a fixed card budget, not free memory. "0": no latch, plain sticky plan.
TILE_LATCH_ENV = "UNSLOTH_VIDEO_VAE_TILE_LATCH"
# "0": keep plans in this process only; a path: store them in that file.
PLAN_STORE_ENV = "UNSLOTH_VIDEO_VAE_PLAN_STORE"
_PLAN_FILE = "video_vae_decode_plans.json"
_PLAN_VERSION = 2  # 2: latched plans; v1 plans may have been picked under memory pressure
_PLAN_MAX = 256
_OFF_VALUES = ("0", "false", "no", "off")


def _sticky_enabled() -> bool:
    return os.environ.get(STICKY_PLAN_ENV, "").strip().lower() not in _OFF_VALUES


def _latch_enabled() -> bool:
    return (
        _sticky_enabled() and os.environ.get(TILE_LATCH_ENV, "").strip().lower() not in _OFF_VALUES
    )


# Fixed allowance for the CUDA context, cuBLAS / cuDNN workspaces and allocator slack.
_CONTEXT_BYTES = 1 * 2**30


def _device_storages(tensor: Any, depth: int = 0) -> list:
    """torchao subclasses report their logical bf16 size, so count the packed inner tensors."""
    flatten = getattr(type(tensor), "__tensor_flatten__", None)
    if flatten is not None and depth < 4:
        try:
            names, _ctx = tensor.__tensor_flatten__()
            inner = [getattr(tensor, name, None) for name in names]
            if inner:
                return [s for t in inner if t is not None for s in _device_storages(t, depth + 1)]
        except Exception:  # noqa: BLE001 - the logical size below only over-counts
            pass
    dev = getattr(tensor, "device", None)
    try:
        storage = tensor.untyped_storage()
        return [(dev, (storage.data_ptr(), getattr(dev, "index", None)), int(storage.nbytes()))]
    except Exception:  # noqa: BLE001 - storage-less tensors: their own size
        return [(dev, None, int(tensor.numel() * tensor.element_size()))]


def _resident_weight_bytes(pipe: Any, device: Any) -> int:
    """Skips hooked non-VAE modules: model offload moves them off before decode, and group offload streams them."""
    import torch

    from .diffusion_vae_oom import _hooked  # noqa: PLC0415

    seen: set = set()
    total = 0
    parts = getattr(pipe, "components", None)
    modules = list(parts.values()) if isinstance(parts, dict) else []
    for name in ("vae", "transformer", "transformer_2", "text_encoder", "image_encoder"):
        mod = getattr(pipe, name, None)
        if mod is not None and all(mod is not m for m in modules):
            modules.append(mod)
    index = getattr(device, "index", None)
    vae = getattr(pipe, "vae", None)
    for mod in modules:
        if not isinstance(mod, torch.nn.Module):
            continue
        if mod is not vae and _hooked(mod):
            continue
        for t in (*mod.parameters(), *mod.buffers()):
            for dev, key, nbytes in _device_storages(t):
                if getattr(dev, "type", None) != "cuda" or (
                    index is not None and dev.index != index
                ):
                    continue
                if key is not None:
                    if key in seen:
                        continue
                    seen.add(key)
                total += nbytes
    return total


def _plan_budget(pipe: Any, device: Any) -> Optional[int]:
    """Ignores graph pools and torch's cache, so one card and placement always gives one plan."""
    if getattr(device, "type", device) != "cuda" or pipe is None:
        return None
    try:
        import torch

        from .diffusion_memory import user_budget_reserve_bytes

        total = int(torch.cuda.get_device_properties(device).total_memory)
        resident = _resident_weight_bytes(pipe, device)
        return max(0, total - user_budget_reserve_bytes(device, total) - resident - _CONTEXT_BYTES)
    except Exception:  # noqa: BLE001
        return None


def _graph_room(pipe: Any, device: Any) -> int:
    if getattr(device, "type", device) != "cuda" or pipe is None:
        return 0
    handles = tuple(getattr(pipe, "_unsloth_cuda_graphs", ()) or ())
    if not handles:
        return 0
    try:
        from .diffusion_cuda_graph import releasable_pool_bytes  # noqa: PLC0415
        index = getattr(device, "index", None)
        return max(0, int(releasable_pool_bytes(handles, None if index is None else int(index))))
    except Exception:  # noqa: BLE001 - unreadable: plan from free memory alone
        return 0


def _plan_store_path() -> Optional[Path]:
    raw = os.environ.get(PLAN_STORE_ENV, "").strip()
    if raw.lower() in _OFF_VALUES:
        return None
    if raw:
        return Path(raw)
    try:
        from utils.paths.storage_roots import cache_root  # noqa: PLC0415
        return Path(cache_root()) / _PLAN_FILE
    except Exception:  # noqa: BLE001 - no resolvable root: this process only
        return None


def _plan_key(family: str, shape: tuple, itemsize: int, device: Any) -> Optional[str]:
    if len(shape) != 5:
        return None
    card = "cpu"
    if getattr(device, "type", device) == "cuda":
        try:
            import torch
            props = torch.cuda.get_device_properties(device)
            card = f"{props.name}:{int(props.total_memory) >> 20}"
        except Exception:  # noqa: BLE001
            return None
    return (
        f"v{_PLAN_VERSION}|{card}|{family}|{'x'.join(str(int(x)) for x in shape)}|{int(itemsize)}"
    )


def _plan_policy(latching: bool) -> str:
    """Each setting keeps its own plans, so a run with one switched never seeds the default's."""
    tags = ["latch" if latching else "free"]
    if not _wide_tiles_enabled():
        tags.append("nowide")
    pair = os.environ.get(PAIR_FRAMES_ENV, "").strip().lower()
    if pair in _OFF_VALUES:
        tags.append("nopair")
    elif pair == "force":
        tags.append("forcepair")
    return "-".join(tags)


def _read_plans(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding = "utf-8"))
    except Exception:  # noqa: BLE001 - missing or corrupt: no stored plans
        return {}
    plans = data.get("plans") if isinstance(data, dict) else None
    return plans if isinstance(plans, dict) else {}


def _stored_plan(key: str) -> Optional[tuple]:
    path = _plan_store_path()
    if path is None:
        return None
    plan = _read_plans(path).get(key)
    if isinstance(plan, list) and plan and plan[0] in ("untiled", "pair", "stock"):
        return (plan[0],)
    if isinstance(plan, list) and len(plan) == 5 and plan[0] == "wide":
        try:
            return ("wide", *(int(v) for v in plan[1:]))
        except (TypeError, ValueError):
            return None
    return None


def _store_plan(key: str, plan: tuple) -> None:
    path = _plan_store_path()
    if path is None:
        return
    try:
        plans = _read_plans(path)
        plans.pop(key, None)
        plans[key] = list(plan)
        while len(plans) > _PLAN_MAX:
            plans.pop(next(iter(plans)))
        path.parent.mkdir(parents = True, exist_ok = True)
        fd, tmp = tempfile.mkstemp(prefix = ".vae_plans.", dir = str(path.parent))
        with os.fdopen(fd, "w", encoding = "utf-8") as handle:
            json.dump({"version": _PLAN_VERSION, "plans": plans}, handle, indent = 1)
        os.replace(tmp, path)
    except Exception:  # noqa: BLE001 - an unwritable store only loses the next process's reuse
        pass


def _plan_rank(plan: tuple) -> tuple:
    order = {"pair": 3, "untiled": 2, "wide": 1}
    return (order.get(plan[0], 0), plan[1] * plan[3] if plan[0] == "wide" and len(plan) == 5 else 0)


def _plan_usable(
    plan: tuple,
    need: Optional[int],
    extra: Optional[int],
    oom_need: list,
    oom_pair: list,
    oom_wide: list,
    vae: Any,
    free: Optional[int] = None,
    wide_need: Optional[int] = None,
    untiled_need: Optional[int] = None,
) -> bool:
    """A kept plan this process can still run: its route is on, it has not run out of memory at this size, and its
    estimate without the safety margin (it already decoded once) fits the free memory. ``untiled_need``: what an
    untiled decode asks for instead, where that was measured."""
    raw = {
        "pair": None if need is None or extra is None else need + extra,
        "untiled": need if untiled_need is None else untiled_need,
        "wide": wide_need,
    }
    if free is not None and raw.get(plan[0]) is not None and raw[plan[0]] > free:
        return False
    if plan[0] == "pair":
        return (
            need is not None
            and extra is not None
            and not (oom_pair and need >= oom_pair[0])
            and not (oom_need and need >= oom_need[0])
        )
    if plan[0] == "untiled":
        return need is not None and not (oom_need and need >= oom_need[0])
    if plan[0] == "wide":
        return (
            _wide_tiles_enabled()
            and hasattr(vae, "tile_sample_min_height")
            and not (oom_wide and need is not None and need >= oom_wide[0])
        )
    return plan[0] == "stock"


ROCM_ROOM_ENV = "UNSLOTH_VIDEO_VAE_ROCM_ROOM"


def _rocm_room_applies(plan: Optional[tuple], device: Any) -> bool:
    if plan is None or plan[0] not in ("untiled", "pair"):
        return False
    if getattr(device, "type", None) != "cuda":
        return False
    if os.environ.get(ROCM_ROOM_ENV, "").strip().lower() in _OFF_VALUES:
        return False
    try:
        import torch

        from .host_pinning import rocm_is_integrated
        from .rocm_bf16 import is_rocm_torch

        # an integrated GPU's memory is host RAM: streaming a group makes no room there
        return bool(is_rocm_torch(torch)) and not rocm_is_integrated(device)
    except Exception:  # noqa: BLE001 - unreadable: decode as before
        return False


def _make_rocm_room(pipe: Any, device: Any, want: int, free: int, logger: Any) -> tuple:
    """A ROCm decode short of its margin crawls or starves the audio decode, so stream denoiser groups."""
    repin = None
    try:
        import torch

        from .diffusion_memory import _free_decode_cache_before_repin, release_resident_groups

        restore = release_resident_groups(
            pipe,
            ((want - free) >> 20) + 1,
            logger,
            denoisers_only = True,
            reason = "the untiled VAE decode",
            device = device,
        )
        if restore is None:
            return free, None
        repin = _free_decode_cache_before_repin(restore, device, logger)
        torch.cuda.empty_cache()  # whole segments back, so the decode's largest allocation maps
        now = _limited_free_bytes(device)
        return free if now is None else now, repin
    except Exception as exc:  # noqa: BLE001 - the decode picks a plan for what is free
        if logger is not None:
            logger.warning("video.vae_untiled: making room for the decode failed (%s)", exc)
        return free, repin


def install_untiled_decode(
    pipe: Any,
    family: str,
    *,
    logger: Any = None,
) -> bool:
    """Wrap ``pipe.vae.decode`` to decode untiled when it fits; the caller gates on placement and speed tier."""
    vae = getattr(pipe, "vae", None)
    decode = getattr(vae, "decode", None)
    if not _enabled() or vae is None or not callable(decode):
        return False
    if (
        family not in _BYTES_PER_LATENT_PIXEL and family not in _BYTES_PER_FRAME_LATENT_PIXEL
    ) or not getattr(vae, "use_tiling", False):
        return False
    if getattr(decode, "_unsloth_untiled_decode", False):
        return True
    stats = {"untiled": 0, "tiled": 0, "wide": 0, "oom_fallback": 0, "paired": 0}
    # Smallest estimates that OOMed, never retried (untiled / wide / two frames per call).
    oom_need: list = []
    oom_wide: list = []
    oom_pair: list = []
    plans: dict = {}
    card_budgets: dict = {}
    pair_ready = _install_pair_layer(vae)

    latch_stats = {"latched": 0, "fallback": 0}
    vae.__dict__["_unsloth_tile_latch_stats"] = latch_stats

    def _can_pair(shape: tuple, device: Any) -> bool:
        return pair_ready and len(shape) == 5 and shape[2] >= 3 and _pair_frames_enabled(device)

    def _natural(
        shape: tuple, itemsize: int, device: Any, need: Optional[int], budget: Optional[int]
    ) -> tuple[tuple, Optional[int]]:
        fits = (
            need is not None
            and budget is not None
            and _needed_bytes(family, need, shape, itemsize, device) <= budget
            and not (oom_need and need >= oom_need[0])
        )
        pairable = _can_pair(shape, device)
        extra = (
            pair_frames_extra_bytes(family, shape, itemsize = itemsize)
            if pairable and (fits or need is not None)
            else None
        )
        pair = (
            fits
            and extra is not None
            and (need + extra) * _MARGIN + _MARGIN_BYTES <= budget
            and not (oom_pair and need >= oom_pair[0])
        )
        if pair:
            return ("pair",), extra
        if fits:
            return ("untiled",), extra
        natural: tuple = ("stock",)
        if (
            _wide_tiles_enabled()
            and budget is not None
            and hasattr(vae, "tile_sample_min_height")
            and not (oom_wide and need is not None and need >= oom_wide[0])
        ):
            ratio = int(getattr(vae, "spatial_compression_ratio", 0) or 0)
            wide = wide_tile_plan(family, shape, ratio, budget, itemsize = itemsize)
            if wide is not None:
                natural = ("wide", *wide)
        return natural, extra

    def _card_budget(device: Any) -> Optional[int]:
        if str(device) not in card_budgets:
            card_budgets[str(device)] = _plan_budget(pipe, device)
        return card_budgets[str(device)]

    def _gains(need: Optional[int], card_budget: Optional[int]) -> bool:
        # A card the generic allowance already decodes untiled on keeps its earlier free-memory check.
        return need is not None and (
            card_budget is None or need * _MARGIN + _MARGIN_BYTES > card_budget
        )

    def _usable(
        plan: tuple,
        shape: tuple,
        itemsize: int,
        need: Optional[int],
        extra: Optional[int],
        free: Optional[int],
        device: Any,
        card_budget: Optional[int],
    ) -> bool:
        strict = need is not None and (
            getattr(vae, TIGHT_POOL_ATTR, False)
            or (
                _gains(need, card_budget) and _uses_measured_margin(family, shape, itemsize, device)
            )
        )
        return _plan_usable(
            plan,
            need,
            extra,
            oom_need,
            oom_pair,
            oom_wide,
            vae,
            free,
            wide_tile_bytes(
                family,
                shape,
                int(getattr(vae, "spatial_compression_ratio", 0) or 0),
                tuple(plan[1:]),
                itemsize,
            )
            if plan[0] == "wide"
            else None,
            _needed_bytes(family, need, shape, itemsize, device) if strict else None,
        )

    def gated(z: Any, *args: Any, **kwargs: Any) -> Any:
        if not getattr(vae, "use_tiling", False):
            return decode(z, *args, **kwargs)
        if family not in _MEASURED_MARGIN or sys.platform != "win32":
            return _gated(z, *args, **kwargs)
        shape, itemsize = tuple(getattr(z, "shape", ())), _decoder_itemsize(vae)
        device = _decode_device(vae, z)
        held = None
        if _measured_setup(family, shape, itemsize, device) and _gains(
            untiled_decode_bytes(family, shape, itemsize = itemsize),
            _card_budget(device) if _latch_enabled() else None,
        ):
            held = _windows_free_bytes(device)
        token = _WINDOWS_FREE.set(held)
        try:
            return _gated(z, *args, **kwargs)
        finally:
            _WINDOWS_FREE.reset(token)

    def _gated(z: Any, *args: Any, **kwargs: Any) -> Any:
        shape = tuple(getattr(z, "shape", ()))
        itemsize = _decoder_itemsize(vae)
        device = _decode_device(vae, z)
        need = untiled_decode_bytes(family, shape, itemsize = itemsize)
        free = decode_free_bytes(device, logger)
        latching = _latch_enabled()
        key = _plan_key(family, shape, itemsize, device) if _sticky_enabled() else None
        card_budget = None
        if key is not None:
            key = f"{key}|{_plan_policy(latching)}"
            if _uses_measured_margin(family, shape, itemsize, device):
                key = (
                    f"{key}|measured"  # a plan kept under the generic allowance is picked anew once
                )
            if latching:
                card_budget = _card_budget(device)
                if card_budget is not None:
                    key = f"{key}|{card_budget >> 20}"
        torch_free, held = free, _WINDOWS_FREE.get()
        if held is not None and free is not None:
            free = min(free, held)
        known = None
        repin = None
        if key is not None:
            known = plans.get(key) or _stored_plan(key)
        kept = None
        latch_new = None
        if latching and key is not None:
            if known is None and free is not None:
                # CUDA graph pools count as room, so graph state does not pick the tiles later decodes keep.
                budget = card_budget
                source = "card budget"
                if budget is None:
                    budget = torch_free + _graph_room(pipe, device)
                    source = "free memory + graph pools"
                latch_new, extra = _natural(shape, itemsize, device, need, budget)
                if logger is not None:
                    logger.info(
                        "video.vae_untiled: first plan for %s: %s, from a %d MiB %s"
                        " (graph pools %d MiB, %d MiB free now)",
                        "x".join(str(int(v)) for v in shape),
                        "x".join(str(v) for v in latch_new),
                        budget >> 20,
                        source,
                        _graph_room(pipe, device) >> 20,
                        free >> 20,
                    )
                known = latch_new
            else:
                extra = None
            if known is not None:
                if extra is None:
                    extra = (
                        pair_frames_extra_bytes(family, shape, itemsize = itemsize)
                        if known[0] == "pair" and _can_pair(shape, device)
                        else None
                    )
                usable = True
                if need is not None and free is not None and _rocm_room_applies(known, device):
                    want = int(
                        (need + (extra if known[0] == "pair" and extra else 0)) * _MARGIN
                        + _MARGIN_BYTES
                    )
                    if want > free:
                        free, repin = _make_rocm_room(pipe, device, want, free, logger)
                        usable = repin is None or want <= free
                if usable and _usable(
                    known, shape, itemsize, need, extra, free, device, card_budget
                ):
                    kept = known
            if kept is not None:
                natural = kept
                if latch_new is None:
                    latch_stats["latched"] += 1
            else:
                natural, extra = _natural(shape, itemsize, device, need, free)
                if known is not None and natural != known:
                    latch_stats["fallback"] += 1
                    if logger is not None:
                        logger.warning(
                            "video.vae_untiled: the %s plan is unavailable for this call (%s MiB free);"
                            " decoding %s this time (the frames can differ from the kept plan's)",
                            "x".join(str(v) for v in known),
                            "?" if free is None else int(free / 2**20),
                            "x".join(str(v) for v in natural),
                        )
            plan = natural
            if latch_new is not None:
                kept = None
        else:
            natural, extra = _natural(shape, itemsize, device, need, free)
            # Free memory may only upgrade a kept plan; a dip below it keeps the plan.
            kept = (
                known
                if known is not None
                and _plan_rank(known) > _plan_rank(natural)
                and _usable(known, shape, itemsize, need, extra, free, device, card_budget)
                else None
            )
            plan = kept or natural
        pair, fits = plan[0] == "pair", plan[0] in ("pair", "untiled")
        if pair and extra is None:
            extra = pair_frames_extra_bytes(family, shape, itemsize = itemsize)
        if logger is not None:
            logger.info(
                "video.vae_untiled: decode %s (untiled needs ~%s MiB with margin, %s MiB free)%s",
                ("untiled, 2 latent frames per call" if pair else "untiled") if fits else "tiled",
                "?"
                if need is None
                else int(
                    (
                        (need + extra) * _MARGIN + _MARGIN_BYTES
                        if pair and extra
                        else _needed_bytes(family, need, shape, itemsize, device)
                    )
                    / 2**20
                ),
                "?" if free is None else int(free / 2**20),
                ", the plan this shape decoded with before" if kept is not None else "",
            )
        used: list = []
        try:
            return _run(z, args, kwargs, plan, need, used)
        finally:
            if repin is not None:
                repin()
            if key is not None and used:
                if not latching:
                    plans[key] = used[-1]
                    if used[-1] != known:
                        _store_plan(key, used[-1])
                elif plan == known:
                    # An out-of-memory fallback replaces the plan in this process only.
                    plans[key] = used[-1]
                    if latch_new is not None:
                        _store_plan(key, latch_new)
                elif latch_new is not None:
                    # the new latch did not fit this decode: keep it for the decodes it does fit
                    plans[key] = latch_new
                    _store_plan(key, latch_new)

    def _run(
        z: Any, args: tuple, kwargs: dict, plan: tuple, need: Optional[int], used: list
    ) -> Any:
        if plan[0] in ("wide", "stock"):
            stats["tiled"] += 1
            if plan[0] == "stock":
                out = decode(z, *args, **kwargs)
                used.append(("stock",))
                return out
            wide = tuple(plan[1:])
            stock = (
                vae.tile_sample_min_height,
                vae.tile_sample_stride_height,
                vae.tile_sample_min_width,
                vae.tile_sample_stride_width,
            )
            (
                vae.tile_sample_min_height,
                vae.tile_sample_stride_height,
                vae.tile_sample_min_width,
                vae.tile_sample_stride_width,
            ) = wide
            if logger is not None:
                logger.info(
                    "video.vae_untiled: wide tiles %dx%d (stride %dx%d) instead of %dx%d",
                    wide[0],
                    wide[2],
                    wide[1],
                    wide[3],
                    stock[0],
                    stock[2],
                )
            import torch

            try:
                out = decode(z, *args, **kwargs)
                stats["wide"] += 1
                used.append(("wide", *wide))
                return out
            except Exception as exc:  # noqa: BLE001
                if not _is_oom(exc):
                    raise
            finally:
                (
                    vae.tile_sample_min_height,
                    vae.tile_sample_stride_height,
                    vae.tile_sample_min_width,
                    vae.tile_sample_stride_width,
                ) = stock
            stats["oom_fallback"] += 1
            oom_wide[:] = [min([need, *oom_wide])] if need is not None else oom_wide
            from .diffusion_vae_oom import clear_partial_decode  # noqa: PLC0415

            clear_partial_decode(vae, z)
            torch.cuda.empty_cache()
            if logger is not None:
                logger.warning(
                    "video.vae_untiled: wide tiles ran out of memory; decoding at the stock tile size"
                )
            out = decode(z, *args, **kwargs)
            used.append(("stock",))
            return out
        import torch

        if plan[0] == "pair":
            out = _paired(z, args, kwargs)
            if out is not _OOM:
                used.append(("pair",))
                return out
            oom_pair[:] = [min([need, *oom_pair])]
            from .diffusion_vae_oom import clear_partial_decode  # noqa: PLC0415

            clear_partial_decode(vae, z)
            torch.cuda.empty_cache()
            if logger is not None:
                logger.warning(
                    "video.vae_untiled: 2 latent frames per call ran out of memory; one frame per call"
                )
        vae.use_tiling = False
        try:
            out = decode(z, *args, **kwargs)
            stats["untiled"] += 1
            used.append(("untiled",))
            return out
        except Exception as exc:  # noqa: BLE001
            if not _is_oom(exc):
                raise
        finally:
            vae.use_tiling = True
        # Retried outside the handler so the failed attempt's tensors (held by the traceback) are gone first.
        stats["oom_fallback"] += 1
        oom_need[:] = [min([need, *oom_need])]
        from .diffusion_vae_oom import clear_partial_decode  # noqa: PLC0415

        clear_partial_decode(vae, z)
        torch.cuda.empty_cache()
        if logger is not None:
            logger.warning("video.vae_untiled: untiled decode ran out of memory; decoding tiled")
        shape, itemsize = tuple(z.shape), _decoder_itemsize(vae)
        device = _decode_device(vae, z)
        if _uses_measured_margin(family, shape, itemsize, device):
            plan, _ = _natural(shape, itemsize, device, need, _limited_free_bytes(device))
            if plan[0] == "wide":
                return _run(z, args, kwargs, plan, need, used)
        out = decode(z, *args, **kwargs)
        used.append(("stock",))
        return out

    def _paired(z: Any, args: tuple, kwargs: dict) -> Any:
        vae.use_tiling = False
        vae.__dict__[_PAIR_ATTR] = True
        try:
            out = decode(z, *args, **kwargs)
            stats["untiled"] += 1
            stats["paired"] += 1
            return out
        except Exception as exc:  # noqa: BLE001
            if not _is_oom(exc):
                raise
        finally:
            vae.__dict__[_PAIR_ATTR] = False
            vae.use_tiling = True
        return _OOM

    def untiled_when_fits(*args: Any, **kwargs: Any) -> Any:
        try:
            run_offload_hook_first(vae, logger)
            return gated(*args, **kwargs)
        finally:
            # A failed VAE compile restores its eager decode into this slot, so put the wrapper back.
            if not _in_chain(vae.__dict__.get("decode"), untiled_when_fits):
                vae.decode = untiled_when_fits

    untiled_when_fits._unsloth_untiled_decode = True
    untiled_when_fits._unsloth_untiled_stats = stats
    vae._unsloth_untiled_stats = stats
    vae.decode = untiled_when_fits
    if logger is not None:
        logger.info("video.vae_untiled: resident %s VAE decodes untiled when it fits", family)
    return True


def untiled_decode_stats(pipe: Any) -> Optional[dict]:
    """``wide`` is a subset of ``tiled``."""
    stats = getattr(getattr(pipe, "vae", None), "_unsloth_untiled_stats", None)
    return dict(stats) if isinstance(stats, dict) else None


def decode_stats_delta(before: Optional[dict], after: Optional[dict]) -> Optional[dict]:
    if after is None:
        return None
    before = before or {}
    return {k: v - before.get(k, 0) for k, v in after.items()}
