# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Torch decode of sd.cpp's FLUX.2 latents on CPU-only hosts (x86-64 by default), faster than ggml's VAE."""

from __future__ import annotations

import importlib.util
import inspect
import json
import logging
import os
import platform
import threading
from pathlib import Path
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)

ENV = "UNSLOTH_SD_CPP_TORCH_VAE"
_DISABLE_TOKENS = frozenset({"0", "off", "false", "no"})
_FORCE_TOKENS = frozenset({"1", "on", "true", "yes"})
# On ARM (Neoverse N2) ggml's decode was faster, so aarch64 needs the explicit switch.
_DEFAULT_MACHINES = frozenset({"x86_64", "amd64"})
# Families whose final sd.cpp latent is the 128-channel patchified one diffusers' Flux2 pipelines decode.
FAMILIES = frozenset({"flux.2-klein", "flux.2-dev"})
SERVER_FEATURE = "output_latent"

STATS = {"decoded": 0, "fallback": 0}
FOLD_STATS = {"folded": 0}
_LOCK = threading.Lock()
_CACHE: dict[tuple, Any] = {}
# Files (path, size, mtime) whose decoder failed to build: sd.cpp decodes them until release().
_FAILED: set[tuple] = set()
_EPOCH = [0]


def enabled() -> bool:
    value = (os.environ.get(ENV) or "").strip().lower()
    if value in _DISABLE_TOKENS:
        return False
    return value in _FORCE_TOKENS or _measured_host()


def _measured_host() -> bool:
    """x86-64 non-Mac hosts only; also excludes x64 Python emulated on Windows ARM, as sd-server is native there."""
    if platform.system() == "Darwin" or platform.machine().lower() not in _DEFAULT_MACHINES:
        return False
    if platform.system() != "Windows":
        return True
    from core.inference.wsl_host import native_machine

    return native_machine() == "x86_64"


def applies(state: Any, *, layers: Optional[int] = None) -> bool:
    if not enabled() or layers:
        return False
    if getattr(state, "device", None) != "cpu" or getattr(state, "server", None) is None:
        return False
    if getattr(getattr(state, "family", None), "name", None) not in FAMILIES:
        return False
    vae = getattr(getattr(state, "files", None), "vae", None)
    if not vae or not os.path.isfile(vae):
        return False
    return all(importlib.util.find_spec(name) is not None for name in ("torch", "diffusers"))


def _vae_config(vae_path: str) -> Optional[dict]:
    """None keeps AutoencoderKLFlux2's defaults, which are the FLUX.2 VAE's."""
    config = Path(vae_path).parent / "config.json"
    if not config.is_file():
        return None
    try:
        data = json.loads(config.read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("_class_name") != "AutoencoderKLFlux2":
        return None
    return data


def _file_key(vae_path: str) -> tuple:
    st = os.stat(vae_path)
    return (os.path.realpath(vae_path), st.st_size, st.st_mtime_ns)


def _load_decoder(vae_path: str, epoch: Optional[int] = None) -> Any:
    """Returns None when release() ran after epoch was read."""
    import torch
    from diffusers import AutoencoderKLFlux2
    from safetensors.torch import load_file

    fold = _fold_enabled()
    key = (*_file_key(vae_path), fold)
    with _LOCK:
        if epoch is not None and epoch != _EPOCH[0]:
            return None
        vae = _CACHE.get(key)
        if vae is not None:
            return vae
        # The fold reads weight version counters, which inference tensors lack.
        with torch.inference_mode(False):
            config = _vae_config(vae_path) or {}
            accepted = inspect.signature(AutoencoderKLFlux2.__init__).parameters
            vae = AutoencoderKLFlux2(**{k: v for k, v in config.items() if k in accepted})
            vae.load_state_dict(load_file(vae_path), strict = True)
            vae = vae.eval().requires_grad_(False)
            vae.encoder = None
            vae.quant_conv = None
            vae = vae.to(memory_format = torch.channels_last)
            if fold:
                _fold_upsamplers(vae)
        _CACHE.clear()
        _CACHE[key] = vae
        return vae


def _fold_enabled() -> bool:
    from core.inference.diffusion_vae_strips import _fold_mode

    mode = _fold_mode()
    if mode == "off":
        return False
    return mode == "force" or platform.machine().lower() in _DEFAULT_MACHINES


def _fold_upsamplers(vae: Any) -> int:
    import torch
    from diffusers.models.upsampling import Upsample2D

    from core.inference.diffusion_vae_strips import _fold_ok, folded_upsample_weight

    count = 0
    for block in getattr(vae.decoder, "up_blocks", None) or ():
        ups = getattr(block, "upsamplers", None)
        if not ups:
            continue
        for i, up in enumerate(ups):
            conv = getattr(up, "conv", None)
            if (
                type(up) is not Upsample2D
                or not up.use_conv
                or up.use_conv_transpose
                or not up.interpolate
                or up.norm is not None
                or not isinstance(conv, torch.nn.Conv2d)
                or not _fold_ok(conv, conv.weight.new_empty(1, conv.in_channels, 1, 1))
            ):
                continue
            weight = folded_upsample_weight(conv).contiguous()
            if not bool(torch.isfinite(weight).all()):
                continue
            tconv = torch.nn.ConvTranspose2d(
                conv.in_channels, conv.out_channels, 4, stride = 2, padding = 1,
                bias = conv.bias is not None, device = "meta",
            )  # fmt: skip
            tconv.weight = torch.nn.Parameter(weight, requires_grad = False)
            if conv.bias is not None:
                tconv.bias = torch.nn.Parameter(conv.bias.detach().clone(), requires_grad = False)
            ups[i] = tconv.eval()
            count += 1
    FOLD_STATS["folded"] += count
    return count


# Covers fp32 full-resolution activations (128-channel up blocks) and weights.
_DECODE_BYTES_PER_PIXEL = 3072
_DECODE_FIXED_BYTES = 512 << 20
_DECODE_RESERVE_BYTES = 1 << 30


def decode_bytes(width: int, height: int) -> int:
    return int(width) * int(height) * _DECODE_BYTES_PER_PIXEL + _DECODE_FIXED_BYTES


def fits_host_ram(width: int, height: int) -> bool:
    """Unknown RAM returns True; Windows caps by commit headroom, not physical RAM."""
    try:
        from core.inference.diffusion_small_host import host_commit_mib, host_ram_mib
        available = host_ram_mib()[1]
        commit = host_commit_mib()
    except Exception:  # noqa: BLE001 -- unreadable is "cannot tell", as for the other host-RAM gates
        return True
    if commit is not None:
        available = commit if available is None else min(available, commit)
    if available is None:
        return True
    return int(available) << 20 >= decode_bytes(width, height) + _DECODE_RESERVE_BYTES


def release() -> None:
    with _LOCK:
        _EPOCH[0] += 1
        held = bool(_CACHE)
        _CACHE.clear()
        _FAILED.clear()
    if held:
        from core.inference.diffusion_memory import reclaim_host_memory
        reclaim_host_memory(logger = logger)


def check(vae_path: str) -> None:
    """Reads only the file header: no torch or diffusers import."""
    from safetensors import safe_open

    if _file_key(vae_path) in _FAILED:
        raise ValueError("this VAE file could not be loaded before")
    config = _vae_config(vae_path) or {}
    encoder = config.get("block_out_channels") or (128, 256, 512, 512)
    decoder = config.get("decoder_block_out_channels") or encoder
    latent = config.get("latent_channels") or 32
    # The mid-block names tell the diffusers layout from the original FLUX one.
    expected = {
        "encoder.conv_in.weight": (0, encoder[0]),
        "encoder.mid_block.resnets.0.conv1.weight": (0, encoder[-1]),
        "decoder.conv_in.weight": (1, latent),
        "decoder.mid_block.resnets.0.conv1.weight": (0, decoder[-1]),
        "decoder.conv_out.weight": (1, decoder[0]),
        "bn.running_mean": (0, latent * 4),
        "bn.running_var": (0, latent * 4),
    }
    with safe_open(vae_path, framework = "numpy") as f:
        names = set(f.keys())
        wrong = [
            name
            for name, (dim, size) in expected.items()
            if name not in names or f.get_slice(name).get_shape()[dim] != size
        ]
    if wrong:
        raise ValueError(f"not a FLUX.2 VAE file in diffusers' layout: {wrong}")


def preload(vae_path: str) -> None:
    epoch = _EPOCH[0]
    if any(key[:3] == _file_key(vae_path) for key in list(_CACHE)):
        return

    def _run() -> None:
        try:
            _load_decoder(vae_path, epoch)
        except Exception as exc:  # noqa: BLE001 -- decode() meets the same error and falls back
            logger.debug("sd_cpp.torch_vae: preload failed: %s", exc)

    threading.Thread(target = _run, name = "sd-cpp-torch-vae", daemon = True).start()


def prepare(vae_path: str) -> None:
    _load_decoder(vae_path)


def _latent_tensor(shape: Sequence[int], data: bytes) -> Any:
    import torch

    shape = tuple(int(n) for n in shape)
    if len(shape) != 4 or shape[1] % 4:
        raise ValueError(f"unexpected FLUX.2 latent shape {shape}")
    count = 1
    for n in shape:
        count *= n
    if len(data) != count * 4:
        raise ValueError(f"latent holds {len(data)} bytes, shape {shape} needs {count * 4}")
    return torch.frombuffer(bytearray(data), dtype = torch.float32).reshape(shape)


def decode(
    latents: Sequence[tuple[Sequence[int], bytes]],
    vae_path: str,
    *,
    threads: Optional[int] = None,
    cancel_event: Optional[threading.Event] = None,
) -> list:
    """sd.cpp's final FLUX.2 latents are (shape [N, 128, H/16, W/16], float32 bytes)."""
    import torch
    from PIL import Image

    try:
        vae = _load_decoder(vae_path)
    except Exception:
        _FAILED.add(_file_key(vae_path))
        raise
    previous = torch.get_num_threads()
    if threads and threads > 0:
        torch.set_num_threads(int(threads))
    images = []
    try:
        mean = vae.bn.running_mean.view(1, -1, 1, 1)
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
        with torch.inference_mode():
            for shape, data in latents:
                z = _latent_tensor(shape, data) * std + mean
                n, c, h, w = z.shape
                # diffusers' Flux2 _unpatchify_latents: (N, C*4, h, w) -> (N, C, 2h, 2w).
                z = (
                    z.reshape(n, c // 4, 2, 2, h, w)
                    .permute(0, 1, 4, 2, 5, 3)
                    .reshape(n, c // 4, h * 2, w * 2)
                )
                # One image at a time: a batch would multiply the full-resolution activations.
                for one in z.split(1):
                    if cancel_event is not None and cancel_event.is_set():
                        from core.inference.sd_cpp_engine import SdCppCancelled
                        raise SdCppCancelled("sd-server generation was cancelled.")
                    out = vae.decode(
                        one.contiguous(memory_format = torch.channels_last), return_dict = False
                    )[0]
                    # Matches VaeImageProcessor.postprocess: [-1, 1] to [0, 1], rounded to uint8.
                    pixels = ((out.float() / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8)
                    for frame in pixels.permute(0, 2, 3, 1).contiguous().numpy():
                        images.append(Image.fromarray(frame, mode = "RGB"))
                    del out, pixels
    finally:
        if threads and threads > 0:
            torch.set_num_threads(previous)
    STATS["decoded"] += len(images)
    return images


def note_fallback(reason: str) -> None:
    STATS["fallback"] += 1
    logger.warning("sd_cpp.torch_vae: falling back to sd.cpp's VAE decode: %s", reason)
