# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.2 VAE decode in torch for sd.cpp renders on a CPU-only host.

On the CPU, sd.cpp's VAE decode runs its convolutions through ggml's dense F16 GEMM, which is 2.2-3.2x
slower than oneDNN on the same cores: the FLUX.2 VAE takes 80-86 s at 1024 px against 35-39 s in torch fp32
from the same weights (Zen 2, 8 threads). When the server can return the final latent
(``features_by_mode.img_gen.output_latent``), the render asks for it and decodes here, exactly as diffusers'
FLUX.2 pipelines do after their denoise loop: batch-norm denormalize, unpatchify, ``vae.decode``.

Only for FLUX.2 VAE families on a CPU server on x86-64 (the measured case); anything else, or a decode failure,
keeps sd.cpp's own decode. ``UNSLOTH_SD_CPP_TORCH_VAE=0`` turns it off, ``=1`` also allows other CPU
architectures. ``STATS`` counts decoded images and fallbacks.

On x86-64 the decoder's upsamplers (nearest 2x + 3x3 conv) are folded at load into ConvTranspose2d(k4, s2, p1), as
in ``diffusion_vae_strips``; the weight stays NCHW (oneDNN ran a channels_last one 26% slower).
``UNSLOTH_VAE_UPSAMPLE_FOLD=0`` keeps the stock upsamplers, ``=1`` also folds on other CPU architectures.
"""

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
# oneDNN against ggml's F16 GEMM, 1024 px, 4 threads: Windows x64 31 s against 69 s, EPYC 9V45 25 s against 43 s,
# but 58 s against 49 s on ARM (Neoverse N2), so aarch64 needs the explicit switch.
_DEFAULT_MACHINES = frozenset({"x86_64", "amd64"})
# Families whose sd.cpp VAE is the FLUX.2 AutoencoderKLFlux2 file and whose final latent is the
# 128-channel patchified one diffusers' Flux2 pipelines decode.
FAMILIES = frozenset({"flux.2-klein", "flux.2-dev"})
SERVER_FEATURE = "output_latent"

STATS = {"decoded": 0, "fallback": 0}
FOLD_STATS = {"folded": 0}
_LOCK = threading.Lock()
_CACHE: dict[tuple, Any] = {}
# Files whose decoder could not be built (path, size, mtime): they keep sd.cpp's decode until the next load.
_FAILED: set[tuple] = set()
_EPOCH = [0]


def enabled() -> bool:
    value = (os.environ.get(ENV) or "").strip().lower()
    if value in _DISABLE_TOKENS:
        return False
    return value in _FORCE_TOKENS or _measured_host()


def _measured_host() -> bool:
    """x86-64 Linux and Windows. Not an Intel Mac (its last PyTorch is 2.2), and not an x64 Python that Windows
    emulates on ARM: PyTorch would run emulated there while sd-server is a native build."""
    if platform.system() == "Darwin" or platform.machine().lower() not in _DEFAULT_MACHINES:
        return False
    if platform.system() != "Windows":
        return True
    from core.inference.wsl_host import native_machine

    return native_machine() == "x86_64"


def applies(state: Any, *, layers: Optional[int] = None) -> bool:
    """True if a CPU render decodes here: FLUX.2 VAE on disk, one image, torch and diffusers."""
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
    """The diffusers config next to the weights when there is one; None keeps AutoencoderKLFlux2's defaults,
    which are the FLUX.2 VAE's."""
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
    """The cached decoder; with ``epoch`` nothing is loaded once ``release`` ran after it was read."""
    import torch
    from diffusers import AutoencoderKLFlux2
    from safetensors.torch import load_file

    fold = _fold_enabled()
    # The fold switch is part of the key, so a same-process toggle never reuses the other decoder.
    key = (*_file_key(vae_path), fold)
    with _LOCK:
        if epoch is not None and epoch != _EPOCH[0]:
            return None
        vae = _CACHE.get(key)
        if vae is not None:
            return vae
        # Built outside inference mode: the fold reads weight version counters, which inference tensors lack,
        # and a cached decoder must not depend on its first caller's grad mode.
        with torch.inference_mode(False):
            config = _vae_config(vae_path) or {}
            accepted = inspect.signature(AutoencoderKLFlux2.__init__).parameters
            vae = AutoencoderKLFlux2(**{k: v for k, v in config.items() if k in accepted})
            # Built in fp32; the copy casts a bf16 / fp16 file up.
            vae.load_state_dict(load_file(vae_path), strict = True)
            vae = vae.eval().requires_grad_(False)
            # Only the decoder runs here; the encoder would be a second copy of its weights in host RAM.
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
    """Replace each stock ``Upsample2D`` (nearest 2x, 3x3 conv, p1) of ``vae.decoder`` with the equivalent
    ConvTranspose2d(k4, s2, p1); returns how many were folded. A non-finite fold keeps the stock upsampler."""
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


# fp32 full-res activations (128-channel up blocks) and weights; 4.4 GB peak at 1024 px.
_DECODE_BYTES_PER_PIXEL = 3072
_DECODE_FIXED_BYTES = 512 << 20
_DECODE_RESERVE_BYTES = 1 << 30


def decode_bytes(width: int, height: int) -> int:
    return int(width) * int(height) * _DECODE_BYTES_PER_PIXEL + _DECODE_FIXED_BYTES


def fits_host_ram(width: int, height: int) -> bool:
    """True when one image's torch decode leaves the reserve free in host RAM (unknown RAM: True);
    batch size does not matter, and Windows caps by commit headroom, not physical RAM."""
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
    """Drop the cached decoder (model unload or switch, or a render without room for it) and give its memory back to the OS:
    freed fp32 weights would otherwise stay with this process."""
    with _LOCK:
        _EPOCH[0] += 1
        held = bool(_CACHE)
        _CACHE.clear()
        _FAILED.clear()
    if held:
        from core.inference.diffusion_memory import reclaim_host_memory
        reclaim_host_memory(logger = logger)


def check(vae_path: str) -> None:
    """Raise when ``vae_path`` is not in the layout ``_load_decoder`` takes, from its header alone: no torch or
    diffusers import."""
    from safetensors import safe_open

    if _file_key(vae_path) in _FAILED:
        raise ValueError("this VAE file could not be loaded before")
    config = _vae_config(vae_path) or {}
    encoder = config.get("block_out_channels") or (128, 256, 512, 512)
    decoder = config.get("decoder_block_out_channels") or encoder
    latent = config.get("latent_channels") or 32
    # A tensor of each part; the mid-block names tell the diffusers layout from the original FLUX one.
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
    """Load the decoder on a thread while the server renders: importing diffusers and building it takes about
    20 s on a slow PC. ``decode`` waits for it, and raises what it raised."""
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
    """Load the decoder for ``vae_path`` now (cached); raises when it cannot be built."""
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
    """PIL images for sd.cpp's final FLUX.2 latents ``(shape [N, 128, H/16, W/16], float32 bytes)``. A set
    ``cancel_event`` raises ``SdCppCancelled`` before the next image, as the server path does."""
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
                    # VaeImageProcessor.postprocess(output_type="pil"): [-1, 1] -> [0, 1] -> round to uint8.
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
