# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Iterator, Optional

from .diffusion_load_stop import raise_if_load_stopped

H3_HOSTED_VAE_ENV = "UNSLOTH_H3_HOSTED_VAE"
# File size and tensor_digest of the hosted file.
_BYTES = 5_207_808_496
_LAYOUT = "048023f8ac8c2c4f09c9466e44c1f63e74f4d785532fb115f0f40fb30b4f1099"
# diffusers keeps the latents stats in the config and has no mask token.
_NOT_WEIGHTS = frozenset({"latents_mean", "latents_std", "decoder.mask_token"})
_ROWS = 256
_RENAMES = (
    (re.compile(r"^decoder\.x_embedder\."), "decoder.proj_in."),
    (re.compile(r"\.attn\.to_out\."), ".attn.to_out.0."),
    (re.compile(r"\.ff\.w1\."), ".ff.net.0.proj."),
    (re.compile(r"\.ff\.w2\."), ".ff.net.2."),
    (re.compile(r"^encoder\.down\.(\d+)\.block\.(\d+)\."), r"encoder.down_blocks.\1.resnets.\2."),
    (re.compile(r"\.nin_shortcut\."), ".conv_shortcut."),
    (
        re.compile(r"^encoder\.down\.(\d+)\.downsample\.conv\."),
        r"encoder.down_blocks.\1.downsamplers.0.conv.",
    ),
)


def h3_hosted_vae_enabled() -> bool:
    return (os.environ.get(H3_HOSTED_VAE_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _snapshots(repo: str) -> Iterator[Path]:
    """An older snapshot still holds its files after ``refs/main`` moves on."""
    from huggingface_hub import constants

    from .diffusion import hub_cache_dir
    from .diffusion_families import _cached_revisions

    for root in dict.fromkeys((str(hub_cache_dir()), str(constants.HF_HUB_CACHE))):
        older = Path(root) / f"models--{repo.replace('/', '--')}" / "snapshots"
        yield from dict.fromkeys((*_cached_revisions(Path(root), repo), *sorted(older.glob("*"))))


def _is_expected(path: Any) -> bool:
    from .diffusion_dense_twins import tensor_digest
    try:
        return os.path.getsize(path) == _BYTES and tensor_digest([path]) == _LAYOUT
    except Exception:  # noqa: BLE001 -- an unreadable file is not the expected one
        return False


def _cached_copies(source: tuple[str, str]) -> list[Path]:
    return [p for p in (snap / source[1] for snap in _snapshots(source[0])) if p.is_file()]


def h3_hosted_vae_path(source: tuple[str, str]) -> Optional[str]:
    return next((str(p) for p in _cached_copies(source) if _is_expected(p)), None)


def h3_released_vae_cached(base: str) -> bool:
    from .diffusion_families import canonical_base, mirror_repo
    from .media_locality import _component_present

    upstream = canonical_base(base)
    return any(
        _component_present(snapshot / "vae")
        for repo in dict.fromkeys(r for r in (base, upstream, mirror_repo(upstream)) if r)
        for snapshot in _snapshots(repo)
    )


def h3_hosted_vae_source(
    fam: Any,
    kind: str,
    base: Optional[str],
    *,
    local_files_only: bool = False,
) -> Optional[tuple[str, str]]:
    """(repo, filename) of the hosted VAE, only for its source release; never a second download."""
    from .diffusion_families import canonical_base
    from .video_minimax_h3 import H3_VIDEO_VAE, h3_component_source

    if (
        not h3_hosted_vae_enabled()
        or os.environ.get("UNSLOTH_DIFFUSION_NO_MIRROR", "").strip()
        or getattr(fam, "name", None) != "minimax-h3"
        or kind not in ("pipeline", "single_file")
        or not base
        or canonical_base(base).strip().lower() != str(getattr(fam, "base_repo", "")).lower()
    ):
        return None
    source = (h3_component_source(H3_VIDEO_VAE), H3_VIDEO_VAE)
    if h3_hosted_vae_path(source):
        return source
    # The Hub client returns a damaged cached copy as it is, so the load would fall back.
    if local_files_only or _cached_copies(source) or h3_released_vae_cached(base):
        return None
    return source


def h3_native_vae_parts(state: dict[str, Any], heads: int) -> dict[str, list]:
    """Inverse of diffusers' ``convert_minimax_h3_to_diffusers.py``."""
    out: dict[str, list] = {}
    for key, tensor in state.items():
        if key in _NOT_WEIGHTS:
            continue
        parts = [tensor]
        if ".attn.to_qkv." in key:
            rows = tensor.chunk(3 * heads, dim = 0)
            for i, name in enumerate(("to_q", "to_k", "to_v")):
                out[key.replace("to_qkv", name)] = list(rows[i::3])
            continue
        if ".ff.w1." in key:
            # w1 holds (gate, up), diffusers' SwiGLU (up, gate)
            parts = list(tensor.chunk(2, dim = 0))[::-1]
        for pattern, name in _RENAMES:
            key = pattern.sub(name, key)
        out[key] = parts
    return out


def _pin_while_reading() -> bool:
    """Pinned only at the end of the load, 5 GB of converted weights went to swap on a small Radeon PC."""
    from .video_minimax_h3_residency import H3_VAE_PINNED_SWAP_ENV, _small_radeon_pc
    from .video_minimax_h3_te import h3_te_pin_allowed

    try:
        off = (os.environ.get(H3_VAE_PINNED_SWAP_ENV) or "").strip().lower()
        if off in ("0", "off", "false", "no"):
            return False
        return _small_radeon_pc() and h3_te_pin_allowed(_BYTES)
    except Exception:  # noqa: BLE001 -- unreadable: pinned at the end of the load, as before
        return False


class _PinnedRoom:
    """Tensors cut from pinned arenas. torch rounds each arena up to a power of two, so they are 1 GiB, not one of 5."""

    _ARENA = 1 << 30
    _ALIGN = 512

    def __init__(self) -> None:
        self.arena = None
        self.used = 0

    def empty(self, shape: tuple, dtype: Any) -> Any:
        import math

        import torch

        nbytes = math.prod(shape) * dtype.itemsize
        if self.arena is None or self.used + nbytes > self.arena.numel():
            size = max(self._ARENA, nbytes)
            self.arena = torch.empty(size, dtype = torch.uint8, pin_memory = True)
            self.used = 0
        out = self.arena[self.used : self.used + nbytes].view(dtype).view(shape)
        self.used += -(-nbytes // self._ALIGN) * self._ALIGN
        return out


def _join(
    parts: list,
    dtype: Any,
    empty: Any = None,
) -> Any:
    """``parts`` stacked along dim 0 as ``dtype``. Through a small float32 buffer: torch has no fast fp16 to bf16 path.
    ``empty(shape, dtype)`` gives the memory to write to."""
    import torch

    shape = (sum(len(p) for p in parts), *parts[0].shape[1:])
    out = empty(shape, dtype) if empty else torch.empty(shape, dtype = dtype)
    scratch = None
    row = 0
    for part in parts:
        for piece in part.split(_ROWS, dim = 0):
            if scratch is None or len(piece) > len(scratch):
                scratch = torch.empty(piece.shape, dtype = torch.float32)
            wide = scratch[: len(piece)].copy_(piece)
            out[row : row + len(piece)].copy_(wide)
            row += len(piece)
    return out


def h3_hosted_vae_files(source: Optional[tuple[str, str]], api: Any) -> list[tuple[str, int]]:
    if source is None:
        return []
    if h3_hosted_vae_path(source):
        return [(source[1], _BYTES)]
    try:
        info = api.model_info(source[0], files_metadata = True)
    except Exception:  # noqa: BLE001 -- an unavailable file keeps the released shards
        return []
    return [
        (s.rfilename, _BYTES)
        for s in (info.siblings or [])
        if s.rfilename == source[1] and getattr(s, "size", None) == _BYTES
    ]


def check_h3_hosted_vae(path: str) -> None:
    if not _is_expected(path):
        raise ValueError(f"'{os.path.basename(path)}' is not the expected MiniMax-H3 video VAE")


def _reader(path: str) -> dict[str, str]:
    from safetensors import safe_open
    from .safetensors_pread import _backend_for, _supports_backend

    pread = _supports_backend(safe_open) and _backend_for(path, diffusers = True) == "pread"
    return {"backend": "pread"} if pread else {}


def _drop_cached_file(path: str) -> None:
    # Beside the pinned copy, the cached file makes Linux swap the server out.
    try:
        with open(path, "rb") as file:
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def load_h3_hosted_vae(
    path: str,
    config: dict,
    dtype: Any,
    logger: Any = None,
) -> Any:
    import torch
    from accelerate import init_empty_weights
    from diffusers import AutoencoderKLMiniMaxH3
    from safetensors import safe_open

    with init_empty_weights():
        vae = AutoencoderKLMiniMaxH3.from_config(config)
    heads = int(vae.config.decoder_num_attention_heads)
    pinned = set(getattr(type(vae), "_keep_in_fp32_modules", None) or ())

    def read(empty: Any = None) -> dict:
        state = {}
        with safe_open(path, framework = "pt", **_reader(path)) as stored:
            for native in stored.keys():
                raise_if_load_stopped()
                for key, parts in h3_native_vae_parts(
                    {native: stored.get_tensor(native)}, heads
                ).items():
                    raise_if_load_stopped()
                    # diffusers' own rule for _keep_in_fp32_modules
                    to = torch.float32 if pinned.intersection(key.split(".")) else dtype
                    state[key] = _join(parts, to, empty)
        return state

    in_pinned = _pin_while_reading()
    if in_pinned:
        try:
            state = read(_PinnedRoom().empty)
        except RuntimeError as exc:  # the driver refused the memory
            raise_if_load_stopped()
            if logger is not None:
                logger.warning("video.h3_hosted_vae: read into ordinary RAM: %s", exc)
            in_pinned = False
    if in_pinned:
        _drop_cached_file(path)
    else:
        state = read()
    raise_if_load_stopped()
    vae.load_state_dict(state, strict = True, assign = True)
    vae.requires_grad_(False)
    vae.eval()
    if logger is not None:
        logger.info(
            "video.h3_hosted_vae: video VAE read from %s (%.2f GB) instead of the released fp32 shards%s",
            os.path.basename(path),
            os.path.getsize(path) / 1e9,
            ", straight into pinned RAM" if in_pinned else "",
        )
    return vae
