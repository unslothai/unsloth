# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3's video VAE from our hosted fp16 file (5.21 GB) in place of the release's fp32 ``vae/`` shards (10.42 GB).

The file is the one the GGUF engine already reads (``H3_VIDEO_VAE``): the released weights in sd.cpp's layout, rounded
to fp16. It is renamed back to diffusers' layout and cast to the dtypes ``from_pretrained`` gives the fp32 shards, so
nothing after the load sees another type. ``UNSLOTH_H3_HOSTED_VAE=0`` reads the released shards again."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Iterator, Optional

H3_HOSTED_VAE_ENV = "UNSLOTH_H3_HOSTED_VAE"
# The file's size and tensor_digest (names, dtypes, shapes): a cut-off or replaced file is seen before the shards are
# left out of the download.
_BYTES = 5_207_808_496
_LAYOUT = "048023f8ac8c2c4f09c9466e44c1f63e74f4d785532fb115f0f40fb30b4f1099"
# Stored beside the weights; diffusers keeps the first two in the config and has no mask token.
_NOT_WEIGHTS = frozenset({"latents_mean", "latents_std", "decoder.mask_token"})
# Rows converted at a time: 2 MB of float32 for the widest weights.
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
    """Every cached snapshot, ``refs/main`` first: an older one still holds its files after the ref moves on."""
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
    """The checked hosted file on disk, or None."""
    return next((str(p) for p in _cached_copies(source) if _is_expected(p)), None)


def h3_released_vae_cached(base: str) -> bool:
    """Whether every fp32 shard of the released ``vae/`` is on disk, under ``base`` or the other side of its mirror."""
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
    """``(repo, filename)`` this load reads its video VAE from, or None for the released shards.

    Only the release the file was made from, and never a second download: shards already on disk are kept."""
    from .diffusion_families import canonical_base
    from .video_minimax_h3 import H3_VIDEO_VAE, h3_component_source

    if (
        not h3_hosted_vae_enabled()
        # the opt-out for people who want every file from the vendor's repo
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
    # The Hub client returns a damaged copy as it is, so the load would fall back after the plan promised otherwise.
    if local_files_only or _cached_copies(source) or h3_released_vae_cached(base):
        return None
    return source


def h3_native_vae_parts(state: dict[str, Any], heads: int) -> dict[str, list]:
    """``{diffusers name: [views of sd.cpp's tensors, in row order]}``: the inverse of diffusers'
    ``convert_minimax_h3_to_diffusers.py``. Copies nothing."""
    out: dict[str, list] = {}
    for key, tensor in state.items():
        if key in _NOT_WEIGHTS:
            continue
        parts = [tensor]
        if ".attn.to_qkv." in key:
            # rows are q, k, v per head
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


def _join(parts: list, dtype: Any) -> Any:
    """``parts`` stacked along dim 0 as ``dtype``. Through a small float32 buffer: torch has no fast fp16 to bf16 path."""
    import torch

    out = torch.empty((sum(len(p) for p in parts), *parts[0].shape[1:]), dtype = dtype)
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
    """``[(filename, size)]`` when the expected file is on disk or listed on the Hub, else []."""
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
    """The backend this load gives diffusers' own shards (pread on DGX Spark, where mmap is 20x slower)."""
    from safetensors import safe_open
    from .safetensors_pread import _backend_for, _supports_backend

    pread = _supports_backend(safe_open) and _backend_for(path, diffusers = True) == "pread"
    return {"backend": "pread"} if pread else {}


def load_h3_hosted_vae(
    path: str,
    config: dict,
    dtype: Any,
    logger: Any = None,
) -> Any:
    """``AutoencoderKLMiniMaxH3`` from the hosted file, each weight in the dtype ``from_pretrained(dtype)`` gives it.
    Strict: a missing, extra or misshapen tensor raises before anything is returned."""
    import torch
    from accelerate import init_empty_weights
    from diffusers import AutoencoderKLMiniMaxH3
    from safetensors import safe_open

    with init_empty_weights():
        vae = AutoencoderKLMiniMaxH3.from_config(config)
    heads = int(vae.config.decoder_num_attention_heads)
    pinned = set(getattr(type(vae), "_keep_in_fp32_modules", None) or ())
    state = {}
    with safe_open(path, framework = "pt", **_reader(path)) as stored:
        for native in stored.keys():
            for key, parts in h3_native_vae_parts(
                {native: stored.get_tensor(native)}, heads
            ).items():
                # diffusers' own rule for _keep_in_fp32_modules
                to = torch.float32 if pinned.intersection(key.split(".")) else dtype
                state[key] = _join(parts, to)
    vae.load_state_dict(state, strict = True, assign = True)
    vae.requires_grad_(False)
    vae.eval()
    if logger is not None:
        logger.info(
            "video.h3_hosted_vae: video VAE read from %s (%.2f GB) instead of the released fp32 shards",
            os.path.basename(path),
            os.path.getsize(path) / 1e9,
        )
    return vae
