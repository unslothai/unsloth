# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Fused ``attn.qkv_proj`` LoRA rows land on the right heads, and a bad alpha is refused, in both H3 loaders.

The raw MiniMax-H3 / H3-Image release stores fused qkv per head ``[h0: q k v, h1: q k v, ...]``; the single-file
repack stores contiguous thirds ``[q_all; k_all; v_all]``. ai-toolkit, musubi-tuner and kohya trainers all train on
the repack, so their qkv B rows are contiguous thirds. DiffSynth-Studio trains on the raw release and saves PEFT
``.lora_B.default`` names, so its rows are per head. Every 128-row block of B below carries its own index, and the
merged ``to_q`` / ``to_k`` / ``to_v`` rows are checked against ``B @ A * alpha / r`` split the way the file stores it.
"""

from __future__ import annotations

import json
import math

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402

from core.inference import diffusion_minimax_h3_image as h3i  # noqa: E402
from core.inference import video_lora  # noqa: E402

HD = 128
HIDDEN = 4
PROJ = ("to_q", "to_k", "to_v")


def _b(heads):
    rows = 3 * heads * HD
    return torch.arange(rows // HD, dtype = torch.float32).repeat_interleave(HD).reshape(rows, 1)


def _keys(fmt, module = "blocks.0.attn.qkv_proj"):
    if fmt == "kohya":
        flat = "lora_unet_" + module.replace(".", "_")
        return f"{flat}.lora_down.weight", f"{flat}.lora_up.weight", f"{flat}.alpha"
    if fmt == "ai_toolkit":
        return (
            f"diffusion_model.{module}.lora_A.weight",
            f"diffusion_model.{module}.lora_B.weight",
            None,
        )
    assert fmt == "diffsynth"
    return f"{module}.lora_A.default.weight", f"{module}.lora_B.default.weight", None


def _save(
    tmp_path,
    fmt,
    heads,
    alpha = None,
    metadata = None,
    name = None,
):
    a_key, b_key, alpha_key = _keys(fmt)
    state = {a_key: torch.ones(1, HIDDEN), b_key: _b(heads)}
    if alpha is not None:
        state[alpha_key or a_key.rsplit(".lora_", 1)[0] + ".alpha"] = torch.tensor(float(alpha))
    path = tmp_path / (name or f"{fmt}_{heads}.safetensors")
    save_file(state, str(path), metadata = metadata)
    return str(path)


def _want(
    heads,
    layout,
    scale = 1.0,
):
    full = _b(heads) @ torch.ones(1, HIDDEN) * scale
    inner = heads * HD
    if layout == "thirds":
        return dict(zip(PROJ, full.split(inner)))
    grouped = full.reshape(heads, 3 * HD, HIDDEN)
    return {p: grouped[:, i * HD : (i + 1) * HD].reshape(inner, HIDDEN) for i, p in enumerate(PROJ)}


def _image(paths, heads):
    deltas = h3i.native_lora_deltas(h3i.read_lora_deltas([(p, 1.0) for p in paths]), heads, HD)
    state = {f"transformer_blocks.0.attn.{p}.weight": torch.zeros(heads * HD, HIDDEN) for p in PROJ}
    assert h3i.merge_lora_deltas_(state, deltas) == {f"transformer_blocks.0.attn.{p}" for p in PROJ}
    return {p: state[f"transformer_blocks.0.attn.{p}.weight"] for p in PROJ}


def _video(paths):
    deltas = video_lora.read_deltas([(p, 1.0) for p in paths], family = "minimax-h3")
    return {p: sum(s * b @ a for a, b, s in deltas[f"transformer_blocks.0.attn.{p}"]) for p in PROJ}


def _assert_rows(got, want):
    for p in PROJ:
        bad = int((~(got[p] == want[p]).all(dim = 1)).sum())
        assert bad == 0, f"{p}: {bad} of {want[p].shape[0]} rows differ"


LAYOUTS = (("kohya", "thirds"), ("ai_toolkit", "thirds"), ("diffsynth", "per_head"))


@pytest.mark.parametrize("heads", [1, 2, 56])
@pytest.mark.parametrize("fmt, layout", LAYOUTS)
def test_h3_image_qkv_rows_land_on_their_heads(tmp_path, fmt, layout, heads):
    alpha = 1.0 if fmt == "kohya" else None
    _assert_rows(_image([_save(tmp_path, fmt, heads, alpha)], heads), _want(heads, layout))


@pytest.mark.parametrize("heads", [1, 2, 56])
@pytest.mark.parametrize("fmt, layout", LAYOUTS)
def test_h3_video_qkv_rows_land_on_their_heads(tmp_path, fmt, layout, heads):
    alpha = 1.0 if fmt == "kohya" else None
    _assert_rows(_video([_save(tmp_path, fmt, heads, alpha)]), _want(heads, layout))


def test_h3_image_mixed_layouts_in_one_load(tmp_path):
    """A kohya (thirds) and a DiffSynth (per head) file in one load: each keeps its own layout."""
    heads = 4
    kohya = _save(tmp_path, "kohya", heads, 2.0)
    diffsynth = _save(tmp_path, "diffsynth", heads)
    got = _image([kohya, diffsynth], heads)
    thirds, per_head = _want(heads, "thirds", 2.0), _want(heads, "per_head")
    _assert_rows(got, {p: thirds[p] + per_head[p] for p in PROJ})


def test_h3_image_qkv_row_count_mismatch_is_refused(tmp_path):
    with pytest.raises(ValueError, match = "qkv rows"):
        _image([_save(tmp_path, "kohya", 2, 1.0)], 3)


@pytest.mark.parametrize("alpha", [math.nan, math.inf, -math.inf, -2.0])
@pytest.mark.parametrize("loader", ["image", "video"])
def test_h3_bad_alpha_key_is_refused(tmp_path, alpha, loader):
    path = _save(tmp_path, "kohya", 2, alpha)
    with pytest.raises(ValueError, match = "a LoRA alpha must be a positive number"):
        _image([path], 2) if loader == "image" else _video([path])


@pytest.mark.parametrize("alpha", ["NaN", "Infinity", -4])
@pytest.mark.parametrize("loader", ["image", "video"])
def test_h3_bad_metadata_alpha_is_refused(tmp_path, alpha, loader):
    meta = {
        "lora_adapter_metadata": json.dumps({"r": 1, "lora_alpha": alpha})
        .replace('"NaN"', "NaN")
        .replace('"Infinity"', "Infinity")
    }
    path = _save(tmp_path, "ai_toolkit", 2, metadata = meta)
    with pytest.raises(ValueError, match = "a LoRA alpha must be a positive number"):
        _image([path], 2) if loader == "image" else _video([path])


@pytest.mark.parametrize("loader", ["image", "video"])
def test_h3_zero_and_positive_alpha_still_load(tmp_path, loader):
    zero = _save(tmp_path, "kohya", 2, 0.0, name = "zero.safetensors")
    half = _save(tmp_path, "kohya", 2, 0.5, name = "half.safetensors")
    load = (lambda p: _image([p], 2)) if loader == "image" else (lambda p: _video([p]))
    _assert_rows(load(zero), _want(2, "thirds", 1.0))
    _assert_rows(load(half), _want(2, "thirds", 0.5))
