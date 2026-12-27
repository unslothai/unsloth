# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A LoRA merged into 16-bit weights keeps its strength, on every path that merges one."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_lora_fuse as fold  # noqa: E402
from core.inference import diffusion_lora_quant_merge as quant_merge  # noqa: E402
from core.inference import video_lora  # noqa: E402
from core.inference.lora_rounding import round_merged  # noqa: E402

ROWS, COLS = 256, 512


def _parts(share, dtype = torch.bfloat16):
    """A weight and LoRA factors whose product is ``share`` of it."""
    gen = torch.Generator().manual_seed(5)
    w = (torch.randn(ROWS, COLS, generator = gen) * 0.05).to(dtype)
    a, b = torch.randn(4, COLS, generator = gen), torch.randn(ROWS, 4, generator = gen)
    return w, a, b * share * float(w.float().norm() / (b @ a).norm())


def _kept(got, before, delta):
    return float(((got.float() - before.float()) * delta).sum() / delta.square().sum())


@pytest.mark.parametrize("dtype, share", [(torch.bfloat16, 0.001), (torch.float16, 0.0001)])
def test_a_small_change_survives_and_repeats(dtype, share):
    w, a, b = _parts(share, dtype)
    delta = b @ a
    merged = w.float() + delta
    assert _kept(merged.to(dtype), w, delta) < 0.7
    got = round_merged(merged, w, dtype, "x")
    assert got.dtype == dtype and abs(_kept(got, w, delta) - 1) < 0.05
    assert torch.equal(got, round_merged(merged, w, dtype, "x"))
    assert not torch.equal(got, round_merged(merged, w, dtype, "y"))
    # never further than the next value
    step = (merged.to(dtype).float() - merged).abs().max()
    assert (got.float() - merged).abs().max() <= 4 * step


def test_a_layer_is_worked_on_in_parts(monkeypatch):
    from core.inference import lora_rounding

    monkeypatch.setattr(lora_rounding, "_PART", 7 * COLS + 3)
    w, a, b = _parts(0.001)
    got = round_merged(w.float() + b @ a, w, w.dtype, "x")
    assert abs(_kept(got, w, b @ a) - 1) < 0.05


def test_a_large_or_absent_change_is_rounded_to_the_nearest():
    w, a, b = _parts(0.03)
    merged = w.float() + b @ a
    assert torch.equal(round_merged(merged, w, w.dtype, "x"), merged.to(w.dtype))
    assert torch.equal(round_merged(w.float(), w, w.dtype, "x"), w)
    assert round_merged(merged, w, torch.float32, "x") is merged


def _video(monkeypatch, w, a, b):
    model = torch.nn.Module()
    model.q = torch.nn.Linear(COLS, ROWS, bias = False)
    model.q.weight = torch.nn.Parameter(w.clone(), requires_grad = False)
    monkeypatch.setattr(video_lora, "read_deltas", lambda *_a, **_k: {"q": [(a, b, 1.0)]})
    assert video_lora.bake_into_module_(model, [("x", 1.0)]) == 1
    return model.q.weight


def _fold(
    monkeypatch,
    w,
    a,
    b,
    before = 0,
):
    model = torch.nn.ModuleDict(
        {f"b{i}": torch.nn.Linear(COLS, ROWS, bias = False) for i in range(before)}
        | {"q": torch.nn.Linear(COLS, ROWS, bias = False)}
    )
    for layer in model.values():
        layer.weight = torch.nn.Parameter(w.clone(), requires_grad = False)
    monkeypatch.setattr(
        fold, "_plan", lambda _d: [(layer, ["x"], layer.weight) for layer in model.values()]
    )
    weight = model["q"].weight
    monkeypatch.setattr(fold, "_delta_fp32", lambda *_a: b @ a)
    monkeypatch.setattr(fold, "_host_backup_fits", lambda *_a: True)
    pipe = types.SimpleNamespace()
    assert fold.fuse(pipe, [model])
    got = weight.detach().clone()
    assert fold.unfuse(pipe) and torch.equal(weight, w)
    return got


def _own_file(_monkeypatch, w, a, b):
    module = types.SimpleNamespace(weight = torch.nn.Parameter(w.clone(), requires_grad = False))
    quant_merge._requant_(module, "dense", 0, w.float() + b @ a, seed = 3, name = "q")
    return module.weight


@pytest.mark.parametrize("merge", [_video, _fold, _own_file])
def test_every_merge_keeps_a_small_lora(monkeypatch, merge):
    w, a, b = _parts(0.001)
    assert abs(_kept(merge(monkeypatch, w, a, b), w, b @ a) - 1) < 0.05


def test_a_folded_layer_does_not_depend_on_the_layers_before_it(monkeypatch):
    w, a, b = _parts(0.001)
    assert torch.equal(_fold(monkeypatch, w, a, b), _fold(monkeypatch, w, a, b, before = 2))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_odd_values_and_shapes(dtype):
    top, tiny = torch.finfo(dtype).max, torch.finfo(dtype).smallest_normal / 16
    before = torch.tensor(
        [top, -top, float("inf"), -float("inf"), 0.0, -0.0, 1.0, -1.0], dtype = dtype
    )
    before = before.repeat(64, 1)
    merged = before.float()
    merged[:, 4:6] += torch.tensor([tiny / 3, -tiny / 3])
    merged[:, 6:] *= 1 - 1e-5
    got = round_merged(merged, before, dtype, "x")
    assert torch.equal(got[:, :4], before[:, :4])
    assert torch.isfinite(got[:, 4:]).all() and (got[:, 4] >= 0).all() and (got[:, 5] <= 0).all()
    assert (got[:, 6] <= 1).all() and (got[:, 7] >= -1).all()
    assert (got[:, 6:].abs() > 0.99).all()
    merged[0, 6] = float("nan")
    got = round_merged(merged, before, dtype, "x")
    assert got.isnan().sum() == 1 and got[0, 6].isnan()
    for shape in ((), (0,), (0, 4), (4, 0), (1,)):
        t = torch.full(shape, 0.1)
        assert round_merged(t, t.to(dtype), dtype, "x").shape == t.shape
