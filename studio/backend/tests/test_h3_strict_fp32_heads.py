# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 keeps its fp32 layers (patch projections, timestep MLP, output heads) in strict fp32: the default
speed tier does not turn TF32 on for it, while the compile stays."""

import inspect

import pytest


def _family(repo):
    from core.inference.video_families import detect_video_family
    return detect_video_family(repo)


def test_minimax_h3_declares_strict_fp32():
    assert _family("MiniMaxAI/MiniMax-H3").strict_fp32 is True


def test_other_families_keep_tf32():
    from core.inference.video_families import _FAMILIES
    others = [f for f in _FAMILIES if f.name != "minimax-h3"]
    assert others and not any(getattr(f, "strict_fp32", False) for f in others)


@pytest.mark.parametrize(
    "env, strict, expected",
    [
        (None, True, False),
        (None, False, True),
        ("", True, False),
        ("1", True, True),
        ("on", True, True),
        ("0", True, False),
        ("0", False, False),
        ("off", False, False),
    ],
)
def test_tf32_wanted(monkeypatch, env, strict, expected):
    import types

    from core.inference import diffusion_speed as ds

    if env is None:
        monkeypatch.delenv(ds.TF32_ENV, raising = False)
    else:
        monkeypatch.setenv(ds.TF32_ENV, env)
    assert ds.tf32_wanted(types.SimpleNamespace(strict_fp32 = strict)) is expected


def test_tf32_wanted_without_the_attribute_keeps_the_old_default(monkeypatch):
    from core.inference import diffusion_speed as ds

    monkeypatch.delenv(ds.TF32_ENV, raising = False)
    assert ds.tf32_wanted(object()) is True
    assert ds.tf32_wanted(None) is True


def test_speed_layer_gates_tf32_on_the_family():
    from core.inference import diffusion_speed as ds

    src = inspect.getsource(ds.apply_speed_optims)
    assert "tf32_wanted(family)" in src
    assert "tf32_enabled()" not in src


def test_planned_record_reports_the_strict_family(monkeypatch):
    from core.inference import diffusion_speed as ds
    from core.inference.diffusion_autoopt import plan

    monkeypatch.delenv(ds.TF32_ENV, raising = False)
    src = inspect.getsource(plan)
    assert "ds.tf32_wanted(family)" in src
    assert "family keeps its fp32 layers strict" in src


def _tf32_flags():
    import torch
    return torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32


@pytest.fixture
def tf32_on():
    import torch

    before = _tf32_flags()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = before


def test_render_scope_turns_inherited_tf32_off_and_restores(monkeypatch, tf32_on):
    import types

    from core.inference import diffusion_speed as ds

    monkeypatch.delenv(ds.TF32_ENV, raising = False)
    with ds.family_render_tf32_scope(types.SimpleNamespace(strict_fp32 = True), "cuda:0"):
        assert _tf32_flags() == (False, False)
    assert _tf32_flags() == (True, True)


@pytest.mark.parametrize(
    "env, strict, device",
    [(None, False, "cuda"), ("1", True, "cuda"), (None, True, "cpu"), (None, True, None)],
)
def test_render_scope_noop(monkeypatch, tf32_on, env, strict, device):
    import types

    from core.inference import diffusion_speed as ds

    if env is None:
        monkeypatch.delenv(ds.TF32_ENV, raising = False)
    else:
        monkeypatch.setenv(ds.TF32_ENV, env)
    with ds.family_render_tf32_scope(types.SimpleNamespace(strict_fp32 = strict), device):
        assert _tf32_flags() == (True, True)


def test_video_render_enters_the_tf32_scope():
    from core.inference import video
    src = inspect.getsource(video)
    assert "stack.enter_context(family_render_tf32_scope(fam, state.device))" in src
