# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Partial text-encoder residency places a Qwen-VL vision tower last on every tier (CPU group offloading)."""

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers.hooks")

from core.inference import diffusion_memory as dm  # noqa: E402


def _qwen_vl_like():
    """Registers ``visual`` before ``language_model``, as Qwen3-VL does; every Linear holds 1 MiB."""

    class Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = torch.nn.Sequential(
                *[torch.nn.Linear(512, 512, bias = False) for _ in range(3)]
            )
            self.language_model = torch.nn.Sequential(
                *[torch.nn.Linear(512, 512, bias = False) for _ in range(4)]
            )

    class Outer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()

        def forward(self, x):
            return self.model.language_model(x)

    return Outer()


def _offloaded():
    from diffusers.hooks import apply_group_offloading

    te = _qwen_vl_like()
    cpu = torch.device("cpu")
    apply_group_offloading(te, onload_device = cpu, offload_device = cpu, offload_type = "leaf_level")
    return te


def _resident(te, part):
    out = []
    for g in dm._offload_groups(te):
        members = list(getattr(g, "modules", None) or ())
        if members and all(any(m is s for s in part.modules()) for m in members):
            out.append(bool(getattr(g, "_unsloth_resident", False)))
    return out


def test_registration_order_fills_the_vision_tower_first():
    te = _offloaded()
    assert dm._keep_groups_resident(te, 4, "cpu") == 4
    assert _resident(te, te.model.visual) == [True] * 3
    assert _resident(te, te.model.language_model) == [True, False, False, False]


def test_vision_last_keeps_the_text_layers_resident(monkeypatch):
    monkeypatch.delenv(dm.TE_VISION_LAST_ENV, raising = False)
    te = _offloaded()
    last = dm._vision_group_test(te)
    assert last is not None
    assert dm._keep_groups_resident(te, 4, "cpu", last = last) == 4
    assert _resident(te, te.model.language_model) == [True] * 4
    assert _resident(te, te.model.visual) == [False] * 3
    # a later call without ``last`` (a restore after a release) keeps the same order
    assert te._unsloth_resident_last is last
    restore = dm.release_resident_groups(
        types.SimpleNamespace(components = {"text_encoder": te}), 1 << 10
    )
    assert restore is not None
    assert not any(_resident(te, te.model.language_model))
    restore()
    assert _resident(te, te.model.language_model) == [True] * 4
    assert _resident(te, te.model.visual) == [False] * 3
    x = torch.randn(2, 512)
    with torch.no_grad():
        assert te(x).shape == (2, 512)


def test_kill_switch_restores_registration_order(monkeypatch):
    monkeypatch.setenv(dm.TE_VISION_LAST_ENV, "0")
    te = _offloaded()
    assert dm._vision_group_test(te) is None
    dm._keep_groups_resident(te, 4, "cpu", last = dm._vision_group_test(te))
    assert _resident(te, te.model.visual) == [True] * 3


def test_group_tier_keeps_the_text_layers_resident(monkeypatch):
    monkeypatch.delenv("UNSLOTH_DIFFUSION_TE_VISION_LAST", raising = False)
    te = _qwen_vl_like()
    dit = torch.nn.Sequential(torch.nn.Linear(8, 8))
    pipe = types.SimpleNamespace(
        transformer = dit,
        text_encoder = te,
        components = {"transformer": dit, "text_encoder": te},
    )
    assert dm._apply_group_offload(
        pipe,
        "cpu",
        None,
        stream_text_encoders = True,
        stream_transformer = False,
        resident_text_encoder_mib = 4,
    )
    assert _resident(te, te.model.language_model) == [True] * 4
    assert _resident(te, te.model.visual) == [False] * 3
