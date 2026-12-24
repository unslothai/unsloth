# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Unset speed on an int8 load of a card without bfloat16 (T4, RTX 20) resolves `eager`, not `off` (no GPU)."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_speed as speed
from core.inference import diffusion_transformer_quant as tq

Q21 = "Qwen/Qwen-Image-2.1"


@pytest.fixture
def turing(monkeypatch):
    monkeypatch.delenv(speed.FP16_CARD_AUTO_EAGER_ENV, raising = False)
    monkeypatch.delenv(tq.FP16_CARD_INT8_ENV, raising = False)
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)
    monkeypatch.setattr(tq, "_capability", lambda ordinal = None: (7, 5))


def _target(dtype = torch.float16):
    return SimpleNamespace(device = "cuda", backend = "cuda", ordinal = 0, dtype = dtype)


def _resolve(
    family = "qwen-image-2.1",
    speed_mode = None,
    effective = speed.SPEED_OFF,
    engaged = "int8",
    deferred = False,
    target = None,
    base = Q21,
):
    reason = tq.turing_int8_auto_eager_reason(target or _target(), family, base, engaged)
    return speed.unset_speed_on_fp16_card(speed_mode, effective, deferred = deferred, reason = reason)


@pytest.mark.parametrize("base", [Q21, "unsloth/Qwen-Image-2.1", "/models/Qwen-Image-2.1/"])
def test_the_measured_int8_model_runs_eager(turing, base):
    assert _resolve(base = base) == speed.SPEED_EAGER


@pytest.mark.parametrize("base", [None, "Qwen/Qwen-Image-2.1-Turbo", "someone/finetune"])
def test_other_models_of_the_family_keep_off(turing, base):
    assert _resolve(base = base) == speed.SPEED_OFF


@pytest.mark.parametrize("asked", ["off", "eager", "default", "max"])
def test_an_explicit_speed_is_never_changed(turing, asked):
    effective = speed.normalize_speed_mode(asked)
    assert _resolve(speed_mode = asked, effective = effective) == effective


@pytest.mark.parametrize("engaged", [None, "fp8"])
def test_only_int8_loads(turing, engaged):
    assert _resolve(engaged = engaged) == speed.SPEED_OFF


@pytest.mark.parametrize("family", ["z-image", "flux.2-klein", "flux.3-klein", "krea-2"])
def test_a_model_that_does_not_gain_or_is_not_measured_keeps_off(turing, family):
    assert _resolve(family) == speed.SPEED_OFF


def test_a_compile_already_decided_is_kept(turing):
    assert _resolve(effective = speed.SPEED_DEFAULT) == speed.SPEED_DEFAULT
    assert _resolve(deferred = True) == speed.SPEED_OFF


@pytest.mark.parametrize(
    "cap, dtype", [((7, 0), torch.float16), ((8, 6), torch.float16), ((7, 5), torch.bfloat16)]
)
def test_other_cards_keep_off(turing, monkeypatch, cap, dtype):
    monkeypatch.setattr(tq, "_capability", lambda ordinal = None: cap)
    assert _resolve(target = _target(dtype)) == speed.SPEED_OFF


@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
def test_the_env_switch_keeps_off(turing, monkeypatch, value):
    monkeypatch.setenv(speed.FP16_CARD_AUTO_EAGER_ENV, value)
    assert _resolve() == speed.SPEED_OFF


def test_the_load_keeps_the_int8_attention_rule_of_an_unset_speed():
    """INT8 attention stays limited to the models measured for an unset speed (FLUX.2 klein is not one of them)."""
    src = (Path(speed.__file__).resolve().parent / "diffusion.py").read_text(encoding = "utf-8")
    tree = ast.parse(src)
    line = {
        name: [
            n.lineno
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == name
        ]
        for name in ("unset_speed_on_rocm", "unset_speed_on_fp16_card", "select_attention_backend")
    }
    assert len(line["unset_speed_on_fp16_card"]) == 1
    here = line["unset_speed_on_fp16_card"][0]
    assert (
        line["unset_speed_on_rocm"][0]
        < here
        < min(n for n in line["select_attention_backend"] if n > here)
    )
    rule = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", None) == "unset_speed_only" for t in n.targets)
    ]
    assert len(rule) == 1 and rule[0].lineno < here
    passed = [
        kw.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        for kw in n.keywords
        if kw.arg == "speed_unset_only" and n.lineno > here
    ]
    assert passed and all(getattr(v, "id", None) == "unset_speed_only" for v in passed)
