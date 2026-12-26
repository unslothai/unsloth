# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_families as families  # noqa: E402
from core.inference import diffusion_multigpu as mg  # noqa: E402

JOBS = [("a", 1), ("a", 2), ("a", 3), ("a", 4)]
SERIAL = {"mode": "serial", "reason": "resident weights"}
KILLS = (
    "UNSLOTH_DIFFUSION_ZIMAGE_ROWS_SERIAL",
    "UNSLOTH_DIFFUSION_QWEN21_ROWS_SERIAL",
    "UNSLOTH_DIFFUSION_FLUX3_ROWS_SERIAL",
)


def _family(name):
    return next(f for f in families._FAMILIES if f.name == name)


class _Backend:
    def __init__(self, policy):
        self.policy = policy

    def request_batching(self):
        return self.policy


class _Pipe:
    """Weak-referenceable, like a real pipeline."""


def _tp_pipe():
    from core.inference import diffusion_tp2

    pipe = _Pipe()
    pipe.transformer = SimpleNamespace(**{diffusion_tp2.TP_ATTR: object()})
    return pipe


def _rows_alone(
    policy,
    pipe,
    name,
    guidance,
    quant = None,
):
    state = SimpleNamespace(family = _family(name), pipe = pipe, transformer_quant = quant)
    return D.DiffusionBackend._flux3_rows_alone(_Backend(policy), state, guidance)


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for k in KILLS:
        monkeypatch.delenv(k, raising = False)
    monkeypatch.setattr(D.batch_idle_race, "racing", lambda: False)
    monkeypatch.setattr(D, "_zimage_rows_nvidia", lambda pipe: True, raising = False)


@pytest.fixture
def router_pipe():
    pipe = _Pipe()
    mg._CFG_ROUTERS[pipe] = object()
    yield pipe
    mg._CFG_ROUTERS.pop(pipe, None)


@pytest.mark.parametrize("guidance", [0.0])  # Z-Image-Turbo's default is unguided.
def test_zimage_on_a_cfg_replica_renders_rows_alone_when_unguided(router_pipe, guidance):
    rows_alone = len(JOBS) > 1 and _rows_alone(SERIAL, router_pipe, "z-image", guidance)
    assert rows_alone
    chunks = D._generation_chunks(_family("z-image"), JOBS, 4, rows_alone = rows_alone)
    assert chunks == [[j] for j in JOBS]


@pytest.mark.parametrize("guidance", [1.0, 3.0, None])
def test_zimage_on_a_cfg_replica_keeps_guided_batches(router_pipe, guidance):
    assert not _rows_alone(SERIAL, router_pipe, "z-image", guidance)


def test_zimage_on_a_split_placement_keeps_the_batched_call():
    pipe = _Pipe()
    mg._PLACEMENTS[pipe] = {"primary": "cuda:0", "secondary": "cuda:1", "moved": ["text_encoder"]}
    try:
        assert not _rows_alone(SERIAL, pipe, "z-image", 0.0)
    finally:
        mg._PLACEMENTS.pop(pipe, None)


@pytest.mark.parametrize("mode", ["measured", "compiled_sizes", "any"])
def test_zimage_two_card_batched_faster_keeps_the_batched_call(router_pipe, mode):
    assert not _rows_alone({"mode": mode, "reason": "x"}, router_pipe, "z-image", 0.0)


def test_zimage_two_card_kill_switch(router_pipe, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_ZIMAGE_ROWS_SERIAL", "0")
    assert not _rows_alone(SERIAL, router_pipe, "z-image", 0.0)


def test_zimage_one_card_is_unchanged():
    assert _rows_alone(SERIAL, _Pipe(), "z-image", 0.0)
    assert _rows_alone(SERIAL, _Pipe(), "z-image", 3.0)
    assert _rows_alone(SERIAL, _Pipe(), "z-image", None)


def test_zimage_rows_never_pair(router_pipe):
    """Z-Image has no batch split: two rows in one call would run both on cuda:0."""
    state = SimpleNamespace(family = _family("z-image"), pipe = router_pipe)
    assert D.DiffusionBackend._flux3_rows_pairs(SimpleNamespace(), state, 0.0) is False


@pytest.mark.parametrize("guidance", [0.0, 1.0])  # Turbo default: no true-CFG.
def test_qwen21_tensor_parallel_renders_rows_alone(guidance):
    pipe = _tp_pipe()
    rows_alone = len(JOBS) > 1 and _rows_alone(SERIAL, pipe, "qwen-image-2.1", guidance)
    assert rows_alone
    chunks = D._generation_chunks(
        _family("qwen-image-2.1"), JOBS, 4, pipe = pipe, rows_alone = rows_alone
    )
    assert chunks == [[j] for j in JOBS]


@pytest.mark.parametrize("guidance", [4.0, None])
def test_qwen21_tensor_parallel_keeps_guided_batches(guidance):
    assert not _rows_alone(SERIAL, _tp_pipe(), "qwen-image-2.1", guidance)


@pytest.mark.parametrize("mode", ["measured", "compiled_sizes", "any"])
def test_qwen21_batched_faster_keeps_the_batched_call(mode):
    assert not _rows_alone({"mode": mode, "reason": "x"}, _tp_pipe(), "qwen-image-2.1", 1.0)


def test_qwen21_one_card_is_unchanged(router_pipe):
    assert not _rows_alone(SERIAL, _Pipe(), "qwen-image-2.1", 1.0)
    # A CFG replica is unmeasured, so keeps batching.
    assert not _rows_alone(SERIAL, router_pipe, "qwen-image-2.1", 1.0)


@pytest.mark.parametrize("mode", ["serial", "compiled_sizes"])
@pytest.mark.parametrize("guidance", [0.0, 1.0])
def test_qwen21_int8_on_one_card_renders_rows_alone(mode, guidance):
    policy = {"mode": mode, "reason": "x"}
    rows_alone = _rows_alone(policy, _Pipe(), "qwen-image-2.1", guidance, "int8")
    assert rows_alone
    chunks = D._generation_chunks(_family("qwen-image-2.1"), JOBS, 4, rows_alone = rows_alone)
    assert chunks == [[j] for j in JOBS]


@pytest.mark.parametrize("quant", [None, "fp8", "nvfp4"])
def test_qwen21_in_another_precision_keeps_the_batched_call(quant):
    assert not _rows_alone(SERIAL, _Pipe(), "qwen-image-2.1", 1.0, quant)


def test_qwen21_int8_keeps_batches_that_are_faster_guided_or_split(monkeypatch):
    def alone(
        mode = "serial",
        guidance = 1.0,
        pipe = None,
    ):
        policy = {"mode": mode, "reason": "x"}
        return _rows_alone(policy, pipe or _Pipe(), "qwen-image-2.1", guidance, "int8")

    assert alone()
    assert not alone(mode = "measured") and not alone(mode = "any")
    assert not alone(guidance = 4.0) and not alone(guidance = None)
    split = _Pipe()
    mg._PLACEMENTS[split] = {"primary": "cuda:0", "secondary": "cuda:1", "moved": ["transformer"]}
    try:
        assert not alone(pipe = split)
    finally:
        mg._PLACEMENTS.pop(split, None)
    monkeypatch.setattr(D, "_zimage_rows_nvidia", lambda pipe: False)
    assert not alone()
    monkeypatch.setattr(D, "_zimage_rows_nvidia", lambda pipe: True)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_QWEN21_ROWS_SERIAL", "0")
    assert not alone()


def test_qwen21_kill_switch_and_device_gate(monkeypatch):
    pipe = _tp_pipe()
    monkeypatch.setenv("UNSLOTH_DIFFUSION_QWEN21_ROWS_SERIAL", "0")
    assert not _rows_alone(SERIAL, pipe, "qwen-image-2.1", 1.0)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_QWEN21_ROWS_SERIAL")
    monkeypatch.setenv("UNSLOTH_DIFFUSION_ZIMAGE_ROWS_SERIAL", "0")
    assert _rows_alone(SERIAL, pipe, "qwen-image-2.1", 1.0)
    monkeypatch.setattr(D, "_zimage_rows_nvidia", lambda pipe: False)
    assert not _rows_alone(SERIAL, pipe, "qwen-image-2.1", 1.0)


def test_qwen21_rows_never_pair():
    state = SimpleNamespace(family = _family("qwen-image-2.1"), pipe = _tp_pipe())
    assert D.DiffusionBackend._flux3_rows_pairs(SimpleNamespace(), state, 1.0) is False


def test_other_families_are_untouched(router_pipe):
    for name in ("flux.2-klein", "qwen-image", "qwen-image-edit"):
        if any(f.name == name for f in families._FAMILIES):
            assert not _rows_alone(SERIAL, _tp_pipe(), name, 1.0)
            assert not _rows_alone(SERIAL, router_pipe, name, 1.0)


def test_generate_passes_guidance_to_the_rows_decision():
    import inspect
    src = inspect.getsource(D.DiffusionBackend)
    assert "rows_alone = len(jobs) > 1 and self._flux3_rows_alone(state, guidance)" in src
