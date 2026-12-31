# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import copy
import itertools
import logging
import sys

import pytest
import torch

from core.inference import diffusion_int8_attention as I8
from core.inference import diffusion_probe_cache as pc
from core.inference import video_minimax_h3_attn as A
from .test_h3_int8_exact_start import _tiny_model

LOG = logging.getLogger("h3_race_stored")
R9700 = {"native": 133.9, "flash": 133.5, "int8": 58.3}


class _Studio:
    """start() is a new process: only the files stay."""

    def __init__(self, monkeypatch, tmp_path, arch):
        self.mp, self.halves, self.races = monkeypatch, itertools.repeat(R9700), []
        self.card = {"gpu_uuid": "GPU-0", "driver": "6.12", "torch": "2.11.0+rocm7.13"}
        monkeypatch.delenv("UNSLOTH_DIFFUSION_PROBE_CACHE", raising = False)
        for env in (A.RDNA4_VIDEO_RACE_ENV, A.GFX1151_VIDEO_RACE_ENV, I8.VBLK_ENV):
            monkeypatch.delenv(env, raising = False)
        monkeypatch.setattr(pc, "_cache_file", lambda: tmp_path / "diffusion_quant_probe.json")
        monkeypatch.setattr(pc, "fingerprint", lambda card: dict(self.card))
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(A, "is_rocm_torch", lambda _: True)
        monkeypatch.setattr(A, "_video_check_passed", lambda check, index: check["ok"])
        from core.inference import diffusion_int8_gemm as gemm

        monkeypatch.setattr(gemm, "rdna_native_rotated", lambda _: False)
        monkeypatch.setattr(I8, "_gfx_arch", lambda _: arch)
        monkeypatch.setattr(I8, "_secondary_cards", lambda *_: ())
        self.check = {"ok": True, "impl": "triton"}
        monkeypatch.setattr(I8, "verdict", lambda *a, **kw: self.check)
        monkeypatch.setattr(I8, "probe_inputs", lambda *a, **kw: (None,) * 3)
        monkeypatch.setattr(I8, "_median_ms", self._median)
        monkeypatch.setattr(
            I8, "install_int8_attention", lambda transformer, *, modules, **kw: len(modules)
        )
        monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        self.model = _tiny_model()
        blocks = self.model.transformer_blocks
        blocks.extend(copy.deepcopy(blocks[0]) for _ in range(48))
        for block in blocks:
            block.attn.heads, block.attn.head_dim = 56, 128
        self.start()

    def _median(self, arms, rounds):
        self.races.append(rounds)
        ms = next(self.halves)
        return {name: ms[name] for name in arms}

    def start(self):
        self.mp.setattr(A, "_GFX1151_VIDEO_RACES", {})
        A._VIDEO_RACE_STORE.forget()

    def load(
        self,
        backend = None,
        device = "cuda:0",
    ):
        """(INT8 modules, whether this load timed the race)"""
        model, before = copy.deepcopy(self.model), len(self.races)
        for block in model.transformer_blocks:
            block.attn.processor._attention_backend = backend
        count = A.install_gfx1151_video_auto(
            model, device, torch.bfloat16, I8.Int8Policy(), LOG, resident = False
        )
        return count, len(self.races) > before


@pytest.fixture
def studio(monkeypatch, tmp_path):
    yield _Studio(monkeypatch, tmp_path, "gfx1201")
    A._VIDEO_RACE_STORE.forget()


def test_the_second_start_reads_the_result(studio, caplog):
    with caplog.at_level("INFO", logger = LOG.name):
        assert studio.load() == (50, True)
        assert "(stored)" in caplog.text
        studio.start()
        assert studio.load() == (50, False)
    assert "video 15431 rows, stored ms=" in caplog.text


def test_a_clear_loss_is_stored_too(studio):
    studio.halves = itertools.repeat({"native": 100.0, "int8": 105.0})
    assert studio.load() == (0, True)
    studio.start()
    assert studio.load() == (0, False)


@pytest.mark.parametrize(
    "halves, count",
    [
        # The card left idle clocks mid-race; the better times count for this start only.
        ([{"native": 420.0, "int8": 390.0}, {"native": 134.0, "int8": 58.0}], 50),
        # another program took the card in the second half
        ([{"native": 134.0, "int8": 58.0}, {"native": 134.0, "int8": 140.0}], 50),
    ],
)
def test_an_unsettled_race_is_timed_again_at_the_next_start(studio, halves, count):
    studio.halves = itertools.cycle(halves)
    assert studio.load() == (count, True)
    assert studio.load() == (count, False)
    studio.start()
    assert studio.load() == (count, True)


@pytest.mark.parametrize("first, count", [(83.0, 50), (87.0, 0)])
def test_a_close_race_gives_every_start_the_same_side(studio, first, count):
    """Within 5% of the limit (0.85 x 100)."""
    studio.halves = itertools.repeat({"native": 100.0, "int8": first})
    assert studio.load() == (count, True)
    studio.halves = itertools.repeat({"native": 100.0, "int8": 170.0 - first})
    for _ in range(9):
        studio.start()
        assert studio.load() == (count, False)


def test_what_the_timing_depends_on_gets_its_own_race(studio, monkeypatch):
    assert studio.load() == (50, True)
    assert studio.load("flash") == (50, True)  # flash can also be the one to beat
    monkeypatch.setenv(I8.VBLK_ENV, "0")
    assert studio.load() == (50, True)
    monkeypatch.delenv(I8.VBLK_ENV)
    studio.start()
    assert studio.load() == (50, False) and studio.load("flash") == (50, False)
    studio.card["driver"] = "6.14"
    studio.start()
    assert studio.load() == (50, True)


def test_the_kernel_check_still_runs_before_a_stored_result_is_used(studio):
    assert studio.load() == (50, True)
    studio.start()
    studio.check["ok"] = False
    assert studio.load() == (0, False)


@pytest.mark.parametrize(
    "stored", [[], "x", {}, {"int8": 58.0}, {"int8": "x", "native": 1.0}, None]
)
def test_an_unreadable_result_is_timed_again(studio, stored):
    key = (0, False, None) + A._video_race_layout(0)
    A._VIDEO_RACE_STORE.put(0, A._video_race_slot(key, torch.bfloat16), stored)
    assert studio.load() == (50, True)


def test_the_probe_cache_switch_times_every_start(studio, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PROBE_CACHE", "0")
    for _ in range(2):
        assert studio.load() == (50, True)
        studio.start()


def test_a_race_out_of_memory_stores_nothing(studio, monkeypatch):
    def out_of_memory(arms, rounds):
        raise torch.OutOfMemoryError("probe")

    with monkeypatch.context() as full:
        full.setattr(I8, "_median_ms", out_of_memory)
        assert studio.load() == (0, False)
    studio.start()
    assert studio.load() == (50, True)


@pytest.mark.parametrize(
    "stored",
    [
        {"int8": 58.0, "native": True},
        {"int8": 58.0, "native": 10**400},
        {"int8": 58.0, "native": float("inf")},
    ],
)
def test_a_damaged_time_is_timed_again(studio, stored):
    key = (0, False, None) + A._video_race_layout(0)
    A._VIDEO_RACE_STORE.put(0, A._video_race_slot(key, torch.bfloat16), stored)
    assert studio.load() == (50, True)


def test_a_damaged_flash_time_is_timed_again(studio):
    key = (0, True, None) + A._video_race_layout(0)
    stored = {"int8": 58.0, "native": 134.0, "flash": float("nan")}
    A._VIDEO_RACE_STORE.put(0, A._video_race_slot(key, torch.bfloat16), stored)
    assert studio.load("flash") == (50, True)


@pytest.mark.parametrize(
    "env", ["TRITON_DISABLE_PDL", "HIP_LAUNCH_BLOCKING", "AMD_SERIALIZE_KERNEL"]
)
def test_a_rocm_or_triton_switch_gets_its_own_race(studio, monkeypatch, env):
    monkeypatch.delenv(env, raising = False)
    assert studio.load() == (50, True)
    monkeypatch.setenv(env, "1")
    studio.start()
    assert studio.load() == (50, True)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")  # The card is keyed by its own id.
    studio.start()
    assert studio.load() == (50, False)


@pytest.mark.parametrize("package", ["diffusers", "flash_attn"])
def test_a_changed_attention_package_gets_its_own_race(studio, monkeypatch, package):
    version = {"diffusers": "0.42.1", "flash_attn": "2.8.3"}
    monkeypatch.setattr(pc, "_version", version.get)
    assert studio.load("flash") == (50, True)
    version[package] += ".1"
    studio.start()
    assert studio.load("flash") == (50, True)


def test_a_changed_kernel_source_gets_its_own_race(studio, monkeypatch):
    assert studio.load() == (50, True)
    studio.start()
    monkeypatch.setattr(pc.Namespace, "_source_digest", lambda _: "edited")
    assert studio.load() == (50, True)


def test_two_cards_keep_separate_results(studio, monkeypatch):
    monkeypatch.setattr(pc, "fingerprint", lambda card: {**studio.card, "gpu_uuid": card})
    assert studio.load() == (50, True)
    studio.halves = itertools.repeat({"native": 100.0, "int8": 105.0})
    assert studio.load(device = "cuda:1") == (0, True)
    studio.start()
    assert studio.load() == (50, False) and studio.load(device = "cuda:1") == (0, False)


@pytest.mark.parametrize(
    "platform, rocm, arch",
    [
        ("linux", False, "gfx1201"),
        ("win32", True, "gfx1201"),
        ("linux", True, "gfx1100"),
    ],
)
def test_other_cards_never_reach_the_store(studio, monkeypatch, platform, rocm, arch):
    monkeypatch.delenv(A.GFX1151_WIN_RACE_ENV, raising = False)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(A, "is_rocm_torch", lambda _: rocm)
    monkeypatch.setattr(I8, "_gfx_arch", lambda _: arch)
    monkeypatch.setattr(I8, "verdict", lambda *a, **kw: pytest.fail("raced"))
    assert studio.load() == (0, False)
