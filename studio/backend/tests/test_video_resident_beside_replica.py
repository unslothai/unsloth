# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Beside a live CFG-parallel replica the per-request residency fit keeps no denoiser group resident: resident groups
on the source card left both cards idle part of every step (Wan2.2-TI2V-5B on two 16 GB cards: 2.69 s/step streamed,
3.95 with every group resident). A disabled router, no router, or the kill switch keep the measured fit."""

from __future__ import annotations

import types

import pytest

import core.inference.diffusion_memory as dm
import core.inference.diffusion_multigpu as mg
import core.inference.video_stream_residency as vr

torch = pytest.importorskip("torch")

KEY = vr.calibration_key(
    "wan2.2-ti2v-5b", "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "group", "cuda:0", revision = "abc"
)
W, H, F = 1280, 704, 41
KILL = "UNSLOTH_VIDEO_DIT_RESIDENT_BESIDE_REPLICA"


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for name in (
        vr.VIDEO_DIT_RESIDENT_ENV,
        vr.VIDEO_DIT_RESIDENT_BLOCKS_ENV,
        vr.VIDEO_DIT_RESIDENT_MEASURED_ENV,
        vr.VIDEO_DIT_RESIDENT_WARM_ONLY_ENV,
        vr.VIDEO_DIT_DECODE_LEND_ENV,
        KILL,
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(vr, "_PEAKS", {})
    monkeypatch.setattr(vr, "_WARM", set())
    monkeypatch.setattr(vr, "_PRE_DECODE", {})


class _Card:
    """The measured second render: 2689 MiB (9 groups) or nothing held, room 10656 MiB on a 16 GB card."""

    def __init__(
        self,
        monkeypatch,
        *,
        held = 0,
        room = 10656,
        router = None,
    ):
        self.calls: list = []
        self.held = held
        monkeypatch.setattr(
            torch.cuda, "mem_get_info", lambda device = None: (10201 << 20, 16380 << 20)
        )
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: 1 << 30)
        monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device = None: None)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        monkeypatch.setattr(dm, "cuda_reusable_cache_bytes", lambda device = None: 1102 << 20)
        monkeypatch.setattr(dm, "_user_budget_reserve_mib", lambda total: 0)
        monkeypatch.setattr(dm, "_keep_groups_resident", self._keep)
        monkeypatch.setattr(dm, "release_resident_groups", self._release)
        monkeypatch.setattr(dm, "_offload_groups", lambda module: [])
        monkeypatch.setattr(vr, "resident_mib", lambda module: self.held)
        monkeypatch.setattr(vr, "resident_bytes", lambda module: self.held << 20)
        monkeypatch.setattr(vr, "room_mib", lambda **kw: room)
        monkeypatch.setattr(vr, "_open_window", lambda module, dev: dev)
        monkeypatch.setattr(vr, "_failed_captures", lambda: 0)
        self.module = types.SimpleNamespace(_unsloth_video_calibration_key = KEY)
        if router is not None:
            self.module._unsloth_cfg_router = router
        self.pipe = types.SimpleNamespace(
            transformer = self.module, components = {"transformer": self.module}
        )

    def _keep(
        self,
        module,
        room,
        dev,
        logger = None,
        **kw,
    ):
        self.calls.append(("keep", int(room)))
        self.held = int(room)
        return self.held

    def _release(
        self,
        pipe,
        mib,
        logger = None,
        **kw,
    ):
        self.calls.append(("release", int(mib)))
        self.held = max(0, self.held - int(mib))
        return {}

    def fit(self, **kw):
        return vr.fit_for_request(
            self.pipe, device = "cuda:0", floor_mib = 3712, width = W, height = H, frames = F, **kw
        )


def _live():
    return types.SimpleNamespace(disabled_reason = None)


def test_a_live_cfg_replica_keeps_no_group_resident(monkeypatch):
    card = _Card(monkeypatch, router = _live())
    assert card.fit() == 0
    assert card.calls == []
    assert card.module._unsloth_resident_room is None
    assert card.module._unsloth_video_lend is None


def test_groups_kept_resident_earlier_stream_again_beside_a_live_replica(monkeypatch):
    card = _Card(monkeypatch, held = 2689, router = _live())
    assert card.fit() == 0
    assert card.calls == [("release", 2689)]


def test_a_replica_registered_only_on_the_pipe_counts(monkeypatch):
    card = _Card(monkeypatch)
    monkeypatch.setattr(mg, "_CFG_ROUTERS", types.SimpleNamespace(get = lambda pipe: _live()))
    assert card.fit() == 0
    assert card.calls == []


def test_a_disabled_replica_keeps_the_resident_fit(monkeypatch):
    card = _Card(monkeypatch, router = types.SimpleNamespace(disabled_reason = "replica unavailable"))
    assert card.fit() == 10656
    assert card.calls == [("keep", 10656)]


def test_no_router_keeps_the_resident_fit(monkeypatch):
    card = _Card(monkeypatch)
    assert card.fit() == 10656
    assert card.calls == [("keep", 10656)]


def test_the_kill_switch_keeps_groups_resident_beside_a_live_replica(monkeypatch):
    monkeypatch.setenv(KILL, "1")
    card = _Card(monkeypatch, router = _live())
    assert card.fit() == 10656
    assert card.calls == [("keep", 10656)]


def _lend(monkeypatch, lend_mib):
    monkeypatch.setattr(vr, "decode_lend_enabled", lambda: True)
    monkeypatch.setattr(vr, "pre_decode_extra_mib", lambda module, work: 3200)
    monkeypatch.setattr(vr, "lend_room_mib", lambda **kw: lend_mib)


def test_no_decode_lend_beside_a_live_replica(monkeypatch):
    _lend(monkeypatch, 20000)
    card = _Card(monkeypatch, router = _live())
    assert card.fit() == 0
    assert card.module._unsloth_video_lend is None
    assert card.module._unsloth_video_decode_room is None


def test_the_decode_lend_still_applies_without_a_replica(monkeypatch):
    _lend(monkeypatch, 20000)
    card = _Card(monkeypatch)
    assert card.fit() == 10656
    assert card.module._unsloth_video_lend == (20000, 3200)
    assert card.module._unsloth_video_decode_room == 10656


def test_an_unguided_request_keeps_the_resident_fit_beside_an_idle_replica(monkeypatch):
    card = _Card(monkeypatch, router = _live())
    assert card.fit(paired = False) == 10656
    assert card.calls == [("keep", 10656)]


def test_the_call_site_passes_whether_the_request_uses_the_replica():
    import ast
    from pathlib import Path

    src = (Path(vr.__file__).with_name("video.py")).read_text(encoding = "utf-8")
    calls = [
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "fit_for_request"
    ]
    assert calls and all(any(k.arg == "paired" for k in c.keywords) for c in calls)
    paired = ast.unparse(next(k.value for k in calls[0].keywords if k.arg == "paired"))
    assert "_request_uses_cfg" in paired and "batch_rows" in paired
