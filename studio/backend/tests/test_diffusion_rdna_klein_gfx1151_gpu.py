# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""gfx1151 only: Klein's int8 GEMM shapes take today's tile with no race, and the early kick runs the RDNA parity
probe once, on its own thread."""

from __future__ import annotations

import sys
import threading

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_int8_gemm as gemm
import core.inference.diffusion_native_w8a8_rdna as rdna
import core.inference.diffusion_rdna_int8_tile_race as race


def _gfx1151() -> bool:
    try:
        from core.inference.rocm_bf16 import _device_gfx_arch, is_rocm_torch
        return (
            is_rocm_torch(torch)
            and torch.cuda.is_available()
            and (_device_gfx_arch(torch, 0) == "gfx1151")
        )
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(not _gfx1151(), reason = "needs a gfx1151 ROCm card")


class _EmptyStore:
    def get(self, card, key):
        return None

    def put(self, card, key, value):
        return True


@pytest.fixture
def fresh(monkeypatch):
    # no persisted race or parity verdict: a first session
    for env in (race.TILE_RACE_ENV, rdna.RDNA_TRITON_ENV, "UNSLOTH_DIFFUSION_PROBE_PREWARM"):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setattr(race, "_store", lambda: _EmptyStore())
    monkeypatch.setattr(rdna, "_parity_store", lambda: None)
    monkeypatch.setitem(rdna._STATE, "devices", {})
    monkeypatch.setattr(gemm, "_EARLY_PREWARM", {})
    monkeypatch.setattr(gemm, "_EARLY_DONE", {})
    race.reset()
    yield
    race.reset()


def test_klein_shapes_take_todays_tile_without_a_race(fresh):
    dev = torch.device("cuda", 0)
    assert rdna.prepare(dev)
    gen = torch.Generator(device = "cpu").manual_seed(0)
    for n, k in ((3072, 3072), (18432, 3072), (3072, 9216)):
        xq = torch.randint(-127, 128, (4096, k), generator = gen, dtype = torch.int8).to(dev)
        xs = (torch.rand(4096, 1, generator = gen) * 1e-2 + 1e-4).to(dev)
        wq = torch.randint(-127, 128, (n, k), generator = gen, dtype = torch.int8).to(dev)
        ws = (torch.rand(n, generator = gen) * 1e-2 + 1e-4).to(dev)
        out = rdna._mm_launch(xq, xs, wq, ws, None, torch.bfloat16)
        with race.suspended():
            today = rdna._mm_launch(xq, xs, wq, ws, None, torch.bfloat16)
        assert torch.equal(out, today)
    rep = race.report()
    assert rep["races"] == 0
    # Windows never races, so nothing is recorded there
    want = ["preraced"] * 3 if sys.platform.startswith("linux") else []
    assert sorted(v.get("source") for v in rep["keys"].values()) == want


def test_early_kick_runs_the_parity_probe_once_on_its_own_thread(fresh, monkeypatch):
    names = []
    real = rdna._probe

    def spy(key):
        names.append(threading.current_thread().name)
        return real(key)

    monkeypatch.setattr(rdna, "_probe", spy)
    assert gemm.start_early_probe_prewarm(0, rotated = True, producer = True)
    gemm.join_early_probe_prewarm(0)
    assert names == ["unsloth-rdna-parity-early"]
    assert rdna.prepare(torch.device("cuda", 0))  # the load's call reads that verdict
    assert names == ["unsloth-rdna-parity-early"]
