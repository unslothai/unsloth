# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm: an untiled video decode first streams enough of the resident denoiser to start with its margin free."""

import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_memory as M
from core.inference import video_vae_untiled as U

LTX = "ltx-2.5"
Z = torch.zeros(1, 128, 16, 22, 40)
GIB = 2**30
CARD = torch.device("cuda", 0)


class FakeVAE:
    def __init__(self, error = None):
        self.decoder = torch.nn.Conv3d(1, 1, 1).to(torch.bfloat16)
        self.use_tiling = True
        self.error = error

    def decode(
        self,
        z,
        return_dict = False,
    ):
        if self.error is not None:
            raise self.error
        return ("tiled" if self.use_tiling else "untiled",)


@pytest.fixture
def card(monkeypatch):
    """A 30 GiB card budget whose streamed denoiser left 12.5 GiB free, as LTX-2.5 bf16 on a 32 GB R9700."""
    state = types.SimpleNamespace(free = int(12.5 * GIB), resident = 17 * GIB, asked = [], repinned = 0)

    def release(
        pipe,
        need_mib,
        logger = None,
        **kw,
    ):
        if state.resident <= 0:
            return None
        got = min(state.resident, need_mib * 2**20)
        state.asked.append((need_mib, kw))
        state.free += got
        state.resident -= got

        def restore(strict = False):
            state.repinned += 1
            state.free -= got
            state.resident += got

        restore.released_mib = got >> 20
        return restore

    monkeypatch.delenv(U.ROCM_ROOM_ENV, raising = False)
    monkeypatch.setenv(U.PLAN_STORE_ENV, "0")
    monkeypatch.setattr(U, "_decode_device", lambda vae, z: CARD)
    monkeypatch.setattr(U, "_free_bytes", lambda device: state.free)
    monkeypatch.setattr(U, "_plan_key", lambda *a: "ltx-2.5 on this card")
    monkeypatch.setattr(U, "_plan_budget", lambda pipe, device: 30 * GIB)
    monkeypatch.setattr(M, "release_resident_groups", release)
    monkeypatch.setattr(M, "_release_cache_for_repin", lambda *a: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr("core.inference.rocm_bf16.is_rocm_torch", lambda torch: True)
    monkeypatch.setattr("core.inference.host_pinning.rocm_is_integrated", lambda device = None: False)
    return state


def _want():
    return int(
        U.untiled_decode_bytes(LTX, tuple(Z.shape), itemsize = 2) * U._MARGIN + U._MARGIN_BYTES
    )


def _install(vae):
    assert U.install_untiled_decode(types.SimpleNamespace(vae = vae), LTX)
    return vae


def test_the_first_decode_streams_what_its_margin_is_short_of(card):
    assert card.free < _want()
    vae = _install(FakeVAE())
    assert vae.decode(Z) == ("untiled",)
    (need_mib, kw) = card.asked[0]
    assert need_mib == ((_want() - int(12.5 * GIB)) >> 20) + 1
    assert kw["denoisers_only"] is True and kw["device"] == CARD
    assert card.repinned == 1 and card.resident == 17 * GIB
    # the next clip decodes the same way, so a seeded rerun repeats its frames
    assert vae.decode(Z) == ("untiled",)
    assert card.repinned == 2


def test_a_failing_decode_still_pins_the_groups_again(card):
    vae = _install(FakeVAE(error = ValueError("broken")))
    with pytest.raises(ValueError, match = "broken"):
        vae.decode(Z)
    assert card.repinned == 1


def test_a_failure_after_the_release_still_pins_the_groups_again(card, monkeypatch):
    def fail():
        raise RuntimeError("driver")

    monkeypatch.setattr(torch.cuda, "empty_cache", fail)
    _install(FakeVAE()).decode(Z)
    assert card.repinned == 1 and card.resident == 17 * GIB


def test_a_denoiser_too_small_to_cover_the_gap_decodes_tiled(card):
    card.resident = GIB
    assert _install(FakeVAE()).decode(Z) == ("tiled",)
    assert card.repinned == 1


def test_nothing_resident_to_stream_keeps_the_old_choice(card):
    card.resident = 0
    assert _install(FakeVAE()).decode(Z) == ("untiled",)
    assert card.repinned == 0


@pytest.mark.parametrize("why", ["enough", "switch", "nvidia", "integrated"])
def test_no_release_when_not_needed(card, monkeypatch, why):
    if why == "enough":
        card.free = _want()
    elif why == "switch":
        monkeypatch.setenv(U.ROCM_ROOM_ENV, "0")
    elif why == "integrated":
        monkeypatch.setattr(
            "core.inference.host_pinning.rocm_is_integrated", lambda device = None: True
        )
    else:
        monkeypatch.setattr("core.inference.rocm_bf16.is_rocm_torch", lambda torch: False)
    assert _install(FakeVAE()).decode(Z) == ("untiled",)
    assert card.asked == []
