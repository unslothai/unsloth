# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 prompt encode on a short ROCm host (RX 9060 XT 16 GB, 15 GiB RAM): the 6 GiB connectors used to park on a
fresh host copy (freed again after the encode) to reach the conservative streamed need, although the room after lending
already covered the worker's streamed fit tier. They now stay on the card there; roomy hosts park as before."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from core.inference import video_ltx25 as v25  # noqa: E402

# RX 9060 XT warm render (amd_9060_bundle_dec17 h1, render 2): 4205 MiB of denoiser blocks resident, about 1015 MiB of
# room before lending and 5220 MiB after it; the worker reported a 6476 MiB conservative streamed need.
STREAM_NEED = 6476
FIT_BOUND = 4428  # the ready-time fit price: 2508 MiB plus the 1920 MiB input table it still counts
CONNECTORS = 6051
PARK_FIT_ENV = "UNSLOTH_LTX25_PARK_FIT"


def _client(fit = FIT_BOUND):
    info = {"weights_mib": 12424, "stream_need_mib": STREAM_NEED}
    if fit is not None:
        info["stream_fit_need_mib"] = fit
    return SimpleNamespace(
        config = {"device": "cuda:0", "resident": False, "budget_mib": None}, info = info
    )


@pytest.fixture
def lend(monkeypatch):
    from core.inference import diffusion_memory as dm
    from core.inference import host_pinning
    from core.inference import video_stream_residency as vr

    state = {"held": 4205, "rooms": [1015, 5220], "release_wanted": True}
    events: list = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(vr, "resident_mib", lambda module: state["held"])
    monkeypatch.setattr(host_pinning, "host_pinning_allowed", lambda device: True)
    monkeypatch.setattr(
        v25, "_parkable_components", lambda pipe, device: [("connectors", None, CONNECTORS)]
    )
    rooms = iter(())

    def room(client):
        return next(rooms)

    monkeypatch.setattr(v25, "_encode_room_mib", room)

    def release(
        pipe,
        need_mib,
        logger = None,
        denoisers_only = False,
        reason = "",
        device = None,
    ):
        events.append(("lend", need_mib))
        return lambda strict = False: events.append("blocks back")

    monkeypatch.setattr(dm, "release_resident_groups", release)

    def park(pipe, device, need):
        events.append(("park", need))
        return lambda: events.append("unpark")

    monkeypatch.setattr(v25, "_park_for_encode", park)
    monkeypatch.setattr(
        v25,
        "_park_release_wanted",
        lambda pipe, device, kept: state["release_wanted"],
        raising = False,
    )
    monkeypatch.delenv(PARK_FIT_ENV, raising = False)
    monkeypatch.delenv(v25.PARK_COMPANIONS_ENV, raising = False)

    def run(client = None):
        nonlocal rooms
        rooms = iter(list(state["rooms"]))
        events.clear()
        return v25.lend_resident_dit_for_encode(
            SimpleNamespace(transformer = object(), components = {}), client or _client()
        )

    return state, events, run


def test_short_rocm_host_keeps_the_connectors_on_the_card_when_lent_blocks_cover_the_fit_tier(lend):
    state, events, run = lend
    restore = run()
    # main: ("park", 6476 - 5220) moves 6 GiB to a fresh host copy and back for a stream that already fits
    assert events == [("lend", STREAM_NEED - 1015)]
    restore()
    assert events[-1] == "blocks back" and "unpark" not in events


def test_first_render_with_nothing_resident_needs_no_lease_at_all(lend):
    state, events, run = lend
    state["held"], state["rooms"] = 0, [6020]
    assert run() is None and events == []


def test_roomy_host_and_nvidia_park_as_before(lend):
    state, events, run = lend
    state["release_wanted"] = False
    assert run() is not None
    assert events == [("lend", STREAM_NEED - 1015), ("park", STREAM_NEED - 5220)]


def test_room_short_of_the_fit_tier_still_parks(lend):
    state, events, run = lend
    state["rooms"] = [100, FIT_BOUND - 1]
    assert run() is not None and events[-1] == ("park", STREAM_NEED - (FIT_BOUND - 1))


def test_a_worker_without_the_fit_price_parks_as_before(lend):
    state, events, run = lend
    assert run(_client(fit = None)) is not None and events[-1][0] == "park"


def test_kill_switch_and_force(lend, monkeypatch):
    state, events, run = lend
    monkeypatch.setenv(PARK_FIT_ENV, "0")
    assert run() is not None and events[-1][0] == "park"
    monkeypatch.setenv(PARK_FIT_ENV, "1")
    state["release_wanted"] = False
    run()
    assert [e for e in events if isinstance(e, tuple) and e[0] == "park"] == []


def _model(
    width = 512,
    layers = 4,
    vocab = 4096,
):
    class StackModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            language = torch.nn.Module()
            language.embed_tokens = torch.nn.Embedding(vocab, width)
            language.layers = torch.nn.ModuleList(
                torch.nn.Linear(width, width) for _ in range(layers)
            )
            language.norm = torch.nn.LayerNorm(width)
            inner = torch.nn.Module()
            inner.language_model = language
            self.model = inner

        def get_input_embeddings(self):
            return self.model.language_model.embed_tokens

    return StackModel()


def test_worker_reports_an_upper_bound_of_the_fit_tier_it_then_takes(monkeypatch):
    """The ready message's price is what the worker's own plan streams at (or less, once the table is host-held), so a
    room the server leaves unparked never sends the encode to the CPU."""
    from core.inference import diffusion_te_embed_host as embed_host
    from core.inference import video_ltx25_te_worker as worker

    def keep_on_host(model):
        emb = model.get_input_embeddings()
        emb.__dict__[embed_host.ATTR] = ["hooks"]
        return emb.weight.numel() * emb.weight.element_size()

    monkeypatch.setattr(embed_host, "keep_on_host", keep_on_host)
    monkeypatch.setattr(worker, "_discrete_card", lambda device: True)
    monkeypatch.delenv(worker.STREAM_ENCODE_ENV, raising = False)
    monkeypatch.delenv(worker.STREAM_FIT_ENV, raising = False)
    model = _model()
    config = {"device": "cuda:0", "resident": False}
    conservative = worker._stream_need_mib_or_none(config, model)
    bound = worker._stream_fit_need_mib_or_none(config, model)
    assert bound is not None and bound < conservative
    # exactly the reported room, short of the conservative need: the card streams on the fit tier
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (bound << 20, 16 << 30))
    device, stream = worker._encode_plan(config, model)
    assert device == "cuda:0" and stream is not None and config["_plan"]["stream_fit"]
    assert config["_plan"]["stream_fit_need_mib"] <= bound
    # not offered when the tier is off, the encoder is resident or the encode is not on a card
    monkeypatch.setenv(worker.STREAM_FIT_ENV, "0")
    assert worker._stream_fit_need_mib_or_none(config, model) is None
    monkeypatch.delenv(worker.STREAM_FIT_ENV)
    assert (
        worker._stream_fit_need_mib_or_none({"device": "cuda:0", "resident": True}, model) is None
    )
    assert worker._stream_fit_need_mib_or_none({"device": "cpu", "resident": False}, model) is None
