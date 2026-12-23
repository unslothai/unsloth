# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 on two cards of one model: when every split was refused and the denoiser streams on the first card, the text
encoder worker holds the second one between prompts. It takes that card last and gives it back first. CPU."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_multigpu as mg  # noqa: E402
from core.inference import diffusion_te_embed_host as eh  # noqa: E402
from core.inference import gpu_arbiter as arbiter  # noqa: E402
from core.inference import video as vid  # noqa: E402
from core.inference import video_ltx25 as v25  # noqa: E402
from core.inference import video_ltx25_te_worker as worker  # noqa: E402
from core.inference.video_families import detect_video_family  # noqa: E402

WANT = {"device": "cuda:1", "uuid": None}
OOM = torch.OutOfMemoryError("CUDA out of memory")


@dataclasses.dataclass(frozen = True)
class _Selection:
    primary: int = 0
    secondaries: tuple = (1,)


STREAMED = SimpleNamespace(offload_policy = "streaming", stream_text_encoders = True)


@pytest.fixture
def host(monkeypatch):
    state = SimpleNamespace(selection = _Selection(), peers = (1,), chosen = "offload", kept = False)
    monkeypatch.delenv(vid.LTX25_MULTI_GPU_ENV, raising = False)
    monkeypatch.delenv(vid.LTX25_TE_OWN_CARD_ENV, raising = False)
    monkeypatch.setattr(mg, "_rocm_torch", lambda: False)
    monkeypatch.setattr(mg, "current_selection", lambda: state.selection)
    monkeypatch.setattr(mg, "same_model_secondaries", lambda sel, logger = None: state.peers)
    monkeypatch.setattr(mg, "best_secondary", lambda sel, *a, **k: sel.secondaries[0])
    monkeypatch.setattr(mg, "placement_decision", lambda pipe: SimpleNamespace(chosen = state.chosen))
    monkeypatch.setattr(mg, "models_kept_loaded", lambda: state.kept)
    monkeypatch.setattr(v25, "_cuda_device_uuid", lambda device: None)
    return state


def _spare(plan = STREAMED, family = "ltx-2.5"):
    return vid._video_spare_worker_card(detect_video_family("", override = family), object(), plan)


def test_the_encoder_gets_the_second_card_when_nothing_else_uses_it(host):
    assert _spare() == 1


@pytest.mark.parametrize(
    "chosen", ["layer_split", "companion_split", "cfg_replica", "one_card", None]
)
def test_a_split_keeps_the_second_card(host, chosen):
    host.chosen = chosen
    assert _spare() is None


def test_no_second_card_for_it(host, monkeypatch):
    assert _spare(SimpleNamespace(offload_policy = "none", stream_text_encoders = False)) is None
    assert _spare(family = "ltx-2") is None
    host.peers = ()  # another card model
    assert _spare() is None
    host.peers, host.selection = (
        (1,),
        None,
    )  # one card, multi-GPU off, or Keep multiple models loaded
    assert _spare() is None
    host.selection = _Selection()
    for switch in (vid.LTX25_MULTI_GPU_ENV, vid.LTX25_TE_OWN_CARD_ENV):
        monkeypatch.setenv(switch, "0")
        assert _spare() is None
        monkeypatch.delenv(switch)


def _client(card = 1):
    client = v25.Ltx25TextEncoderClient.__new__(v25.Ltx25TextEncoderClient)
    client.own_card, client.last_encode, client.config = (
        card,
        {"own_card": True},
        {"device": "cuda:0"},
    )
    return client


def test_keep_multiple_models_turned_on_later_asks_for_the_card_back(host):
    client = _client()
    assert client.wanted_own_card() == WANT and client.on_own_card()
    host.kept = True
    assert client.wanted_own_card() is None and not client.on_own_card()
    assert _client(None).wanted_own_card() is None


def test_no_denoiser_block_leaves_for_an_encode_on_the_other_card(host):
    assert v25.lend_resident_dit_for_encode(object(), _client()) is None


def test_loading_chat_or_an_image_model_unloads_the_video_model_and_its_worker(monkeypatch):
    closed = []
    client = SimpleNamespace(close = lambda *a, **k: closed.append("worker"))
    pipe = SimpleNamespace(_unsloth_ltx25_encoder = client)
    monkeypatch.setitem(arbiter._EVICTORS, arbiter.VIDEO, lambda: v25.close_encoder(pipe))
    monkeypatch.setattr(arbiter, "_residents", {arbiter.VIDEO: None})
    monkeypatch.setattr(arbiter, "_sync_from_view", lambda: None)
    monkeypatch.setattr(arbiter, "raise_if_other_accounts_active", lambda acting: None)
    for owner in (arbiter.CHAT, arbiter.DIFFUSION):
        arbiter._residents.clear()
        arbiter._residents[arbiter.VIDEO] = None
        arbiter.acquire_for(owner)
        assert closed.pop() == "worker" and arbiter.VIDEO not in arbiter._residents
        arbiter.release(owner)


class _Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(16, 8)
        self.body = torch.nn.Linear(8, 8)

    def get_input_embeddings(self):
        return self.embed


@pytest.fixture
def cards(monkeypatch):
    """Two fake cards: a copy to one is a host copy tagged in ``on``."""
    state = SimpleNamespace(room = 14000, on = set(), current = 0, fail = None)

    def copy(tensor, device):
        if state.fail is not None:
            raise state.fail
        out = tensor.clone()
        state.on.add(id(out))
        return out

    monkeypatch.setattr(worker, "_to_device", copy)
    monkeypatch.setattr(worker, "_discrete_card", lambda device: True)
    monkeypatch.setattr(worker, "_encode_room_mib", lambda config, reserved = None: state.room)
    monkeypatch.setattr(worker, "_empty_accelerator_cache", lambda device: None)
    monkeypatch.setattr(worker, "_check_stop", lambda: None)
    monkeypatch.setattr(torch.cuda, "set_device", lambda index: setattr(state, "current", index))
    return state


def _run(
    config,
    model,
    want,
    encode = None,
):
    return worker._encode_settled(config, model, want, encode or (lambda: config["device"]))


def _config():
    return {"device": "cuda:0", "resident": False, "budget_mib": 9000}


def _home(config, model, host_data):
    return (
        config["device"] == "cuda:0"
        and config["resident"] is False
        and config["budget_mib"] == 9000
        and all(p.data.data_ptr() == q for p, q in zip(model.parameters(), host_data))
    )


@pytest.mark.skipif(not eh.enabled(), reason = "the host table is switched off")
def test_it_stays_for_the_next_prompt_and_leaves_when_no_longer_asked(cards):
    model, config = _Encoder(), _config()
    host_data = [p.data.data_ptr() for p in model.parameters()]
    assert _run(config, model, WANT) == "cuda:1" and cards.current == 1
    held = model.body.weight.data.data_ptr()
    assert held != host_data[1] and model.embed.weight.data.data_ptr() == host_data[0]
    assert worker._encode_plan(config, model) == ("cuda:1", None)
    assert _run(config, model, WANT) == "cuda:1" and model.body.weight.data.data_ptr() == held
    assert _run(config, model, None) == "cuda:0" and cards.current == 0
    assert _home(config, model, host_data)
    assert _run(config, model, WANT) == "cuda:1"  # free again


@pytest.mark.parametrize("why", ["no room", "filled up while loading"])
def test_a_card_without_the_room_is_left_alone(cards, why):
    model, config = _Encoder(), _config()
    host_data = [p.data.data_ptr() for p in model.parameters()]
    if why == "no room":
        cards.room = 1000
    else:
        cards.fail = OOM
    assert _run(config, model, WANT) == "cuda:0" and _home(config, model, host_data)
    cards.room, cards.fail = 14000, None
    assert _run(config, model, WANT) == "cuda:0"  # not tried again


def test_a_card_that_filled_up_later_is_given_back_and_the_prompt_still_encoded(cards):
    model, config = _Encoder(), _config()
    host_data = [p.data.data_ptr() for p in model.parameters()]
    _run(config, model, WANT)

    def encode():
        if config["device"] == "cuda:1":
            raise OOM
        return config["device"]

    assert _run(config, model, WANT, encode) == "cuda:0"
    assert _home(config, model, host_data) and _run(config, model, WANT) == "cuda:0"
    with pytest.raises(ValueError):
        _run(config, model, WANT, lambda: (_ for _ in ()).throw(ValueError("other")))


def test_a_stop_while_it_moves_puts_it_back(cards):
    model, config = _Encoder(), _config()
    host_data = [p.data.data_ptr() for p in model.parameters()]
    cards.fail = worker._Stopped()
    with pytest.raises(worker._Stopped):
        _run(config, model, WANT)
    assert _home(config, model, host_data)
    cards.fail = None
    assert _run(config, model, WANT) == "cuda:1"
