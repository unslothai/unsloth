# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import dataclasses
import queue
import threading
import time
import weakref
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
    automatic: bool = True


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
    monkeypatch.setattr(
        mg, "_smi_util_pct", lambda ordinal: state.util.pop(0) if state.util else 0.0
    )
    monkeypatch.setattr(mg, "_UTIL_SETTLE_S", 0.001)
    state.util = []
    return state


def _spare(plan = STREAMED, family = "ltx-2.5"):
    return vid._video_spare_worker_card(detect_video_family("", override = family), object(), plan)


def test_the_encoder_gets_the_second_card_when_nothing_else_uses_it(host):
    assert _spare() == 1


@pytest.mark.parametrize(
    "util, automatic, card",
    [
        ([90.0, 85.0], True, None),  # a training runs there
        ([90.0, 0.0], True, 1),  # one burst, for example the end of a chat answer
        ([None], True, 1),
        ([90.0, 90.0], False, 1),  # the user named the cards
    ],
)
def test_a_card_that_works_for_another_job_is_left_alone(host, util, automatic, card):
    host.selection, host.util = _Selection(automatic = automatic), list(util)
    assert _spare() == card


def test_several_busy_cards_are_waited_for_once(host, monkeypatch):
    waits = []
    monkeypatch.setattr(mg, "time", SimpleNamespace(sleep = waits.append))
    util = {1: 90.0, 2: 80.0, 3: 0.0, 4: None}
    monkeypatch.setattr(mg, "_smi_util_pct", util.get)
    assert mg.working_for_others((1, 2, 3, 4)) == (1, 2)
    assert waits.count(mg._UTIL_SETTLE_S) == 1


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
        {},
        {"device": "cuda:0"},
    )
    client._own_state, client.renders = SimpleNamespace(value = 1), 2
    client._proc, client.make_room = SimpleNamespace(is_alive = lambda: True), None
    return client


def test_keep_multiple_models_turned_on_later_asks_for_the_card_back(host):
    client = _client()
    assert client.wanted_own_card() == WANT and client.on_own_card()
    host.kept = True
    assert client.wanted_own_card() is None and not client.on_own_card()
    assert _client(None).wanted_own_card() is None


@pytest.mark.parametrize("what", ["the first render", "nothing moved yet", "no worker", "it died"])
def test_the_denoiser_still_makes_room_for_an_encode_beside_it(host, what):
    client = _client()
    if what == "the first render":
        client.renders = 1
    elif what == "nothing moved yet":
        client._own_state.value = 0
    elif what == "it died":
        client._proc = SimpleNamespace(is_alive = lambda: False)
    else:
        client._own_state = None
    assert client.wanted_own_card() == WANT and not client.on_own_card()


def test_no_denoiser_block_leaves_for_an_encode_on_the_other_card(host, monkeypatch):
    lent = []
    monkeypatch.setattr(v25, "_lend_for_encode", lambda pipe, client: lent.append("lent"))
    client = _client()
    v25.lend_resident_dit_for_encode(object(), client)()
    assert not lent and client.make_room is None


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
    state = SimpleNamespace(room = 14000, copies = 0, current = 0, fail = None)

    def copy(tensor, device):
        if state.fail is not None:
            raise state.fail
        state.copies += 1
        return tensor.clone()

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
    now = True,
    moved = True,
):
    if moved and want is not None:
        worker._move_while_idle(config, model, want, _Queue())
    return worker._encode_settled(config, model, want, encode or (lambda: config["device"]), now)


class _Queue:
    """A request arrives after ``left`` more tensors."""

    def __init__(self, left = 99):
        self.left = left

    def empty(self):
        self.left -= 1
        return self.left >= 0


def _config():
    return {
        "device": "cuda:0",
        "resident": False,
        "budget_mib": 9000,
        "_own_state": SimpleNamespace(value = 0),
    }


def _home(config, model, host_data):
    return (
        config["device"] == "cuda:0"
        and config["resident"] is False
        and config["budget_mib"] == 9000
        and config["_own_state"].value == 0
        and "_own_ahead" not in config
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
    assert _run(config, model, WANT) == "cuda:1"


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


class _Deep(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(torch.nn.Linear(512, 512, bias = False) for _ in range(10))


def _pointers(model):
    return [p.data.data_ptr() for p in model.parameters()]


def test_the_first_render_encodes_beside_the_denoiser_and_never_waits(cards):
    model, config = _Deep(), _config()
    host_data = _pointers(model)
    assert _run(config, model, WANT, now = False, moved = False) == "cuda:0" and cards.copies == 0
    worker._move_while_idle(config, model, WANT, _Queue(1))
    assert cards.copies == 1
    assert _run(config, model, WANT, now = False) == "cuda:0" and cards.copies == 10
    assert _pointers(model) == host_data and cards.current == 0
    assert _run(config, model, WANT) == "cuda:1" and cards.copies == 10


@pytest.mark.parametrize("there, device, copies", [(4, "cuda:0", 4), (5, "cuda:1", 10)])
def test_a_prompt_during_the_move_waits_only_for_the_smaller_half(cards, there, device, copies):
    model, config = _Deep(), _config()
    host_data = _pointers(model)
    worker._move_while_idle(config, model, WANT, _Queue(there))
    assert cards.copies == there and _pointers(model) == host_data
    assert config["_own_state"].value == (device == "cuda:1")
    assert _run(config, model, WANT, moved = False) == device and cards.copies == copies
    assert _run(config, model, WANT) == "cuda:1" and cards.copies == 10


def test_a_host_tensor_that_moved_since_is_copied_again_not_held_twice(cards, monkeypatch):
    model, config = _Deep(), _config()
    worker._move_while_idle(config, model, WANT, _Queue())
    assert config["_own_ahead"]["whole"] and cards.copies == 10
    weight, copy, alive = model.layers[3].weight, worker._to_device, []
    first = weakref.ref(config["_own_ahead"]["ready"][id(weight)][1])
    monkeypatch.setattr(
        worker, "_to_device", lambda t, d: alive.append(first() is not None) or copy(t, d)
    )
    old, weight.data = weight.data, weight.data.clone()  # an owned or page-locked host copy
    assert _run(config, model, WANT, moved = False) == "cuda:1"
    assert alive == [False] and cards.copies == 11 and old is not weight.data


def test_a_stop_while_a_prompt_waits_keeps_what_is_there(cards, monkeypatch):
    model, config = _Deep(), _config()
    host_data = _pointers(model)
    worker._move_while_idle(config, model, WANT, _Queue(7))
    left = [2]

    def stop():
        left[0] -= 1
        if left[0] < 0:
            raise worker._Stopped

    monkeypatch.setattr(worker, "_check_stop", stop)
    with pytest.raises(worker._Stopped):
        _run(config, model, WANT, moved = False)
    assert cards.copies == 9 and _pointers(model) == host_data and config["device"] == "cuda:0"
    monkeypatch.setattr(worker, "_check_stop", lambda: None)
    assert _run(config, model, WANT) == "cuda:1" and cards.copies == 10


def test_a_stopped_request_does_not_stop_the_move(cards, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(worker, "_to_device", lambda tensor, device: tensor.clone())
    monkeypatch.setattr(worker, "_discrete_card", lambda device: True)
    monkeypatch.setattr(worker, "_encode_room_mib", lambda config, reserved = None: 14000)
    monkeypatch.setitem(worker._STOP, "upto", SimpleNamespace(value = 3))
    monkeypatch.setitem(worker._STOP, "id", 3)
    model, config = _Deep(), _config()
    worker._move_while_idle(config, model, WANT, _Queue())
    assert config["_own_ahead"]["whole"]


def test_an_error_while_it_moves_leaves_the_encoder_beside_the_denoiser(cards):
    model, config = _Deep(), _config()
    host_data = _pointers(model)
    cards.fail = RuntimeError("a bad read")
    assert _run(config, model, WANT) == "cuda:0" and _home(config, model, host_data)
    cards.fail = None
    assert _run(config, model, WANT) == "cuda:0" and cards.copies == 0


def test_keep_multiple_models_turned_on_during_the_move_frees_the_card(cards):
    model, config = _Deep(), _config()
    host_data = _pointers(model)
    worker._move_while_idle(config, model, WANT, _Queue(7))
    assert _run(config, model, None) == "cuda:0" and _home(config, model, host_data)


class _Requests(list):
    """The worker's queue: ``during`` tensors of the move pass before the next request is there."""

    during = 0

    def empty(self):
        self.during -= 1
        return self.during >= 0

    def get(self):
        return self.pop(0)


@pytest.mark.parametrize("during, copies", [(0, 0), (4, 4), (99, 10)])
def test_the_worker_answers_first_then_moves_and_leaves_at_once_on_unload(
    cards, monkeypatch, during, copies
):
    model, replies, when = _Deep(), [], []
    config = SimpleNamespace(sizes = 1)
    model.config = config
    monkeypatch.setattr(worker, "_activate_sidecar", lambda path: None)
    monkeypatch.setattr(worker, "_bind_device", lambda config: None)
    monkeypatch.setattr(worker, "_load", lambda config: (None, model))
    monkeypatch.setattr(
        worker,
        "_encode_on",
        lambda tokenizer, model, config, *a, **k: (torch.ones(1), torch.ones(1), config["device"]),
    )

    def put(reply):
        replies.append(reply)
        when.append(cards.copies)

    requests = _Requests(
        [
            {"type": "encode", "id": 1, "prompts": ["a"], "own_card": WANT, "own_card_now": False},
            {"type": "shutdown"},
        ]
    )
    requests.during = during
    worker.run_text_encoder_worker(
        cmd_queue = requests, resp_queue = SimpleNamespace(put = put), config = _config()
    )
    assert [r["type"] for r in replies] == ["ready", "embeds"] and when == [0, 0]
    assert replies[1]["device"] == "cuda:0" and not requests and cards.copies == copies


def _serve(monkeypatch, config, model, encode):
    model.config = SimpleNamespace(sizes = 1)
    monkeypatch.setattr(worker, "_activate_sidecar", lambda path: None)
    monkeypatch.setattr(worker, "_bind_device", lambda config: None)
    monkeypatch.setattr(worker, "_load", lambda config: (None, model))
    monkeypatch.setattr(worker, "_encode_on", encode)
    monkeypatch.setattr(v25, "_free_card_for_encode", lambda config: None)
    client = v25.Ltx25TextEncoderClient(
        repo = "r",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
        device = "cuda:0",
        dtype = "bfloat16",
        resident = False,
        venv_dir = "",
    )
    client._cmd, client._resp = queue.Queue(), queue.Queue()
    client.own_card, client._own_state = 1, config["_own_state"]
    thread = threading.Thread(
        target = worker.run_text_encoder_worker,
        kwargs = {"cmd_queue": client._cmd, "resp_queue": client._resp, "config": config},
        daemon = True,
    )
    thread.start()
    client._proc = SimpleNamespace(is_alive = thread.is_alive)

    def stop():
        client._cmd.put({"type": "shutdown"})
        thread.join(10)

    return client, stop


@pytest.mark.parametrize("rows", [False, True])
@pytest.mark.parametrize("why", ["filled up", "never got there"])
def test_a_full_second_card_gets_room_beside_the_denoiser_before_the_prompt_is_encoded_there(
    host, cards, monkeypatch, why, rows
):
    """Without that room the encode would run on the CPU for minutes."""
    events, config, model = [], _config(), _Deep()

    def encode(tokenizer, model, config, prompts, *_a, **_k):
        events.append(config["device"])
        if config["device"] == "cuda:1":
            raise OOM
        out = [torch.ones(1, 4) for _ in prompts]
        return (out, out, config["device"]) if rows else (out[0], out[0], config["device"])

    monkeypatch.setattr(
        v25,
        "_lend_for_encode",
        lambda pipe, client: events.append("room") or (lambda: events.append("back")),
    )
    config["_own_state"].value = 1
    if why == "filled up":
        worker._move_while_idle(config, model, WANT, _Queue())
    else:
        cards.room = 1000
    client, stop = _serve(monkeypatch, config, model, encode)
    client.renders = 2
    restore = v25.lend_resident_dit_for_encode(object(), client)
    if rows:
        client.encode_rows(["a", "b"], 8)
    else:
        client.encode(["a"], 8)
    restore()
    stop()
    tried = ["cuda:1"] if why == "filled up" else []
    assert events == [*tried, "room", "cuda:0", "back"]
    assert client.last_encode["device"] == "cuda:0" and client.make_room is None


def test_a_repeated_prompt_reuses_its_connector_output_wherever_it_was_encoded(
    host, cards, monkeypatch
):
    from core.inference import diffusion_prompt_cache as pc

    from . import test_video_ltx25_connector_cache as cc

    pc.enabled() or pytest.skip("the prompt cache is switched off")
    pipe, model, config, encoded, full = cc._Pipe(), _Deep(), _config(), [], []

    def encode(tokenizer, model, config, prompts, *_a, **_k):
        encoded.append((prompts[0], config["device"]))
        if full and config["device"] == "cuda:1":
            raise OOM
        rows, mask, _, _ = cc._Pipe.encode_prompt(pipe, prompts, do_classifier_free_guidance = False)
        return rows, mask, config["device"]

    client, stop = _serve(monkeypatch, config, model, encode)
    v25.install_remote_encode_prompt(pipe, client)
    assert pc.install(pipe)

    def clip(prompt, runs):
        got = cc._render(pipe, prompt = prompt)
        assert all(cc._equal(g, cc._reference(prompt = prompt)) for g in got)
        assert pipe.connectors.calls == runs and client.make_room is None

    clip("a fox", 1)
    deadline = time.monotonic() + 10
    while not (config.get("_own_ahead") or {}).get("whole") and time.monotonic() < deadline:
        time.sleep(0.01)
    clip("a red boat", 2)
    clip("a fox", 2)
    clip("a red boat", 2)
    full.append(True)
    clip("two owls", 3)
    clip("two owls", 3)
    clip("a red boat", 3)
    stop()
    assert encoded == [
        ("a fox", "cuda:0"),
        ("a red boat", "cuda:1"),
        ("two owls", "cuda:1"),
        ("two owls", "cuda:0"),
    ]
