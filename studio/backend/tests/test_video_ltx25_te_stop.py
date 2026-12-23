# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest
import torch
from torch.nn.modules import module as nn_module

from core.inference import video_ltx25 as v25
from core.inference import video_ltx25_te_worker as worker
from core.inference.video_families import VIDEO_CANCELLED_MSG

_LAYERS = 24
_LAYER_S = 0.1


class _Tokenizer:
    padding_side = "left"
    pad_token = "<pad>"

    def __call__(self, texts, max_length, **_kw):
        rows = [[ord(c) % 31 + 1 for c in text][:max_length] for text in texts]
        ids = torch.tensor([[0] * (max_length - len(r)) + r for r in rows])
        return SimpleNamespace(input_ids = ids, attention_mask = (ids > 0).long())


def _model(
    layers = 3,
    width = 8,
    layer_s = 0.0,
):
    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(width, width)
            self.register_buffer("gain", torch.full((width,), 0.75))

        def forward(self, h):
            time.sleep(layer_s)
            return torch.tanh(self.proj(h)) * self.gain

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            language = torch.nn.Module()
            language.embed_tokens = torch.nn.Embedding(32, width)
            language.layers = torch.nn.ModuleList(Layer() for _ in range(layers))
            language.norm = torch.nn.LayerNorm(width)
            self.model = torch.nn.Module()
            self.model.language_model = language
            self.dtype = torch.float32
            self.config = SimpleNamespace(model_type = "tiny", hidden_size = width)

        def get_input_embeddings(self):
            return self.model.language_model.embed_tokens

        def forward(self, input_ids, attention_mask, **_kw):
            language = self.model.language_model
            states = [language.embed_tokens(input_ids)]
            for layer in language.layers:
                states.append(layer(states[-1]) * attention_mask[..., None])
            states[-1] = language.norm(states[-1])
            return SimpleNamespace(hidden_states = tuple(states))

    return Model().eval()


def _spawned_worker(_module, _name, _env, **kwargs):
    if os.environ.get("TE_TEST_SHARING"):
        torch.multiprocessing.set_sharing_strategy(os.environ["TE_TEST_SHARING"])
    worker._activate_sidecar = lambda _venv: None
    worker._load = lambda _config: (_Tokenizer(), _model(_LAYERS, layer_s = _LAYER_S))
    worker.run_text_encoder_worker(**kwargs)


@pytest.fixture
def client(monkeypatch):
    import utils.native_path_leases as leases

    monkeypatch.setattr(leases, "run_without_native_path_secret", _spawned_worker)
    client = v25.Ltx25TextEncoderClient(
        repo = "r",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
        device = "cpu",
        dtype = "float32",
        resident = False,
        venv_dir = "",
    )
    yield client
    client.close(wait = 0) if hasattr(v25, "TE_STOP_ENV") else client.close()


def _pipe():
    return SimpleNamespace(
        _execution_device = torch.device("cpu"), transformer = SimpleNamespace(dtype = torch.float32)
    )


@pytest.mark.parametrize("lent", [True, False], ids = ["lent", "not_lent"])
def test_stop_leaves_an_idle_warm_worker_and_the_cached_prompts(client, monkeypatch, lent):
    busy_at_restore = []

    def restore():
        busy_at_restore.append(client._inflight)

    monkeypatch.setattr(
        v25, "lend_resident_dit_for_encode", lambda _pipe, _client: restore if lent else None
    )
    pipe = _pipe()
    v25.install_remote_encode_prompt(pipe, client)

    def encode(text):
        return pipe.encode_prompt(
            prompt = text, do_classifier_free_guidance = False, max_sequence_length = 8
        )

    client.cancel_event = threading.Event()
    kept = encode("kept")
    pid = client._proc.pid
    busy_at_restore.clear()

    timer = threading.Timer(3 * _LAYER_S, client.cancel_event.set)
    timer.start()
    began = time.monotonic()
    with pytest.raises(RuntimeError):
        encode("stopped")
    assert time.monotonic() - began < 0.6 * _LAYERS * _LAYER_S
    assert client._inflight is None
    assert busy_at_restore == ([None] if lent else [])
    assert client.alive() and client._proc.pid == pid

    client.cancel_event.clear()
    assert client.cached(["kept"], 8)
    assert torch.equal(encode("kept")[0], kept[0])
    after = encode("stopped")
    assert client._proc.pid == pid
    ids = _Tokenizer()(["stopped"], 8)
    with torch.inference_mode():
        want = worker._pack_hidden_states(_model(_LAYERS), ids.input_ids, ids.attention_mask)
    valid = ids.attention_mask.bool()
    assert torch.equal(after[0][valid], want[valid])


def test_stop_of_a_batch_encode_keeps_the_worker(client):
    client.start()
    client.wait_ready()
    pid = client._proc.pid
    cancel = threading.Event()
    threading.Timer(3 * _LAYER_S, cancel.set).start()
    with pytest.raises(RuntimeError):
        client.encode_rows(["a", "b"], 8, cancel = cancel)
    assert client._inflight is None and client._proc.pid == pid
    client._hold = 2
    client.encode_rows(["a", "b"], 8)
    assert client.cached(["a"], 8) and client.cached(["b"], 8) and client._proc.pid == pid


def test_the_kill_switch_sends_the_worker_nothing(client, monkeypatch):
    monkeypatch.setenv("UNSLOTH_LTX25_TE_STOP", "0")
    cancel = threading.Event()
    client.encode(["kept"], 8)
    threading.Timer(_LAYER_S, cancel.set).start()
    with pytest.raises(RuntimeError):
        client.encode(["stopped"], 8, cancel = cancel)
    assert client._inflight is not None and client.alive()


@pytest.mark.parametrize("lent", [True, False], ids = ["lent", "not_lent"])
def test_a_worker_that_does_not_see_the_stop_is_ended_only_when_it_holds_lent_memory(
    client, monkeypatch, lent
):
    monkeypatch.setattr(v25, "_TE_STOP_WAIT_S", 0.3)
    alive_at_restore = []
    monkeypatch.setattr(
        v25,
        "lend_resident_dit_for_encode",
        lambda _pipe, _client: (lambda: alive_at_restore.append(proc.is_alive())) if lent else None,
    )
    pipe = _pipe()
    v25.install_remote_encode_prompt(pipe, client)
    client.encode(["kept"], 8)
    proc = client._proc
    client._stop_upto = SimpleNamespace(value = 0)
    client.cancel_event = threading.Event()
    client.cancel_event.set()
    began = time.monotonic()
    with pytest.raises(RuntimeError):
        pipe.encode_prompt(prompt = "stopped", do_classifier_free_guidance = False)
    assert time.monotonic() - began < 2
    assert proc.is_alive() is not lent
    assert alive_at_restore == ([False] if lent else [])
    client.cancel_event.clear()
    client.encode(["next"], 8)
    assert client.cached(["next"], 8) and (client._proc is proc) is not lent


def test_a_worker_that_dies_during_the_stop_is_restarted(client):
    client.encode(["kept"], 8)
    proc = client._proc
    client._stop_upto = SimpleNamespace(value = 0)
    cancel = threading.Event()
    cancel.set()
    threading.Timer(2 * _LAYER_S, proc.kill).start()
    began = time.monotonic()
    with pytest.raises(RuntimeError, match = VIDEO_CANCELLED_MSG):
        client.encode(["stopped"], 8, cancel = cancel)
    assert time.monotonic() - began < 5 and client._inflight is None and not client.alive()
    client.encode(["next"], 8)
    assert client.alive() and client._proc is not proc and client._stop_upto.value == 0


def test_close_waits_for_a_killed_worker_to_exit(client, monkeypatch):
    calls, now = [], [0.0]
    monkeypatch.setattr(v25, "time", SimpleNamespace(monotonic = lambda: now[0]))

    class Stuck:
        def is_alive(self):
            return calls[-2:] != ["kill", "join"]

        def join(self, timeout = None):
            now[0] += timeout
            if calls[-1:] != ["join"]:
                calls.append("join")

        def terminate(self):
            calls.append("terminate")

        def kill(self):
            calls.append("kill")

    client._proc, client._cmd = Stuck(), SimpleNamespace(put = lambda _msg: None)
    client.close(wait = 0)
    assert calls == ["terminate", "join", "kill", "join"]
    assert now[0] == pytest.approx(5.05)


@pytest.mark.skipif(sys.platform == "win32", reason = "torch has one sharing strategy on Windows")
def test_close_does_not_wait_for_torchs_shared_memory_helper(client, monkeypatch):
    # The macOS default: a helper process outlives the worker and holds the pipe Process.join waits on.
    monkeypatch.setenv("TE_TEST_SHARING", "file_system")
    client.encode(["kept"], 8)
    proc = client._proc
    began = time.monotonic()
    client.close()
    assert time.monotonic() - began < 5 and not proc.is_alive()


class _StopAtCheck:
    def __init__(self, at):
        self.at, self.reads = at, 0

    @property
    def value(self):
        self.reads += 1
        return 1 if self.reads >= self.at else 0


@pytest.mark.parametrize("rows", [False, True], ids = ["one", "rows"])
def test_a_stop_at_any_check_puts_every_weight_back(monkeypatch, rows):
    import queue

    model = _model()
    parts = worker._stream_parts(model)
    monkeypatch.setattr(worker, "_activate_sidecar", lambda _venv: None)
    monkeypatch.setattr(worker, "_load", lambda _config: (_Tokenizer(), model))
    monkeypatch.setattr(worker, "_encode_plan", lambda *_a: ("cpu:0", parts))
    # Each onload copies, so a weight left on the "card" shows as a new pointer.
    monkeypatch.setattr(worker, "_to_device", lambda tensor, _device: tensor.clone())

    def pointers():
        return [t.data_ptr() for t in [*model.parameters(), *model.buffers()]]

    def run(stop_upto):
        commands, replies = queue.Queue(), queue.Queue()
        message = {"type": "encode", "id": 1, "prompts": ["ab", "cd"], "max_sequence_length": 4}
        commands.put({**message, "rows": rows})
        commands.put({"type": "shutdown"})
        config = {"device": "cpu:0", "_stop_upto": stop_upto}
        worker.run_text_encoder_worker(cmd_queue = commands, resp_queue = replies, config = config)
        assert replies.get_nowait()["type"] == "ready"
        reply = replies.get_nowait()
        if "rows" in reply:
            return reply["type"], torch.stack([embeds for embeds, _mask in reply["rows"]])
        return reply["type"], reply.get("embeds")

    home = pointers()
    kind, want = run(None)
    assert kind == "embeds"
    never = _StopAtCheck(10**9)
    kind, checked = run(never)
    assert kind == "embeds" and torch.equal(checked, want) and never.reads > 10
    for at in range(1, never.reads + 1):
        assert run(_StopAtCheck(at))[0] == "stopped"
        assert pointers() == home
        assert not nn_module._global_forward_pre_hooks
    assert torch.equal(run(None)[1], want)


def test_a_stop_during_the_host_copy_resumes_it_on_the_next_encode(monkeypatch):
    model = _model()
    monkeypatch.setattr(worker, "_host_fits", lambda *_a, **_kw: True)
    # Held, so no clone can reuse an address.
    mapped = [t.data for t in [*model.parameters(), *model.buffers()]]
    monkeypatch.setitem(worker._STOP, "upto", _StopAtCheck(4))
    monkeypatch.setitem(worker._STOP, "id", 1)
    with pytest.raises(worker._Stopped):
        worker._own_host_copy(model, server_anon_mib = 0)
    first = set(worker._owned_map(model))
    assert len(first) == 3
    worker._STOP["upto"] = None
    assert worker._own_host_copy(model, server_anon_mib = 0) is True
    assert first < set(worker._owned_map(model))
    now = [*model.parameters(), *model.buffers()]
    assert all(a.data_ptr() != b.data_ptr() and torch.equal(a, b) for a, b in zip(mapped, now))
