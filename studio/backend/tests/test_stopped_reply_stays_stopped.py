# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A reply stopped during a long prefill stays stopped while the messages after it are served."""

import multiprocessing
import threading
from types import SimpleNamespace

import pytest

from core.inference import worker

from .test_transformers_stop_sequences import _Batch, _Tokenizer

_PIECES = [f"word{i} " for i in range(40)]
_REPLY = "".join(_PIECES)
_KINDS = ["text", "vision", "audio input"]


class _SlowPrefill:
    """generate() as transformers runs it: the stopping criteria are asked only after a token."""

    device = "cpu"
    generation_config = config = SimpleNamespace(eos_token_id = 1)

    def __init__(self):
        self.reading = threading.Event()
        self.prefilled = threading.Event()
        self.sent = []

    def generate(self, input_ids, streamer, stopping_criteria, max_new_tokens, **_kwargs):
        import torch

        sent = []
        self.sent.append(sent)
        streamer.put(input_ids)
        self.reading.set()
        assert self.prefilled.wait(60)
        ids = input_ids
        for index in range(2, 2 + min(max_new_tokens, len(_PIECES))):
            ids = torch.cat([ids, torch.tensor([[index]])], dim = 1)
            streamer.put(torch.tensor([index]))
            sent.append(index)
            if bool(torch.as_tensor(stopping_criteria(ids, None)).all()):
                break
        streamer.end()
        return ids


class _AudioProcessor:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def apply_chat_template(self, *_args, **_kwargs):
        return self.tokenizer("")


def _backend(inference, kind):
    tokenizer = _Tokenizer()
    tokenizer.pieces = dict(enumerate(_PIECES, 2))
    model = _SlowPrefill()
    backend = inference.InferenceBackend.__new__(inference.InferenceBackend)
    backend._generation_lock = threading.Lock()
    backend.active_model_name = "m"
    processor = _AudioProcessor(tokenizer) if kind == "audio input" else tokenizer
    backend.models = {"m": {"model": model, "tokenizer": tokenizer, "processor": processor}}
    backend.format_chat_prompt = lambda *a, **k: "PROMPT<think>\n"
    backend._make_text_streamer = lambda *a, **k: inference.TextIteratorStreamer(
        tokenizer, skip_prompt = True, timeout = 0.2
    )

    def respond(messages, system_prompt, max_new_tokens, cancel_event, **_kwargs):
        if kind == "text":
            return backend.generate_stream(
                "PROMPT<think>\n",
                temperature = 0.0,
                max_new_tokens = max_new_tokens,
                cancel_event = cancel_event,
            )
        return backend._generate_vision_response(
            messages,
            system_prompt,
            image = None,
            temperature = 0.0,
            top_p = 1.0,
            top_k = 0,
            min_p = 0.0,
            max_new_tokens = max_new_tokens,
            repetition_penalty = 1.0,
            cancel_event = cancel_event,
        )

    backend.generate_chat_response = respond
    return backend, model


def _serve(monkeypatch, kind, stopped, served):
    """The real command loop: the first ``stopped`` messages are stopped and given up on, and the
    prefill of the first ends only once the last message waits for the model."""
    pytest.importorskip("torch")
    inference = pytest.importorskip("core.inference.inference")
    from loggers.config import LogConfig
    from utils.hardware import hardware

    backend, model = _backend(inference, kind)
    cancel_event = multiprocessing.get_context("spawn").Event()
    threads, replies = [], {i: [] for i in range(served)}
    commands = [
        {
            "type": "generate_audio_input" if kind == "audio input" else "generate",
            "request_id": i,
            "messages": [{"role": "user", "content": "hi"}],
            "audio_data": [0.0],
            "max_new_tokens": len(_PIECES),
        }
        for i in range(served)
    ]
    real_thread = inference.generation_thread

    def _stop():
        # Not before the first prefill has begun, or that reply would not run at all.
        assert model.reading.wait(60)
        cancel_event.set()

    class _Impatient:
        """The generation thread, waited on for a moment instead of ten seconds."""

        def __init__(self, target):
            self.thread = real_thread(target)
            self.is_alive = self.thread.is_alive

        def start(self):
            threads.append(self.thread)
            self.thread.start()
            if len(threads) == served:
                model.prefilled.set()
            elif kind == "audio input":
                _stop()

        def join(self, timeout = None):
            self.thread.join(timeout = 0.2 if len(threads) <= stopped else timeout)

    def _next(timeout = None):
        if not commands:
            raise EOFError
        return commands.pop(0)

    def _reply(_queue, reply):
        if reply["type"] == "status":
            return
        replies[reply["request_id"]].append(reply)
        # As the app does: Stop reaches the worker once the reply has shown something.
        if reply["type"] == "token" and reply["request_id"] < stopped:
            _stop()

    for name, answer in {
        "is_apple_silicon": False,
        "apply_gpu_ids": None,
        "_recorded_local_base": (None, False),
        "_hub_targets_are_local": True,
        "_activate_transformers_version": None,
        "_run_security_gates": True,
        "_ensure_ssm_kernels": True,
        "_handle_load": None,
    }.items():
        monkeypatch.setattr(worker, name, lambda *a, _answer = answer, **k: _answer)
    monkeypatch.setattr(worker, "_send_response", _reply)
    monkeypatch.setattr(hardware, "detect_hardware", lambda *a, **k: None)
    monkeypatch.setattr(hardware, "DEVICE", hardware.DeviceType.CPU)
    monkeypatch.setattr(inference, "InferenceBackend", lambda *a, **k: backend)
    monkeypatch.setattr(inference, "generation_thread", _Impatient)
    monkeypatch.setattr(
        "core.inference.chat_template_helpers.messages_with_attached_image", lambda m, **k: m
    )
    monkeypatch.setattr(LogConfig, "setup_logging", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr("utils.worker_stderr.mark_log_record_continuations", lambda *a, **k: 0)
    try:
        worker.run_inference_process(
            cmd_queue = SimpleNamespace(get = _next),
            resp_queue = None,
            cancel_event = cancel_event,
            config = {"model_name": "org/m"},
        )
    finally:
        model.prefilled.set()
        for thread in threads:
            thread.join(timeout = 60)
    assert [reply[-1]["type"] for reply in replies.values()] == ["gen_done"] * served, replies
    # Released once by every thread: free now, and never released while free.
    assert backend._generation_lock.acquire(blocking = False)
    return model.sent, replies


def _text(kind, reply):
    texts = [message["text"] for message in reply if message["type"] == "token"]
    return "".join(texts) if kind == "audio input" else texts[-1]


@pytest.mark.parametrize("kind", _KINDS)
def test_a_stopped_reply_does_not_run_on_once_the_next_message_starts(monkeypatch, kind):
    sent, replies = _serve(monkeypatch, kind, stopped = 1, served = 2)

    assert [len(tokens) for tokens in sent] == [1, len(_PIECES)]
    assert _REPLY.strip() in _text(kind, replies[1])
    assert replies[1][-1]["stats"]["usage"]["completion_tokens"] == len(_PIECES)


@pytest.mark.parametrize("kind", _KINDS)
def test_a_reply_stopped_while_it_waits_for_the_model_never_runs(monkeypatch, kind):
    sent, replies = _serve(monkeypatch, kind, stopped = 2, served = 3)

    assert [len(tokens) for tokens in sent] == [1, len(_PIECES)]
    assert _REPLY.strip() in _text(kind, replies[2])


@pytest.mark.parametrize("kind", _KINDS)
def test_replies_that_are_not_stopped_are_whole(monkeypatch, kind):
    sent, replies = _serve(monkeypatch, kind, stopped = 0, served = 1)

    assert [len(tokens) for tokens in sent] == [len(_PIECES)]
    assert _REPLY.strip() in _text(kind, replies[0])
    assert replies[0][-1]["stats"]["truncated"] is True


def test_a_stop_outlives_the_shared_event_and_does_not_reach_the_next_request():
    shared = threading.Event()
    first = worker._RequestStop(shared)
    assert not first.is_set()
    shared.set()
    assert first.is_set()
    shared.clear()
    second = worker._RequestStop(shared)
    assert first.is_set() and not second.is_set()
    # What a generator does as it gives up: its own request only.
    second.set()
    assert second.is_set() and not shared.is_set()
