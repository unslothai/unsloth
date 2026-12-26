# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A stop sent while a safetensors model still reads the prompt ends the reply there."""

import asyncio
import copy
import multiprocessing
import threading
from types import SimpleNamespace

import pytest

from core.inference import worker

from ._stub_unsloth import stubbed_unsloth
from .test_sf_client_tools_passthrough import _Request, _ScriptedBackend, _install, _request

_LAYERS = 6
_REPLY = 5


@pytest.fixture
def inference():
    pytest.importorskip("torch")
    with stubbed_unsloth():
        from core.inference import inference
    return inference


@pytest.fixture(params = ["dynamic", "static"])
def model(request):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size = 97,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = _LAYERS,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        max_position_embeddings = 256,
        eos_token_id = None,
        bos_token_id = None,
        pad_token_id = 0,
    )
    model = transformers.LlamaForCausalLM(config).eval()
    model.generation_config.cache_implementation = request.param
    return model


def _kwargs(inference, prompt, *events):
    import torch
    return {
        "input_ids": torch.tensor([prompt]),
        "max_new_tokens": _REPLY,
        "do_sample": False,
        "stopping_criteria": inference.InferenceBackend._cancel_stopping_criteria(None, *events),
    }


def _hooks(model):
    return sum(len(module._forward_pre_hooks) for module in model.modules())


def _count_layers(model, on_layer = lambda count: None):
    """(prompt length, hooks left on the model) for every layer run."""
    seen = []

    def watch(module, args, output):
        seen.append((args[0].shape[1], _hooks(model)))
        on_layer(len(seen))

    for layer in model.model.layers:
        layer.mlp.register_forward_hook(watch)
    return seen


def test_a_stop_in_the_prompt_ends_it_at_the_next_layer(inference, model, monkeypatch):
    released = []
    monkeypatch.setattr(inference, "_release_decode_graphs", lambda *a: released.append(a))
    fresh, stop = copy.deepcopy(model), threading.Event()
    seen = _count_layers(model, lambda count: count == 2 and stop.set())

    out = inference._generate_supported(model, _kwargs(inference, range(1, 60), stop))

    assert out is None and len(seen) == 2 and _hooks(model) == 0
    assert released == [(model, None)]

    # The next answer, shorter and longer than the stopped prompt, is a fresh model's.
    for prompt in ([5, 6, 7], [*range(1, 60), 5, 6, 7]):
        answer = inference._generate_supported(model, _kwargs(inference, prompt, threading.Event()))
        assert answer.tolist() == fresh.generate(**_kwargs(inference, prompt)).tolist()
        assert answer.shape[1] == len(prompt) + _REPLY
    assert len(released) == 1


def test_a_reply_that_is_not_stopped_checks_once_per_layer(inference, model, monkeypatch):
    monkeypatch.setattr(
        inference, "_release_decode_graphs", lambda *a: pytest.fail("nothing was stopped")
    )
    plain = copy.deepcopy(model).generate(**_kwargs(inference, range(1, 40)))
    stop, asked = threading.Event(), []
    counted = SimpleNamespace(is_set = lambda: asked.append(1) or stop.is_set())
    seen = _count_layers(model)
    kwargs = _kwargs(inference, range(1, 40), counted)

    out = inference._generate_supported(model, kwargs)

    assert out.tolist() == plain.tolist()
    assert len(asked) == _LAYERS + _REPLY  # the prompt's layers, then one per token as before
    assert [hooks for length, hooks in seen if length > 1] == [*range(_LAYERS - 1, -1, -1)]
    assert {hooks for length, hooks in seen if length == 1} == {0}


def test_the_card_is_never_more_than_one_layer_behind(inference, monkeypatch):
    torch = pytest.importorskip("torch")
    log = []

    class _Event:
        made = 0

        def __init__(self):
            self.number = _Event.made
            _Event.made += 1

        def record(self, stream):
            log.append(("layer", self.number, stream))

        def synchronize(self):
            log.append(("wait", self.number))

    card = SimpleNamespace(Event = _Event, current_stream = lambda device: str(device))
    monkeypatch.setattr(torch, "cuda", card)
    passed = []
    for index in (0, 0, 1):
        inference._wait_for_earlier_layer(passed, torch.device("cuda", index))
    assert log == [
        ("layer", 0, "cuda:0"),
        ("layer", 1, "cuda:0"),
        ("wait", 0),
        ("layer", 2, "cuda:1"),
        ("wait", 1),
    ]
    inference._wait_for_earlier_layer(passed, torch.device("cpu"))
    inference._wait_for_earlier_layer(passed, None)
    monkeypatch.setattr(torch, "mps", SimpleNamespace(Event = _Event))  # as in PyTorch: no streams
    inference._wait_for_earlier_layer(passed, torch.device("mps"))
    assert len(log) == 5


def test_only_the_outermost_layers_are_checked(inference):
    nn = pytest.importorskip("torch").nn

    def layer():
        block = nn.Module()
        block.experts = nn.ModuleList([nn.Linear(1, 1), nn.Linear(1, 1)])
        return block

    model = nn.Module()
    model.visual = nn.Module()
    model.visual.stages = nn.ModuleList([nn.ModuleList([layer()]), nn.ModuleList([layer()])])
    model.text = nn.Module()
    model.text.layers = nn.ModuleList([layer(), layer()])
    model.text.layers[1]._compiled_call_impl = lambda: None  # a hook would recompile this one

    assert list(inference._prompt_layers(model)) == [
        model.visual.stages[0][0],
        model.visual.stages[1][0],
        model.text.layers[0],
    ]


def test_a_stop_is_known_by_name_before_the_shared_event_says_so():
    ledger = worker.StopLedger(multiprocessing.get_context("spawn"))
    shared = threading.Event()
    first, second = (worker._RequestStop(shared, ledger, name) for name in ("first", "second"))
    assert not first.is_set() and not second.is_set()

    ledger.stop("first")

    assert first.is_set() and not second.is_set() and not shared.is_set()
    assert worker._RequestStop(shared, ledger, "first").is_set()  # stopped while it waited
    ledger.stop("second")
    assert second.is_set()


@pytest.mark.parametrize("command", ["generate", "generate_audio_input", "generate_audio"])
def test_the_worker_hears_a_stop_that_only_the_ledger_holds(monkeypatch, command):
    pytest.importorskip("transformers")
    from loggers.config import LogConfig
    from utils.hardware import hardware

    ledger = worker.StopLedger(multiprocessing.get_context("spawn"))
    heard, commands = {}, [{"type": command, "request_id": name} for name in ("one", "two")]

    def handle(_backend, cmd, _queue, stop):
        before = stop.is_set()
        if cmd["request_id"] == "one":
            ledger.stop("one")
        heard[cmd["request_id"]] = (before, stop.is_set())

    def _next(timeout = None):
        if not commands:
            raise EOFError
        return commands.pop(0)

    for name, answer in {
        "is_apple_silicon": False,
        "apply_gpu_ids": None,
        "_recorded_local_base": (None, False),
        "_hub_targets_are_local": True,
        "_activate_transformers_version": None,
        "_run_security_gates": True,
        "_ensure_ssm_kernels": True,
        "_handle_load": None,
        "_send_response": None,
        "_prepare_generate_audio": True,
    }.items():
        monkeypatch.setattr(worker, name, lambda *a, _answer = answer, **k: _answer)
    for name in ("_dispatch_generate", "_handle_generate_audio", "_handle_generate_audio_input"):
        monkeypatch.setattr(worker, name, handle)
    monkeypatch.setattr(hardware, "detect_hardware", lambda *a, **k: None)
    monkeypatch.setattr(hardware, "DEVICE", hardware.DeviceType.CPU)
    with stubbed_unsloth():
        from core.inference import inference
    monkeypatch.setattr(inference, "InferenceBackend", lambda *a, **k: None)
    monkeypatch.setattr(LogConfig, "setup_logging", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr("utils.worker_stderr.mark_log_record_continuations", lambda *a, **k: 0)

    worker.run_inference_process(
        cmd_queue = SimpleNamespace(get = _next),
        resp_queue = None,
        cancel_event = threading.Event(),
        config = {"model_name": "org/m"},
        stop_ledger = ledger,
    )

    assert heard == {"one": (False, True), "two": (False, False)}


@pytest.mark.parametrize("options", [{}, {"n": 2}, {"enable_tools": True}])
def test_a_client_that_leaves_a_plain_reply_stops_it(monkeypatch, options):
    """Without stream the reply used to run to its end for nobody."""
    from routes.inference import openai_chat_completions

    left, stopped = threading.Event(), []

    class _Leaving(_Request):
        async def is_disconnected(self):
            return left.is_set()

    class _Reading(_ScriptedBackend):
        def generate_chat_response(self, *, cancel_event, **_kwargs):
            left.set()
            stopped.append(cancel_event.wait(10))
            yield from ()

        generate_chat_completion_with_tools = generate_chat_response

    backend = _Reading(None)
    _install(monkeypatch, backend)
    asyncio.run(
        openai_chat_completions(
            _request(stream = False, **options), request = _Leaving(), current_subject = "u"
        )
    )
    assert stopped and all(stopped)
