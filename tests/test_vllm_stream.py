# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import functools
import gc
import importlib.util
import json
import re
import threading
import types
import urllib.request
import weakref
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
_MODELS = Path(__file__).resolve().parents[1] / "unsloth" / "models"


def _load(name):
    path = _MODELS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert Path(module.__file__).resolve() == path
    return module


stream_module = _load("_vllm_stream")
server_module = _load("_async_grpo_vllm")


class _Stream:
    device = 0

    def __init__(self, name):
        self.name, self.waited = name, []

    def wait_stream(self, other):
        self.waited.append(other)


@pytest.fixture
def cuda(monkeypatch):
    """torch.cuda's current stream, which is a setting of each thread."""
    current = threading.local()
    default = _Stream("default")
    monkeypatch.setattr(torch.cuda, "Stream", _Stream)
    monkeypatch.setattr(torch.cuda, "set_stream", lambda s: setattr(current, "stream", s))
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device = None: getattr(current, "stream", default)
    )
    return types.SimpleNamespace(default = default, now = torch.cuda.current_stream)


class _Runner:
    @functools.cached_property
    def main_stream(self):
        return torch.cuda.current_stream(0)


class _Engine:
    """In-process vLLM: a request loses its token when its step is not on the engine's stream."""

    def __init__(self, cuda, main_stream):
        self.cuda, self.requests, self.seen = cuda, {}, []
        self.runner = _Runner() if main_stream is not None else types.SimpleNamespace()
        worker = types.SimpleNamespace(worker = types.SimpleNamespace(model_runner = self.runner))
        core = types.SimpleNamespace(model_executor = types.SimpleNamespace(driver_worker = worker))
        self.engine_core = types.SimpleNamespace(engine_core = core)
        config = types.SimpleNamespace(max_model_len = 64, dtype = "bfloat16", max_logprobs = 0)
        self.vllm_config = types.SimpleNamespace(
            model_config = config,
            lora_config = types.SimpleNamespace(max_lora_rank = 8),
            scheduler_config = types.SimpleNamespace(max_num_seqs = 8),
            cache_config = types.SimpleNamespace(kv_cache_size_tokens = 64),
        )

    def is_sleeping(self):
        return False

    def add_request(
        self,
        request_id,
        prompt,
        params,
        lora_request = None,
    ):
        self.requests[request_id] = prompt["prompt_token_ids"]

    def add_lora(self, lora):
        self.seen.append(self.cuda.now())

    def step(self):
        self.seen.append(self.cuda.now())
        main_stream = getattr(self.runner, "main_stream", None)
        outputs = []
        for request_id in list(self.requests):
            prompt = self.requests.pop(request_id)
            tokens = [prompt[-1] + 1] if self.cuda.now() is main_stream else []
            completion = types.SimpleNamespace(
                token_ids = tokens, logprobs = None, finish_reason = "length"
            )
            outputs.append(
                types.SimpleNamespace(request_id = request_id, finished = True, outputs = [completion])
            )
        return outputs


def _llm(cuda, main_stream):
    if main_stream is not None:
        torch.cuda.set_stream(main_stream)  # vLLM does it in the thread that builds the engine
    llm = types.SimpleNamespace(llm_engine = _Engine(cuda, main_stream))
    llm.get_default_sampling_params = lambda: types.SimpleNamespace(temperature = 1.0)
    return llm


def _in_a_new_thread(function):
    out = []

    def run():
        try:
            out.append(function())
        except BaseException as error:
            out.append(error)

    thread = threading.Thread(target = run)
    thread.start()
    thread.join(20)
    assert out and not isinstance(out[0], BaseException), out
    return out[0]


def test_a_new_thread_steps_on_the_stream_of_the_engine(cuda):
    main = _Stream("vllm")
    engine = stream_module.keep_vllm_on_its_stream(_llm(cuda, main)).llm_engine
    engine.step()
    assert engine.seen == [main] and main.waited == []

    def trainer():
        engine.add_lora(None)
        engine.add_request("a", {"prompt_token_ids": [4]}, None)
        return engine.step()[0].outputs[0].token_ids

    for _ in range(3):
        engine.seen.clear(), main.waited.clear()
        assert _in_a_new_thread(trainer) == [5]
        assert engine.seen == [main, main]
        # Work the thread had queued before, such as an optimizer step, comes first; and only once.
        assert main.waited == [cuda.default]


def test_the_first_step_of_all_may_come_from_a_new_thread(cuda):
    main = _Stream("vllm")
    engine = stream_module.keep_vllm_on_its_stream(_llm(cuda, main)).llm_engine

    def generate():
        engine.add_request("a", {"prompt_token_ids": [4]}, None)
        return engine.step()[0].outputs[0].token_ids

    assert _in_a_new_thread(generate) == [5]
    assert generate() == [5]  # the thread that built the engine
    assert engine.seen == [main, main]


def test_a_dropped_engine_is_freed_without_gc(cuda):
    # vLLM calls gc.freeze() while it builds the engine, so gc would never see a cycle through it.
    llm = stream_module.keep_vllm_on_its_stream(_llm(cuda, _Stream("vllm")))
    llm.llm_engine.step()
    engine = weakref.ref(llm.llm_engine)
    gc.disable()
    try:
        del llm
        assert engine() is None
    finally:
        gc.enable()


def test_the_async_grpo_server_steps_on_the_stream_of_the_engine(cuda):
    main = _Stream("vllm")
    llm = stream_module.keep_vllm_on_its_stream(_llm(cuda, main))
    model = types.SimpleNamespace(
        vllm_engine = llm, config = types.SimpleNamespace(_name_or_path = "org/tiny")
    )
    model.load_lora = lambda path, lora_request_id = None: types.SimpleNamespace(
        lora_int_id = lora_request_id
    )

    def post(server, path, payload):
        request = urllib.request.Request(
            server.url + path,
            data = json.dumps(payload).encode(),
            headers = {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout = 10) as response:
            return json.loads(response.read())

    for _ in range(2):  # each trainer starts a server, and a thread, of its own
        llm.llm_engine.seen.clear()
        server = server_module.UnslothAsyncVLLMServer(
            model, sampling_params = lambda **kwargs: types.SimpleNamespace(**kwargs)
        )
        try:
            post(
                server,
                "/v1/load_lora_adapter",
                {"lora_name": "trl-policy-v1", "lora_path": "/tmp/a"},
            )
            reply = post(server, "/v1/completions", {"prompt": [5], "max_tokens": 1})
        finally:
            server.stop()
        assert reply["choices"][0]["token_ids"] == [6]
        assert len(llm.llm_engine.seen) >= 2 and set(llm.llm_engine.seen) == {main}


@pytest.mark.parametrize("executor", ["no stream of its own", "own processes", "async engine"])
def test_other_engines_are_left_alone(cuda, executor):
    llm = _llm(cuda, None)
    if executor == "own processes":
        del llm.llm_engine.engine_core.engine_core
    if executor == "async engine":
        llm = types.SimpleNamespace(generate = lambda: 1)
        assert stream_module.keep_vllm_on_its_stream(llm) is llm and llm.generate() == 1
        return
    engine = stream_module.keep_vllm_on_its_stream(llm).llm_engine
    assert not {"step", "add_lora"} & set(vars(engine))
    _in_a_new_thread(engine.step)
    assert engine.seen == [cuda.default] and cuda.default.waited == []


def test_wrapping_twice_changes_nothing(cuda):
    llm = _llm(cuda, _Stream("vllm"))
    step = stream_module.keep_vllm_on_its_stream(llm).llm_engine.step
    assert stream_module.keep_vllm_on_its_stream(llm).llm_engine.step is step


@pytest.mark.parametrize("name", ["llama", "vision"])
def test_every_engine_that_a_model_gets_is_wrapped(name):
    source = (_MODELS / f"{name}.py").read_text(encoding = "utf-8")
    loads = [m.end() for m in re.finditer(r"llm = load_vllm\(\*\*load_vllm_kwargs\)\n", source)]
    assert len(loads) == source.count("model.vllm_engine = llm") == 1
    assert "keep_vllm_on_its_stream(llm)" in source[loads[0] : loads[0] + 200]
