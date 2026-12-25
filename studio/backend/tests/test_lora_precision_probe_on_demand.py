# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The LoRA precision probe (a child importing torch and Unsloth) runs for training, never for chat alone."""

import asyncio
import sys
import threading
import types

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
import routes.training as rt
from auth.authentication import get_current_subject
from core.training import low_precision as lp
from models.training import TrainingStartRequest
from utils.hardware import hardware as hw

REFUSED = {
    "fp8_lora": {"supported": False, "reason": "sm80 lacks fp8"},
    "gguf_int8_base": {"supported": False, "reason": "needs int8 tensor cores"},
}


@pytest.fixture
def probe(monkeypatch):
    """A CUDA host whose probe child is a stub that answers once `release` is set."""
    state = types.SimpleNamespace(children = 0, release = threading.Event(), answer = REFUSED)

    def run():
        state.children += 1
        state.release.wait(20)
        return state.answer

    monkeypatch.setattr(lp, "_run_probe", run)
    monkeypatch.setattr(lp, "_probe_result", None)
    monkeypatch.setattr(lp, "_probe_thread", None)
    monkeypatch.setattr(hw, "DEVICE", hw.DeviceType.CUDA)
    monkeypatch.setattr(hw.DETECTION_COMPLETE, "is_set", lambda: True)
    yield state
    state.release.set()
    if lp._probe_thread is not None:
        lp._probe_thread.join(20)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setitem(main.app.dependency_overrides, get_current_subject, lambda: "alice")
    monkeypatch.setattr(main, "_get_cached_system_gpu_info", lambda *a, **k: ({}, {}))
    return TestClient(main.app)


def _support(client, query = ""):
    response = client.get(f"/api/system{query}")
    assert response.status_code == 200
    return response.json()["lora_precision_support"]


def _request(**kwargs):
    return TrainingStartRequest(
        model_name = "org/model",
        training_type = "LoRA/QLoRA",
        hf_dataset = "org/dataset",
        format_type = "auto",
        **kwargs,
    )


def test_chat_reads_never_start_the_probe(client, probe):
    for _ in range(3):
        assert _support(client, "?probe_lora_precision=false") is None
    assert _support(client, "?gpu_max_age=2&probe_lora_precision=false") is None
    assert probe.children == 0


def test_the_train_page_starts_one_probe_and_every_reader_gets_its_answer(client, probe):
    assert _support(client, "?probe_lora_precision=false") is None
    assert _support(client) is None  # two browsers, or the 5 s poll
    assert _support(client) is None
    probe.release.set()
    lp._probe_thread.join(20)
    assert _support(client) == REFUSED
    assert _support(client, "?probe_lora_precision=false") == REFUSED
    assert probe.children == 1


def test_a_client_that_sends_no_flag_still_gets_a_verdict(client, probe):
    """Older frontends and API clients: as before the flag."""
    assert _support(client) is None
    probe.release.set()
    lp._probe_thread.join(20)
    assert _support(client) == REFUSED


def _admit(request, training_kwargs):
    async def checks():
        await rt._await_core_lora_precision(request, training_kwargs)
        rt._validate_low_precision_platform(request, training_kwargs)
        rt._validate_gguf_int8_base(request, training_kwargs)

    asyncio.run(checks())


@pytest.mark.parametrize("asked_before", [False, True])
@pytest.mark.parametrize(
    "fields, kwargs, reason",
    [
        ({"lora_base_precision": "fp8_lora"}, {}, "sm80 lacks fp8"),
        ({"gguf_int8_base": "on"}, {"gguf_file": "m-Q4_K_M.gguf"}, "needs int8 tensor cores"),
    ],
)
def test_a_start_waits_for_the_verdict_and_refuses(probe, asked_before, fields, kwargs, reason):
    if asked_before:
        lp.lora_precision_support()
    timer = threading.Timer(0.3, probe.release.set)
    timer.start()
    with pytest.raises(HTTPException) as err:
        _admit(_request(**fields), kwargs)
    timer.join()
    assert err.value.status_code == 400 and reason in err.value.detail
    assert probe.children == 1


def test_a_start_without_an_explicit_pick_never_probes(probe):
    _admit(_request(), {})
    _admit(_request(lora_base_precision = "fp8"), {})
    _admit(_request(gguf_int8_base = "auto"), {"gguf_file": "m.gguf"})
    _admit(_request(gguf_int8_base = "on"), {})
    assert probe.children == 0


def test_the_wait_is_bounded_and_an_unknown_verdict_is_no_refusal(probe):
    lp.wait_for_lora_precision_support(timeout_s = 0.05)
    assert lp.lora_precision_support(start = False) is None
    probe.answer = {}
    probe.release.set()
    _admit(_request(lora_base_precision = "fp8_lora"), {})


def test_the_probe_asks_core_per_gpu_without_selecting_it(monkeypatch, capsys):
    """torch.cuda.set_device opens a CUDA context, which fails on a GPU a chat model has filled."""

    def _full(_index):
        raise RuntimeError("CUDA error: out of memory")

    cuda = types.SimpleNamespace(
        is_available = lambda: True, device_count = lambda: 2, set_device = _full
    )
    precision = types.ModuleType("unsloth.precision")
    precision.fp8_lora_available = lambda device = None: (device == 1, "sm80 lacks fp8")
    precision.int8_lora_available = lambda device = None: (False, f"no int8 on GPU {device}")
    core = types.ModuleType("unsloth")
    core.precision = precision
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda = cuda))
    monkeypatch.setitem(sys.modules, "unsloth", core)
    monkeypatch.setitem(sys.modules, "unsloth.precision", precision)
    lp._probe_main()
    assert lp.parse_probe_output(capsys.readouterr().out) == {
        "fp8_lora": {"supported": True, "reason": None},
        "gguf_int8_base": {"supported": False, "reason": "no int8 on GPU 0"},
    }


def test_the_start_route_waits_before_it_checks():
    import inspect
    source = inspect.getsource(rt._admit_training_request)
    assert source.index("await _await_core_lora_precision(") < source.index(
        "_validate_low_precision_platform("
    )
