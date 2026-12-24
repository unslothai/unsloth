# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LoRA precision choices Core decides per GPU (lora_base_precision 'fp8_lora', gguf_int8_base 'on') follow Core's
own verdict: a child process asks Core (unsloth.precision.fp8_lora_available / int8_lora_available when this Core
ships them, else the checks Core runs at load time), /api/system reports it with Core's reason, and /start refuses
an explicit pick Core would refuse only after loading the model (fp8_lora) or silently ignore (the GGUF int8 base)."""

from __future__ import annotations

import inspect
import types

import pytest
from fastapi import HTTPException

import routes.training as rt
from core.training import low_precision as lp
from models.training import TrainingStartRequest
from routes.training import _validate_gguf_int8_base, _validate_low_precision_platform
from utils.hardware import hardware as hw

GGUF = {"gguf_file": "/models/Qwen3-0.6B-Q4_K_M.gguf"}
FP8_REFUSAL = "Unsloth: fp8_lora_tensorwise is refused on rocm: ROCm fp8 (fnuz) GEMMs are not wired for the frozen base."
INT8_REFUSAL = "needs an NVIDIA GPU (got cuda:0)"


def _request(**kwargs) -> TrainingStartRequest:
    kwargs.setdefault("training_type", "LoRA/QLoRA")
    return TrainingStartRequest(model_name = "unsloth/Qwen3-0.6B", format_type = "alpaca", **kwargs)


def _refuse_fp8():
    raise ValueError(FP8_REFUSAL)


def _never(*_):
    raise AssertionError("the legacy check must not run when Core ships the helper")


def test_core_helpers_win_when_present():
    precision = types.SimpleNamespace(
        fp8_lora_available = lambda device = None: (True, None),
        int8_lora_available = lambda device = None: (False, "int8 GEMMs at or below bf16 on gfx1151"),
    )
    assert lp.core_lora_precision_verdicts(precision, _never, _never) == {
        "fp8_lora": {"supported": True, "reason": None},
        "gguf_int8_base": {"supported": False, "reason": "int8 GEMMs at or below bf16 on gfx1151"},
    }


def test_legacy_checks_answer_on_an_older_core():
    precision = types.SimpleNamespace()
    assert lp.core_lora_precision_verdicts(precision, _refuse_fp8, lambda: INT8_REFUSAL) == {
        "fp8_lora": {"supported": False, "reason": FP8_REFUSAL},
        "gguf_int8_base": {"supported": False, "reason": INT8_REFUSAL},
    }
    assert lp.core_lora_precision_verdicts(
        precision, lambda: "fp8_lora_tensorwise", lambda: None
    ) == {
        "fp8_lora": {"supported": True, "reason": None},
        "gguf_int8_base": {"supported": True, "reason": None},
    }


def test_probe_output_parsing():
    line = (
        lp._PROBE_MARKER
        + '{"fp8_lora": {"supported": false, "reason": "no"}, "x": {}, "_error": "e"}'
    )
    assert lp.parse_probe_output("banner\n" + line + "\n") == {
        "fp8_lora": {"supported": False, "reason": "no"}
    }
    for unknown in (
        "",
        "no marker",
        lp._PROBE_MARKER + "{not json",
        lp._PROBE_MARKER + '{"_error": "boom"}',
    ):
        assert lp.parse_probe_output(unknown) == {}


def test_probe_runs_core_in_a_child_process(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return types.SimpleNamespace(
            stdout = lp._PROBE_MARKER + '{"gguf_int8_base": {"supported": true}}\n'
        )

    import subprocess

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert lp._run_probe() == {"gguf_int8_base": {"supported": True, "reason": None}}
    assert "_probe_main" in calls[0][-1]


def _verdict(monkeypatch, **support):
    monkeypatch.setattr(lp, "lora_precision_support", lambda start = True: support or None)


def test_fp8_lora_refused_at_start_with_cores_reason(monkeypatch):
    monkeypatch.setattr(hw, "DEVICE", hw.DeviceType.CUDA)
    monkeypatch.setattr(hw, "IS_ROCM", True)
    _verdict(monkeypatch, fp8_lora = {"supported": False, "reason": FP8_REFUSAL})
    with pytest.raises(HTTPException) as err:
        _validate_low_precision_platform(_request(lora_base_precision = "fp8_lora"), {})
    assert err.value.status_code == 400
    assert "fp8_lora" in err.value.detail and "fnuz" in err.value.detail
    for precision in ("fp8", "fp8_block", "default"):
        _validate_low_precision_platform(_request(lora_base_precision = precision), {})


def test_fp8_lora_allowed_where_core_runs_it_or_has_not_answered(monkeypatch):
    monkeypatch.setattr(hw, "DEVICE", hw.DeviceType.CUDA)
    monkeypatch.setattr(hw, "IS_ROCM", True)
    _verdict(monkeypatch, fp8_lora = {"supported": True, "reason": None})
    _validate_low_precision_platform(_request(lora_base_precision = "fp8_lora"), {})
    _verdict(monkeypatch)  # still probing: left to Core's own load-time check
    _validate_low_precision_platform(_request(lora_base_precision = "fp8_lora"), {})


def test_explicit_gguf_int8_on_refused_where_core_refuses(monkeypatch):
    monkeypatch.setattr(hw, "DEVICE", hw.DeviceType.CUDA)
    _verdict(monkeypatch, gguf_int8_base = {"supported": False, "reason": INT8_REFUSAL})
    with pytest.raises(HTTPException) as err:
        _validate_gguf_int8_base(_request(gguf_int8_base = "on"), GGUF)
    assert err.value.status_code == 400
    assert INT8_REFUSAL in err.value.detail and "'auto' or 'off'" in err.value.detail
    for choice in ("auto", "off"):
        _validate_gguf_int8_base(_request(gguf_int8_base = choice), GGUF)
    # Not a GGUF run: the worker never reads the field.
    _validate_gguf_int8_base(_request(gguf_int8_base = "on"), {})


def test_explicit_gguf_int8_on_allowed_where_core_runs_it(monkeypatch):
    monkeypatch.setattr(hw, "DEVICE", hw.DeviceType.CUDA)
    _verdict(monkeypatch, gguf_int8_base = {"supported": True, "reason": None})
    _validate_gguf_int8_base(_request(gguf_int8_base = "on"), GGUF)


@pytest.mark.parametrize("device", ["XPU", "CPU", "MLX"])
def test_explicit_gguf_int8_on_refused_without_a_cuda_device(monkeypatch, device):
    monkeypatch.setattr(hw, "DEVICE", getattr(hw.DeviceType, device))
    _verdict(monkeypatch)
    with pytest.raises(HTTPException):
        _validate_gguf_int8_base(_request(gguf_int8_base = "on"), GGUF)


def test_start_route_runs_both_checks():
    source = inspect.getsource(rt)
    assert (
        "_validate_low_precision_platform(request, training_kwargs)\n"
        "    _validate_gguf_int8_base(request, training_kwargs)"
    ) in source


def test_no_core_verdict_read_off_cuda(monkeypatch):
    monkeypatch.setattr(hw, "DEVICE", hw.DeviceType.XPU)

    def _no_probe(start = True):
        raise AssertionError("no probe off CUDA / ROCm")

    monkeypatch.setattr(lp, "lora_precision_support", _no_probe)
    _validate_low_precision_platform(_request(lora_base_precision = "fp8_lora"), {})


def test_refused_only_when_every_gpu_refuses():
    no = {"supported": False, "reason": "sm80 lacks fp8"}
    yes = {"supported": True, "reason": None}
    assert lp.merge_gpu_verdicts([{"fp8_lora": no}, {"fp8_lora": yes}]) == {"fp8_lora": yes}
    assert lp.merge_gpu_verdicts([{"fp8_lora": no}, {"fp8_lora": dict(no, reason = "other")}]) == {
        "fp8_lora": no
    }
    assert lp.merge_gpu_verdicts([]) == {}


def test_system_key_pending_vs_nothing_to_gate(monkeypatch):
    import main

    monkeypatch.setattr(hw.DETECTION_COMPLETE, "is_set", lambda: False)
    assert main._lora_precision_support() is None
    monkeypatch.setattr(hw.DETECTION_COMPLETE, "is_set", lambda: True)
    monkeypatch.setattr(hw, "DEVICE", hw.DeviceType.MLX)
    assert main._lora_precision_support() == {}
