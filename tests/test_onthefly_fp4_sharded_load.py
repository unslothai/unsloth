# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""load_in_4bit = "nvfp4" / "mxfp4" quantizes each Linear as its 16-bit weight reaches the GPU. A native FSDP2
(or tensor parallel) sharded load builds the model on meta and fills each rank's chunks, so no weight ever
reached the GPU through the hook and the run trained the 16-bit model without a word:

* auto sharded loading (native FSDP2, checkpoint larger than the GPU) now takes the whole load, which quantizes
  layer by layer;
* explicit sharded loading (UNSLOTH_FSDP2_SHARDED_LOAD=1) refuses with the alternative;
* any load that leaves pending Linears off the GPU warns that they stay 16 bit."""

import os
import sys
import types
import warnings

import pytest

torch = pytest.importorskip("torch")

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "_shared"))


def _modules():
    from unsloth_models_loader import load_models_module
    return load_models_module("tp_native"), load_models_module("onthefly_quant")


class _Stop(Exception):
    pass


def _call(
    tpn,
    oq,
    monkeypatch,
    auto,
    fmt = "nvfp4",
    calls = None,
):
    """_from_pretrained_sharded with a recording `original`; the checkpoint is 'too large' for the GPU."""
    calls = [] if calls is None else calls

    def original(cls, name, *args, **kwargs):
        calls.append(dict(kwargs))
        raise _Stop  # past the decision: the whole load (no device_map) or the meta build

    monkeypatch.setattr(tpn, "_whole_load_exceeds_device", lambda *a, **k: True)
    monkeypatch.setattr(tpn, "_load_device", lambda *a, **k: torch.device("cpu"))
    mesh = types.SimpleNamespace(ndim = 1, size = lambda: 2, device_type = "cpu")
    state = {
        "mesh": mesh,
        "plan": None,
        "label": "native FSDP2",
        "auto": auto,
        "models": [],
        "active": False,
    }
    token = oq._ACTIVE.set({"fmt": fmt}) if fmt else None
    try:
        tpn._from_pretrained_sharded(
            original, object, "no/such-checkpoint", (), {"load_in_4bit": False}, state
        )
    finally:
        if token is not None:
            oq._ACTIVE.reset(token)
    return calls


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
def test_auto_sharded_load_takes_the_whole_load_for_onthefly_fp4(monkeypatch, fmt):
    tpn, oq = _modules()
    calls = []
    monkeypatch.setattr(tpn, "_whole_load_exceeds_device", lambda *a, **k: True)
    try:
        _call(tpn, oq, monkeypatch, auto = True, fmt = fmt, calls = calls)
    except _Stop:
        pass
    # Failing before: the meta build (device_map = "meta"), filled with 16-bit chunks.
    assert len(calls) == 1 and calls[0].get("device_map") != "meta", calls


def test_explicit_sharded_load_refuses_onthefly_fp4(monkeypatch):
    tpn, oq = _modules()
    with pytest.raises(
        ValueError, match = "cannot quantize load_in_4bit = 'nvfp4'.*UNSLOTH_FSDP2_SHARDED_LOAD"
    ):
        _call(tpn, oq, monkeypatch, auto = False)


def test_sharded_load_without_onthefly_fp4_is_unchanged(monkeypatch):
    tpn, oq = _modules()
    calls = []
    try:
        _call(tpn, oq, monkeypatch, auto = True, fmt = None, calls = calls)
    except _Stop:
        pass
    assert not calls or calls[0].get("device_map") == "meta", calls


def test_pending_linears_left_off_the_gpu_warn(monkeypatch):
    # A load that leaves the marked Linears on the CPU / meta (weights never on cuda / xpu) keeps them 16 bit:
    # it says so now. Failing before: silent.
    _, oq = _modules()
    monkeypatch.setattr(
        oq, "_routed_linear_parts", lambda: (torch.nn.Linear, lambda: None, lambda s, x: x)
    )
    monkeypatch.setattr(oq, "_skip_names", lambda: [])
    monkeypatch.setattr(oq, "_architecture_skips", lambda config: [])
    model = torch.nn.Sequential(torch.nn.Linear(64, 32), torch.nn.Linear(32, 16))
    assert len(oq._prepare(model, "nvfp4")) == 2
    with pytest.warns(UserWarning, match = r"quantized 0 of 2 Linear layers; 2 were not on a GPU"):
        assert oq._finalize(model, "nvfp4") == 0
    assert all(type(m) is torch.nn.Linear for m in model)
    # Nothing pending: no warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert oq._finalize(torch.nn.Sequential(torch.nn.Linear(64, 32)), "nvfp4") == 0


def test_auto_onthefly_fp4_whole_load_still_refuses_hf_tp_plan(monkeypatch):
    # The whole-load fallback must not forward tp_plan to transformers (FSDP2 would shard the model twice).
    tpn, oq = _modules()
    calls = []
    state = {
        "mesh": types.SimpleNamespace(ndim = 1),
        "plan": None,
        "label": "native FSDP2",
        "auto": True,
        "active": False,
        "quantize_on_load": object(),
    }
    token = oq._ACTIVE.set({"fmt": "nvfp4"})
    try:
        with pytest.raises(tpn.HFDistributedKwargsError, match = "tp_plan"):
            tpn._from_pretrained_sharded(
                lambda *a, **k: calls.append(k), object, "x", (), {"tp_plan": "auto"}, state
            )
    finally:
        oq._ACTIVE.reset(token)
    assert not calls
