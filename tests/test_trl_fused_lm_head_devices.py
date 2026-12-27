# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""TRL's utils are replaced by a fake; the patch is loaded from rl.py source."""

from __future__ import annotations

import ast
import contextlib
import functools
import os
import sys
import types
from collections import OrderedDict

import pytest
import torch
from real_accelerator import has_real_cuda  # tests/_shared, on sys.path via tests/conftest.py

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
RL_SOURCE_PATH = os.path.join(REPO_ROOT, "unsloth", "models", "rl.py")
NAMES = (
    "_spans_several_devices",
    "_first_tensor_device",
    "_router_loss_on_head_device",
    "_ApplyOnInputDevice",
    "_bf16_autocast_fused_forward",
    "_keep_bf16_autocast_on_fused_forward",
    "patch_trl_fused_lm_head_devices",
)


class _Outputs(OrderedDict):
    __getattr__ = OrderedDict.__getitem__


def _load():
    src = open(RL_SOURCE_PATH, encoding = "utf-8").read()
    ns = {
        "torch": torch,
        "contextlib": contextlib,
        "functools": functools,
        "sys": sys,
        "types": types,
    }
    for node in ast.parse(src).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in NAMES:
            exec(compile(ast.Module([node], []), RL_SOURCE_PATH, "exec"), ns)
    assert all(n in ns for n in NAMES)
    return ns


class _Model(torch.nn.Module):
    def __init__(self, device_map):
        super().__init__()
        if device_map is not None:
            self.hf_device_map = device_map

    def forward(
        self,
        input_ids = None,
        **kwargs,
    ):
        return "original"


def _fake_add_fused_lm_head(model, *args, **kwargs):
    # Like TRL, the head output lives on the head's device.
    def _fused_forward(
        self,
        *f_args,
        fused_lm_head = False,
        labels = None,
        **f_kwargs,
    ):
        if not fused_lm_head:
            return "unfused"
        rows, cols = labels.shape
        return _Outputs(
            loss = torch.zeros(()),
            log_probs = torch.zeros(rows, cols),
            entropy = None,
            label_mask = torch.ones(rows, cols, dtype = torch.bool),
        )

    model.forward = types.MethodType(_fused_forward, model)


class _Kernel:
    calls = []

    @staticmethod
    def apply(hidden, *args):
        _Kernel.calls.append(
            (hidden.device, torch.cuda.current_device() if hidden.device.type == "cuda" else None)
        )
        return hidden


@pytest.fixture
def fake_trl(monkeypatch):
    utils = types.ModuleType("trl.trainer.utils")
    utils.add_fused_lm_head = _fake_add_fused_lm_head
    utils._ChunkedLogProbFunction = _Kernel
    dpo = types.ModuleType("trl.trainer.dpo_trainer")
    dpo.add_fused_lm_head = _fake_add_fused_lm_head
    unrelated = types.ModuleType("trl.trainer.other")
    for name, module in (
        ("trl", types.ModuleType("trl")),
        ("trl.trainer", types.ModuleType("trl.trainer")),
        ("trl.trainer.utils", utils),
        ("trl.trainer.dpo_trainer", dpo),
        ("trl.trainer.other", unrelated),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["trl"].trainer = sys.modules["trl.trainer"]
    sys.modules["trl.trainer"].utils = utils
    return utils, dpo, unrelated


def test_rebinds_every_trl_module_and_is_idempotent(fake_trl):
    utils, dpo, unrelated = fake_trl
    ns = _load()
    ns["patch_trl_fused_lm_head_devices"]()
    patched = utils.add_fused_lm_head
    assert patched is not _fake_add_fused_lm_head
    assert patched._unsloth_device_patched
    assert dpo.add_fused_lm_head is patched
    assert not hasattr(unrelated, "add_fused_lm_head")
    ns["patch_trl_fused_lm_head_devices"]()
    assert utils.add_fused_lm_head is patched


@pytest.mark.parametrize("device_map", [None, {"": 0}, {"model": 0, "lm_head": 0}])
def test_single_device_model_keeps_trl_forward(fake_trl, device_map):
    utils, _, _ = fake_trl
    _load()["patch_trl_fused_lm_head_devices"]()
    model = _Model(device_map)
    utils.add_fused_lm_head(model)
    assert isinstance(model.forward, types.MethodType)
    assert model.forward.__func__.__name__ == "_fused_forward"
    assert utils._ChunkedLogProbFunction is _Kernel


def test_split_model_returns_outputs_on_input_device(fake_trl):
    utils, _, _ = fake_trl
    _load()["patch_trl_fused_lm_head_devices"]()
    model = _Model({"model.embed_tokens": 0, "model.layers.0": 1, "lm_head": 1})
    utils.add_fused_lm_head(model)
    # meta stands in for the input card; the fake head answers on the CPU.
    input_ids = torch.empty(2, 5, dtype = torch.long, device = "meta")
    labels = torch.zeros(2, 5, dtype = torch.long)
    out = model(input_ids = input_ids, labels = labels, fused_lm_head = True)
    assert out.log_probs.device.type == "meta"
    assert out.label_mask.device.type == "meta"
    assert out.loss.device.type == "meta"
    assert out.entropy is None
    assert model(input_ids = input_ids) == "unfused"
    assert utils._ChunkedLogProbFunction.function is _Kernel
    shim = utils._ChunkedLogProbFunction
    utils.add_fused_lm_head(_Model({"model": 0, "lm_head": 1}))
    assert utils._ChunkedLogProbFunction is shim


def test_kernel_shim_passes_cpu_tensors_through():
    ns = _load()
    _Kernel.calls.clear()
    hidden = torch.ones(2, 3)
    assert ns["_ApplyOnInputDevice"](_Kernel).apply(hidden, 1, 2) is hidden
    assert _Kernel.calls[-1][0].type == "cpu"


@pytest.mark.parametrize("device_type", ["cuda", "xpu"])
def test_kernel_shim_switches_to_the_hidden_device(monkeypatch, device_type):
    ns = _load()
    backend = getattr(torch, device_type)
    entered = []

    class _Device:
        def __init__(self, device):
            self.device = device

        def __enter__(self):
            entered.append(self.device)

        def __exit__(self, *exc):
            entered.append(None)

    monkeypatch.setattr(backend, "current_device", lambda: 0)
    monkeypatch.setattr(backend, "device", _Device)
    hidden = types.SimpleNamespace(device = torch.device(device_type, 1))
    kernel = types.SimpleNamespace(apply = lambda h, *a: (entered[-1] if entered else "none", a))
    assert ns["_ApplyOnInputDevice"](kernel).apply(hidden, 7) == (
        torch.device(device_type, 1),
        (7,),
    )
    assert entered == [torch.device(device_type, 1), None]
    entered.clear()
    hidden.device = torch.device(device_type, 0)
    assert ns["_ApplyOnInputDevice"](kernel).apply(hidden) == ("none", ())
    assert entered == []


@pytest.mark.skipif(
    not has_real_cuda() or torch.cuda.device_count() < 2, reason = "needs two CUDA devices"
)
def test_kernel_shim_runs_on_the_hidden_device():
    ns = _load()
    _Kernel.calls.clear()
    with torch.cuda.device(0):
        ns["_ApplyOnInputDevice"](_Kernel).apply(torch.ones(2, 3, device = "cuda:1"))
        assert torch.cuda.current_device() == 0
    assert _Kernel.calls[-1] == (torch.device("cuda", 1), 1)


def test_missing_trl_helper_is_a_no_op(monkeypatch):
    utils = types.ModuleType("trl.trainer.utils")
    monkeypatch.setitem(sys.modules, "trl", types.ModuleType("trl"))
    monkeypatch.setitem(sys.modules, "trl.trainer", types.ModuleType("trl.trainer"))
    monkeypatch.setitem(sys.modules, "trl.trainer.utils", utils)
    sys.modules["trl"].trainer = sys.modules["trl.trainer"]
    sys.modules["trl.trainer"].utils = utils
    _load()["patch_trl_fused_lm_head_devices"]()
    assert not hasattr(utils, "add_fused_lm_head")


def test_the_router_loss_joins_the_loss_on_the_device_of_the_head(fake_trl):
    mixtral = pytest.importorskip("transformers.models.mixtral.modeling_mixtral")
    utils, _, _ = fake_trl
    seen = []

    def _moe_fused_lm_head(model, *args, **kwargs):
        def _fused_forward(
            self,
            *f_args,
            fused_lm_head = False,
            labels = None,
            **f_kwargs,
        ):
            from transformers.models.mixtral.modeling_mixtral import load_balancing_loss_func

            gates = (torch.randn(labels.numel(), 4),)  # on the first router's device
            seen.append(load_balancing_loss_func(gates, 4, 2, None))
            loss = torch.zeros((), device = self.lm_head.weight.device)
            return _Outputs(loss = loss, aux_loss = seen[-1])

        model.forward = types.MethodType(_fused_forward, model)

    utils.add_fused_lm_head = _moe_fused_lm_head
    _load()["patch_trl_fused_lm_head_devices"]()
    model = _Model({"model.layers.0": 0, "lm_head": 1})
    model.lm_head = torch.nn.Linear(4, 8, device = "meta")
    model.get_output_embeddings = lambda: model.lm_head
    utils.add_fused_lm_head(model)
    router_loss = mixtral.load_balancing_loss_func
    ids = torch.zeros(2, 5, dtype = torch.long)
    model(labels = ids.to("meta"), fused_lm_head = True)
    assert seen[-1].device.type == "meta"
    assert mixtral.load_balancing_loss_func is router_loss
    model(labels = ids)  # not the fused head: transformers moves it itself
    assert seen[-1].device.type == "cpu"
