# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os

import pytest
import torch

from tests.test_muon_8bit import M, _OPT, _Tiny

transformers = pytest.importorskip("transformers")


def _args(tmp_path, **kw):
    return M.build_training_args(
        transformers.TrainingArguments,
        output_dir = str(tmp_path),
        optim = "muon",
        report_to = "none",
        use_cpu = True,
        **kw,
    )


def _big_model():
    model = _Tiny()
    model.proj.weight.data = torch.randn(1024, 1024)
    return model


@pytest.fixture
def gpu(monkeypatch):
    monkeypatch.setattr(M, "_on_gpu", lambda p: True)
    monkeypatch.delenv("UNSLOTH_MUON_8BIT_DEFAULT", raising = False)
    monkeypatch.delenv("WORLD_SIZE", raising = False)


def test_full_finetune_on_gpu_defaults_to_8bit_momentum(tmp_path, gpu):
    model = _big_model()
    _, kwargs = M.get_muon_cls_and_kwargs(_args(tmp_path), model)
    assert kwargs["momentum_8bit"] is True


def test_cpu_weights_keep_float32_momentum(tmp_path, monkeypatch):
    monkeypatch.delenv("UNSLOTH_MUON_8BIT_DEFAULT", raising = False)
    _, kwargs = M.get_muon_cls_and_kwargs(_args(tmp_path), _big_model())
    assert "momentum_8bit" not in kwargs


@pytest.mark.parametrize(
    "case",
    ["optim_args_false", "env_off", "peft", "world_2", "below_floor", "fsdp", "split_devices"],
)
def test_default_stays_off(tmp_path, gpu, monkeypatch, case):
    model = _big_model()
    extra = {}
    if case == "optim_args_false":
        extra["optim_args"] = "momentum_8bit=false"
    elif case == "env_off":
        monkeypatch.setenv("UNSLOTH_MUON_8BIT_DEFAULT", "0")
    elif case == "peft":
        model.peft_config = {"default": object()}
    elif case == "below_floor":
        model = _Tiny()
    elif case == "split_devices":
        model.proj.weight = torch.nn.Parameter(torch.empty(1024, 1024, device = "meta"))
    args = _args(tmp_path, **extra)
    if case == "fsdp":
        args.fsdp = ["full_shard"]
    if case == "world_2":
        monkeypatch.setenv("WORLD_SIZE", "2")  # after the args: TrainingArguments would rendezvous
    _, kwargs = M.get_muon_cls_and_kwargs(args, model)
    assert kwargs.get("momentum_8bit", False) is False


def test_explicit_true_still_wins_on_cpu(tmp_path, monkeypatch):
    monkeypatch.delenv("UNSLOTH_MUON_8BIT_DEFAULT", raising = False)
    _, kwargs = M.get_muon_cls_and_kwargs(_args(tmp_path, optim_args = "momentum_8bit=true"), _Tiny())
    assert kwargs["momentum_8bit"] is True


def test_state_pricing_follows_the_default(tmp_path, gpu):
    spec = importlib.util.spec_from_file_location(
        "_muon8_default_state_size", os.path.join(_OPT, "state_size.py")
    )
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    muon = S._sibling("muon")
    # The by-path sibling is its own module object: route its device check the same way.
    muon._on_gpu = lambda p: True
    model = _big_model()
    p = model.proj.weight
    by_args = S.state_bytes_fn("muon", model, args = _args(tmp_path))
    assert by_args(p) == p.numel() + 4 * (p.numel() // 256)
    off = S.state_bytes_fn("muon", model, args = _args(tmp_path, optim_args = "momentum_8bit=false"))
    assert off(p) == p.numel() * 4
    kwargs_only = S.state_bytes_fn("muon", model, options = {"adamw_param_ids": set()})
    assert kwargs_only(p) == p.numel() * 4
