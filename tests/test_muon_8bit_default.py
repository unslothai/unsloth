# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import types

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
    "kind, expected",
    [("cuda", True), ("xpu", True), ("cpu", False), ("mps", False), ("meta", False)],
)
def test_8bit_default_follows_the_kernel_devices(kind, expected):
    weight = types.SimpleNamespace(device = torch.device(kind), is_cuda = kind == "cuda")
    assert M._on_gpu(weight) is expected


@pytest.mark.parametrize(
    "case",
    [
        "optim_args_false",
        "env_off",
        "env_off_word",
        "peft",
        "world_2",
        "below_floor",
        "fsdp",
        "split_devices",
        "accelerate_fsdp",
        "accelerate_deepspeed",
        "deepspeed",
        "embeddings_only_large",
    ],
)
def test_default_stays_off(tmp_path, gpu, monkeypatch, case):
    model = _big_model()
    extra = {}
    if case == "optim_args_false":
        extra["optim_args"] = "momentum_8bit=false"
    elif case == "env_off":
        monkeypatch.setenv("UNSLOTH_MUON_8BIT_DEFAULT", "0")
    elif case == "env_off_word":
        monkeypatch.setenv("UNSLOTH_MUON_8BIT_DEFAULT", "off")
    elif case == "embeddings_only_large":
        model = _Tiny()
        model.embed_tokens = torch.nn.Embedding(4096, 512)
    elif case == "peft":
        model.peft_config = {"default": object()}
    elif case == "below_floor":
        model = _Tiny()
    elif case == "split_devices":
        model.proj.weight = torch.nn.Parameter(torch.empty(1024, 1024, device = "meta"))
    args = _args(tmp_path, **extra)
    if case == "fsdp":
        args.fsdp = ["full_shard"]
    if case == "deepspeed":
        args.deepspeed = {
            "zero_optimization": {"stage": 2}
        }  # set after: TrainingArguments would load it
    if case == "world_2":
        monkeypatch.setenv("WORLD_SIZE", "2")  # after the args: TrainingArguments would rendezvous
    if case == "accelerate_fsdp":
        monkeypatch.setenv("ACCELERATE_USE_FSDP", "true")
    if case == "accelerate_deepspeed":
        monkeypatch.setenv("ACCELERATE_USE_DEEPSPEED", "true")
    _, kwargs = M.get_muon_cls_and_kwargs(args, model)
    assert kwargs.get("momentum_8bit", False) is False


def test_explicit_true_still_wins_on_cpu(tmp_path, monkeypatch):
    monkeypatch.delenv("UNSLOTH_MUON_8BIT_DEFAULT", raising = False)
    _, kwargs = M.get_muon_cls_and_kwargs(_args(tmp_path, optim_args = "momentum_8bit=true"), _Tiny())
    assert kwargs["momentum_8bit"] is True


def test_state_pricing_follows_the_default(tmp_path, gpu, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "_muon8_default_state_size", os.path.join(_OPT, "state_size.py")
    )
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    muon = S._sibling("muon")
    # by-path sibling is a separate module object (cached in sys.modules); the gpu fixture misses it.
    monkeypatch.setattr(muon, "_on_gpu", lambda p: True)
    model = _big_model()
    p = model.proj.weight
    by_args = S.state_bytes_fn("muon", model, args = _args(tmp_path))
    assert by_args(p) == p.numel() + 4 * (p.numel() // 256)
    off = S.state_bytes_fn("muon", model, args = _args(tmp_path, optim_args = "momentum_8bit=false"))
    assert off(p) == p.numel() * 4
    kwargs_only = S.state_bytes_fn("muon", model, options = {"adamw_param_ids": set()})
    assert kwargs_only(p) == p.numel() * 4


def test_fused_weights_keep_float32_momentum(tmp_path, gpu, monkeypatch):
    model = _big_model()
    monkeypatch.setattr(
        M, "fused_blocks_for", lambda m: {id(m.proj.weight): (0, [slice(0, 512), slice(512, 1024)])}
    )
    _, kwargs = M.get_muon_cls_and_kwargs(_args(tmp_path), model)
    assert kwargs.get("momentum_8bit", False) is False
    monkeypatch.setenv("UNSLOTH_MUON_SPLIT_FUSED", "0")
    assert M.default_momentum_8bit(_args(tmp_path), model) is True


def test_custom_kwargs_price_class_default(tmp_path, gpu, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "_muon8_default_state_size_custom", os.path.join(_OPT, "state_size.py")
    )
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    monkeypatch.setattr(S._sibling("muon"), "_on_gpu", lambda p: True)
    model = _big_model()
    p = model.proj.weight
    assert S.state_bytes_fn("muon", model, options = {"lr": 1e-3})(p) == p.numel() * 4
    assert S.state_bytes_fn("muon", model, options = {})(p) == p.numel() * 4
    assert S.state_bytes_fn("muon", model)(p) == p.numel() + 4 * (p.numel() // 256)


@pytest.fixture
def one_rank_group(tmp_path):
    dist = pytest.importorskip("torch.distributed")
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("gloo is not available")
    started = not dist.is_initialized()
    if started:
        dist.init_process_group(
            "gloo", init_method = f"file://{tmp_path / 'pg'}", rank = 0, world_size = 1
        )
    try:
        from torch.distributed.device_mesh import init_device_mesh
        yield init_device_mesh("cpu", (1,))
    finally:
        if started:
            dist.destroy_process_group()


def test_single_rank_dtensor_keeps_float32_momentum(tmp_path, gpu, one_rank_group):
    from torch.distributed.tensor import Shard, distribute_tensor

    model = _big_model()
    for module in (model.embed_tokens, model.proj, model.lm_head):
        module.weight = torch.nn.Parameter(
            distribute_tensor(module.weight.detach(), one_rank_group, [Shard(0)])
        )
    args = _args(tmp_path)
    assert M._distributed_world() == 1 and not args.fsdp
    cls, kwargs = M.get_muon_cls_and_kwargs(args, model)
    assert kwargs.get("momentum_8bit", False) is False
    opt = cls(list(model.parameters()), **kwargs)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opt.step()


@pytest.mark.parametrize("how", ["world_4", "sharded"])
def test_sharded_state_pricing_keeps_float32_momentum(tmp_path, gpu, monkeypatch, how):
    spec = importlib.util.spec_from_file_location(
        "_muon8_default_state_size_sharded", os.path.join(_OPT, "state_size.py")
    )
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    monkeypatch.setattr(S._sibling("muon"), "_on_gpu", lambda p: True)
    model = _big_model()
    p = model.proj.weight
    assert S.state_bytes_fn("muon", model)(p) == p.numel() + 4 * (p.numel() // 256)
    kw = {"world": 4} if how == "world_4" else {"sharded": True}
    fn = S.state_bytes_fn("muon", model, **kw)
    assert fn(p) == p.numel() * 4
    explicit = S.state_bytes_fn("muon", model, options = {"momentum_8bit": True}, **kw)
    assert explicit(p) < p.numel() * 4


@pytest.mark.parametrize(
    "shape, dtype, env, quantized",
    [
        ((1024, 1024), torch.float32, {}, True),
        ((1024, 1000), torch.float32, {}, False),
        ((1024, 1024), torch.bfloat16, {}, False),
        ((1024, 1024), torch.bfloat16, {"UNSLOTH_BF16_STOCHASTIC_ROUNDING": "0"}, True),
        ((1024, 1024), torch.float32, {"UNSLOTH_MUON_FSDP2_OWNER": "0"}, False),
        ((8, 256, 512), torch.float32, {"UNSLOTH_MUON_FSDP2_OWNER": "0"}, True),
        ((8, 256, 512), torch.bfloat16, {}, False),
    ],
)
def test_sharded_8bit_pricing_matches_eligibility(
    tmp_path, gpu, monkeypatch, shape, dtype, env, quantized
):
    spec = importlib.util.spec_from_file_location(
        "_muon8_default_state_size_eligible", os.path.join(_OPT, "state_size.py")
    )
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    monkeypatch.setattr(S._sibling("muon"), "_on_gpu", lambda p: True)
    for key in ("UNSLOTH_BF16_STOCHASTIC_ROUNDING", "UNSLOTH_MUON_FSDP2_OWNER"):
        monkeypatch.delenv(key, raising = False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    model = _Tiny()
    p = torch.nn.Parameter(torch.zeros(shape, dtype = dtype))
    for kw in ({"world": 4}, {"sharded": True}):
        cost = S.state_bytes_fn("muon", model, options = {"momentum_8bit": True}, **kw)(p)
        full = S.state_bytes_fn("muon", model, options = {"momentum_8bit": False}, **kw)(p)
        assert (cost < full) == quantized, (kw, cost, full)
