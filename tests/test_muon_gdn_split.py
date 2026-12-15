# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Muon split_fused for GatedDeltaNet in_proj_qkv (Qwen3.5 / Qwen3.5-MoE / Qwen4Exp): Q, K and V are
orthogonalized as separate matrices, checked against a float64 Newton-Schulz oracle on real gradients."""

import importlib.util
import math
import os
import sys
import types

import pytest
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_OPT = os.path.join(_ROOT, "unsloth", "optimizers")


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_OPT, filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


M = _load("unsloth.optimizers.muon_gdn_under_test", "muon.py")
qwen3_5 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

LR = 2e-3
# On a GPU host the gated delta net binds fla's Triton kernels, which cannot read CPU tensors.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _model():
    torch.manual_seed(0)
    config = Qwen3_5TextConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        layer_types = ["linear_attention", "full_attention"],
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        linear_num_key_heads = 2,
        linear_key_head_dim = 16,
        linear_num_value_heads = 4,
        linear_value_head_dim = 16,
        tie_word_embeddings = False,
    )
    return qwen3_5.Qwen3_5ForCausalLM(config).float().to(DEVICE)


def _args(optim_args):
    return types.SimpleNamespace(
        learning_rate = LR,
        weight_decay = 0.0,
        adam_beta1 = 0.9,
        adam_beta2 = 0.999,
        adam_epsilon = 1e-8,
        optim_args = optim_args,
        fsdp = None,
        deepspeed = None,
    )


def _ns64(x, steps = 5):
    a, b, c = M.DEFAULT_NS_COEFFICIENTS
    y = x.double()
    tall = y.shape[0] > y.shape[1]
    y = y.T if tall else y
    y = y / y.norm().clamp(min = 1e-7)
    for _ in range(steps):
        A = y @ y.T
        y = a * y + (b * A + c * A @ A) @ y
    return y.T if tall else y


def _update(u):
    return -LR * 0.2 * math.sqrt(max(u.shape)) * _ns64(u)


def _gdn(model):
    return [m for m in model.modules() if type(m).__name__.endswith("GatedDeltaNet")]


def test_gdn_qkv_registered_as_three_row_blocks():
    model = _model()
    (gdn,) = _gdn(model)
    weight = gdn.in_proj_qkv.weight
    k, v = gdn.key_dim, gdn.value_dim
    _, kwargs = M.get_muon_cls_and_kwargs(_args("momentum_8bit=false"), model)
    assert kwargs["fused_blocks"][id(weight)] == (
        0,
        [slice(0, k), slice(k, 2 * k), slice(2 * k, 2 * k + v)],
    )
    # The default 8-bit policy reads fused_blocks_for, which keeps GDN out of it.
    assert id(weight) not in M.fused_blocks_for(model)
    # Frozen (LoRA base) weights are not registered.
    weight.requires_grad_(False)
    assert id(weight) not in M.gdn_blocks_for(model)


@pytest.fixture
def _ieee_float32_matmul():
    # TF32 Newton-Schulz on the GPU would miss the 1e-4 float64 oracle bound. torch >= 2.9 refuses
    # mixing allow_tf32 with fp32_precision, so use the newer flag when it exists.
    matmul = torch.backends.cuda.matmul
    name, value = (
        ("fp32_precision", "ieee") if hasattr(matmul, "fp32_precision") else ("allow_tf32", False)
    )
    previous = getattr(matmul, name)
    setattr(matmul, name, value)
    try:
        yield
    finally:
        setattr(matmul, name, previous)


@pytest.mark.parametrize("split", [True, False])
def test_trainer_kwargs_split_gdn_qkv_matches_fp64_oracle(split, _ieee_float32_matmul):
    model = _model()
    (gdn,) = _gdn(model)
    weight = gdn.in_proj_qkv.weight
    k, v = gdn.key_dim, gdn.value_dim
    flag = "true" if split else "false"
    cls, kwargs = M.get_muon_cls_and_kwargs(
        _args(f"momentum_8bit=false,ns_dtype=float32,split_fused={flag}"), model
    )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = cls(params, **kwargs)
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1)).to(DEVICE)
    buf = torch.zeros_like(weight, dtype = torch.float64)
    for _ in range(2):
        opt.zero_grad()
        model(input_ids = ids, labels = ids).loss.backward()
        w0, g = weight.detach().double().clone(), weight.grad.double().clone()
        opt.step()
        buf = buf + 0.05 * (g - buf)
        u = g + 0.95 * (buf - g)
        if split:
            want = torch.cat(
                [_update(u[s]) for s in (slice(0, k), slice(k, 2 * k), slice(2 * k, None))]
            )
        else:
            want = _update(u)
        got = weight.detach().double() - w0
        assert ((got - want).norm() / want.norm()).item() < 1e-4
