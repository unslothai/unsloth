# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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


M = _load("unsloth.optimizers.muon_split8_under_test", "muon.py")
import transformers
from real_accelerator import has_real_cuda

LR = 2e-3
# On a GPU host the gated delta net binds fla's Triton kernels, which cannot read CPU tensors.
DEVICE = torch.device("cuda" if has_real_cuda() else "cpu")


def _phi3():
    torch.manual_seed(0)
    config = transformers.Phi3Config(
        vocab_size = 128,
        hidden_size = 256,
        intermediate_size = 512,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 64,
        original_max_position_embeddings = 64,
        tie_word_embeddings = False,
        pad_token_id = 0,
    )
    model = transformers.Phi3ForCausalLM(config).float().to(DEVICE)
    weight = model.model.layers[0].mlp.gate_up_proj.weight
    return model, weight, [512, 512]


def _qwen3_5():
    if not hasattr(transformers, "Qwen3_5TextConfig"):
        pytest.skip(
            reason = "Qwen3.5 GatedDeltaNet needs a transformers release that ships Qwen3_5TextConfig"
        )
    torch.manual_seed(0)
    config = transformers.Qwen3_5TextConfig(
        vocab_size = 128,
        hidden_size = 256,
        intermediate_size = 512,
        num_hidden_layers = 2,
        layer_types = ["linear_attention", "full_attention"],
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 64,
        linear_num_key_heads = 2,
        linear_key_head_dim = 64,
        linear_num_value_heads = 4,
        linear_value_head_dim = 64,
        tie_word_embeddings = False,
    )
    model = transformers.Qwen3_5ForCausalLM(config).float().to(DEVICE)
    (gdn,) = [m for m in model.modules() if type(m).__name__.endswith("GatedDeltaNet")]
    return model, gdn.in_proj_qkv.weight, [gdn.key_dim, gdn.key_dim, gdn.value_dim]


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


def _rel(a, b):
    return ((a - b).norm() / b.norm()).item()


@pytest.fixture
def _ieee_float32_matmul():
    # TF32 misses the 1e-3 fp64 oracle bound; torch >= 2.9 rejects allow_tf32 with fp32_precision.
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


@pytest.mark.parametrize("batched", [True, False])
@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("arch", ["phi3", "qwen3_5"])
def test_8bit_split_fused_matches_fp64_oracle(
    arch, split, batched, monkeypatch, _ieee_float32_matmul
):
    monkeypatch.setenv("UNSLOTH_MUON_8BIT_MIN_NUMEL", "0")
    monkeypatch.setenv("UNSLOTH_MUON_8BIT_SR", "0")
    model, weight, sizes = _phi3() if arch == "phi3" else _qwen3_5()
    flags = "true" if split else "false"
    batch = "true" if batched else "false"
    cls, kwargs = M.get_muon_cls_and_kwargs(
        _args(f"momentum_8bit=true,ns_dtype=float32,batched={batch},split_fused={flags}"), model
    )
    assert id(weight) in kwargs["fused_blocks"]
    opt = cls([p for p in model.parameters() if p.requires_grad], **kwargs)
    plain = model.model.layers[-1].self_attn.o_proj.weight
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1)).to(DEVICE)
    for _ in range(2):
        opt.zero_grad()
        model(input_ids = ids, labels = ids).loss.backward()
        before = {
            p: (p.detach().double().clone(), p.grad.double().clone()) for p in (weight, plain)
        }
        opt.step()
        for p in (weight, plain):
            state = opt.state[p]
            codes, absmax = state["momentum_q"], state["momentum_absmax"]
            assert codes.dtype == torch.int8 and "momentum_buffer" not in state
            assert absmax.shape == (p.shape[0], p.shape[1] // 256)
            stored = codes.double() * (absmax.double() / 127).repeat_interleave(256, dim = 1)
            w0, g = before[p]
            u = 0.05 * g + 0.95 * stored  # Nesterov: g + beta * (buf - g)
            got = p.detach().double() - w0
            whole = _update(u)
            if p is weight and split:
                want = torch.cat([_update(x) for x in u.split(sizes)])
                assert _rel(got, want) < 1e-3, _rel(got, want)
                # The fused update differs from orthogonalizing the concatenation.
                assert _rel(got, whole) > 1e-2
            else:
                assert _rel(got, whole) < 1e-3, _rel(got, whole)


def test_8bit_split_needs_whole_block_rows(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MUON_8BIT_MIN_NUMEL", "0")
    monkeypatch.setenv("UNSLOTH_MUON_8BIT_SR", "0")
    p = torch.nn.Parameter(torch.randn(64, 96))
    spec = (0, [slice(0, 32), slice(32, 64)])
    opt = M.UnslothMuon(
        [p],
        lr = LR,
        weight_decay = 0.0,
        momentum_8bit = True,
        ns_dtype = torch.float32,
        fused_blocks = {id(p): spec},
    )
    p.grad = torch.randn_like(p)
    w0, g = p.detach().double().clone(), p.grad.double().clone()
    opt.step()
    state = opt.state[p]
    assert state["momentum_absmax"].shape[0] == 1
    stored = M._full_momentum(dict(state), p.grad).double()
    got = p.detach().double() - w0
    assert _rel(got, _update(0.05 * g + 0.95 * stored)) < 1e-3
