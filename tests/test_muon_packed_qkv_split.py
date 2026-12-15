# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Muon split_fused for contiguous packed Q / K / V (MPT and DBRX Wqkv, multi-query GPTBigCode c_attn,
GPT-2 Conv1D c_attn split by columns) and DBRX's flattened [E * I, H] expert stacks: every block is
orthogonalized on its own, checked against a float64 Newton-Schulz oracle on real gradients. Opt-in via
UNSLOTH_MUON_SPLIT_PACKED=1; without it the update is the whole-matrix one, as before."""

import importlib.util
import math
import os
import sys
import types

import pytest
import torch
import transformers

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_OPT = os.path.join(_ROOT, "unsloth", "optimizers")


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_OPT, filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


M = _load("unsloth.optimizers.muon_packed_under_test", "muon.py")

LR = 2e-3
H = 256  # 8-bit momentum keeps one absmax per row only from 256 columns on


def _config(arch):
    common = dict(vocab_size = 128, bos_token_id = 0, eos_token_id = 0, pad_token_id = 0)
    if arch == "mpt":
        config = transformers.MptConfig(**common, d_model = H, n_heads = 4, n_layers = 1, max_seq_len = 64)
    elif arch == "dbrx":
        config = transformers.DbrxConfig(
            **common,
            d_model = H,
            n_heads = 4,
            n_layers = 1,
            max_seq_len = 64,
            attn_config = dict(kv_n_heads = 2, clip_qkv = 8.0, rope_theta = 10000.0),
            ffn_config = dict(ffn_hidden_size = 48, moe_num_experts = 4, moe_top_k = 4),
        )
    elif arch in ("bigcode_mqa", "bigcode_mha"):
        config = transformers.GPTBigCodeConfig(
            **common,
            n_embd = H,
            n_head = 4,
            n_layer = 1,
            n_positions = 64,
            multi_query = arch == "bigcode_mqa",
        )
    else:
        config = transformers.GPT2Config(**common, n_embd = H, n_head = 4, n_layer = 1, n_positions = 64)
    config._attn_implementation = "eager"
    return config


@pytest.fixture(autouse = True)
def _split_packed_on(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MUON_SPLIT_PACKED", "1")


def _model(arch):
    torch.manual_seed(0)
    return transformers.AutoModelForCausalLM.from_config(_config(arch)).float()


# arch -> [(parameter name suffix, axis, block sizes)]
_LAYOUTS = {
    "mpt": [("Wqkv.weight", 0, (H, H, H))],
    "dbrx": [
        ("Wqkv.weight", 0, (H, H // 2, H // 2)),
        ("mlp.w1", 0, (48,) * 4),
        ("mlp.v1", 0, (48,) * 4),
        ("mlp.w2", 0, (48,) * 4),
    ],
    "bigcode_mqa": [("c_attn.weight", 0, (H, H // 4, H // 4))],
    "gpt2": [("c_attn.weight", 1, (H, H, H))],  # Conv1D: [in, out]
}


def _targets(model, arch):
    named = dict(model.named_parameters())
    out = []
    for suffix, axis, sizes in _LAYOUTS[arch]:
        (name,) = [n for n in named if n.endswith(suffix)]
        out.append((named[name], axis, sizes))
    return out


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


@pytest.mark.parametrize("arch", list(_LAYOUTS))
def test_packed_weights_registered_as_blocks(arch):
    model = _model(arch)
    _, kwargs = M.get_muon_cls_and_kwargs(_args("momentum_8bit=false"), model)
    for weight, axis, sizes in _targets(model, arch):
        spec = kwargs["fused_blocks"].get(id(weight))
        assert spec == (axis, M._row_blocks(sizes)), (arch, tuple(weight.shape), spec)
        # The single-GPU 8-bit default reads fused_blocks_for, which keeps these out.
        assert id(weight) not in M.fused_blocks_for(model)
    # Frozen weights are not registered.
    for weight, _, _ in _targets(model, arch):
        weight.requires_grad_(False)
    assert not M.packed_blocks_for(model)


def test_multi_head_bigcode_is_not_split():
    # Multi-head GPTBigCode interleaves q / k / v per head: no contiguous row blocks.
    model = _model("bigcode_mha")
    assert not M.packed_blocks_for(model)


def test_dbrx_backend_subclass_is_matched():
    # transformers 4.x builds DbrxSdpaAttention / DbrxFlashAttention2 subclasses of DbrxAttention.
    model = _model("dbrx")
    (attn,) = [m for m in model.modules() if type(m).__name__ == "DbrxAttention"]
    attn.__class__ = type("DbrxSdpaAttention", (type(attn),), {})
    assert id(attn.Wqkv.weight) in M.packed_blocks_for(model)


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("arch", list(_LAYOUTS))
def test_trainer_kwargs_split_packed_matches_fp64_oracle(arch, split):
    model = _model(arch)
    flag = "true" if split else "false"
    cls, kwargs = M.get_muon_cls_and_kwargs(
        _args(f"momentum_8bit=false,ns_dtype=float32,split_fused={flag}"), model
    )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = cls(params, **kwargs)
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    targets = _targets(model, arch)
    bufs = [torch.zeros_like(w, dtype = torch.float64) for w, _, _ in targets]
    for _ in range(2):
        opt.zero_grad()
        model(input_ids = ids, labels = ids).loss.backward()
        before = [(w.detach().double().clone(), w.grad.double().clone()) for w, _, _ in targets]
        opt.step()
        for i, ((weight, axis, sizes), (w0, g)) in enumerate(zip(targets, before)):
            assert all(part.norm() > 0 for part in g.split(sizes, dim = axis))
            bufs[i] = bufs[i] + 0.05 * (g - bufs[i])
            u = g + 0.95 * (bufs[i] - g)
            if split:
                want = torch.cat([_update(part) for part in u.split(sizes, dim = axis)], dim = axis)
            else:
                want = _update(u)
            got = weight.detach().double() - w0
            assert ((got - want).norm() / want.norm()).item() < 1e-3, (arch, split, i)


@pytest.mark.parametrize("arch", list(_LAYOUTS))
def test_8bit_momentum_split_packed(arch, monkeypatch):
    # Row blocks keep their split with 8-bit momentum; GPT-2's column blocks cannot slice the row-wise
    # quantized buffer, so that weight stays one matrix there (the same update as before this change).
    monkeypatch.setenv("UNSLOTH_MUON_8BIT_MIN_NUMEL", "0")
    monkeypatch.setenv("UNSLOTH_MUON_8BIT_SR", "0")
    model = _model(arch)
    cls, kwargs = M.get_muon_cls_and_kwargs(_args("momentum_8bit=true,ns_dtype=float32"), model)
    opt = cls([p for p in model.parameters() if p.requires_grad], **kwargs)
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    targets = _targets(model, arch)
    for _ in range(2):
        opt.zero_grad()
        model(input_ids = ids, labels = ids).loss.backward()
        before = [(w.detach().double().clone(), w.grad.double().clone()) for w, _, _ in targets]
        opt.step()
        for (weight, axis, sizes), (w0, g) in zip(targets, before):
            state = opt.state[weight]
            assert "momentum_q" in state and "momentum_buffer" not in state
            u = 0.05 * g + 0.95 * M._full_momentum(dict(state), weight.grad).double()
            got = weight.detach().double() - w0
            if axis == 0:
                want = torch.cat([_update(part) for part in u.split(sizes, dim = axis)], dim = axis)
            else:
                want = _update(u)
            assert ((got - want).norm() / want.norm()).item() < 1e-3, (arch, axis)


@pytest.mark.parametrize("value", [None, "0"])
@pytest.mark.parametrize("arch", list(_LAYOUTS))
def test_off_by_default_keeps_whole_matrix(arch, value, monkeypatch):
    if value is None:
        monkeypatch.delenv("UNSLOTH_MUON_SPLIT_PACKED", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_MUON_SPLIT_PACKED", value)
    model = _model(arch)
    assert not M.packed_blocks_for(model)
    _, kwargs = M.get_muon_cls_and_kwargs(_args("momentum_8bit=false"), model)
    assert all(id(w) not in kwargs["fused_blocks"] for w, _, _ in _targets(model, arch))
