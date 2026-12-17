# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 shards packed GGUF blocks (UNSLOTH_FSDP2_SHARD_PACKED unset) only when replicating them would not fit
a rank: `_gguf_packed_codes` picks the uint8 blocks of UnslothGGUFLinear and GGUF expert stacks and nothing else,
`gguf_shard_packed_decision` flips on the estimated per-rank need vs usable memory, and an explicit 0 / 1 wins.
The sharded gather itself is covered by test_gguf_packed_parallel_gloo."""

import os
import sys
import types

import pytest
import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))

GiB = 2**30


def _modules():
    from unsloth_models_loader import load_models_module

    native = load_models_module("fsdp2_native")
    gp = load_models_module("gguf_packed")
    return native, gp


def _perf():
    """fsdp2_perf as fsdp2_native will import it. fsdp2_native imports it lazily inside functions, so reading
    sys.modules directly only worked when an earlier test in the same worker had already triggered that import."""
    from unsloth_models_loader import load_models_module
    return load_models_module("fsdp2_perf")


class _Mxfp4Like(nn.Module):
    _unsloth_mxfp4_packed_linear = True

    def __init__(self):
        super().__init__()
        self.weight_packed = nn.Parameter(
            torch.zeros(4, 16, dtype = torch.uint8), requires_grad = False
        )


def _gguf_linear(
    gp,
    rows_out = 8,
    cols = 32,
):
    q8_0 = gp._ref.GGML_TYPE_IDS["Q8_0"]
    rows = gp._ref.row_bytes(q8_0, cols)
    return gp.UnslothGGUFLinear.from_packed(
        torch.zeros(rows_out, rows, dtype = torch.uint8),
        q8_0,
        in_features = cols,
        out_features = rows_out,
    )


def test_gguf_packed_codes_picks_only_gguf_blocks():
    native, gp = _modules()
    q8_0 = gp._ref.GGML_TYPE_IDS["Q8_0"]
    rows = gp._ref.row_bytes(q8_0, 32)
    gguf = _gguf_linear(gp)
    model = nn.ModuleDict(
        dict(
            gguf = gguf,
            mxfp4 = _Mxfp4Like(),
            dense = nn.Linear(4, 4),
            codes = nn.ParameterDict(
                dict(other = nn.Parameter(torch.zeros(3, dtype = torch.uint8), requires_grad = False))
            ),
        )
    )
    want = {gguf.weight_packed}
    Expert = gp.gguf_expert_param_class()
    if Expert is not None:
        stack = Expert(torch.zeros(2, 8, rows, dtype = torch.uint8), ggml_type = q8_0, packed_cols = 32)
        holder = nn.Module()
        holder.gate_up_proj = stack
        model["experts"] = holder
        want.add(holder.gate_up_proj)
    got = native._gguf_packed_codes(model)
    assert {id(p) for p in got} == {id(p) for p in want}


@pytest.mark.parametrize("value, default", [(None, None), ("1", True), ("0", False)])
def test_shard_packed_env_tristate(monkeypatch, value, default):
    native, _ = _modules()
    if value is None:
        monkeypatch.delenv("UNSLOTH_FSDP2_SHARD_PACKED", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_FSDP2_SHARD_PACKED", value)
    assert native._shard_packed_requested() is default


@pytest.mark.parametrize(
    "requested, need, usable, world, shard",
    [
        (None, 6 * GiB, 14 * GiB, 2, False),  # fits whole: no all-gather of the packed bytes
        (None, 13 * GiB, 14 * GiB, 2, True),  # would not fit whole: shard
        (None, 0.86 * 14 * GiB, 14 * GiB, 2, True),  # past the usable fraction
        (None, 0.84 * 14 * GiB, 14 * GiB, 2, False),
        (None, 40 * GiB, 14 * GiB, 1, False),  # one rank: nothing to shard over
        (None, 40 * GiB, None, 2, False),  # no readable device memory (CPU mesh)
        (None, None, 14 * GiB, 2, False),
        (True, 1 * GiB, 80 * GiB, 2, True),  # =1 wins
        (False, 40 * GiB, 14 * GiB, 2, False),  # =0 wins
    ],
)
def test_gguf_shard_packed_decision_flips(requested, need, usable, world, shard):
    native, _ = _modules()
    assert native.gguf_shard_packed_decision(requested, need, usable, world) is shard


def _toy(gp, seq = 128):
    model = nn.Module()
    model.layers = nn.ModuleList()
    for _ in range(2):
        block = nn.Module()
        block.proj = _gguf_linear(gp, rows_out = 64, cols = 256)
        block.lora = nn.Linear(256, 4, bias = False)  # trainable
        block.norm = nn.LayerNorm(256)
        block.norm.requires_grad_(False)
        model.layers.append(block)
    model.config = types.SimpleNamespace(
        hidden_size = 256, num_hidden_layers = 2, vocab_size = 1000, intermediate_size = 512
    )
    model.max_seq_length = seq
    return model


def test_replicated_need_counts_gguf_whole_and_the_rest_per_rank(monkeypatch):
    native, gp = _modules()
    monkeypatch.delenv("UNSLOTH_FSDP2_PREFETCH_FWD", raising = False)
    monkeypatch.delenv("UNSLOTH_FSDP2_PREFETCH_BWD", raising = False)
    model = _toy(gp)
    gguf = native._gguf_packed_codes(model)
    units = list(model.layers)
    need = {
        w: native._gguf_replicated_need_bytes(model, gguf, set(), units, w, 4) for w in (1, 2, 4)
    }
    codes = sum(p.numel() for p in gguf)
    lora = sum(b.lora.weight.numel() * (2 * 4 + 8) for b in model.layers)
    norms = sum(p.numel() * 4 for b in model.layers for p in b.norm.parameters())
    # Only the sharded part (LoRA with its gradient and Adam states, frozen float weights) shrinks with the ranks.
    assert need[1] - need[2] == pytest.approx((lora + norms) / 2)
    assert need[2] - need[4] == pytest.approx((lora + norms) / 4)
    assert need[4] > codes + native._activation_bytes_estimate(model)
    # Longer sequences need more activation memory.
    assert native._activation_bytes_estimate(
        _toy(gp, seq = 1024)
    ) == 8 * native._activation_bytes_estimate(model)


def _capacity(
    native,
    model,
    monkeypatch,
    free,
    fraction = None,
):
    perf = _perf()
    monkeypatch.setattr(perf, "_device_free_bytes", lambda device = None: free)
    monkeypatch.setattr(native, "_agree_over_ranks", lambda dist, device, flags, mesh = None: flags)
    monkeypatch.setattr(native, "_shardable_packed_params", lambda model, cands, units: set(cands))
    if fraction is not None:
        monkeypatch.setattr(native, "GGUF_SHARD_USABLE_FRACTION", fraction)
    mesh = types.SimpleNamespace(ndim = 1, size = lambda dim = None: 2)
    gguf = native._gguf_packed_codes(model)
    return gguf, native._gguf_packed_shard_by_capacity(
        model,
        gguf | {nn.Parameter(torch.zeros(3, dtype = torch.uint8), requires_grad = False)},
        set(),
        list(model.layers),
        torch.device("cpu"),
        None,
        mesh,
        None,
        torch.float32,
    )


def test_capacity_keeps_gguf_whole_when_it_fits(monkeypatch, capsys):
    native, gp = _modules()
    model = _toy(gp)
    gguf, (shard, decided) = _capacity(native, model, monkeypatch, free = 64 * GiB)
    assert shard == set() and decided == gguf
    assert "keeps the packed GGUF blocks" in capsys.readouterr().out


def test_capacity_shards_gguf_when_it_would_not_fit(monkeypatch, capsys):
    native, gp = _modules()
    model = _toy(gp)
    gguf, (shard, decided) = _capacity(native, model, monkeypatch, free = 0, fraction = 1e-6)
    assert shard == decided == gguf  # the non-GGUF packed candidate is not decided here
    out = capsys.readouterr().out
    assert "shards the packed GGUF blocks" in out and out.count("Unsloth:") == 1


def test_releasing_packed_frees_whole_bytes_once_every_holder_swapped():
    native, _ = _modules()
    model = nn.Module()
    model.a, model.b, model.c = nn.Module(), nn.Module(), nn.Module()
    whole = nn.Parameter(torch.ones(64, dtype = torch.uint8), requires_grad = False)
    shared = nn.Parameter(torch.ones(32, dtype = torch.uint8), requires_grad = False)
    kept = nn.Parameter(torch.ones(16, dtype = torch.uint8), requires_grad = False)
    model.a.weight_packed = whole
    model.b.weight_packed = shared
    model.c.weight_packed = shared  # held by two units
    model.a.other = kept  # not sharded: never freed

    def fake_fully_shard(module, **kwargs):  # swaps every packed parameter for a new (shard) buffer
        for name, p in list(module._parameters.items()):
            if p is not None and name == "weight_packed":
                module._parameters[name] = nn.Parameter(
                    p.detach()[: p.numel() // 2].clone(), requires_grad = False
                )

    shard = native._releasing_packed(fake_fully_shard, model, {whole, shared})
    shard(model.a)
    assert whole.untyped_storage().size() == 0 and kept.untyped_storage().size() == 16
    shard(model.b)
    assert shared.untyped_storage().size() == 32  # model.c still holds it
    shard(model.c)
    assert shared.untyped_storage().size() == 0
    assert (
        model.a.weight_packed.numel() == 32 and model.a.weight_packed.untyped_storage().size() == 32
    )
    assert native._releasing_packed(fake_fully_shard, model, set()) is fake_fully_shard
    # A view of a larger buffer or a numpy (mmap-like) storage is left alone.
    import numpy as np

    base = torch.ones(64, dtype = torch.uint8)
    view = nn.Parameter(base[:32], requires_grad = False)
    mapped = nn.Parameter(torch.from_numpy(np.ones(16, dtype = np.uint8)), requires_grad = False)
    model.d, model.e = nn.Module(), nn.Module()
    model.d.weight_packed, model.e.weight_packed = view, mapped
    shard = native._releasing_packed(fake_fully_shard, model, {view, mapped})
    shard(model.d)
    shard(model.e)
    assert base.untyped_storage().size() == 64 and mapped.untyped_storage().size() == 16


_FP8 = getattr(torch, "float8_e4m3fn", None)


def _fp8_toy(rows = 256, cols = 256):
    model = nn.Module()
    model.layers = nn.ModuleList()
    for _ in range(2):
        block = nn.Module()
        block.proj = nn.Linear(cols, rows, bias = False)
        block.proj.weight = nn.Parameter(torch.zeros(rows, cols, dtype = _FP8), requires_grad = False)
        block.proj.weight_scale_inv = nn.Parameter(
            torch.ones(rows // 128, cols // 128), requires_grad = False
        )
        block.lora = nn.Linear(cols, 4, bias = False)
        model.layers.append(block)
    model.config = types.SimpleNamespace(
        hidden_size = cols, num_hidden_layers = 2, vocab_size = 1000, intermediate_size = 512
    )
    model.max_seq_length = 128
    return model


def _fp8_capacity(
    native,
    model,
    monkeypatch,
    free,
    fraction = None,
):
    perf = _perf()
    monkeypatch.setattr(perf, "_device_free_bytes", lambda device = None: free)
    monkeypatch.setattr(native, "_agree_over_ranks", lambda dist, device, flags, mesh = None: flags)
    monkeypatch.setattr(native, "_shardable_packed_params", lambda model, cands, units: set(cands))
    if fraction is not None:
        monkeypatch.setattr(native, "GGUF_SHARD_USABLE_FRACTION", fraction)
    mesh = types.SimpleNamespace(ndim = 1, size = lambda dim = None: 2)
    codes = {b.proj.weight for b in model.layers}
    frozen_fp8 = {p for p in model.parameters() if p.dtype == _FP8 and not p.requires_grad}
    return codes, native._gguf_packed_shard_by_capacity(
        model,
        frozen_fp8,
        set(),
        list(model.layers),
        torch.device("cpu"),
        None,
        mesh,
        None,
        torch.float32,
    )


@pytest.mark.skipif(_FP8 is None, reason = "torch without float8_e4m3fn")
def test_float8_packed_codes_are_the_frozen_fp8_weights_only():
    native, _ = _modules()
    model = _fp8_toy()
    got = native._float8_packed_codes(model)
    assert {id(p) for p in got} == {
        id(b.proj.weight) for b in model.layers
    }  # not the scales, not LoRA


@pytest.mark.skipif(_FP8 is None, reason = "torch without float8_e4m3fn")
def test_capacity_shards_fine_grained_fp8_when_it_would_not_fit(monkeypatch, capsys):
    native, _ = _modules()
    model = _fp8_toy()
    codes, (shard, decided) = _fp8_capacity(native, model, monkeypatch, free = 0, fraction = 1e-6)
    assert shard == decided == codes
    assert "shards the frozen FP8 weights" in capsys.readouterr().out


@pytest.mark.skipif(_FP8 is None, reason = "torch without float8_e4m3fn")
def test_capacity_keeps_fine_grained_fp8_whole_when_it_fits(monkeypatch, capsys):
    native, _ = _modules()
    model = _fp8_toy()
    codes, (shard, decided) = _fp8_capacity(native, model, monkeypatch, free = 64 * GiB)
    assert shard == set() and decided == codes
    assert "keeps the frozen FP8 weights" in capsys.readouterr().out


@pytest.mark.skipif(_FP8 is None, reason = "torch without float8_e4m3fn")
def test_replicated_need_counts_one_dequantized_fp8_weight(monkeypatch):
    native, _ = _modules()
    model = _fp8_toy(rows = 256, cols = 512)
    codes = native._float8_packed_codes(model)
    units = list(model.layers)
    with_codes = native._gguf_replicated_need_bytes(model, codes, set(), units, 2, 4)
    whole = sum(p.numel() for p in codes)
    assert with_codes >= whole + 2 * 2 * 256 * 512


@pytest.mark.skipif(_FP8 is None, reason = "torch without float8_e4m3fn")
def test_float8_packed_codes_skips_scales_of_integer_coded_weights():
    native, _ = _modules()
    model = _fp8_toy()
    nvfp4 = nn.Module()
    nvfp4.weight_packed = nn.Parameter(
        torch.zeros(256, 128, dtype = torch.uint8), requires_grad = False
    )
    nvfp4.weight_scale = nn.Parameter(torch.zeros(256, 16, dtype = _FP8), requires_grad = False)
    model.layers[0].nvfp4 = nvfp4
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if e8m0 is not None:
        model.layers[1].proj.weight_scale_inv = nn.Parameter(
            torch.zeros(2, 2, dtype = e8m0), requires_grad = False
        )
    got = native._float8_packed_codes(model)
    assert {id(p) for p in got} == {id(b.proj.weight) for b in model.layers}
