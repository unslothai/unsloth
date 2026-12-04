# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.3 fp8 on cards the merge leaves alone (sm_89): Q / K / V + MLP input quantize their shared input once and
keep four GEMMs, bit-identical to the per-Linear path."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_diffusion_merged_quant_linear import (  # noqa: E402
    _case,
    _cpu_rowwise_scaled_mm,
    _denoiser,
    _flat,
    _same,
)


@pytest.fixture()
def env(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    pytest.importorskip("torchao")
    f3 = pytest.importorskip("diffusers.models.transformers.transformer_flux3")
    from core.inference import diffusion_flux_convrot_fused as fused
    from core.inference import diffusion_int8_fused
    from core.inference import diffusion_merged_quant_linear as mql

    fused.uninstall()
    monkeypatch.delenv(fused.FLUX_CONVROT_FUSED_ENV, raising = False)
    monkeypatch.delenv(mql.MERGED_QUANT_LINEARS_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_SHARED_FP8_ACT_QUANT", raising = False)
    _cpu_rowwise_scaled_mm(torch, monkeypatch)
    # an sm_89-like resident card: the merge is off, the shared quant is on
    monkeypatch.setattr(diffusion_int8_fused, "resident_cuda_cards", lambda module: (0,))
    monkeypatch.setattr(fused, "_merge_card_ok", lambda transformer: False)
    monkeypatch.setattr(
        fused, "_shared_card_ok", lambda transformer: not mql.shared_disabled(), raising = False
    )
    yield torch, f3, fused, mql
    fused.uninstall()


def _quant_calls(monkeypatch, mql):
    calls = []
    real = mql._quantize_fn()
    from torchao.quantization.quantize_.workflows.float8 import float8_tensor as f8t

    def counted(x, kwargs, *a, **k):
        calls.append(tuple(x.shape))
        return real(x, kwargs, *a, **k)

    monkeypatch.setattr(f8t, "_choose_quant_func_and_quantize_tensor", counted)
    return calls


@pytest.mark.parametrize("kind", ["mode", "single"])
@pytest.mark.parametrize("mode", ["eager", "compiled"])
def test_shared_block_is_bit_identical_and_quantizes_once(env, monkeypatch, kind, mode):
    torch, f3, fused, mql = env
    block, call = _case(torch, f3, kind)
    model = _denoiser(torch, block)
    with torch.no_grad():
        ref = _flat(call(block))
        out = fused.install(model)
        assert out.get("fp8_shared") == 1 and fused.shared_count(model) == 1
        assert fused.merged_count(model) == 0
        if mode == "compiled":
            traced = []
            run = mql.shared_run

            def spy(rec, x):  # the trace runs the Python once: the shared path is in the graph
                traced.append(torch.compiler.is_compiling())
                return run(rec, x)

            monkeypatch.setattr(mql, "shared_run", spy)
            torch._dynamo.reset()
            got = _flat(call(torch.compile(block, backend = "eager", fullgraph = True)))
            torch._dynamo.reset()
            assert traced and all(traced)
        else:
            calls = _quant_calls(monkeypatch, mql)
            before = fused.call_counts()["fp8_shared"]
            got = _flat(call(block))
            assert fused.call_counts()["fp8_shared"] - before == 1
            # one quant of the shared input, then the attention output and the SwiGLU product: 3, not 6
            assert len(calls) == 3
    assert _same(ref, got)


def test_parts_keep_their_own_weights_and_memory(env):
    torch, f3, _fused, mql = env
    block, _call = _case(torch, f3, "mode")
    parts = (block.attn.to_q, block.attn.to_k, block.attn.to_v, block.ff.linear_in)
    weights = [p.weight for p in parts]
    rec = mql.share(parts)
    assert rec is not None
    for p, w, m in zip(parts, weights, rec.modules):
        assert (
            p.weight is w
        )  # nothing is re-pointed: the stock path and LoRA see the same Parameters
        assert m.weight.qdata.data_ptr() == w.qdata.data_ptr()
        assert m.weight.act_quant_kwargs is None and w.act_quant_kwargs is not None
    x = torch.randn(1, 5, 128, dtype = torch.bfloat16)
    with torch.no_grad():
        assert _same(mql.shared_run(rec, x), [p(x) for p in parts])
        parts[2].weight.scale.mul_(2)  # an in-place edit reaches both
        assert _same(mql.shared_run(rec, x), [p(x) for p in parts])


def test_stale_group_runs_stock(env):
    torch, f3, _fused, mql = env
    block, _call = _case(torch, f3, "mode")
    parts = (block.attn.to_q, block.attn.to_k, block.attn.to_v)
    rec = mql.share(parts)
    x = torch.randn(1, 5, 128)
    assert mql.shared_live(rec, parts, x.device)
    handle = parts[0].register_forward_hook(lambda *a: None)
    assert not mql.shared_live(rec, parts, x.device)
    handle.remove()
    w = parts[1].weight
    object.__setattr__(
        w, "qdata", w.qdata.clone()
    )  # what an in-place ``param.data`` swap leaves behind
    assert not mql.shared_live(rec, parts, x.device)
    rec = mql.share(parts)
    parts[2].weight = torch.nn.Parameter(parts[2].weight.detach(), requires_grad = False)
    assert not mql.shared_live(rec, parts, x.device)
    assert mql.share((parts[0], block.ff.linear_out)) is None  # different input width


def test_kill_switch_and_merge_cards(env, monkeypatch):
    torch, f3, fused, mql = env
    monkeypatch.setenv(mql.SHARED_FP8_ACT_QUANT_ENV, "0")
    block, _call = _case(torch, f3, "single")
    model = _denoiser(torch, block)
    out = fused.install(model)
    assert not out.get("fp8_shared") and fused.shared_count(model) == 0
    fused.uninstall()
    monkeypatch.delenv(mql.SHARED_FP8_ACT_QUANT_ENV)
    # a Blackwell card merges instead: never both on one block
    from core.inference import diffusion_merged_quant_linear

    monkeypatch.setattr(fused, "_merge_card_ok", lambda transformer: True)
    monkeypatch.setattr(diffusion_merged_quant_linear, "card_ok", lambda index: True)
    block, _call = _case(torch, f3, "single")
    model = _denoiser(torch, block)
    out = fused.install(model)
    assert out.get("merged") == 1 and fused.shared_count(model) == 0


def test_retire_drops_shared_groups(env):
    torch, f3, fused, _mql = env
    block, call = _case(torch, f3, "mode")
    model = _denoiser(torch, block)
    with torch.no_grad():
        ref = _flat(call(block))
        fused.install(model)
        assert fused.shared_count(model) == 1
        assert fused.retire_merged_linears(model) == 1 and fused.shared_count(model) == 0
        assert _same(_flat(call(block)), ref)
    assert fused.is_replica_record("_unsloth_f3_fp8_shared_quant", None)


def test_dense_denoiser_installs_nothing(env):
    torch, f3, fused, _mql = env
    model = _denoiser(torch, f3.Flux3ModeTransformerBlock(128, 2, 64))
    out = fused.install(model)
    assert out["patches"] == {} and fused.shared_count(model) == 0
