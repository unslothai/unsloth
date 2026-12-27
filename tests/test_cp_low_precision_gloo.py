# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    from real_accelerator import hide_accelerators
    hide_accelerators()

import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_parallel_cp_compose_gloo import _close, _spawn  # noqa: E402

PACKED = ("gguf_q4k", "gguf_q8", "mxfp4", "nvfp4", "fp8_block")


def _decoder_linears(model):
    for parent_name, parent in list(model.named_modules()):
        for name, child in list(parent.named_children()):
            if type(child) is torch.nn.Linear and ".layers." in f".{parent_name}.":
                yield parent, name, child


def convert_base(model, base):
    """Run before get_peft_model; codes must match on every rank."""
    if base.endswith("_experts"):
        import test_ep_packed_experts_gloo as experts

        from unsloth.models import packed_expert_loader as packed
        from unsloth.models.tp_native import _EXPERT_PRELOAD

        experts._zoo_backend()
        cuts = {n: getattr(p, _EXPERT_PRELOAD, None) for n, p in model.named_parameters()}
        experts._quantize(model, base.removesuffix("_experts"))
        for name in experts._packed_names(model):
            if cuts[name] is not None:  # this rank read only its experts
                module, _, stack = name.rpartition(".")
                p = model.get_parameter(name)
                packed._mark_cut(model.get_submodule(module), stack, p, (None, None, cuts[name]))
        return model
    if base not in PACKED:
        return model
    g = torch.Generator().manual_seed(1234)
    if base == "fp8_block":
        import test_tp_fp8_gloo as fp8
        fp8.tpn._fp8_gemm = fp8._oracle_gemm  # no float8 GEMM on the CPU
        return fp8._fp8_layers(model, "block", (32, 32))
    if base.startswith("gguf"):
        from test_gguf_packed_lora import _blocks, ref
        from unsloth.models import gguf_packed as gp

        # Larger scales saturate attention, and rounding alone then shifts first gradients.
        kind, scale = {"gguf_q4k": ("Q4_K", 1e-5), "gguf_q8": ("Q8_0", 1e-3)}[base]
        gp.patch_peft_for_gguf_packed_linears()
        for i, (parent, name, child) in enumerate(_decoder_linears(model)):
            blocks = _blocks(kind, child.out_features, child.in_features, i, scale = scale)
            packed = gp.UnslothGGUFLinear.from_packed(
                blocks,
                ref.GGML_TYPE_IDS[kind],
                child.in_features,
                child.out_features,
                compute_dtype = torch.float32,
            )
            setattr(parent, name, packed)
        return model
    from test_tp_packed4_gloo import _mxfp4, _nvfp4

    make = _mxfp4 if base == "mxfp4" else _nvfp4
    for parent, name, child in _decoder_linears(model):
        setattr(parent, name, make(child.out_features, child.in_features, g))
    return model


def attach_base(model, base):
    if base.endswith("_experts"):
        import test_ep_packed_experts_gloo as experts

        stacks, before = len(experts._packed_names(model)), experts._uses()
        assert stacks, base
        return lambda: {"layers": stacks, "calls": experts._uses() - before}
    if base in PACKED:
        kept = [type(m).__name__ for m in model.modules() if type(m).__name__ in _PACKED_CLASSES]
        assert kept, base
        return lambda: {"layers": len(kept)}
    from unsloth.models import float8_training as f8

    if base == "float8_training":
        from torchao.float8 import Float8LinearConfig
        converted = f8.convert_model_to_float8_training(
            model, Float8LinearConfig(emulate = True), size_filter = False, check_hardware = False
        )
        return lambda: {"layers": len(converted)}
    from unsloth.kernels import fp8_lora

    rowwise = base == "fp8_lora_row"
    fp8_lora._MIN_ROWS = 0
    fp8_lora._scaling_for = lambda device: "row" if rowwise else "tensor"
    fp8_lora._rowwise_ok = lambda dtype, device: rowwise
    fp8_lora._rowwise_scaled_mm = _row_mm
    fp8_lora._scaled_mm = _tensor_mm
    f8.mark_fp8_lora(model, f8.FP8_LORA_RECIPE)
    converted = f8.enable_fp8_lora(model, f8.FP8_LORA_RECIPE, allow_cpu = True)
    fp8_lora.reset_fp8_lora_stats()
    return lambda: {"layers": len(converted), **fp8_lora.FP8_LORA_STATS}


_PACKED_CLASSES = ("UnslothGGUFLinear", "Mxfp4PackedLinear", "_UnslothNVFP4Linear", "FP8Linear")


def _row_mm(a, b, scale_a, scale_b, dtype, fast_accum):
    return ((a.float() * scale_a) @ (b.float() * scale_b)).to(dtype)


def _tensor_mm(a, b, scale_a, scale_b, out_dtype, fast_accum):
    return ((a.float() * scale_a) @ (b.float() * scale_b)).to(out_dtype)


def _pair(
    base,
    dp = 1,
    **kwargs,
):
    kwargs = dict(arch = "llama_wide", base = base, fp32 = True, **kwargs)
    (one,) = _spawn("train", 1, bs = 2 * dp, **kwargs)
    assert "error" not in one, (base, one.get("error"), one.get("trace"))
    two = _spawn("train", 2 * dp, bs = 2, cp = 2, **kwargs)
    for rank, res in enumerate(two):
        assert "error" not in res, (base, rank, res.get("error"), res.get("trace"))
        group = [rank - rank % 2, rank - rank % 2 + 1]
        assert res["cp_group"] == group and res["seen_lengths"] == [8], (base, rank)
        assert (
            res["ulysses_calls"] > 0
            and res["base_calls"]["layers"] == one["base_calls"]["layers"] == 14
        )
    return one, two


def _distance(res, want):
    assert set(res["grads"]) == set(want["grads"])
    a = torch.cat([res["grads"][k].double().flatten() for k in sorted(want["grads"])])
    b = torch.cat([want["grads"][k].double().flatten() for k in sorted(want["grads"])])
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize("base", PACKED)
def test_packed_bases_match_one_process(base):
    one, two = _pair(base)
    for rank, res in enumerate(two):
        _close(res, one, state_atol = 1e-5, what = (base, rank))


@pytest.mark.parametrize("dp", [1, 2])
def test_fp8_lora_with_per_token_scales_matches_one_process(dp):
    one, two = _pair("fp8_lora_row", dp = dp, dtype = "bfloat16")
    for rank, res in enumerate(two):
        assert res["base_calls"]["fwd"] > 0 and res["base_calls"]["dgrad"] > 0, res["base_calls"]
        assert not res["base_calls"]["fwd_16bit"] and not res["base_calls"]["dgrad_16bit"]
        # Tolerances absorb CPU-dependent rounding; a lost share of tokens moves far more.
        assert res["losses"][0] == pytest.approx(one["losses"][0], rel = 1e-5), rank
        assert res["losses"][1] == pytest.approx(one["losses"][1], rel = 5e-3), rank
        assert _distance(res, one) < 5e-2, (rank, _distance(res, one))


@pytest.mark.parametrize("base, mode", [("fp8_lora_tensor", "lora"), ("float8_training", "full")])
def test_fp8_with_one_scale_per_tensor_is_no_further_from_16_bit(base, mode):
    if base == "float8_training":
        pytest.importorskip("torchao.float8")
    (exact,) = _spawn("train", 1, bs = 2, arch = "llama_wide", fp32 = True, mode = mode, dtype = "bfloat16")
    one, two = _pair(base, dtype = "bfloat16", mode = mode)
    alone = _distance(one, exact)
    assert alone > 1e-3, ("fp8 did not run", alone)
    for rank, res in enumerate(two):
        assert _distance(res, exact) <= 1.15 * alone, (rank, _distance(res, exact), alone)
        assert res["losses"] == pytest.approx(one["losses"], rel = 1e-2)


@pytest.mark.parametrize("base", ["gguf_q8", "mxfp4", "fp8_lora_row"])
@pytest.mark.parametrize("layout", ["dp=2,cp=2", "dp=2,tp=2"])
def test_low_precision_bases_with_data_parallel_match_one_process(base, layout):
    kw = dict(arch = "llama_wide", base = base, fp32 = True)
    if base == "fp8_lora_row":
        kw["dtype"] = "bfloat16"
        (exact,) = _spawn("train", 1, bs = 4, **{**kw, "base": None})
    (one,) = _spawn("train", 1, bs = 4, **kw)
    cp = 2 if "cp" in layout else 1
    four = _spawn("train", 4, {"UNSLOTH_PARALLEL": layout} if cp == 1 else None, bs = 2, cp = cp, **kw)
    for rank, res in enumerate(four):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["base_calls"]["layers"] == one["base_calls"]["layers"] == 14
        assert res["cp_group"] == ([rank // 2 * 2, rank // 2 * 2 + 1] if cp > 1 else None)
        assert res["is_tp"] == (cp == 1)
        if (
            base == "fp8_lora_row"
        ):  # a tensor parallel row shard scales its part of a token by that part's maximum
            assert 1e-3 < _distance(res, exact) <= 1.15 * _distance(one, exact), rank
        else:
            _close(res, one, state_atol = 1e-5, what = (base, layout, rank))
