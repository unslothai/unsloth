# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.metadata
import os
import re
import sys

import pytest
from packaging.version import Version

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_parallel_cp_compose_gloo import (  # noqa: E402
    _close,
    _cp_moe_needs_fused_experts,
    _same_rows,
    _spawn,
)

_AUX = dict(arch = "qwen3_moe", aux_coef = 0.5)
_NO_FUSED_FORWARD = {"UNSLOTH_FUSED_FORWARD": "0"}


# target_modules = "all-linear" reaches fused experts and routers from PEFT 0.20 on.
_ROUTER_LORA = Version(importlib.metadata.version("peft")) >= Version("0.20")


def _needs_router_lora(mode):
    if mode == "lora" and not _ROUTER_LORA:
        pytest.skip("refused under cp without LoRA on the experts, which needs PEFT >= 0.20 here")


@_cp_moe_needs_fused_experts
@pytest.mark.parametrize(
    "mode, world, env, kw",
    [
        ("lora", 2, {}, {}),
        ("lora", 2, {}, {"padding": "right"}),
        ("lora", 2, {}, {"padding": "short"}),
        ("lora", 2, {}, {"padding": "odd"}),
        ("lora", 2, {}, {"gc": "unsloth_nonre", "padding": "right"}),
        ("lora", 4, {}, {"padding": "right"}),
        ("lora", 4, {"UNSLOTH_FSDP2": "1"}, {}),
        ("full", 2, {}, {"padding": "right"}),
        ("lora", 2, {}, {"hf_loss": True, "padding": "right"}),
        ("lora", 2, _NO_FUSED_FORWARD, {"hf_loss": True, "padding": "right"}),
        ("lora", 2, {}, {"hf_loss": True, "zoo_compile": True, "padding": "right"}),
    ],
    ids = [
        "lora-cp2",
        "lora-cp2-right_pad",
        "lora-cp2-empty_shard",
        "lora-cp2-cp_pad",
        "lora-cp2-unsloth_nonre_gc",
        "lora-dp2_cp2-right_pad",
        "lora-fsdp2_cp2",
        "full-cp2-right_pad",
        "lora-cp2-forward_aux_scaled",
        "lora-cp2-forward_aux_plain",
        "lora-cp2-zoo_compiled_forward",
    ],
)
def test_router_aux_loss_under_cp_matches_one_process(mode, world, env, kw):
    """Aux loss is per micro-batch: the reference counts dp replicas as accumulation."""
    if env.get("UNSLOTH_FSDP2") == "1":
        _needs_router_lora(mode)
    cp, dp = 2, world // 2
    ref_kw = {k: v for k, v in kw.items() if k != "gc"}
    ref_env = {k: v for k, v in env.items() if k == "UNSLOTH_FUSED_FORWARD"}
    ref_args = dict(bs = 2, ga = 2 * dp, mode = mode, **ref_kw)
    (ref,) = _spawn("train", 1, ref_env, router_aux = True, **_AUX, **ref_args)
    (off,) = _spawn("train", 1, ref_env, **{**_AUX, "aux_coef": None}, **ref_args)
    assert "error" not in off, off
    assert ref["losses"] != pytest.approx(off["losses"], rel = 1e-4), (ref["losses"], off["losses"])
    results = _spawn("train", world, env, bs = 2, cp = cp, mode = mode, router_aux = True, **_AUX, **kw)
    _same_rows(results, ref, what = (mode, world, env, kw))
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        plain = kw.get("hf_loss") and not res["aux_scaler"]
        assert res["cp_aux_calls"] > 0, res["cp_aux_calls"]
        assert res["router_aux_scale"] == (1 / cp if plain else 1.0), (
            res["router_aux_scale"],
            plain,
        )
        if env.get("UNSLOTH_FUSED_FORWARD") == "0":
            assert not res["aux_scaler"]
        routers = [k for k in res["grads"] if ".mlp.gate." in k or k.endswith(".mlp.gate.weight")]
        if mode == "full" or _ROUTER_LORA:
            assert routers and all(res["grads"][k].abs().sum() > 0 for k in routers), routers
        if kw.get("gc"):
            assert res["memory"] == "unsloth_offload" and res["gc"]["checkpoint_calls"] > 0, res[
                "gc"
            ]
        # Adam makes near-zero LoRA gradient rounding visible in state; gradients are still held to 1e-6.
        _close(
            res, ref, what = (mode, world, env, kw, rank), state_atol = 1e-5 if mode == "full" else 5e-5
        )


@_cp_moe_needs_fused_experts
def test_router_aux_loss_under_cp_with_reentrant_checkpointing_is_refused():
    for res in _spawn("train", 2, bs = 2, cp = 2, router_aux = True, gc = "unsloth", **_AUX):
        error = res.get("error") or ""
        assert "reentrant checkpointing would drop its gradient" in error, error or res["losses"]


_ROUTES = {
    "trl": ({}, {}),
    "forward_aux_scaled": ({}, {"hf_loss": True}),
    "forward_aux_plain": (_NO_FUSED_FORWARD, {"hf_loss": True}),
}


@_cp_moe_needs_fused_experts
@pytest.mark.parametrize("padding", ["right", "odd"], ids = ["right_pad", "cp_pad"])
@pytest.mark.parametrize("route", list(_ROUTES))
def test_router_aux_eval_loss_under_cp_matches_one_process(route, padding):
    env, kw = _ROUTES[route]
    args = dict(bs = 2, ga = 1, steps = 2, eval_only = True, padding = padding, **_AUX, **kw)
    (ref,) = _spawn("train", 1, env, router_aux = True, **args)
    (off,) = _spawn("train", 1, env, **{**args, "aux_coef": None})
    assert "error" not in ref and "error" not in off, (ref, off)
    assert ref["eval_loss"] != pytest.approx(off["eval_loss"], rel = 1e-4), (ref, off)
    for rank, res in enumerate(_spawn("train", 2, env, cp = 2, router_aux = True, **args)):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["cp_aux_calls"] > 0 and res["router_aux_scale"] is not None, res
        assert res["rows_read"] == ref["rows_read"], (res["rows_read"], ref["rows_read"])
        assert res["eval_loss"] == pytest.approx(ref["eval_loss"], rel = 1e-5), (
            route,
            padding,
            rank,
            res["eval_loss"],
            ref["eval_loss"],
            off["eval_loss"],
        )


@_cp_moe_needs_fused_experts
@pytest.mark.parametrize("padding", ["right", "odd"], ids = ["right_pad", "cp_pad"])
def test_router_aux_eval_loss_under_cp_inside_no_grad_matches_one_process(padding):
    args = dict(bs = 2, ga = 1, steps = 2, eval_only = True, padding = padding, **_AUX)
    (ref,) = _spawn("train", 1, {}, router_aux = True, eval_no_grad = True, **args)
    assert "error" not in ref, ref
    for rank, res in enumerate(
        _spawn("train", 2, {}, cp = 2, router_aux = True, eval_no_grad = True, **args)
    ):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["cp_aux_calls"] > 0, res
        assert res["eval_loss"] == pytest.approx(ref["eval_loss"], rel = 1e-5), (
            padding,
            rank,
            res["eval_loss"],
            ref["eval_loss"],
        )


# gpt_oss has no sdpa attention in transformers: eager.
_FAMILIES = {
    "mixtral": {},
    "qwen2_moe": {},
    "olmoe": {},
    "qwen3_5_moe": {},
    "qwen3_next": {},
    "gpt_oss": {"attn": "eager"},
    "qwen4_moe": {},
    "qwen4_exp": {},
}
_FAMILY_CELLS = [("lora", None), ("lora", "right"), ("lora", "odd"), ("full", None)]
# transformers 4.x already fuses gpt_oss's experts, so only it runs under cp there.
_FAMILY_ARCHS = [
    arch if arch == "gpt_oss" else pytest.param(arch, marks = _cp_moe_needs_fused_experts)
    for arch in _FAMILIES
]


@pytest.mark.parametrize(
    "mode, padding",
    _FAMILY_CELLS,
    ids = ["lora-plain", "lora-right_pad", "lora-cp_pad", "full-plain"],
)
@pytest.mark.parametrize("arch", _FAMILY_ARCHS)
def test_family_router_aux_loss_under_cp_matches_one_process(arch, mode, padding):
    if arch == "qwen3_next":
        _needs_router_lora(mode)
    kw = dict(arch = arch, aux_coef = 0.5, mode = mode, bs = 2, **_FAMILIES[arch])
    if padding:
        kw["padding"] = padding
    (ref,) = _spawn("train", 1, router_aux = True, ga = 2, **kw)
    (off,) = _spawn("train", 1, ga = 2, **{**kw, "aux_coef": None})
    assert "error" not in ref and "error" not in off, (ref.get("error"), off.get("error"))
    assert ref["losses"] != pytest.approx(off["losses"], rel = 1e-4), (ref["losses"], off["losses"])
    results = _spawn("train", 2, cp = 2, router_aux = True, **kw)
    _same_rows(results, ref, what = (arch, mode, padding))
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["cp_aux_calls"] > 0 and res["router_aux_scale"] == 1.0, res["cp_aux_calls"]
        if mode == "full":
            routers = [k for k in res["grads"] if re.search(r"\.mlp\.(gate|router)\.weight$", k)]
            assert routers and all(res["grads"][k].abs().sum() > 0 for k in routers), routers
        # Two Adam steps (eps 1e-4) carry ~1e-7 gradient differences into the state at ~1e-6.
        _close(res, ref, what = (arch, mode, padding, rank), state_atol = 1e-5)


@pytest.mark.parametrize("arch", _FAMILY_ARCHS)
def test_family_router_aux_eval_loss_under_cp_matches_one_process(arch):
    if arch == "qwen3_next":
        _needs_router_lora("lora")
    args = dict(bs = 2, ga = 1, steps = 2, eval_only = True, padding = "odd", arch = arch, aux_coef = 0.5)
    args.update(_FAMILIES[arch])
    (ref,) = _spawn("train", 1, router_aux = True, **args)
    (off,) = _spawn("train", 1, **{**args, "aux_coef": None})
    assert "error" not in ref and "error" not in off, (ref, off)
    assert ref["eval_loss"] != pytest.approx(off["eval_loss"], rel = 1e-4), (ref, off)
    for rank, res in enumerate(_spawn("train", 2, cp = 2, router_aux = True, **args)):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["cp_aux_calls"] > 0, res
        assert res["eval_loss"] == pytest.approx(ref["eval_loss"], rel = 1e-5), (arch, rank, res, ref)


def test_phimoe_router_aux_loss_under_cp_is_refused():
    for res in _spawn(
        "train", 2, bs = 2, cp = 2, mode = "full", router_aux = True, arch = "phimoe", aux_coef = 0.5
    ):
        error = res.get("error") or ""
        assert "router" in error and "context parallel" in error, error or res.get("losses")
