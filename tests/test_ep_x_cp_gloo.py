# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _ep_layout_runs as runs  # noqa: E402
from test_cp_low_precision_gloo import _distance  # noqa: E402
from test_parallel_cp_compose_gloo import (  # noqa: E402
    SEQ,
    _close,
    _needs_expert_lora,
    _ref,
    _same_rows,
    _spawn,
)

import transformers  # noqa: E402

_FUSED = pytest.mark.skipif(
    int(transformers.__version__.split(".")[0]) < 5,
    reason = "expert parallel needs fused MoE expert stacks (transformers >= 5)",
)


@_FUSED
@pytest.mark.parametrize(
    "world, ep, aux",
    [(2, 2, False), (2, 2, True), (4, 2, False), (4, 4, False)],
    ids = ["ep2_cp2", "ep2_cp2-router_aux", "dp2_cp2-ep2_replicas", "dp2_cp2-ep4"],
)
def test_ep_x_cp_qwen3_moe_lora_matches_one_process(world, ep, aux):
    cp = 2
    kw = dict(arch = "qwen3_moe", mode = "lora")
    if aux:
        kw.update(router_aux = True, aux_coef = 0.5)
    # The aux loss is per micro-batch, so dp replicas count as accumulation steps in the reference.
    ref = (
        _spawn("train", 1, bs = 2, ga = 2 * (world // cp), **kw)[0]
        if aux
        else _ref(2 * world // cp, **kw)
    )
    _needs_expert_lora(ref)
    results = _spawn("train", world, {"UNSLOTH_EP_SIZE": str(ep)}, bs = 2, cp = cp, **kw)
    _same_rows(results, ref, what = (world, ep, aux))
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["is_ep"] and res["cp_backend"] == "ulysses", res
        assert res["seen_lengths"] == [SEQ // cp] and res["ulysses_calls"] >= 2, res
        experts = [k for k in res["grads"] if ".experts." in k and "lora_" in k]
        assert experts and all(res["grads"][k].abs().sum() > 0 for k in experts), experts
        if aux:
            assert res["cp_aux_calls"] > 0, res["cp_aux_calls"]
        _close(res, ref, what = (world, ep, aux, rank))


@_FUSED
@pytest.mark.parametrize("world", [2, 4], ids = ["ep2_cp2", "dp2_cp2-ep2_replicas"])
@pytest.mark.parametrize("base", ["nvfp4_experts", "mxfp8_experts"], ids = ["nvfp4", "fp8"])
def test_ep_x_cp_with_packed_experts_matches_one_process(base, world):
    import test_ep_packed_experts_gloo as experts

    experts._requirements()
    kw = dict(arch = "qwen3_moe_wide", mode = "lora", base = base)
    ref = _ref(world, **kw)
    _needs_expert_lora(ref)
    results = _spawn("train", world, {"UNSLOTH_EP_SIZE": "2"}, bs = 2, cp = 2, **kw)
    _same_rows(results, ref, what = (base, world))
    assert ref["base_calls"]["layers"] == 4 and ref["base_calls"]["calls"] > 0
    for rank, res in enumerate(results):
        assert res["is_ep"] and res["seen_lengths"] == [SEQ // 2] and res["ulysses_calls"] >= 2, res
        assert res["base_calls"]["layers"] == 4 and res["base_calls"]["calls"] > 0, res[
            "base_calls"
        ]
        held = [k for k in res["grads"] if ".experts." in k and "lora_" in k]
        assert held and all(res["grads"][k].abs().sum() > 0 for k in held), held
        # Packed experts compute in bf16, where the order of a sum over the shards' tokens shows.
        assert res["losses"] == pytest.approx(ref["losses"], rel = 1e-3), rank
        assert res["grad_norms"][0] == pytest.approx(ref["grad_norms"][0], rel = 1e-3), rank
        assert _distance(res, ref) < 5e-3, (rank, _distance(res, ref))


@pytest.fixture(scope = "module")
def work(tmp_path_factory):
    import torch

    out = tmp_path_factory.mktemp("ep_x_cp")
    torch.manual_seed(190)
    config = transformers.Qwen3MoeConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 64,
        moe_intermediate_size = 256,  # whole 4-bit blocks per expert
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 32,
        num_experts = 8,
        num_experts_per_tok = 4,
        decoder_sparse_step = 1,
        mlp_only_layers = [],
        pad_token_id = 0,
        bos_token_id = 1,
        eos_token_id = 2,
        tie_word_embeddings = False,
    )
    transformers.Qwen3MoeForCausalLM(config).save_pretrained(out / "qwen3_moe_wide")
    runs._tokenizer(out / "qwen3_moe_wide", 128)
    (out / "probe.py").write_text(runs._PROBE)
    return out


@_FUSED
@runs.pytestmark
@pytest.mark.parametrize(
    "layout, world",
    [("ep=2,cp=2", 2), ("ep=2,cp=2", 4), ("cp=2", 2)],
    ids = ["ep2_cp2", "dp2_cp2-ep2_replicas", "cp2"],
)
@pytest.mark.parametrize("mode", ["loaded-gc", "loaded-qlora-gc"], ids = ["16bit", "4bit"])
@pytest.mark.parametrize("family", ["qwen3_moe_wide", "qwen4_exp", "qwen4_moe"])
def test_cp_trainer_with_checkpointing_matches_no_context_parallel(
    work, family, mode, layout, world
):
    four = "qlora" in mode
    if four:
        pytest.importorskip("bitsandbytes")
    elif "ep" not in layout:
        pytest.skip("has its own test: test_cp_router_aux_gloo.py")
    if family != "qwen3_moe_wide":
        runs._wrapper_fixture(work, family, wide = True)
    kwargs = dict(mode = mode, family = family)
    name, whole = f"{family}-{mode}-{layout}-{world}", f"{family}-{mode}-one"
    if four:  # one CPU process keeps 4-bit experts in 16-bit
        alone = (
            "ep=2" if "ep" in layout else "dp=2"
        )  # a half stack rounds its bf16 sums differently
        whole = f"{family}-{mode}-{alone}"
        one = runs._run(work, whole, 2, alone, **kwargs)[0]
    else:
        one = runs._run(work, whole, 1, accumulate = 2, **kwargs)[0]
    ranks = runs._run(work, name, world, layout, accumulate = 4 // world, **kwargs)
    for r in ranks:
        ep = "ep" in layout
        assert r["wrapped"] == [False, ep] and r["cut"] == ep == bool(r["experts"])
        assert r["tokens"] == [6] and one["tokens"] == [12] and r["aux"] == one["aux"]
        assert r["loss"] == pytest.approx(one["loss"], abs = 2e-4)
        assert r["norm"] == pytest.approx(one["norm"], rel = 1e-3)
    if four:
        runs._close_adapter(work, whole, name)
    else:
        runs._same_adapter(work, whole, name)


@_FUSED
@pytest.mark.parametrize("arch", ["olmoe", "gpt_oss"])
def test_ep_x_cp_moe_family_lora_matches_one_process(arch):
    """gpt-oss runs eager because sinks have no SDPA path."""
    cp = 2
    kw = dict(arch = arch, mode = "lora")
    if arch == "gpt_oss":
        kw["attn"] = "eager"
    ref = _ref(2, **kw)
    if arch != "gpt_oss":
        _needs_expert_lora(ref)
    results = _spawn("train", 2, {"UNSLOTH_EP_SIZE": "2"}, bs = 2, cp = cp, **kw)
    _same_rows(results, ref, what = arch)
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["is_ep"] and res["cp_backend"] == "ulysses", res
        assert res["seen_lengths"] == [SEQ // cp] and res["ulysses_calls"] >= 2, res
        if arch != "gpt_oss":
            experts = [k for k in res["grads"] if "experts" in k and "lora_" in k]
            assert experts and all(res["grads"][k].abs().sum() > 0 for k in experts), (
                arch,
                experts,
            )
        _close(res, ref, what = (arch, rank))


@_FUSED
def test_ep_x_cp_from_the_launch_variables_matches_one_process():
    kw = dict(arch = "qwen3_moe", mode = "lora")
    ref = _ref(2, **kw)
    env = {"UNSLOTH_EP_SIZE": "2", "UNSLOTH_CP_SIZE": "2", "UNSLOTH_CP_BACKEND": "ulysses"}
    results = _spawn("train", 2, env, bs = 2, cp = 2, sft_cp = False, **kw)
    _same_rows(results, ref, what = "env ep2 x cp2")
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert (
            res["is_ep"] and res["cp_backend"] == "ulysses" and res["seen_lengths"] == [SEQ // 2]
        ), res
        _close(res, ref, what = ("env ep2 x cp2", rank))


@_FUSED
def test_ep_x_ring_cp_is_refused():
    env = {"UNSLOTH_EP_SIZE": "2", "UNSLOTH_CP_SIZE": "2", "UNSLOTH_CP_BACKEND": "ring"}
    for res in _spawn("train", 2, env, bs = 2, cp = 2, sft_cp = False, arch = "qwen3_moe", mode = "lora"):
        assert "no supported cell covers it" in (res.get("error") or ""), res.get(
            "error"
        ) or res.get("losses")


def test_unsloth_parallel_ep_with_cp_translates():
    from unsloth.parallel_env import parse_parallel_spec, translate

    out = translate(parse_parallel_spec("ep=2,cp=2"), {"WORLD_SIZE": "2"})
    assert out["UNSLOTH_EP_SIZE"] == "2" and out["UNSLOTH_CP_SIZE"] == "2", out
    out = translate(parse_parallel_spec("ep=2,cp=2"), {"WORLD_SIZE": "4"})
    assert out["UNSLOTH_EP_SIZE"] == "2" and out["UNSLOTH_CP_SIZE"] == "2", out
    with pytest.raises(ValueError, match = "must divide the number of ranks"):
        translate(parse_parallel_spec("ep=4,cp=2"), {"WORLD_SIZE": "2"})
    for flag in ("ep=2,cp=2,pp=2", "ep=2,cp=2,fsdp=1", "ep=2,cp=2,tp=2"):
        with pytest.raises(ValueError, match = "cannot be combined"):
            translate(parse_parallel_spec(flag), {"WORLD_SIZE": "4"})
