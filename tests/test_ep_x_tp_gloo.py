# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""UNSLOTH_PARALLEL="ep=N,tp=M" (gloo, 4 and 8 CPU ranks): attention, dense layers and the router run tensor parallel over
M ranks, and N data parallel rows of them split the routed experts, so a rank keeps 1 / (N x M) of them. Losses, the
router auxiliary loss, gradients and the saved adapter match one process, with gradient checkpointing and in 4-bit too;
the checkpoint resumes on the same layout, on other layouts and on one process."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _ep_layout_runs import (  # noqa: E402
    _fused_experts,
    _needs_fused_experts,
    _PROBE,
    _close_adapter,
    _router_loss,
    _run,
    _same_adapter,
    _tokenizer,
    _wrapper_fixture,
    kept_rows_change_nothing,
    pytestmark,
)  # noqa: F401

_FAMILY = "qwen3_moe_tp"


@pytest.fixture(scope = "module")
def work(tmp_path_factory):
    torch = pytest.importorskip("torch")
    pytest.importorskip("trl")
    pytest.importorskip("tokenizers")
    import transformers

    out = tmp_path_factory.mktemp("ep_x_tp")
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
        # Every expert gets a token in every step: with per-expert modules (Transformers 4.x) expert parallel skips the
        # step of an expert without one, where one process and FSDP2 step it with a zero gradient.
        num_experts_per_tok = 4,
        decoder_sparse_step = 1,
        mlp_only_layers = [],
        pad_token_id = 0,
        bos_token_id = 1,
        eos_token_id = 2,
        tie_word_embeddings = False,
    )
    transformers.Qwen3MoeForCausalLM(config).save_pretrained(out / _FAMILY)
    _tokenizer(out / _FAMILY, 128)
    (out / "probe.py").write_text(_PROBE)
    return out


@pytest.mark.parametrize(
    "mode, layout, world, dp",
    [
        ("plain", "ep=2,tp=2", 4, 2),
        ("gc", "ep=2,tp=2", 4, 2),
        ("attention", "ep=2,tp=2", 4, 2),
        ("qlora", "ep=2,tp=2", 4, 2),
        # A CPU load has wrappers of its own: here the ones of the GPU loaders run.
        ("loaded", "ep=2,tp=2", 4, 2),
        ("loaded-qlora", "ep=2,tp=2", 4, 2),
        ("plain", "ep=2,dp=4,tp=2", 8, 4),
        # Without clipping the replicas of an expert are only summed right before the optimizer step.
        ("noclip", "ep=2,dp=4,tp=2", 8, 4),
    ],
    ids = [
        "ep2_tp2",
        "ep2_tp2-checkpointing",
        "ep2_tp2-attention",
        "ep2_tp2-4bit",
        "ep2_tp2-gpu_loaders",
        "ep2_tp2-gpu_loaders-4bit",
        "ep2_dp4_tp2",
        "ep2_dp4_tp2-noclip",
    ],
)
def test_matches_one_process(work, mode, layout, world, dp):
    if "qlora" in mode:
        pytest.importorskip("bitsandbytes")
    if "qlora" in mode:
        # One CPU process keeps the experts of a 4-bit load in 16-bit or 32-bit; the same layout with whole experts
        # holds the same codes and rounds the other layers the same way.
        one = _run(work, "whole-qlora", 4, "dp=2,tp=2", mode = "qlora", family = _FAMILY)[0]
    else:
        whole = mode.replace("loaded", "plain")
        one = _run(work, f"one{dp}-{whole}", 1, accumulate = dp, mode = whole, family = _FAMILY)[0]
    ranks = _run(work, f"{layout}-{mode}", world, layout, mode = mode, family = _FAMILY)
    assert one["aux"] == _router_loss() and all(r["aux"] == one["aux"] for r in ranks)
    if "loaded" in mode and _fused_experts():
        assert all(r["cut"] for r in ranks), "every rank read all the experts"
    # 8 experts over 4 ranks: 2 each, whatever tensor parallel does with the other layers.
    for r in ranks:
        held = r["frozen"] if mode == "attention" else r["experts"]
        assert held
        ids = {n.split(".experts.")[1].split(".")[0] for n in held}
        if any(i.isdigit() for i in ids):  # one module per expert (Transformers 4.x)
            assert len(ids) == 2, ids
        else:
            assert mode != "attention" or all(shape[0] == 2 for shape in held.values())
    for r in ranks:
        assert r["loss"] == pytest.approx(one["loss"], abs = 2e-4)
        assert r["norm"] == pytest.approx(one["norm"], rel = 1e-3)
    if "qlora" in mode:
        _close_adapter(work, "whole-qlora", f"{layout}-{mode}")
    else:
        _same_adapter(work, f"one{dp}-{whole}", f"{layout}-{mode}", 5e-4)


def test_a_head_split_by_vocabulary_is_saved_whole(work):
    """save_embedding_layers = True writes the frozen lm_head, which each tensor parallel rank holds a part of."""
    from safetensors.torch import load_file

    _run(work, "vocab", 4, "ep=2,tp=2", mode = "plain-vocab", family = _FAMILY)
    saved = load_file(work / "vocab_embeddings" / "adapter_model.safetensors")
    base = load_file(work / _FAMILY / "model.safetensors")
    heads = [v for k, v in saved.items() if "lm_head" in k]
    assert len(heads) == 1 and heads[0].equal(base["lm_head.weight"])
    assert any("embed_tokens" in k for k in saved)


@pytest.mark.parametrize("mode", ["loaded-logits", "loaded-logits-qlora"], ids = ["16bit", "4bit"])
def test_the_saved_adapter_answers_as_the_trained_model(work, monkeypatch, mode):
    """Losses that look right say nothing about the file: load it in one process and compare logits."""
    if "qlora" in mode:
        pytest.importorskip("bitsandbytes")
        if _fused_experts():
            pytest.skip("one CPU process keeps the fused experts of a 4-bit load in 16-bit")
    kwargs = dict(mode = mode, family = _FAMILY)
    names = {f"ep=2-{mode}": ("ep=2", 2), f"ep=2,tp=2-{mode}": ("ep=2,tp=2", 4)}
    for name, (layout, world) in names.items():
        _run(work, name, world, layout, **kwargs)
    monkeypatch.setenv("TEST_ADAPTERS", ";".join(names))
    one = _run(work, f"one-{mode}", 1, accumulate = 2, **kwargs)[0]
    assert [name for name, _, _ in one["logits"]] == [
        n for n, (_, w) in names.items() for _ in range(w)
    ]
    for name, off, effect in one["logits"]:
        assert off < 1e-5 and effect > 1e-2, (name, off, effect)


@pytest.mark.parametrize(
    "mode", ["gc", "qlora-gc", "attention-gc"], ids = ["experts", "4bit", "attention"]
)
@pytest.mark.parametrize("family", ["gemma4", "qwen4_exp", "qwen4_moe"])
def test_multimodal_families_match_one_process(work, family, mode):
    if "qlora" in mode:
        pytest.importorskip("bitsandbytes")
    _wrapper_fixture(work, family, wide = True)
    kwargs = dict(mode = mode, family = family)
    if "qlora" in mode:  # as above
        one = _run(work, f"{family}-fsdp-{mode}", 2, "fsdp=1", **kwargs)[0]
    else:
        one = _run(work, f"{family}-one-{mode}", 1, accumulate = 2, **kwargs)[0]
    ranks = _run(work, f"{family}-{mode}", 4, "ep=2,tp=2", **kwargs)
    assert all(r["experts"] or r["frozen"] for r in ranks)
    # 4-bit experts compute in bfloat16: rounding moves the later losses of the small Gemma 4.
    rounding = family == "gemma4" and "qlora" in mode
    for r in ranks:
        assert r["loss"][0] == pytest.approx(one["loss"][0], abs = 5e-4 if rounding else 1e-4)
        assert r["loss"] == pytest.approx(one["loss"], abs = 1e-2 if rounding else 2e-4)
    if "qlora" not in mode:
        assert all(r["norm"][0] == pytest.approx(one["norm"][0], rel = 1e-3) for r in ranks)
        _same_adapter(
            work, f"{family}-one-{mode}", f"{family}-{mode}", 2e-3
        )  # AdamW scales up rounding noise


@pytest.mark.parametrize(
    "name, world, layout, accumulate",
    [
        ("same", 4, "ep=2,tp=2", 1),
        ("tp_dp", 4, "dp=2,tp=2", 1),
        ("ep_only", 2, "ep=2", 1),
        ("one", 1, None, 2),
    ],
    ids = ["same", "dp2_tp2", "ep2", "one_process"],
)
def test_checkpoint_resumes_on_other_layouts(work, name, world, layout, accumulate):
    kwargs = dict(family = _FAMILY)
    one = _run(work, "one2-plain", 1, accumulate = 2, **kwargs)[0]
    _run(work, "ep=2,tp=2-plain", 4, "ep=2,tp=2", **kwargs)
    saved = work / "ep=2,tp=2-plain" / "checkpoint-2"
    resumed = _run(work, f"resumed-{name}", world, layout, accumulate, resume = saved, **kwargs)[0]
    assert resumed["loss"][-2:] == pytest.approx(one["loss"][-2:], abs = 2e-4)
    _same_adapter(work, "one2-plain", f"resumed-{name}", 5e-4)


@pytest.mark.parametrize(
    "spec, world, match",
    [
        ("ep=2,tp=2,cp=2", "8", "both tp=2 and cp=2"),
        ("ep=2,tp=2,fsdp=1", "4", "both tp=2 and fsdp=1"),
        ("ep=2,pp=2,tp=2", "8", "cannot be combined with pp=2"),
        ("ep=4,tp=2", "4", "must divide the number of ranks"),
        ("ep=2,tp=3", "4", "must divide the number of ranks"),
    ],
)
def test_refused_at_launch(spec, world, match):
    from unsloth import parallel_env as pe
    with pytest.raises(ValueError, match = match):
        pe.translate(pe.parse_parallel_spec(spec), {"WORLD_SIZE": world})


def test_rows_kept_for_the_recompute_change_nothing(work):
    kept_rows_change_nothing(work, "ep=2,tp=2", _FAMILY)


def test_rows_are_kept_by_default_after_the_first_step(work):
    """Every layer keeps its rows once a step has shown the free memory, and the numbers stay the same."""
    _needs_fused_experts()
    sent = _run(work, "ep=2,tp=2-gc", 4, "ep=2,tp=2", mode = "gc", family = _FAMILY)
    auto = _run(work, "ep=2,tp=2-gc-auto", 4, "ep=2,tp=2", mode = "gc-auto", family = _FAMILY)
    for a, b in zip(auto, sent):
        assert a["kept"] == {"kept": 2 * 3, "reused": 2 * 3}  # layers x the steps after the first
        assert a["loss"] == b["loss"] and a["norm"] == b["norm"]


def test_a_token_part_and_its_inverse():
    from unsloth.models import ep_native as epn
    for rows in (0, 1, 7, 8):
        parts = [epn._tp_part(rows, (None, r, 4)) for r in range(4)]
        assert [i for p in parts for i in range(rows)[p]] == list(range(rows))


def test_experts_that_are_the_layers_own_child_are_left_to_expert_parallel(monkeypatch):
    """Gemma 4: the plan's block is the experts' LoRA wrapper. A GPU load cut its 4-bit stacks for expert parallel
    already, and tensor parallel refused them."""
    torch = pytest.importorskip("torch")
    from unsloth.models import tp_native as tpn

    def experts():
        wrapper, stack = torch.nn.Module(), torch.nn.Module()
        stack.down_proj = torch.nn.Parameter(torch.zeros(4, 2, 2))
        wrapper.base_layer, wrapper.lora_A = stack, torch.nn.Linear(2, 2)
        return wrapper

    layer, block, dense = torch.nn.Module(), torch.nn.Module(), torch.nn.Linear(2, 2)
    layer.experts, block.experts = experts(), experts()
    model = torch.nn.ModuleList([layer, block, dense])
    monkeypatch.setattr(tpn, "_expert_parallel_takes", lambda b, ranks: "experts" in b._modules)
    taken, owned, _ = tpn._left_to_expert_parallel(model, [layer.experts, block, dense], 4)
    assert taken == [layer.experts, block]
    assert owned == {id(p) for m in (layer, block) for p in m.parameters()}
