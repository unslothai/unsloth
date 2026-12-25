# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Every UNSLOTH_PARALLEL layout, and every pair, through the from_pretrained / get_peft_model wrappers of the GPU loaders.
A CPU load has wrappers of its own, so the other gloo tests never run these."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _ep_layout_runs import (  # noqa: E402
    _PROBE,
    _fused_experts,
    _launch,
    _run,
    _same_adapter,
    _tokenizer,
    pytestmark,
)  # noqa: F401

_LAYOUTS = {  # layout: (processes, rows of data parallel ranks)
    "dp=2": (2, 2),
    "tp=2": (2, 1),
    "cp=2": (2, 1),
    "ep=2": (2, 2),
    "pp=2": (2, 1),
    "fsdp=1": (2, 2),
    "dp=2,tp=2": (4, 2),
    "dp=2,cp=2": (4, 2),
    "dp=2,pp=2": (4, 2),
    "ep=2,dp=4": (4, 4),
    "ep=2,tp=2": (4, 2),
    "ep=2,cp=2": (4, 2),
    "ep=2,fsdp=1": (2, 2),
    "pp=2,tp=2": (4, 1),
    "tp=2,cp=2": (4, 1),
    "dp=2,tp=2,fsdp=1": (4, 2),
    "dp=2,cp=2,fsdp=1": (4, 2),
    "dp=2,pp=2,fsdp=1": (4, 2),
}
_REFUSED = {"ep=2,pp=2": 4, "pp=2,cp=2": 4}


@pytest.fixture(scope = "module")
def work(tmp_path_factory):
    import torch
    import transformers

    out = tmp_path_factory.mktemp("layouts")
    shape = dict(
        vocab_size = 128,
        hidden_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        pad_token_id = 0,
        bos_token_id = 1,
        eos_token_id = 2,
        tie_word_embeddings = False,
    )
    torch.manual_seed(191)
    moe = transformers.Qwen3MoeConfig(
        **shape,
        intermediate_size = 128,
        moe_intermediate_size = 256,
        num_experts = 4,
        num_experts_per_tok = 2,
        decoder_sparse_step = 1,
        mlp_only_layers = [],
    )
    transformers.Qwen3MoeForCausalLM(moe).save_pretrained(out / "moe")
    dense = transformers.Qwen3Config(**shape, intermediate_size = 128)
    transformers.Qwen3ForCausalLM(dense).save_pretrained(out / "dense")
    for name in ("moe", "dense"):
        _tokenizer(out / name, 128)
    (out / "probe.py").write_text(_PROBE)
    return out


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_matches_one_process(work, layout):
    if "ep=" in layout and not _fused_experts():
        pytest.skip("fused expert stacks (transformers >= 5)")
    family = "moe" if "ep=" in layout else "dense"
    world, rows = _LAYOUTS[layout]
    one = _run(work, f"{family}-{rows}", 1, accumulate = rows, mode = "loaded-noaux", family = family)[0]
    ranks = _run(work, layout, world, layout, mode = "loaded-noaux", family = family)
    size = {k: int(v) for k, v in (part.split("=") for part in layout.split(","))}
    for r in ranks:
        # The layout ran, and tensor / expert parallel were set up by the loaders' wrappers.
        assert r["wrapped"] == ["tp" in size and "pp" not in size, "ep" in size]
        assert r["stages"] == size.get("pp", 1) and r["fsdp"] == ("fsdp" in size)
        if "pp" not in size:  # a later stage does not hold the first layer
            assert r["tokens"] == [12 // size.get("cp", 1)]
        assert r["loss"] == pytest.approx(one["loss"], abs = 2e-4)
        assert r["norm"] == pytest.approx(one["norm"], rel = 1e-3)
        assert not ("ep=" in layout and "dp=4" not in layout) or r["cut"], "every expert was read"
    _same_adapter(work, f"{family}-{rows}", layout, 5e-4)


@pytest.mark.parametrize("layout", _REFUSED)
def test_a_refused_pair_says_so(work, layout):
    codes, text = _launch(
        work,
        f"no-{layout}",
        _REFUSED[layout],
        layout,
        [f"no-{layout}", "1", "-", "loaded-noaux", "moe"],
    )
    assert any(codes) and "Unsloth:" in text and "ImportError" not in text, text
