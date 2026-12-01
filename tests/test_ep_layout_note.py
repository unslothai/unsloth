# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""ep_size_for / ep_layout_note (models/ep_native.py) over the routed expert counts of the MoE families expert
parallel shards: the picked ep divides the world and the experts with at least 2 per rank and is the largest such;
the rank-0 warning fires exactly when a rank would hold only zero padding experts, and names a layout that
spreads the rows over every rank. CPU only, no model."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))
from unsloth_models_loader import load_models_module  # noqa: E402

epn = load_models_module("ep_native")

# Routed experts per MoE block of real checkpoints of the families tests/test_ep_moe_families_gloo.py covers.
FAMILY_EXPERTS = {
    "mixtral (8x7B, 8x22B)": 8,
    "llama4 (Scout)": 16,
    "llama4 (Maverick)": 128,
    "gpt_oss (20b)": 32,
    "gpt_oss (120b)": 128,
    "qwen2_moe (Qwen1.5-MoE-A2.7B)": 60,
    "qwen2_moe (Qwen2-57B-A14B)": 64,
    "qwen3_moe (30B-A3B, 235B-A22B)": 128,
    "qwen3_next (80B-A3B)": 512,
    "olmoe (1B-7B)": 64,
    "glm4_moe (GLM-4.5-Air)": 128,
    "glm4_moe (GLM-4.5)": 160,
    "deepseek_v3 (V3, R1)": 256,
    "hunyuan_v1_moe (A13B)": 64,
}
WORLDS = (2, 4, 6, 8, 16)


def _idle(
    experts,
    ep,
    per_rank = None,
):
    per = per_rank or max(2, -(-experts // ep))
    return [r for r in range(ep) if min(r * per, experts) == min(r * per + per, experts)]


@pytest.mark.parametrize("family", sorted(FAMILY_EXPERTS))
@pytest.mark.parametrize("world", WORLDS)
def test_picked_ep_divides_world_and_experts_with_two_per_rank(family, world):
    E = FAMILY_EXPERTS[family]
    ep = epn.ep_size_for(E, world)
    valid = [d for d in range(2, world + 1) if world % d == 0 and E % d == 0 and E // d >= 2]
    if not valid:
        assert ep is None
        return
    assert ep == max(valid)
    assert world % ep == 0 and E % ep == 0 and E // ep >= 2
    assert not _idle(E, ep) and epn.ep_layout_note(E, ep, world) is None


@pytest.mark.parametrize("family", sorted(FAMILY_EXPERTS))
@pytest.mark.parametrize("world", WORLDS)
def test_warning_exactly_when_a_rank_holds_only_padding(family, world):
    E = FAMILY_EXPERTS[family]
    for ep in (d for d in range(2, world + 1) if world % d == 0):
        note = epn.ep_layout_note(E, ep, world)
        idle = _idle(E, ep)
        assert (note is not None) == bool(idle), (E, ep, note)
        if note is None:
            continue
        assert f"{len(idle)} of {ep} ranks hold only zero padding experts" in note, note
        best = epn.ep_size_for(E, world)
        if best is not None:
            assert f'"ep={best}"' in note and f"{world // best} replicas" in note, note


def test_mixtral_ep8_names_ep4_with_the_same_bytes():
    note = epn.ep_layout_note(8, 8, 8)
    assert "4 of 8 ranks hold only zero padding experts" in note, note
    assert 'UNSLOTH_PARALLEL="ep=4" (2 replicas of 4 ranks, 2 experts each)' in note, note
    assert "the same expert bytes per rank" in note, note
    assert epn.ep_layout_note(8, 4, 8) is None and epn.ep_size_for(8, 8) == 4


def test_uneven_but_no_idle_rank_is_quiet():
    # Qwen1.5-MoE's 60 at ep=8: 8 per rank, the last rank has 4 real + 4 padding experts, none idle.
    assert epn.ep_layout_note(60, 8, 8) is None
    assert epn.ep_size_for(60, 8) == 4


def test_per_expert_lists_use_their_own_layout():
    # transformers 4.x ModuleList: ceil(E / ep) per rank, no minimum of 2, so 8 experts at ep=8 keep 1 each.
    assert epn.ep_layout_note(8, 8, 8, per_rank = 1) is None
    # 6 at ep=4 keep 2 each: ranks 0-2 hold them, rank 3 none.
    note = epn.ep_layout_note(6, 4, 4, per_rank = 2)
    assert note is not None and "1 of 4 ranks" in note, note


def test_no_divisor_says_so():
    note = epn.ep_layout_note(2, 2, 2)
    assert note is not None and "No expert parallel size divides" in note, note
    assert epn.ep_size_for(2, 2) is None and epn.ep_size_for(3, 2) is None
    assert epn.ep_layout_note(1, 1, 1) is None and epn.ep_layout_note(None, 4, 4) is None


def test_planner_needs_an_ep_that_suits_every_block_count():
    # Blocks routing 8 and 6 experts: ep=4 suits 8 (2 each) but pads 6, so the planner settles on ep=2.
    assert epn.ep_size_for(8, 4) == 4
    assert epn.ep_size_for([8, 6], 4) == 2
    assert epn.ep_size_for((8, 6, 8), 8) == 2
    assert epn.ep_size_for([8, 3], 4) is None and epn.ep_size_for([], 4) is None
    assert epn.ep_size_for([8, "6"], 4) is None


def test_note_names_the_padded_layer_when_the_first_block_is_fine():
    layouts = [
        ("model.layers.0.mlp", 8, 2),  # ep=4: 2 per rank on every rank
        ("model.layers.1.mlp", 6, 2),  # ep=4: 2 per rank on 3 ranks, rank 3 only padding
        ("model.layers.2.mlp", 8, 2),
    ]
    assert epn.ep_layout_note(8, 4, 4, 2) is None  # what the first block alone reports
    note = epn.ep_layout_note_for_blocks(layouts, 4, 4)
    assert note is not None, note
    assert "ep=4 on 6 routed experts keeps 2 per rank" in note, note
    assert "1 of 4 ranks hold only zero padding experts" in note, note
    assert "1 of 3 MoE blocks: model.layers.1.mlp" in note, note
    assert 'UNSLOTH_PARALLEL="ep=2" (2 replicas of 2 ranks' in note, note
    assert "model.layers.0.mlp" not in note
    # every block evenly split: quiet; a single count keeps the old text
    assert epn.ep_layout_note_for_blocks([("a", 8, 2), ("b", 12, 3)], 4, 4) is None
    single = epn.ep_layout_note_for_blocks([("a", 8, 2), ("b", 8, 2)], 8, 8)
    assert single == epn.ep_layout_note(8, 8, 8, 2), single


def test_block_layouts_read_every_sharded_block_in_order():
    import torch

    class Shard:
        def __init__(self, experts, per_rank):
            self.experts, self.per_rank = experts, per_rank

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(3)])
    for i, (e, p) in enumerate([(8, 2), (6, 2), (8, 2)]):
        model.layers[i].__dict__["_unsloth_tp_expert_shard"] = Shard(e, p)
    blocks = [model.layers[2], model.layers[0], model.layers[1]]
    got = epn._ep_block_layouts(model, blocks)
    assert got == [("layers.0", 8, 2), ("layers.1", 6, 2), ("layers.2", 8, 2)], got
    assert "layers.1" in epn.ep_layout_note_for_blocks(got, 4, 4)


def test_no_common_ep_names_every_block_count():
    note = epn.ep_layout_note_for_blocks([("a", 8, 2), ("b", 3, 2)], 4, 4)
    assert (
        note is not None and "both the world size and every MoE block's expert count" in note
    ), note
    assert (
        "No expert parallel size divides both the world size and the expert count"
        in epn.ep_layout_note(3, 4, 4)
    )
