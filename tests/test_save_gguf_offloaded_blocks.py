# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Quantized-export offload with packed GGUF blocks in host RAM next to their int8 codes: the dispatch snapshot and
the single-device check place those blocks on their GPU (helpers extracted from save.py with ast)."""

import ast
import os

import torch
from torch import nn

SAVE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "save.py"
)
SRC = open(SAVE, encoding = "utf-8").read()


def _functions(*names):
    ns = {"torch": torch, "_ACCELERATE_MOVE_GUARDS": ()}
    for node in ast.parse(SRC).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(ast.get_source_segment(SRC, node), ns)
    return ns


def _model():
    model = nn.Module()
    model.embed = nn.Linear(2, 2)
    model.proj = nn.Module()
    model.proj.weight_packed = nn.Parameter(
        torch.zeros(2, 2, dtype = torch.uint8), requires_grad = False
    )
    model.proj.__dict__["_unsloth_gguf_packed_home"] = torch.device("cuda", 0)
    return model


def test_dispatch_snapshot_places_offloaded_blocks_on_their_gpu():
    ns = _functions("_snapshot_dispatch_state")
    places = ns["_snapshot_dispatch_state"](_model())[1]
    assert places["proj.weight_packed"] == torch.device("cuda", 0)
    assert places["embed.weight"] == torch.device("cpu")


def test_offloaded_blocks_count_on_their_gpu():
    ns = _functions("_parameter_homes")
    model = _model()
    assert set(ns["_parameter_homes"](model)) == {torch.device("cpu"), torch.device("cuda", 0)}
    del model.embed
    assert ns["_parameter_homes"](model) == [torch.device("cuda", 0)]
