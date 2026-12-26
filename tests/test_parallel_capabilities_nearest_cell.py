# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import dataclasses
import importlib.util
import os
import sys

import pytest

_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "unsloth",
    "parallel_capabilities.py",
)
_spec = importlib.util.spec_from_file_location("_nearest_cell_caps", _PATH)
caps = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = caps
_spec.loader.exec_module(caps)


def test_moe_pipeline_refusal_names_the_same_family_and_layout():
    query = caps.Query(
        trainer = "sft",
        family = "gpt_oss",
        attention = "eager",
        torch = (2, 14),
        pp = 2,
        pp_schedule = "1f1b",
        moe = True,
        expert_lora = True,
        compile = "block",
    )
    with pytest.raises(NotImplementedError) as refusal:
        caps.check(query)
    message = str(refusal.value)
    first = message.split("nearest: ", 1)[1].split("; ", 1)[0]
    assert first.startswith("'MoE gpt_oss x lora+experts x aux off x pp"), message
    assert "compile='block' (supported: eager)" in first, message
    assert "Inkling" not in message, message


def test_context_x_tensor_parallel_refusal_names_the_cp_x_tp_cell():
    query = caps.Query(
        trainer = "sft", family = "mistral", torch = (2, 14), tp = 2, cp = 2, cp_backend = "ulysses"
    )
    message = caps.cell_status(query)[1]
    first = message.split("nearest: ", 1)[1].split("; ", 1)[0]
    assert first.startswith("'cp x tp (DDP dp), eager' differs in family='mistral'"), message


def test_only_cells_with_evidence_are_named():
    query = caps.Query(trainer = "sft", family = "unknown_moe", torch = (2, 14), pp = 2, moe = True)
    message = caps.cell_status(query)[1]
    unproven = {c.name for c in caps.CELLS if c.missing()} - {
        c.name for c in caps.CELLS if not c.missing()
    }
    assert not any(repr(name) in message for name in unproven), message


def test_a_named_cell_that_needs_a_newer_torch_says_so():
    query = caps.Query(
        trainer = "sft",
        family = "qwen3_moe",
        torch = (2, 10),
        cp = 4,
        cp_backend = "ulysses",
        moe = True,
        compile = "block",
    )
    message = caps.cell_status(query)[1]
    named = [
        part
        for part in message.split("nearest: ", 1)[1].split("; ")
        if "block compile' differs in" in part
    ]
    assert named and all("(supported: 2.13+)" in part for part in named), message
    message = caps.cell_status(dataclasses.replace(query, cp = 2))[1]
    assert "is proven on torch >= 2.13 only (torch 2.10 < 2.13)" in message, message


@pytest.mark.parametrize(
    "trainer, words", [("sft", "use_gradient_checkpointing = True"), ("dpo", "SFTTrainer")]
)
def test_a_refusal_names_the_checkpointing_that_runs(trainer, words):
    query = caps.Query(
        trainer = trainer,
        family = "deepseek_v3",
        moe = True,
        memory = "unsloth_offload",
        loss = "standard" if trainer == "sft" else "fused_rl",
        cp = 2,
        cp_backend = "ulysses",
        torch = (2, 14),
    )
    with pytest.raises(NotImplementedError) as refused:
        caps.check(query)
    sentence = str(refused.value).split(". Details:")[0]
    assert "it runs with" in sentence and words in sentence, sentence
    assert "use_gradient_checkpointing = True" in sentence, sentence
    caps.check(dataclasses.replace(query, trainer = "sft", loss = "standard", memory = "gc"))
