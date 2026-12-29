# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Loads tiny models with Unsloth and generates a left-padded batch with and without its mask."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
from test_trl_fake_train_cpu import _cpu_only_torch, _require_stack  # noqa: E402, F401
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

# conftest undoes the harness's spoof after the first file that loads it.
_spoof.apply()


@pytest.mark.parametrize("name", ["tiny-Gemma2ForCausalLM", "tiny-LlamaForCausalLM-3.2"])
def test_ids_alone_give_the_answers_of_ids_with_a_mask(name):
    from unsloth import FastModel

    model, tokenizer = FastModel.from_pretrained(
        f"trl-internal-testing/{name}",
        load_in_4bit = False,
        dtype = torch.float32,
        max_seq_length = 256,
        device_map = {"": "cpu"},
        use_gradient_checkpointing = False,
    )
    FastModel.for_inference(model)
    tokenizer.padding_side = "left"
    batch = tokenizer(
        ["Hi", "What is the capital of France, and why?"], padding = True, return_tensors = "pt"
    )
    pad, eos = model.generation_config.pad_token_id, model.generation_config.eos_token_id
    assert pad not in (eos if isinstance(eos, list) else [eos])
    assert (batch["input_ids"][0, 0] == pad) and not batch["attention_mask"][0, 0]
    options = dict(
        do_sample = False, max_new_tokens = 4, output_logits = True, return_dict_in_generate = True
    )
    alone = model.generate(input_ids = batch["input_ids"], **options)
    masked = model.generate(**batch, **options)
    assert torch.equal(alone.sequences, masked.sequences)
    assert all(torch.equal(a, b) for a, b in zip(alone.logits, masked.logits))

    # Some models name an ordinary token as their pad, while the tokenizer pads with another one.
    model.generation_config.pad_token_id = 1000
    again = model.generate(input_ids = batch["input_ids"], **options)
    assert torch.equal(again.sequences, masked.sequences)
    start = batch["input_ids"].shape[1]
    first = masked.sequences[0, start].item()
    ended = model.generate(**batch, do_sample = False, max_new_tokens = 4, eos_token_id = [first])
    assert ended[0, start:].tolist() == [first] + [tokenizer.pad_token_id] * 3
