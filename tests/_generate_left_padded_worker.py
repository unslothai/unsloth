# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
from test_trl_fake_train_cpu import _cpu_only_torch, _require_stack  # noqa: E402, F401
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

# Runs in its own process, which does not inherit a spoof: apply it here.
_spoof.apply()


def _save(family, folder):
    """Built here: the Hub refuses requests of busy CI machines (429)."""
    import transformers
    from tokenizers import Tokenizer, models, pre_tokenizers

    size = dict(vocab_size = 64, hidden_size = 8, intermediate_size = 32, num_hidden_layers = 2)
    size.update(num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8)
    size.update(bos_token_id = 2, max_position_embeddings = 8192)
    if family == "gemma2":
        kind = transformers.Gemma2ForCausalLM
        config = transformers.Gemma2Config(
            **size, eos_token_id = [1, 3], pad_token_id = 0, query_pre_attn_scalar = 8
        )
        pad, names = "<pad>", dict(pad_token = "<pad>")
    else:
        # Llama 3.2 names no padding token; Unsloth takes the spare one of its vocabulary.
        kind = transformers.LlamaForCausalLM
        config = transformers.LlamaConfig(**size, eos_token_id = [1, 3], tie_word_embeddings = True)
        pad = "<|finetune_right_pad_id|>"
        names = dict(additional_special_tokens = [pad])
    torch.manual_seed(0)
    kind(config).save_pretrained(folder)
    words = [pad, "<eos>", "<bos>", "<turn>", "<unk>"]
    words += "Hi What is the capital of France , and why ?".split()
    words += [f"t{i}" for i in range(len(words), 64)]
    tokens = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token = "<unk>"))
    tokens.pre_tokenizer = pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object = tokens,
        bos_token = "<bos>",
        eos_token = "<eos>",
        unk_token = "<unk>",
        **names,
    ).save_pretrained(folder)


@pytest.mark.parametrize("family", ["gemma2", "llama3.2"])
def test_ids_alone_give_the_answers_of_ids_with_a_mask(family, tmp_path):
    from unsloth import FastModel

    _save(family, tmp_path)
    model, tokenizer = FastModel.from_pretrained(
        str(tmp_path),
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

    model.generation_config.pad_token_id = 60
    again = model.generate(input_ids = batch["input_ids"], **options)
    assert torch.equal(again.sequences, masked.sequences)
    start = batch["input_ids"].shape[1]
    first = masked.sequences[0, start].item()
    ended = model.generate(**batch, do_sample = False, max_new_tokens = 4, eos_token_id = [first])
    assert ended[0, start:].tolist() == [first] + [tokenizer.pad_token_id] * 3
