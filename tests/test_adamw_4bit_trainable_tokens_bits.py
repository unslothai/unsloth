# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""optim = "adamw_4bit_unsloth" with PEFT trainable_token_indices: the replacement rows
(trainable_tokens_delta) take the requested embedding state precision (embedding_bits = 8 / 32), not 4-bit.
LoRA tensors with the same element count keep 4-bit state and the Trainer's param groups keep their layout."""

import pytest
import torch

peft = pytest.importorskip("peft")
from transformers import LlamaConfig, LlamaForCausalLM, Trainer

from unsloth.optimizers import adamw_4bit as A
from unsloth.trainer import UnslothTrainingArguments

ROWS, HIDDEN = (
    16,
    256,
)  # 16 x 256 = 4096 elements: the 4-bit threshold, and the LoRA A / B size at r = 16


def _model():
    torch.manual_seed(0)
    base = LlamaForCausalLM(
        LlamaConfig(
            vocab_size = 64,
            hidden_size = HIDDEN,
            intermediate_size = 512,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            num_key_value_heads = 2,
            tie_word_embeddings = False,
        )
    )
    config = peft.LoraConfig(
        r = ROWS,
        lora_alpha = ROWS,
        target_modules = ["q_proj", "v_proj"],
        trainable_token_indices = list(range(64 - ROWS, 64)),
        init_lora_weights = False,
    )
    return peft.get_peft_model(base, config)


def _state_bits(optimizer, p):
    st = optimizer.state[p]
    saved = A._saved_bits(st)
    if saved is not None:
        return saved
    assert (
        "exp_avg" in st
        or "m" in st
        or any(
            v.dtype == torch.float32 and v.shape == p.shape
            for v in st.values()
            if torch.is_tensor(v)
        )
    ), list(st)
    return 32


@pytest.mark.parametrize(
    "optim_args, bits",
    [
        ("embedding_bits=8", 8),
        ("embedding_bits=32", 32),
        ("embedding_32bit=True", 32),
        ("embedding_bits=4", 4),
        (None, 4),  # unasked on CPU: embeddings keep 4-bit state
    ],
)
def test_trainable_token_rows_take_the_embedding_state_bits(optim_args, bits, monkeypatch):
    monkeypatch.delenv("UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS", raising = False)
    model = _model()
    args = UnslothTrainingArguments(
        output_dir = "unused",
        optim = "adamw_4bit_unsloth",
        optim_args = optim_args,
        report_to = "none",
        use_cpu = True,
    )
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    rows = [p for n, p in named if "trainable_tokens_delta" in n]
    lora = [p for n, p in named if "lora_" in n]
    assert rows and all(p.numel() == ROWS * HIDDEN for p in rows)
    assert lora and all(p.numel() == ROWS * HIDDEN for p in lora)

    cls, kwargs = Trainer.get_optimizer_cls_and_kwargs(args, model)
    groups = [{"params": lora, "weight_decay": 0.01}, {"params": rows, "weight_decay": 0.0}]
    sizes = [len(g["params"]) for g in groups]
    optimizer = cls(groups, **kwargs)
    ids = torch.randint(0, 64, (2, 12))
    ids[:, ::3] = 64 - ROWS + 3  # the batch reaches a trainable row
    model(input_ids = ids, labels = ids).loss.backward()
    optimizer.step()

    assert [len(g["params"]) for g in optimizer.param_groups] == sizes
    assert all(_state_bits(optimizer, p) == bits for p in rows), [
        _state_bits(optimizer, p) for p in rows
    ]
    assert all(_state_bits(optimizer, p) == 4 for p in lora)

    # The state size planner prices the rows at the precision they actually got.
    from unsloth.optimizers.state_size import state_bytes_fn

    price = state_bytes_fn("adamw_4bit_unsloth", model, args)
    for p in rows + lora:
        actual = sum(
            v.numel() * v.element_size()
            for k, v in optimizer.state[p].items()
            if torch.is_tensor(v) and k != "step"
        )
        assert price(p) == actual, (price(p), actual, _state_bits(optimizer, p))

    # Reload keeps the layout: a fresh optimizer reads the state back bitwise.
    state = optimizer.state_dict()
    again = cls([{**g, "params": list(g["params"])} for g in groups], **kwargs)
    again.load_state_dict(state)
    assert all(_state_bits(again, p) == bits for p in rows)
    for p in rows + lora:
        for key, value in optimizer.state[p].items():
            if torch.is_tensor(value):
                assert torch.equal(value, again.state[p][key]), key
