# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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


def _model(
    rows = ROWS,
    hidden = HIDDEN,
    both = False,
):
    torch.manual_seed(0)
    base = LlamaForCausalLM(
        LlamaConfig(
            vocab_size = 64,
            hidden_size = hidden,
            intermediate_size = 512,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            num_key_value_heads = 2,
            tie_word_embeddings = False,
        )
    )
    indices = list(range(64 - rows, 64))
    config = peft.LoraConfig(
        r = ROWS,
        lora_alpha = ROWS,
        target_modules = ["q_proj", "v_proj"],
        trainable_token_indices = {"embed_tokens": indices, "lm_head": indices} if both else indices,
        init_lora_weights = False,
    )
    return peft.get_peft_model(base, config)


@pytest.mark.parametrize("both", [False, True])
def test_optimizer_metadata_does_not_merge_sharded_token_rows(monkeypatch, both):
    from unsloth.optimizers import muon

    model = _model(both = both)
    head = model.get_output_embeddings()

    def unexpected_merge(*args, **kwargs):
        pytest.fail("optimizer lookup must not merge token rows outside FSDP2 forward")

    for module in (model.get_input_embeddings(), head):
        if hasattr(module, "token_adapter"):
            monkeypatch.setattr(module.token_adapter, "get_merged_weights", unexpected_merge)

    assert A.embedding_numels(model) == (64 * HIDDEN, 64 * HIDDEN)
    assert muon._embedding_weight_ids(model) == (set() if both else {id(head.weight)})
    rows = A._token_row_ids(model)
    assert len(rows) == (2 if both else 1)
    assert rows <= muon._adamw_only_ids(model)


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
        (None, 4),  # CPU default; CUDA defaults to 8-bit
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
    ids[:, ::3] = 64 - ROWS + 3
    model(input_ids = ids, labels = ids).loss.backward()
    optimizer.step()

    assert [len(g["params"]) for g in optimizer.param_groups] == sizes
    assert all(_state_bits(optimizer, p) == bits for p in rows), [
        _state_bits(optimizer, p) for p in rows
    ]
    assert all(_state_bits(optimizer, p) == 4 for p in lora)

    from unsloth.optimizers.state_size import state_bytes_fn

    price = state_bytes_fn("adamw_4bit_unsloth", model, args)
    # use_cpu fixes the CPU default even where CUDA is visible.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    price_cuda_host = state_bytes_fn("adamw_4bit_unsloth", model, args)
    monkeypatch.undo()
    for p in rows + lora:
        assert price_cuda_host(p) == price(p)
        actual = sum(
            v.numel() * v.element_size()
            for k, v in optimizer.state[p].items()
            if torch.is_tensor(v) and k != "step"
        )
        assert price(p) == actual, (price(p), actual, _state_bits(optimizer, p))

    state = optimizer.state_dict()
    again = cls([{**g, "params": list(g["params"])} for g in groups], **kwargs)
    again.load_state_dict(state)
    assert all(_state_bits(again, p) == bits for p in rows)
    for p in rows + lora:
        for key, value in optimizer.state[p].items():
            if torch.is_tensor(value):
                assert torch.equal(value, again.state[p][key]), key


def _build(model, optim_args):
    args = UnslothTrainingArguments(
        output_dir = "unused",
        optim = "adamw_4bit_unsloth",
        optim_args = optim_args,
        report_to = "none",
        use_cpu = True,
    )
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    rows = [p for n, p in named if "trainable_tokens_delta" in n]
    others = [p for n, p in named if "trainable_tokens_delta" not in n]
    cls, kwargs = Trainer.get_optimizer_cls_and_kwargs(args, model)
    return args, rows, others, cls([{"params": others}, {"params": rows}], **kwargs)


def _step(model, optimizer):
    ids = torch.randint(0, 64, (2, 12))
    ids[:, ::3] = 63
    model(input_ids = ids, labels = ids).loss.backward()
    optimizer.step()


@pytest.mark.parametrize("optim_args", ["embedding_bits=8", "embedding_bits=32"])
def test_rows_too_small_for_4bit_keep_fp32_state(optim_args, monkeypatch):
    monkeypatch.delenv("UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS", raising = False)
    model = _model(rows = 1)  # 256 elements: under the 4-bit threshold, fp32 on main
    args, rows, _, optimizer = _build(model, optim_args)
    _step(model, optimizer)
    assert [_state_bits(optimizer, p) for p in rows] == [32]
    from unsloth.optimizers.state_size import state_bytes_fn

    price = state_bytes_fn("adamw_4bit_unsloth", model, args)
    assert price(rows[0]) == 8 * rows[0].numel()


def test_rows_survive_a_positional_parameter_swap(monkeypatch):
    # accelerate's FSDP2 prepare replaces each optimizer parameter in place after the optimizer is built.
    monkeypatch.delenv("UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS", raising = False)
    model = _model()
    _, rows, _, optimizer = _build(model, "embedding_bits=8")
    swapped = {}
    for group in optimizer.param_groups:
        fresh = [torch.nn.Parameter(p.detach().clone()) for p in group["params"]]
        swapped.update({id(p): q for p, q in zip(group["params"], fresh)})
        group["params"] = fresh
    del model
    from unsloth.models.fsdp2 import _localize_or_refuse_bnb

    _localize_or_refuse_bnb([optimizer])  # Unsloth's hook after accelerate's _prepare_fsdp2
    for group in optimizer.param_groups:
        for p in group["params"]:
            p.grad = torch.randn_like(p)
    optimizer.step()
    new_rows = [swapped[id(p)] for p in rows]
    assert all(_state_bits(optimizer, p) == 8 for p in new_rows)
    others = [p for p in optimizer.param_groups[0]["params"] if p.numel() == ROWS * HIDDEN]
    assert others and all(_state_bits(optimizer, p) == 4 for p in others)


def test_parallel_auto_prices_promoted_rows(monkeypatch):
    monkeypatch.delenv("UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS", raising = False)
    from unsloth import parallel_auto as P

    model = _model()
    args, rows, others, _ = _build(model, "embedding_bits=32")
    per = P._adamw_4bit_row_bytes(args, model, "adamw_4bit_unsloth")
    assert per == {id(p): 8.0 for p in rows}
    assert P._adamw_4bit_row_bytes(args, model, "adamw_8bit") == {}
    args4, _, _, _ = _build(model, "embedding_bits=4")
    assert P._adamw_4bit_row_bytes(args4, model, "adamw_4bit_unsloth") == {}


def test_rows_keep_their_bits_in_subset_steps(monkeypatch):
    # auto_fit's in-backward tier steps one batch at a time through a temporary one-group param_groups.
    monkeypatch.delenv("UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS", raising = False)
    model = _model()
    _, rows, others, optimizer = _build(model, "embedding_bits=8")
    for p in rows + others:
        p.grad = torch.randn_like(p)
    groups = optimizer.param_groups
    try:
        for gi, batch in ((1, rows[::-1]), (0, others[::-1])):
            optimizer.param_groups = [dict(groups[gi], params = batch)]
            optimizer.step()
    finally:
        optimizer.param_groups = groups
    assert all(_state_bits(optimizer, p) == 8 for p in rows)
    lora = [p for p in others if p.numel() == ROWS * HIDDEN]
    assert lora and all(_state_bits(optimizer, p) == 4 for p in lora)


def test_rows_after_a_tiled_weight_keep_their_bits(monkeypatch):
    # State offload replaces a float32-state weight in its group with element-range views (_tile_in).
    monkeypatch.delenv("UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS", raising = False)
    model = _model()
    _, rows, others, optimizer = _build(model, "embedding_bits=8")
    big = others[0]
    optimizer.param_groups[1]["params"] = [big] + rows
    optimizer.param_groups[0]["params"] = others[1:]
    for p in rows + others:
        p.grad = torch.randn_like(p)
    flat_p, flat_g = big.detach().view(-1), big.grad.view(-1)
    views = []
    for a, b in ((0, big.numel() // 2), (big.numel() // 2, big.numel())):
        v = flat_p[a:b]
        v.grad = flat_g[a:b]
        v._unsloth_flat_offset, v._unsloth_flat_origin = a, big
        views.append(v)
    optimizer.param_groups[1]["params"] = views + rows
    optimizer.step()
    assert all(_state_bits(optimizer, p) == 8 for p in rows)


def _embedding_lora_model():
    torch.manual_seed(0)
    base = LlamaForCausalLM(
        LlamaConfig(
            vocab_size = 256,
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
        target_modules = ["q_proj", "v_proj", "embed_tokens"],
        init_lora_weights = False,
    )
    return peft.get_peft_model(base, config)


@pytest.mark.parametrize(
    "optim_args, env, bits",
    [
        ("embedding_bits=8", None, 8),
        ("embedding_bits=32", None, 32),
        ("embedding_32bit=True", None, 32),
        (None, "8", 8),
        ("embedding_bits=4", None, 4),
        (None, None, 4),  # unasked: LoRA factors keep 4-bit state
    ],
)
def test_input_embedding_lora_factors_take_the_requested_bits(optim_args, env, bits, monkeypatch):
    if env is None:
        monkeypatch.delenv("UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS", env)
    model = _embedding_lora_model()
    args = UnslothTrainingArguments(
        output_dir = "unused",
        optim = "adamw_4bit_unsloth",
        optim_args = optim_args,
        report_to = "none",
        use_cpu = True,
    )
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    factors = [p for n, p in named if "lora_embedding_" in n]
    lora = [p for n, p in named if "lora_" in n and "lora_embedding_" not in n]
    assert len(factors) == 2 and all(p.numel() == ROWS * HIDDEN for p in factors)
    assert lora and all(p.numel() == ROWS * HIDDEN for p in lora)

    cls, kwargs = Trainer.get_optimizer_cls_and_kwargs(args, model)
    groups = [{"params": [p for _, p in named], "weight_decay": 0.0}]
    optimizer = cls(groups, **kwargs)
    ids = torch.randint(0, 256, (2, 12))
    model(input_ids = ids, labels = ids).loss.backward()
    optimizer.step()

    assert [_state_bits(optimizer, p) for p in factors] == [bits, bits]
    assert all(_state_bits(optimizer, p) == 4 for p in lora)

    from unsloth.optimizers.state_size import state_bytes_fn

    price = state_bytes_fn("adamw_4bit_unsloth", model, args)
    for p in factors + lora:
        actual = sum(
            v.numel() * v.element_size()
            for k, v in optimizer.state[p].items()
            if torch.is_tensor(v) and k != "step"
        )
        assert price(p) == actual, (price(p), actual, _state_bits(optimizer, p))

    from unsloth import parallel_auto as P

    per = P._adamw_4bit_row_bytes(args, model, "adamw_4bit_unsloth")
    assert set(per) == ({id(p) for p in factors} if bits != 4 else set())
