# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A direct packed call (no use_cache=False) must keep documents apart: a cache makes transformers drop the
per-document mask. Unpacked and generation calls stay as they were."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

try:
    import unsloth.utils.packing as packing_module
except ImportError:
    pytest.skip(
        reason = "unsloth.utils.packing cannot import on this host (no supported accelerator)",
        allow_module_level = True,
    )

from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

DOCS = [[5 + (i * 7 + j * 3) % 100 for j in range(n)] for i, n in enumerate([7, 11, 9])]


def _tiny():
    config = transformers.LlamaConfig(
        vocab_size = 128,
        max_position_embeddings = 64,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        use_cache = True,
    )
    torch.manual_seed(0)
    return transformers.AutoModelForCausalLM.from_config(
        config, torch_dtype = torch.float32, attn_implementation = "sdpa"
    )


def _packed_inputs(model):
    trainer = SimpleNamespace(
        data_collator = DataCollatorForLanguageModeling(pad_token_id = 0, padding_free = True),
        args = SimpleNamespace(remove_unused_columns = True),
    )
    packing_module.enable_padding_free_metadata(model, trainer)
    batch = trainer.data_collator([{"input_ids": d} for d in DOCS])
    assert "packed_seq_lengths" in batch
    return {k: batch[k] for k in ("input_ids", "position_ids", "packed_seq_lengths")}


def _per_document_errors(model, inputs, **kw):
    errors, offset = [], 0
    with torch.no_grad():
        packed = model(**inputs, **kw).logits[0]
        for doc in DOCS:
            alone = model(input_ids = torch.tensor([doc]), use_cache = False).logits[0]
            errors.append((packed[offset : offset + len(doc)] - alone).abs().max().item())
            offset += len(doc)
    return errors


@pytest.mark.parametrize("training", [True, False])
def test_direct_packed_call_keeps_documents_apart(training):
    model = _tiny()
    inputs = _packed_inputs(model)
    model.train(training)
    errors = _per_document_errors(model, inputs)
    assert max(errors) < 1e-4, errors
    # The explicit form trainers use stays exact too.
    assert max(_per_document_errors(model, inputs, use_cache = False)) < 1e-4


def test_packed_training_forward_drops_an_explicit_cache():
    model = _tiny()
    inputs = _packed_inputs(model)
    model.train()
    errors = _per_document_errors(model, inputs, use_cache = True)
    assert max(errors) < 1e-4, errors


def test_hook_only_touches_packed_calls():
    hook = packing_module._packed_forward_no_cache
    train, infer = SimpleNamespace(training = True), SimpleNamespace(training = False)
    assert hook(train, (), {"input_ids": 1}) is None
    assert hook(train, (), {"input_ids": 1, "use_cache": True}) is None
    assert hook(infer, (), {"packed_seq_lengths": 1, "use_cache": True}) is None
    assert hook(train, (), {"packed_seq_lengths": 1, "use_cache": False}) is None
    for module, kw in (
        (infer, {}),
        (train, {}),
        (train, {"use_cache": True}),
        (infer, {"use_cache": None}),
    ):
        _, out = hook(module, (), {"packed_seq_lengths": 1, **kw})
        assert out["use_cache"] is False


def test_unpacked_and_generation_paths_are_unchanged():
    model = _tiny().eval()
    ids = torch.tensor([DOCS[1]])
    with torch.no_grad():
        before_plain = model(input_ids = ids).logits
        before_cache = model(input_ids = ids, use_cache = True).past_key_values
        before_gen = model.generate(ids, max_new_tokens = 4, do_sample = False)
        assert packing_module.install_packed_forward_no_cache(model) == 1
        assert packing_module.install_packed_forward_no_cache(model) == 1
        after_plain = model(input_ids = ids).logits
        after_cache = model(input_ids = ids, use_cache = True).past_key_values
        after_gen = model.generate(ids, max_new_tokens = 4, do_sample = False)
    assert torch.equal(before_plain, after_plain)
    assert before_cache is not None and after_cache is not None
    assert type(before_cache) is type(after_cache)
    assert torch.equal(before_gen, after_gen)


def test_peft_wrapper_and_its_base_are_hooked():
    peft = pytest.importorskip("peft")
    model = _tiny()
    wrapped = peft.get_peft_model(
        model, peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"], init_lora_weights = False)
    )
    inputs = _packed_inputs(wrapped)
    assert getattr(wrapped, "_unsloth_packed_no_cache_hooked", False)
    assert getattr(model, "_unsloth_packed_no_cache_hooked", False)
    wrapped.train()
    for target in (wrapped, model):
        errors = _per_document_errors(target, inputs)
        assert max(errors) < 1e-4, errors
