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


@pytest.mark.parametrize("peft_task", ["no peft", None, "CAUSAL_LM"])
def test_packed_documents_get_the_neftune_noise_of_a_padded_batch(monkeypatch, peft_task):
    import unsloth.models._block_compile as block_compile
    import unsloth.trainer as trainer_module

    try:
        from transformers.integrations import neftune_post_forward_hook
    except ImportError:  # transformers 4
        from transformers.trainer_utils import neftune_post_forward_hook

    class SFTTrainer:
        def __init__(self, model, args):
            self.model, self.args = model, args
            self.data_collator = DataCollatorForLanguageModeling(pad_token_id = 0, padding_free = True)

    trl = SimpleNamespace(SFTTrainer = SFTTrainer)
    trainer_module._patch_sft_trainer_auto_packing(trl)
    args = dict(packing = False, padding_free = True, max_length = 64, remove_unused_columns = True)
    base = model = _tiny()
    if peft_task != "no peft":
        # Built before wrapping, so the base model is hooked too.
        trl.SFTTrainer(model, SimpleNamespace(**args, neftune_noise_alpha = 5.0))
        peft = pytest.importorskip("peft")
        lora = peft.LoraConfig(r = 4, target_modules = ["q_proj"], task_type = peft_task)
        model = peft.get_peft_model(base, lora)
    trainer = trl.SFTTrainer(model, SimpleNamespace(**args, neftune_noise_alpha = 5.0))

    embed, seen = base.get_input_embeddings(), {}
    embed.neftune_noise_alpha = 5.0
    embed.register_forward_hook(neftune_post_forward_hook)
    base.model.layers[0].register_forward_pre_hook(
        lambda _, args: seen.update(hidden = args[0], alpha = embed.neftune_noise_alpha)
    )

    def noise(batch):
        with torch.no_grad():
            model(**batch, use_cache = False)
        assert seen["alpha"] == 5.0
        return (seen["hidden"] - embed.weight[batch["input_ids"]]).abs().max().item()

    width = max(map(len, DOCS))
    padded = {"input_ids": torch.tensor([d + [0] * (width - len(d)) for d in DOCS])}

    def pack():
        batch = trainer.data_collator([{"input_ids": d} for d in DOCS])
        return {k: batch[k] for k in ("input_ids", "position_ids", "packed_seq_lengths")}

    packed = pack()
    trainer.data_collator.pad_to_multiple_of = 64
    tailed = pack()
    assert tailed["input_ids"].shape[1] == 64 > int(tailed["packed_seq_lengths"].sum())
    monkeypatch.setattr(block_compile, "graph_buckets_wanted", lambda: True)
    monkeypatch.setattr(block_compile, "_packed_rows_graphable_here", lambda: True)
    bucketed = block_compile.bucket_training_inputs(model, packed, training = True)
    assert bucketed["packed_seq_lengths"].tolist() == [*map(len, DOCS), 64 - sum(map(len, DOCS))]

    bound = 5.0 / (width * embed.embedding_dim) ** 0.5
    model.train()
    for batch in (padded, packed, packed, tailed, bucketed):
        assert 0.98 * bound < noise(batch) <= bound * 1.0001
    model.eval()
    assert noise(packed) == 0


@pytest.mark.parametrize("fails_in", ["model", "embeddings"])
@pytest.mark.parametrize("retry_alpha", [None, 2.0])
def test_neftune_alpha_survives_a_failed_packed_forward(fails_in, retry_alpha):
    from unsloth.utils.packing import install_packed_neftune_alpha

    model = _tiny().train()
    inputs = _packed_inputs(model)
    install_packed_neftune_alpha(model)
    embed = model.get_input_embeddings()
    embed.neftune_noise_alpha = 5.0
    seen = []
    embed.register_forward_hook(lambda module, *_: seen.append(module.neftune_noise_alpha))

    def fail(*_):
        raise RuntimeError("boom")

    target = model.model if fails_in == "model" else embed
    failing = target.register_forward_pre_hook(fail)
    with pytest.raises(RuntimeError, match = "boom"):
        model(**inputs, use_cache = False)
    failing.remove()
    assert embed.neftune_noise_alpha == 5.0
    assert not model._forward_hooks

    if retry_alpha is not None:
        embed.neftune_noise_alpha = retry_alpha
    model(input_ids = torch.tensor([DOCS[0]]), use_cache = False)
    assert seen == [retry_alpha or 5.0]
    assert embed.neftune_noise_alpha == (retry_alpha or 5.0)
    assert not hasattr(embed, "_unsloth_neftune_raised")
    assert len(embed._forward_hooks) == 1


def test_neftune_counts_a_long_last_document_of_a_full_row(monkeypatch):
    import unsloth.models._block_compile as block_compile
    from unsloth.utils.packing import install_packed_neftune_alpha

    monkeypatch.setattr(block_compile, "graph_buckets_wanted", lambda: True)
    model = _tiny().train()
    install_packed_neftune_alpha(model)
    embed = model.get_input_embeddings()
    embed.neftune_noise_alpha = 5.0
    seen = []
    embed.register_forward_pre_hook(lambda module, _: seen.append(module.neftune_noise_alpha))
    lengths = [4] * 11 + [20]
    model(
        input_ids = torch.ones(1, 64, dtype = torch.long),
        position_ids = torch.cat([torch.arange(n) for n in lengths])[None],
        packed_seq_lengths = torch.tensor(lengths, dtype = torch.int32),
        use_cache = False,
    )
    assert seen == [pytest.approx(5.0 * (64 / 20) ** 0.5)]


@pytest.mark.parametrize("media", [False, True])
def test_context_parallel_shards_get_the_neftune_noise_of_the_whole_row(monkeypatch, media):
    from unsloth import context_parallel
    from unsloth.utils.packing import install_packed_neftune_alpha

    model = _tiny().train()
    install_packed_neftune_alpha(model)
    embed = model.get_input_embeddings()
    embed.neftune_noise_alpha = 5.0
    seen = []
    embed.register_forward_pre_hook(lambda module, _: seen.append(module.neftune_noise_alpha))
    row = {"input_ids": torch.ones(1, 64, dtype = torch.long), "use_cache": False}
    # Media rows reach the embeddings whole; text rows as this GPU's quarter.
    # Another test in the same process may leave the Ulysses attention patch installed: it reads backend.
    manager = SimpleNamespace(size = 4, backend = "ring", _media_shard = (0, 4, 64) if media else None)
    with monkeypatch.context() as patch:
        patch.setattr(context_parallel, "_ACTIVE_MANAGER", manager)
        model(**row)
    model(**row)
    assert seen == [5.0 if media else 2.5, 5.0]
