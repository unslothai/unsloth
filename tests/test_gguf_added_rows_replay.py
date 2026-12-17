# SPDX-License-Identifier: AGPL-3.0-only
"""GPU route: a LoRA trained on a GGUF base after add_new_tokens, with trainable_token_indices on some new rows, reopens
with the other added rows as add_new_tokens made them. PEFT saves only the trained rows on such a base (no config.json),
so the reload has to rebuild the rest from the recipe get_peft_model keeps in the tokenizer."""

import copy

import pytest
import torch

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
tokenizers = pytest.importorskip("tokenizers")
pytest.importorskip("unsloth_zoo.tokenizer_utils")

NEW_TOKENS = ["<|topic_a|>", "<|topic_b|>", "<|end_section|>"]
VOCAB, HIDDEN = 64, 16


def _tokenizer(path):
    vocab = {f"w{i}": i for i in range(VOCAB)}
    model = tokenizers.models.WordLevel(vocab, unk_token = "w0")
    raw = tokenizers.Tokenizer(model)
    raw.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object = raw, unk_token = "w0", pad_token = "w1")
    tok.save_pretrained(path)
    return transformers.AutoTokenizer.from_pretrained(path)


def _base(tied):
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size = VOCAB,
        hidden_size = HIDDEN,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        tie_word_embeddings = tied,
    )
    return transformers.LlamaForCausalLM(config).eval()


def _as_loaded(model, tokenizer, gguf):
    """What GPU from_pretrained leaves on the model: the tokenizer, and what _remember_gguf_load records."""
    from unsloth.models import gguf_packed

    model._saved_temp_tokenizer = tokenizer
    model.model._saved_temp_tokenizer = tokenizer
    if gguf:
        gguf_packed._remember_gguf_load(model, "m.gguf")
    return model


def _patch_growth(model, rows):
    """patch_model_and_tokenizer grows the input table in place to len(tokenizer): the new rows are uninitialised."""
    weight = model.get_input_embeddings().weight
    grown = torch.cat([weight.data, torch.full((rows - weight.shape[0], HIDDEN), 7.0)])
    model.set_input_embeddings(torch.nn.Embedding.from_pretrained(grown, freeze = False))
    if model.config.tie_word_embeddings:
        model.tie_weights()


def _train_and_save(
    tmp_path,
    tied,
    gguf,
    add = True,
    indices = True,
    stale = False,
):
    from unsloth import add_new_tokens
    from unsloth.models import _utils

    # What FastLanguageModel.get_peft_model / FastModel.get_peft_model run after PEFT wraps the model.
    record_added_rows = getattr(_utils, "record_added_rows", lambda *args: None)

    tok = _tokenizer(tmp_path / "base_tok")
    if stale:
        tok.init_kwargs["unsloth_gguf_added_rows"] = [[VOCAB, VOCAB, VOCAB + 3, None, None, 0.5]]
    base = _base(tied)
    pristine = copy.deepcopy(base.state_dict())
    model = _as_loaded(base, tok, gguf)
    if add:
        add_new_tokens(model, tok, NEW_TOKENS)
    trainable = ([VOCAB, VOCAB + 1] if add else [2, 3]) if indices else None
    config = peft.LoraConfig(r = 4, target_modules = ["q_proj"], trainable_token_indices = trainable)
    peft_model = peft.get_peft_model(model, config)
    record_added_rows(peft_model, trainable)
    with torch.no_grad():
        for name, p in peft_model.named_parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.1)
    ids = torch.tensor([[2, 5, VOCAB, 9, VOCAB + 1, 11, VOCAB + 2, 3] if add else [2, 5, 9, 11, 3]])
    with torch.no_grad():
        logits = peft_model(input_ids = ids).logits
    adapter = tmp_path / "adapter"
    peft_model.save_pretrained(adapter)
    tok.save_pretrained(adapter)
    return pristine, adapter, ids, logits


def _reopen(pristine, adapter, tied, gguf, ids):
    from unsloth.models import loader

    tok = transformers.AutoTokenizer.from_pretrained(adapter)
    base = _base(tied)
    base.load_state_dict(pristine)
    # The GGUF wrapper runs _remember_gguf_load only once from_pretrained returns, after the adapter is loaded: the
    # replay sees the tokenizer but not the row tracking, and knows the load is a GGUF one from its gguf_file.
    model = _as_loaded(base, tok, gguf = False)
    if len(tok) > VOCAB:
        _patch_growth(model, len(tok))
    # The two steps from_pretrained runs before PeftModel.from_pretrained on an adapter folder.
    rebuilt = getattr(loader, "_replay_added_rows", lambda model, **kwargs: False)(
        model, gguf_load = gguf
    )
    loader._grow_vocab_for_adapter(model, str(adapter))
    reopened = peft.PeftModel.from_pretrained(model, adapter).eval()
    with torch.no_grad():
        return rebuilt, tok, reopened(input_ids = ids).logits


@pytest.mark.parametrize("tied", [False, True])
def test_gguf_reopen_rebuilds_untrained_added_rows(tmp_path, tied):
    pristine, adapter, ids, logits = _train_and_save(tmp_path, tied, gguf = True)
    weights = peft.utils.load_peft_weights(str(adapter))
    # The premise: PEFT saved only the two trained rows, no full table.
    assert not any(k.endswith(("embed_tokens.weight", "lm_head.weight")) for k in weights)

    rebuilt, tok, reopened = _reopen(pristine, adapter, tied, True, ids)
    torch.testing.assert_close(reopened[..., : logits.shape[-1]], logits)
    assert rebuilt
    assert tok.init_kwargs.get("unsloth_gguf_added_rows") == [
        [VOCAB, VOCAB, VOCAB + 3, None, None, 0.5]
    ]


def test_ordinary_base_records_nothing(tmp_path):
    # A base with a config.json: the load does not track rows, so neither the tokenizer nor the reload change.
    pristine, adapter, ids, logits = _train_and_save(tmp_path, False, gguf = False)
    tok = transformers.AutoTokenizer.from_pretrained(adapter)
    assert "unsloth_gguf_added_rows" not in tok.init_kwargs
    from unsloth.models import loader

    model = _as_loaded(_base(False), tok, gguf = False)
    before = model.get_input_embeddings().weight
    assert not loader._replay_added_rows(model)
    assert model.get_input_embeddings().weight is before


@pytest.mark.parametrize("add, indices", [(False, True), (True, False)])
def test_gguf_without_sparse_rows_is_a_no_op(tmp_path, add, indices):
    # No tokens added, or no trainable_token_indices (whole tables are saved): no record, and a stale one is dropped.
    pristine, adapter, ids, logits = _train_and_save(
        tmp_path, False, gguf = True, add = add, indices = indices, stale = True
    )
    tok = transformers.AutoTokenizer.from_pretrained(adapter)
    assert "unsloth_gguf_added_rows" not in tok.init_kwargs
    from unsloth.models import loader

    model = _as_loaded(_base(False), tok, gguf = True)
    assert not loader._replay_added_rows(model)


def test_mismatched_record_leaves_the_load_alone(tmp_path):
    from unsloth.models import loader

    tok = _tokenizer(tmp_path / "t")
    tok.add_tokens(NEW_TOKENS)
    model = _as_loaded(_base(False), tok, gguf = True)
    weight = model.get_input_embeddings().weight
    for record in (
        [[VOCAB + 5, VOCAB, VOCAB + 3, None, None, 0.5]],  # a different base
        [[VOCAB, VOCAB, VOCAB + 2, None, None, 0.5]],  # does not reach len(tokenizer)
        [[VOCAB, VOCAB, VOCAB + 3, None, [[1]], 0.5]],  # pieces for the wrong row count
        [[VOCAB, VOCAB, VOCAB + 3, None, None, 2.0]],
        "junk",
    ):
        tok.init_kwargs["unsloth_gguf_added_rows"] = record
        assert not loader._replay_added_rows(model)
        assert model.get_input_embeddings().weight is weight


def test_loaders_tell_the_replay_about_a_gguf_load():
    # Both adapter reload paths pass whether this call loads a GGUF (the tracking above is not there yet).
    import inspect

    from unsloth.models import loader
    for cls in (loader.FastLanguageModel, loader.FastModel):
        source = inspect.getsource(cls.from_pretrained)
        assert '_replay_added_rows(model, gguf_load = bool(kwargs.get("gguf_file")))' in source, cls
