# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""check_tokenizer repairs a <sep> past the embedding (Starling) and raises if it can't."""

import json
import os
import types
from unittest.mock import patch

import pytest
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers, processors
from transformers import AutoTokenizer, PreTrainedTokenizer, PreTrainedTokenizerFast

import unsloth.tokenizer_utils as tu

VOCAB = {"<unk>": 0, "<s>": 1, "</s>": 2, "hello": 3, "world": 4}


def _model(rows):
    weight = types.SimpleNamespace(shape = (rows, 4))
    return types.SimpleNamespace(
        model = types.SimpleNamespace(embed_tokens = types.SimpleNamespace(weight = weight))
    )


def _tiny_tokenizer(path, **special):
    backend = Tokenizer(models.WordLevel(VOCAB, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = backend, unk_token = "<unk>", bos_token = "<s>", eos_token = "</s>"
    )
    if special:
        tokenizer.add_special_tokens(special)
    tokenizer.save_pretrained(path)
    return str(path)


def _max_added_id(tokenizer):
    return max(tokenizer.added_tokens_decoder)


def test_sep_token_past_embedding_is_repaired(tmp_path):
    path = _tiny_tokenizer(tmp_path, sep_token = "<sep>")
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer = tu.check_tokenizer(_model(len(VOCAB)), tokenizer, model_name = path)
    assert _max_added_id(tokenizer) < len(VOCAB)
    assert tokenizer.sep_token is None
    assert max(tokenizer("hello <sep> world").input_ids) < len(VOCAB)


def test_unrepairable_tokenizer_raises(tmp_path):
    # An extra special token has no named *_token slot, so it can't be removed.
    path = _tiny_tokenizer(tmp_path, additional_special_tokens = ["<x>"])
    with pytest.raises(RuntimeError, match = "out of bounds memory accesses"):
        tu.check_tokenizer(_model(len(VOCAB)), AutoTokenizer.from_pretrained(path), model_name = path)


def test_in_range_tokenizer_is_returned_unchanged(tmp_path):
    path = _tiny_tokenizer(tmp_path, sep_token = "<sep>")
    original = AutoTokenizer.from_pretrained(path)
    tokenizer = tu.check_tokenizer(_model(len(VOCAB) + 1), original, model_name = path)
    assert tokenizer is original
    assert tokenizer.sep_token_id == len(VOCAB)


def _no_slow_reload():
    def from_pretrained(*a, **k):
        raise OSError("no slow tokenizer")

    return patch.object(tu, "AutoTokenizer", types.SimpleNamespace(from_pretrained = from_pretrained))


def test_failed_slow_reload_still_repairs(tmp_path):
    # transformers 4.x can't load a fast-only repo with use_fast = False.
    path = _tiny_tokenizer(tmp_path, sep_token = "<sep>")
    original = AutoTokenizer.from_pretrained(path)
    with _no_slow_reload():
        tokenizer = tu.check_tokenizer(_model(len(VOCAB)), original, model_name = path)
    assert _max_added_id(tokenizer) < len(VOCAB)
    assert tokenizer.sep_token is None


def test_failed_slow_reload_still_raises_when_unrepairable(tmp_path):
    path = _tiny_tokenizer(tmp_path, additional_special_tokens = ["<x>"])
    original = AutoTokenizer.from_pretrained(path)
    with _no_slow_reload(), pytest.raises(RuntimeError, match = "out of bounds memory accesses"):
        tu.check_tokenizer(_model(len(VOCAB)), original, model_name = path)


def test_post_processor_still_emitting_removed_id_raises(tmp_path):
    backend = Tokenizer(models.WordLevel(VOCAB, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = backend, unk_token = "<unk>", eos_token = "</s>"
    )
    tokenizer.add_special_tokens({"bos_token": "<bos>"})
    tokenizer._tokenizer.post_processor = processors.TemplateProcessing(
        single = "<bos> $A", special_tokens = [("<bos>", len(VOCAB))]
    )
    tokenizer.save_pretrained(tmp_path)
    with _no_slow_reload(), pytest.raises(RuntimeError, match = "out of bounds memory accesses"):
        tu.check_tokenizer(
            _model(len(VOCAB)), AutoTokenizer.from_pretrained(tmp_path), model_name = str(tmp_path)
        )


def test_pair_template_still_emitting_removed_id_raises(tmp_path):
    backend = Tokenizer(models.WordLevel(VOCAB, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = backend, unk_token = "<unk>")
    tokenizer.add_special_tokens({"sep_token": "<sep>"})
    tokenizer._tokenizer.post_processor = processors.TemplateProcessing(
        single = "$A", pair = "$A <sep> $B:1", special_tokens = [("<sep>", len(VOCAB))]
    )
    tokenizer.save_pretrained(tmp_path)
    with _no_slow_reload(), pytest.raises(RuntimeError, match = "out of bounds memory accesses"):
        tu.check_tokenizer(
            _model(len(VOCAB)), AutoTokenizer.from_pretrained(tmp_path), model_name = str(tmp_path)
        )


def test_bad_token_left_in_base_vocab_raises(tmp_path):
    backend = Tokenizer(models.WordLevel({**VOCAB, "<sep>": len(VOCAB)}, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = backend, unk_token = "<unk>", sep_token = "<sep>"
    )
    tokenizer.save_pretrained(tmp_path)
    with _no_slow_reload(), pytest.raises(RuntimeError, match = "out of bounds memory accesses"):
        tu.check_tokenizer(
            _model(len(VOCAB)), AutoTokenizer.from_pretrained(tmp_path), model_name = str(tmp_path)
        )


def test_removing_the_only_added_token_is_repaired(tmp_path):
    backend = Tokenizer(models.WordLevel({"hello": 0, "world": 1, "<unk>": 2}, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = backend)
    tokenizer.add_tokens(["<x>"])
    tokenizer.save_pretrained(tmp_path)
    with _no_slow_reload():
        tokenizer = tu.check_tokenizer(
            _model(3), AutoTokenizer.from_pretrained(tmp_path), model_name = str(tmp_path)
        )
    assert len(tokenizer.added_tokens_decoder) == 0


def test_dual_role_special_token_plus_extra_special_token_raises(tmp_path):
    # <pad> fills two named slots while <x> has no named slot: slot count == len(bad_tokens)
    # must not trick check_tokenizer into dropping both and leaving a corrupted tokenizer.
    path = _tiny_tokenizer(
        tmp_path, pad_token = "<pad>", sep_token = "<pad>", additional_special_tokens = ["<x>"]
    )
    with _no_slow_reload(), pytest.raises(RuntimeError, match = "out of bounds memory accesses"):
        tu.check_tokenizer(_model(len(VOCAB)), AutoTokenizer.from_pretrained(path), model_name = path)


def test_dual_role_special_token_is_repaired_and_clears_all_slots(tmp_path):
    path = _tiny_tokenizer(tmp_path / "src", pad_token = "<pad>", sep_token = "<pad>")
    with _no_slow_reload():
        tokenizer = tu.check_tokenizer(
            _model(len(VOCAB)), AutoTokenizer.from_pretrained(path), model_name = path
        )
    assert _max_added_id(tokenizer) < len(VOCAB)
    assert tokenizer.pad_token is None
    assert tokenizer.sep_token is None
    saved = tmp_path / "repaired"
    tokenizer.save_pretrained(saved)
    reloaded = AutoTokenizer.from_pretrained(saved)
    assert _max_added_id(reloaded) < len(VOCAB)
    assert max(reloaded("hello <pad> world").input_ids) < len(VOCAB)


def test_dual_role_special_token_also_in_extra_special_tokens_raises(tmp_path):
    # If an OOB token occupies named slots AND extra/additional special tokens, clearing
    # the named slots alone leaves the extra-special alias behind (re-registering the OOB
    # token on save/reload), so check_tokenizer must reject it.
    path = _tiny_tokenizer(
        tmp_path, pad_token = "<pad>", sep_token = "<pad>", additional_special_tokens = ["<pad>"]
    )
    with _no_slow_reload(), pytest.raises(RuntimeError, match = "out of bounds memory accesses"):
        tu.check_tokenizer(_model(len(VOCAB)), AutoTokenizer.from_pretrained(path), model_name = path)


def test_dual_role_special_token_also_in_v5_dict_extra_special_tokens_raises(tmp_path):
    # Transformers 5.x normalizes dict-valued extra_special_tokens into
    # init_kwargs["model_specific_special_tokens"]; clearing named slots alone leaves the
    # serialized alias behind and re-registers the OOB token after save/reload.
    path = _tiny_tokenizer(tmp_path, pad_token = "<pad>", sep_token = "<pad>")
    cfg_path = tmp_path / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding = "utf-8"))
    cfg["extra_special_tokens"] = {"image_token": "<pad>"}
    cfg_path.write_text(json.dumps(cfg), encoding = "utf-8")
    with _no_slow_reload(), pytest.raises(RuntimeError, match = "out of bounds memory accesses"):
        tu.check_tokenizer(_model(len(VOCAB)), AutoTokenizer.from_pretrained(path), model_name = path)


def test_dual_role_special_token_also_in_v4_additional_special_tokens_map_raises(tmp_path):
    # Simulate transformers 4.x where additional_special_tokens is stored as a list in
    # special_tokens_map (and no extra_special_tokens attribute exists).
    path = _tiny_tokenizer(tmp_path, pad_token = "<pad>", sep_token = "<pad>")
    tokenizer = AutoTokenizer.from_pretrained(path)
    v4_map = {**tokenizer.special_tokens_map, "additional_special_tokens": ["<pad>"]}
    with (
        _no_slow_reload(),
        patch.object(type(tokenizer), "special_tokens_map", property(lambda _self: v4_map)),
        pytest.raises(RuntimeError, match = "out of bounds memory accesses"),
    ):
        tu.check_tokenizer(_model(len(VOCAB)), tokenizer, model_name = path)


def test_slow_tokenizer_dual_role_repair_rebuilds_trie_and_vocab_size(tmp_path):
    class _SlowWordTokenizer(PreTrainedTokenizer):
        def __init__(self, **kwargs):
            self._vocab = dict(VOCAB)
            self._ids_to_tokens = {v: k for k, v in self._vocab.items()}
            super().__init__(unk_token = "<unk>", bos_token = "<s>", eos_token = "</s>", **kwargs)

        @property
        def vocab_size(self):
            return len(self._vocab)

        def get_vocab(self):
            vocab = dict(self._vocab)
            vocab.update(self.added_tokens_encoder)
            return vocab

        def _tokenize(self, text):
            return text.split()

        def _convert_token_to_id(self, token):
            return self._vocab.get(token, self._vocab["<unk>"])

        def _convert_id_to_token(self, index):
            return self._ids_to_tokens.get(index, "<unk>")

        def save_vocabulary(
            self,
            save_directory,
            filename_prefix = None,
        ):
            return ()

    tokenizer = _SlowWordTokenizer()
    tokenizer.add_special_tokens({"pad_token": "ell", "sep_token": "ell"})
    assert len(tokenizer) == len(VOCAB) + 1
    assert "ell" in tokenizer.tokens_trie._tokens

    with _no_slow_reload(), patch.object(tu, "convert_to_fast_tokenizer", lambda tok: tok):
        repaired = tu.check_tokenizer(_model(len(VOCAB)), tokenizer, model_name = str(tmp_path))

    assert len(repaired) == len(VOCAB)
    assert "ell" not in repaired.tokens_trie._tokens
    assert repaired.pad_token is None and repaired.sep_token is None
    assert repaired("hello").input_ids == [VOCAB["hello"]]


def test_backend_only_special_added_token_raises(tmp_path):
    backend = Tokenizer(models.WordLevel(VOCAB, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = backend, unk_token = "<unk>", bos_token = "<s>", eos_token = "</s>"
    )
    tokenizer.add_special_tokens({"sep_token": "<sep>"})
    tokenizer.add_tokens([AddedToken("<image>", special = True)], special_tokens = True)
    tokenizer.save_pretrained(tmp_path)
    with _no_slow_reload(), pytest.raises(RuntimeError, match = "out of bounds memory accesses"):
        tu.check_tokenizer(
            _model(len(VOCAB)), AutoTokenizer.from_pretrained(tmp_path), model_name = str(tmp_path)
        )


def test_direct_model_specific_kwarg_overlap_raises(tmp_path):
    backend = Tokenizer(models.WordLevel(VOCAB, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = backend,
        unk_token = "<unk>",
        bos_token = "<s>",
        eos_token = "</s>",
        pad_token = "<pad>",
        sep_token = "<pad>",
        image_token = "<pad>",
    )
    tokenizer.save_pretrained(tmp_path)
    with _no_slow_reload(), pytest.raises(RuntimeError, match = "out of bounds memory accesses"):
        tu.check_tokenizer(
            _model(len(VOCAB)), AutoTokenizer.from_pretrained(tmp_path), model_name = str(tmp_path)
        )


def test_probe_failure_or_none_id_after_dual_role_removal_raises_runtime_error(tmp_path):
    class _PairSepSlowTokenizer(PreTrainedTokenizer):
        def __init__(self, **kwargs):
            self._vocab = dict(VOCAB)
            self._ids_to_tokens = {v: k for k, v in self._vocab.items()}
            super().__init__(unk_token = "<unk>", bos_token = "<s>", eos_token = "</s>", **kwargs)

        @property
        def vocab_size(self):
            return len(self._vocab)

        def get_vocab(self):
            vocab = dict(self._vocab)
            vocab.update(self.added_tokens_encoder)
            return vocab

        def _tokenize(self, text):
            return text.split()

        def _convert_token_to_id(self, token):
            return self._vocab.get(token, self._vocab["<unk>"])

        def _convert_id_to_token(self, index):
            return self._ids_to_tokens.get(index, "<unk>")

        def build_inputs_with_special_tokens(
            self,
            token_ids_0,
            token_ids_1 = None,
        ):
            if token_ids_1 is None:
                return token_ids_0
            return token_ids_0 + [self.sep_token_id] + token_ids_1

        def save_vocabulary(
            self,
            save_directory,
            filename_prefix = None,
        ):
            return ()

    tokenizer = _PairSepSlowTokenizer()
    tokenizer.add_special_tokens({"pad_token": "<pad>", "sep_token": "<pad>"})
    with (
        _no_slow_reload(),
        patch.object(tu, "convert_to_fast_tokenizer", lambda tok: tok),
        pytest.raises(RuntimeError, match = "out of bounds memory accesses"),
    ):
        tu.check_tokenizer(_model(len(VOCAB)), tokenizer, model_name = str(tmp_path))

    # WordLevel missing [UNK] after removing dual-role unk/pad token must raise RuntimeError.
    backend = Tokenizer(models.WordLevel(VOCAB, unk_token = "<missing>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object = backend,
        unk_token = "<missing>",
        pad_token = "<missing>",
        bos_token = "<s>",
        eos_token = "</s>",
    )
    fast_tok.save_pretrained(tmp_path / "missing_unk")
    with _no_slow_reload(), pytest.raises(RuntimeError, match = "out of bounds memory accesses"):
        tu.check_tokenizer(
            _model(len(VOCAB)),
            AutoTokenizer.from_pretrained(tmp_path / "missing_unk"),
            model_name = str(tmp_path / "missing_unk"),
        )

    # WordLevel, BPE, and Unigram missing [UNK] even when "a" is in base vocab must still raise.
    vocab_with_a = {"a": 0, "hello": 1}
    for name, model in (
        ("wordlevel", models.WordLevel(vocab_with_a, unk_token = "<unk>")),
        ("bpe", models.BPE(vocab = {"a": 0, "b": 1}, merges = [], unk_token = "<unk>")),
        ("unigram", models.Unigram([("a", -1.0), ("b", -1.0)], unk_id = None)),
    ):
        backend_a = Tokenizer(model)
        backend_a.pre_tokenizer = pre_tokenizers.Whitespace()
        fast_tok_a = PreTrainedTokenizerFast(
            tokenizer_object = backend_a, unk_token = "<unk>", pad_token = "<unk>"
        )
        out_dir = tmp_path / f"missing_unk_with_a_{name}"
        fast_tok_a.save_pretrained(out_dir)
        with _no_slow_reload(), pytest.raises(RuntimeError, match = "out of bounds memory accesses"):
            tu.check_tokenizer(
                _model(2),
                AutoTokenizer.from_pretrained(out_dir),
                model_name = str(out_dir),
            )

    # Pair template substituting a negative token id (-1) when sep_token_id is cleared must raise.
    class _NegSepSlowTokenizer(_PairSepSlowTokenizer):
        def build_inputs_with_special_tokens(
            self,
            token_ids_0,
            token_ids_1 = None,
        ):
            if token_ids_1 is None:
                return token_ids_0
            sep = self.sep_token_id if self.sep_token_id is not None else -1
            return token_ids_0 + [sep] + token_ids_1

    neg_tok = _NegSepSlowTokenizer()
    neg_tok.add_special_tokens({"pad_token": "<pad>", "sep_token": "<pad>"})
    with (
        _no_slow_reload(),
        patch.object(tu, "convert_to_fast_tokenizer", lambda tok: tok),
        pytest.raises(RuntimeError, match = "out of bounds memory accesses"),
    ):
        tu.check_tokenizer(_model(len(VOCAB)), neg_tok, model_name = str(tmp_path))


def test_mixed_plain_and_named_special_oob_tokens_are_repaired(tmp_path):
    backend = Tokenizer(models.WordLevel(VOCAB, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = backend, unk_token = "<unk>", bos_token = "<s>", eos_token = "</s>"
    )
    tokenizer.add_tokens(["<unused>"])
    tokenizer.add_special_tokens({"sep_token": "<sep>"})
    tokenizer.save_pretrained(tmp_path)
    with _no_slow_reload():
        repaired = tu.check_tokenizer(
            _model(len(VOCAB)), AutoTokenizer.from_pretrained(tmp_path), model_name = str(tmp_path)
        )
    assert _max_added_id(repaired) < len(VOCAB)
    assert repaired.sep_token is None


@pytest.fixture(scope = "module")
def starling():
    # Tokenizer files only: the model this check was written for, <sep> at id 32002.
    try:
        from huggingface_hub import hf_hub_download

        files = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
        files.append("tokenizer.model")
        paths = [hf_hub_download("berkeley-nest/Starling-LM-7B-alpha", f) for f in files]
    except Exception as e:
        pytest.skip(reason = f"needs the Hub for the Starling tokenizer files (offline run): {e}")
    return os.path.dirname(paths[0])


def test_starling_sep_is_repaired(starling):
    tokenizer = AutoTokenizer.from_pretrained(starling)
    tokenizer = tu.check_tokenizer(_model(32002), tokenizer, model_name = starling)
    assert _max_added_id(tokenizer) < 32002
    assert tokenizer.sep_token is None
    assert max(tokenizer("Hello <sep> world").input_ids) < 32002
    assert tokenizer.eos_token == "<|end_of_turn|>"


def test_starling_with_room_is_unchanged(starling):
    original = AutoTokenizer.from_pretrained(starling)
    assert tu.check_tokenizer(_model(32003), original, model_name = starling) is original
    assert original.sep_token_id == 32002
