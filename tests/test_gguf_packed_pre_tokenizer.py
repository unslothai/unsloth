# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""DeepSeek V4 / V4.1 GGUFs say `tokenizer.ggml.pre = joyai-llm`, three split regexes transformers' one-regex table
cannot hold; without Unsloth's hook the GGUF tokenizer falls back to GPT-2's byte-level split."""

import struct

import pytest

from unsloth.models import gguf_packed as gp


def _kv_bytes(value):
    if isinstance(value, str):
        data = value.encode()
        return struct.pack("<I", 8), struct.pack("<Q", len(data)) + data
    if isinstance(value, int):
        return struct.pack("<I", 4), struct.pack("<I", value)
    sub_type, _ = _kv_bytes(value[0])
    body = b"".join(_kv_bytes(v)[1] for v in value)
    return struct.pack("<I", 9), sub_type + struct.pack("<Q", len(value)) + body


def _write_tokenizer_gguf(path, pre, tokens, merges):
    kv = {
        "general.architecture": "llama",
        "llama.context_length": 64,
        "llama.embedding_length": 64,
        "llama.block_count": 1,
        "llama.feed_forward_length": 128,
        "llama.attention.head_count": 4,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": pre,
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.merges": merges,
        "tokenizer.ggml.eos_token_id": 0,
    }
    blob = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv))
    for key, value in kv.items():
        vtype, data = _kv_bytes(value)
        blob += struct.pack("<Q", len(key)) + key.encode() + vtype + data
    path.write_bytes(blob + b"\0" * ((-len(blob)) % 32))


def _pieces(tmp_path):
    from transformers import PreTrainedTokenizerFast
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    alphabet = list(bytes_to_unicode().values())
    merges = ["1 2", "12 3", "123 4", ": Ċ", "( x"]
    _write_tokenizer_gguf(
        tmp_path / "tok.gguf",
        "joyai-llm",
        alphabet + [m.replace(" ", "") for m in merges],
        merges,
    )
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tmp_path), gguf_file = "tok.gguf")
    ids = tokenizer("(x1234:\nB", add_special_tokens = False)["input_ids"]
    return [tokenizer.decode([i]) for i in ids]


def test_joyai_llm_gguf_tokenizer_splits_like_its_tokenizer_json(tmp_path):
    if gp.gguf_packed_supported() is not None:
        pytest.skip("packed GGUF loading needs a newer transformers")
    tokenizer_module = pytest.importorskip("transformers.integrations.gguf.gguf_tokenizer_mapping")
    if "joyai-llm" in getattr(tokenizer_module, "GGUF_PRE_TOKENIZER_SPLITS", {}):
        pytest.skip("this transformers maps joyai-llm itself")
    pytest.importorskip("tokenizers")

    # GPT-2's split: the digit run stays whole, ":" and "\n" and "(" and "x" are cut apart.
    assert _pieces(tmp_path) == ["(", "x", "1234", ":", "\n", "B"]

    saved = tokenizer_module.set_split_regex
    with gp._extra_gguf_config_archs():
        # DeepSeek V4.1's tokenizer.json: digits in runs of up to 3, a punctuation mark keeps the letters after
        # it, a newline run stays with the punctuation before it.
        assert _pieces(tmp_path) == ["(x", "123", "4", ":\n", "B"]
    assert tokenizer_module.set_split_regex is saved  # the hook is scoped
    assert _pieces(tmp_path) == ["(", "x", "1234", ":", "\n", "B"]


def test_a_dense_gguf_load_gets_the_same_splits(tmp_path):
    """`gguf_packed = False` loads build the tokenizer from the same GGUF metadata, so they need the same splits."""
    if gp.gguf_packed_supported() is not None:
        pytest.skip("packed GGUF loading needs a newer transformers")
    tokenizer_module = pytest.importorskip("transformers.integrations.gguf.gguf_tokenizer_mapping")
    if "joyai-llm" in getattr(tokenizer_module, "GGUF_PRE_TOKENIZER_SPLITS", {}):
        pytest.skip("this transformers maps joyai-llm itself")
    pytest.importorskip("tokenizers")

    seen = {}

    @gp.gguf_packed_config_scope
    def load(model_name, **kwargs):
        seen[bool(kwargs.get(gp.GGUF_PACKED_KWARG))] = _pieces(tmp_path)
        return None

    load(str(tmp_path), gguf_file = "tok.gguf", gguf_packed = True)
    load(str(tmp_path), gguf_file = "tok.gguf", gguf_packed = False)
    assert seen[True] == ["(x", "123", "4", ":\n", "B"]
    assert seen[False] == seen[True]
    assert _pieces(tmp_path) == ["(", "x", "1234", ":", "\n", "B"]


def test_smollm_gguf_tokenizer_splits_digits_like_llama_cpp(tmp_path):
    if gp.gguf_packed_supported() is not None:
        pytest.skip("packed GGUF loading needs a newer transformers")
    tokenizer_module = pytest.importorskip("transformers.integrations.gguf.gguf_tokenizer_mapping")
    if "smollm" in getattr(tokenizer_module, "GGUF_PRE_TOKENIZER_SPLITS", {}):
        pytest.skip("this transformers maps smollm itself")
    pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    alphabet = list(bytes_to_unicode().values())
    merges = ["1 2", "12 3", "Ġ a", "Ġa b"]
    _write_tokenizer_gguf(
        tmp_path / "tok.gguf", "smollm", alphabet + [m.replace(" ", "") for m in merges], merges
    )

    def pieces():
        tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tmp_path), gguf_file = "tok.gguf")
        ids = tokenizer("x123 ab", add_special_tokens = False)["input_ids"]
        return [tokenizer.decode([i]) for i in ids]

    assert pieces() == ["x", "123", " ab"]
    with gp._extra_gguf_config_archs():
        assert pieces() == ["x", "1", "2", "3", " ab"]
    assert pieces() == ["x", "123", " ab"]


def test_lfm2_gguf_tokenizer_keeps_vocabulary_words_whole(tmp_path):
    # LFM2's tokenizer.json sets ignore_merges, as llama.cpp does for `lfm2`: a word in the vocabulary is one token
    # even when the merges stop short of it (" concatenated" became 3 tokens, and the GGUF export of a finetuned
    # LFM2.5 stopped at "BPE pre-tokenizer was not recognized").
    if gp.gguf_packed_supported() is not None:
        pytest.skip("packed GGUF loading needs a newer transformers")
    pytest.importorskip("transformers.integrations.gguf.gguf_tokenizer_mapping")
    from transformers import PreTrainedTokenizerFast
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    alphabet = list(bytes_to_unicode().values())
    _write_tokenizer_gguf(tmp_path / "tok.gguf", "lfm2", alphabet + ["ab", "xyz"], ["a b"])
    with gp._extra_gguf_config_archs():
        tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tmp_path), gguf_file = "tok.gguf")
    assert tokenizer.tokenize("xyz") == ["xyz"]
    assert tokenizer.tokenize("abx") == ["ab", "x"]
