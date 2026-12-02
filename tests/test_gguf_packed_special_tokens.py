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

"""DeepSeek V4 / V4.1 GGUFs write their special tokens raw, like `<｜tool▁outputs▁end｜>`, outside the byte-level
alphabet. transformers' GGUF tokenizer skips those as llama.cpp mislabels, so each one is cut into pieces and
training on chat / tool data sees ids the model never saw. Inside gguf_packed's hooks each one must stay one token,
with the id the model's tokenizer.json gives it."""

import struct

import pytest

from unsloth.models import gguf_packed as gp

CONTROL = [
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜tool▁outputs▁end｜>",
    "<｜User｜>",
]
USER_DEFINED = ["<｜DSML｜>"]


def _kv_bytes(value):
    if isinstance(value, str):
        data = value.encode()
        return struct.pack("<I", 8), struct.pack("<Q", len(data)) + data
    if isinstance(value, int):
        return struct.pack("<I", 5), struct.pack("<i", value)
    sub_type, _ = _kv_bytes(value[0])
    body = b"".join(_kv_bytes(v)[1] for v in value)
    return struct.pack("<I", 9), sub_type + struct.pack("<Q", len(value)) + body


def _fixture(tmp_path):
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    alphabet = list(bytes_to_unicode().values())
    merges = ["h i", "o k"]
    tokens = CONTROL[:2] + alphabet + ["hi", "ok"] + CONTROL[2:] + USER_DEFINED
    kinds = [3, 3] + [1] * (len(alphabet) + 2) + [3] * (len(CONTROL) - 2) + [4] * len(USER_DEFINED)
    kv = {
        "general.architecture": "llama",
        "llama.context_length": 64,
        "llama.embedding_length": 64,
        "llama.block_count": 1,
        "llama.feed_forward_length": 128,
        "llama.attention.head_count": 4,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "joyai-llm",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": kinds,
        "tokenizer.ggml.merges": merges,
        "tokenizer.ggml.bos_token_id": 0,
        "tokenizer.ggml.eos_token_id": 1,
    }
    blob = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv))
    for key, value in kv.items():
        vtype, data = _kv_bytes(value)
        blob += struct.pack("<Q", len(key)) + key.encode() + vtype + data
    (tmp_path / "tok.gguf").write_bytes(blob + b"\0" * ((-len(blob)) % 32))
    return tokens, merges


def _reference(tokens, merges):
    """The tokenizer.json llama.cpp converts from: the same vocabulary, specials raw and added at their ids."""
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

    reference = Tokenizer(
        models.BPE({t: i for i, t in enumerate(tokens)}, [tuple(m.split(" ")) for m in merges])
    )
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    reference.decoder = decoders.ByteLevel()
    reference.add_special_tokens([AddedToken(t, normalized = False, special = True) for t in CONTROL])
    reference.add_tokens([AddedToken(t, normalized = False) for t in USER_DEFINED])
    return reference


def test_raw_special_tokens_stay_whole_with_tokenizer_json_ids(tmp_path):
    if gp.gguf_packed_supported() is not None:
        pytest.skip("packed GGUF loading needs a newer transformers")
    pytest.importorskip("transformers.integrations.gguf.gguf_tokenizer_mapping")
    from transformers import PreTrainedTokenizerFast

    tokens, merges = _fixture(tmp_path)
    reference = _reference(tokens, merges)
    text = "".join(CONTROL[:2]) + "hi" + CONTROL[3] + "ok" + USER_DEFINED[0] + "hi" + CONTROL[2]
    with gp._extra_gguf_config_archs():
        tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tmp_path), gguf_file = "tok.gguf")
    for token in CONTROL + USER_DEFINED:
        expected = reference.encode(token, add_special_tokens = False).ids
        assert expected == [tokens.index(token)]
        assert tokenizer(token, add_special_tokens = False)["input_ids"] == expected, token
        assert tokenizer.convert_tokens_to_ids(token) == expected[0]
    ids = tokenizer(text, add_special_tokens = False)["input_ids"]
    assert ids == reference.encode(text, add_special_tokens = False).ids
    assert tokenizer.decode(ids) == text
    decoder = tokenizer.added_tokens_decoder
    assert all(decoder[tokens.index(t)].special for t in CONTROL)
    assert not any(decoder[tokens.index(t)].special for t in USER_DEFINED)
    assert tokenizer.bos_token_id == 0 and tokenizer.eos_token_id == 1
    assert max(tokenizer.get_vocab()[t] for t in CONTROL + USER_DEFINED) < len(tokens)


def test_hook_restores_add_gguf_special_tokens():
    if gp.gguf_packed_supported() is not None:
        pytest.skip("packed GGUF loading needs a newer transformers")
    module = pytest.importorskip("transformers.integrations.gguf.gguf_tokenizer_mapping")
    original = module.add_gguf_special_tokens
    with gp._extra_gguf_config_archs():
        assert module.add_gguf_special_tokens is not original
        with gp._extra_gguf_config_archs():
            pass
        assert getattr(module.add_gguf_special_tokens, "_unsloth_raw_specials", False)
    assert module.add_gguf_special_tokens is original
