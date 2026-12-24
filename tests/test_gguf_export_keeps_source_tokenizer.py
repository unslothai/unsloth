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

"""What a GGUF export needs again of the tokenizer in the GGUF a model was loaded from: sentencepiece scores, the
pre-tokenizer name and the file itself."""

import json
import os
import struct
import types

import pytest

from unsloth import _gguf_load
from unsloth.models import gguf_packed as gp

pytest.importorskip("transformers.integrations.gguf.gguf_tokenizer_mapping")
if gp.gguf_packed_supported() is not None:
    pytest.skip("packed GGUF loading needs a newer transformers", allow_module_level = True)


def _alphabet():
    from transformers.convert_slow_tokenizer import bytes_to_unicode
    return list(bytes_to_unicode().values())


def _kv(value):
    if isinstance(value, bool):
        return 7, struct.pack("<?", value)
    if isinstance(value, str):
        data = value.encode()
        return 8, struct.pack("<Q", len(data)) + data
    if isinstance(value, float):
        return 6, struct.pack("<f", value)
    if isinstance(value, int):
        return 4, struct.pack("<I", value)
    kinds = {_kv(v)[0] for v in value}
    return 9, struct.pack("<IQ", kinds.pop(), len(value)) + b"".join(_kv(v)[1] for v in value)


def _write(path, kv):
    blob = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv))
    for key, value in kv.items():
        kind, data = _kv(value)
        blob += struct.pack("<Q", len(key)) + key.encode() + struct.pack("<I", kind) + data
    path.write_bytes(blob + b"\0" * ((-len(blob)) % 32))


TOKENS = ["<unk>", "<s>", "</s>", "\u2581", "a", "b", "\u2581a", "ab", "  "]
SCORES = [0.0, 0.0, 0.0, -9.0, -7.0, -8.0, -1.0, -2.0, -1000.0] + [0.0] * 256


def _save_sentencepiece(
    tmp_path,
    unknown_kind = 2,
    **extra,
):
    kv = {
        "general.architecture": "llama",
        "llama.context_length": 64,
        "llama.embedding_length": 64,
        "llama.block_count": 1,
        "llama.feed_forward_length": 128,
        "llama.attention.head_count": 4,
        "tokenizer.ggml.model": "llama",
        "tokenizer.ggml.tokens": TOKENS + [f"<0x{i:02X}>" for i in range(256)],
        "tokenizer.ggml.scores": SCORES,
        "tokenizer.ggml.token_type": [unknown_kind, 3, 3, 1, 1, 1, 1, 1, 4] + [6] * 256,
        "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 2,
        "tokenizer.ggml.unknown_token_id": 0,
        **{f"tokenizer.ggml.{k}": v for k, v in extra.items()},
    }
    _write(tmp_path / "tok.gguf", kv)
    tokenizer = _gguf_load.load_gguf_tokenizer_if_missing(str(tmp_path), "tok.gguf")
    files = tokenizer.save_pretrained(str(tmp_path / "saved"))
    return files, tmp_path / "saved" / "tokenizer.model"


@pytest.mark.parametrize("unknown_kind", [2, 3])  # Phi-3 and Gemma GGUFs list <unk> as control
def test_a_sentencepiece_gguf_keeps_its_scores_for_the_export(tmp_path, unknown_kind):
    # tokenizer.json holds no scores, and llama.cpp's converter then gives every token -1000.
    spm = pytest.importorskip("sentencepiece")
    files, out = _save_sentencepiece(tmp_path, unknown_kind)
    assert str(out) in files
    model = spm.SentencePieceProcessor(model_file = str(out))
    assert [model.IdToPiece(i) for i in range(8)] == TOKENS[:8]
    assert model.IdToPiece(8) == "\u2581\u2581"
    assert [model.GetScore(i) for i in range(len(SCORES))] == SCORES
    assert model.IsUnknown(0) and model.IsControl(1) and model.IsByte(9)
    assert model.EncodeAsPieces("ab") == ["\u2581a", "b"]


@pytest.mark.parametrize(
    "new_zoo, space_prefix, written",
    [(True, False, True), (False, False, False), (False, True, True)],
)
def test_an_older_unsloth_zoo_cannot_carry_the_missing_space(
    tmp_path, monkeypatch, new_zoo, space_prefix, written
):
    # Gemma 2: from tokenizer.model alone the converter cuts runs of spaces differently.
    from unsloth_zoo import llama_cpp

    if new_zoo:
        monkeypatch.setattr(llama_cpp, "_patch_source_tokenizer", lambda *a: a, raising = False)
    else:
        monkeypatch.delattr(llama_cpp, "_patch_source_tokenizer", raising = False)
    _, out = _save_sentencepiece(tmp_path, add_space_prefix = space_prefix)
    assert out.exists() is written


@pytest.mark.parametrize("arch, written", [("gemma2", True), ("gemma3", False)])
def test_gemma_3_converts_from_tokenizer_json(tmp_path, monkeypatch, arch, written):
    # A merged folder converted later: Gemma 2 needs tokenizer.model, Gemma 3 would only get worse by it.
    from unsloth_zoo import llama_cpp

    monkeypatch.setattr(llama_cpp, "_patch_source_tokenizer", lambda *a: a, raising = False)
    _save_sentencepiece(tmp_path, add_space_prefix = False)
    header = (tmp_path / "tok.gguf").read_bytes()
    name = struct.pack("<Q", 20) + b"general.architecture" + struct.pack("<I", 8)
    old, new = (name + struct.pack("<Q", len(a)) + a.encode() for a in ("llama", arch))
    assert old in header
    (tmp_path / "gemma.gguf").write_bytes(header.replace(old, new))
    source = (str(tmp_path / "gemma.gguf"),)
    tokenizer = types.SimpleNamespace(_unsloth_gguf_sentencepiece_source = source, get_vocab = dict)
    out = tmp_path / "tokenizer.model"
    assert gp.write_gguf_sentencepiece_model(tokenizer, str(out)) is written
    assert out.exists() is written


def test_the_pre_tokenizer_name_is_saved(tmp_path):
    # The converter cannot tell MiniMax-M2 from its tokenizer once a BOS is in front, and stopped.
    alphabet = _alphabet() + ["~~"]
    kv = {
        "general.architecture": "llama",
        "llama.context_length": 64,
        "llama.embedding_length": 64,
        "llama.block_count": 1,
        "llama.feed_forward_length": 128,
        "llama.attention.head_count": 4,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "minimax-m2",
        "tokenizer.ggml.tokens": alphabet,
        "tokenizer.ggml.token_type": [1] * len(alphabet),
        "tokenizer.ggml.merges": ["~ ~"],
        "tokenizer.ggml.eos_token_id": 0,
    }
    _write(tmp_path / "tok.gguf", kv)
    tokenizer = _gguf_load.load_gguf_tokenizer_if_missing(str(tmp_path), "tok.gguf")
    tokenizer.save_pretrained(str(tmp_path / "saved"))
    config = json.loads((tmp_path / "saved" / "tokenizer_config.json").read_text(encoding = "utf-8"))
    assert config["unsloth_gguf_pre"] == "minimax-m2"
    assert not (tmp_path / "saved" / "tokenizer.model").exists()


def test_an_unknown_token_the_gguf_cannot_spell_adds_no_token(tmp_path):
    # Phi-4 and Phi-4-mini: "\ufffd" became a new token behind the vocabulary, so the embedding was resized.
    alphabet = _alphabet()
    replacement = "\u00ef\u00bf\u00bd"  # U+FFFD, byte by byte
    kv = {
        "general.architecture": "llama",
        "llama.context_length": 64,
        "llama.embedding_length": 64,
        "llama.block_count": 1,
        "llama.feed_forward_length": 128,
        "llama.attention.head_count": 4,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "dbrx",
        "tokenizer.ggml.tokens": [*alphabet, "\u00ef\u00bf", "\ufffd"],
        "tokenizer.ggml.token_type": [1] * (len(alphabet) + 1) + [3],
        "tokenizer.ggml.merges": ["\u00ef \u00bf", "\u00ef\u00bf \u00bd"],
        "tokenizer.ggml.eos_token_id": 0,
        "tokenizer.ggml.unknown_token_id": len(alphabet) + 1,
    }
    _write(tmp_path / "tok.gguf", kv)
    tokenizer = _gguf_load.load_gguf_tokenizer_if_missing(str(tmp_path), "tok.gguf")
    assert len(tokenizer) == len(alphabet) + 2
    assert (tokenizer.unk_token, tokenizer.unk_token_id) == (replacement, len(alphabet) + 1)
    assert tokenizer("\ufffd", add_special_tokens = False)["input_ids"] == [len(alphabet) + 1]


def test_the_export_names_the_source_file(tmp_path, monkeypatch):
    monkeypatch.delenv(gp.GGUF_SOURCE_TOKENIZER_ENV, raising = False)
    _write(tmp_path / "m.gguf", {"general.architecture": "llama"})
    model = types.SimpleNamespace()
    where = {"token": None, "revision": None, "cache_dir": None, "subfolder": None}
    gp._remember_gguf_tokenizer_source(model, str(tmp_path), "m.gguf", where, None, str(tmp_path))
    assert model._unsloth_gguf_tokenizer_source == str(tmp_path / "m.gguf")
    with gp.gguf_source_tokenizer_for_export(model):
        assert os.environ[gp.GGUF_SOURCE_TOKENIZER_ENV] == str(tmp_path / "m.gguf")
    assert gp.GGUF_SOURCE_TOKENIZER_ENV not in os.environ
    with gp.gguf_source_tokenizer_for_export(types.SimpleNamespace()):
        assert gp.GGUF_SOURCE_TOKENIZER_ENV not in os.environ


def _reload_and_save(tmp_path, folder):
    from transformers import AutoTokenizer

    where = {"token": None, "revision": None, "cache_dir": None, "subfolder": None}
    model, tokenizer = types.SimpleNamespace(), AutoTokenizer.from_pretrained(str(folder))
    source = str(tmp_path / "tok.gguf")
    gp._remember_gguf_tokenizer_source(model, str(folder), source, where, tokenizer, str(folder))
    assert model._unsloth_gguf_tokenizer_source == source
    tokenizer.save_pretrained(str(tmp_path / "again"))
    return tmp_path / "again" / "tokenizer.model"


@pytest.mark.parametrize("old_adapter", [False, True])
def test_a_reloaded_adapter_names_the_gguf_of_its_base(tmp_path, old_adapter):
    from transformers import AutoTokenizer

    _, saved = _save_sentencepiece(tmp_path)
    adapter = str(saved.parent)
    if old_adapter:
        saved.unlink()  # saved before tokenizer.model was written
    config = {"base_model_name_or_path": str(tmp_path), "peft_type": "LORA"}
    (saved.parent / "adapter_config.json").write_text(json.dumps(config))
    model, tokenizer = types.SimpleNamespace(), AutoTokenizer.from_pretrained(adapter)
    where = {"token": None, "revision": None, "cache_dir": None, "subfolder": None}
    gp._remember_gguf_tokenizer_source(model, adapter, "tok.gguf", where, tokenizer, adapter)
    assert model._unsloth_gguf_tokenizer_source == str(tmp_path / "tok.gguf")
    tokenizer.save_pretrained(str(tmp_path / "again"))
    assert (tmp_path / "again" / "tokenizer.model").exists()


def test_the_original_tokenizer_model_wins_over_a_rebuilt_one(tmp_path):
    _, saved = _save_sentencepiece(tmp_path)
    saved.write_bytes(b"original")
    assert _reload_and_save(tmp_path, saved.parent).read_bytes() == b"original"


def test_a_temporary_adapter_folder_falls_back_to_the_gguf(tmp_path):
    # Unsloth Studio loads an adapter whose GGUF moved through a temporary folder.
    import shutil

    from transformers import AutoTokenizer

    _, saved = _save_sentencepiece(tmp_path)
    want, folder = saved.read_bytes(), str(tmp_path / "staged")
    shutil.copytree(saved.parent, folder)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    gguf = str(tmp_path / "tok.gguf")
    gp._remember_gguf_tokenizer_source(types.SimpleNamespace(), folder, gguf, {}, tokenizer, folder)
    shutil.rmtree(folder)
    tokenizer.save_pretrained(str(tmp_path / "again"))
    assert (tmp_path / "again" / "tokenizer.model").read_bytes() == want


@pytest.mark.parametrize("local", [True, False])
def test_without_a_network_the_gguf_is_the_source(tmp_path, monkeypatch, local):
    import socket

    lookups = []

    def no_network(host, *args, **kwargs):
        lookups.append(host)
        raise socket.gaierror(-2, "no network")

    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    gguf, repo = str(tmp_path / "tok.gguf"), str(tmp_path) if local else "some-user/some-adapter"
    tokenizer = types.SimpleNamespace(name_or_path = repo)
    gp._remember_gguf_sentencepiece(tokenizer, {repo}, gguf, {"cache_dir": str(tmp_path)})
    assert tokenizer._unsloth_gguf_sentencepiece_source[-1] == gguf
    assert not (local and lookups)
    lookups.clear()
    tokenizer = types.SimpleNamespace(name_or_path = repo)
    where = {"cache_dir": str(tmp_path), "local_files_only": True}
    gp._remember_gguf_sentencepiece(tokenizer, {repo}, gguf, where)
    assert tokenizer._unsloth_gguf_sentencepiece_source[-1] == gguf and lookups == []


def test_a_replaced_special_token_is_spelled_as_in_the_tokenizer(tmp_path):
    spm = pytest.importorskip("sentencepiece")
    _, saved = _save_sentencepiece(tmp_path)
    for file in saved.parent.glob("*.json"):
        text = file.read_text(encoding = "utf-8")
        file.write_text(text.replace("</s>", "<|im_end|>"), encoding = "utf-8")
    saved.unlink()
    model = spm.SentencePieceProcessor(model_file = str(_reload_and_save(tmp_path, saved.parent)))
    assert model.IdToPiece(2) == "<|im_end|>" and model.IsControl(2)


def test_two_ggufs_of_one_folder_keep_their_own_scores(tmp_path):
    spm = pytest.importorskip("sentencepiece")
    _save_sentencepiece(tmp_path)
    data = (tmp_path / "tok.gguf").read_bytes()
    first, second = struct.pack("<f", -9.0), struct.pack("<f", -5.0)
    assert data.count(first) == 1
    (tmp_path / "other.gguf").write_bytes(data.replace(first, second))
    loaded = {
        score: _gguf_load.load_gguf_tokenizer_if_missing(str(tmp_path), name)
        for score, name in ((-9.0, "tok.gguf"), (-5.0, "other.gguf"))
    }
    for score, tokenizer in loaded.items():
        out = tmp_path / "saved"  # the second save replaces the file of the first
        tokenizer.save_pretrained(str(out))
        model = spm.SentencePieceProcessor(model_file = str(out / "tokenizer.model"))
        assert model.GetScore(3) == score


@pytest.mark.parametrize("original", [False, True])
def test_a_save_without_tokenizer_model_removes_only_a_rebuilt_one(tmp_path, original):
    # The converter would read the vocabulary of the model that was saved into this folder before.
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    _, saved = _save_sentencepiece(tmp_path)
    if original:
        saved.write_bytes(b"original")
    other = PreTrainedTokenizerFast(tokenizer_object = Tokenizer(models.BPE({"a": 0}, [])))
    other.save_pretrained(str(saved.parent))
    assert saved.exists() is original


def test_a_second_save_without_the_gguf_keeps_the_rebuilt_model(tmp_path):
    _save_sentencepiece(tmp_path)
    tokenizer = _gguf_load.load_gguf_tokenizer_if_missing(str(tmp_path), "tok.gguf")
    out = tmp_path / "used"
    tokenizer.save_pretrained(str(out))
    want = (out / "tokenizer.model").read_bytes()
    (tmp_path / "tok.gguf").unlink()
    tokenizer.save_pretrained(str(out))
    assert (out / "tokenizer.model").read_bytes() == want


def test_a_tokenizer_saved_back_keeps_its_own_rebuilt_model(tmp_path):
    import shutil

    from transformers import AutoTokenizer

    _, saved = _save_sentencepiece(tmp_path)
    want, used = saved.read_bytes(), tmp_path / "used"
    shutil.copytree(saved.parent, used)
    (used / "tokenizer.model").write_bytes(want + b"\x00")  # rebuilt for another model
    tokenizer = AutoTokenizer.from_pretrained(str(saved.parent))
    for folder in (saved.parent, used):
        tokenizer.save_pretrained(str(folder))
        assert (folder / "tokenizer.model").read_bytes() == want


def test_without_the_gguf_reader_no_save_is_hooked(tmp_path, monkeypatch):
    _write(tmp_path / "m.gguf", {"general.architecture": "llama"})
    monkeypatch.setattr(gp, "_gguf_tokenizer_mapping", lambda: None)
    folder, model = str(tmp_path), types.SimpleNamespace()
    tokenizer = types.SimpleNamespace(name_or_path = folder)
    gp._remember_gguf_tokenizer_source(model, folder, "m.gguf", {}, tokenizer, folder)
    assert model._unsloth_gguf_tokenizer_source == str(tmp_path / "m.gguf")
    assert not hasattr(tokenizer, "_unsloth_gguf_sentencepiece_source")
