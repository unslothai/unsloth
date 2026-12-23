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

import json
import struct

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


def _load(
    folder,
    pre,
    words = (),
    merges = (),
    special = (),
    arch = "llama",
    hub = None,
    **extra,
):
    if not merges:  # a GGUF array needs an entry
        words, merges = [*words, "~~"], ["~ ~"]
    tokens = _alphabet() + list(words) + list(special)
    kinds = [1] * (len(tokens) - len(special)) + [3] * len(special)
    kv = {
        "general.architecture": arch,
        "general.name": "some-model",
        f"{arch}.context_length": 64,
        f"{arch}.embedding_length": 64,
        f"{arch}.block_count": 1,
        f"{arch}.feed_forward_length": 128,
        f"{arch}.attention.head_count": 4,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": kinds,
        "tokenizer.ggml.merges": list(merges),
        "tokenizer.ggml.eos_token_id": 0,
        **{k.replace("__", "."): v for k, v in extra.items()},
    }
    if pre is not None:
        kv["tokenizer.ggml.pre"] = pre
    _write(folder / "tok.gguf", kv)
    return _gguf_load.load_gguf_tokenizer_if_missing(str(folder), "tok.gguf", **(hub or {}))


def _cut(tokenizer, text):
    return [tokenizer.decode([i]) for i in tokenizer(text, add_special_tokens = False)["input_ids"]]


@pytest.mark.parametrize("pre", ["llama-bpe", "glm4", "tekken", "qwen4"])
def test_a_word_of_the_vocabulary_stays_whole(tmp_path, pre):
    # Llama 3's " Việt" has no merge path to its own token: the GGUF tokenizer gave 3 tokens.
    tokenizer = _load(tmp_path, pre, words = ["ab", "xyz"], merges = ["a b"])
    assert _cut(tokenizer, "xyz") == ["xyz"]
    assert _cut(tokenizer, "abx") == ["ab", "x"]


@pytest.mark.parametrize(
    "pre, extra, composed",
    [
        ("qwen2", {}, True),
        ("qwen35", {}, True),
        ("gpt-4o", {"tokenizer__ggml__normalizer__nfc": True}, True),
        ("llama-bpe", {}, False),
    ],
)
def test_separate_accents_are_composed_where_the_model_does(tmp_path, pre, extra, composed):
    tokenizer = _load(tmp_path, pre, **extra)
    ids = lambda text: tokenizer(text, add_special_tokens = False)["input_ids"]
    assert (ids("cafe\u0301") == ids("caf\u00e9")) is composed


def test_seed_coder_split(tmp_path):
    tokenizer = _load(tmp_path, "seed-coder", words = [".g"], merges = [". g"])
    assert _cut(tokenizer, "e.g.") == ["e", ".g", "."]


def test_falcon3_split(tmp_path):
    # transformers' table gives Falcon3 the Llama 3 split, which joins "'" with the letters after it.
    tokenizer = _load(tmp_path, "falcon3", words = ["'t", "ti"], merges = ["' t", "t i"])
    assert _cut(tokenizer, "'tis") == ["'", "ti", "s"]


def test_phi_special_tokens_swallow_whitespace(tmp_path):
    chat = ["<|user|>", "<|end|>", "<|endoftext|>"]
    phi4_mini = _load(tmp_path, "gpt-4o", special = chat, arch = "phi3", phi3__rope__dimension_count = 16)
    assert _cut(phi4_mini, "<|user|>\n a<|end|> b") == ["<|user|>", "a", "<|end|>", "b"]
    assert _cut(phi4_mini, "<|endoftext|>\na") == ["<|endoftext|>", "\n", "a"]
    assert _cut(_load(tmp_path, "gpt-4o", special = chat), "<|user|>\na") == ["<|user|>", "\n", "a"]
    phi4 = _load(tmp_path, "dbrx", special = ["<|im_sep|>", "<|dummy_0|>"])
    assert _cut(phi4, "a <|im_sep|>\nb") == ["a", "<|im_sep|>", "b"]


def _original(path, tokens):
    from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers

    original = Tokenizer(models.BPE(vocab = {t: i for i, t in enumerate(tokens)}, merges = []))
    original.normalizer = normalizers.Lowercase()
    original.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(r"\d+|\D+"), behavior = "isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space = False, use_regex = False),
        ]
    )
    state = json.loads(original.to_str())
    state["model"]["ignore_merges"] = True
    path.write_text(json.dumps(state), encoding = "utf-8")
    return str(path)


BASE = {"general__base_model__0__repo_url": "https://huggingface.co/some/Original"}


def test_an_unknown_pre_tokenizer_takes_the_original_rules(tmp_path, monkeypatch, capsys):
    path = _original(tmp_path / "tokenizer_original.json", _alphabet() + ["x-y", "~~"])
    asked = []

    def download(repo, filename, **kwargs):
        asked.append((repo, filename))
        return path

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    tokenizer = _load(tmp_path, "brand-new", words = ["x-y"], **BASE)
    assert asked == [("some/Original", "tokenizer.json")]
    assert _cut(tokenizer, "X-Y1") == ["x-y", "1"]
    assert "read from tokenizer.json of some/Original" in capsys.readouterr().out


@pytest.mark.parametrize("why", ["unreachable", "another vocabulary", "no repo named"])
def test_an_unknown_pre_tokenizer_warns_once(tmp_path, monkeypatch, capsys, why):
    path = _original(tmp_path / "tokenizer_original.json", list(reversed(_alphabet())))

    def download(repo, filename, **kwargs):
        if why == "another vocabulary":
            return path
        raise OSError("offline")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    extra = {} if why == "no repo named" else BASE
    tokenizer = _load(
        tmp_path, None if why == "no repo named" else "brand-new", words = ["x-y"], **extra
    )
    assert _cut(tokenizer, "x-y") == ["x", "-", "y"]
    assert capsys.readouterr().out.count("WARNING: some-model: ") == 1


def test_an_unknown_pre_tokenizer_keeps_the_nfc_flag_of_the_file(tmp_path, monkeypatch):
    def download(repo, filename, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    tokenizer = _load(tmp_path, "brand-new", tokenizer__ggml__normalizer__nfc = True, **BASE)
    ids = lambda text: tokenizer(text, add_special_tokens = False)["input_ids"]
    assert ids("cafe\u0301") == ids("caf\u00e9")


def test_the_original_rules_are_read_from_the_given_cache_dir(tmp_path, monkeypatch):
    snapshot = tmp_path / "hub" / "models--some--Original" / "snapshots" / ("0" * 40)
    snapshot.mkdir(parents = True)
    _original(snapshot / "tokenizer.json", _alphabet() + ["x-y", "~~"])
    refs = tmp_path / "hub" / "models--some--Original" / "refs"
    refs.mkdir()
    (refs / "main").write_text("0" * 40)
    hub = {"cache_dir": str(tmp_path / "hub"), "local_files_only": True}
    tokenizer = _load(tmp_path, "brand-new", words = ["x-y"], hub = hub, **BASE)
    assert _cut(tokenizer, "X-Y1") == ["x-y", "1"]


def test_the_rules_are_scoped(tmp_path):
    from transformers.integrations import gguf
    from transformers.integrations.gguf import gguf_tokenizer_mapping as mapping

    before = gguf.convert_gguf_tokenizer, gguf.get_gguf_tokenizer, mapping.convert_gguf_tokenizer
    _load(tmp_path, "qwen2")
    assert before == (
        gguf.convert_gguf_tokenizer,
        gguf.get_gguf_tokenizer,
        mapping.convert_gguf_tokenizer,
    )
