# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tokenizer edits keep working when the tokenizers 1.x API shape shows up.

tokenizers 1.x moves encode / decode / get_vocab to ``Tokenizer.compile()``, drops the ByteLevel
pre-tokenizer and string TemplateProcessing, and runs no component alone; transformers may then
report ``is_fast = False`` for a Rust-backed tokenizer. These tests put that shape on tokenizers
0.x and check the result matches the plain 0.x one."""

import base64
import importlib.util
import json
import os
import types

import pytest
import tokenizers
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

import unsloth.tokenizer_utils as tu

VOCAB = {"<unk>": 0, "<s>": 1, "</s>": 2, "hello": 3, "world": 4}

_PATH = os.path.join(os.path.dirname(__file__), os.pardir, "unsloth", "models", "mistral_format.py")
_spec = importlib.util.spec_from_file_location("_unsloth_mistral_format_v1", _PATH)
mf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mf)


class _CompileOnly:
    """A tokenizers 1.x style config: edits and JSON, but encoding only through compile()."""

    def __init__(self, backend):
        self._backend = backend

    def compile(self):
        return self._backend

    def to_str(self, pretty = False):
        return self._backend.to_str(pretty)

    def __getattr__(self, name):
        if name in ("encode", "decode", "get_vocab", "encode_batch", "from_str"):
            raise AttributeError(name)
        return getattr(self._backend, name)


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


@pytest.fixture
def reports_not_fast(monkeypatch):
    """transformers' view of a Rust-backed tokenizer under tokenizers 1.x (no offsets)."""

    def apply(tokenizer):
        monkeypatch.setattr(type(tokenizer), "is_fast", property(lambda self: False))
        assert not tokenizer.is_fast
        return tokenizer

    return apply


def test_helpers_detect_the_backend_not_is_fast(tmp_path, reports_not_fast):
    from unsloth.tokenizers_compat import backend_from_str, encoding_view, has_rust_backend

    tokenizer = reports_not_fast(AutoTokenizer.from_pretrained(_tiny_tokenizer(tmp_path)))
    assert has_rust_backend(tokenizer)
    assert not has_rust_backend(types.SimpleNamespace(is_fast = False))
    # A wrapper backend without from_str still round-trips through tokenizers' own.
    wrapped = _CompileOnly(tokenizer._tokenizer)
    rebuilt = backend_from_str(wrapped, wrapped.to_str())
    assert rebuilt.encode("hello world").ids == [3, 4]
    assert encoding_view(wrapped).encode("hello world").ids == [3, 4]
    assert encoding_view(tokenizer._tokenizer) is tokenizer._tokenizer


def test_tokenizer_json_probe_runs_on_a_compile_only_tokenizer(tmp_path, monkeypatch):
    path = os.path.join(_tiny_tokenizer(tmp_path), "tokenizer.json")
    tu._reference_probe.cache_clear()
    expected = tu._reference_probe(path, 0, 0)
    assert expected[0] is not None
    tu._reference_probe.cache_clear()

    class _V1Tokenizer:
        @staticmethod
        def from_file(file):
            return _CompileOnly(Tokenizer.from_file(file))

    monkeypatch.setattr(tokenizers, "Tokenizer", _V1Tokenizer)
    try:
        # None would mean the tokenizer.json repair silently switched itself off.
        assert tu._reference_probe(path, 0, 1) == expected
    finally:
        tu._reference_probe.cache_clear()


def test_check_tokenizer_repair_does_not_depend_on_is_fast(tmp_path, reports_not_fast):
    path = _tiny_tokenizer(tmp_path, sep_token = "<sep>")
    tokenizer = reports_not_fast(AutoTokenizer.from_pretrained(path))
    weight = types.SimpleNamespace(shape = (len(VOCAB), 4))
    model = types.SimpleNamespace(
        model = types.SimpleNamespace(embed_tokens = types.SimpleNamespace(weight = weight))
    )
    tokenizer = tu.check_tokenizer(model, tokenizer, model_name = path)
    assert max(tokenizer.added_tokens_decoder) < len(VOCAB)
    assert tokenizer.sep_token is None
    assert max(tokenizer("hello <sep> world").input_ids) < len(VOCAB)


def test_get_chat_template_maps_eos_when_is_fast_is_false(tmp_path, reports_not_fast):
    from unsloth.chat_templates import get_chat_template

    path = _tiny_tokenizer(tmp_path)
    reference = get_chat_template(AutoTokenizer.from_pretrained(path), chat_template = "chatml")
    assert reference.eos_token == "<|im_end|>"
    tokenizer = reports_not_fast(AutoTokenizer.from_pretrained(path))
    tokenizer = get_chat_template(tokenizer, chat_template = "chatml")
    # Without the backend edit the template's stop word stays out of the vocab and the old EOS remains.
    assert tokenizer.eos_token == "<|im_end|>"
    assert tokenizer.eos_token_id == reference.eos_token_id == VOCAB["</s>"]
    assert tokenizer("hello <|im_end|>").input_ids == reference("hello <|im_end|>").input_ids


def _tiny_tekken(path):
    words = [b"he", b"ll", b"hell", b"hello", b" w", b"or", b" wor", b"ld", b" world", b"12"]
    vocab = [bytes([b]) for b in range(256)] + words
    specials = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "<pad>"]
    tekken = {
        "config": {
            "pattern": r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            "num_vocab_tokens": len(vocab) + len(specials),
            "default_vocab_size": len(vocab) + len(specials),
            "default_num_special_tokens": len(specials),
            "version": "v13",
        },
        "vocab": [
            {"rank": i, "token_bytes": base64.b64encode(t).decode(), "token_str": None}
            for i, t in enumerate(vocab)
        ],
        "special_tokens": [
            {"rank": i, "token_str": s, "is_control": True} for i, s in enumerate(specials)
        ],
    }
    with open(path, "w") as f:
        json.dump(tekken, f)
    return tekken


def _write_tekken_tokenizer(tmp_path):
    src, view = tmp_path / "src", tmp_path / "view"
    src.mkdir()
    view.mkdir()
    _tiny_tekken(src / "tekken.json")
    mf._write_tokenizer_from_tekken(
        str(src / "tekken.json"), str(view), lambda name: str(tmp_path / name)
    )
    with open(view / "tokenizer.json", encoding = "utf-8") as f:
        return f.read(), str(view)


def _tekken_with_the_0x_api(tmp_path):
    """The construction the tekken writer used before: the 0.x component API."""
    from tokenizers import Regex, decoders, processors
    from tokenizers.models import BPE

    tekken = _tiny_tekken(tmp_path / "ref_tekken.json")
    config = tekken["config"]
    n_special = config["default_num_special_tokens"]
    special_strs = [t["token_str"] for t in tekken["special_tokens"]]
    enc = mf._bytes_to_unicode()
    ranks = {}
    for entry in tekken["vocab"]:
        ranks["".join(enc[b] for b in base64.b64decode(entry["token_bytes"]))] = len(ranks)
    merges = []
    for token, rank in ranks.items():
        local = [
            (token[:i], token[i:])
            for i in range(1, len(token))
            if token[:i] in ranks and token[i:] in ranks
        ]
        local.sort(key = lambda pair: (ranks[pair[0]], ranks[pair[1]]))
        merges.extend((a, b, rank) for a, b in local)
    merges.sort(key = lambda merge: merge[2])
    vocab = {token: i for i, token in enumerate(special_strs)}
    vocab.update({token: rank + n_special for token, rank in ranks.items()})
    tokenizer = Tokenizer(BPE(vocab, [(a, b) for a, b, _ in merges], ignore_merges = True))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(config["pattern"]), behavior = "isolated", invert = False),
            pre_tokenizers.ByteLevel(add_prefix_space = False, use_regex = False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(special_strs)
    bos = special_strs[1]
    tokenizer.post_processor = processors.TemplateProcessing(
        single = f"{bos} $A", pair = f"{bos} $A $B", special_tokens = [(bos, 1)]
    )
    return tokenizer


@pytest.mark.skipif(
    not hasattr(pre_tokenizers, "ByteLevel"), reason = "needs the tokenizers 0.x component API"
)
def test_tekken_tokenizer_json_matches_the_0x_construction(tmp_path):
    written, _ = _write_tekken_tokenizer(tmp_path)
    reference = _tekken_with_the_0x_api(tmp_path)
    assert json.loads(written) == json.loads(reference.to_str())


def test_tekken_tokenizer_needs_no_0x_only_components(tmp_path, monkeypatch):
    expected = None
    if hasattr(pre_tokenizers, "ByteLevel"):
        expected = _tekken_with_the_0x_api(tmp_path).encode("hello world 12 é").ids
    from tokenizers import processors

    original = processors.TemplateProcessing

    def ids_only(
        *args,
        special_tokens = None,
        **kwargs,
    ):
        if special_tokens is not None or any(isinstance(v, str) for v in kwargs.values()):
            raise TypeError(
                "TemplateProcessing.__new__() got an unexpected keyword argument 'special_tokens'"
            )
        return original(*args, **kwargs)

    monkeypatch.delattr(pre_tokenizers, "ByteLevel", raising = False)
    monkeypatch.setattr(processors, "TemplateProcessing", ids_only)
    _, view = _write_tekken_tokenizer(tmp_path)
    monkeypatch.undo()
    backend = Tokenizer.from_file(os.path.join(view, "tokenizer.json"))
    backend = backend if hasattr(backend, "encode") else backend.compile()
    ids = backend.encode("hello world 12 é").ids
    assert ids[:4] == [1, 6 + 256 + 3, 6 + 256 + 8, 6 + ord(" ")]
    if expected is not None:
        assert ids == expected


def test_engram_normalizer_without_normalize_str(monkeypatch):
    modeling = pytest.importorskip("unsloth.models.deepseek_v41.modeling")
    samples = [
        "Hello",
        " ",
        "  \t\n",
        "Café",
        "ΑΣ",
        "İstanbul",
        "ﬃ",
        "\x1c a \x1c",
        "naïve  Zürich",
        "नमस्ते",
        "",
        "ǅ",
    ]
    backend = types.SimpleNamespace(
        decode = lambda ids, skip_special_tokens: samples[ids[0]],
        id_to_token = lambda i: f"<id{i}>",
    )

    class _Tok:
        backend_tokenizer = backend

        def __len__(self):
            return len(samples)

    expected = modeling.build_compressed_token_map(_Tok())
    original = normalizers.Sequence

    class _NoStandalone:
        def __init__(self, steps):
            self._inner = original(steps)

    monkeypatch.setattr(normalizers, "Sequence", _NoStandalone)
    assert modeling.build_compressed_token_map(_Tok()) == expected
    for text in samples:
        assert modeling._engram_normalize(text) == expected_normalized(original, text)


def expected_normalized(sequence, text):
    from tokenizers import Regex
    sentinel = ""
    return sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    ).normalize_str(text)
