# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import struct
from types import SimpleNamespace

import pytest

from utils.audio_tokens import SNAC_PROBE_TOKEN_IDS
from utils.models import gguf_metadata
from utils.models.gguf_metadata import classify_gguf_tts_audio_prefix, read_gguf_tts_audio_type

from ._stub_unsloth import stubbed_unsloth


def test_outetts_v3_speakerless_prompt_stops_before_generated_features():
    from core.inference.chat_template_helpers import build_dac_tts_prompt
    from core.inference.llama_cpp import LlamaCppBackend

    expected = "<|im_start|>\n<|text_start|>Read this aloud.<|text_end|>\n<|audio_start|>\n"

    assert build_dac_tts_prompt("Read this aloud.") == expected
    assert LlamaCppBackend._TTS_PROMPTS["dac"][0].format(text = "Read this aloud.") == expected
    assert "<|global_features_start|>" not in expected


def test_native_outetts_uses_the_same_speakerless_prompt(monkeypatch):
    pytest.importorskip("peft")
    import torch

    with stubbed_unsloth():
        from core.inference.inference import InferenceBackend

    captured = []

    def tokenizer(prompts, **_kwargs):
        captured.extend(prompts)
        raise RuntimeError("prompt captured")

    backend = InferenceBackend.__new__(InferenceBackend)
    backend._audio_codec_manager = SimpleNamespace()
    monkeypatch.setattr(backend, "_patch_repetition_penalty_processor", lambda: None)
    with pytest.raises(RuntimeError, match = "prompt captured"):
        backend._generate_dac(
            SimpleNamespace(device = "cpu", dtype = torch.float32),
            tokenizer,
            "Read this aloud.",
            temperature = 0.6,
            top_k = 50,
            top_p = 0.95,
            min_p = 0.0,
            max_new_tokens = 64,
            repetition_penalty = 1.1,
        )
    assert captured == [
        "<|im_start|>\n<|text_start|>Read this aloud.<|text_end|>\n<|audio_start|>\n"
    ]


def test_native_outetts_penalizes_recent_tokens_once_per_row(monkeypatch):
    pytest.importorskip("peft")
    import torch

    with stubbed_unsloth():
        from core.inference.inference import InferenceBackend
    from transformers.generation import utils as generation_utils

    monkeypatch.setattr(InferenceBackend, "_repetition_penalty_patched", False)
    monkeypatch.setattr(generation_utils, "RepetitionPenaltyLogitsProcessor", None)
    InferenceBackend._patch_repetition_penalty_processor()
    processor = generation_utils.RepetitionPenaltyLogitsProcessor(2.0)
    ids = torch.tensor([[3] + [1] * 62 + [0, 9], [1] + [2] * 62 + [4, 8]])
    scores = torch.tensor([[2.0, -3.0, 4.0, 1.0], [-1.0, 6.0, 8.0, 2.0]])
    expected = torch.tensor([[1.0, -6.0, 4.0, 1.0], [-1.0, 6.0, 4.0, 2.0]])
    assert processor(ids, scores) is scores
    torch.testing.assert_close(scores, expected)


def _string(value: str) -> bytes:
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def _write_gguf(
    path,
    tokens,
    token_types = None,
):
    metadata = _string("general.architecture") + struct.pack("<I", 8) + _string("llama")
    if tokens is not None:
        array = struct.pack("<IQ", 8, len(tokens)) + b"".join(_string(t) for t in tokens)
        metadata += _string("tokenizer.ggml.tokens") + struct.pack("<I", 9) + array
        token_types = token_types or [3] * len(tokens)
        types = struct.pack("<IQ", 5, len(token_types)) + struct.pack(
            f"<{len(token_types)}i", *token_types
        )
        metadata += _string("tokenizer.ggml.token_type") + struct.pack("<I", 9) + types
    kv_count = 1 + (2 if tokens is not None else 0)
    path.write_bytes(struct.pack("<IIQQ", 0x46554747, 3, 0, kv_count) + metadata)
    return str(path)


def _snac_vocab():
    """Orpheus codes start where the base vocabulary ends, so the probe ids land on codes."""
    base = [f"t{i}" for i in range(SNAC_PROBE_TOKEN_IDS[0])]
    return [*base, *(f"<custom_token_{i}>" for i in range(10_002))]


@pytest.fixture(autouse = True)
def _clear_cache():
    gguf_metadata._TTS_AUDIO_TYPE_CACHE.clear()


def test_atomic_replacement_invalidates_a_same_size_same_mtime_verdict(tmp_path):
    path = tmp_path / "model.gguf"
    replacement = tmp_path / "replacement.gguf"
    _write_gguf(path, ["<|bicodec_semantic_0|>", "<|bicodec_global_0|>"])
    _write_gguf(replacement, ["x" * 22, "y" * 20])
    assert path.stat().st_size == replacement.stat().st_size
    assert read_gguf_tts_audio_type(str(path)) == "bicodec"
    original = path.stat()
    os.replace(replacement, path)
    os.utime(path, ns = (path.stat().st_atime_ns, original.st_mtime_ns))
    assert path.stat().st_size == original.st_size
    assert path.stat().st_mtime_ns == original.st_mtime_ns
    assert read_gguf_tts_audio_type(str(path)) is None


@pytest.mark.parametrize(
    ("key", "element_type"),
    (("tokenizer.ggml.tokens", 8), ("tokenizer.ggml.token_type", 5)),
)
def test_oversized_vocabulary_arrays_are_rejected_before_allocation(tmp_path, key, element_type):
    path = tmp_path / f"oversized-{element_type}.gguf"
    metadata = (
        _string(key)
        + struct.pack("<I", 9)
        + struct.pack("<IQ", element_type, gguf_metadata._MAX_GGUF_VOCAB_ENTRIES + 1)
    )
    path.write_bytes(struct.pack("<IIQQ", 0x46554747, 3, 0, 1) + metadata)
    assert gguf_metadata._parse_gguf_marker_tokens(str(path)) is None


def test_the_switch_probe_reads_the_variant_the_load_will_open(tmp_path, monkeypatch):
    import routes.inference as inference_route
    from utils.models import model_config

    speech = _write_gguf(
        tmp_path / "model-Q8_0.gguf", ["<|bicodec_semantic_0|>", "<|bicodec_global_0|>"]
    )
    text = _write_gguf(tmp_path / "model-Q4_K_M.gguf", ["<|im_start|>"])
    monkeypatch.setattr(
        model_config,
        "_find_local_gguf_by_variant",
        lambda _d, variant, *_a: speech if variant == "Q8_0" else text,
    )
    assert inference_route._target_speech_audio_type(str(tmp_path), True, "Q8_0") == "bicodec"
    assert inference_route._target_speech_audio_type(str(tmp_path), True, "Q4_K_M") is None
    monkeypatch.setattr(model_config, "detect_gguf_model", lambda _p, *_a: speech)
    assert inference_route._target_speech_audio_type(speech, True) == "bicodec"


@pytest.mark.parametrize(
    "tokens,types,expected",
    [
        (["<|bicodec_semantic_0|>", "<|bicodec_global_0|>"], None, "bicodec"),
        (["<|c1_0|>", "<|c2_0|>"], None, "dac"),
        (["<|c1_0|>", "<|c2_0|>"], [1, 1], None),
        (["<|bicodec_semantic_0|>"], None, None),
        (["<|audio|>", "<|c1_0|>", "<|c2_0|>"], None, None),
        (["<|audio_start|>", "<|audio_end|>"], None, None),
        (["hello", "<|im_start|>"], None, None),
        (None, None, None),
    ],
)
def test_gguf_speech_vocabulary(tmp_path, tokens, types, expected):
    path = _write_gguf(tmp_path / "model.gguf", tokens, types)
    assert read_gguf_tts_audio_type(path) == expected


@pytest.mark.parametrize("offset,expected", [(0, "snac"), (8, None)])
def test_snac_requires_runtime_probe_positions(tmp_path, offset, expected):
    assert (
        read_gguf_tts_audio_type(
            _write_gguf(tmp_path / "snac.gguf", ["pad"] * offset + _snac_vocab())
        )
        == expected
    )


def test_remote_prefix_rejects_truncation(tmp_path):
    from pathlib import Path

    path = _write_gguf(tmp_path / "model.gguf", ["<|c1_0|>", "<|c2_0|>"])
    data = Path(path).read_bytes()
    assert classify_gguf_tts_audio_prefix(data) == ("dac", True)
    assert classify_gguf_tts_audio_prefix(data[:-1]) == (None, False)


class _ProbeServer:
    """Fake llama-server: an id past the vocab answers 500, as llama.cpp does."""

    def __init__(self, vocab):
        self.vocab = vocab
        self.detokenized = []

    def __call__(self, *_a, **_kw):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def post(self, url, json):
        if url.endswith("/detokenize"):
            (tid,) = json["tokens"]
            self.detokenized.append(tid)
            if tid >= len(self.vocab):
                return SimpleNamespace(status_code = 500, json = lambda: {})
            return SimpleNamespace(status_code = 200, json = lambda: {"content": self.vocab[tid]})
        return SimpleNamespace(status_code = 200, json = lambda: {"tokens": [1, 2]})


def _probe(monkeypatch, vocab, vocab_size):
    from core.inference import llama_cpp
    from core.inference.llama_cpp import LlamaCppBackend

    server = _ProbeServer(vocab)
    monkeypatch.setattr(llama_cpp.httpx, "Client", server)
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._process = object()
    backend._healthy = True
    backend._port = 1
    backend._api_key = None
    backend._vocab_size = vocab_size
    return backend._detect_audio_type_strict(), server.detokenized


def test_snac_probe_skips_ids_past_a_smaller_vocab(monkeypatch):
    # Laguna-S-2.1: 100352 tokens; detokenizing 128258 logged a range-check 500 (#10336).
    vocab = [f"t{i}" for i in range(100352)]
    detected, detokenized = _probe(monkeypatch, vocab, len(vocab))
    assert detected is None
    assert detokenized == []


def test_snac_probe_still_detects_orpheus(monkeypatch):
    vocab = _snac_vocab()
    detected, detokenized = _probe(monkeypatch, vocab, len(vocab))
    assert detected == "snac"
    assert detokenized == list(SNAC_PROBE_TOKEN_IDS)


def test_snac_probe_runs_when_the_vocab_size_is_unknown(monkeypatch):
    detected, detokenized = _probe(monkeypatch, _snac_vocab(), None)
    assert detected == "snac"
    assert detokenized == list(SNAC_PROBE_TOKEN_IDS)
