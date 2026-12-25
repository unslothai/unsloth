# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest


def _reading_backend(monkeypatch, take):
    """``take(text, max_tokens)`` returns ``(samples, tokens, finish_reason)``."""
    from core.inference import mlx_inference

    class _Result:
        sample_rate, prompt_tokens, prompt_tps, generation_tps = 24000, 10, 100.0, 20.0

        def __init__(self, samples, tokens, finish_reason):
            self.audio = np.array(samples, dtype = np.float32)
            self.generation_tokens, self.finish_reason = tokens, finish_reason

        def to_wav_bytes(self):
            return self.audio.tobytes()

    def generate(model, processor, prompt, max_tokens, **kwargs):
        return _Result(*take(prompt, max_tokens))

    render = lambda processor, model, messages, num_images: messages[-1]["content"]
    monkeypatch.setattr(mlx_inference, "_render_registered_vlm_prompt", render)
    monkeypatch.setitem(sys.modules, "mlx_vlm.generate", SimpleNamespace(generate_audio = generate))
    backend = mlx_inference.MLXInferenceBackend()
    backend._model, backend._processor = SimpleNamespace(), SimpleNamespace(tokenizer = None)
    backend.active_model_name = "m"
    backend.models = {"m": {"audio_type": "audio_vlm", "audio_workflows": ["speak"]}}
    return backend


def _heard(wav):
    return np.frombuffer(wav, dtype = np.float32).tolist()


_LONG_TEXT = " ".join(f"Sentence {n} tells of the weather in London today." for n in range(16))


def test_mlx_reads_long_text_in_parts_as_one_clip(monkeypatch):
    read = []

    def take(text, max_tokens):
        read.append(text)
        return [len(read)] * 2, 50, "stop"

    backend = _reading_backend(monkeypatch, take)
    wav, rate = backend.generate_audio_response(_LONG_TEXT)

    assert " ".join(read) == _LONG_TEXT
    assert len(read) == 4 and all(len(p) <= 240 and p.endswith("today.") for p in read)
    assert (_heard(wav), rate) == ([1, 1, 2, 2, 3, 3, 4, 4], 24000)
    stats = backend.last_generation_stats
    assert (stats["finish_reason"], stats["truncated"]) == ("stop", False)
    # Each part's 50 tokens take 2.5 s after its first one: 4 x 49 tokens in 10 s.
    assert stats["timings"]["predicted_ms"] == pytest.approx(10_000.0)
    assert stats["timings"]["predicted_per_second"] == pytest.approx(19.6)
    assert (stats["usage"]["prompt_tokens"], stats["usage"]["completion_tokens"]) == (40, 200)
    assert stats["timings"]["prompt_ms"] == pytest.approx(400)
    assert stats["timings"]["predicted_ms"] == pytest.approx(10_000)


@pytest.mark.parametrize(
    "text, longest, ends",
    [
        pytest.param("Hello there. " * 18, 240, None, id = "one part"),
        pytest.param(
            "Dr. Lee met Mr. Fox at St. Mary's in the old town, and then they left. " * 8,
            240,
            "left.",
            id = "titles",
        ),
        pytest.param("this part of the sentence never ends, " * 20, 240, ",", id = "clauses"),
        pytest.param("word " * 200, 240, "word", id = "no punctuation"),
        pytest.param("x" * 700, 240, "x", id = "no spaces"),
        pytest.param("one line of a list\n" * 40, 240, "list", id = "lines"),
        pytest.param("今天天气很好，我们去公园。" * 20, 80, "。", id = "Chinese"),
        pytest.param("今天天气很好我们去公园" * 20, 80, None, id = "Chinese, no punctuation"),
    ],
)
def test_mlx_speech_parts_keep_every_word(monkeypatch, text, longest, ends):
    read = []
    take = lambda part, max_tokens: (read.append(part) or [1.0], 1, "stop")
    _reading_backend(monkeypatch, take).generate_audio_response(text)

    if len(text) <= longest:
        assert read == [text]
        return
    assert len(read) > 1 and max(map(len, read)) <= longest
    assert "".join("".join(read).split()) == "".join(text.split())
    assert ends is None or all(part.strip().endswith(ends) for part in read)


@pytest.mark.parametrize("budget, limits", [(100, [100, 60, 20]), (80, [80, 40])])
def test_mlx_speech_parts_share_one_token_budget(monkeypatch, budget, limits):
    asked = []

    def take(text, max_tokens):
        asked.append(max_tokens)
        return [1.0], min(40, max_tokens), "stop" if max_tokens >= 40 else "length"

    backend = _reading_backend(monkeypatch, take)
    wav, _ = backend.generate_audio_response(_LONG_TEXT, max_new_tokens = budget)

    assert asked == limits and len(_heard(wav)) == len(limits)
    assert backend.last_generation_stats["truncated"] is True
    assert backend.last_generation_stats["usage"]["completion_tokens"] == budget


@pytest.mark.parametrize(
    "first, second",
    [(([], 1, "stop"), ([2.0], 5, "stop")), (([], 1, "stop"), ([2.0], 5, "length"))],
    ids = ["silent", "silent and cut"],
)
def test_mlx_silent_or_cut_speech_part_keeps_the_rest(monkeypatch, first, second):
    takes = iter([first, second, ([3.0], 5, "stop"), ([4.0], 5, "stop")])
    backend = _reading_backend(monkeypatch, lambda *_: next(takes))
    wav, _ = backend.generate_audio_response(_LONG_TEXT)

    assert _heard(wav) == [2, 3, 4]
    assert backend.last_generation_stats["truncated"] is True


def test_stopping_mlx_speech_ends_the_parts_left(monkeypatch):
    from core.inference.audio_errors import AudioGenerationCancelledError

    cancel, read = threading.Event(), []

    def take(text, max_tokens):
        read.append(text)
        if len(read) == 2:
            cancel.set()
        return [1.0], 1, "stop"

    backend = _reading_backend(monkeypatch, take)
    with pytest.raises(AudioGenerationCancelledError):
        backend.generate_audio_response(_LONG_TEXT, cancel_event = cancel)
    assert len(read) == 2


def test_mlx_speech_honours_a_seed_for_its_own_request(monkeypatch):
    class _Random:
        words = [0, 7]
        state = property(lambda self: [SimpleNamespace(tolist = lambda: list(self.words))])

        def seed(self, value):
            self.words = [value >> 32, value % 2**32]

        def draw(self):
            self.words = [self.words[0], self.words[1] + 1]
            return float(self.words[1])

    rng = _Random()
    core = SimpleNamespace(random = rng)
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core = core))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    backend = _reading_backend(monkeypatch, lambda *_: ([rng.draw()], 1, "stop"))

    def speak(**kwargs):
        clip = backend.generate_audio_response(_LONG_TEXT, **kwargs)[0]
        return clip, backend.last_generation_stats.get("seed")

    first, before = speak(seed = 11), list(rng.words)
    assert first == speak(seed = 11) and first[1] == 11
    assert speak(seed = 12)[0] != first[0]
    assert rng.words == before == [0, 7]
    plain = speak()
    assert plain[1] is None and plain[0] != speak()[0]
