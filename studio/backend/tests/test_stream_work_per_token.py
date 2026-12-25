# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What a chat stream does once per token stays small, and its frames keep every byte."""

import asyncio
import random
import threading
import time

import pytest
from pydantic_core import PydanticSerializationError

from models.inference import ChatCompletionChunk, ChoiceDelta, ChunkChoice
from routes import inference

_ODD = [
    ' "q"', "\\", "\\u0041", "\n", "\r", "\t", "\b", "\f", "\x00", "\x1f", "\x7f", "\x80", "é", "漢字",
    "😀", "👩\u200d👧", "\u2028", "\u2029", "\ufeff", "\uffff", "</script>", "&", "'", "/", "", " ",
    "<think>", '{"a": [1]}', "data: x\n\n", "a" * 5000,
]  # fmt: skip


def _texts():
    rng = random.Random(0)
    planes = ((0, 0x80), (0x80, 0xD800), (0xE000, 0x10000), (0x10000, 0x110000))
    mixed = [
        "".join(chr(rng.randrange(*rng.choice(planes))) for _ in range(rng.randrange(1, 30)))
        for _ in range(500)
    ]
    return _ODD + mixed + ["".join(rng.choices(_ODD[:-1], k = 8)) for _ in range(200)]


def _dumped(model, **delta):
    chunk = ChatCompletionChunk(
        id = "chatcmpl-abc",
        created = 1766600000,
        model = model,
        choices = [ChunkChoice(delta = ChoiceDelta(**delta))],
    )
    return f"data: {chunk.model_dump_json(exclude_none = True)}\n\n"


@pytest.mark.parametrize("model", ["m", "org/Qwen3-8B-GGUF:Q4_K_M", 'C:\\models\\"é"\n😀'])
def test_text_frames_match_the_dumped_models_byte_for_byte(model):
    head = ("chatcmpl-abc", 1766600000, model)
    for text in _texts():
        assert inference._chat_content_chunk(*head, text) == _dumped(model, content = text)
        assert inference._chat_reasoning_chunk(*head, text) == _dumped(
            model, content = "", reasoning_content = text
        )


@pytest.mark.parametrize("build", ["_chat_content_chunk", "_chat_reasoning_chunk"])
@pytest.mark.parametrize("text, model", [("a\ud800b", "m"), ("ok", "\udc00")])
def test_a_lone_surrogate_is_refused_with_the_same_error(build, text, model):
    with pytest.raises(PydanticSerializationError) as raised:
        getattr(inference, build)("chatcmpl-abc", 1, model, text)
    with pytest.raises(PydanticSerializationError) as expected:
        _dumped(model, content = text)
    assert str(raised.value) == str(expected.value)


def test_a_text_frame_builds_no_models(monkeypatch):
    built = []
    real = inference.ChatCompletionChunk
    monkeypatch.setattr(
        inference, "ChatCompletionChunk", lambda **kwargs: built.append(1) or real(**kwargs)
    )
    inference._chat_content_chunk("c", 1, "m", "hi")
    inference._chat_reasoning_chunk("c", 1, "m", "hi")
    assert built == []


class _Client:
    """Counts how often it is asked; gone after ``leaves_after`` seconds."""

    def __init__(self, leaves_after = None):
        self.asked = 0
        self._leaves_at = None if leaves_after is None else time.monotonic() + leaves_after

    async def is_disconnected(self):
        self.asked += 1
        return self._leaves_at is not None and time.monotonic() >= self._leaves_at


async def _lines(count, pause = 0.0):
    for _ in range(count):
        if pause:
            await asyncio.sleep(pause)
        yield 'data: {"choices":[{"index":0,"delta":{"content":"x"}}]}'


def test_a_fast_stream_does_not_ask_for_the_client_on_every_token():
    async def run():
        client = _Client()
        started = time.monotonic()
        items = [
            item
            async for item in inference._aiter_llama_stream_items(
                _lines(3000), request = client, sse_lines = True
            )
        ]
        return client.asked, len(items), time.monotonic() - started

    asked, count, took = asyncio.run(run())
    assert count == 3000
    # Once per 10 ms at most; 3001 when every token asks.
    assert 1 <= asked <= took / 0.01 + 2


def test_a_client_that_leaves_ends_the_stream_at_once():
    async def run():
        cancel = threading.Event()
        client = _Client(leaves_after = 0.1)
        started = time.monotonic()
        async for _item in inference._aiter_llama_stream_items(
            _lines(5000, pause = 0.002), cancel_event = cancel, request = client, sse_lines = True
        ):
            pass
        return cancel.is_set(), time.monotonic() - started

    cancelled, took = asyncio.run(run())
    assert cancelled
    assert took < 5
