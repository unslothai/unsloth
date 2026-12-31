# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Voice mode with every model on the NPU: listening, answering and speaking, over a fake FastFlowLM."""

from __future__ import annotations

import http.client
import json
import socket
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.inference import npu_tts  # noqa: E402
from test_npu_dictation import (  # noqa: E402, F401 -- npu is a fixture
    ASR_TAG,
    CHAT,
    _chat,
    _wait_until,
    npu,
    pytestmark,
)
from test_npu_speak import (  # noqa: E402, F401 -- fixtures
    BASE,
    CUSTOM,
    CUSTOM_TAG,
    client,
    multi_model,
    speech,
)

# What loadVoice and unloadVoice send.
LOAD = {
    "model_path": CUSTOM, "gguf_variant": None, "hf_token": None, "max_seq_length": 0,
    "load_in_4bit": False, "is_lora": False, "voice": True, "audio_device": "auto",
}  # fmt: skip
UNLOAD = {"model_path": CUSTOM, "force_cancel_active": True}


def test_one_server_listens_answers_and_speaks(client, speech, multi_model):  # noqa: F811
    speech.load(CHAT, 4096)
    speech.load_speech(ASR_TAG)
    before = speech.resident()
    loaded = client.post("/v1/load", json = LOAD)
    assert loaded.status_code == 200, loaded.text
    serve = speech.fake.rows("serve")[-1]
    assert serve[0] == "qwen3:0.6b"
    assert serve[serve.index("--asr") + 1] == ASR_TAG
    assert serve[serve.index("--tts") + 1] == CUSTOM_TAG
    assert speech.resident() == before
    # voiceServing looks for the voice here.
    assert CUSTOM in client.get("/v1/status").json()["serving"]

    assert client.post("/v1/unload", json = UNLOAD).status_code == 200
    serve = speech.fake.rows("serve")[-1]
    assert "--tts" not in serve and serve[serve.index("--asr") + 1] == ASR_TAG
    assert _chat(speech).json() == {"model": "qwen3:0.6b"}


def test_the_cloning_model_is_not_a_voice(client, speech):  # noqa: F811
    refused = client.post("/v1/load", json = {**LOAD, "model_path": BASE})
    assert refused.status_code == 400 and "CustomVoice" in refused.text
    assert speech.fake.rows("serve") == []


def test_talking_over_the_voice_frees_the_npu(client, speech):  # noqa: F811
    """Barge-in only drops the browser's request, so the server has to notice it."""
    speech.load(CHAT, 4096)
    assert client.post("/v1/load", json = LOAD).status_code == 200
    speech.fake.flag("hold_tts")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(client.app, port = port, log_level = "error"))
    running = threading.Thread(target = server.run)
    running.start()
    try:
        _wait_until(lambda: server.started)
        browser = http.client.HTTPConnection("127.0.0.1", port, timeout = 30)
        message = {"messages": [{"role": "user", "content": "One sentence."}], "model": CUSTOM}
        browser.request(
            "POST", "/v1/audio/generate", json.dumps(message), {"content-type": "application/json"}
        )
        _wait_until(lambda: speech.fake.rows("speech"))
        browser.close()
        _wait_until(lambda: speech.fake.rows("cancelled") == ["/v1/audio/speech"])
        started = time.monotonic()
        assert _chat(speech).json() == {"model": "qwen3:0.6b"}
        assert time.monotonic() - started < 10
        assert npu_tts.loaded_model() == CUSTOM
    finally:
        server.should_exit = True
        running.join(30)
