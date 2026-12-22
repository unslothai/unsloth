# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Long uninterrupted letter runs are wrapped before llama-server tokenizes them (unsloth#19376)."""

from __future__ import annotations

import json
import os
import re
import sys

_backend = os.path.join(os.path.dirname(__file__), "..")
if _backend not in sys.path:
    sys.path.insert(0, _backend)

from core.inference.llama_cpp import _tame_long_letter_runs
from routes.inference import _build_passthrough_payload


def test_plain_text_is_untouched():
    text = "北京市镇村体系规划需要统筹村庄分类，保留村发展与人口双向流动。"
    assert _tame_long_letter_runs(text) == text
    messages = [{"role": "user", "content": "hello world"}]
    assert _tame_long_letter_runs(messages) == messages


def test_long_dna_run_is_wrapped():
    dna = "ACGT" * 80  # 320 letters, no separator
    out = _tame_long_letter_runs({"role": "user", "content": dna})["content"]
    assert out != dna
    chunks = out.split("\n")
    assert chunks == [dna[i : i + 120] for i in range(0, len(dna), 120)]
    assert max(len(chunk) for chunk in chunks) <= 120
    assert out.replace("\n", "") == dna
    assert not re.search(r"[^\W\d_]{198,}", out)


def test_unspaced_cjk_run_is_wrapped():
    text = "中" * 250
    out = _tame_long_letter_runs(text)
    assert "\n" in out
    assert out.replace("\n", "") == text
    assert max(len(chunk) for chunk in out.split("\n")) <= 120


def test_image_data_url_is_untouched():
    payload = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64," + "A" * 300},
                }
            ],
        }
    ]
    assert _tame_long_letter_runs(payload) == payload


def test_passthrough_payload_wraps_message_content():
    dna = "ACGT" * 90  # 360 letters
    body = _build_passthrough_payload(
        [{"role": "user", "content": dna}], None, 0.6, 0.95, 20, 64, False
    )
    wrapped = body["messages"][0]["content"]
    assert "\n" in wrapped
    assert wrapped.replace("\n", "") == dna


def test_content_part_text_is_wrapped_but_data_url_is_untouched():
    dna = "ACGT" * 90  # 360 letters
    payload = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": dna},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64," + "A" * 300},
                },
            ],
        }
    ]
    out = _tame_long_letter_runs(payload)
    assert out[0]["content"][0]["text"].replace("\n", "") == dna
    assert "\n" in out[0]["content"][0]["text"]
    assert out[0]["content"][1] == payload[0]["content"][1]


def test_passthrough_payload_keeps_tool_call_arguments_intact():
    long_value = "A" * 200
    arguments = json.dumps({"sequence": long_value})
    messages = [
        {"role": "user", "content": "Call the submit tool."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "submit_sequence", "arguments": arguments},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]
    body = _build_passthrough_payload(messages, None, 0.6, 0.95, 20, 64, False)
    sent = body["messages"][1]["tool_calls"][0]["function"]["arguments"]
    assert sent == arguments
    assert "\n" not in sent
    assert json.loads(sent)["sequence"] == long_value
