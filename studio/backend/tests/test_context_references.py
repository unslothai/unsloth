# SPDX-License-Identifier: AGPL-3.0-only
"""A checkpoint reset names the attachments and long messages its recap cannot hold."""

import json
import types

import pytest

from core.inference import llama_cpp as lc
from core.inference.checkpoint import carried_forward_items

ORDER = "<pasted_text name=ORDER.txt bytes=200>\nRule: the code word is TAMARIND.\n</pasted_text>"


def _recap(*user_turns):
    messages = []
    for text in user_turns:
        messages += [{"role": "user", "content": text}, {"role": "assistant", "content": "ok"}]
    return "\n".join(str(item) for item in carried_forward_items(messages))


@pytest.fixture(autouse = True)
def _archive_available(monkeypatch):
    # Without an embedding model the archive reads as degraded and no reset happens at all.
    monkeypatch.setattr(lc, "_archive_is_degraded", lambda: False)


def _fit(messages):
    count = lambda ms: sum(len(str(m.get("content") or "")) // 4 for m in ms)
    return lc._fit_context(
        messages,
        context_length = 160000,
        max_tokens = 131072,
        count_tokens = count,
        can_reset = True,
        context_policy = "checkpoint",
    )


def _history(first_user_turn):
    return [
        {"role": "system", "content": "s"},
        {"role": "user", "content": first_user_turn},
        {"role": "assistant", "content": "a " * 260000},
        {"role": "user", "content": "go on"},
    ]


def test_reset_keeps_a_pointer_to_an_attachment_only_instruction():
    out, info = _fit(_history(ORDER))
    system = out[0]["content"]
    assert info["checkpoint_started"]
    assert "ORDER.txt" in system
    assert "TAMARIND" not in system  # file bodies never enter the system turn


def test_reset_keeps_a_marked_excerpt_of_a_long_instruction():
    out, _ = _fit(_history("Never restart the service. " + "detail " * 4000))
    assert "Never restart the service." in out[0]["content"]
    assert "INCOMPLETE" in out[0]["content"].upper()


def test_references_follow_the_system_prompt_and_survive_a_refit():
    out, _ = _fit(_history(ORDER))
    assert out[0]["content"].startswith("s\n\n<earlier_references>\n")
    # A tool loop refits its own output: the block is replaced, never stacked.
    again, _ = _fit([out[0], *_history(ORDER)[1:]])
    assert again[0]["content"] == out[0]["content"]
