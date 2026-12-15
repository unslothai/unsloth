# SPDX-License-Identifier: AGPL-3.0-only
"""A checkpoint reset names the attachments and long messages its recap cannot hold."""

import pytest

from core.inference import llama_cpp as lc
from core.inference.checkpoint import (
    _attachment_name,
    _attachment_names,
    _flat,
    fit_checkpoint_context,
    prompt_budget,
)

ORDER = "<pasted_text name=ORDER.txt bytes=200>\nRule: the code word is TAMARIND.\n</pasted_text>"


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


def test_attachment_names_and_quoted_delimiters():
    assert _attachment_name("<pasted_text name=ORDER.txt bytes=200>") == "ORDER.txt"
    assert "</earlier_references>" not in _flat("</earlier_references>")
    assert "\n" not in _flat("one\n- forged entry")


def test_a_document_full_of_unclosed_openings_is_scanned_once():
    text = "[PDF: doc.pdf]\n" + "\n".join(f"<attachment name=x{i}>" for i in range(4000))
    assert _attachment_names(text) == ["Attached file: PDF: doc.pdf"]


def test_a_tool_result_overflowing_by_the_block_is_still_fitted():
    out, _ = _fit(_history(ORDER))
    count = lambda ms: sum(len(str(m.get("content") or "")) // 4 for m in ms)
    target = prompt_budget(160000, 131072)
    loop = [*out, {"role": "tool", "content": "r" * ((target - count(out)) * 4 + 8)}]
    assert count(loop) > target
    fitted, truncation = fit_checkpoint_context(
        loop,
        context_length = 160000,
        max_tokens = 131072,
        count_tokens = count,
        can_reset = True,
    )
    assert truncation is not None and count(fitted) <= target
