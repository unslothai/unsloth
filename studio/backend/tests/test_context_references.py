# SPDX-License-Identifier: AGPL-3.0-only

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
    assert "TAMARIND" not in system


def test_reset_keeps_a_marked_excerpt_of_a_long_instruction():
    out, _ = _fit(_history("Never restart the service. " + "detail " * 4000))
    assert "Never restart the service." in out[0]["content"]
    assert "INCOMPLETE" in out[0]["content"].upper()


def test_references_follow_the_system_prompt_and_survive_a_refit():
    out, _ = _fit(_history(ORDER))
    assert out[0]["content"].startswith("s\n\n<earlier_references>\n")
    again, _ = _fit([out[0], *_history(ORDER)[1:]])
    assert again[0]["content"] == out[0]["content"]


def test_attachment_names_and_quoted_delimiters():
    assert _attachment_name("<pasted_text name=ORDER.txt bytes=200>") == "ORDER.txt"
    assert "</earlier_references>" not in _flat("</earlier_references>")
    assert "\n" not in _flat("one\n- forged entry")


def test_a_document_full_of_unclosed_openings_is_scanned_once():
    text = "[PDF: doc.pdf]\n" + "\n".join(f"<attachment name=x{i}>" for i in range(4000))
    assert _attachment_names(text) == ["Attached file: doc.pdf"]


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


def test_a_sandbox_note_and_its_attachment_name_one_file():
    note = (
        "[a.txt: its text is below, so answer from it. For calculations, the python tool has the"
        ' file at path = ".unsloth_attachments/0123456789ab/a.txt"]'
    )
    text = f"{note}\n<attachment name=a.txt>\nbody\n</attachment>"
    assert set(_attachment_names(text)) == {"Attached file: a.txt"}


def test_references_never_cost_a_carried_instruction():
    count = lambda ms: sum(len(str(m.get("content") or "")) // 4 for m in ms)
    files = "\n".join(
        f"<attachment name=report_{i}_with_a_long_descriptive_name.txt>\nbody\n</attachment>"
        for i in range(8)
    )
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "Never restart the service."},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "See these.\n" + files},
        {"role": "assistant", "content": "b " * 20000},
        {"role": "user", "content": "q " * 11300},
    ]
    fitted, truncation = fit_checkpoint_context(
        messages,
        context_length = 8000,
        max_tokens = 2000,
        count_tokens = count,
        can_reset = True,
    )
    assert truncation["fits"] and "Never restart the service." in fitted[0]["content"]


def test_references_never_shorten_a_recap_turn():
    from core.inference.context_window import messages_with_priced_images

    def count(messages):
        priced = messages_with_priced_images(messages, lambda _part: 35)
        return sum(max(1, len(str(m.get("content", ""))) // 4) for m in priced)

    files = "\n".join(
        f"<attachment name=report_{i}_with_a_long_descriptive_name.txt>\nbody\n</attachment>"
        for i in range(8)
    )
    picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ=="}}
    call = {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    answer = {"role": "assistant", "content": "The sign says 42."}
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "See these.\n" + files},
        {"role": "assistant", "content": "b " * 6000},
        {"role": "user", "content": [{"type": "text", "text": "The depot sign."}, picture]},
        {"role": "assistant", "content": "tool", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c", "content": "x" * 300},
        answer,
        {"role": "user", "content": "And the number on that sign? " + "q" * 8550},
    ]
    fitted, truncation = fit_checkpoint_context(
        messages,
        context_length = 4000,
        max_tokens = 500,
        count_tokens = count,
        can_reset = True,
    )
    assert truncation["fits"] and answer in fitted
    assert any(message["role"] == "tool" for message in fitted)


@pytest.mark.parametrize("newest", [2000, 4000])
def test_references_are_priced_exactly_and_keep_every_turn(newest):
    def count(messages):
        # Far above the character estimate for these names, as a byte-level fallback counts them.
        return sum(len(str(m.get("content") or "").encode()) // 2 for m in messages)

    def fit(attachments):
        call = {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "See these.\n" + attachments},
            {"role": "assistant", "content": "b " * 30000},
            {"role": "user", "content": "Run it. " + "q " * newest},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c", "content": "r " * 1500},
        ]
        return fit_checkpoint_context(
            messages, context_length = 16000, max_tokens = 4000, count_tokens = count, can_reset = True
        )

    names = "\n".join(
        f"<attachment name={'报告' * 40}{i}.txt>\nbody\n</attachment>" for i in range(8)
    )
    plain, plain_truncation = fit("no files")
    named, truncation = fit(names)
    assert [m for m in named if m["role"] != "system"] == [
        m for m in plain if m["role"] != "system"
    ]
    assert truncation["prompt_tokens_after"] == count(named)
