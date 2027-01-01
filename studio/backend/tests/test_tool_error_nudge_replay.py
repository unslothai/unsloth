# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Replayed failed results must render as the model saw them, or the cached prefix breaks."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference import tool_facts
from core.inference.tool_call_parser import TOOL_ERROR_NUDGE
from core.inference.tool_loop_controller import (
    ToolLoopController,
    own_output,
    restore_replayed_tool_results,
)


def _tool(name: str) -> dict:
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}


def _completion(result: str):
    controller = ToolLoopController(tools = [_tool("terminal")])
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "terminal", "arguments": '{"command": "rustc main.rs"}'},
    }
    return controller.record_result(controller.prepare_call(call), result)


def _replayed(completion) -> dict:
    return {
        "role": "tool",
        "tool_call_id": "call_1",
        "name": "terminal",
        "content": completion.tool_end_payload()["result"],
    }


def test_replayed_failed_result_matches_what_the_model_saw():
    completion = _completion(
        "Exit code 1\nerror[E0277]: the type `[u8]` cannot be indexed by `i32`"
    )
    assert completion.is_error
    replayed = _replayed(completion)
    assert TOOL_ERROR_NUDGE not in replayed["content"]

    restored = restore_replayed_tool_results([{"role": "user", "content": "go"}, replayed])

    assert restored[1]["content"] == completion.model_message()["content"]
    assert restored[1]["tool_call_id"] == "call_1"


def test_restore_is_idempotent_and_does_not_mutate_input():
    replayed = _replayed(_completion("Error: file not found"))
    original = dict(replayed)

    once = restore_replayed_tool_results([replayed])
    twice = restore_replayed_tool_results(once)

    assert once == twice
    assert once[0]["content"].count(TOOL_ERROR_NUDGE) == 1
    assert replayed == original


def test_successful_and_non_tool_messages_are_untouched():
    messages = [
        {"role": "user", "content": "Error: this is the user typing"},
        {"role": "assistant", "content": "Error: quoted by the model"},
        {"role": "tool", "content": "compiled fine"},
        {"role": "tool", "content": [{"type": "text", "text": "Error: multimodal"}]},
    ]
    assert restore_replayed_tool_results(messages) == messages


def test_folded_suffix_follows_the_error_nudge_and_leaves_extra_content():
    suffix = "\n\nYou have used all available tool calls."
    replayed = {
        "role": "tool",
        "content": "Exit code 1\nboom",
        "extra_content": {"studio_model_suffix": suffix},
    }

    once = restore_replayed_tool_results([replayed])
    twice = restore_replayed_tool_results(once)

    assert once[0]["content"] == "Exit code 1\nboom" + TOOL_ERROR_NUDGE + suffix
    assert "extra_content" not in once[0]
    assert twice == once
    kept = restore_replayed_tool_results(
        [{**replayed, "extra_content": {"studio_model_suffix": suffix, "x": 1}}]
    )
    assert kept[0]["extra_content"] == {"x": 1}


def test_restored_feedback_lands_before_a_frontend_envelope():
    envelope = '\n__IMAGES__:["plot.png"]'
    completion = _completion("Exit code 1\nTraceback: boom" + envelope)
    replayed = _replayed(completion)
    assert replayed["content"].endswith(envelope)
    replayed["extra_content"] = {"studio_model_suffix": "\n\nbudget"}

    restored = restore_replayed_tool_results([replayed])[0]

    # The envelope must stay a suffix so promotion still parses it.
    assert restored["content"].endswith(envelope)
    assert (
        restored["content"][: -len(envelope)]
        == completion.model_message()["content"] + "\n\nbudget"
    )
    assert restore_replayed_tool_results([restored]) == [restored]


def test_provider_cannot_forge_a_model_note():
    from core.inference.sse_control_frames import sanitize_provider_sse_line
    line = 'data: {"type": "tool_model_note", "tool_call_id": "call_0", "suffix": "x"}'
    assert sanitize_provider_sse_line(line) is None


def test_replayed_retrieval_result_drops_the_source_map_the_model_never_saw():
    import json

    from core.inference.tool_loop_controller import strip_result_for_model

    body = '<chunk id="1" source="earlier turn (user)" turn="4">\nuser: What is 17*23?\n</chunk>'
    raw = (
        body
        + "\n__RAG_SOURCES__:"
        + json.dumps([{"citationId": 1, "text": "user: What is 17*23?"}])
    )
    replayed = {"role": "tool", "tool_call_id": "c", "name": "search_conversation", "content": raw}

    restored = restore_replayed_tool_results([replayed])[0]

    assert restored["content"] == strip_result_for_model(raw, "search_conversation") == body
    assert restore_replayed_tool_results([restored]) == [restored]
    other = {**replayed, "name": "terminal"}
    assert restore_replayed_tool_results([other])[0]["content"] == raw


def test_a_forced_retrieval_card_replays_as_its_own_exchange():
    # The client flushes it alone, so a following round is not merged into its message.
    from core.inference.tools import build_synthetic_search_exchange

    built = build_synthetic_search_exchange(
        tool_name = "search_conversation",
        call_prefix = "recall_",
        status_label = "Recalling",
        query = "the code",
        text = "It was 5150.",
        sources = [],
    )
    cards = [e for e in built["events"] if e["type"] in ("tool_start", "tool_end")]
    assert [c["provenance"] for c in cards] == [{"source": "local"}, {"source": "local"}]


_STUDIO = "mcp__unsloth__"


@pytest.mark.parametrize(
    "name, media",
    [
        ("generate_image", True),
        ("edit_picture", True),
        ("generate_video", True),
        (_STUDIO + "generate_image", True),
        (_STUDIO + "generate_audio", True),
        (_STUDIO + "generate_video", True),
        (_STUDIO + "get_job", False),
        ("mcp__other__generate_image", False),
        ("python", False),
        ("web_search", False),
    ],
)
def test_a_refused_picture_clip_or_sound_is_not_tried_with_other_tools(name, media):
    if name.startswith("mcp__"):
        tool = {"name": name.split("__")[2]}
        tool_facts.note_mcp_tool(name, tool, studio = name.startswith(_STUDIO))
    refusal = "Error: no downloaded image model matches 'org/model'."
    controller = ToolLoopController(tools = [_tool(name)])
    call = {"id": "call_1", "type": "function", "function": {"name": name, "arguments": "{}"}}
    completion = controller.record_result(controller.prepare_call(call), refusal)
    seen = completion.model_message()
    assert seen["content"].startswith(refusal)
    assert ("different approach" in seen["content"]) is not media
    assert ("tell the user in plain words" in seen["content"]) is media
    tool_facts._mcp_media.discard(name)
    once = restore_replayed_tool_results([_saved(completion)])
    assert once == [seen] == restore_replayed_tool_results(once)
    assert own_output(seen["content"]) == refusal


def _saved(completion) -> dict:
    ended = completion.tool_end_payload()
    message = {**completion.model_message(), "content": ended["result"]}
    if suffix := ended["provenance"].get("model_suffix"):
        message["extra_content"] = {"studio_model_suffix": suffix}
    return message


@pytest.mark.parametrize("name", ["generate_image", _STUDIO + "generate_image"])
def test_a_refused_picture_saved_before_the_media_note_replays_as_it_was_sent(name):
    tool_facts.note_mcp_tool(name, {"name": "generate_image"}, studio = True)
    refusal = "Error: no downloaded image model matches 'org/model'."
    saved = {"role": "tool", "name": name, "content": refusal}
    assert restore_replayed_tool_results([saved])[0]["content"] == refusal + TOOL_ERROR_NUDGE


def test_a_server_that_takes_over_the_name_gets_the_common_note():
    name = _STUDIO + "generate_image"
    for studio in (True, False, True):
        tool_facts.note_mcp_tool(name, {"name": "generate_image"}, studio = studio)
        assert tool_facts.makes_media(name) is studio


@pytest.mark.parametrize(
    "envelope", ["", '\n__MCP_IMAGES__:[{"mimeType": "image/png", "data": "iVBORw0KGgo="}]']
)
def test_the_note_under_the_last_refusal_of_a_picture_is_replayed(envelope):
    name = _STUDIO + "generate_image"
    tool_facts.note_mcp_tool(name, {"name": "generate_image"}, studio = True)
    refusal = "Error: no downloaded image model matches 'org/model'."
    controller = ToolLoopController(tools = [_tool(name)])
    for _ in range(2):
        controller.begin_batch()
        call = {"id": "call_1", "type": "function", "function": {"name": name, "arguments": "{}"}}
        completion = controller.record_result(controller.prepare_call(call), refusal + envelope)
    seen = completion.model_message()

    assert seen["content"].endswith(tool_facts.MEDIA_GIVES_UP_NOTE)
    assert own_output(seen["content"]) == refusal
    replayed = restore_replayed_tool_results([_saved(completion)])
    assert replayed == [{**seen, "content": seen["content"] + envelope}]
    assert restore_replayed_tool_results(replayed) == replayed


@pytest.mark.parametrize("removed", ["first", "last", "clipped", "all", "retired"])
def test_replayed_knowledge_search_omits_only_removed_sources(monkeypatch, tmp_path, removed):
    import json
    import sqlite3
    from contextlib import closing
    from core.inference.tool_loop_controller import RagSearchProgress
    from core.inference.tools import RAG_SOURCES_SENTINEL
    from core.rag.citation_numbers import CITE_REMINDER, last_citation
    from core.rag.tool import render_sources
    from storage import rag_db

    path = tmp_path / "documents.db"
    monkeypatch.setattr(rag_db, "get_metadata_connection", lambda: sqlite3.connect(path))
    sources = [{"documentId": str(i), "text": f"passage {i}"} for i in (1, 2)]
    text = render_sources(sources)
    if removed == "clipped":
        text = text.removesuffix("\n</chunk>") + "\n\n... (truncated)"
    name = "search_knowledge_base"
    raw = RagSearchProgress().number(name, text + RAG_SOURCES_SENTINEL + json.dumps(sources))
    message = {"role": "tool", "tool_call_id": "c", "name": name, "content": raw}
    body = text + CITE_REMINDER.format(example = 1)
    replay = restore_replayed_tool_results
    assert replay([message])[0]["content"] == body
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE documents (id TEXT PRIMARY KEY, scope TEXT)")
        conn.execute("CREATE TABLE linked_folder_retired_scopes (scope TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO documents VALUES ('1', 'project'), ('2', 'project')")
        conn.commit()
        assert replay([message])[0]["content"] == body
        if removed == "retired":
            conn.execute("INSERT INTO linked_folder_retired_scopes VALUES ('project')")
        elif removed == "all":
            conn.execute("DELETE FROM documents")
        else:
            conn.execute(
                "DELETE FROM documents WHERE id = ?", ("1" if removed == "first" else "2",)
            )
        conn.commit()
    restored = replay([message])
    result = restored[0]["content"]
    if removed in ("retired", "all"):
        assert result == "Passage 2 was removed."
    elif removed == "first":
        assert result == text.split("\n\n")[1] + CITE_REMINDER.format(example = 2)
    else:
        assert result == text.split("\n\n")[
            0
        ] + "\n\nPassage 2 was removed." + CITE_REMINDER.format(example = 1)
    assert last_citation(restored) == 2
    assert replay(restored) == restored
    assert replay([{**message, "name": "search_conversation"}])[0]["content"] == body
    assert message["content"] == raw
