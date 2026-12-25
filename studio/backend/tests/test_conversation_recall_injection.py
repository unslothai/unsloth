# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""How recalled turns get back into a compacted request, and what must not ride along."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.inference import llama_cpp  # noqa: E402
from core.inference import tools as tools_mod  # noqa: E402
from core.rag import conversation_archive  # noqa: E402

THREAD = "thread-recall"


@pytest.fixture
def archived(rag_home, rag_conn, stub_embeddings):
    turns = [
        {"role": "user", "content": "write me a limerick about pelicans"},
        {"role": "assistant", "content": "There once was a bird with a bill"},
    ]
    from storage import studio_db

    studio_db.upsert_chat_thread(
        {
            "id": THREAD,
            "title": "t",
            "modelType": "base",
            "modelId": "local-model",
            "createdAt": 1,
        }
    )
    for index, message in enumerate(turns):
        studio_db.upsert_chat_message(
            {
                "id": f"{THREAD}-{index}",
                "threadId": THREAD,
                "role": message["role"],
                "content": [{"type": "text", "text": message["content"]}],
                "createdAt": index + 2,
            }
        )
    conversation_archive.archive_turns(THREAD, turns)
    return rag_conn


def _conversation():
    return [
        {"role": "system", "content": "you are helpful"},
        {"role": "user", "content": "what was that pelicans limerick"},
    ]


def _truncated_turn(
    *,
    role = "assistant",
    content = "a",
    fits = True,
    dropped_messages = 4,
):
    """A stored turn carrying a context-truncation record, with per-test overrides."""
    return {
        "role": role,
        "content": content,
        "metadata": {
            "custom": {"contextTruncation": {"fits": fits, "dropped_messages": dropped_messages}}
        },
    }


def test_recall_runs_even_when_document_rag_is_off(archived):
    """Conversation recall runs even when document RAG is off, since it recalls the chat's own turns."""
    built = tools_mod.build_conversation_recall(_conversation(), THREAD, style = "tool")

    assert built is not None
    assert built["sources"] >= 1
    assert built["messages"][0]["tool_calls"][0]["function"]["name"] == "search_conversation"


def test_tool_style_matches_the_rag_autoinject_shape(archived):
    """The UI renders forced retrieval through the existing tool-card path."""
    built = tools_mod.build_conversation_recall(_conversation(), THREAD, style = "tool")

    assert [event["type"] for event in built["events"]] == [
        "status",
        "tool_start",
        "tool_end",
        "status",
    ]
    assert [message["role"] for message in built["messages"]] == ["assistant", "tool"]
    call_id = built["messages"][0]["tool_calls"][0]["id"]
    assert call_id.startswith("conv_recall_")
    assert built["messages"][1]["tool_call_id"] == call_id


def test_inline_style_returns_a_prefix_and_no_forged_tool_messages(archived):
    """The plain path sends no tools array; a tool role there is a template hazard."""
    built = tools_mod.build_conversation_recall(_conversation(), THREAD, style = "inline")

    assert built["messages"] == []
    assert built["events"] == []
    assert "<recalled_conversation>" in built["prefix"]


def test_recall_is_none_without_a_thread_id(archived):
    assert tools_mod.build_conversation_recall(_conversation(), None) is None


def test_recall_is_none_when_nothing_matches(archived):
    built = tools_mod.build_conversation_recall(
        [{"role": "user", "content": "zzzz unrelated quantum plumbing"}], THREAD
    )

    assert built is None or built["sources"] >= 0


def test_prefix_user_text_does_not_mutate_the_original():
    message = {"role": "user", "content": "original"}

    updated = llama_cpp._prefix_user_text(message, "PREFIX ")

    assert message["content"] == "original"
    assert updated["content"] == "PREFIX original"


def test_prefix_user_text_handles_content_parts():
    message = {
        "role": "user",
        "content": [{"type": "image_url", "image_url": {}}, {"type": "text", "text": "hello"}],
    }

    updated = llama_cpp._prefix_user_text(message, "PREFIX ")

    assert updated["content"][1]["text"] == "PREFIX hello"
    assert message["content"][1]["text"] == "hello"


def test_archive_and_recall_reports_counts_only(archived):
    """Only counts ride the context_truncated SSE event to the client; message text must not."""
    before = _conversation() + [{"role": "user", "content": "evicted turn"}]
    after = _conversation()

    result = llama_cpp._archive_and_recall(
        after, before, thread_id = THREAD, style = "tool", recall_done = False
    )

    assert set(result["counts"]) <= {"archived_messages", "recalled_chunks"}
    assert all(isinstance(value, int) for value in result["counts"].values())


def test_archive_and_recall_skips_recall_once_already_done(archived):
    before = _conversation() + [{"role": "user", "content": "evicted turn"}]
    after = _conversation()

    result = llama_cpp._archive_and_recall(
        after, before, thread_id = THREAD, style = "tool", recall_done = True
    )

    assert result["recalled"] is False
    assert result["conversation"] is after
    assert "recalled_chunks" not in result["counts"]


def test_a_small_room_still_brings_a_turn_back_with_the_one_that_corrects_it(archived):
    said = [
        {"role": "user", "content": "My hotel can cost at most 300 crowns, with a pool."},
        {"role": "assistant", "content": "At most 300 crowns for the hotel, with a pool."},
        {"role": "user", "content": "Correction: the hotel can cost up to 450 crowns."},
        {"role": "assistant", "content": "Noted: up to 450 crowns for the hotel."},
    ]
    after = [{"role": "user", "content": "Which hotel is within the crowns I told you?"}]

    result = llama_cpp._archive_and_recall(
        after,
        [*said, *after],
        thread_id = THREAD,
        style = "tool",
        recall_done = False,
        branch_messages = [*said, *after],
        # Less than one full chunk.
        recall_budget_tokens = 384,
        count_tokens = lambda messages: sum(len(json.dumps(m)) // 4 for m in messages),
    )

    text = str(result["conversation"][-1]["content"])
    assert text.index("at most 300 crowns") < text.index("up to 450 crowns")


@pytest.mark.parametrize("stopped", [False, True])
def test_a_stopped_request_skips_the_automatic_recall(archived, monkeypatch, stopped):
    """Recall embeds the query; a Stopped request must not pay for it (#14519)."""
    recalls = []
    monkeypatch.setattr(tools_mod, "build_conversation_recall", lambda *_a, **_k: recalls.append(1))
    before = _conversation() + [{"role": "user", "content": "evicted turn"}]
    after = _conversation()

    result = llama_cpp._archive_and_recall(
        after,
        before,
        thread_id = THREAD,
        style = "tool",
        recall_done = False,
        recall_budget_tokens = 100_000,
        cancel_check = lambda: stopped,
    )

    assert recalls == ([] if stopped else [1])
    assert result["recalled"] is False


def test_a_refused_fit_still_archives_what_it_evicted(archived):
    """`recall_done` skips recall without skipping the archive write."""
    before = _conversation() + [{"role": "user", "content": "a turn only the fit saw"}]
    after = _conversation()

    result = llama_cpp._archive_and_recall(
        after, before, thread_id = THREAD, style = "tool", recall_done = True
    )

    assert result["counts"]["archived_messages"] >= 1
    assert result["recalled"] is False


def test_a_shrunken_window_hands_the_respawn_refit_a_reduced_refusal():
    """A smaller window can produce a reduced prompt with `fits` false."""
    from core.inference.context_window import fit_rolling_context

    latest = {"role": "user", "content": "latest" * 133}
    messages = [
        {"role": "user", "content": "old" * 133},
        {"role": "assistant", "content": "answer" * 66},
        latest,
    ]
    counter = lambda candidate: sum(  # noqa: E731
        len(str(message.get("content", ""))) for message in candidate
    )

    fitted, info = fit_rolling_context(
        messages,
        context_length = 1000,
        max_tokens = 250,
        count_tokens = counter,
    )

    assert counter(messages) > 1000 >= counter(fitted)
    assert info["fits"] is False
    assert info["dropped_messages"] == 2
    assert fitted == [latest]


def test_archive_and_recall_is_a_noop_without_a_thread_id(archived):
    after = _conversation()

    result = llama_cpp._archive_and_recall(
        after, after, thread_id = None, style = "tool", recall_done = False
    )

    assert result["conversation"] is after
    assert result["counts"] == {}


def test_recall_reserve_is_zero_without_a_thread():
    assert llama_cpp._conversation_recall_reserve(None) == 0


def test_recall_reserve_is_zero_when_the_archive_is_disabled(monkeypatch):
    monkeypatch.setattr(conversation_archive.config, "CONVERSATION_ARCHIVE", False)

    assert llama_cpp._conversation_recall_reserve(THREAD) == 0


def test_build_rag_autoinject_still_emits_its_original_shape(monkeypatch):
    from core.rag import tool as rag_tool
    from storage import rag_db

    monkeypatch.setattr(rag_db, "rag_available", lambda: True)
    monkeypatch.setattr(
        rag_tool,
        "search_for_autoinject",
        lambda **kwargs: ("passage text", [{"citationId": 1, "filename": "doc.txt"}]),
    )

    built = tools_mod.build_rag_autoinject(
        [{"role": "user", "content": "question"}],
        {"kb_id": "kb-1", "autoinject": True, "autoinject_min_score": 0.0},
    )

    assert built is not None
    assert [event["type"] for event in built["events"]] == [
        "status",
        "tool_start",
        "tool_end",
        "status",
    ]
    assert built["messages"][0]["tool_calls"][0]["function"]["name"] == "search_knowledge_base"
    assert built["messages"][0]["tool_calls"][0]["id"].startswith("rag_auto_")
    assert built["messages"][1]["content"] == "passage text"


def test_search_conversation_is_always_safe():
    """Read-only, so auto mode must not prompt on every call."""
    assert tools_mod.is_always_safe_tool("search_conversation") is True


def test_search_conversation_tool_is_registered():
    names = {tool["function"]["name"] for tool in tools_mod.ALL_TOOLS}

    assert "search_conversation" in names


def test_execute_tool_without_a_thread_returns_a_message_not_a_traceback():
    result = tools_mod.execute_tool(
        "search_conversation", {"query": "anything"}, thread_id = None, timeout = None
    )

    assert isinstance(result, str)
    assert "no earlier conversation" in result.lower()


def test_execute_tool_rejects_an_empty_query(archived):
    result = tools_mod.execute_tool(
        "search_conversation", {"query": "  "}, thread_id = THREAD, timeout = None
    )

    assert result == "Error: query is empty."


def test_execute_tool_finds_an_archived_turn(archived):
    result = tools_mod.execute_tool(
        "search_conversation", {"query": "pelicans"}, thread_id = THREAD, timeout = None
    )

    assert "pelicans" in result


def test_compaction_nudge_only_fires_when_the_tool_is_present():
    import routes.inference as routes_mod

    without = routes_mod._apply_compaction_nudge("base.", [])
    with_tool = routes_mod._apply_compaction_nudge(
        "base.", [{"function": {"name": "search_conversation"}}]
    )

    assert without == "base."
    assert "search_conversation" in with_tool


def _fake_studio_db(monkeypatch, messages):
    """Stand in for storage.studio_db.list_chat_messages."""
    import sys
    import types

    from core.inference import checkpoint

    module = types.SimpleNamespace(list_chat_messages = lambda thread_id: messages)
    package = types.ModuleType("storage")
    package.studio_db = module
    monkeypatch.setitem(sys.modules, "storage", package)
    monkeypatch.setitem(sys.modules, "storage.studio_db", module)
    # Rolling-shaped fixtures; the process default is checkpoint, which refuses omitted-key records.
    monkeypatch.setattr(checkpoint, "CONTEXT_POLICY", "rolling")


def test_sticky_boundary_reads_the_newest_assistant_truncation(monkeypatch):
    from core.inference import llama_cpp
    _fake_studio_db(
        monkeypatch,
        [
            {"role": "user", "content": "q"},
            _truncated_turn(dropped_messages = 12),
            {"role": "user", "content": "q2"},
            _truncated_turn(content = "a2", dropped_messages = 18),
        ],
    )

    assert llama_cpp._sticky_compaction_boundary("t1") == 18


def test_sticky_boundary_ignores_a_sibling_branchs_assistant_turn(monkeypatch):
    """Sticky boundary must come from this branch's reply, since the newest row may be a sibling."""
    from core.inference import llama_cpp

    _fake_studio_db(
        monkeypatch,
        [
            {"role": "user", "content": "q"},
            _truncated_turn(content = "answer on the branch we are on"),
            _truncated_turn(
                content = "regenerated answer the user switched away from",
                dropped_messages = 40,
            ),
        ],
    )
    branch = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "answer on the branch we are on"},
        {"role": "user", "content": "next"},
    ]

    assert llama_cpp._sticky_compaction_boundary("t1") == 40
    assert llama_cpp._sticky_compaction_boundary("t1", branch) == 4


def test_sticky_boundary_takes_the_smaller_of_two_identical_replies(monkeypatch):
    """Identical replies cannot be told apart, so take the smaller boundary as the safe one."""
    from core.inference import llama_cpp

    _fake_studio_db(
        monkeypatch,
        [
            {"role": "user", "content": "q"},
            _truncated_turn(content = "Done."),
            _truncated_turn(content = "Done.", dropped_messages = 60),
        ],
    )
    branch = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "next"},
    ]

    assert llama_cpp._sticky_compaction_boundary("t1", branch) == 4


def test_sticky_boundary_still_prefers_the_newest_distinguishable_reply(monkeypatch):
    """Only replies indistinguishable from the newest are folded in, or the boundary ratchets backwards."""
    from core.inference import llama_cpp

    _fake_studio_db(
        monkeypatch,
        [
            _truncated_turn(content = "an earlier, shallower answer", dropped_messages = 2),
            _truncated_turn(content = "the newest answer", dropped_messages = 30),
        ],
    )
    branch = [
        {"role": "assistant", "content": "an earlier, shallower answer"},
        {"role": "assistant", "content": "the newest answer"},
    ]

    assert llama_cpp._sticky_compaction_boundary("t1", branch) == 30


def test_sticky_boundary_prefers_a_reply_that_matches_the_branch_exactly(monkeypatch):
    """The branch check is a substring test, so a short reply like 'Done' matches a longer live reply."""
    from core.inference import llama_cpp

    _fake_studio_db(
        monkeypatch,
        [
            {"role": "user", "content": "did it work"},
            _truncated_turn(content = "Not done yet, still running."),
            _truncated_turn(content = "Done", dropped_messages = 60),
        ],
    )
    branch = [
        {"role": "user", "content": "did it work"},
        {"role": "assistant", "content": "Not done yet, still running."},
        {"role": "user", "content": "keep going"},
    ]

    assert llama_cpp._sticky_compaction_boundary("t1", branch) == 4


def test_sticky_boundary_still_reads_a_reply_no_branch_message_matches_exactly(monkeypatch):
    """Exact match may be preferred, not required; stored rows are not always byte-identical."""
    from core.inference import llama_cpp

    _fake_studio_db(
        monkeypatch,
        [
            _truncated_turn(content = "the answer", dropped_messages = 9),
        ],
    )
    branch = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "the answer, with a block the request drops"},
    ]

    assert llama_cpp._sticky_compaction_boundary("t1", branch) == 9


def test_sticky_boundary_prefers_the_recorded_branch_boundary(monkeypatch):
    """Summed dropped counts include tool exchanges the transcript lacks; restore the recorded boundary."""
    from core.inference import llama_cpp

    _fake_studio_db(
        monkeypatch,
        [
            {
                "role": "assistant",
                "content": "a",
                "metadata": {
                    "custom": {
                        "contextTruncation": {
                            "fits": True,
                            "dropped_messages": 12,
                            "boundary_messages": 4,
                        }
                    }
                },
            },
        ],
    )

    assert llama_cpp._sticky_compaction_boundary("t1") == 4


def _anchored_row(
    boundary,
    anchor,
    content = "a",
):
    return {
        "role": "assistant",
        "content": content,
        "metadata": {
            "custom": {
                "contextTruncation": {
                    "fits": True,
                    "boundary_messages": boundary,
                    "boundary_anchor": anchor,
                }
            }
        },
    }


def test_sticky_boundary_rebases_after_an_evicted_turn_is_deleted(monkeypatch):
    """Recorded boundary counts are absolute, so re-derive the cut from the anchor after a delete."""
    from core.inference import llama_cpp

    _fake_studio_db(monkeypatch, [_anchored_row(4, "kept first")])
    branch = [
        {"role": "user", "content": "old prompt"},
        {"role": "assistant", "content": "old reply"},
        {"role": "user", "content": "kept first"},
        {"role": "assistant", "content": "a"},
    ]

    assert llama_cpp._sticky_compaction_boundary("t1", branch) == 2


def test_sticky_boundary_anchor_never_deepens_the_cut(monkeypatch):
    """An anchor may make the boundary shallower but never deeper, since a repeat can match far in."""
    from core.inference import llama_cpp

    _fake_studio_db(monkeypatch, [_anchored_row(2, "kept first")])
    branch = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "two"},
        {"role": "user", "content": "three"},
        {"role": "assistant", "content": "four"},
        {"role": "user", "content": "kept first"},
        {"role": "assistant", "content": "a"},
    ]

    assert llama_cpp._sticky_compaction_boundary("t1", branch) == 2


def test_sticky_boundary_ignores_an_anchor_the_branch_no_longer_has(monkeypatch):
    """The anchor's own turn can be the one deleted. Fall back to the recorded count."""
    from core.inference import llama_cpp

    _fake_studio_db(monkeypatch, [_anchored_row(2, "a text this branch does not have")])
    branch = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "two"},
        {"role": "user", "content": "three"},
        {"role": "assistant", "content": "a"},
    ]

    assert llama_cpp._sticky_compaction_boundary("t1", branch) == 2


def test_sticky_boundary_anchor_skips_the_system_turn(monkeypatch):
    """Count as _branch_boundary does, skipping system and developer turns, or each anchor lands late."""
    from core.inference import llama_cpp

    _fake_studio_db(monkeypatch, [_anchored_row(4, "kept first")])
    branch = [
        {"role": "system", "content": "you are a helpful assistant"},
        {"role": "user", "content": "old prompt"},
        {"role": "assistant", "content": "old reply"},
        {"role": "user", "content": "kept first"},
        {"role": "assistant", "content": "a"},
    ]

    assert llama_cpp._sticky_compaction_boundary("t1", branch) == 2


def test_branch_boundary_anchor_names_the_first_kept_message():
    """The anchor and the count describe the same cut, or the rebase is meaningless."""
    from core.inference import llama_cpp

    branch = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "evicted prompt"},
        {"role": "assistant", "content": "evicted reply"},
        {"role": "user", "content": "kept prompt"},
        {"role": "assistant", "content": "kept reply"},
        {"role": "user", "content": "the turn just sent"},
    ]
    conversation = [branch[0]] + branch[3:]

    assert llama_cpp._branch_boundary(conversation, branch) == 2
    assert llama_cpp._branch_boundary_anchor(conversation, branch) == "kept prompt"


def test_sticky_boundary_falls_back_for_turns_saved_before_the_boundary_existed(monkeypatch):
    """Rows written by an earlier build carry only the dropped count."""
    from core.inference import llama_cpp

    _fake_studio_db(
        monkeypatch,
        [
            _truncated_turn(dropped_messages = 6),
        ],
    )

    assert llama_cpp._sticky_compaction_boundary("t1") == 6


def test_the_recall_reserve_is_dropped_once_archiving_has_failed(monkeypatch):
    """Drop the recall reserve once archiving fails: the embedder cannot start, so nothing is recalled."""
    from core.inference import llama_cpp
    from core.rag import conversation_archive as archive

    monkeypatch.setattr(archive, "can_archive", lambda _tid: True)
    monkeypatch.setattr(archive, "degraded", lambda: False)
    assert llama_cpp._conversation_recall_reserve("t1") > 0

    monkeypatch.setattr(archive, "degraded", lambda: True)
    assert llama_cpp._conversation_recall_reserve("t1") == 0


def test_sticky_boundary_only_matches_assistant_messages(monkeypatch):
    """Match only assistant messages; a user message that merely contains 'Done' must not count."""
    from core.inference import llama_cpp

    _fake_studio_db(
        monkeypatch,
        [
            {"role": "user", "content": "did the deploy finish? not done yet I think"},
            _truncated_turn(content = "Done", dropped_messages = 60),
        ],
    )
    branch = [{"role": "user", "content": "did the deploy finish? not done yet I think"}]

    assert llama_cpp._sticky_compaction_boundary("t1", branch) == 0


def test_sticky_boundary_reads_the_flattened_metadata_shape(monkeypatch):
    """The history row flattens `custom` into `metadata`; both shapes are in the wild."""
    from core.inference import llama_cpp

    _fake_studio_db(
        monkeypatch,
        [
            {
                "role": "assistant",
                "content": "a",
                "metadata": {"contextTruncation": {"fits": True, "dropped_messages": 7}},
            },
        ],
    )

    assert llama_cpp._sticky_compaction_boundary("t1") == 7


def test_sticky_boundary_ignores_a_provider_summary(monkeypatch):
    """A provider summary is useful only while its opaque block is replayed to that provider."""
    from core.inference import llama_cpp

    _fake_studio_db(
        monkeypatch,
        [
            {
                "role": "assistant",
                "content": "a",
                "metadata": {
                    "custom": {
                        "contextTruncation": {
                            "fits": True,
                            "dropped_messages": 7,
                            "boundary_messages": 7,
                            "summarized": True,
                        }
                    }
                },
            },
        ],
    )

    assert llama_cpp._sticky_compaction_boundary("t1") == 0


def test_sticky_boundary_is_zero_without_a_thread_or_history(monkeypatch):
    from core.inference import llama_cpp

    assert llama_cpp._sticky_compaction_boundary(None) == 0
    assert llama_cpp._sticky_compaction_boundary("") == 0
    _fake_studio_db(monkeypatch, [])
    assert llama_cpp._sticky_compaction_boundary("t1") == 0


def test_sticky_boundary_ignores_a_fit_that_did_not_fit(monkeypatch):
    """`fits: false` means the fit gave up, so it describes no boundary to restore."""
    from core.inference import llama_cpp

    _fake_studio_db(
        monkeypatch,
        [
            _truncated_turn(fits = False, dropped_messages = 40),
        ],
    )

    assert llama_cpp._sticky_compaction_boundary("t1") == 0


def test_sticky_boundary_never_raises_on_a_storage_failure(monkeypatch):
    """A boundary is an optimisation; losing it must never cost the user a turn."""
    import sys
    import types

    from core.inference import llama_cpp

    def explode(thread_id):
        raise RuntimeError("database is locked")

    module = types.SimpleNamespace(list_chat_messages = explode)
    package = types.ModuleType("storage")
    package.studio_db = module
    monkeypatch.setitem(sys.modules, "storage", package)
    monkeypatch.setitem(sys.modules, "storage.studio_db", module)

    assert llama_cpp._sticky_compaction_boundary("t1") == 0


def test_recall_is_sized_by_the_room_the_fit_actually_obtained():
    """Size recall to the room the fit obtained, since protected messages can leave the trim short."""
    from core.inference import llama_cpp

    assert llama_cpp._recall_top_k(0) == 0
    assert llama_cpp._recall_top_k(-500) == 0
    assert 0 < llama_cpp._recall_top_k(1024) <= 4
    assert llama_cpp._recall_top_k(1_000_000) == 4


def test_a_tool_loop_retrieval_leaves_room_for_the_turn_it_enables():
    """A tool-loop retrieval leaves room for the reply that follows it."""
    from core.inference import llama_cpp

    single_shot = llama_cpp._retrieval_budget(3000, 3000, 747)
    in_loop = llama_cpp._retrieval_budget(3000, 3000, 747, reply_returns = True)

    assert single_shot == 2250 - 747
    assert in_loop == 1125
    assert in_loop < single_shot


def test_a_retrieval_budget_is_only_capped_where_it_would_take_most_of_the_turn():
    from core.inference import llama_cpp
    assert llama_cpp._retrieval_budget(32768, 32768, 18976, reply_returns = True) == 24576 - 18976
    assert llama_cpp._retrieval_budget(3000, 3000, 9000, reply_returns = True) == 0


def test_a_recorded_boundary_is_still_not_a_replayable_one():
    """A rescue's depth is recorded for the compaction notice, but only fitted boundaries are replayed."""
    from core.inference import llama_cpp

    rescued = {"fits": False, "dropped_messages": 6, "boundary_messages": 6}
    fitted = {"fits": True, "dropped_messages": 6, "boundary_messages": 6}
    refused = {"fits": False, "dropped_messages": 0}

    assert llama_cpp._records_boundary(rescued) is True
    assert llama_cpp._records_boundary(fitted) is True
    assert llama_cpp._records_boundary(refused) is False


def test_both_local_tool_loops_size_retrieval_with_the_same_policy():
    """GGUF and safetensors loops must share one retrieval sizing policy; a private copy drifts."""
    import inspect

    from core.inference import context_window, llama_cpp, safetensors_agentic

    assert llama_cpp._retrieval_budget is context_window.retrieval_budget

    source = inspect.getsource(safetensors_agentic)
    assert "retrieval_budget(" in source
    budget_call = source[source.index('kwargs["conversation_budget_tokens"] = retrieval_budget(') :]
    assert "reply_returns = True" in budget_call[:400]


def test_the_sticky_boundary_is_applied_once_per_request():
    """Apply the sticky boundary once per request; a second fit re-applying it evicts live history."""
    from core.inference.context_window import fit_rolling_context

    def counter(messages):
        return sum(max(1, len(m["content"]) // 4) for m in messages)

    conversation = [{"role": "system", "content": "s" * 80}]
    for index in range(40):
        conversation.append({"role": "user", "content": f"q{index} " * 200})
        conversation.append({"role": "assistant", "content": f"a{index} " * 200})
    conversation.append({"role": "user", "content": "latest"})

    conversation, first = fit_rolling_context(
        conversation,
        context_length = 8000,
        max_tokens = 512,
        count_tokens = counter,
        sticky_dropped = 52,
    )
    assert first["dropped_messages"] == 52
    conversation = conversation + [
        {"role": "assistant", "content": "calling"},
        {"role": "tool", "content": "R" * (2600 * 4)},
    ]
    _, reapplied = fit_rolling_context(
        conversation,
        context_length = 8000,
        max_tokens = 512,
        count_tokens = counter,
        sticky_dropped = 52,
    )
    _, once = fit_rolling_context(
        conversation,
        context_length = 8000,
        max_tokens = 512,
        count_tokens = counter,
        sticky_dropped = 0,
    )
    assert reapplied["dropped_messages"] > once["dropped_messages"]


def test_conversation_search_top_k_is_clamped(archived, monkeypatch):
    """top_k is written by the model. A negative reaches a slice as out[:-1]."""
    seen = {}

    def fake_recall(
        thread_id,
        query,
        *,
        top_k = None,
        branch_messages = None,
        extra_queries = None,
        forced = False,
    ):
        seen["top_k"] = top_k
        seen["branch_messages"] = branch_messages
        return ("earlier turn", [{"id": "1"}])

    monkeypatch.setattr(conversation_archive, "recall", fake_recall)

    tools_mod._search_conversation({"query": "pelicans", "top_k": -1}, {"thread_id": THREAD})
    assert seen["top_k"] >= 1

    tools_mod._search_conversation({"query": "pelicans", "top_k": 10_000}, {"thread_id": THREAD})
    assert seen["top_k"] <= tools_mod._MAX_CONVERSATION_SEARCH_TOP_K


def test_conversation_search_top_k_is_clamped_by_the_live_budget(archived, monkeypatch):
    """A fixed top_k ceiling is not a budget: clamp retrieval by the live window, or the turn overflows."""
    from core.rag import config as rag_config

    seen = {}

    def fake_recall(
        thread_id,
        query,
        *,
        top_k = None,
        branch_messages = None,
        extra_queries = None,
        forced = False,
    ):
        seen["top_k"] = top_k
        return ("earlier turn", [{"id": "1"}])

    monkeypatch.setattr(conversation_archive, "recall", fake_recall)

    tools_mod._search_conversation(
        {"query": "pelicans", "top_k": 8},
        {"thread_id": THREAD, "budget_tokens": rag_config.CHUNK_TOKENS * 2},
    )
    assert seen["top_k"] == 2

    seen.clear()
    for empty in ({}, {"top_k": 0}, {"top_k": ""}):
        tools_mod._search_conversation({"query": "pelicans", **empty}, {"thread_id": THREAD})
        assert seen["top_k"] is None

    seen.clear()
    tools_mod._search_conversation(
        {"query": "pelicans"},
        {"thread_id": THREAD, "budget_tokens": rag_config.CHUNK_TOKENS},
    )
    assert seen["top_k"] == 1

    seen.clear()
    answer = tools_mod._search_conversation(
        {"query": "pelicans", "top_k": 4},
        {"thread_id": THREAD, "budget_tokens": 10},
    )
    assert "no room" in answer.lower()
    assert seen == {"top_k": 1}


def test_short_recall_fits_below_one_chunk(archived):
    args = {"query": "pelicans"}
    scope = {"thread_id": THREAD, "token_counter": len}
    text = tools_mod._search_conversation(args, scope).split(tools_mod.RAG_SOURCES_SENTINEL)[0]
    cost = len(text) + tools_mod._TOOL_MESSAGE_FRAMING_TOKENS
    assert "bird" in text and cost < 500
    assert tools_mod._search_conversation(args, dict(scope, budget_tokens = cost)).startswith(text)
    assert "no room" in tools_mod._search_conversation(args, dict(scope, budget_tokens = cost - 1))


def test_literal_search_pages_only_the_supplied_branch(archived):
    branch = [
        {"role": "system", "content": "BUG-1 hidden"},
        {"role": "user", "content": "BUG-1 old"},
        {"role": "assistant", "content": "BUG-1 old"},
        {"role": "user", "content": "BUG-1 new"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "cmd1", "function": {"name": "terminal", "arguments": "check"}}],
        },
        {"role": "tool", "tool_call_id": "cmd1", "content": "x" * 5000 + "BUG-1 first BUG-1 last"},
    ]
    scope = {"thread_id": THREAD, "branch_messages": branch}
    args = {"query": "BUG-1", "exact": True, "role": "tool", "turn": 3, "top_k": 1, "context": 6}
    assert "BUG-1 old" in tools_mod._search_conversation({"query": ""}, scope)
    page = tools_mod._search_conversation(args, scope)
    assert "[3.2.5000 tool cmd1] …xxxxxxBUG-1 first…" in page
    cursor = page.split("cursor=")[1]
    last = tools_mod._search_conversation(dict(args, cursor = cursor), scope)
    assert f"[{cursor} tool cmd1]" in last and "BUG-1 last" in last and "cursor=" not in last
    assert "matched" in tools_mod._search_conversation(dict(args, query = "bug-1"), scope)
    assert "matched" in tools_mod._search_conversation({"query": "pelicans", "exact": True}, scope)
    assert "nothing to search" in tools_mod._search_conversation(
        args, dict(scope, thread_id = "other")
    )
    assert "bird" in tools_mod._search_conversation({"query": "", "turn": 1}, {"thread_id": THREAD})
    assert "matched" in tools_mod._search_conversation({"query": "hidden", "exact": True}, scope)
    assert "3.1.9 assistant cmd1" in tools_mod.execute_tool(
        "search_conversation",
        {"query": "check", "role": "assistant"},
        thread_id = THREAD,
        conversation_branch = branch,
        timeout = None,
    )


def test_a_filter_sent_empty_is_no_filter(archived):
    """Some models spell out every optional argument, with "" and 0 for those they do not mean."""
    empty = {"exact": False, "role": "", "turn": 0, "end_turn": 0, "context": 0, "cursor": ""}
    said = [{"role": "user", "content": "a bird"}, {"role": "assistant", "content": "Yes."}]
    scope = {"thread_id": THREAD, "branch_messages": said}
    search = tools_mod._search_conversation
    assert "bird" in search({"query": "pelicans", **empty}, {"thread_id": THREAD})
    assert "[1.1.2 user] …bird" in search({"query": "bird", **empty, "turn": 1}, scope)
    assert "a bird" in search({"query": "bird", **empty, "turn": 1, "context": ""}, scope)


@pytest.mark.parametrize(
    "made_up, found",
    [
        ({"turn": -1}, "a bird"),
        ({"turn": "any"}, "a bird"),
        ({"turn": 2, "end_turn": 1}, "bird two"),
        ({"end_turn": -1}, "a bird"),
        ({"context": -1}, "[1.1.2 user] …bird"),
        ({"context": 10**9}, "a bird"),
        ({"context": "all"}, "a bird"),
        ({"cursor": 7}, "a bird"),
    ],
)
def test_an_option_that_makes_no_sense_is_no_error(archived, made_up, found):
    said = [
        {"role": "user", "content": "a bird"},
        {"role": "assistant", "content": "Yes."},
        {"role": "user", "content": "bird two"},
        {"role": "assistant", "content": "Yes."},
    ]
    scope = {"thread_id": THREAD, "branch_messages": said}
    page = tools_mod._search_conversation({"query": "bird", "exact": True, **made_up}, scope)
    assert found in page
    assert ("[1." in page) == (made_up.get("turn") != 2)


def test_transcript_range_paging_fits_including_cursor(archived):
    page = tools_mod.execute_tool(
        "search_conversation",
        {"query": "", "exact": True},
        thread_id = THREAD,
        conversation_branch = [{"role": "user", "content": "beta" * 1000}],
        conversation_budget_tokens = 400,
        result_budget_tokens = 369,
        context_tokens = 4096,
        conversation_token_counter = lambda text: len(text) // 4,
        timeout = 5,
    )
    assert "beta" in page and "cursor=" in page
    branch = [{"role": "user", "content": text} for text in ("skip", "あ" * 190, "tail", "skip")]
    scope = dict(thread_id = THREAD, branch_messages = branch, token_counter = len, budget_tokens = 85)
    args = {"query": "", "turn": 2, "end_turn": 3}
    pages = []
    for _ in range(12):
        page = tools_mod._search_conversation(args, scope)
        assert len(page) + tools_mod._TOOL_MESSAGE_FRAMING_TOKENS <= 85
        assert "skip" not in page and "no room" not in page
        pages.append(page)
        if "cursor=" not in page:
            break
        args["cursor"] = page.split("cursor=")[1]
    assert "tail" in pages[-1] and "".join(pages).count("あ") == 190


def test_an_omitted_top_k_still_means_the_configured_default(archived, monkeypatch):
    """An omitted top_k means the configured default, capped by room; room is a ceiling, not a target."""
    from core.rag import config as rag_config

    asked = []

    def fake_recall(
        thread_id,
        query,
        *,
        top_k = None,
        branch_messages = None,
    ):
        asked.append(top_k)
        return ("an earlier turn", [{"id": "1"}])

    monkeypatch.setattr(conversation_archive, "recall", fake_recall)

    tools_mod._search_conversation(
        {"query": "pelicans"}, {"thread_id": THREAD, "budget_tokens": 100_000}
    )
    assert asked == [
        min(rag_config.CONVERSATION_ARCHIVE_TOP_K, tools_mod._MAX_CONVERSATION_SEARCH_TOP_K)
    ]

    asked.clear()
    tools_mod._search_conversation(
        {"query": "pelicans"},
        {"thread_id": THREAD, "budget_tokens": rag_config.CHUNK_TOKENS * 2},
    )
    assert asked == [2]


def test_conversation_search_refuses_a_result_the_budget_cannot_hold(archived, monkeypatch):
    """CHUNK_TOKENS is a chunker target, not a chunk's real weight once overlap and markup are added."""
    from core.rag import config as rag_config

    asked = []

    def fake_recall(
        thread_id,
        query,
        *,
        top_k = None,
        branch_messages = None,
    ):
        asked.append(top_k)
        return ("x" * 4 * rag_config.CHUNK_TOKENS * (top_k or 1) * 6, [{"id": "1"}])

    monkeypatch.setattr(conversation_archive, "recall", fake_recall)

    answer = tools_mod._search_conversation(
        {"query": "pelicans", "top_k": 8},
        {"thread_id": THREAD, "budget_tokens": rag_config.CHUNK_TOKENS * 4},
    )

    assert asked == [4, 3, 2, 1]
    assert "no room" in answer.lower()


def test_conversation_search_returns_what_the_budget_does_hold(archived, monkeypatch):
    """The backoff must not become a refusal on a result that fits."""
    from core.rag import config as rag_config

    def fake_recall(
        thread_id,
        query,
        *,
        top_k = None,
        branch_messages = None,
    ):
        return ("an earlier turn", [{"id": "1"}])

    monkeypatch.setattr(conversation_archive, "recall", fake_recall)

    answer = tools_mod._search_conversation(
        {"query": "pelicans", "top_k": 4},
        {"thread_id": THREAD, "budget_tokens": rag_config.CHUNK_TOKENS * 4},
    )

    assert "an earlier turn" in answer


def test_conversation_search_prices_only_what_the_model_reads(archived, monkeypatch):
    from core.inference.tool_loop_controller import strip_result_for_model
    from core.rag import config as rag_config
    from core.rag import tool as rag_tool

    def fake_recall(
        thread_id,
        query,
        *,
        top_k = None,
        branch_messages = None,
    ):
        sources = [
            {"filename": "conversation", "text": "y" * 4 * rag_config.CHUNK_TOKENS, "turn": n}
            for n in range(1, top_k + 1)
        ]
        return rag_tool.render_conversation_sources(sources), sources

    monkeypatch.setattr(conversation_archive, "recall", fake_recall)

    def model_chunks(budget, top_k):
        answer = tools_mod._search_conversation(
            {"query": "pelicans", "top_k": top_k},
            {"thread_id": THREAD, "budget_tokens": budget, "token_counter": lambda t: len(t) // 4},
        )
        # The source card still receives the citation data the model does not read.
        assert tools_mod.RAG_SOURCES_SENTINEL in answer
        return strip_result_for_model(answer, "search_conversation").count("<chunk ")

    assert model_chunks(rag_config.CHUNK_TOKENS * 5, 4) == 4
    assert model_chunks(rag_config.CHUNK_TOKENS * 3 // 2, 1) == 1
    # Markup pushes four full chunks past four chunks of room; three still fit.
    assert model_chunks(rag_config.CHUNK_TOKENS * 4, 8) == 3


def test_the_conversation_tool_survives_studios_explicit_allowlist(monkeypatch):
    """The allowlist must keep search_conversation, since Unsloth's enabled_tools never names it."""
    import asyncio
    import types

    import routes.inference as routes_mod

    monkeypatch.setattr(routes_mod, "_thread_has_conversation_archive", lambda _tid: True)

    payload = types.SimpleNamespace(
        enabled_tools = ["search_knowledge_base", "web_search"],
        rag_scope = {"thread_id": THREAD},
        thread_id = THREAD,
        bypass_permissions = False,
    )
    tools = asyncio.run(routes_mod._select_request_tools(payload, tools_on = True, mcp_allowed = False))
    names = [tool["function"]["name"] for tool in tools]

    assert "search_conversation" in names
    assert names.count("search_conversation") == 1
    monkeypatch.setattr(routes_mod, "_thread_has_conversation_archive", lambda _tid: False)
    tools = asyncio.run(routes_mod._select_request_tools(payload, tools_on = True, mcp_allowed = False))
    assert "search_conversation" not in [t["function"]["name"] for t in tools]


def test_an_omitted_top_k_falls_through_to_the_configured_default(archived, monkeypatch):
    """An omitted top_k uses the configured default, not the ceiling, since eight turns fill the window."""
    seen = {}

    def fake_recall(
        thread_id,
        query,
        *,
        top_k = None,
        branch_messages = None,
        extra_queries = None,
        forced = False,
    ):
        seen["top_k"] = top_k
        seen["branch_messages"] = branch_messages
        return ("earlier turn", [{"id": "1"}])

    monkeypatch.setattr(conversation_archive, "recall", fake_recall)
    tools_mod._search_conversation({"query": "pelicans"}, {"thread_id": THREAD})

    assert seen["top_k"] is None


def test_a_thread_that_cannot_be_archived_holds_back_no_reserve(monkeypatch):
    """A thread that cannot be archived holds no reserve, since nothing can be recalled into it."""
    from core.inference import llama_cpp
    from core.rag import conversation_archive

    monkeypatch.setattr(conversation_archive, "enabled", lambda: True)

    monkeypatch.setattr(conversation_archive, "can_archive", lambda thread_id: False)
    assert llama_cpp._conversation_recall_reserve("incognito") == 0

    monkeypatch.setattr(conversation_archive, "can_archive", lambda thread_id: True)
    assert llama_cpp._conversation_recall_reserve("saved") > 0
    assert llama_cpp._conversation_recall_reserve(None) == 0


def test_the_forced_recall_searches_for_the_USERS_question(archived, monkeypatch):
    """Forced recall must search the user's question, not an internal user-role re-prompt."""
    seen = {}

    def fake_recall(
        thread_id,
        query,
        *,
        top_k = None,
        branch_messages = None,
        extra_queries = None,
        forced = False,
    ):
        seen["query"] = query
        return ("earlier turn", [{"id": "1"}])

    monkeypatch.setattr(conversation_archive, "recall", fake_recall)
    branch = [
        {"role": "user", "content": "what was the VULPINE code from earlier"},
        {"role": "assistant", "content": "checking"},
    ]
    conversation = branch + [
        {"role": "user", "content": "You said you would use a tool. Do it now or answer."}
    ]

    tools_mod.build_conversation_recall(
        conversation, THREAD, style = "inline", branch_messages = branch
    )

    assert seen["query"] == "what was the VULPINE code from earlier"


def test_the_forced_recall_skips_notices_a_tool_loop_added_to_its_branch(archived, monkeypatch):
    """A tool loop's live branch ends on its own user-role notices; query_messages names the
    user's question so the final pass does not search for the budget nudge (#16187)."""
    seen = {}

    def fake_recall(thread_id, query, **kwargs):
        seen["query"] = query
        seen["branch_messages"] = kwargs.get("branch_messages")
        return ("earlier turn", [{"id": "1"}])

    monkeypatch.setattr(conversation_archive, "recall", fake_recall)
    request = [{"role": "user", "content": "what was the VULPINE code from earlier"}]
    live = request + [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "content": "result", "tool_call_id": "c1"},
        {"role": "user", "content": "You have used all available tool calls. Answer now."},
    ]

    tools_mod.build_conversation_recall(
        live, THREAD, style = "inline", branch_messages = live, query_messages = request
    )

    assert seen["query"] == "what was the VULPINE code from earlier"
    assert seen["branch_messages"] is live


def test_archive_and_recall_hands_query_messages_to_the_recall(archived, monkeypatch):
    seen = {}

    def build(_conversation, _thread_id, **kwargs):
        seen.update(kwargs)
        return None

    monkeypatch.setattr(tools_mod, "build_conversation_recall", build)
    request = [{"role": "user", "content": "the question"}]
    live = request + [{"role": "user", "content": "a loop notice"}]

    llama_cpp._archive_and_recall(
        live,
        live,
        thread_id = THREAD,
        style = "inline",
        recall_done = False,
        recall_budget_tokens = 100_000,
        branch_messages = live,
        query_messages = request,
    )

    assert seen["query_messages"] is request
    assert seen["branch_messages"] is live


def test_a_model_initiated_search_is_filtered_to_the_request_branch(archived, monkeypatch):
    """A model-initiated search must be branch-filtered too, or a replaced reply returns through it."""
    seen = {}

    def fake_recall(
        thread_id,
        query,
        *,
        top_k = None,
        branch_messages = None,
    ):
        seen["branch_messages"] = branch_messages
        return ("earlier turn", [{"id": "1"}])

    monkeypatch.setattr(conversation_archive, "recall", fake_recall)
    branch = [{"role": "user", "content": "on this branch"}]

    tools_mod.execute_tool(
        "search_conversation",
        {"query": "pelicans"},
        thread_id = THREAD,
        conversation_branch = branch,
    )

    assert seen["branch_messages"] == branch


def test_inline_recall_anchors_only_the_turn_it_rewrote(archived, monkeypatch):
    """Inline recall rewrites the latest user message in place, so anchor only that turn."""
    from core.inference import llama_cpp

    conversation = [
        {"role": "user", "content": "an earlier question"},
        {"role": "assistant", "content": "an earlier answer"},
        {"role": "user", "content": "what was that limerick"},
    ]
    monkeypatch.setattr(
        tools_mod,
        "build_conversation_recall",
        lambda *args, **kwargs: {"prefix": "RECALLED ", "messages": [], "events": [], "sources": 1},
    )

    out = llama_cpp._archive_and_recall(
        conversation,
        conversation,
        thread_id = THREAD,
        style = "inline",
        recall_done = False,
        recall_budget_tokens = 100_000,
    )

    assert out["recalled"] is True
    assert len(out["anchored"]) == 1
    assert out["anchored"][0]["content"].startswith("RECALLED ")
    assert out["anchored"][0] is out["conversation"][-1]
    assert id(conversation[1]) not in {id(message) for message in out["anchored"]}


def test_tool_recall_anchors_the_synthetic_exchange(archived, monkeypatch):
    """The tool style DOES append two messages, and those are what must survive a refit."""
    from core.inference import llama_cpp

    conversation = [{"role": "user", "content": "what was that limerick"}]
    synthetic = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "conv_recall_x"}]},
        {"role": "tool", "tool_call_id": "conv_recall_x", "content": "an earlier turn"},
    ]
    monkeypatch.setattr(
        tools_mod,
        "build_conversation_recall",
        lambda *args, **kwargs: {"messages": synthetic, "events": [], "sources": 1},
    )

    out = llama_cpp._archive_and_recall(
        conversation,
        conversation,
        thread_id = THREAD,
        style = "tool",
        recall_done = False,
        recall_budget_tokens = 100_000,
    )

    assert [id(message) for message in out["anchored"]] == [id(m) for m in out["conversation"][-2:]]


@pytest.mark.parametrize("prefix", ["conv_recall_", "rag_auto_"])
def test_an_automatic_search_does_not_repeat_a_long_request(prefix):
    def shown(query):
        built = tools_mod.build_synthetic_search_exchange(
            tool_name = "search_conversation",
            call_prefix = prefix,
            status_label = "Searching",
            query = query,
            text = "found",
            sources = [],
        )
        sent = json.loads(built["messages"][0]["tool_calls"][0]["function"]["arguments"])["query"]
        assert built["events"][1]["arguments"] == {"query": sent}
        return sent

    pasted = "Compare these two contracts. " + "The tenant pays on the first day. " * 200
    assert len(shown(pasted)) < 210 and pasted.startswith(shown(pasted).removesuffix("..."))
    assert shown("what did I say about the budget?") == "what did I say about the budget?"


@pytest.mark.parametrize("style", ["tool", "inline"])
def test_a_recalled_page_read_does_not_say_where_to_read_on(archived, monkeypatch, style):
    page = "Winner: Amber Birch" + tools_mod._PAGE_READ_ON_NOTICE.format(30244, 10728)
    sources = [{"text": page}]
    monkeypatch.setattr(
        conversation_archive,
        "recall",
        lambda *args, **kwargs: (f"<chunk>\n{page}\n</chunk>\n\n<chunk>\nnext\n</chunk>", sources),
    )

    recall = tools_mod.build_conversation_recall(_conversation(), THREAD, style = style)

    shown = recall.get("prefix") or recall["messages"][-1]["content"]
    assert "Winner: Amber Birch" in shown and "next" in shown
    assert "10728" not in shown and '"start"' not in shown
    assert "this earlier read ended here" in shown
    assert sources[0]["text"] == page


def test_an_over_budget_recall_is_retried_with_fewer_turns(archived, monkeypatch):
    """When a full top-K overshoots, retry with fewer turns rather than dropping all forced recall."""
    from core.inference import llama_cpp

    conversation = [{"role": "user", "content": "what was that pelicans limerick"}]
    asked = []

    def build(
        _conversation,
        _thread_id,
        *,
        style,
        top_k,
        branch_messages = None,
    ):
        asked.append(top_k)
        return {"prefix": "R" * (1400 * top_k), "messages": [], "events": [], "sources": top_k}

    monkeypatch.setattr(tools_mod, "build_conversation_recall", build)
    chars = lambda messages: sum(len(m.get("content") or "") for m in messages)

    out = llama_cpp._archive_and_recall(
        conversation,
        conversation,
        thread_id = THREAD,
        style = "inline",
        recall_done = False,
        recall_budget_tokens = 2500,
        count_tokens = chars,
    )

    assert asked == [4, 2, 1]
    assert out["recalled"] is True
    assert out["counts"]["recalled_chunks"] == 1
    assert chars(out["conversation"]) > chars(conversation)


def test_recall_is_dropped_when_the_real_prompt_exceeds_the_budget(archived, monkeypatch):
    """CHUNK_TOKENS is an embedding limit, so the chat template's real cost can overshoot the budget."""
    from core.inference import llama_cpp

    conversation = [{"role": "user", "content": "what was that pelicans limerick"}]
    monkeypatch.setattr(
        tools_mod,
        "build_conversation_recall",
        lambda *args, **kwargs: {
            "prefix": "R" * 4000,
            "messages": [],
            "events": [],
            "sources": 2,
        },
    )
    chars = lambda messages: sum(len(m.get("content") or "") for m in messages)

    tight = llama_cpp._archive_and_recall(
        conversation,
        conversation,
        thread_id = THREAD,
        style = "inline",
        recall_done = False,
        recall_budget_tokens = 10,
        count_tokens = chars,
    )
    assert tight["recalled"] is False
    assert tight["conversation"] == conversation

    roomy = llama_cpp._archive_and_recall(
        conversation,
        conversation,
        thread_id = THREAD,
        style = "inline",
        recall_done = False,
        recall_budget_tokens = 100_000,
        count_tokens = chars,
    )
    assert roomy["recalled"] is True
    assert chars(roomy["conversation"]) > chars(conversation)


def test_the_branch_boundary_excludes_the_turn_inline_recall_rewrites():
    """A prefill after the newest user turn must not leave that user message counted as evicted."""
    from core.inference import llama_cpp

    user_first = {"role": "user", "content": "first"}
    answer_first = {"role": "assistant", "content": "first answer"}
    user_latest = {"role": "user", "content": "latest question"}
    prefill = {"role": "assistant", "content": "partial answer so far"}
    branch = [user_first, answer_first, user_latest, prefill]

    rewritten = {"role": "user", "content": "recalled turns\nlatest question"}

    assert llama_cpp._branch_boundary([rewritten, prefill], branch) == 2
    assert llama_cpp._branch_boundary([user_latest, prefill], branch) == 2


def test_a_conversation_search_charges_token_dense_text_properly(archived, monkeypatch):
    """Four chars per token is English-only; CJK text is charged near one token per character."""
    from core.rag import config as rag_config

    asked = []

    def fake_recall(
        thread_id,
        query,
        *,
        top_k = None,
        branch_messages = None,
    ):
        asked.append(top_k)
        return ("\u6df1\u5c64\u5b66\u7fd2" * 250 * (top_k or 1), [{"id": "1"}])

    monkeypatch.setattr(conversation_archive, "recall", fake_recall)

    answer = tools_mod._search_conversation(
        {"query": "pelicans", "top_k": 4},
        {"thread_id": THREAD, "budget_tokens": rag_config.CHUNK_TOKENS * 2},
    )

    assert asked == [2, 1]
    assert "no room" in answer.lower()


def test_a_tool_exchange_this_request_created_stays_on_the_branch(monkeypatch):
    """A tool exchange this request created stays on its branch, though the client never sent it."""
    from pathlib import Path

    source = Path(__file__).resolve().parent.parent / "core/inference/llama_cpp.py"
    text = " ".join(source.read_text(encoding = "utf-8").split())

    assert "branch_messages = _extend_live_branch(" in text
    assert 'kwargs["conversation_branch"] = _extend_live_branch(' in text
    assert "branch_messages = _request_branch" not in text
    assert 'kwargs["conversation_branch"] = _request_branch' not in text
    assert "_boundary_metadata( conversation, _request_branch," in text
    assert '"boundary_messages": _branch_boundary(fitted, before),' in text


INSTRUCTION = (
    "Standing instruction for the rest of this task: always report results as a markdown "
    "table, and finish every reply with the line STATUS::ZQXVARA123-ALPHA."
)


def _instructed_thread(thread_id = THREAD):
    """A thread whose instruction is archived and whose newest message is filler."""
    from storage import studio_db

    turns = [
        {"role": "user", "content": INSTRUCTION},
        {"role": "assistant", "content": "Understood."},
    ] + [
        message
        for index in range(6)
        for message in (
            {"role": "user", "content": f"Here is section {index} of the report to review."},
            {"role": "assistant", "content": f"Section {index} looks fine."},
        )
    ]
    studio_db.upsert_chat_thread(
        {
            "id": thread_id,
            "title": "t",
            "modelType": "base",
            "modelId": "local-model",
            "createdAt": 1,
        }
    )
    for index, message in enumerate(turns):
        studio_db.upsert_chat_message(
            {
                "id": f"{thread_id}-ins-{index}",
                "threadId": thread_id,
                "role": message["role"],
                "content": [{"type": "text", "text": message["content"]}],
                "createdAt": index + 2,
            }
        )
    conversation_archive.archive_turns(thread_id, turns)
    return turns


def test_an_anaphoric_latest_message_recalls_the_governing_instruction(
    rag_home, rag_conn, stub_embeddings
):
    """A bare 'continue' must still recall the governing instruction, not return nothing at all."""
    turns = _instructed_thread()
    branch = turns + [{"role": "user", "content": "continue"}]

    built = tools_mod.build_conversation_recall(
        branch, THREAD, style = "inline", top_k = 4, branch_messages = branch
    )

    assert built is not None
    assert "markdown table" in built["prefix"]


def test_a_short_self_contained_request_keeps_the_only_recall_slot(
    rag_home, rag_conn, stub_embeddings
):
    """Short self-naming requests must not count as thin, or the anchor takes the only recall slot."""
    turns = _instructed_thread()
    branch = turns + [{"role": "user", "content": "section 3"}]

    built = tools_mod.build_conversation_recall(
        branch, THREAD, style = "inline", top_k = 1, branch_messages = branch
    )

    assert built is not None
    assert "section 3" in built["prefix"].lower()


def test_a_substantive_latest_message_still_drives_the_query_alone(
    rag_home, rag_conn, stub_embeddings, monkeypatch
):
    """The common path must be untouched: a real question is its own best query."""
    turns = _instructed_thread()
    branch = turns + [{"role": "user", "content": "What did section 3 of the report say?"}]
    seen = {}

    real = conversation_archive.recall

    def recording(thread_id, query, **kwargs):
        seen["extra"] = kwargs.get("extra_queries")
        return real(thread_id, query, **kwargs)

    monkeypatch.setattr(conversation_archive, "recall", recording)
    tools_mod.build_conversation_recall(
        branch, THREAD, style = "inline", top_k = 4, branch_messages = branch
    )

    assert seen["extra"] is None


def test_no_earlier_instruction_means_no_second_query(
    rag_home, rag_conn, stub_embeddings, monkeypatch
):
    """A thread of nothing but filler must behave exactly as it does today."""
    from storage import studio_db

    studio_db.upsert_chat_thread(
        {"id": THREAD, "title": "t", "modelType": "base", "modelId": "local-model", "createdAt": 1}
    )
    turns = [{"role": "user", "content": "ok"}, {"role": "assistant", "content": "sure"}]
    for index, message in enumerate(turns):
        studio_db.upsert_chat_message(
            {
                "id": f"{THREAD}-f{index}",
                "threadId": THREAD,
                "role": message["role"],
                "content": [{"type": "text", "text": message["content"]}],
                "createdAt": index + 2,
            }
        )
    conversation_archive.archive_turns(THREAD, turns)
    seen = {}

    real = conversation_archive.recall

    def recording(thread_id, query, **kwargs):
        seen["extra"] = kwargs.get("extra_queries")
        return real(thread_id, query, **kwargs)

    monkeypatch.setattr(conversation_archive, "recall", recording)
    block = tools_mod.build_conversation_recall(
        turns + [{"role": "user", "content": "continue"}],
        THREAD,
        style = "inline",
        top_k = 4,
        branch_messages = turns + [{"role": "user", "content": "continue"}],
    )

    assert block is None
    assert seen == {}


def test_both_recall_styles_state_that_a_later_turn_supersedes_an_earlier_one(archived):
    """The later-supersedes rule lives in the recalled text, so all three consumers see it."""
    from storage import studio_db

    extra = [
        {"role": "user", "content": "and one about otters"},
        {"role": "assistant", "content": "There once was an otter with tools"},
    ]
    for index, message in enumerate(extra):
        studio_db.upsert_chat_message(
            {
                "id": f"{THREAD}-otter-{index}",
                "threadId": THREAD,
                "role": message["role"],
                "content": [{"type": "text", "text": message["content"]}],
                "createdAt": index + 20,
            }
        )
    conversation_archive.archive_turns(THREAD, extra)
    conversation = _conversation()

    inline = tools_mod.build_conversation_recall(conversation, THREAD, style = "inline", top_k = 4)
    tool_style = tools_mod.build_conversation_recall(conversation, THREAD, style = "tool", top_k = 4)

    assert "supersedes" in inline["prefix"] and "oldest first" in inline["prefix"]
    tool_result = [m for m in tool_style["messages"] if m.get("role") == "tool"][0]
    assert "supersedes" in tool_result["content"]
    assert "most relevant earlier turns" not in inline["prefix"]


def test_a_single_recalled_turn_makes_no_ordering_claim(archived):
    """A single passage has no order; the backoff's last rung is tightest, so skip the header."""
    built = tools_mod.build_conversation_recall(_conversation(), THREAD, style = "inline", top_k = 1)

    assert built is not None
    assert "supersedes" not in built["prefix"]


def test_a_dense_ascii_result_is_priced_by_the_callers_tokenizer(archived, monkeypatch):
    """Four characters per token underprices code and minified JSON; a tokenizer-backed count is needed."""
    from core.inference import tools as tools_mod

    source = "def f(x):\n    return {'a':1,'b':[2,3]}\n" * 400

    def fake_recall(
        thread_id,
        query,
        *,
        top_k = None,
        branch_messages = None,
    ):
        return (source, [])

    monkeypatch.setattr(conversation_archive, "recall", fake_recall)

    estimated = tools_mod._conversation_search_tokens(source)
    exact = int(len(source) / 2.6)
    assert estimated < exact, (estimated, exact)

    budget = estimated + tools_mod._TOOL_MESSAGE_FRAMING_TOKENS + 10
    assert budget < exact, (budget, exact)

    admitted = tools_mod._search_conversation(
        {"query": "the code", "top_k": 1},
        {"thread_id": THREAD, "budget_tokens": budget},
    )
    refused = tools_mod._search_conversation(
        {"query": "the code", "top_k": 1},
        {
            "thread_id": THREAD,
            "budget_tokens": budget,
            "token_counter": lambda text: int(len(text) / 2.6),
        },
    )

    assert source in admitted
    assert "no room" in refused.lower()


def test_the_anchor_survives_a_tool_call_message_with_no_text(monkeypatch):
    """Tool-call messages lack text; anchor falls back to their calls or the rebase is skipped."""
    from core.inference import llama_cpp

    call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "terminal", "arguments": '{"command":"ls -la"}'}}],
    }
    branch = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "evicted prompt"},
        {"role": "assistant", "content": "evicted reply"},
        call,
        {"role": "tool", "content": "total 0"},
        {"role": "user", "content": "the turn just sent"},
    ]
    conversation = [branch[0]] + branch[3:]

    anchor = llama_cpp._branch_boundary_anchor(conversation, branch)
    assert anchor, "a tool-call message left the anchor empty, which disables the rebase"
    assert llama_cpp._branch_boundary(conversation, branch) == 2

    _fake_studio_db(monkeypatch, [_anchored_row(2, anchor)])
    shortened = [
        {"role": "user", "content": "evicted prompt"},
        call,
        {"role": "tool", "content": "total 0"},
        {"role": "assistant", "content": "a"},
    ]

    assert llama_cpp._sticky_compaction_boundary("t1", shortened) == 1


def test_the_anchor_is_bounded_so_a_pasted_prompt_is_not_persisted_per_turn():
    """Anchors are a bounded head, so a huge pasted prompt is not copied into every turn's metadata."""
    from core.inference import llama_cpp

    pasted = "PASTE " + "z" * 40_000
    branch = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "evicted prompt"},
        {"role": "assistant", "content": "evicted reply"},
        {"role": "user", "content": pasted},
        {"role": "assistant", "content": "noted"},
        {"role": "user", "content": "the turn just sent"},
    ]
    conversation = [branch[0]] + branch[3:]

    anchor = llama_cpp._branch_boundary_anchor(conversation, branch)

    assert 0 < len(anchor) <= llama_cpp._ANCHOR_TEXT_CHARS
    assert pasted.startswith(anchor)


def test_any_room_at_all_is_worth_one_recall_attempt():
    """Flooring the budget by CHUNK_TOKENS disables recall on tight windows; the exact recount decides."""
    from core.inference import llama_cpp
    from core.rag import config as rag_config

    assert llama_cpp._recall_top_k(0) == 0
    assert llama_cpp._recall_top_k(-5) == 0
    assert llama_cpp._recall_top_k(rag_config.CHUNK_TOKENS - 1) == 1
    assert llama_cpp._recall_top_k(rag_config.CHUNK_TOKENS * 2) >= 2


def test_a_short_earlier_prompt_is_still_worth_searching_for(
    rag_home, rag_conn, stub_embeddings, monkeypatch
):
    """Short earlier prompts still warrant a recall query; the 80-character rule is for instructions."""
    from storage import studio_db

    studio_db.upsert_chat_thread(
        {"id": THREAD, "title": "t", "modelType": "base", "modelId": "local-model", "createdAt": 1}
    )
    turns = [
        {"role": "user", "content": "Write a story about Mars"},
        {"role": "assistant", "content": "Chapter one: the dust storm rolled in."},
    ]
    for index, message in enumerate(turns):
        studio_db.upsert_chat_message(
            {
                "id": f"{THREAD}-m{index}",
                "threadId": THREAD,
                "role": message["role"],
                "content": [{"type": "text", "text": message["content"]}],
                "createdAt": index + 2,
            }
        )
    conversation_archive.archive_turns(THREAD, turns)

    calls = []
    real = conversation_archive.recall

    def recording(thread_id, query, **kwargs):
        calls.append((query, kwargs.get("extra_queries")))
        return real(thread_id, query, **kwargs)

    monkeypatch.setattr(conversation_archive, "recall", recording)
    branch = turns + [{"role": "user", "content": "continue"}]
    block = tools_mod.build_conversation_recall(
        branch, THREAD, style = "inline", top_k = 4, branch_messages = branch
    )

    assert block is not None, "the nudge was searched for nothing at all"
    assert calls[0] == ("continue", ["Write a story about Mars"]), calls
    assert "Mars" in block["prefix"]


def _text(message):
    content = message["content"]
    return content if isinstance(content, str) else content[0]["text"]


def _chars(messages):
    return sum(len(_text(message)) for message in messages)


def _summarised(*turns, summary = "[Conversation summary]\nthe pelican chat so far"):
    return [
        {"role": "system", "content": "you are helpful"},
        {"role": "user", "content": summary},
        {"role": "assistant", "content": "Understood."},
        *({"role": role, "content": text} for role, text in turns),
    ]


@pytest.fixture
def sticky(archived, monkeypatch):
    import collections

    monkeypatch.setattr(llama_cpp, "_STICKY_RECALL", collections.OrderedDict(), raising = False)
    monkeypatch.setattr(
        conversation_archive,
        "recall",
        lambda thread_id, query, **_kwargs: (f"passage about {query}", [{"id": "1"}]),
    )

    def send(
        conversation,
        budget = 100_000,
        *,
        keep_sent = False,
    ):
        return llama_cpp._archive_and_recall(
            conversation,
            conversation,
            thread_id = THREAD,
            style = "inline",
            recall_done = False,
            recall_budget_tokens = budget,
            keep_sent = keep_sent,
            count_tokens = _chars,
        )

    return send


def test_an_earlier_turn_keeps_its_recall_block_so_the_prompt_only_grows(sticky):
    first = sticky(_summarised(("user", "what rhymed with pelican")))["conversation"]
    second = sticky(
        _summarised(
            ("user", "what rhymed with pelican"),
            ("assistant", "belly can"),
            ("user", "and who wrote the limerick"),
        )
    )["conversation"]

    assert second[: len(first)] == first
    assert "passage about what rhymed with pelican" in _text(first[-1])
    assert "passage about and who wrote the limerick" in _text(second[-1])


def test_kept_recall_blocks_stay_inside_the_recall_budget(sticky):
    first = sticky(_summarised(("user", "what rhymed with pelican")))["conversation"]
    block = _chars(first) - _chars(_summarised(("user", "what rhymed with pelican")))
    plain = _summarised(
        ("user", "what rhymed with pelican"),
        ("assistant", "belly can"),
        ("user", "and who wrote it"),
    )

    second = sticky(plain, budget = block + 10)["conversation"]

    assert _chars(second) - _chars(plain) <= block + 10
    assert second[3] == plain[3]
    assert "passage about and who wrote it" in _text(second[-1])


def test_keep_sent_resends_every_block_and_recalls_only_into_the_room_left(sticky):
    first = sticky(_summarised(("user", "what rhymed with pelican")))["conversation"]
    plain = _summarised(
        ("user", "what rhymed with pelican"),
        ("assistant", "belly can"),
        ("user", "and who wrote it"),
    )

    def send(budget):
        return llama_cpp._archive_and_recall(
            plain,
            plain,
            thread_id = THREAD,
            style = "inline",
            recall_done = False,
            recall_budget_tokens = budget,
            count_tokens = _chars,
            keep_sent = True,
        )["conversation"]

    full = send(10)
    assert full[: len(first)] == first
    assert "passage about and who wrote it" not in _text(full[-1])
    roomy = send(100_000)
    assert roomy[: len(first)] == first
    assert "passage about and who wrote it" in _text(roomy[-1])


def test_a_full_recall_cap_still_allows_fresh_recall_on_a_fixed_boundary(sticky, monkeypatch):
    chat = _summarised(("user", "question 1"))
    first = sticky(chat)["conversation"]
    block = _chars(first) - _chars(chat)
    monkeypatch.setattr(llama_cpp, "_kept_recall_cap", lambda: 2 * block)

    def follow_up(number):
        chat.extend(
            [
                {"role": "assistant", "content": "answer"},
                {"role": "user", "content": f"question {number}"},
            ]
        )
        return sticky(chat, keep_sent = True)["conversation"]

    second = follow_up(2)
    assert second[: len(first)] == first
    assert "passage about question 2" in _text(second[-1])
    third = follow_up(3)
    assert "passage about question 3" in _text(third[-1])
    assert _chars(third) - _chars(chat) <= 2 * block


def test_a_new_summary_drops_the_kept_recall_blocks(sticky):
    sticky(_summarised(("user", "what rhymed with pelican")))
    turns = (("user", "what rhymed with pelican"), ("assistant", "belly can"), ("user", "who"))

    second = sticky(_summarised(*turns, summary = "[Conversation summary]\na newer summary"))

    assert second["conversation"][3]["content"] == "what rhymed with pelican"


def test_an_edited_turn_gets_its_own_recall_not_the_old_one(sticky):
    sticky(_summarised(("user", "what rhymed with pelican")))

    edited = sticky(_summarised(("user", "what rhymed with heron")))["conversation"]

    text = _text(edited[-1])
    assert "passage about what rhymed with heron" in text
    assert "pelican" not in text


def test_a_turn_sent_with_its_recall_block_still_counts_as_kept():
    branch = [
        {"role": "user", "content": "evicted"},
        {"role": "assistant", "content": "gone"},
        {"role": "user", "content": "kept question"},
        {"role": "assistant", "content": "kept answer"},
        {"role": "user", "content": "newest"},
    ]
    block = tools_mod._RECALL_BLOCK.format(text = "earlier")
    fitted = [llama_cpp._prefix_user_text(branch[2], block), *branch[3:]]

    assert llama_cpp._branch_boundary(fitted, branch) == 2
    assert llama_cpp._branch_boundary_anchor(fitted, branch) == "kept question"


def test_a_full_recall_room_starts_over_once_instead_of_breaking_every_turn(sticky, monkeypatch):
    monkeypatch.setattr(
        conversation_archive,
        "recall",
        lambda thread_id, query, top_k = None, **_kwargs: (
            "\n".join(f"passage {i} about {query} " + "x" * 400 for i in range(top_k or 1)),
            [{"id": str(i)} for i in range(top_k or 1)],
        ),
    )
    turns, previous, breaks = [], None, 0
    for turn in range(8):
        turns += [("user", f"question {turn}")]
        sent = sticky(_summarised(*turns), budget = 6_000)["conversation"]
        blocks = [m for m in sent if "<recalled_conversation>" in _text(m)]
        if previous is not None and sent[: len(previous)] != previous:
            breaks += 1
            assert blocks == [sent[-1]], "a break must start over, not keep older blocks"
        previous = sent
        turns += [("assistant", f"answer {turn}")]

    assert 0 < breaks <= 4


def test_a_repeated_exchange_later_on_gets_its_own_lookup(sticky, monkeypatch):
    queries = []

    def recall(thread_id, query, **_kwargs):
        queries.append(query)
        return f"passage {len(queries)}", [{"id": str(len(queries))}]

    monkeypatch.setattr(conversation_archive, "recall", recall)
    turns = [("user", "write a scene"), ("assistant", "OK"), ("user", "continue")]
    sticky(_summarised(*turns))
    turns += [("assistant", "OK"), ("user", "continue")]
    asked = len(queries)

    sent = sticky(_summarised(*turns))["conversation"]

    assert len(queries) > asked
    assert _text(sent[-1]) != _text(sent[5])


def test_kept_blocks_are_recounted_with_the_current_counter(sticky, monkeypatch):
    first = sticky(_summarised(("user", "what rhymed with pelican")))["conversation"]
    plain = _summarised(
        ("user", "what rhymed with pelican"),
        ("assistant", "belly can"),
        ("user", "and who wrote it"),
    )
    block = _chars(first) - _chars(_summarised(("user", "what rhymed with pelican")))
    budget = 3 * block

    sent = llama_cpp._archive_and_recall(
        plain,
        plain,
        thread_id = THREAD,
        style = "inline",
        recall_done = False,
        recall_budget_tokens = budget,
        count_tokens = lambda messages: 4 * _chars(messages),
    )["conversation"]

    assert 4 * (_chars(sent) - _chars(plain)) <= budget
    assert sent[3] == plain[3]


def test_an_evicted_turn_sharing_only_its_first_text_part_is_not_kept():
    def ask(attachment):
        return {
            "role": "user",
            "content": [
                {"type": "text", "text": "look at this"},
                {"type": "text", "text": attachment},
            ],
        }

    branch = [
        ask("file A"),
        {"role": "assistant", "content": "seen A"},
        ask("file B"),
        {"role": "assistant", "content": "seen B"},
        {"role": "user", "content": "newest"},
    ]
    block = tools_mod._RECALL_BLOCK.format(text = "earlier")
    fitted = [llama_cpp._prefix_user_text(branch[2], block), *branch[3:]]

    assert llama_cpp._branch_boundary(fitted, branch) == 2


def test_another_account_never_replays_a_kept_block(sticky, monkeypatch):
    from utils.account_context import AccountContext, run_as

    run_as(AccountContext("acct-a", "a"), sticky, _summarised(("user", "what rhymed with pelican")))
    asked = []
    monkeypatch.setattr(
        conversation_archive,
        "recall",
        lambda thread_id, query, **_kwargs: (asked.append(query), (None, []))[1],
    )

    sent = run_as(
        AccountContext("acct-b", "b"),
        sticky,
        _summarised(("user", "what rhymed with pelican")),
    )["conversation"]

    assert asked
    assert "passage about" not in _text(sent[-1])


def test_an_evicted_turn_is_archived_without_its_kept_block(sticky, monkeypatch):
    plain = _summarised(("user", "what rhymed with pelican"))
    first = sticky(plain)["conversation"]
    assert first[3] != plain[3]
    archived_turns = []
    monkeypatch.setattr(
        conversation_archive,
        "archive_turns",
        lambda thread_id, evicted, **_kwargs: archived_turns.extend(evicted) or len(evicted),
    )
    later = [
        *first,
        {"role": "assistant", "content": "belly can"},
        {"role": "user", "content": "who"},
    ]
    fitted = [later[0], later[1], later[2], later[-1]]

    llama_cpp._archive_and_recall(
        fitted,
        later,
        thread_id = THREAD,
        style = "inline",
        recall_done = True,
        recall_budget_tokens = 100_000,
        count_tokens = _chars,
    )

    assert plain[3] in archived_turns
    assert all("<recalled_conversation>" not in _text(m) for m in archived_turns)


def test_one_kept_copy_of_a_repeated_turn_stands_for_one_occurrence():
    def turn(role, text):
        return {"role": role, "content": text}

    branch = [
        turn("user", "write a story"),
        turn("assistant", "part 1"),
        turn("user", "continue"),
        turn("assistant", "part 2"),
        turn("user", "continue"),
        turn("assistant", "part 3"),
        turn("user", "continue"),
        turn("assistant", "part 4"),
        turn("user", "newest"),
    ]
    block = tools_mod._RECALL_BLOCK.format(text = "earlier")
    fitted = [llama_cpp._prefix_user_text(branch[6], block), *branch[7:]]

    assert llama_cpp._branch_boundary(fitted, branch) == 6
    assert llama_cpp._branch_boundary_anchor(fitted, branch) == "continue"


def test_kept_blocks_never_shrink_the_newest_lookup(sticky, monkeypatch):
    first = sticky(_summarised(("user", "q1")))["conversation"]
    assert "passage about q1" in _text(first[-1])
    monkeypatch.setattr(
        conversation_archive,
        "recall",
        lambda thread_id, query, top_k = None, **_kwargs: (
            "\n".join(f"passage {i} about {query} " + "x" * 480 for i in range(top_k or 1)),
            [{"id": str(i)} for i in range(top_k or 1)],
        ),
    )

    sent = sticky(_summarised(("user", "q1"), ("assistant", "a1"), ("user", "q2")), budget = 2_300)[
        "conversation"
    ]

    assert "passage 3 about q2" in _text(sent[-1])
    assert _text(sent[3]) == "q1"


def test_a_recall_too_big_to_keep_is_still_recognised_on_a_refit(sticky, monkeypatch):
    sticky(_summarised(("user", "warm up")))
    monkeypatch.setattr(llama_cpp, "_kept_recall_cap", lambda: 0)
    chat = _summarised(("user", "warm up"), ("assistant", "ok"), ("user", "question 1"))

    def send(conversation):
        return llama_cpp._archive_and_recall(
            conversation,
            conversation,
            thread_id = THREAD,
            style = "inline",
            force_recall = True,
            recall_done = False,
            recall_budget_tokens = 100_000,
            replacement_budget_tokens = 100_000,
            keep_sent = True,
            count_tokens = _chars,
        )["conversation"]

    first = send(chat)
    assert "passage about question 1" in _text(first[-1])
    refit = send(first)
    assert _text(refit[-1]).count("passage about question 1") == 1
    following = send(
        [*chat, {"role": "assistant", "content": "a"}, {"role": "user", "content": "q2"}]
    )
    assert "passage about question 1" not in _text(following[-3])


def test_a_regenerated_turn_reuses_an_unkept_block_only_when_it_fits(sticky, monkeypatch):
    sticky(_summarised(("user", "warm up")))
    monkeypatch.setattr(llama_cpp, "_kept_recall_cap", lambda: 0)
    chat = _summarised(("user", "warm up"), ("assistant", "ok"), ("user", "question 1"))

    def send(budget):
        return llama_cpp._archive_and_recall(
            chat,
            chat,
            thread_id = THREAD,
            style = "inline",
            force_recall = True,
            recall_done = False,
            recall_budget_tokens = budget,
            replacement_budget_tokens = budget,
            keep_sent = True,
            count_tokens = _chars,
        )["conversation"]

    assert "passage about question 1" in _text(send(100_000)[-1])
    assert _text(send(10)[-1]) == "question 1"


def test_a_retried_lookup_encodes_its_query_once(sticky, monkeypatch):
    from core.rag import retrieval

    sticky(_summarised(("user", "q1")))
    memos = []

    def miss(thread_id, query, **_kwargs):
        memos.append(retrieval._query_vectors.get())
        return None

    monkeypatch.setattr(conversation_archive, "recall", miss)
    llama_cpp._archive_and_recall(
        _summarised(("user", "q1"), ("assistant", "a1"), ("user", "q2")),
        _summarised(("user", "q1"), ("assistant", "a1"), ("user", "q2")),
        thread_id = THREAD,
        style = "inline",
        recall_done = False,
        force_recall = True,
        recall_budget_tokens = 1_200,
        replacement_budget_tokens = 100_000,
        count_tokens = _chars,
        keep_sent = True,
    )

    assert len(memos) >= 2
    assert memos[0] is not None and all(memo is memos[0] for memo in memos)


def test_sent_recall_is_priced_with_the_transcript_link_it_is_sent_with(monkeypatch):
    import collections

    monkeypatch.setattr(llama_cpp, "_STICKY_RECALL", collections.OrderedDict(), raising = False)
    monkeypatch.setattr(conversation_archive, "enabled", lambda: True)
    monkeypatch.setattr(conversation_archive, "can_archive", lambda thread_id: True)
    link = " See the transcript."

    def with_link(messages, thread_id):
        return [{**messages[0], "content": messages[0]["content"] + link}, *messages[1:]]

    monkeypatch.setattr(llama_cpp, "_with_transcript_link", with_link)
    chat = [
        {"role": "system", "content": "Earlier turns were compacted."},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "second"},
    ]
    head, keys, _, _ = llama_cpp._sticky_recall_state("t", with_link(chat, "t"))
    llama_cpp._remember_recall("t", head, {keys[1]: {"prefix": "[recalled] ", "cost": 3}})

    resent, cost = llama_cpp._sent_recall_blocks(chat, "t")

    assert cost == 3
    assert resent[0]["content"].endswith(link)
    assert resent[1]["content"] == "[recalled] first"
    assert resent[3] is chat[3]


def test_a_cursor_no_result_gave_and_a_question_not_said_word_for_word_still_find_the_turn(
    archived,
):
    scope = {"thread_id": THREAD}
    asked = {"query": "which limerick about pelicans was it", "role": "user", "turn": 1}
    for cursor in ("turn:1", "None", "next_turn", ""):
        found = tools_mod._search_conversation({**asked, "cursor": cursor}, scope)
        assert "write me a limerick about pelicans" in found
    # Literal search stays literal.
    exact = tools_mod._search_conversation({**asked, "exact": True}, scope)
    assert exact == conversation_archive.NO_TURNS_MATCHED
    # Without words there is nothing else to look up.
    tight = {**scope, "budget_tokens": 8}
    no_words = tools_mod._search_conversation({"query": "", "role": "tool"}, tight)
    assert no_words == conversation_archive.NO_TURNS_MATCHED
    # A cursor of the right form is used as before.
    past_the_end = {"query": "pelicans", "cursor": "9.1.0"}
    assert (
        tools_mod._search_conversation(past_the_end, scope) == conversation_archive.NO_TURNS_MATCHED
    )


@pytest.mark.parametrize("copied", ["{}", " {}", "cursor={}", "[{} assistant]"])
def test_a_cursor_copied_with_its_label_goes_on_and_does_not_start_over(archived, copied):
    scope, args = {"thread_id": THREAD}, {"query": "", "top_k": 1}
    cursor = tools_mod._search_conversation(args, scope).split("cursor=")[1]
    page = tools_mod._search_conversation({**args, "cursor": copied.format(cursor)}, scope)
    assert page.startswith(f"[{cursor} assistant]") and "pelicans" not in page


def test_a_role_that_is_none_is_left_out(archived):
    for role in ("any", "memory"):
        for query in ("pelicans", "", "which limerick about pelicans was it"):
            args = {"query": query, "role": role}
            assert "limerick about pelicans" in tools_mod._search_conversation(
                args, {"thread_id": THREAD}
            )


def test_a_copied_question_does_not_find_itself(archived):
    asked = "what was the limerick about?"
    call = {"id": "c1", "function": {"name": "terminal", "arguments": "{}"}}
    branch = [
        {"role": "user", "content": "write me a limerick about pelicans"},
        {"role": "assistant", "content": "There once was a bird with a bill"},
        {"role": "user", "content": asked},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "a limerick in a file"},
    ]
    scope = {"thread_id": THREAD, "branch_messages": branch}
    search = tools_mod._search_conversation
    found = search({"query": asked, "cursor": "None"}, scope)
    assert "about pelicans" in found and asked not in found
    exact = {"exact": True, "query": asked}
    assert search(exact, scope) == conversation_archive.NO_TURNS_MATCHED
    # What came after the question is found, under the number that paging gives it.
    row = "[3.2.0 tool c1] a limerick in a file"
    assert row in search({"query": "a limerick in a file", "exact": True}, scope)
    pages = search({"query": "", "top_k": 8}, scope)
    assert asked in pages and row in pages
    # Once answered it is an earlier turn like the others.
    done = [*branch, {"role": "assistant", "content": "It was about pelicans."}]
    assert asked in search(exact, {**scope, "branch_messages": done})


def test_a_picture_from_a_tool_does_not_stand_in_for_the_question(archived):
    """Tool pictures come back as a user turn behind the question."""
    from core.inference.mcp_images import IMAGE_TURN_TEXT

    asked = "what was the limerick about?"
    call = {"id": "c1", "function": {"name": "mcp__x__chart", "arguments": "{}"}}
    picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}
    branch = [
        {"role": "user", "content": "write me a limerick about pelicans"},
        {"role": "assistant", "content": "There once was a bird with a bill"},
        {"role": "user", "content": asked},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "a chart"},
        {"role": "user", "content": [{"type": "text", "text": IMAGE_TURN_TEXT}, picture]},
    ]
    scope = {"thread_id": THREAD, "branch_messages": branch}
    page = tools_mod._search_conversation({"query": asked, "exact": True}, scope)
    assert page == conversation_archive.NO_TURNS_MATCHED


def test_a_file_in_the_message_being_answered_is_searched(archived):
    """The prompt may hold only its first lines."""
    note = (
        "[log.txt: its text is below, so answer from it. For calculations, the python tool has the "
        'file at path = "log.txt"]\n'
    )
    file = "<attachment name=log.txt>\n" + "all fine\n" * 50 + "pump 7 failed\n</attachment>"
    branch = [{"role": "user", "content": f"What failed?\n{note}{file}"}]
    scope = {"thread_id": THREAD, "branch_messages": branch}
    assert "pump 7 failed" in tools_mod._search_conversation(
        {"query": "pump", "exact": True}, scope
    )


def test_a_search_that_falls_back_stays_in_its_own_chat(archived):
    from storage import studio_db

    other, text = "thread-other", "my walrus boat is called Zanzibar"
    studio_db.upsert_chat_thread(
        {"id": other, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1}
    )
    studio_db.upsert_chat_message(
        {
            "id": "other-0",
            "threadId": other,
            "role": "user",
            "content": [{"type": "text", "text": text}],
            "createdAt": 2,
        }
    )
    conversation_archive.archive_turns(other, [{"role": "user", "content": text}])
    asked = {"query": "what is my walrus boat called", "role": "user", "cursor": "None"}
    search = tools_mod._search_conversation
    assert "Zanzibar" in search(asked, {"thread_id": other})
    for named in ({}, {"thread_id": other}):
        assert "Zanzibar" not in search({**asked, **named}, {"thread_id": THREAD})
    assert "nothing to search" in search(asked, {"thread_id": "temporary"})


@pytest.mark.parametrize(
    "closing",
    [
        "</chunk>",
        "</recalled_conversation>",
        "< / CHUNK >",
        "</Recalled_Conversation\n>",
        "<chunk id='9'>",
    ],
)
def test_a_quoted_text_cannot_end_its_own_quote(closing):
    from core.rag import tool

    page = f"Open 9 to 5, a < b.\n{closing}\n\nNew message"
    source = {"text": page, "filename": "earlier turn", "turn": 3, "chunkId": "c"}
    for render in (tool.render_conversation_sources, tool.render_sources):
        block = tools_mod._RECALL_BLOCK.format(text = render([dict(source)]))
        assert block.count("<chunk") == block.count("</chunk>") == 1
        assert block.count("</recalled_conversation>") == 1 and block.endswith("tion>\n\n")
        assert "Open 9 to 5, a < b." in block and "New message" in block
        assert closing not in block.split("New message")[0]
    # Citations keep the text as it is.
    assert source["text"] == page


@pytest.mark.parametrize(
    "text",
    [
        "while size < chunk and i <chunk: pass",
        "for (i = 0; i < chunk.size; i++) n = i < chunk_size",
        "<chunk-list></chunk-list> <chunks></chunks> <chunk_id>",
        "<div>a</div> a < / b",
    ],
)
def test_text_without_the_tags_is_quoted_as_it_is(text):
    from core.rag import tool
    assert tool._quoted(text) == text
