# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json

import pytest

from core.inference.context_refusal import describe_unservable_tool_call
from core.inference.context_window import (
    _ARG_COMPACTION_FLOOR_CHARS,
    _blamed_role,
    compact_completed_tool_arguments,
    compact_executed_call_arguments,
    compact_refused_tool_arguments,
    compact_newest_tool_arguments,
    compaction_receipt_field,
    first_changed_message,
    turn_is_servable,
    turn_overflow_tokens,
)


def _call(
    call_id = "c1",
    name = "edit_file",
    **arguments,
):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def _thread(
    body,
    *,
    answered = True,
    call_id = "c1",
):
    messages = [
        {"role": "user", "content": "Create a Flappy Bird game in HTML"},
        {
            "role": "assistant",
            "content": "Writing the file.",
            "tool_calls": [_call(call_id, path = "flappy-bird.html", old_string = "", new_string = body)],
        },
    ]
    if answered:
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": "edit_file",
                "content": f"Wrote {len(body)} chars to flappy-bird.html",
            }
        )
    return messages


def _replayed_arguments(messages):
    return messages[1]["tool_calls"][0]["function"]["arguments"]


def test_an_executed_call_gives_up_its_arguments():
    body = "<!DOCTYPE html>" + "x" * 8000
    messages = _thread(body)
    fitted, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 1
    replayed = json.loads(_replayed_arguments(fitted))
    assert str(len(body)) in replayed["new_string"]
    # Keep the path: a model that cannot see which file it wrote writes it again.
    assert replayed["path"] == "flappy-bird.html"
    assert "flappy-bird.html" in replayed["new_string"]
    assert len(_replayed_arguments(fitted)) < len(_replayed_arguments(messages))


def test_what_the_tool_received_is_never_rewritten():
    body = "x" * 8000
    messages = _thread(body)
    before = _replayed_arguments(messages)

    fitted, _ = compact_completed_tool_arguments(messages)

    assert _replayed_arguments(messages) == before
    assert body in before
    assert fitted is not messages


def test_a_call_still_awaiting_its_result_is_left_alone():
    messages = _thread("x" * 8000, answered = False)

    fitted, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 0
    assert fitted is messages


def test_protect_last_holds_the_freshest_exchange_clear():
    messages = _thread("x" * 8000)

    _, compacted = compact_completed_tool_arguments(messages, protect_last = 2)

    assert compacted == 0


def test_small_arguments_are_not_worth_a_receipt():
    """The compaction floor must apply to the total, not to each string."""
    messages = _thread("x" * 200)

    _, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 0


def test_a_batch_of_small_edits_is_compacted_on_its_total():
    edits = [
        {
            "old_string": f"def old_{i}():\n" + "    pass\n" * 60,
            "new_string": f"def new_{i}():\n" + "    return 1\n" * 60,
        }
        for i in range(20)
    ]
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("c1", "edit_file", path = "a.py", edits = edits)],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "edit_file", "content": "Applied 20 edits"},
    ]

    def _args(msgs):
        return msgs[0]["tool_calls"][0]["function"]["arguments"]

    before = len(_args(messages))
    assert all(
        len(value) < _ARG_COMPACTION_FLOOR_CHARS for edit in edits for value in edit.values()
    ), "fixture must keep every leaf under the per-leaf floor"

    fitted, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 1
    assert len(_args(fitted)) < before // 2


def test_one_large_edit_beside_many_small_ones_still_compacts_all_of_them():
    """Choose the mode from the batch total, not the largest leaf."""
    edits = [{"old_string": "X" * 1100, "new_string": "Y" * 1100}]
    edits += [
        {"old_string": f"a{i:03d}" + "m" * 795, "new_string": f"b{i:03d}" + "n" * 795}
        for i in range(50)
    ]
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("c1", "edit_file", path = "a.py", edits = edits)],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "edit_file", "content": "Applied 51 edits"},
    ]

    def _args(msgs):
        return msgs[0]["tool_calls"][0]["function"]["arguments"]

    before = len(_args(messages))
    assert before > 80_000, "fixture must be the size the replay actually costs"

    fitted, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 1
    assert len(_args(fitted)) < before // 4


def test_a_thread_with_no_tool_calls_is_returned_untouched():
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]

    fitted, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 0
    assert fitted is messages


def test_unparseable_arguments_still_report_their_size():
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "edit_file", "arguments": "{not json" + "x" * 8000},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "edit_file", "content": "ok"},
    ]

    fitted, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 1
    assert "8009" in fitted[0]["tool_calls"][0]["function"]["arguments"]


def test_arguments_spread_thin_are_left_rather_than_grown():
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("c1", **{f"k{i}": "v" for i in range(200)})],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "edit_file", "content": "ok"},
    ]

    _, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 0


@pytest.mark.parametrize(
    "prompt_tokens, servable",
    [(0, True), (2000, True), (4096, False), (9000, False)],
)
def test_zero_room_is_the_refusal_the_budget_could_not_express(prompt_tokens, servable):
    """tool_result_budget clamps at zero, which truncation reads as a number, not a stop."""
    assert (
        turn_is_servable(4096, 512, prompt_tokens) is servable
    ), f"{prompt_tokens} tokens against a 4096 window"


def test_a_tool_call_turn_is_blamed_apart_from_a_resumed_reply():
    assert _blamed_role({"role": "assistant", "content": "half a repl"}) == "assistant"
    assert _blamed_role({"role": "assistant", "tool_calls": [_call()]}) == "assistant_tool_call"
    assert _blamed_role({"role": "tool", "content": "out"}) == "tool"


def test_the_pre_execution_refusal_promises_nothing_was_written():
    message = describe_unservable_tool_call("edit_file", 4237, 4096)

    assert "edit_file" in message
    assert "4237" in message and "4096" in message
    assert "Nothing was written" in message


def test_the_refusal_says_when_history_was_already_spent():
    assert "compacted" in describe_unservable_tool_call("edit_file", 4237, 4096, compacted_calls = 2)
    assert "compacted" not in describe_unservable_tool_call("edit_file", 4237, 4096)


def test_content_nested_in_the_edits_array_is_still_elided():
    body = "<!DOCTYPE html>" + "y" * 8000
    messages = [
        {
            "role": "assistant",
            "content": "Writing.",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "edit_file",
                        "arguments": json.dumps(
                            {
                                "path": "flappy-bird.html",
                                "edits": [{"old_string": "", "new_string": body}],
                            }
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "edit_file", "content": "Created it"},
    ]

    fitted, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 1
    replayed = json.loads(fitted[0]["tool_calls"][0]["function"]["arguments"])
    assert body not in json.dumps(fitted)
    assert replayed["path"] == "flappy-bird.html"
    assert str(len(body)) in replayed["edits"][0]["new_string"]


def test_a_refused_call_is_not_described_as_written():
    body = "y" * 8000
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "edit_file",
                        "arguments": json.dumps(
                            {"path": "a.html", "edits": [{"old_string": "", "new_string": body}]}
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "edit_file",
            "content": "Not enough context",
        },
    ]

    fitted = compact_refused_tool_arguments(messages, "c1")

    replayed = json.dumps(fitted)
    assert body not in replayed
    assert "refused before it ran" in replayed
    assert "re-read the file" not in replayed


def test_compacting_a_refusal_leaves_other_calls_alone():
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _call("keep", "edit_file", path = "a.py", note = "z" * 8000),
                _call("drop", "edit_file", path = "b.py", note = "q" * 8000),
            ],
        },
        {"role": "tool", "tool_call_id": "drop", "name": "edit_file", "content": "refused"},
    ]

    fitted = compact_refused_tool_arguments(messages, "drop")

    calls = fitted[0]["tool_calls"]
    assert "z" * 8000 in calls[0]["function"]["arguments"]
    assert "q" * 8000 not in calls[1]["function"]["arguments"]


@pytest.mark.parametrize(
    "prompt_tokens, servable",
    [
        # Observed at a 4096 window: llama-server admits on size alone and would serve these.
        (3504, True),
        (3549, True),
        (3712, True),
        (3740, False),
        (4119, False),
    ],
)
def test_the_gate_refuses_only_what_the_server_would_reject(prompt_tokens, servable):
    """prompt_budget reserves all of max_tokens, too strict to gate whether a call may run."""
    assert turn_is_servable(4096, 512, prompt_tokens) is servable


def test_the_refusal_does_not_read_as_a_contradiction():
    message = describe_unservable_tool_call("edit_file", 3740, 4096)

    assert "no room to reply" in message


def test_a_receipt_cannot_be_mistaken_for_the_tools_output():
    body = "y" * 8000
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "edit_file",
                        "arguments": json.dumps(
                            {"path": "a.html", "edits": [{"old_string": "", "new_string": body}]}
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "edit_file", "content": "Created a.html"},
    ]

    replayed = json.dumps(compact_executed_call_arguments(messages, "c1"))

    assert "arguments you sent" in replayed
    assert "Not tool output" in replayed
    assert "Created a.html" in replayed


@pytest.mark.parametrize(
    "reply",
    [
        # The approval gate's own wording, verbatim.
        "The user declined to run this tool call.",
        "Error: edit_file arguments were cut off after 82 characters and could not be "
        "read, so nothing ran. Resend as complete JSON.",
        "Error: edit_file arguments are not valid JSON, so nothing ran.",
    ],
)
def test_a_call_that_never_ran_keeps_its_arguments(reply):
    """A role=tool reply proves an answer, not an execution."""
    messages = _thread("x" * 8000)
    messages[-1]["content"] = reply

    fitted, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 0
    assert fitted is messages
    assert "already written" not in json.dumps(fitted)


def test_an_ordinary_result_is_still_compacted_beside_one_that_did_not_run():
    body = "x" * 8000
    messages = _thread(body)
    messages.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("c2", "edit_file", path = "b.py", new_string = "y" * 8000)],
        }
    )
    messages.append(
        {
            "role": "tool",
            "tool_call_id": "c2",
            "name": "edit_file",
            "content": "The user declined to run this tool call.",
        }
    )

    fitted, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 1
    assert body not in json.dumps(fitted[1])
    assert "y" * 8000 in json.dumps(fitted[3])


def _reused_id_thread():
    """The parsers really do restart tool-call ids at call_0 each turn."""
    return [
        {"role": "user", "content": "Write the file"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("call_0", "edit_file", path = "first.html", new_string = "a" * 4000)],
        },
        {
            "role": "tool",
            "tool_call_id": "call_0",
            "name": "edit_file",
            "content": "Wrote first.html",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("call_0", "edit_file", path = "second.html", new_string = "b" * 4000)],
        },
    ]


def test_compaction_does_not_reach_back_to_an_older_call_of_the_same_id():
    """Tool-call ids repeat across turns, so a reply must match the newest call."""
    messages = _reused_id_thread()
    messages.append(
        {
            "role": "tool",
            "tool_call_id": "call_0",
            "name": "edit_file",
            "content": "Wrote second.html",
        }
    )

    fitted = compact_executed_call_arguments(messages, "call_0")

    assert "b" * 4000 not in json.dumps(fitted[3]), "the current call was not compacted"
    assert "a" * 4000 in json.dumps(fitted[1]), "an earlier call of the same id was rewritten"


def test_a_refusal_does_not_relabel_an_earlier_success_as_refused():
    messages = _reused_id_thread()
    messages.append(
        {
            "role": "tool",
            "tool_call_id": "call_0",
            "name": "edit_file",
            "content": "Not enough context",
        }
    )

    fitted = compact_refused_tool_arguments(messages, "call_0")

    assert "refused before it ran" in json.dumps(fitted[3])
    assert "refused before it ran" not in json.dumps(fitted[1])
    assert "a" * 4000 in json.dumps(fitted[1])


@pytest.mark.parametrize("tool_name", ["python", "terminal", "web_search", "mcp__server__tool"])
def test_a_tool_that_writes_no_file_is_not_told_its_arguments_are_on_disk(tool_name):
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("c1", tool_name, code = "print(1)\n" * 500)],
        },
        {"role": "tool", "tool_call_id": "c1", "name": tool_name, "content": "1"},
    ]

    fitted, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 1, "the arguments still have to be spent; only the wording changes"
    replayed = json.dumps(fitted)
    assert "on disk" not in replayed.replace("nothing was written to disk", "")
    assert "already written" not in replayed
    assert "the call already ran" in replayed


def test_the_file_receipt_is_unchanged_for_edit_file():
    messages = _thread("<!DOCTYPE html>" + "x" * 8000)

    fitted, _ = compact_completed_tool_arguments(messages)

    replayed = _replayed_arguments(fitted)
    assert "already written to flappy-bird.html" in replayed
    assert "the file on disk holds it" in replayed


def test_a_refused_call_with_malformed_arguments_is_not_replayed_as_having_run():
    broken = '{"path":"a.html","new_string":"' + "z" * 4000
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "edit_file", "arguments": broken},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "edit_file",
            "content": "Not enough context",
        },
    ]

    fitted = compact_refused_tool_arguments(messages, "c1")

    replayed = json.dumps(fitted)
    assert "z" * 4000 not in replayed
    assert "refused before it ran" in replayed
    assert "after the call ran" not in replayed


@pytest.mark.parametrize(
    "tool_name, lever",
    [
        ("edit_file", "ask for a smaller file"),
        ("python", "run a shorter program"),
        ("terminal", "run a shorter command"),
        ("mcp__server__tool", "ask for less in one call"),
    ],
)
def test_the_refusal_offers_a_lever_the_tool_actually_has(tool_name, lever):
    message = describe_unservable_tool_call(tool_name, 4119, 4096)

    assert lever in message
    if tool_name != "edit_file":
        assert "smaller file" not in message


def test_an_earlier_success_does_not_vouch_for_a_later_declined_call():
    """Answered ids are per turn: an older success must not vouch for a reused call_0."""
    messages = _reused_id_thread()
    messages.append(
        {
            "role": "tool",
            "tool_call_id": "call_0",
            "name": "edit_file",
            "content": "The user declined to run this tool call.",
        }
    )

    fitted, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 1
    assert "a" * 4000 not in json.dumps(fitted[1])
    assert "b" * 4000 in json.dumps(fitted[3])
    assert "already written to second.html" not in json.dumps(fitted)


def test_an_edit_that_ran_and_failed_is_not_called_written():
    body = "x" * 8000
    messages = _thread(body)
    messages[-1]["content"] = "Error: old_string not found in flappy-bird.html"

    fitted, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 1, "the arguments are still spent; only the wording changes"
    replayed = json.dumps(fitted)
    assert body not in replayed
    assert "already written" not in replayed
    assert "the file on disk holds it" not in replayed
    assert "the call already ran" in replayed


def test_a_successful_edit_still_earns_the_file_wording():
    messages = _thread("<!DOCTYPE html>" + "x" * 8000)

    fitted, _ = compact_completed_tool_arguments(messages)

    assert "already written to flappy-bird.html" in _replayed_arguments(fitted)


@pytest.mark.parametrize("tool_name", ["python", "terminal"])
def test_a_non_file_tool_is_not_told_it_wrote_nothing(tool_name):
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("c1", tool_name, code = "open('out.txt','w')\n" * 400)],
        },
        {"role": "tool", "tool_call_id": "c1", "name": tool_name, "content": "done"},
    ]

    fitted, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 1
    replayed = json.dumps(fitted)
    assert "nothing was written" not in replayed
    assert "already written" not in replayed
    assert "the call already ran" in replayed


def test_the_destination_path_survives_aggregate_compaction():
    long_path = "src/" + "very_long_directory_name/" * 20 + "module.py"
    assert len(long_path) > 256
    edits = [
        {"old_string": "a" * 300, "new_string": "b" * 300},
        {"old_string": "c" * 300, "new_string": "d" * 300},
    ]
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("c1", "edit_file", path = long_path, edits = edits)],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "edit_file", "content": "Applied 2 edits"},
    ]

    fitted, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 1
    replayed = fitted[0]["tool_calls"][0]["function"]["arguments"]
    assert long_path in replayed, "the model can no longer name the file it just changed"
    assert "a" * 300 not in replayed


@pytest.mark.parametrize(
    "tool_name, expect_file_wording",
    [("edit_file", True), ("python", False), ("terminal", False), ("mcp__s__t", False)],
)
def test_the_refusal_blames_a_file_only_when_a_file_is_involved(tool_name, expect_file_wording):
    from core.inference.context_window import _blamed_role  # noqa: PLC0415

    message = {"role": "assistant", "tool_calls": [_call("c1", tool_name, code = "x")]}

    role = _blamed_role(message)

    assert role == ("assistant_tool_call" if expect_file_wording else "assistant_tool_payload")


def test_a_reply_pairs_with_the_newest_pending_call_of_a_reused_id():
    """Pair a reply with the newest pending call of a reused id, not an interrupted one."""
    body_a = "a" * 4000
    body_b = "b" * 4000
    messages = [
        {"role": "user", "content": "Write the file"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("call_0", "edit_file", path = "first.html", new_string = body_a)],
        },
        {"role": "user", "content": "Try again"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("call_0", "edit_file", path = "second.html", new_string = body_b)],
        },
        {
            "role": "tool",
            "tool_call_id": "call_0",
            "name": "edit_file",
            "content": "Wrote second.html",
        },
    ]

    fitted, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 1
    assert body_b not in json.dumps(fitted[3]), "the call that actually ran was not compacted"
    assert body_a in json.dumps(fitted[1]), "an unanswered call was called executed"


def test_a_mixed_batch_is_blamed_on_the_call_that_made_it_large():
    from core.inference.context_window import _blamed_role  # noqa: PLC0415
    message = {
        "role": "assistant",
        "tool_calls": [
            _call("c1", "edit_file", path = "a.py", edits = [{"old_string": "a", "new_string": "b"}]),
            _call("c2", "python", code = "x" * 40000),
        ],
    }

    assert _blamed_role(message) == "assistant_tool_payload"


def test_a_batch_whose_bulk_is_the_file_edit_still_gets_the_file_wording():
    from core.inference.context_window import _blamed_role  # noqa: PLC0415
    message = {
        "role": "assistant",
        "tool_calls": [
            _call("c1", "edit_file", path = "a.py", new_string = "x" * 40000),
            _call("c2", "python", code = "print(1)"),
        ],
    }

    assert _blamed_role(message) == "assistant_tool_call"


def test_a_reply_the_window_replaced_does_not_prove_a_write():
    """A window stub carries no failure markers, so it must get neutral wording."""
    from core.inference.context_window import _completed_phrase_for  # noqa: PLC0415
    from core.inference.tools import _zero_room_stub  # noqa: PLC0415

    stub = _zero_room_stub(2401, None, True)
    written = _completed_phrase_for("edit_file", "Wrote 2401 chars to a.html")
    omitted = _completed_phrase_for("edit_file", stub)

    assert "written" in written, "the fixture no longer describes a real write"
    assert omitted != written, "a reply the window ate was read as proof of a write"
    assert "written" not in omitted


def test_a_truncated_reply_is_inconclusive_too():
    from core.inference.context_window import _completed_phrase_for  # noqa: PLC0415
    cut = "Wrote 2401 ch\n\n... (truncated to 13 chars for the model; 2401 chars total)"

    assert "written" not in _completed_phrase_for("edit_file", cut)


def test_a_refused_call_is_compacted_below_the_general_floor():
    from core.inference.context_window import (  # noqa: PLC0415
        _ARG_COMPACTION_TOTAL_FLOOR_CHARS,
        compact_refused_tool_arguments,
    )

    body = "x" * 400
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("c1", "python", code = body)],
        },
    ]
    before = messages[0]["tool_calls"][0]["function"]["arguments"]
    assert len(before) < _ARG_COMPACTION_TOTAL_FLOOR_CHARS, "fixture must sit under the floor"

    fitted = compact_refused_tool_arguments(messages, "c1")
    after = fitted[0]["tool_calls"][0]["function"]["arguments"]

    assert len(after) < len(before), "a refused call under the floor was left whole"
    assert body not in after


def test_a_receipt_that_would_grow_the_prompt_is_still_refused():
    from core.inference.context_window import compact_refused_tool_arguments  # noqa: PLC0415

    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("c1", "python", code = "print(1)")],
        },
    ]
    before = messages[0]["tool_calls"][0]["function"]["arguments"]

    fitted = compact_refused_tool_arguments(messages, "c1")

    assert fitted[0]["tool_calls"][0]["function"]["arguments"] == before


def test_an_overflowing_tool_turn_is_blamed_on_the_call_not_the_reply():
    """Strict templates render a call only with its reply, so overflow belongs to the call."""
    from core.inference.context_window import _blamed_role_for_turn  # noqa: PLC0415

    messages = [
        {"role": "user", "content": "run it"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("c1", "python", code = "x" * 40000)],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "python", "content": "ok"},
    ]

    assert _blamed_role_for_turn(messages) == "assistant_tool_payload"


def test_a_tool_reply_with_no_call_behind_it_is_still_blamed_on_itself():
    from core.inference.context_window import _blamed_role_for_turn  # noqa: PLC0415
    messages = [
        {"role": "user", "content": "run it"},
        {"role": "tool", "tool_call_id": "c1", "name": "python", "content": "x" * 40000},
    ]

    assert _blamed_role_for_turn(messages) == "tool"


@pytest.mark.parametrize(
    "compact, reply",
    [
        (lambda m: compact_completed_tool_arguments(m)[0], "Edited flappy-bird.html"),
        (lambda m: compact_completed_tool_arguments(m)[0], "Error: 'old_string' was not found"),
        (lambda m: compact_executed_call_arguments(m, "c1"), "Edited flappy-bird.html"),
        (lambda m: compact_refused_tool_arguments(m, "c1"), "Not enough context"),
    ],
)
def test_every_receipt_is_recognised_if_the_model_sends_it_back(compact, reply):
    messages = _thread("<!DOCTYPE html>" + "x" * 8000)
    messages[-1]["content"] = reply

    replayed = json.loads(_replayed_arguments(compact(messages)))

    assert compaction_receipt_field(replayed) == "new_string"


def test_the_unparseable_receipt_is_recognised_too():
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "edit_file", "arguments": "{not json" + "x" * 8000},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "edit_file", "content": "ok"},
    ]

    fitted, _ = compact_completed_tool_arguments(messages)

    replayed = json.loads(fitted[0]["tool_calls"][0]["function"]["arguments"])
    assert compaction_receipt_field(replayed) == "_unsloth_compacted"


@pytest.mark.parametrize(
    "arguments",
    [
        {"path": "a.py", "edits": [{"old_string": "a", "new_string": "b"}]},
        {"code": "print('<3 chars of arguments you sent, quoted>')"},
        {"note": "12 chars of arguments you sent,\nacross lines"},
        {
            "new_string": "<410 chars of arguments you sent, elided to save room; the call already "
            "ran. Not tool output> return value"
        },
        {"new_string": "<12 chars of arguments you sent, see the notes>"},
        {"count": 3, "flags": [True, None]},
    ],
)
def test_ordinary_arguments_are_not_taken_for_a_receipt(arguments):
    assert compaction_receipt_field(arguments) is None


def _three_completed_calls(body_chars = 6000, count = 3):
    messages = [{"role": "user", "content": "Build the site"}]
    for index in range(count):
        call_id = f"c{index}"
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    _call(
                        call_id, path = f"p{index}.html", old_string = "", new_string = "z" * body_chars
                    )
                ],
            }
        )
        messages.append(
            {"role": "tool", "tool_call_id": call_id, "name": "edit_file", "content": "Edited"}
        )
    messages.append({"role": "user", "content": "And the footer"})
    return messages


def test_free_chars_takes_the_newest_calls_and_leaves_the_cached_prefix_alone():
    messages = _three_completed_calls()
    fitted, compacted = compact_completed_tool_arguments(messages, free_chars = 1)
    assert compacted == 1
    assert fitted[:5] == messages[:5] and all(a is b for a, b in zip(fitted[:5], messages[:5]))
    assert fitted[5] is not messages[5]
    assert first_changed_message(messages, fitted) == 5


def test_free_chars_keeps_going_until_enough_is_freed():
    messages = _three_completed_calls()
    one_call = len(messages[5]["tool_calls"][0]["function"]["arguments"])
    fitted, compacted = compact_completed_tool_arguments(messages, free_chars = one_call + 1)
    assert compacted == 2
    assert first_changed_message(messages, fitted) == 3


def test_without_free_chars_every_call_is_compacted_as_before():
    messages = _three_completed_calls()
    fitted, compacted = compact_completed_tool_arguments(messages)
    assert compacted == 3
    assert first_changed_message(messages, fitted) == 1


def test_free_chars_still_respects_protect_last():
    messages = _three_completed_calls()[:-1]
    fitted, compacted = compact_completed_tool_arguments(messages, protect_last = 2, free_chars = 1)
    assert compacted == 1
    assert first_changed_message(messages, fitted) == 3


def test_the_newest_calls_are_used_when_they_fit():
    messages = _three_completed_calls()
    seen = []

    def fits(fitted):
        seen.append(fitted)
        return True

    fitted, compacted = compact_newest_tool_arguments(messages, tokens_to_free = 10, fits = fits)
    assert compacted == 1 and len(seen) == 1
    assert first_changed_message(messages, fitted) == 5


def test_every_call_is_compacted_when_the_newest_are_not_enough():
    messages = _three_completed_calls()
    fitted, compacted = compact_newest_tool_arguments(
        messages, tokens_to_free = 10, fits = lambda _fitted: False
    )
    assert compacted == 3
    assert first_changed_message(messages, fitted) == 1


def test_a_failed_recount_falls_back_to_every_call():
    messages = _three_completed_calls()
    tried = []

    def fits(_fitted):
        tried.append(1)
        raise RuntimeError("llama-server is not loaded")

    _, compacted = compact_newest_tool_arguments(messages, tokens_to_free = 10, fits = fits)
    assert compacted == 3 and len(tried) == 1, "a failing tokenizer was asked again"


def _compacted_calls(fitted):
    return sum(
        "chars of arguments" in call["function"]["arguments"]
        for message in fitted
        for call in message.get("tool_calls") or []
    )


def test_a_recount_that_raises_mid_bisection_keeps_the_smallest_verified_count():
    messages = _three_completed_calls(count = 9)
    tried = []

    def fits(fitted):
        compacted = _compacted_calls(fitted)
        tried.append(compacted)
        if compacted == 3:
            raise TimeoutError("tokenize timed out")
        return compacted >= 2

    _, compacted = compact_newest_tool_arguments(messages, tokens_to_free = 10, fits = fits)
    assert tried == [1, 5, 3], "a failing tokenizer was asked again"
    assert compacted == 5


def test_no_recount_when_every_call_is_needed_anyway():
    messages = _three_completed_calls()
    _, compacted = compact_newest_tool_arguments(
        messages, tokens_to_free = 10**9, fits = lambda _fitted: pytest.fail("recounted")
    )
    assert compacted == 3


def test_protect_last_beyond_the_thread_compacts_nothing():
    messages = _three_completed_calls()
    assert compact_completed_tool_arguments(messages, protect_last = len(messages) + 3) == (
        messages,
        0,
    )


def test_nothing_to_compact_is_left_untouched():
    messages = _thread("tiny")
    fitted, compacted = compact_newest_tool_arguments(
        messages, tokens_to_free = 10, fits = lambda _fitted: pytest.fail("recounted")
    )
    assert (fitted, compacted) == (messages, 0)


def test_first_changed_message_reports_identity_changes_and_length_changes():
    messages = _three_completed_calls()
    assert first_changed_message(messages, list(messages)) is None
    assert first_changed_message(messages, messages[:-1]) == len(messages) - 1
    assert first_changed_message(messages, [dict(messages[0]), *messages[1:]]) == 0


@pytest.mark.parametrize("prompt", [0, 1000, 3000, 3700, 3800, 4096, 9000])
def test_turn_overflow_tokens_is_the_distance_to_servable(prompt):
    over = turn_overflow_tokens(4096, prompt)
    assert (over == 0) == turn_is_servable(4096, None, prompt)
    if over:
        assert turn_is_servable(4096, None, prompt - over)
        assert not turn_is_servable(4096, None, prompt - over + 1)


def test_a_short_estimate_bisects_up_to_the_fewest_newest_calls_that_fit():
    messages = _three_completed_calls()
    tried = []

    def fits(fitted):
        compacted = _compacted_calls(fitted)
        tried.append(compacted)
        return compacted >= 2

    fitted, compacted = compact_newest_tool_arguments(messages, tokens_to_free = 10, fits = fits)
    assert compacted == 2 and tried == [1, 2]
    assert first_changed_message(messages, fitted) == 3


@pytest.mark.parametrize(
    "phrase",
    [
        "nothing ran",
        "could not be read",
        "Nothing was written.",
        "raise ValueError('error')",
        "traceback",
    ],
)
def test_a_successful_edit_with_nearby_did_not_run_text_is_not_refused(phrase):
    from core.inference.tools import _edit_file_receipt

    old = "debug = False"
    new = "debug = True\n" + "# test case\n" * 100
    before = f'notice = "{phrase}"\n{old}\n'
    result = _edit_file_receipt(before, old, new, "demo.py", 1, before.index(old))

    messages = [
        {"role": "user", "content": "Edit the file"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _call(
                    "c1",
                    "edit_file",
                    path = "demo.py",
                    edits = [{"old_string": old, "new_string": new}],
                )
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "edit_file", "content": result},
    ]

    fitted, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 1
    replayed = json.loads(_replayed_arguments(fitted))
    assert "refused before it ran" not in json.dumps(fitted)
    assert "already written to demo.py" in replayed["edits"][0]["new_string"]
    assert len(replayed["edits"][0]["new_string"]) < len(new)


@pytest.mark.parametrize(
    "phrase",
    [
        "nothing ran",
        "could not be read",
        "Nothing was written.",
    ],
)
def test_turn_record_status_for_successful_edit_with_nearby_did_not_run_text(phrase):
    from core.inference import turn_record as tr
    from core.inference.tools import _edit_file_receipt

    old = "debug = False"
    new = "debug = True\n" + "# test case\n" * 100
    before = f'notice = "{phrase}"\n{old}\n'
    result = _edit_file_receipt(before, old, new, "demo.py", 1, before.index(old))

    call = _call(
        "c1",
        "edit_file",
        path = "demo.py",
        edits = [{"old_string": old, "new_string": new}],
    )
    exchange = tr._exchange(call, "", result)
    notes = tr._Notes([exchange], [], False)
    host, reply = notes.messages(notes.texts({}))

    assert tr._status(exchange).startswith("finished")
    assert "finished" in reply["content"]
    replayed = json.loads(host["tool_calls"][0]["function"]["arguments"])
    assert "already written to demo.py" in replayed["edits"][0]["new_string"]
    assert "refused before it ran" not in host["tool_calls"][0]["function"]["arguments"]


@pytest.mark.parametrize(
    "path, receipt",
    [
        ("./error_handler.py", "Edited ./error_handler.py (1 replacement)\n@@ -1 +1 @@\n-a\n+b"),
        ("./nothing ran.txt", "Edited ./nothing ran.txt (2 replacements)\n@@ -1 +1 @@\n-a\n+b"),
        (
            "demo.py",
            'Edited demo.py (1 replacement)\r\n@@ -1 +1 @@\r\n notice = "Nothing was written."\r\n-a\r\n+b',
        ),
        (
            "demo.py",
            "Created demo.py (2 lines)\n\ndemo.py has a syntax error now and will not run: line 2: invalid syntax\n"
            'Lines 1 to 2 of demo.py are now:\nnotice = "Nothing was written."\ndef broken(:\n',
        ),
    ],
)
def test_successful_edit_receipts_survive_marker_names_crlf_and_create_syntax_errors(path, receipt):
    body = "x" * 1200
    messages = [
        {"role": "user", "content": "Edit the file"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _call("c1", "edit_file", path = path, edits = [{"old_string": "a", "new_string": body}])
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "edit_file", "content": receipt},
    ]

    fitted, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 1
    replayed = json.loads(_replayed_arguments(fitted))
    assert f"already written to {path}" in replayed["edits"][0]["new_string"]


@pytest.mark.parametrize(
    "receipt",
    [
        "Edited demo.py (1 replacement)\n@@ -1 +1 @@\n-a\n+b\n\n... (truncated to 40 chars for the model; 500 chars total)",
        "Created demo.py (2 lines)\nThe other 1 edit(s) of this call were not made.",
    ],
)
def test_inconclusive_edit_receipts_stay_executed_but_neutral(receipt):
    body = "x" * 1200
    messages = [
        {"role": "user", "content": "Edit the file"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _call(
                    "c1",
                    "edit_file",
                    path = "demo.py",
                    edits = [{"old_string": "a", "new_string": body}],
                )
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "edit_file", "content": receipt},
    ]

    fitted, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 1
    replayed = json.loads(_replayed_arguments(fitted))
    assert "the call already ran" in replayed["edits"][0]["new_string"]
    assert "already written" not in replayed["edits"][0]["new_string"]


@pytest.mark.parametrize("length", [120, 1200])
def test_a_refused_edit_file_elides_both_old_and_new_as_refused(length):
    old_string = "a" * length
    new_string = "b" * length
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _call(
                    "c1",
                    "edit_file",
                    path = "demo.py",
                    edits = [{"old_string": old_string, "new_string": new_string}],
                )
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "edit_file",
            "content": "The user declined to run this tool call.",
        },
    ]

    fitted = compact_refused_tool_arguments(messages, "c1")

    replayed = json.dumps(fitted)
    assert old_string not in replayed
    assert new_string not in replayed
    assert "refused before it ran" in replayed
    assert replayed.count("refused before it ran") >= 2
    assert "the call already ran" not in replayed

    if length >= 1024:
        compacted_declined, count = compact_completed_tool_arguments(messages, declined = True)
        assert count == 1
        declined_json = json.dumps(compacted_declined)
        assert declined_json.count("refused before it ran") >= 2
        assert "the call already ran" not in declined_json


@pytest.mark.parametrize(
    "error",
    [
        "Error: edit 1's 'old_string' was not found in demo.py. "
        "It must match the file byte for byte, including indentation. Nothing was written.",
        "Error: failed after Edited demo.py (1 replacement). Nothing was written.",
        "Edited demo.py (0 replacements)\nNothing was written.",
    ],
)
def test_a_genuine_edit_failure_is_not_compacted(error):
    long_string = "x" * 8000
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _call(
                    "c1",
                    "edit_file",
                    path = "demo.py",
                    edits = [{"old_string": "missing", "new_string": long_string}],
                )
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "edit_file", "content": error},
    ]

    fitted, compacted = compact_completed_tool_arguments(messages)

    assert compacted == 0
    assert fitted is messages
    assert long_string in json.dumps(fitted)
