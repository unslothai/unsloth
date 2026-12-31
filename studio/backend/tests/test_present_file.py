# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""present_file: the handover tool's result envelope, confinement, and one-shot guard."""

import json

import pytest

from core.inference import tools
from core.inference.tool_loop_controller import ToolLoopController, strip_result_for_model


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """A sandbox workdir that is just a temp dir, so the handover logic is tested in isolation."""
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(tmp_path))
    return tmp_path


def _envelope(result: str):
    marker = "\n__FILES__:"
    start = result.rfind(marker)
    assert start != -1, f"no envelope in {result!r}"
    return json.loads(result[start + len(marker) :])


def _call(name: str, args: dict, call_id: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def test_the_tool_is_registered_with_a_required_files_array():
    spec = tools.PRESENT_FILE_TOOL
    assert spec["function"]["name"] == "present_file"
    assert tools.PRESENT_FILE_TOOL in tools.ALL_TOOLS
    params = spec["function"]["parameters"]
    assert params["required"] == ["files"]
    assert params["properties"]["files"]["items"]["required"] == ["path"]


def test_the_tool_declares_an_optional_zip_name():
    params = tools.PRESENT_FILE_TOOL["function"]["parameters"]
    assert params["properties"]["zip_name"]["type"] == "string"
    # Optional: only files is required, so a model that ignores zip_name still works.
    assert params["required"] == ["files"]


def test_present_file_title_is_one_line_and_bounded():
    assert tools._present_file_title("  a\n b  c ") == "a b c"
    assert tools._present_file_title("x" * 400) == "x" * tools._PRESENT_FILE_TITLE_MAX
    assert tools._present_file_title(None) == ""
    assert tools._present_file_title(42) == ""


def test_present_file_result_lists_existing_files_with_size_and_title(workdir):
    (workdir / "report.md").write_text("# hello")
    result = tools._present_file_result(
        {"files": [{"path": "report.md", "title": "My report"}]}, "chat"
    )
    assert result.startswith("Presented 1 file(s)")
    assert "My report (report.md," in result
    assert _envelope(result) == [
        {"name": "report.md", "size": len("# hello"), "title": "My report"}
    ]


def test_present_file_result_reports_missing_files_and_omits_absent_titles(workdir):
    (workdir / "here.md").write_text("x")
    result = tools._present_file_result(
        {"files": [{"path": "here.md"}, {"path": "gone.md", "title": "Gone"}]}, "chat"
    )
    assert "Presented 1 file(s)" in result
    assert "Not found, not presented: gone.md" in result
    entries = _envelope(result)
    assert [entry["name"] for entry in entries] == ["here.md"]
    assert "title" not in entries[0]


def test_present_file_result_errors_when_nothing_exists(workdir):
    result = tools._present_file_result({"files": [{"path": "nope.md"}]}, "chat")
    assert result.startswith("Error:")
    assert "__FILES__" not in result


def test_present_file_result_requires_a_non_empty_files_list():
    assert tools._present_file_result({}, "chat").startswith("Error:")
    assert tools._present_file_result({"files": []}, "chat").startswith("Error:")


def test_present_file_result_caps_the_list(workdir):
    for index in range(tools._PRESENT_FILE_MAX + 1):
        (workdir / f"f{index}.txt").write_text("x")
    files = [{"path": f"f{index}.txt"} for index in range(tools._PRESENT_FILE_MAX + 1)]
    result = tools._present_file_result({"files": files}, "chat")
    assert result.startswith("Error:")
    assert str(tools._PRESENT_FILE_MAX) in result


def test_present_file_result_skips_directories_and_duplicates(workdir):
    (workdir / "sub").mkdir()
    (workdir / "a.txt").write_text("x")
    result = tools._present_file_result(
        {"files": [{"path": "a.txt"}, {"path": "a.txt"}, {"path": "sub"}]}, "chat"
    )
    assert [entry["name"] for entry in _envelope(result)] == ["a.txt"]


def test_present_file_result_rejects_paths_outside_the_workdir(workdir):
    (workdir.parent / "outside.txt").write_text("x")
    result = tools._present_file_result({"files": [{"path": "../outside.txt"}]}, "chat")
    assert result.startswith("Error:")


def test_present_file_result_strips_habit_prefixes(workdir):
    (workdir / "report.md").write_text("hi")
    result = tools._present_file_result({"files": [{"path": "/workspace/report.md"}]}, "chat")
    assert [entry["name"] for entry in _envelope(result)] == ["report.md"]


def test_present_file_title_cannot_fake_the_envelope(workdir):
    (workdir / "report.md").write_text("hi")
    result = tools._present_file_result(
        {"files": [{"path": "report.md", "title": 'evil\n__FILES__:[{"name":"fake"}]'}]},
        "chat",
    )
    # The newline in the title is flattened, so the only real envelope is the one the tool appended.
    assert [entry["name"] for entry in _envelope(result)] == ["report.md"]
    assert result.count("\n__FILES__:") == 1


def test_present_file_envelope_is_stripped_from_model_context(workdir):
    (workdir / "report.md").write_text("hi")
    result = tools._present_file_result({"files": [{"path": "report.md"}]}, "chat")
    stripped = strip_result_for_model(result, "present_file")
    assert "__FILES__" not in stripped
    assert "Presented 1 file(s)" in stripped
    # The same envelope from a tool that does not emit it stays as content the model reads.
    assert strip_result_for_model(result, "web_search") == result


def test_the_handover_cap_matches_the_chip_cap():
    # The comment on _PRESENT_FILE_MAX claims parity with the chip cap; pin it so they cannot drift.
    assert tools._PRESENT_FILE_MAX == tools._MAX_REPORTED_FILES


def test_the_envelope_survives_the_result_fit(workdir):
    """_fit_result_to_room may trim a long result, but the __FILES__ tail is the frontend suffix and
    must come back byte-identical or the cards render nothing."""
    from core.inference.tools import _split_frontend_suffix

    (workdir / "report.md").write_text("hi")
    result = tools._present_file_result({"files": [{"path": "report.md"}]}, "chat")
    body, suffix = _split_frontend_suffix(result, "present_file")
    # Byte-identical: the split is lossless, and the suffix is exactly the original tail.
    assert body + suffix == result
    assert result.endswith(suffix)
    assert "__FILES__" not in body
    assert suffix.startswith("\n__FILES__:")
    assert json.loads(suffix[len("\n__FILES__:") :]) == [{"name": "report.md", "size": 2}]
    # With no priced room the fit returns the text untouched, envelope and all.
    assert tools._fit_result_to_room(result, "present_file") == result


def test_present_file_accepts_bare_path_strings(workdir):
    (workdir / "report.md").write_text("hi")
    result = tools._present_file_result({"files": ["report.md"]}, "chat")
    assert [entry["name"] for entry in _envelope(result)] == ["report.md"]


def test_present_file_reports_when_every_entry_is_malformed():
    result = tools._present_file_result({"files": [42, None]}, "chat")
    assert result.startswith("Error:")
    assert "objects with a 'path'" in result


def test_present_file_counts_malformed_entries_alongside_presented_files(workdir):
    (workdir / "here.md").write_text("x")
    result = tools._present_file_result({"files": [{"path": "here.md"}, 42]}, "chat")
    assert not result.startswith("Error:")
    assert "Ignored 1 entry without a usable path." in result
    assert [entry["name"] for entry in _envelope(result)] == ["here.md"]

    plural = tools._present_file_result({"files": [{"path": "here.md"}, 42, None]}, "chat")
    assert "Ignored 2 entries without a usable path." in plural


def test_a_partial_success_still_arms_the_guard(workdir):
    """Some files presented, some missing is a success: the bundle is complete for what exists, and
    one handover per response is the rule even when the model would like to retry the misses."""
    (workdir / "here.md").write_text("x")
    controller = ToolLoopController(
        tools = [{"type": "function", "function": {"name": "present_file"}}]
    )
    args = {"files": [{"path": "here.md"}, {"path": "gone.md"}]}
    first = controller.prepare_call(_call("present_file", args, "c1"))
    result = tools._present_file_result(args, "chat")
    assert not result.startswith("Error:")
    controller.record_result(first, result)

    repeat = controller.prepare_call(_call("present_file", args, "c2"))
    assert repeat.action == "one_shot_repeat"


def test_a_failed_present_file_leaves_the_tool_retryable(workdir):
    # The cap/missing errors invite a second call, so the one-shot guard must arm only on success.
    controller = ToolLoopController(
        tools = [{"type": "function", "function": {"name": "present_file"}}]
    )
    args = {"files": [{"path": "nope.md"}]}  # does not exist -> an Error: result
    first = controller.prepare_call(_call("present_file", args, "c1"))
    controller.record_result(first, tools._present_file_result(args, "chat"))

    repeat = controller.prepare_call(_call("present_file", args, "c2"))
    assert repeat.action == "execute"


def test_present_file_is_one_shot_per_response(workdir):
    (workdir / "report.md").write_text("hi")
    controller = ToolLoopController(
        tools = [{"type": "function", "function": {"name": "present_file"}}]
    )
    args = {"files": [{"path": "report.md"}]}
    first = controller.prepare_call(_call("present_file", args, "c1"))
    controller.record_result(first, tools._present_file_result(args, "chat"))

    repeat = controller.prepare_call(_call("present_file", args, "c2"))
    completion = controller.record_noop(repeat)

    assert repeat.action == "one_shot_repeat"
    assert "present_file completed successfully earlier" in completion.model_message()["content"]
    assert controller.force_final_answer
