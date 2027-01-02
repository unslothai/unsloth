# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import hashlib
import shutil
import os
import re

import pytest

from core.inference import tools
from core.inference.context_window import (
    _RESULT_NOTICE_RESERVE,
    estimate_messages_tokens_conservative,
    estimate_messages_tokens_dense,
    prompt_budget,
    tool_result_budget,
)


@pytest.fixture(autouse = True)
def _unknown_window(monkeypatch):
    monkeypatch.setattr(tools, "_loaded_context_tokens", lambda: None)
    ctx_token = tools._REQUEST_CONTEXT_TOKENS.set(tools._UNSET_CONTEXT_TOKENS)
    room_token = tools._REQUEST_RESULT_BUDGET.set(None)
    yield
    tools._REQUEST_CONTEXT_TOKENS.reset(ctx_token)
    tools._REQUEST_RESULT_BUDGET.reset(room_token)


def _window(monkeypatch, ctx):
    monkeypatch.setattr(tools, "_loaded_context_tokens", lambda: ctx)


def _spill_path(out: str) -> str:
    return out.split("saved to ")[1].split(" ")[0].rstrip(".,)")


@pytest.fixture(autouse = True)
def _records(tmp_path_factory, monkeypatch):
    """Keeps tests from writing into the real spill-record directory."""
    where = tmp_path_factory.mktemp("tool-output-records")
    monkeypatch.setattr(tools, "_spill_records_dir", lambda: str(where))


def _own(workdir) -> "os.PathLike":
    """_own_spill_root refuses unrecorded spill directories."""
    root = workdir / tools._SPILL_DIR
    assert tools._own_spill_root(str(root))
    return root


def _spills(directory) -> list:
    return list(directory.iterdir())


def _room(value):
    tools._REQUEST_RESULT_BUDGET.set(value)


def _dense(chars: int) -> str:
    line = "x" * 79
    out = "\n".join(line for _ in range(chars // 80 + 1))
    return out[:chars]


class TestTheBudgetFollowsTheRoom:
    def test_it_shrinks_as_the_conversation_grows(self):
        ctx, target = 4096, prompt_budget(4096, None)
        early = tool_result_budget(ctx, None, 200)
        middle = tool_result_budget(ctx, None, target // 2)
        late = tool_result_budget(ctx, None, target - 100)

        assert early > middle > late
        assert early <= target

    def test_a_full_thread_gets_nothing_rather_than_a_share(self):
        target = prompt_budget(4096, None)
        assert tool_result_budget(4096, None, target) == 0
        assert tool_result_budget(4096, None, target + 5_000) == 0

    def test_it_reserves_the_reply_room_rather_than_filling_the_window(self):
        room = tool_result_budget(4096, None, 0)
        assert room < prompt_budget(4096, None) <= 4096
        assert 4096 - room > 1_000


class TestTheCharacterCapHonoursIt:
    def test_a_nearly_full_thread_cannot_spend_the_window_share(self, monkeypatch):
        _window(monkeypatch, 4096)
        text = _dense(40_000)

        wide = tools._dense_char_limit(text, tools._MAX_OUTPUT_CHARS)
        _room(120)
        narrow = tools._dense_char_limit(text, tools._MAX_OUTPUT_CHARS)

        assert narrow < wide
        assert narrow < 2_000

    def test_the_floor_yields_when_the_room_is_smaller_than_it(self, monkeypatch):
        _window(monkeypatch, 4096)
        _room(30)

        limit = tools._dense_char_limit(_dense(40_000), tools._MAX_OUTPUT_CHARS)

        assert limit < tools._MIN_PAGE_CHARS

    def test_the_floor_yields_on_the_measured_leg_too(self, monkeypatch):
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        _room(100)

        limit = tools._dense_char_limit(_dense(40_000), tools._MAX_OUTPUT_CHARS)

        assert limit // _CHARS_PER_TOKEN <= 100, "the measured leg overshot the room"
        assert limit < tools._MIN_PAGE_CHARS

    def test_an_unpriced_call_behaves_exactly_as_before(self, monkeypatch):
        _window(monkeypatch, 4096)
        text = _dense(40_000)

        before = tools._dense_char_limit(text, tools._MAX_OUTPUT_CHARS)
        _room(None)
        after = tools._dense_char_limit(text, tools._MAX_OUTPUT_CHARS)

        assert after == before

    def test_an_unknown_window_with_no_room_keeps_the_caller_cap(self):
        assert tools._dense_char_limit(_dense(40_000), 9_000) == 9_000

    def test_a_known_room_holds_even_with_an_unknown_window(self, monkeypatch):
        monkeypatch.setattr(tools, "_loaded_token_counter", lambda ctx: None)
        _room(50)

        limit = tools._dense_char_limit(_dense(40_000), 9_000)

        assert 0 < limit <= 50 * 4 * tools._UNMEASURED_ROOM_MARGIN


class TestPagingTheRest:
    def test_failed_build_keeps_a_short_error_between_progress_and_cleanup(self):
        text = "Exit code 1:\n" + "building\n" * 500
        text += "error[E0425]: cannot find value total\n" + "cleaning\n" * 500 + "cleanup complete"
        out = tools._truncate(text, 768, failed_command = True)
        preview = out.split("\n\n... (truncated")[0]
        assert preview.startswith("Exit code 1:\nbuilding")
        assert "cannot find value total" in preview
        assert preview.endswith("cleanup complete") and len(preview) <= 768

    def test_failure_pages_from_the_first_hidden_line(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tools, "_posix_tools_available", lambda: True)
        text = "Exit code 1:\n" + "compiling\n" * 900 + "error: unknown field"
        out = tools._truncate(text, 512, workdir = str(tmp_path), failed_command = True)
        prefix = out.split("\n... [output omitted]")[0]
        first = len(prefix.splitlines()) + 1
        assert "unknown field" in out and f"sed -n '{first}," in out
        assert (tmp_path / _spill_path(out)).read_bytes() == text.encode()

    def test_a_long_result_shows_its_start_and_its_last_lines(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tools, "_posix_tools_available", lambda: True)
        text = (
            "\n".join(f"step {i}: loss {6 / (1 + i):.4f}" for i in range(900))
            + "\neval_loss = 0.42"
        )
        out = tools._truncate(text, 2048, workdir = str(tmp_path), show_end = True)
        preview = out.split("\n\n... (truncated")[0]
        start, end = preview.split("\n... [output omitted] ...\n")
        assert len(preview) <= 2048 and len(start) > 2 * len(end)
        assert text.startswith(start + "\n") and text.endswith("\n" + end)
        shown = len(start.splitlines())
        assert f"showing lines 1-{shown} of 901 and the end" in out
        resume = re.search(r"sed -n '(\d+),(\d+)p' ", out)
        assert int(resume[1]) == shown + 1 and int(resume[2]) > 2 * shown
        alone = tools._truncate(text, 2048, workdir = str(tmp_path))
        assert "[output omitted]" not in alone and "eval_loss" not in alone

    def test_the_end_is_left_out_where_it_does_not_fit(self, monkeypatch):
        _window(monkeypatch, 4096)
        _room(480)
        monkeypatch.setattr(tools, "_loaded_token_counter", lambda ctx: None)
        text = "building\n" * 900 + "漢" * 2000
        out = tools._truncate(text, 2048, show_end = True)
        assert out.startswith("building") and "漢" not in out
        assert tools._model_text_fits(out)

    def test_drain_omitted_output_does_not_show_end_or_fall_through(self):
        text = "Exit code 1:\n" + "\n".join(f"line {i}" for i in range(400)) + "\nerror: boom\n"
        for failed in (False, True):
            out = tools._truncate(
                text, 1024, failed_command = failed, show_end = True, omitted = (1000, 50)
            )
            assert "[output omitted]" not in out and "and the end" not in out

    def test_dense_failure_tail_cannot_overrun_the_room(self, monkeypatch):
        _window(monkeypatch, 4096)
        _room(480)
        monkeypatch.setattr(tools, "_loaded_token_counter", lambda ctx: None)
        text = "Exit code 2:\n" + "building\n" * 900 + "漢" * 2000
        out = tools._truncate(text, 2048, failed_command = True)
        assert out.startswith("Exit code 2:\nbuilding")
        assert tools._model_text_fits(out)

    def test_the_hint_names_a_range_that_resumes_where_the_head_stopped(self, tmp_path):
        text = "\n".join(f"line {i}" for i in range(1, 501))

        out = tools._truncate(text, 200, workdir = str(tmp_path))

        head = out.split("\n\n... (truncated")[0]
        shown = head.count("\n") + 1
        assert f"showing lines 1-{shown} of 500" in out
        assert f"sed -n '{shown + 1}," in out
        spill = _spill_path(out)
        full = (tmp_path / spill).read_text().splitlines()
        assert full[shown] == f"line {shown + 1}"

    def test_the_head_stops_on_a_line_boundary(self, tmp_path):
        text = "\n".join(f"line {i}" for i in range(1, 501))

        out = tools._truncate(text, 200, workdir = str(tmp_path))

        head = out.split("\n\n... (truncated")[0]
        assert not head.endswith("\n")
        assert head.splitlines()[-1] == f"line {head.count(chr(10)) + 1}"

    def test_one_enormous_line_is_still_cut_rather_than_dropped(self, tmp_path):
        out = tools._truncate("A" * 40_000, 500, workdir = str(tmp_path))

        head = out.split("\n\n... (truncated")[0]
        assert len(head) == 500

    def test_a_mid_line_cut_resumes_by_bytes_rather_than_by_line(self, tmp_path):
        out = tools._truncate("A" * 40_000, 500, workdir = str(tmp_path))

        assert "sed -n" not in out, "a line number cannot resume a mid-line cut"
        assert "tail -c +501" in out
        spill = _spill_path(out)
        assert (tmp_path / spill).read_text()[500:501] == "A"

    def test_a_boundary_cut_still_resumes_by_line(self, tmp_path):
        out = tools._truncate(
            "\n".join(f"line {i}" for i in range(1, 501)), 200, workdir = str(tmp_path)
        )

        assert "sed -n" in out
        assert "tail -c" not in out

    def test_a_multibyte_mid_line_cut_counts_bytes_not_characters(self, tmp_path):
        out = tools._truncate("你好" * 10_000, 300, workdir = str(tmp_path))

        head = out.split("\n\n... (truncated")[0]
        offset = int(out.split("tail -c +")[1].split(" ")[0]) - 1
        assert offset == len(head.encode("utf-8"))
        assert offset > len(head), "bytes, not characters, for multibyte text"

    def test_the_full_output_is_recoverable_from_the_spill(self, tmp_path):
        text = "\n".join(f"line {i}" for i in range(1, 2_001))

        out = tools._truncate(text, 300, workdir = str(tmp_path))

        spill = _spill_path(out)
        assert (tmp_path / spill).read_text() == text

    def test_the_spill_is_hidden_from_the_created_files_card(self, tmp_path):
        before = tools._snapshot_workdir_files(str(tmp_path))
        tools._truncate("\n".join(str(i) for i in range(5_000)), 200, workdir = str(tmp_path))
        after = tools._snapshot_workdir_files(str(tmp_path))

        assert after == before

    def test_a_cmd_only_windows_host_gets_no_command_it_cannot_run(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tools.sys, "platform", "win32")
        monkeypatch.setattr(tools, "_windows_bash", lambda: None)

        out = tools._truncate(
            "\n".join(f"line {i}" for i in range(1, 501)), 200, workdir = str(tmp_path)
        )

        assert "saved to" in out, "the spill is still worth naming"
        assert "continue with" not in out
        for tool in ("sed -n", "tail -c", "head -c"):
            assert tool not in out

    def test_a_windows_host_with_bash_still_gets_the_command(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tools.sys, "platform", "win32")
        monkeypatch.setattr(tools, "_windows_bash", lambda: r"C:\Program Files\Git\bin\bash.exe")

        out = tools._truncate(
            "\n".join(f"line {i}" for i in range(1, 501)), 200, workdir = str(tmp_path)
        )

        assert "continue with" in out
        assert "sed -n" in out

    def test_the_spill_is_written_without_newline_translation(self, tmp_path, monkeypatch):
        """On Windows, newline translation would shift the byte offsets in the hint."""
        seen = {}
        real_fdopen = os.fdopen

        def _recording_fdopen(
            fd,
            mode = "r",
            *args,
            **kwargs,
        ):
            # The spill is opened by descriptor (O_NOFOLLOW), hence patching fdopen.
            if "w" in mode:
                seen.update(kwargs)
            return real_fdopen(fd, mode, *args, **kwargs)

        monkeypatch.setattr(os, "fdopen", _recording_fdopen)
        text = "\n".join(f"line {i}" for i in range(1, 200))
        out = tools._truncate(text, 120, workdir = str(tmp_path))

        assert seen.get("newline") == "", f"spill opened with newline={seen.get('newline')!r}"
        assert (tmp_path / _spill_path(out)).read_bytes() == text.encode("utf-8")

    def test_no_workdir_falls_back_to_the_plain_notice(self):
        out = tools._truncate("\n".join(str(i) for i in range(5_000)), 200)

        assert "truncated to" in out
        assert "sed -n" not in out
        assert "saved to" not in out

    def test_spills_do_not_accumulate_without_bound(self, tmp_path):
        # Identical output shares one content-addressed file and would never exercise the prune.
        for n in range(tools._SPILL_KEEP + 6):
            tools._truncate(
                f"run {n}\n" + "\n".join(str(i) for i in range(5_000)), 200, workdir = str(tmp_path)
            )

        assert len(_spills(tmp_path / tools._SPILL_DIR)) <= tools._SPILL_KEEP

    def test_the_same_output_twice_reuses_one_spill(self, tmp_path):
        text = "\n".join(f"line {i}" for i in range(1, 2_000))

        first = tools._truncate(text, 200, workdir = str(tmp_path))
        second = tools._truncate(text, 200, workdir = str(tmp_path))

        assert first == second
        assert len(_spills(tmp_path / tools._SPILL_DIR)) == 1


# Code tools print nearer 3 chars per token.
_CHARS_PER_TOKEN = 3


def _tokenizer(monkeypatch):
    monkeypatch.setattr(
        tools,
        "_loaded_token_counter",
        lambda ctx: (lambda chunk, token_budget = 0.0: len(chunk) // _CHARS_PER_TOKEN),
    )


def _cat_game_html(monkeypatch, page, *, price_the_room):
    ctx = 4096
    spent = 300
    for _ in range(3):
        _room(tool_result_budget(ctx, None, spent) if price_the_room else None)
        limit = tools._dense_char_limit(page, tools._tool_result_char_budget())
        served = tools._truncate(page, limit, workdir = None)
        spent += len(served) // _CHARS_PER_TOKEN + 40
    return spent


class TestTheReportedScenario:
    def test_repeated_prints_of_one_file_stay_inside_the_window(self, monkeypatch):
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        target = prompt_budget(4096, None)

        spent = _cat_game_html(monkeypatch, _dense(40_000), price_the_room = True)

        assert spent < target, (
            f"three printed results spent {spent} tokens of a {target}-token budget; "
            "the thread can no longer be served and the fit cannot evict the newest turn"
        )

    def test_the_same_loop_overflows_when_the_room_is_ignored(self, monkeypatch):
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        target = prompt_budget(4096, None)

        spent = _cat_game_html(monkeypatch, _dense(40_000), price_the_room = False)

        assert spent > target

    def test_without_a_tokenizer_the_margin_still_keeps_it_inside(self, monkeypatch):
        _window(monkeypatch, 4096)  # deliberately NO _tokenizer()
        target = prompt_budget(4096, None)

        spent = _cat_game_html(monkeypatch, _dense(40_000), price_the_room = True)

        assert spent < target


def _within_room(out: str, room: int) -> None:
    body = out.split("\n\n... (")[0]
    assert len(body) // _CHARS_PER_TOKEN <= room, "the body alone overruns the room"
    assert len(out) // _CHARS_PER_TOKEN <= room, "the notice is not inside the room"


class TestEveryToolIsHeldToTheRoom:
    """Only python and terminal cap themselves; MCP is unbounded."""

    def test_a_web_search_result_is_capped_by_the_room(self, monkeypatch):
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        monkeypatch.setattr(tools, "_web_search", lambda *a, **k: _dense(40_000))
        out = tools.execute_tool("web_search", {"query": "flappy bird"}, result_budget_tokens = 120)

        assert len(out) < 40_000
        _within_room(out, 120)

    def test_an_mcp_response_is_capped_by_the_room(self, monkeypatch):
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        monkeypatch.setattr(
            tools.mcp_servers_db,
            "get_server",
            lambda _id: {"id": "srv", "url": "https://example.invalid/mcp", "is_enabled": True},
        )
        monkeypatch.setattr(tools, "parse_server_headers", lambda _s: {})
        monkeypatch.setattr(tools, "is_stdio", lambda _u: False)
        monkeypatch.setattr(tools, "call_tool_sync", lambda **k: _dense(40_000))
        out = tools.execute_tool(
            f"{tools.MCP_TOOL_PREFIX}srv__read_file", {}, result_budget_tokens = 120
        )

        assert len(out) < 40_000
        _within_room(out, 120)

    def test_an_edit_receipt_is_capped_by_the_room(self, monkeypatch):
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        monkeypatch.setattr(tools, "_edit_file", lambda *a, **k: _dense(8_000))
        out = tools.execute_tool(
            "edit_file", {"path": "game.html"}, session_id = None, result_budget_tokens = 120
        )

        assert len(out) < 8_000
        _within_room(out, 120)

    def test_an_unpriced_thread_keeps_todays_result_exactly(self, monkeypatch):
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        page = _dense(40_000)
        monkeypatch.setattr(tools, "_web_search", lambda *a, **k: page)
        assert (
            tools.execute_tool("web_search", {"query": "flappy bird"}, result_budget_tokens = None)
            == page
        )

    def test_a_short_result_survives_a_thread_with_no_room(self, monkeypatch):
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        monkeypatch.setattr(tools, "_web_search", lambda *a, **k: "done")
        assert tools.execute_tool("web_search", {"query": "x"}, result_budget_tokens = 0) == "done"


class TestPruningOnlyTouchesStudioSpills:
    def test_files_studio_did_not_write_are_left_alone(self, tmp_path):
        """The sandbox may be a user's directory, so never prune by extension."""
        target = _own(tmp_path)
        mine = [target / f"{i:012x}.txt" for i in range(tools._SPILL_KEEP + 5)]
        for path in mine:
            path.write_text("spill")
        tools._write_spill_manifest(
            str(target),
            {p.name: (tools._spill_stamp(str(p)), tools._file_digest(str(p))) for p in mine},
        )
        theirs = [target / "notes.txt", target / "receipts-2026.txt"]
        for path in theirs:
            path.write_text("keep me")

        tools._prune_spills(str(target))

        assert all(path.exists() for path in theirs)
        assert len([p for p in target.iterdir() if p.name.endswith(".txt")]) == (
            tools._SPILL_KEEP + len(theirs)
        )

    def test_a_spill_named_file_this_did_not_write_is_not_pruned(self, tmp_path):
        target = _own(tmp_path)
        theirs = target / "abcdef123456.txt"
        theirs.write_text("mine")
        for n in range(tools._SPILL_KEEP + 5):
            tools._truncate(f"run {n}\n" + _dense(3_000), 200, workdir = str(tmp_path))

        assert theirs.read_text() == "mine"

    def test_and_the_cleanup_reads_it_the_same_way(self, tmp_path):
        target = _own(tmp_path)
        (target / "abcdef123456.txt").write_text("mine")

        assert not tools._holds_no_user_files(str(tmp_path))

    def test_an_unowned_directory_is_not_pruned_at_all(self, tmp_path):
        target = tmp_path / tools._SPILL_DIR
        target.mkdir()
        theirs = [target / f"{i:012x}.txt" for i in range(tools._SPILL_KEEP + 5)]
        for path in theirs:
            path.write_text("mine")

        tools._prune_spills(str(target))

        assert all(path.exists() for path in theirs)

    def test_an_unowned_directory_is_never_written_to(self, tmp_path):
        (tmp_path / tools._SPILL_DIR).mkdir()
        (tmp_path / tools._SPILL_DIR / "notes.txt").write_text("mine")

        out = tools._truncate("\n".join(str(i) for i in range(5_000)), 200, workdir = str(tmp_path))

        assert "saved to" not in out
        assert [p.name for p in (tmp_path / tools._SPILL_DIR).iterdir()] == ["notes.txt"]

    def test_a_file_named_like_a_spill_in_an_unowned_directory_is_user_content(self, tmp_path):
        target = tmp_path / tools._SPILL_DIR
        target.mkdir()
        (target / "abcdef123456.txt").write_text("mine")

        assert not tools._holds_no_user_files(str(tmp_path))


class TestTheFrontendEnvelopeSurvivesTheCap:
    @staticmethod
    def _envelope(pixels: int) -> str:
        return '\n__MCP_IMAGES__:[{"data": "%s", "mimeType": "image/png"}]' % ("A" * pixels)

    def _mcp(self, monkeypatch, result):
        monkeypatch.setattr(
            tools.mcp_servers_db,
            "get_server",
            lambda _id: {"id": "srv", "url": "https://example.invalid/mcp", "is_enabled": True},
        )
        monkeypatch.setattr(tools, "parse_server_headers", lambda _s: {})
        monkeypatch.setattr(tools, "is_stdio", lambda _u: False)
        monkeypatch.setattr(tools, "call_tool_sync", lambda **k: result)
        return tools.execute_tool(
            f"{tools.MCP_TOOL_PREFIX}srv__screenshot", {}, result_budget_tokens = 120
        )

    def test_an_image_envelope_comes_back_whole(self, monkeypatch):
        from core.inference.tool_loop_controller import strip_result_for_model

        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        envelope = self._envelope(60_000)

        out = self._mcp(monkeypatch, _dense(40_000) + envelope)

        assert out.endswith(envelope), "the image envelope was cut"
        _within_room(strip_result_for_model(out, "mcp"), 120)

    def test_the_envelope_is_not_charged_to_the_room(self, monkeypatch):
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        page = _dense(40_000)

        small = self._mcp(monkeypatch, page + self._envelope(100))
        large = self._mcp(monkeypatch, page + self._envelope(500_000))

        assert small.split("\n__MCP_IMAGES__")[0] == large.split("\n__MCP_IMAGES__")[0]

    def test_text_that_merely_mentions_the_marker_is_still_capped(self, monkeypatch):
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)

        out = self._mcp(monkeypatch, _dense(40_000) + "\n__MCP_IMAGES__: see the docs")

        _within_room(out, 120)


class TestTheSpillStaysInsideTheSandbox:
    def test_a_symlinked_spill_directory_is_refused(self, tmp_path):
        workdir = tmp_path / "sandbox"
        workdir.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (workdir / tools._SPILL_DIR).symlink_to(outside, target_is_directory = True)

        out = tools._truncate("\n".join(str(i) for i in range(5_000)), 200, workdir = str(workdir))

        assert list(outside.iterdir()) == [], "the spill was written outside the sandbox"
        assert "truncated to" in out
        assert "saved to" not in out

    def test_a_symlinked_spill_file_is_refused(self, tmp_path):
        workdir = tmp_path / "sandbox"
        workdir.mkdir()
        victim = tmp_path / "victim.txt"
        victim.write_text("do not overwrite me")
        text = "\n".join(str(i) for i in range(5_000))
        target = _own(workdir)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        (target / f"{digest}.txt").symlink_to(victim)

        out = tools._truncate(text, 200, workdir = str(workdir))

        assert victim.read_text() == "do not overwrite me"
        assert "saved to" not in out
        assert (target / f"{digest}.txt").is_symlink()

    @pytest.mark.skipif(
        os.utime not in os.supports_follow_symlinks,
        reason = "cannot date a symlink itself here (Windows), so it cannot be made the oldest",
    )
    def test_pruning_does_not_follow_symlinks_either(self, tmp_path):
        target = _own(tmp_path)
        victim = tmp_path / "victim.txt"
        victim.write_text("keep me")
        for i in range(tools._SPILL_KEEP + 5):
            (target / f"{i:012x}.txt").write_text("spill")
        # Oldest by mtime, so a prune that follows links would unlink it first.
        (target / ("f" * 12 + ".txt")).symlink_to(victim)
        os.utime(target / ("f" * 12 + ".txt"), (0, 0), follow_symlinks = False)

        tools._prune_spills(str(target))

        assert (target / ("f" * 12 + ".txt")).is_symlink()
        assert victim.read_text() == "keep me"


class TestSpillsAreBoundedInBytes:
    def test_one_enormous_result_is_capped_on_disk(self, tmp_path, monkeypatch):
        """Pipe output escapes the file-size limit, hence a byte cap on spills."""
        monkeypatch.setattr(tools, "_SPILL_MAX_BYTES", 4_096)
        text = _dense(50_000)

        out = tools._truncate(text, 200, workdir = str(tmp_path))

        spill = tmp_path / _spill_path(out)
        assert spill.stat().st_size <= 4_096
        assert "Full output saved to" not in out
        assert "first 4096 bytes" in out

    def test_the_directory_is_bounded_in_bytes_not_just_in_files(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tools, "_SPILL_MAX_TOTAL_BYTES", 20_000)
        for n in range(10):
            tools._truncate(f"run {n}\n" + _dense(9_000), 200, workdir = str(tmp_path))

        spills = list((tmp_path / tools._SPILL_DIR).iterdir())
        assert sum(p.stat().st_size for p in spills) <= 20_000
        assert spills, "the newest spill has to survive; it is the one just named"

    def test_the_spill_just_named_is_never_pruned(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tools, "_SPILL_MAX_TOTAL_BYTES", 100)

        out = tools._truncate(_dense(50_000), 200, workdir = str(tmp_path))

        assert (tmp_path / _spill_path(out)).exists()

    def test_a_result_served_whole_leaves_no_spill_behind(self, tmp_path):
        assert tools._truncate("done", 0, workdir = str(tmp_path)) == "done"

        assert not (tmp_path / tools._SPILL_DIR).exists()


class TestTheHintCountsTheLinesItShowed:
    def test_a_head_ending_in_a_newline_does_not_claim_an_extra_line(self, tmp_path):
        text = "\n" + "\n".join(f"line {i}" for i in range(2, 400))

        out = tools._truncate(text, 1, workdir = str(tmp_path))

        assert "showing lines 1-1 of" in out
        assert "sed -n '2," in out


class TestTheSpillCannotBeAimedElsewhere:
    def test_a_hard_link_at_the_spill_path_is_not_written_through(self, tmp_path):
        workdir = tmp_path / "sandbox"
        workdir.mkdir()
        victim = tmp_path / "victim.txt"
        victim.write_text("do not overwrite me")
        text = "\n".join(str(i) for i in range(5_000))
        target = _own(workdir)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        os.link(victim, target / f"{digest}.txt")

        out = tools._truncate(text, 200, workdir = str(workdir))

        assert victim.read_text() == "do not overwrite me"
        assert "saved to" not in out
        assert (target / f"{digest}.txt").read_text() == "do not overwrite me"

    def test_no_temporary_file_is_left_behind(self, tmp_path):
        tools._truncate("\n".join(str(i) for i in range(5_000)), 200, workdir = str(tmp_path))

        names = [p.name for p in _spills(tmp_path / tools._SPILL_DIR)]
        assert all(tools._SPILL_NAME_RE.fullmatch(n) for n in names), names


class TestAZeroCapStaysZero:
    def test_real_tokenizer_framing_does_not_buy_a_character(self, monkeypatch):
        _window(monkeypatch, 4096)
        # Nonzero for an empty probe, as a chat template is.
        monkeypatch.setattr(
            tools, "_loaded_token_counter", lambda ctx: (lambda chunk: 4 + len(chunk) // 3)
        )
        _room(0)
        text = _dense(40_000)

        assert tools._dense_char_limit(text, tools._MAX_OUTPUT_CHARS) == 0
        out = tools._truncate(text, tools._tool_result_char_budget())
        assert out.startswith("(output omitted:")
        assert "truncated to" not in out


class TestOneChatsOutputStaysItsOwn:
    @staticmethod
    def _spill_args(
        monkeypatch,
        tmp_path,
        session_id,
        thread_id = None,
    ):
        seen = {}
        monkeypatch.setattr(tools, "_get_workdir", lambda _sid: str(tmp_path))
        real = tools._truncate

        def _recording(
            text,
            limit = None,
            workdir = None,
            **kwargs,
        ):
            seen.update(kwargs, workdir = workdir)
            return real(text, limit if limit is not None else 200)

        monkeypatch.setattr(tools, "_truncate", _recording)
        # Builtin printf, no command substitution: the sandbox caps processes.
        tools._bash_exec("printf 'x%.0s' {1..5000}", None, 30, session_id, thread_id = thread_id)
        return seen

    def test_a_call_without_a_session_does_not_spill(self, monkeypatch, tmp_path):
        assert self._spill_args(monkeypatch, tmp_path, None)["workdir"] is None

    def test_a_project_chat_without_a_thread_does_not_spill(self, monkeypatch, tmp_path):
        session = tools.project_session_id("proj-1")

        assert self._spill_args(monkeypatch, tmp_path, session)["scope"] is None

    def test_a_project_chat_retains_nothing_even_with_a_thread(self, monkeypatch, tmp_path):
        """A sub-directory is not access control: sibling project chats share the sandbox."""
        session = tools.project_session_id("proj-1")

        assert self._spill_args(monkeypatch, tmp_path, session, "chat-a")["scope"] is None
        assert self._spill_args(monkeypatch, tmp_path, session, "chat-b")["scope"] is None

    def test_a_private_session_still_spills(self, monkeypatch, tmp_path):
        seen = self._spill_args(monkeypatch, tmp_path, "chat-1")

        assert seen["workdir"] == str(tmp_path)
        assert seen["scope"] == ""

    def test_a_scope_puts_the_spill_in_its_own_directory(self, tmp_path):
        text = "\n".join(str(i) for i in range(5_000))

        out = tools._truncate(text, 200, workdir = str(tmp_path), scope = "abc123abc123")

        assert _spill_path(out).startswith(f"{tools._SPILL_DIR}/abc123abc123/")
        assert (tmp_path / _spill_path(out)).read_text().startswith("0\n1\n")

    def test_a_scope_of_none_retains_nothing(self, tmp_path):
        out = tools._truncate(
            "\n".join(str(i) for i in range(5_000)), 200, workdir = str(tmp_path), scope = None
        )

        assert "saved to" not in out
        assert not (tmp_path / tools._SPILL_DIR).exists()


class TestTheRetryHintIsInsideTheCap:
    _HINT = " " + "x" * 400

    def test_the_hint_is_charged_to_the_limit(self):
        text = "\n".join(str(i) for i in range(5_000))

        capped = tools._truncate(text, 4_000, hint = self._HINT)
        plain = tools._truncate(text, 4_000)

        assert capped.endswith(self._HINT)
        body = capped.split("\n\n... (")[0]
        assert len(body) + len(self._HINT) <= len(plain.split("\n\n... (")[0])

    def test_a_hint_too_large_for_the_room_is_dropped(self):
        text = "\n".join(str(i) for i in range(5_000))

        capped = tools._truncate(text, 900, hint = self._HINT)

        assert self._HINT not in capped

    def test_a_dense_hint_costs_more_than_its_length(self, monkeypatch):
        _window(monkeypatch, 4096)
        monkeypatch.setattr(
            tools,
            "_loaded_token_counter",
            lambda ctx: (
                lambda chunk, token_budget = 0.0: sum(1.0 if c == "/" else 0.25 for c in chunk)
            ),
        )
        _room(400)
        text = _dense(40_000)
        hint = "/" * 100

        without = tools._truncate(text, tools._MAX_OUTPUT_CHARS).split("\n\n... (")[0]
        with_hint = tools._truncate(text, tools._MAX_OUTPUT_CHARS, hint = hint)

        assert with_hint.endswith(hint)
        body = with_hint.split("\n\n... (")[0]
        # The 100-token hint costs ~400 chars of body; 3x is past any line-rounding.
        assert len(without) - len(body) >= 3 * len(
            hint
        ), "the body gave up about the hint's length, so the hint was charged as prose"

    def test_a_result_that_fits_still_carries_it(self):
        assert tools._truncate("ok", 1_000, hint = self._HINT) == "ok" + self._HINT


class TestTheSafetensorsLoopPricesItToo:
    @staticmethod
    def _run(
        context_length,
        messages = None,
        calls = 1,
    ):
        import threading

        from core.inference.safetensors_agentic import run_safetensors_tool_loop

        def _model(messages):
            state["turns"] += 1
            if state["turns"] > 1:
                yield "done"
                return
            call = "".join(
                '<tool_call>{"name":"terminal","arguments":{"command":"cat game%d.html"}}'
                "</tool_call>" % n
                for n in range(calls)
            )
            for n in range(1, len(call) + 1):
                yield call[:n]

        state = {"turns": 0}
        seen = []
        list(
            run_safetensors_tool_loop(
                single_turn = _model,
                messages = list(messages or [{"role": "user", "content": "print game.html"}]),
                tools = [{"type": "function", "function": {"name": "terminal"}}],
                execute_tool = lambda name, args, **kwargs: seen.append(kwargs) or "x" * 40_000,
                cancel_event = threading.Event(),
                max_tool_iterations = 2,
                thread_id = "t-sf",
                context_length = context_length,
                max_tokens = 512,
            )
        )
        return seen[0]

    def test_it_prices_the_room_for_the_tool(self):
        """Without it execute_tool defaults to None, which disables every cap."""
        room = self._run(4096).get("result_budget_tokens")

        assert isinstance(room, int)
        assert 0 < room < prompt_budget(4096, 512)

    def test_it_passes_the_window_as_well_as_the_room(self):
        assert self._run(4096).get("context_tokens") == 4096

    def test_a_result_already_in_the_thread_is_priced_densely(self):
        body = "abcd " * 800
        as_result = self._run(
            4096,
            messages = [
                {"role": "user", "content": "print it"},
                {"role": "tool", "content": body},
            ],
        )["result_budget_tokens"]
        as_prose = self._run(
            4096,
            messages = [
                {"role": "user", "content": "print it"},
                {"role": "user", "content": body},
            ],
        )["result_budget_tokens"]

        assert as_result < as_prose

    def test_a_parallel_batch_splits_the_room(self):
        alone = self._run(4096)["result_budget_tokens"]
        first_of_three = self._run(4096, calls = 3)["result_budget_tokens"]

        assert first_of_three <= alone // 3

    def test_an_unknown_window_prices_nothing(self):
        assert self._run(None).get("result_budget_tokens") is None


class TestAProjectIsBoundedAsOneWorkspace:
    def test_the_byte_budget_spans_every_scope(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tools, "_SPILL_MAX_TOTAL_BYTES", 30_000)
        for chat in range(6):
            tools._truncate(
                f"chat {chat}\n" + _dense(9_000), 200, workdir = str(tmp_path), scope = f"{chat:012x}"
            )

        root = tmp_path / tools._SPILL_DIR
        spilled = [p for p in root.rglob("*.txt")]
        assert sum(p.stat().st_size for p in spilled) <= 30_000
        assert spilled, "the newest spill has to survive; it is the one just named"

    def test_an_emptied_scope_leaves_no_directory_behind(self, tmp_path, monkeypatch):
        """An empty directory left behind makes cleanup treat the scope as holding something."""
        monkeypatch.setattr(tools, "_SPILL_MAX_TOTAL_BYTES", 12_000)
        for chat in range(4):
            tools._truncate(
                f"chat {chat}\n" + _dense(9_000), 200, workdir = str(tmp_path), scope = f"{chat:012x}"
            )

        root = tmp_path / tools._SPILL_DIR
        scopes = [p for p in root.iterdir() if p.is_dir()]
        assert len(scopes) < 4
        assert all(any(scope.iterdir()) for scope in scopes)


class TestDeletingAChatIsNotBlockedByItsSpills:
    def test_a_sandbox_holding_only_spills_is_still_removable(self, tmp_path):
        tools._truncate(
            "\n".join(str(i) for i in range(5_000)),
            200,
            workdir = str(tmp_path),
            scope = "abc123abc123",
        )

        assert tools._holds_no_user_files(str(tmp_path))

    def test_a_real_file_beside_them_still_counts(self):
        import tempfile
        with tempfile.TemporaryDirectory() as workdir:
            tools._truncate(
                "\n".join(str(i) for i in range(5_000)), 200, workdir = workdir, scope = "abc123abc123"
            )
            open(os.path.join(workdir, "game.html"), "w").close()

            assert not tools._holds_no_user_files(workdir)

    def test_a_user_file_inside_the_spill_directory_still_counts(self, tmp_path):
        """Skipping the whole spill tree would let chat deletion delete a user's own file."""
        tools._truncate(
            "\n".join(str(i) for i in range(5_000)),
            200,
            workdir = str(tmp_path),
            scope = "abc123abc123",
        )
        (tmp_path / tools._SPILL_DIR / "notes.txt").write_text("mine")

        assert not tools._holds_no_user_files(str(tmp_path))

    def test_a_file_named_like_a_spill_but_placed_elsewhere_counts(self, tmp_path):
        (tmp_path / "abcdef123456.txt").write_text("mine")

        assert not tools._holds_no_user_files(str(tmp_path))


class TestTheNativePathIsBoundedWithoutATokenizer:
    def test_an_unmeasurable_room_is_halved(self, monkeypatch):
        _window(monkeypatch, 4096)
        monkeypatch.setattr(tools, "_loaded_token_counter", lambda ctx: None)
        _room(400)
        text = _dense(40_000)

        assert tools._dense_char_limit(text, tools._MAX_OUTPUT_CHARS) == pytest.approx(
            400 * 4 * tools._UNMEASURED_ROOM_MARGIN, rel = 0.02
        )

    def test_a_measurable_room_is_not(self, monkeypatch):
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        _room(400)
        text = _dense(40_000)

        limit = tools._dense_char_limit(text, tools._MAX_OUTPUT_CHARS)
        assert limit > 400 * 4 * tools._UNMEASURED_ROOM_MARGIN
        assert limit // _CHARS_PER_TOKEN <= 400


class TestOwnershipIsNotKeptWhereToolCodeCanWriteIt:
    def test_nothing_about_ownership_is_written_into_the_sandbox(self, tmp_path):
        out = tools._truncate("\n".join(str(i) for i in range(5_000)), 200, workdir = str(tmp_path))

        names = [p.name for p in (tmp_path / tools._SPILL_DIR).iterdir()]
        assert names == [os.path.basename(_spill_path(out))]

    def test_a_directory_that_came_with_the_sandbox_is_never_adopted(self, tmp_path):
        (tmp_path / tools._SPILL_DIR).mkdir()
        (tmp_path / tools._SPILL_DIR / "notes.txt").write_text("mine")

        out = tools._truncate("\n".join(str(i) for i in range(5_000)), 200, workdir = str(tmp_path))

        assert "saved to" not in out
        assert not tools._holds_no_user_files(str(tmp_path))

    def test_a_replaced_directory_loses_the_record(self, tmp_path):
        """Tool code can recreate the spill directory, so a path-only record would prune its files."""
        spilled = tools._truncate(
            "\n".join(str(i) for i in range(5_000)), 200, workdir = str(tmp_path)
        )
        name = os.path.basename(_spill_path(spilled))
        root = tmp_path / tools._SPILL_DIR
        shutil.rmtree(root)
        root.mkdir()
        theirs = root / name
        theirs.write_text("mine")
        for n in range(tools._SPILL_KEEP + 5):
            tools._truncate(f"run {n}\n" + _dense(3_000), 200, workdir = str(tmp_path))

        assert theirs.read_text() == "mine"
        assert not tools._is_spill_artifact(str(tmp_path), str(root), name)

    def test_a_spill_written_over_stops_being_ours(self, tmp_path):
        spilled = tools._truncate(
            "\n".join(str(i) for i in range(5_000)), 200, workdir = str(tmp_path)
        )
        theirs = tmp_path / _spill_path(spilled)
        theirs.write_text("the user's own data")

        for n in range(tools._SPILL_KEEP + 5):
            tools._truncate(f"run {n}\n" + _dense(3_000), 200, workdir = str(tmp_path))

        assert theirs.read_text() == "the user's own data"
        assert not tools._holds_no_user_files(str(tmp_path))

    def test_an_untouched_spill_is_still_ours(self, tmp_path):
        spilled = tools._truncate(
            "\n".join(str(i) for i in range(5_000)), 200, workdir = str(tmp_path)
        )
        (tmp_path / _spill_path(spilled)).read_text()

        assert tools._holds_no_user_files(str(tmp_path))


class TestConcurrentSpillsKeepTheirRecords:
    def test_a_spill_recorded_during_a_prune_is_not_dropped(self, tmp_path):
        import threading

        workdir = str(tmp_path)
        started = threading.Barrier(8)
        results = []

        def _spill(n):
            started.wait()
            results.append(
                tools._truncate(
                    f"chat {n}\n" + _dense(3_000), 200, workdir = workdir, scope = f"{n:012x}"
                )
            )

        threads = [threading.Thread(target = _spill, args = (n,)) for n in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        root = tmp_path / tools._SPILL_DIR
        recorded = set(tools._spill_manifest(str(root)))
        # The manifest keys are "/"-joined on every OS.
        on_disk = {
            p.relative_to(root).as_posix() for p in root.rglob("*.txt") if p.name != "victim.txt"
        }
        assert on_disk, results[:1]
        assert on_disk <= recorded, "a spill on disk that the manifest does not record"

    def test_a_spill_restored_to_its_old_mtime_is_still_not_ours(self, tmp_path):
        """mtime is forgeable via os.utime; ctime cannot be set from userspace."""
        spilled = tools._truncate(
            "\n".join(str(i) for i in range(5_000)), 200, workdir = str(tmp_path)
        )
        theirs = tmp_path / _spill_path(spilled)
        was = theirs.stat()
        theirs.write_bytes(b"m" * was.st_size)
        os.utime(theirs, ns = (was.st_atime_ns, was.st_mtime_ns))

        assert theirs.stat().st_size == was.st_size
        assert theirs.stat().st_mtime_ns == was.st_mtime_ns
        assert not tools._holds_no_user_files(str(tmp_path))

    @pytest.mark.skipif(
        not tools._DIR_FD_WRITES, reason = "no dir_fd support; the path-based write stands"
    )
    def test_the_spill_write_never_follows_a_swapped_directory(self, tmp_path):
        """By-name writes can follow a symlink swapped in after the directory check."""
        outside = tmp_path / "outside"
        outside.mkdir()
        swapped = tmp_path / "scope"
        swapped.symlink_to(outside, target_is_directory = True)

        assert tools._write_spill_file(str(swapped), "abcdef123456.txt", "x" * 100) is None
        assert list(outside.iterdir()) == [], "the spill was written outside the sandbox"

    def test_the_writer_still_works_on_a_real_directory(self, tmp_path):
        assert tools._write_spill_file(str(tmp_path), "abcdef123456.txt", "x" * 100)

        assert (tmp_path / "abcdef123456.txt").read_text() == "x" * 100


class TestARemovedSandboxTakesItsRecordWithIt:
    @staticmethod
    def _sandbox(tmp_path, monkeypatch, session):
        monkeypatch.setenv("UNSLOTH_STUDIO_SANDBOX_HOME", str(tmp_path / "sb"))
        tools._workdirs.clear()
        workdir = tools.get_sandbox_workdir(session)
        tools._truncate("\n".join(str(i) for i in range(5_000)), 200, workdir = workdir)
        record = tools._spill_record_path(os.path.join(workdir, tools._SPILL_DIR))
        assert os.path.exists(record)
        return workdir, record

    def test_an_empty_sandbox_takes_its_record(self, tmp_path, monkeypatch):
        workdir, record = self._sandbox(tmp_path, monkeypatch, "__LOCALID_spill111")

        assert tools.remove_session_sandbox("__LOCALID_spill111") is True

        assert not os.path.exists(workdir)
        assert not os.path.exists(record)

    def test_a_sandbox_deleted_with_its_files_does_too(self, tmp_path, monkeypatch):
        workdir, record = self._sandbox(tmp_path, monkeypatch, "__LOCALID_spill222")
        open(os.path.join(workdir, "game.html"), "w").close()

        assert tools.remove_session_sandbox("__LOCALID_spill222", delete_files = True) is True

        assert not os.path.exists(record)

    def test_the_fallback_deletion_takes_it_too(self, tmp_path, monkeypatch):
        workdir, record = self._sandbox(tmp_path, monkeypatch, "__LOCALID_spill444")

        def _no_rename(*args, **kwargs):
            raise OSError("rename unavailable")

        monkeypatch.setattr(tools.os, "rename", _no_rename)

        assert tools.remove_session_sandbox("__LOCALID_spill444", delete_files = True) is True

        assert not os.path.exists(workdir)
        assert not os.path.exists(record)

    def test_a_sandbox_that_stays_keeps_its_record(self, tmp_path, monkeypatch):
        workdir, record = self._sandbox(tmp_path, monkeypatch, "__LOCALID_spill333")
        open(os.path.join(workdir, "game.html"), "w").close()

        assert tools.remove_session_sandbox("__LOCALID_spill333") is False

        assert os.path.exists(record)

    def test_rerunning_a_command_does_not_overwrite_replaced_content(self, tmp_path):
        text = "\n".join(str(i) for i in range(5_000))
        spilled = tools._truncate(text, 200, workdir = str(tmp_path))
        theirs = tmp_path / _spill_path(spilled)
        theirs.write_text("the user's own data")

        again = tools._truncate(text, 200, workdir = str(tmp_path))

        assert theirs.read_text() == "the user's own data"
        assert "saved to" not in again

    def test_the_same_output_twice_still_reuses_its_own_spill(self, tmp_path):
        text = "\n".join(str(i) for i in range(5_000))

        first = tools._truncate(text, 200, workdir = str(tmp_path))
        second = tools._truncate(text, 200, workdir = str(tmp_path))

        assert first == second
        assert len(_spills(tmp_path / tools._SPILL_DIR)) == 1

    def test_a_first_spill_is_not_disowned_by_a_racing_one(self, tmp_path):
        import threading

        ready = threading.Barrier(6)
        outs = []

        def _spill(n):
            ready.wait()
            outs.append(tools._truncate(f"chat {n}\n" + _dense(3_000), 200, workdir = str(tmp_path)))

        threads = [threading.Thread(target = _spill, args = (n,)) for n in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        root = tmp_path / tools._SPILL_DIR
        recorded = set(tools._spill_manifest(str(root)))
        on_disk = {p.name for p in root.iterdir()}
        assert on_disk and on_disk <= recorded, "a spill on disk that the record disowned"


class TestTheContinuationChunkDecodes:
    @staticmethod
    def _resume(out: str) -> "tuple[int, int]":
        tail, _, head = out.rsplit("tail -c +", 1)[1].partition(" | head -c ")
        return int(tail.split()[0]), int(head.rstrip(")").strip())

    def test_the_chunk_ends_on_a_character_boundary(self, tmp_path):
        text = "a" * 299 + "€" * 4_000

        out = tools._truncate(text, 300, workdir = str(tmp_path))
        offset, span = self._resume(out)

        blob = (tmp_path / _spill_path(out)).read_bytes()
        chunk = blob[offset - 1 : offset - 1 + span]
        # Strict, because errors="replace" hides a split code point.
        assert chunk.decode("utf-8")

    def test_the_chunk_resumes_where_the_head_stopped(self, tmp_path):
        text = "a" * 299 + "€" * 4_000

        out = tools._truncate(text, 300, workdir = str(tmp_path))
        offset, span = self._resume(out)

        shown = out.split("\n\n... (")[0]
        blob = (tmp_path / _spill_path(out)).read_bytes()
        assert (
            blob[offset - 1 : offset - 1 + span].decode("utf-8")
            == text[len(shown) : len(shown) + len(shown)]
        )


class TestInstallingASpillNeverReplacesAnything:
    """POSIX rename would overwrite a name created during the write; link does not."""

    def test_a_name_taken_during_the_write_is_not_overwritten(self, tmp_path):
        theirs = tmp_path / "abcdef123456.txt"
        theirs.write_text("the user's own data")

        assert tools._write_spill_file(str(tmp_path), theirs.name, "x" * 100) is None

        assert theirs.read_text() == "the user's own data"

    def test_no_temporary_is_left_when_the_name_is_taken(self, tmp_path):
        (tmp_path / "abcdef123456.txt").write_text("mine")

        tools._write_spill_file(str(tmp_path), "abcdef123456.txt", "x" * 100)

        assert [p.name for p in tmp_path.iterdir()] == ["abcdef123456.txt"]

    def test_an_unchanged_spill_is_reused_without_writing(self, tmp_path, monkeypatch):
        text = "\n".join(str(i) for i in range(5_000))
        first = tools._truncate(text, 200, workdir = str(tmp_path))

        def _refuse(*args, **kwargs):
            raise AssertionError("rewrote a spill that was already there")

        monkeypatch.setattr(tools, "_write_spill_file", _refuse)

        assert tools._truncate(text, 200, workdir = str(tmp_path)) == first

    def test_the_record_names_what_was_installed_not_what_is_there_now(self, tmp_path):
        root = _own(tmp_path)
        name = "abcdef123456.txt"
        stamp = tools._write_spill_file(str(root), name, "the spill")
        (root / name).write_text("the user's own data")

        tools._record_spill(str(root), name, stamp, hashlib.sha256(b"the spill").hexdigest())

        assert not tools._is_recorded_spill(
            str(root), str(root / name), tools._spill_manifest(str(root))
        )
        assert not tools._holds_no_user_files(str(tmp_path))


class TestPruningDeletesOnlyWhatItChecked:
    @staticmethod
    def _swap_after_check(monkeypatch, victim, content):
        """Swap between verification and delete; an earlier swap is caught by the check."""
        real = os.path.getmtime

        def _getmtime(path):
            result = real(path)
            if os.fspath(path) == victim:
                open(victim, "w").write(content)
            return result

        monkeypatch.setattr(os.path, "getmtime", _getmtime)

    def test_a_file_swapped_after_the_check_is_not_deleted(self, tmp_path, monkeypatch):
        for n in range(tools._SPILL_KEEP + 5):
            tools._truncate(f"run {n}\n" + _dense(3_000), 200, workdir = str(tmp_path))
        root = tmp_path / tools._SPILL_DIR
        victim = sorted(_spills(root), key = lambda p: p.stat().st_mtime)[0]
        # Lowered so there are files to prune; each spill already prunes to the limit.
        monkeypatch.setattr(tools, "_SPILL_KEEP", 5)
        self._swap_after_check(monkeypatch, str(victim), "the user's own data")

        tools._prune_spills(str(root))

        assert victim.exists(), "the prune deleted a file it had not verified"
        assert victim.read_text() == "the user's own data"

    def test_an_untouched_spill_is_still_pruned(self, tmp_path):
        for n in range(tools._SPILL_KEEP + 5):
            tools._truncate(f"run {n}\n" + _dense(3_000), 200, workdir = str(tmp_path))

        assert len(_spills(tmp_path / tools._SPILL_DIR)) <= tools._SPILL_KEEP

    def test_nothing_is_left_under_a_temporary_name(self, tmp_path):
        for n in range(tools._SPILL_KEEP + 5):
            tools._truncate(f"run {n}\n" + _dense(3_000), 200, workdir = str(tmp_path))

        names = [p.name for p in _spills(tmp_path / tools._SPILL_DIR)]
        assert all(tools._SPILL_NAME_RE.fullmatch(n) for n in names), names


class TestReadingASpillCannotBeRedirected:
    """Open by name would follow a swapped-in symlink and block forever on a FIFO."""

    def test_a_symlink_at_the_name_is_not_followed(self, tmp_path):
        elsewhere = tmp_path / "elsewhere.txt"
        elsewhere.write_text("someone else's file")
        link = tmp_path / "abcdef123456.txt"
        link.symlink_to(elsewhere)

        assert tools._file_digest(str(link)) is None

    def test_without_o_nofollow_a_symlink_is_still_refused(self, tmp_path, monkeypatch):
        """Windows has no O_NOFOLLOW, so the symlink guard cannot rest on the open flag."""
        monkeypatch.delattr(os, "O_NOFOLLOW", raising = False)
        elsewhere = tmp_path / "elsewhere.txt"
        elsewhere.write_text("someone else's file")
        link = tmp_path / "abcdef123456.txt"
        link.symlink_to(elsewhere)
        plain = tmp_path / "fedcba654321.txt"
        plain.write_text("a spill")

        assert tools._file_digest(str(link)) is None
        assert tools._file_digest(str(plain)) == hashlib.sha256(b"a spill").hexdigest()

    def test_without_o_nofollow_a_link_swapped_in_before_the_open_is_refused(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.delattr(os, "O_NOFOLLOW", raising = False)
        elsewhere = tmp_path / "elsewhere.txt"
        elsewhere.write_text("someone else's file")
        name = tmp_path / "abcdef123456.txt"
        name.write_text("a spill")
        real_open = os.open

        def _swap_then_open(path, *args, **kwargs):
            if os.fspath(path) == str(name):
                os.unlink(name)
                name.symlink_to(elsewhere)
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(os, "open", _swap_then_open)
        assert tools._file_digest(str(name)) is None

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason = "no FIFOs on this OS")
    def test_a_fifo_is_refused_rather_than_read(self, tmp_path):
        fifo = tmp_path / "abcdef123456.txt"
        os.mkfifo(fifo)

        # A plain open would block forever, so a hang here is the failure.
        assert tools._file_digest(str(fifo)) is None

    def test_a_file_of_the_wrong_size_is_refused_before_it_is_read(self, tmp_path):
        real = tmp_path / "abcdef123456.txt"
        real.write_text("x" * 100)

        assert tools._file_digest(str(real), 100)
        assert tools._file_digest(str(real), 101) is None

    def test_an_ordinary_spill_still_reads(self, tmp_path):
        spilled = tools._truncate(
            "\n".join(str(i) for i in range(5_000)), 200, workdir = str(tmp_path)
        )

        assert tools._holds_no_user_files(str(tmp_path)), spilled


class TestPruningNeverMovesSomethingItCannotPutBack:
    """Prune moves only the regular file its record names; a moved directory cannot be put back."""

    @staticmethod
    def _a_recorded_spill(tmp_path) -> "tuple[str, str, dict]":
        spilled = tools._truncate(
            "\n".join(str(i) for i in range(5_000)), 200, workdir = str(tmp_path)
        )
        root = str(tmp_path / tools._SPILL_DIR)
        return root, str(tmp_path / _spill_path(spilled)), tools._spill_manifest(root)

    @staticmethod
    def _private_names(root) -> list:
        return [p.name for p in os.scandir(root) if p.name.startswith(".tmp-prune-")]

    @staticmethod
    def _watch_renames(monkeypatch) -> list:
        moved = []
        real = os.rename

        def _rename(src, dst, *args, **kwargs):
            moved.append(os.fspath(src))
            return real(src, dst, *args, **kwargs)

        monkeypatch.setattr(os, "rename", _rename)
        return moved

    def test_a_directory_left_at_the_name_is_not_moved(self, tmp_path, monkeypatch):
        root, spill, owned = self._a_recorded_spill(tmp_path)
        os.unlink(spill)
        os.mkdir(spill)
        open(os.path.join(spill, "receipts.csv"), "w").write("the user's own data")
        moved = self._watch_renames(monkeypatch)

        assert tools._unlink_verified_spill(root, spill, owned) is False
        assert spill not in moved, "a directory was moved to a private name"
        assert os.path.isdir(spill), "the prune moved a directory it could not put back"
        assert open(os.path.join(spill, "receipts.csv")).read() == "the user's own data"
        assert not self._private_names(root)

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason = "no FIFOs on this OS")
    def test_a_fifo_left_at_the_name_is_not_moved(self, tmp_path, monkeypatch):
        root, spill, owned = self._a_recorded_spill(tmp_path)
        os.unlink(spill)
        os.mkfifo(spill)
        moved = self._watch_renames(monkeypatch)

        assert tools._unlink_verified_spill(root, spill, owned) is False
        assert spill not in moved, "a FIFO was moved to a private name"
        assert os.path.exists(spill)
        assert not self._private_names(root)

    def test_a_file_written_over_in_place_is_not_moved(self, tmp_path, monkeypatch):
        root, spill, owned = self._a_recorded_spill(tmp_path)
        open(spill, "w").write("the user's own data")
        moved = self._watch_renames(monkeypatch)

        assert tools._unlink_verified_spill(root, spill, owned) is False
        assert spill not in moved, "a file the sandbox had rewritten was moved"
        assert open(spill).read() == "the user's own data"
        assert not self._private_names(root)

    def test_a_spill_moved_and_then_rejected_is_put_back(self, tmp_path, monkeypatch):
        root, spill, owned = self._a_recorded_spill(tmp_path)
        was = open(spill).read()
        real_rename = os.rename

        def _rename(src, dst, *args, **kwargs):
            result = real_rename(src, dst, *args, **kwargs)
            if os.fspath(src) == spill:
                # Swapped right after the move, unseen by the check; restore must survive it.
                open(dst, "w").write("changed underneath")
            return result

        monkeypatch.setattr(os, "rename", _rename)
        monkeypatch.setattr(os, "link", _refuses_directories)

        assert tools._unlink_verified_spill(root, spill, owned) is False
        assert os.path.isfile(spill), "the prune stranded a file it declined to delete"
        assert open(spill).read() == "changed underneath", was[:20]
        assert not self._private_names(root)

    def test_an_untouched_spill_is_still_deleted(self, tmp_path):
        root, spill, owned = self._a_recorded_spill(tmp_path)

        assert tools._unlink_verified_spill(root, spill, owned) is True
        assert not os.path.exists(spill)
        assert not self._private_names(root)


def _refuses_directories(*args, **kwargs):
    raise OSError(1, "Operation not permitted")


class TestARejectedToolCallIsHeldToTheRoomToo:
    @staticmethod
    def _tampering(times: int) -> str:
        return "import signal\ndef h(a, b): pass\n" + "\n".join(
            "signal.signal(signal.SIGALRM, h)" for _ in range(times)
        )

    def test_the_unsafe_code_error_is_capped(self, monkeypatch):
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        uncapped = tools._check_code_safety(self._tampering(400))
        assert uncapped and len(uncapped) > 10_000, "the analyzer stopped amplifying"

        out = tools.execute_tool("python", {"code": self._tampering(400)}, result_budget_tokens = 400)

        assert out.startswith("Error: unsafe code detected")
        _within_room(out, 400)

    def test_a_blocked_command_is_capped(self, monkeypatch):
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        monkeypatch.setattr(tools, "_find_blocked_commands", lambda command: {_dense(40_000)})

        out = tools.execute_tool("terminal", {"command": "ls"}, result_budget_tokens = 400)

        assert out.startswith("Blocked command(s) for safety:")
        _within_room(out, 400)

    def test_a_short_rejection_is_returned_whole(self, monkeypatch):
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)

        out = tools.execute_tool("python", {"code": self._tampering(1)}, result_budget_tokens = 120)

        assert out == tools._check_code_safety(self._tampering(1))


class TestTheNoticeIsChargedWhereTheCutIsDecided:
    @staticmethod
    def _room_for(text: str, spare: int) -> int:
        target = int(prompt_budget(4096, None) * 0.99)
        cost = len(text) // _CHARS_PER_TOKEN
        return tool_result_budget(4096, None, target - cost - spare)

    def test_a_result_that_fits_is_not_cut_to_pay_for_a_notice(self, monkeypatch):
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        text = _dense(3_000)
        # Inside the reserve band, where holding the reserve back truncates a whole result.
        room = self._room_for(text, _RESULT_NOTICE_RESERVE // 2)
        _room(room)

        out = tools._truncate(text, 1_000_000)

        assert out == text, out[-200:]

    def test_the_notice_is_still_inside_the_room_when_it_is_needed(self, monkeypatch):
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        text = _dense(200_000)
        room = self._room_for(_dense(3_000), _RESULT_NOTICE_RESERVE // 2)
        _room(room)

        out = tools._truncate(text, 1_000_000)

        assert "... (truncated" in out
        _within_room(out, room)

    def test_a_caller_with_no_priced_room_is_unchanged(self, monkeypatch):
        """With no priced room, a token reserve would nearly erase legacy callers' character cap."""
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)

        out = tools._truncate("\n".join(f"line {i}" for i in range(1, 501)), 200)

        assert out.startswith("line 1\n")
        assert "... (truncated to 200 chars" in out


class TestACounterThatCannotAnswerIsNotACounter:
    @staticmethod
    def _mute(monkeypatch):
        monkeypatch.setattr(
            tools, "_loaded_token_counter", lambda ctx: (lambda chunk, token_budget = 0.0: None)
        )

    def test_a_counter_that_measures_nothing_gets_the_conservative_margin(self, monkeypatch):
        _window(monkeypatch, 4096)
        _room(200)
        text = _dense(100_000)

        self._mute(monkeypatch)
        mute = tools._dense_char_limit(text, 1_000_000)
        monkeypatch.setattr(tools, "_loaded_token_counter", lambda ctx: None)
        absent = tools._dense_char_limit(text, 1_000_000)

        assert mute == absent, "a counter that cannot measure was trusted anyway"
        assert mute <= 200 * 4 * tools._UNMEASURED_ROOM_MARGIN

    def test_a_hint_is_priced_conservatively_too(self, monkeypatch):
        _window(monkeypatch, 4096)
        hint = "\n\n(" + _dense(400) + ")"

        self._mute(monkeypatch)
        mute = tools._text_token_cost(hint, 4096)
        monkeypatch.setattr(tools, "_loaded_token_counter", lambda ctx: None)
        absent = tools._text_token_cost(hint, 4096)

        assert mute == absent
        assert mute >= len(hint) * 0.25 / tools._UNMEASURED_ROOM_MARGIN

    def test_a_counter_that_answers_is_still_believed(self, monkeypatch):
        _window(monkeypatch, 4096)
        _room(200)
        text = _dense(100_000)
        _tokenizer(monkeypatch)

        measured = tools._dense_char_limit(text, 1_000_000)

        assert measured > 200 * 4 * tools._UNMEASURED_ROOM_MARGIN


class TestADenseNativeTurnIsPricedAsOne:
    @staticmethod
    def _turn(text: str) -> list:
        return [{"role": "user", "content": text}]

    def test_a_pasted_blob_costs_more_than_the_same_length_of_prose(self):
        blob = self._turn(_dense(20_000).replace("\n", ""))
        prose = self._turn("word " * 4_000)

        assert len(blob[0]["content"]) >= len(prose[0]["content"]) * 0.9
        assert estimate_messages_tokens_conservative(blob) > (
            1.9 * estimate_messages_tokens_conservative(prose)
        )

    def test_prose_and_code_are_priced_as_before(self):
        for text in ("word " * 4_000, "def f(x):\n    return x + 1\n" * 500):
            turn = self._turn(text)
            assert estimate_messages_tokens_conservative(turn) == (
                estimate_messages_tokens_dense(turn)
            )

    def test_wrapped_base64_is_still_a_blob(self):
        """Wrapped base64 lines run 76 characters, so the 64 threshold must sit below that."""
        wrapped = self._turn("\n".join("QUJDREVG" * 9 + "QUJD" for _ in range(250)))

        assert estimate_messages_tokens_conservative(wrapped) > (
            1.5 * estimate_messages_tokens_dense(wrapped)
        )

    def test_the_loop_hands_out_less_room_after_a_blob(self):
        blob = TestTheSafetensorsLoopPricesItToo._run(
            4096, messages = [{"role": "user", "content": _dense(4_000).replace("\n", "")}]
        )["result_budget_tokens"]
        prose = TestTheSafetensorsLoopPricesItToo._run(
            4096, messages = [{"role": "user", "content": "word " * 800}]
        )["result_budget_tokens"]

        assert blob < prose


class TestSpillingDoesNotCopyTheResultAgain:
    def test_the_pass_is_bounded_by_the_cap_rather_than_the_result(self, tmp_path, monkeypatch):
        import tracemalloc

        monkeypatch.setattr(tools, "_SPILL_MAX_BYTES", 4_096)
        text = _dense(8_000_000)

        tracemalloc.start()
        try:
            tools._spill_full_output(text, str(tmp_path), "")
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert peak < len(text) // 2, f"{peak} bytes for a {len(text)} character result"

    def test_the_name_is_still_the_digest_of_the_whole_text(self, tmp_path):
        text = "\n".join(f"line {i}" for i in range(20_000))

        spilled, complete = tools._spill_full_output(text, str(tmp_path), "")

        assert complete
        whole = hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:12]
        assert spilled.endswith(f"{whole}.txt"), spilled

    def test_a_chunk_boundary_does_not_change_the_bytes(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tools, "_SPILL_HASH_CHUNK_CHARS", 3)
        text = "aé漢🙂" * 2_000

        spilled, complete = tools._spill_full_output(text, str(tmp_path), "")

        whole = hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:12]
        assert complete and spilled.endswith(f"{whole}.txt")
        assert (tmp_path / _spill_path(f"saved to {spilled} ")).read_text(encoding = "utf-8") == text

    def test_an_oversized_result_is_still_cut_at_the_cap(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tools, "_SPILL_MAX_BYTES", 4_096)
        text = _dense(200_000)

        spilled, complete = tools._spill_full_output(text, str(tmp_path), "")

        assert not complete
        written = (tmp_path / _spill_path(f"saved to {spilled} ")).read_bytes()
        assert len(written) <= 4_096
        assert written == text.encode("utf-8")[: len(written)]


class TestAToolResultIsPricedOnceOnTheNativePath:
    @staticmethod
    def _budget(message: dict) -> int:
        return TestTheSafetensorsLoopPricesItToo._run(
            8192, messages = [{"role": "user", "content": "print it"}, message]
        )["result_budget_tokens"]

    def test_a_wide_result_costs_what_the_same_text_costs_anywhere(self):
        text = "文字" * 700

        as_result = self._budget({"role": "tool", "content": text})
        as_prose = self._budget({"role": "user", "content": text})

        assert as_result > 0 and as_prose > 0
        assert as_prose - as_result < as_prose * 0.05, (as_result, as_prose)

    def test_a_spaced_ascii_result_is_still_priced_densely(self):
        text = "abcd " * 1_200

        as_result = self._budget({"role": "tool", "content": text})
        as_prose = self._budget({"role": "user", "content": text})

        assert as_result < as_prose


class TestTheResultIsPricedAsItWillBeSent:
    @staticmethod
    def _serving(monkeypatch, ctx):
        from types import SimpleNamespace

        backend = SimpleNamespace(
            is_loaded = True,
            context_length = ctx,
            count_chat_tokens = lambda messages, *a, **k: sum(len(m["content"]) for m in messages),
        )
        monkeypatch.setattr("routes.inference.get_llama_cpp_backend", lambda: backend)
        return backend

    def test_the_counter_prices_the_swept_text(self, monkeypatch):
        from core.inference.chat_template_helpers import (
            neutralize_control_markup_in_messages,
        )

        self._serving(monkeypatch, 4096)
        raw = "<|eot_id|>" * 50
        swept = neutralize_control_markup_in_messages(
            [{"role": "user", "content": raw}], None, None
        )[0]["content"]
        assert len(swept) > len(raw), "the sweep left this text alone; pick another marker"

        counter = tools._loaded_token_counter(4096)

        assert counter(raw) == len(swept)

    def test_a_result_of_markers_is_cut_to_what_the_sweep_costs(self, monkeypatch):
        self._serving(monkeypatch, 4096)
        _window(monkeypatch, 4096)
        _room(200)
        text = "<|eot_id|>" * 400

        kept = tools._dense_char_limit(text, 1_000_000)

        from core.inference.chat_template_helpers import (
            neutralize_control_markup_in_messages,
        )

        cost = len(
            neutralize_control_markup_in_messages(
                [{"role": "user", "content": text[:kept]}], None, None
            )[0]["content"]
        )
        assert cost <= 200, f"{kept} characters cost {cost} tokens of a 200 token room"

    def test_ordinary_text_is_unchanged_by_the_sweep(self, monkeypatch):
        self._serving(monkeypatch, 4096)
        text = _dense(4_000)

        assert tools._loaded_token_counter(4096)(text) == len(text)


class TestWhatTheLoopAppendsIsPricedToo:
    @staticmethod
    def _fitted(monkeypatch, prefix: str) -> int:
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        _room(400)
        return len(tools._truncate(prefix + _dense(40_000)))

    def test_an_error_result_is_shortened_by_what_the_nudge_costs(self, monkeypatch):
        from core.inference.tool_call_parser import TOOL_ERROR_NUDGE

        # Same length; only "Error: " (a TOOL_ERROR_PREFIXES entry) gets the nudge.
        failed = self._fitted(monkeypatch, "Error: ")
        fine = self._fitted(monkeypatch, "Alpha: ")

        assert fine - failed >= len(TOOL_ERROR_NUDGE) * 0.9, (failed, fine)

    def test_the_result_and_its_nudge_fit_the_room_together(self, monkeypatch):
        from core.inference.tool_call_parser import TOOL_ERROR_NUDGE

        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        _room(400)

        out = tools._truncate("Error: " + _dense(40_000))

        _within_room(out + TOOL_ERROR_NUDGE, 400)

    def test_a_result_whose_first_byte_is_a_newline_pays_for_one_too(self, monkeypatch):
        """is_tool_error lstrips first, so a leading newline still reserves the nudge."""
        from core.inference.tool_call_parser import TOOL_ERROR_NUDGE

        failed = self._fitted(monkeypatch, "\nError: ")
        fine = self._fitted(monkeypatch, "\nAlpha: ")

        assert fine - failed >= len(TOOL_ERROR_NUDGE) * 0.9, (failed, fine)

    def test_an_ordinary_result_does_not_pay_for_one(self, monkeypatch):
        assert self._fitted(monkeypatch, "Alpha: ") == self._fitted(monkeypatch, "Bravo: ")


class TestATimedOutCallIsPricedWithItsStatusLine:
    PRINTED = 40_000

    def _completed(self, monkeypatch, room: int) -> str:
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        return tools.execute_tool(
            "python", {"code": f"print('x' * {self.PRINTED})"}, result_budget_tokens = room
        )

    def _timed_out(self, monkeypatch, room: int) -> str:
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        code = (
            f"print('x' * {self.PRINTED})\nimport sys, time\nsys.stdout.flush()\ntime.sleep(30)\n"
        )
        return tools.execute_tool("python", {"code": code}, timeout = 1, result_budget_tokens = room)

    def _captured_everything(self, out: str) -> None:
        assert f"{self.PRINTED + 1} chars total" in out, out[-200:]

    def test_the_status_line_is_deducted_from_what_the_output_may_take(self, monkeypatch):
        completed = self._completed(monkeypatch, 400)
        timed_out = self._timed_out(monkeypatch, 400)
        self._captured_everything(completed)
        self._captured_everything(timed_out)

        line = "\nExecution timed out after 1 seconds."
        assert timed_out.endswith(line)
        body = timed_out[: -len(line)]

        assert len(completed) - len(body) >= len(line) * 0.9, (len(body), len(completed))

    def test_the_terminal_side_pays_for_it_too(self, monkeypatch):
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        printing = f"awk 'BEGIN {{ for (i = 0; i < {self.PRINTED}; i++) printf \"x\" }}'"

        completed = tools.execute_tool("terminal", {"command": printing}, result_budget_tokens = 400)
        timed_out = tools.execute_tool(
            "terminal",
            {"command": f"{printing}; sleep 30"},
            timeout = 1,
            result_budget_tokens = 400,
        )
        assert f"{self.PRINTED} chars total" in completed
        assert f"{self.PRINTED} chars total" in timed_out

        line = "\nExecution timed out after 1 seconds."
        assert timed_out.endswith(line)
        body = timed_out[: -len(line)]

        assert len(completed) - len(body) >= len(line) * 0.9, (len(body), len(completed))

    def test_the_output_and_the_status_line_fit_the_room_together(self, monkeypatch):
        out = self._timed_out(monkeypatch, 400)

        assert out.endswith("Execution timed out after 1 seconds.")
        assert "x" in out, "the captured output was dropped, so nothing was measured"
        _within_room(out, 400)

    def test_a_room_with_no_space_for_output_gets_the_status_line_alone(self, monkeypatch):
        """At zero room the output's omission stub would overrun what the status line fits."""
        out = self._timed_out(monkeypatch, 20)

        assert out == "Execution timed out after 1 seconds."
        _within_room(out, 20)

    def test_output_that_reads_as_an_error_pays_for_the_nudge_it_brings(self, monkeypatch):
        from core.inference.tool_call_parser import TOOL_ERROR_NUDGE
        from core.inference.tool_loop_controller import is_tool_error

        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        code = "import sys, time\nprint('Error: failed')\nsys.stdout.flush()\ntime.sleep(30)\n"

        tight = tools.execute_tool("python", {"code": code}, timeout = 1, result_budget_tokens = 40)
        assert tight == "Execution timed out after 1 seconds."
        _within_room(tight + (TOOL_ERROR_NUDGE if is_tool_error(tight) else ""), 40)

        roomy = tools.execute_tool("python", {"code": code}, timeout = 1, result_budget_tokens = 400)
        assert roomy.startswith("Error: failed"), roomy

    def test_a_silent_timeout_pays_nothing_for_output_it_never_had(self, monkeypatch):
        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)

        out = tools.execute_tool(
            "python",
            {"code": "import time\ntime.sleep(30)\n"},
            timeout = 1,
            result_budget_tokens = 400,
        )

        assert out == "Execution timed out after 1 seconds."


class TestTheResultIsFittedAsItIsReplayed:
    def test_the_body_is_the_length_the_notice_claims(self, monkeypatch):
        import re

        _window(monkeypatch, 4096)
        _tokenizer(monkeypatch)
        lines = "\n__FILES__:x" * 3
        assert tools._defuse_sentinels(lines) != lines, "not a marker line any more"

        out = tools.execute_tool(
            "terminal",
            {"command": "seq 4000 | sed 's/.*/__FILES__:x/'"},
            result_budget_tokens = 400,
        )

        head, _, notice = out.partition("\n\n... (truncated to ")
        assert notice, out[:200]
        # At most: the head stops on a line boundary.
        assert len(head) <= int(re.match(r"(\d+) chars", notice).group(1)), len(head)
        assert head == tools._defuse_sentinels(head)


class TestAPruneReadsTheRecordOnce:
    def test_the_rewrite_reuses_the_identity_it_already_read(self, tmp_path, monkeypatch):
        for n in range(tools._SPILL_KEEP + 5):
            tools._truncate(f"run {n}\n" + _dense(3_000), 200, workdir = str(tmp_path))
        root = tmp_path / tools._SPILL_DIR
        record = tools._spill_record_path(str(root))
        before = open(record, encoding = "utf-8").read().splitlines()[0]
        reads = []
        real = tools._spill_record

        def _counting(path):
            reads.append(path)
            return real(path)

        monkeypatch.setattr(tools, "_spill_record", _counting)
        monkeypatch.setattr(tools, "_SPILL_KEEP", 5)

        tools._prune_spills(str(root))

        assert len(reads) == 1, reads
        assert open(record, encoding = "utf-8").read().splitlines()[0] == before
        assert len(_spills(root)) == 5

    def test_a_record_forgotten_during_the_prune_does_not_get_its_identity_back(
        self, tmp_path, monkeypatch
    ):
        """Sandbox removal drops the record without the spill lock."""
        for n in range(tools._SPILL_KEEP + 5):
            tools._truncate(f"run {n}\n" + _dense(3_000), 200, workdir = str(tmp_path))
        root = tmp_path / tools._SPILL_DIR
        record = tools._spill_record_path(str(root))
        real = tools._unlink_verified_spill

        def _forget_first(*args, **kwargs):
            tools._forget_spill_record(record)
            return real(*args, **kwargs)

        monkeypatch.setattr(tools, "_unlink_verified_spill", _forget_first)
        monkeypatch.setattr(tools, "_SPILL_KEEP", 5)

        tools._prune_spills(str(root))

        assert tools._spill_record(str(root))[0] is None

    def test_kept_spills_are_not_hashed_again(self, tmp_path, monkeypatch):
        for n in range(tools._SPILL_KEEP):
            tools._truncate(f"run {n}\n" + _dense(3_000), 200, workdir = str(tmp_path))
        root = tmp_path / tools._SPILL_DIR
        hashed = []
        real = tools._file_digest
        monkeypatch.setattr(
            tools, "_file_digest", lambda *a, **k: hashed.append(a) or real(*a, **k)
        )

        tools._prune_spills(str(root))

        assert hashed == []
        assert len(_spills(root)) == tools._SPILL_KEEP

    def test_a_spill_whose_content_no_longer_matches_is_not_deleted(self, tmp_path, monkeypatch):
        for n in range(tools._SPILL_KEEP + 1):
            tools._truncate(f"run {n}\n" + _dense(3_000), 200, workdir = str(tmp_path))
        root = tmp_path / tools._SPILL_DIR
        identity, owned = tools._spill_record(str(root))
        oldest = min(_spills(root), key = os.path.getmtime)
        name = os.path.relpath(oldest, root).replace(os.sep, "/")
        owned[name] = (owned[name][0], "0" * 64)
        tools._write_spill_manifest(str(root), owned, identity = identity)
        monkeypatch.setattr(tools, "_SPILL_KEEP", tools._SPILL_KEEP - 1)

        tools._prune_spills(str(root))

        assert os.path.exists(oldest)


@pytest.mark.parametrize("size", [14820, 14917, 15014, 20000, 40000])
def test_a_cut_page_fills_its_room(monkeypatch, size):
    """One token over the room, a few characters less can cost as many tokens."""
    page = "".join(
        f"Room {i} holds {i * 37 % 101} chairs and an extraordinarily well-documented history.\n"
        for i in range(900)
    )[:size]

    def count(text, budget = None):
        return len(re.findall(r"\w{1,8}|[^\w\s]", text))

    monkeypatch.setattr(tools, "_loaded_token_counter", lambda ctx: count)
    kept = page[: tools._exact_prefix_chars(page, size, 2867, 8192)]
    assert 0.95 * 2867 <= count(kept) <= 2867


def test_exact_prefix_keeps_an_excerpt_when_token_count_plateaus(monkeypatch):
    def count(text, budget):
        return 50 if len(text) >= 100 else (len(text) + 1) // 2

    monkeypatch.setattr(tools, "_loaded_token_counter", lambda ctx: count)
    text = "x" * 128
    chars = tools._exact_prefix_chars(text, len(text), 49, 8192, floor = 0)
    assert chars > 0 and count(text[:chars], 49) <= 49


@pytest.mark.parametrize("name", ["terminal", "web_search", "edit_file", "mcp__x__run"])
def test_the_whole_room_is_only_worked_out_for_a_result_that_needs_it(monkeypatch, name):
    _window(monkeypatch, 32768)
    monkeypatch.setattr(tools, "_loaded_token_counter", lambda ctx: None)
    hits = "\n\n".join(f"Title: Hit {i}\nURL: https://example.org/{i}" for i in range(9))
    texts = [_dense(size) for size in (40, 3000, 9000, 30_000)] + ["\u6e2f" * 4000, hits]
    page = tools._PAGE_READ_ON_NOTICE.format(90_000, 16_000)
    for text in [*texts, *(text + page for text in texts)]:
        for sure, all_of_it in ((1024, 1024), (1024, 6000), (3000, 9000)):
            asked = []
            _room(tools.LaterRoom(sure, lambda: asked.append(1) or all_of_it))
            told = tools._fit_result_to_room(text, name), tools._model_text_fits(text)
            _room(sure)
            small = tools._fit_result_to_room(text, name), tools._model_text_fits(text)
            _room(all_of_it)
            assert told == (tools._fit_result_to_room(text, name), tools._model_text_fits(text))
            assert len(asked) == (small != (text, True))


@pytest.mark.parametrize("name", ["terminal", "web_search"])
def test_a_text_that_is_cut_anyway_is_not_counted_more_often(monkeypatch, name):
    _window(monkeypatch, 32768)
    counted = []
    monkeypatch.setattr(
        tools,
        "_loaded_token_counter",
        lambda ctx: lambda text, budget = 0.0: counted.append(text) or len(text) // 3,
    )
    results = []
    for room in (6000, tools.LaterRoom(1024, lambda: 6000)):
        counted.clear()
        _room(room)
        results.append((tools._fit_result_to_room("word " * 12_000, name), set(counted)))
    assert results[0] == results[1]
