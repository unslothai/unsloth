# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Owner tool rules: Ask and Block hold under Full access and wherever tools run."""

import pytest

import core.inference.safetensors_agentic as agentic
import state.tool_hooks as hooks
from state.tool_policy import needs_tool_confirmation, tool_call_may_prompt
from utils.account_context import OWNER, AccountContext, bind_account, reset_account

from .test_explicit_skill_loading import mention_client  # noqa: F401 -- shared isolated fixture

PUSH_UPSTREAM = {
    "name": "Ask before pushing upstream",
    "tool": "terminal",
    "field": "command",
    "pattern": r"git\s+push\b.*unslothai",
    "action": "ask",
}


@pytest.fixture
def rules(monkeypatch):
    stored = []
    monkeypatch.setattr(hooks, "get_tool_hooks", lambda: hooks.normalize_rules(stored))
    hooks.invalidate()

    def set_rules(value):
        stored[:] = value
        hooks.invalidate()

    yield set_rules
    hooks.invalidate()


@pytest.fixture
def owner():
    token = bind_account(OWNER)
    yield
    reset_account(token)


def _confirm(name, arguments, **kwargs):
    base = dict(
        confirm_tool_calls = True,
        bypass_permissions = False,
        permission_mode = "ask",
        is_high_risk = lambda *_: False,
        never_needs = lambda _name: False,
    )
    base.update(kwargs)
    return needs_tool_confirmation(name = name, arguments = arguments, **base)


class TestNormalize:
    def test_defaults_fill_in(self):
        [rule] = hooks.normalize_rules([{"tool": "terminal"}])
        assert rule["action"] == "ask"
        assert rule["project_id"] == ""
        assert rule["enabled"] is True and rule["id"]

    def test_bad_regex_names_the_rule(self):
        with pytest.raises(ValueError, match = "Rule 2: pattern"):
            hooks.normalize_rules([{"tool": "*"}, {"tool": "*", "pattern": "("}])

    def test_a_pattern_keeps_its_whitespace(self):
        [rule, blank] = hooks.normalize_rules([{"pattern": "^ls "}, {"pattern": "  "}])
        assert rule["pattern"] == "^ls " and blank["pattern"] == ""

    @pytest.mark.parametrize("action", ["maybe", "allow"])
    def test_unknown_action_is_refused(self, action):
        with pytest.raises(ValueError, match = "action must be one of"):
            hooks.normalize_rules([{"action": action}])

    def test_duplicate_ids_are_split(self):
        rules = hooks.normalize_rules([{"id": "a"}, {"id": "a"}])
        assert rules[0]["id"] == "a" and rules[1]["id"] != "a"


class TestEvaluate:
    def test_deny_beats_ask(self, rules, owner):
        rules(
            [
                {"tool": "terminal", "pattern": "push", "action": "ask"},
                {"tool": "terminal", "pattern": "--force", "action": "deny", "name": "no force"},
            ]
        )
        assert hooks.evaluate("terminal", {"command": "ls"}) is None
        assert hooks.evaluate("terminal", {"command": "git push"}).action == "ask"
        verdict = hooks.evaluate("terminal", {"command": "git push --force"})
        assert (verdict.action, verdict.rule_name) == ("deny", "no force")

    def test_tool_glob_alternation_and_case(self, rules, owner):
        rules([{"tool": "python|mcp__github__*", "action": "deny"}])
        assert hooks.evaluate("Python", {"code": "1"}).action == "deny"
        assert hooks.evaluate("mcp__github__create_pr", {}).action == "deny"
        assert hooks.evaluate("terminal", {"command": "1"}) is None

    def test_field_limits_the_match(self, rules, owner):
        rules([dict(PUSH_UPSTREAM)])
        assert hooks.evaluate("terminal", {"command": "git push upstream unslothai/main"})
        assert hooks.evaluate("terminal", {"command": "ls", "note": "git push unslothai"}) is None

    def test_pattern_searches_nested_strings(self, rules, owner):
        rules([{"tool": "*", "pattern": "secrets\\.env", "action": "deny"}])
        assert (
            hooks.evaluate("write_file", {"files": [{"path": "/x/SECRETS.env"}]}).action == "deny"
        )

    @pytest.mark.parametrize("tool", ["ask_user", "connect_app"])
    def test_an_ask_rule_skips_tools_that_already_ask(self, rules, owner, tool):
        rules([{"tool": "*", "action": "ask"}])
        assert hooks.evaluate(tool, {}) is None
        rules([{"tool": "*", "action": "ask"}, {"tool": tool, "action": "deny"}])
        assert hooks.evaluate(tool, {}).action == "deny"

    def test_a_deeply_nested_argument_is_matched(self, rules, owner):
        value = "protected@example.com"
        for _ in range(3000):
            value = {"to": [value]}
        rules([{"tool": "mcp__mail__*", "pattern": "protected@", "action": "deny"}])
        assert hooks.evaluate("mcp__mail__send", {"args": value}).action == "deny"

    def test_a_boolean_argument_is_matched(self, rules, owner):
        rules([{"tool": "terminal", "field": "use_host_gh_config", "pattern": "^true$"}])
        assert hooks.evaluate("terminal", {"use_host_gh_config": True}).action == "ask"
        assert hooks.evaluate("terminal", {"use_host_gh_config": False}) is None

    def test_disabled_rules_do_nothing(self, rules, owner):
        rules([{"tool": "*", "action": "deny", "enabled": False}])
        assert hooks.evaluate("terminal", {"command": "ls"}) is None

    def test_project_scope_matches_the_project_session(self, rules, owner):
        rules([{"tool": "*", "action": "deny", "project_id": "p1"}])
        assert hooks.evaluate("terminal", {}, session_id = "project-p1").action == "deny"
        assert hooks.evaluate("terminal", {}, session_id = "project-p2") is None
        assert hooks.evaluate("terminal", {}) is None

    def test_an_unreadable_store_refuses_until_it_reads_again(self, monkeypatch, owner):
        def broken():
            raise OSError("database is locked")

        monkeypatch.setattr(hooks, "get_tool_hooks", broken)
        hooks.invalidate()
        assert hooks.may_restrict("terminal")
        refusal = hooks.denial("terminal", {"command": "ls"}, confirm_tool_calls = True)
        assert "could not read the tool rules" in refusal
        monkeypatch.setattr(hooks, "get_tool_hooks", lambda: [])
        assert hooks.evaluate("terminal", {"command": "ls"}) is None
        hooks.invalidate()

    def test_a_long_argument_is_matched_to_its_end(self, rules, owner):
        code = "#" * 300_000 + "\nimport shutil"
        rules([{"tool": "python", "pattern": "import shutil", "action": "deny"}])
        assert hooks.evaluate("python", {"code": code}).action == "deny"

    def test_a_slow_pattern_is_cut_off_and_counts_as_a_match(self, rules, owner):
        import time

        rules([{"tool": "python", "pattern": r"(a|aa)+$", "action": "deny"}])
        started = time.monotonic()
        verdict = hooks.evaluate("python", {"code": "a" * 60 + "!"})
        assert verdict.action == "deny"
        assert time.monotonic() - started < 5

    @pytest.mark.parametrize(
        "command",
        ['git "push" origin', "git 'push' origin", "git pu\\sh origin", "git  push", "git\tpush"],
    )
    def test_quotes_escapes_and_spacing_do_not_slip_past_a_block(self, rules, owner, command):
        rules([{"tool": "terminal", "field": "command", "pattern": "git push", "action": "deny"}])
        assert hooks.evaluate("terminal", {"command": command}).action == "deny"

    @pytest.mark.parametrize(
        "command",
        [
            "cd / && rm -rf x",
            "ls; rm -rf x",
            "true || rm -rf x",
            "echo y | rm -rf x",
            "(rm -rf x)",
            "echo $(rm -rf x)",
            "X=1 Y='a b' rm -rf x",
            "sudo rm -rf x",
            "env X=1 rm -rf x",
            "sh -c 'rm -rf x'",
            'bash -lc "cd / && rm -rf x"',
            "eval 'rm -rf x'",
            "echo x | xargs rm -rf",
            "echo x | xargs -n 1 rm -rf",
            "xargs --max-args 1 rm -rf",
            "sudo -u root rm -rf x",
            "/usr/bin/sudo rm -rf x",
            "nice -n 5 rm -rf x",
            "timeout 5 rm -rf x",
            "env -u X rm -rf x",
            "if rm -rf x; then :; fi",
            "find . -exec rm -rf {} ;",
            "coproc rm -rf x",
            "unbuffer rm -rf x",
            "su -c 'rm -rf x'",
            "> /tmp/log rm -rf x",
            "2>&1 rm -rf x",
            "&> /dev/null rm -rf x",
            ">>log rm -rf x",
            "2> err sudo -u root rm -rf x",
            "r$''m -rf x",
            "$'rm' -rf x",
            "r$'m' -rf x",
            "$'r\\x6d' -rf x",
            'r$""m -rf x',
            "rm$'\\0junk' -rf x",
            "rm$'\\x00junk' -rf x",
            "rm$'\\c@junk' -rf x",
        ],
    )
    def test_an_anchored_pattern_matches_every_command_in_the_line(self, rules, owner, command):
        rules([{"tool": "terminal", "field": "command", "pattern": "^rm -rf", "action": "deny"}])
        assert hooks.evaluate("terminal", {"command": command}).action == "deny"

    @pytest.mark.parametrize(
        "command", ["grep 'rm -rf' log", "echo rm -rf x", "echo '> x' rm -rf", "cat <<EOF rm -rf"]
    )
    def test_an_anchored_pattern_skips_text_that_is_not_run(self, rules, owner, command):
        rules([{"tool": "terminal", "field": "command", "pattern": "^rm -rf", "action": "deny"}])
        assert hooks.evaluate("terminal", {"command": command}) is None

    @pytest.mark.parametrize(
        "command",
        [
            'git "$(printf push)" origin',
            "git `echo push`",
            "git $X",
            "$CMD push",
            "g$(echo it) push",
        ],
    )
    def test_a_word_built_at_run_time_counts_when_it_could_finish_a_match(
        self, rules, owner, command
    ):
        rules([{"tool": "terminal", "field": "command", "pattern": "^git push", "action": "deny"}])
        assert hooks.evaluate("terminal", {"command": command}).action == "deny"

    @pytest.mark.parametrize(
        "command", ["ls $HOME", "echo $(date)", "cd $(pwd) && ls", "git status $Y"]
    )
    def test_a_word_built_at_run_time_elsewhere_is_left_alone(self, rules, owner, command):
        rules([{"tool": "terminal", "field": "command", "pattern": "^git push", "action": "deny"}])
        assert hooks.evaluate("terminal", {"command": command}) is None

    @pytest.mark.parametrize(
        "command",
        [
            "{rm,-rf,/tmp/x}",
            "{rm,} -rf x",
            "{{rm,},} -rf x",
            "sudo {rm,-rf} x",
            "{r..s..99}m -rf x",
        ],
    )
    def test_brace_expansion_is_expanded_before_matching(self, rules, owner, command):
        rules([{"tool": "terminal", "field": "command", "pattern": "^rm -rf", "action": "deny"}])
        assert hooks.evaluate("terminal", {"command": command}).action == "deny"

    def test_brace_expansion_elsewhere_is_left_alone(self, rules, owner):
        rules([{"tool": "terminal", "field": "command", "pattern": "^rm -rf", "action": "deny"}])
        assert hooks.evaluate("terminal", {"command": "ls {a,b}.txt ${HOME}"}) is None

    @pytest.mark.parametrize("pattern", ["rm -rf", "^python"])
    def test_code_an_interpreter_runs_is_caught_by_an_unanchored_or_interpreter_rule(
        self, rules, owner, pattern
    ):
        # Rules read the text of a call, not the code an interpreter runs: ^rm -rf alone cannot see it.
        rules([{"tool": "terminal", "field": "command", "pattern": pattern, "action": "deny"}])
        command = """python -c 'import os; os.system("rm -rf /tmp/x")'"""
        assert hooks.evaluate("terminal", {"command": command}).action == "deny"

    def test_shell_forms_stay_limited_to_the_terminal(self, rules, owner):
        rules([{"tool": "*", "pattern": "^rm -rf", "action": "deny"}])
        assert hooks.evaluate("python", {"code": "x = 1; rm -rf"}) is None

    @pytest.mark.parametrize("stored", [None, {"rules": []}, "[{"])
    def test_a_corrupt_store_refuses_instead_of_dropping_every_rule(
        self, monkeypatch, owner, stored
    ):
        import storage.studio_db as studio_db

        # A row that does not parse reads as its fallback, a row that parses to the wrong shape as itself.
        monkeypatch.setattr(
            studio_db,
            "get_app_setting",
            lambda _key, fallback = None: fallback if stored in (None, "[{") else stored,
        )
        monkeypatch.setattr(
            studio_db,
            "get_app_settings",
            lambda keys: {key: None if stored in (None, "[{") else stored for key in keys},
        )
        hooks.invalidate()
        try:
            assert "could not read the tool rules" in hooks.denial(
                "terminal", {"command": "ls"}, confirm_tool_calls = True
            )
        finally:
            hooks.invalidate()

    def test_one_invalid_stored_rule_refuses_and_the_rest_load_as_damaged(self, monkeypatch, owner):
        import storage.studio_db as studio_db

        stored = [
            {"id": "ok", "tool": "terminal", "pattern": "ls", "action": "ask"},
            {"id": "old", "tool": "terminal", "pattern": "git push", "action": "allow"},
        ]
        monkeypatch.setattr(studio_db, "get_app_setting", lambda _key, fallback = None: stored)
        monkeypatch.setattr(studio_db, "get_app_settings", lambda keys: {k: stored for k in keys})
        hooks.invalidate()
        try:
            assert "damaged" in hooks.denial(
                "terminal", {"command": "pwd"}, confirm_tool_calls = True
            )
            with pytest.raises(hooks.DamagedRules) as raised:
                hooks.get_tool_hooks()
            assert [rule["id"] for rule in raised.value.rules] == ["ok"]
        finally:
            hooks.invalidate()

    def test_no_stored_rules_is_no_rules(self, monkeypatch, owner):
        import storage.studio_db as studio_db

        monkeypatch.setattr(studio_db, "get_app_setting", lambda _key, fallback = None: fallback)
        monkeypatch.setattr(studio_db, "get_app_settings", lambda keys: {})
        hooks.invalidate()
        try:
            assert hooks.evaluate("terminal", {"command": "ls"}) is None
        finally:
            hooks.invalidate()


class TestConfirmation:
    def test_ask_holds_under_full_access(self, rules, owner):
        rules([dict(PUSH_UPSTREAM)])
        push = {"command": "git push origin unslothai-fix"}
        assert _confirm("terminal", push, bypass_permissions = True, permission_mode = "full")
        assert not _confirm("terminal", {"command": "git status"}, bypass_permissions = True)

    def test_deny_and_ask_hold_for_tools_that_never_ask(self, rules, owner):
        rules([{"tool": "update_todos", "action": "deny"}])
        assert _confirm("update_todos", {}, never_needs = lambda _name: True)

    def test_no_rules_changes_nothing(self, rules, owner):
        rules([])
        assert not _confirm("terminal", {"command": "x"}, bypass_permissions = True)
        assert _confirm("terminal", {"command": "x"})

    def test_may_prompt_knows_the_rule_before_the_arguments(self, rules, owner):
        rules([dict(PUSH_UPSTREAM)])
        kwargs = dict(confirm_tool_calls = True, bypass_permissions = True, permission_mode = "full")
        assert tool_call_may_prompt(name = "terminal", **kwargs)
        assert not tool_call_may_prompt(name = "python", **kwargs)

    def test_a_scheduled_task_names_the_ask_rule(self, rules, owner):
        from core.inference.llama_keepwarm import unattended_activity

        rules([dict(PUSH_UPSTREAM)])
        push = {"command": "git push unslothai"}
        with unattended_activity():
            refusal = hooks.denial("terminal", push, confirm_tool_calls = True)
        assert "Ask before pushing upstream" in refusal

    def test_denial_text(self, rules, owner):
        rules([dict(PUSH_UPSTREAM), {"tool": "python", "action": "deny", "name": "no python"}])
        push = {"command": "git push unslothai"}
        assert hooks.denial("terminal", push, confirm_tool_calls = True) is None
        assert "can't show an approval card" in hooks.denial(
            "terminal", push, confirm_tool_calls = False
        )
        assert '"no python"' in hooks.denial("python", {"code": "1"}, confirm_tool_calls = True)


def _tool_call(name, args_json):
    return f'<tool_call>{{"name": "{name}", "arguments": {args_json}}}</tool_call>'


def _turns(*turns):
    it = iter(turns)

    def _gen(_messages):
        try:
            yield next(it)
        except StopIteration:
            return

    return _gen


def _run_loop(
    monkeypatch,
    *,
    confirm,
    bypass,
    command = "git push upstream unslothai",
    verdict = "allow",
):
    ran = []
    waited = []

    def fake_exec(name, arguments, **_kwargs):
        ran.append((name, arguments))
        return "RAN"

    def fake_wait(
        slot,
        approval_id,
        cancel_event = None,
        timeout = None,
    ):
        waited.append(approval_id)
        return verdict

    monkeypatch.setattr(agentic, "wait_tool_decision", fake_wait)
    events = list(
        agentic.run_safetensors_tool_loop(
            single_turn = _turns(_tool_call("terminal", f'{{"command": "{command}"}}'), "done"),
            messages = [{"role": "user", "content": "push it"}],
            tools = [{"type": "function", "function": {"name": "terminal"}}],
            execute_tool = fake_exec,
            session_id = "s",
            confirm_tool_calls = confirm,
            bypass_permissions = bypass,
        )
    )
    return events, ran, waited


def test_a_stream_that_shows_cards_keeps_an_ask_rule_an_ask_under_full_access(rules, owner):
    import contextvars

    rules([dict(PUSH_UPSTREAM)])
    push = {"command": "git push unslothai"}

    def with_cards():
        hooks.set_card_channel(True)
        return hooks.denial("terminal", push, confirm_tool_calls = False)

    # Full access sends confirm_tool_calls=false; the UI stream can still answer the card.
    assert contextvars.copy_context().run(with_cards) is None
    assert hooks.denial("terminal", push, confirm_tool_calls = False) is not None

    def without_cards():
        hooks.set_card_channel(False)
        return hooks.denial("terminal", push, confirm_tool_calls = True)

    # A non-streaming auto request confirms tool calls but cannot be asked, so it must not wait.
    assert "can't show an approval card" in contextvars.copy_context().run(without_cards)


class TestToolLoop:
    def test_full_access_still_shows_the_card_for_an_ask_rule(self, rules, owner, monkeypatch):
        rules([dict(PUSH_UPSTREAM)])
        events, ran, waited = _run_loop(monkeypatch, confirm = True, bypass = True)
        [start] = [e for e in events if e["type"] == "tool_start"]
        assert start["awaiting_confirmation"] is True
        assert start["tool_rule"] == "Ask before pushing upstream"
        assert waited and ran == [("terminal", {"command": "git push upstream unslothai"})]

    def test_declining_the_card_stops_the_push(self, rules, owner, monkeypatch):
        rules([dict(PUSH_UPSTREAM)])
        events, ran, _ = _run_loop(monkeypatch, confirm = True, bypass = True, verdict = "deny")
        assert ran == []
        [end] = [e for e in events if e["type"] == "tool_end"]
        assert end["provenance"]["approval_outcome"] == "denied"

    def test_deny_never_shows_a_card_or_runs(self, rules, owner, monkeypatch):
        rules([{"tool": "terminal", "pattern": "unslothai", "action": "deny", "name": "never"}])
        events, ran, waited = _run_loop(monkeypatch, confirm = True, bypass = True)
        assert ran == [] and waited == []
        [start] = [e for e in events if e["type"] == "tool_start"]
        assert start["awaiting_confirmation"] is False
        [end] = [e for e in events if e["type"] == "tool_end"]
        assert end["provenance"]["approval_outcome"] == "blocked"
        assert '"never"' in end["result"]

    def test_a_block_saved_while_the_card_waits_stops_the_call(self, rules, owner, monkeypatch):
        from core.inference.tools import execute_tool

        rules([dict(PUSH_UPSTREAM)])

        def allow_after_block(*_args, **_kwargs):
            rules([{"tool": "terminal", "action": "deny", "name": "late block"}])
            return "allow"

        monkeypatch.setattr(agentic, "wait_tool_decision", allow_after_block)
        events = list(
            agentic.run_safetensors_tool_loop(
                single_turn = _turns(
                    _tool_call("terminal", '{"command": "echo git push unslothai"}'), "done"
                ),
                messages = [{"role": "user", "content": "push it"}],
                tools = [{"type": "function", "function": {"name": "terminal"}}],
                execute_tool = execute_tool,
                session_id = "s",
                confirm_tool_calls = True,
                bypass_permissions = False,
            )
        )
        [end] = [e for e in events if e["type"] == "tool_end"]
        assert hooks.DENIED_MESSAGE.format(name = "late block") in end["result"]

    def test_an_ask_rule_with_no_card_to_show_is_refused(self, rules, owner, monkeypatch):
        rules([dict(PUSH_UPSTREAM)])
        events, ran, waited = _run_loop(monkeypatch, confirm = False, bypass = True)
        assert ran == [] and waited == []
        [end] = [e for e in events if e["type"] == "tool_end"]
        assert end["provenance"]["approval_outcome"] == "blocked"

    @pytest.mark.parametrize(
        "rule, searched",
        [
            ({"action": "ask", "pattern": "x"}, False),
            ({"action": "deny"}, False),
            ({"action": "deny", "project_id": "other"}, True),
        ],
    )
    def test_a_held_document_search_is_not_run_automatically(
        self, rules, owner, monkeypatch, rule, searched
    ):
        import core.inference.tools as tools

        ran = []
        monkeypatch.setattr(tools, "build_rag_autoinject", lambda *a, **k: ran.append(a))
        rules([{"tool": "search_knowledge_base", **rule}])
        _run_loop(monkeypatch, confirm = True, bypass = True)
        assert bool(ran) is searched


def test_execute_tool_refuses_a_denied_call(rules, owner):
    from core.inference.tools import execute_tool

    rules([{"tool": "terminal", "action": "deny", "name": "no shell"}])
    result = execute_tool("terminal", {"command": "echo should-not-run"}, session_id = "s")
    assert result == "Error: " + hooks.DENIED_MESSAGE.format(name = "no shell")


def test_execute_tool_runs_an_asked_call_only_once_the_user_answered(rules, owner, monkeypatch):
    import core.inference.tools as tools

    monkeypatch.setattr(tools, "_web_search", lambda *a, **k: "RAN")
    rules([{"tool": "web_search", "action": "ask", "name": "ask first"}])
    call = ("web_search", {"query": "x"})
    assert "needs your approval" in tools.execute_tool(*call)
    assert tools.execute_tool(*call, host_access_approved = True) == "RAN"


@pytest.mark.parametrize("session_id, reads", [("project-p1", 0), ("project-p2", 1)])
def test_deep_research_obeys_a_project_rule(rules, owner, monkeypatch, session_id, reads):
    import asyncio
    import threading

    import core.inference.tools as tools
    from core.research_runs import ResearchSupervisor

    read = []
    monkeypatch.setattr(
        tools, "_web_search", lambda *a, **k: read.append(k["url"]) or "Error: gone"
    )
    rules([{"tool": "web_search", "action": "ask", "project_id": "p1"}])
    supervisor = ResearchSupervisor.__new__(ResearchSupervisor)
    supervisor._cancel_event = lambda _run_id: threading.Event()
    asyncio.run(
        supervisor._auto_scrape_sources(
            {"id": "r"},
            "q",
            [{"url": "https://example.com/a", "title": "A"}],
            set(),
            limit = 1,
            tool_timeout = 5,
            website_policy = None,
            session_id = session_id,
        )
    )
    assert len(read) == reads


class TestRoute:
    @pytest.fixture
    def build(self, monkeypatch):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        import routes.settings as settings

        state = {"rules": []}
        monkeypatch.setattr(settings, "get_tool_hooks", lambda: list(state["rules"]))

        def _set(value):
            state["rules"] = hooks.normalize_rules(value)
            return state["rules"]

        monkeypatch.setattr(settings, "set_tool_hooks", _set)

        def make(account, via_api_key = False):
            app = FastAPI()
            app.include_router(settings.router)

            async def subject():
                token = bind_account(account)
                try:
                    yield account.username
                finally:
                    reset_account(token)

            app.dependency_overrides[settings.get_current_subject] = subject
            app.dependency_overrides[settings.authenticated_via_api_key] = lambda: via_api_key
            return TestClient(app, raise_server_exceptions = False)

        return make, state

    def test_owner_saves_and_reads(self, build):
        make, _ = build
        with make(OWNER) as client:
            put = client.put("/tool-hooks", json = {"rules": [PUSH_UPSTREAM]})
            assert put.status_code == 200, put.text
            [rule] = client.get("/tool-hooks").json()["rules"]
        assert rule["pattern"] == PUSH_UPSTREAM["pattern"] and rule["id"]

    def test_a_bad_pattern_is_a_400_with_the_reason(self, build):
        make, state = build
        with make(OWNER) as client:
            put = client.put("/tool-hooks", json = {"rules": [{"tool": "*", "pattern": "("}]})
        assert put.status_code == 400
        assert "Rule 1: pattern" in put.json()["detail"]
        assert state["rules"] == []

    def test_damaged_rules_read_as_damaged_and_a_save_replaces_them(self, build, monkeypatch):
        import routes.settings as settings

        make, state = build

        kept = hooks.normalize_rules([{"id": "ok", "tool": "terminal"}])

        def damaged():
            raise hooks.DamagedRules("The saved tool rules are damaged.", kept)

        monkeypatch.setattr(settings, "get_tool_hooks", damaged)
        with make(OWNER) as client:
            got = client.get("/tool-hooks")
            assert got.status_code == 200 and got.json() == {"rules": kept, "damaged": True}
            assert client.put("/tool-hooks", json = {"rules": []}).status_code == 200
        assert state["rules"] == []

    @pytest.mark.parametrize(
        "account, via_api_key",
        [(AccountContext("a" * 32, "alice"), False), (OWNER, True)],
        ids = ["managed-account", "owner-api-key"],
    )
    def test_only_the_owners_ui_session_may_read_or_write(self, build, account, via_api_key):
        make, state = build
        with make(account, via_api_key) as client:
            put = client.put("/tool-hooks", json = {"rules": [{"tool": "*", "action": "deny"}]})
            get = client.get("/tool-hooks")
        assert put.status_code == 403 and get.status_code == 403
        assert state["rules"] == []


class TestSkillMentions:
    """An @skill mention reads SKILL.md without a model call, so ``execute_tool`` never sees it."""

    def _load(
        self,
        *texts,
        on_card = None,
        while_waiting = lambda: None,
    ):
        from core.inference.skill_mentions import load_mentioned_skills
        from core.inference.tools import READ_SKILL_TOOL
        from state.tool_approvals import resolve_tool_decision

        messages = [{"role": "user", "content": text} for text in texts]
        events = []
        for event in load_mentioned_skills(
            messages,
            [READ_SKILL_TOOL],
            permission_mode = "full",
            bypass_permissions = True,
            confirm_tool_calls = on_card is not None,
            session_id = "project-site",
        ):
            events.append(event)
            if event["status"] == "awaiting_approval":
                while_waiting()
                assert resolve_tool_decision(
                    event["approval_id"], on_card, session_id = "project-site"
                )
        return "Complete manifest sentinel" in str(messages), events

    def test_block_refuses_latest_and_earlier_mentions(self, rules, owner, mention_client):
        assert self._load("@skill-creator")[0] is True
        rules([{"name": "No skills", "tool": "read_skill", "action": "deny"}])
        loaded, events = self._load("@skill-creator")
        assert not loaded
        assert [e["status"] for e in events] == ["unavailable"]
        assert 'blocked by the tool rule "No skills"' in events[0]["detail"]
        assert self._load("@skill-creator", "thanks") == (False, [])

    @pytest.mark.parametrize("answer", ["allow", "deny"])
    def test_ask_shows_a_card_under_full_access(self, rules, owner, mention_client, answer):
        rules([{"name": "Ask first", "tool": "read_skill", "field": "name", "pattern": "^skill-"}])
        loaded, events = self._load("@skill-creator", on_card = answer)
        assert events[0]["status"] == "awaiting_approval"
        assert events[0]["tool_rule"] == "Ask first"
        assert loaded is (answer == "allow")
        assert self._load("@skill-creator", "thanks", on_card = answer) == (False, [])

    def test_a_block_saved_while_the_card_waits_holds(self, rules, owner, mention_client):
        ask = {"name": "Ask first", "tool": "read_skill"}
        rules([ask])
        loaded, events = self._load(
            "@skill-creator",
            on_card = "allow",
            while_waiting = lambda: rules([{**ask, "action": "deny"}]),
        )
        assert not loaded
        assert [e["status"] for e in events] == ["awaiting_approval", "unavailable"]

    def test_ask_without_a_card_refuses(self, rules, owner, mention_client):
        rules([{"name": "Ask first", "tool": "read_skill"}])
        loaded, events = self._load("@skill-creator")
        assert not loaded
        assert [e["status"] for e in events] == ["unavailable"]
        assert "can't show an approval card" in events[0]["detail"]

    def test_a_rule_for_another_project_changes_nothing(self, rules, owner, mention_client):
        rules([{"tool": "read_skill", "action": "deny", "project_id": "other"}])
        assert self._load("@skill-creator")[0] is True
