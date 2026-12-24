# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Owner tool rules: deny and ask hold under Full access, allow only lifts the prompt."""

import pytest

import core.inference.safetensors_agentic as agentic
import state.tool_hooks as hooks
from state.tool_policy import (
    needs_tool_confirmation,
    requires_os_isolation,
    tool_call_may_prompt,
)
from utils.account_context import OWNER, AccountContext, as_api_caller, bind_account, reset_account

PUSH_UPSTREAM = {
    "name": "Ask before pushing upstream",
    "tool": "terminal",
    "field": "command",
    "pattern": r"git\s+push\b.*unslothai",
    "action": "ask",
}


@pytest.fixture
def rules(monkeypatch):
    """Rules as if saved; set them with ``rules(list)``."""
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
        assert rule["event"] == "pre_tool_use"
        assert rule["scope"] == "global" and rule["scope_value"] == ""
        assert rule["enabled"] is True and rule["id"]

    def test_bad_regex_names_the_rule(self):
        with pytest.raises(ValueError, match = "Rule 2: pattern"):
            hooks.normalize_rules([{"tool": "*"}, {"tool": "*", "pattern": "("}])

    def test_a_pattern_keeps_its_whitespace(self):
        [rule, blank] = hooks.normalize_rules([{"pattern": "^ls "}, {"pattern": "  "}])
        assert rule["pattern"] == "^ls " and blank["pattern"] == ""

    def test_a_scoped_rule_needs_its_value(self):
        with pytest.raises(ValueError, match = "scope value is required"):
            hooks.normalize_rules([{"scope": "model"}])

    def test_unknown_action_is_refused(self):
        with pytest.raises(ValueError, match = "action must be one of"):
            hooks.normalize_rules([{"action": "maybe"}])

    def test_duplicate_ids_are_split(self):
        rules = hooks.normalize_rules([{"id": "a"}, {"id": "a"}])
        assert rules[0]["id"] == "a" and rules[1]["id"] != "a"


class TestEvaluate:
    def test_deny_beats_ask_beats_allow(self, rules, owner):
        rules(
            [
                {"tool": "terminal", "action": "allow"},
                {"tool": "terminal", "pattern": "push", "action": "ask"},
                {"tool": "terminal", "pattern": "--force", "action": "deny", "name": "no force"},
            ]
        )
        assert hooks.evaluate("terminal", {"command": "ls"}).action == "allow"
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

    def test_allow_needs_every_argument_to_match(self, rules, owner):
        rules([{"tool": "python", "pattern": r"^print\(1\)$", "action": "allow"}])
        assert hooks.evaluate("python", {"code": "print(1)"}).action == "allow"
        assert hooks.evaluate("python", {"code": "x()", "ignored": "print(1)"}) is None

    @pytest.mark.parametrize("tool", ["ask_user", "connect_app"])
    def test_an_ask_rule_skips_tools_that_already_ask(self, rules, owner, tool):
        rules([{"tool": "*", "action": "ask"}])
        assert hooks.evaluate(tool, {}) is None
        rules([{"tool": "*", "action": "ask"}, {"tool": tool, "action": "deny"}])
        assert hooks.evaluate(tool, {}).action == "deny"

    @pytest.mark.parametrize(
        "stored, expected",
        [
            ("unsloth/Qwen4-35B", "unsloth/Qwen4-35B"),
            ("external::conn-1::org%2Fgpt-x", "org/gpt-x"),
            ("", None),
        ],
    )
    def test_the_chat_model_is_the_id_the_loops_use(self, monkeypatch, stored, expected):
        from storage import studio_db

        monkeypatch.setattr(studio_db, "get_chat_thread", lambda _id: {"modelId": stored})
        assert hooks.chat_model("t") == expected
        assert hooks.chat_model(None) is None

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

    def test_model_scope(self, rules, owner):
        rules([{"tool": "*", "action": "deny", "scope": "model", "scope_value": "*qwen4*"}])
        assert hooks.evaluate("terminal", {}, model = "unsloth/Qwen4-35B-A3B-GGUF").action == "deny"
        assert hooks.evaluate("terminal", {}, model = "gemma-4") is None
        assert hooks.evaluate("terminal", {}) is None

    def test_project_scope_matches_the_project_session(self, rules, owner):
        rules([{"tool": "*", "action": "deny", "scope": "project", "scope_value": "p1"}])
        assert hooks.evaluate("terminal", {}, session_id = "project-p1").action == "deny"
        assert hooks.evaluate("terminal", {}, session_id = "project-p2", thread_id = "t") is None

    @pytest.mark.parametrize(
        "account, api",
        [(AccountContext("a" * 32, "alice"), False), (OWNER, True)],
        ids = ["managed-account", "owner-api-key"],
    )
    def test_allow_is_the_owners_console_only(self, rules, account, api):
        rules([{"tool": "*", "action": "allow"}, {"tool": "python", "action": "deny"}])
        token = bind_account(as_api_caller(account) if api else account)
        try:
            assert hooks.evaluate("terminal", {}) is None
            assert hooks.evaluate("python", {}).action == "deny"
        finally:
            reset_account(token)

    def test_an_unreadable_store_refuses_until_it_reads_again(self, monkeypatch, owner):
        def broken():
            raise OSError("database is locked")

        monkeypatch.setattr(hooks, "get_tool_hooks", broken)
        hooks.invalidate()
        assert hooks.may_gate("terminal")
        refusal = hooks.denial("terminal", {"command": "ls"}, confirm_tool_calls = True)
        assert "could not read the tool rules" in refusal
        monkeypatch.setattr(hooks, "get_tool_hooks", lambda: [])
        assert hooks.evaluate("terminal", {"command": "ls"}) is None
        hooks.invalidate()

    @pytest.mark.parametrize(
        "command, allowed",
        [
            ("git status", True),
            ("git status -s 2>&1", True),
            ("git status > /dev/null && git status -s", True),
            ("git status; rm -rf ~/x", False),
            ("git status && rm x", False),
            ("git status | sh", False),
            ("git status & rm x", False),
            ("git status\nrm x", False),
            ("git status $(rm x)", False),
            ("git status `rm x`", False),
            ("git status <(rm x)", False),
            ("git status > ~/.bashrc", False),
            ("git status;(rm x)", False),
            ("git status()(touch x);git status", False),
            ("git status(){ touch x;};git status", False),
            ("git status $HOME/src", True),
            (r"git status ${p:=$'\x24\x28touch x\x29'} ${p@P}", False),
        ],
    )
    def test_allow_covers_every_command_in_the_line(self, rules, owner, command, allowed):
        rules([{"tool": "terminal", "pattern": "^git status", "action": "allow"}])
        assert (hooks.evaluate("terminal", {"command": command}) is not None) is allowed

    def test_a_long_argument_is_matched_to_its_end(self, rules, owner):
        code = "#" * 300_000 + "\nimport shutil"
        rules([{"tool": "python", "field": "code", "pattern": "^#.*$", "action": "allow"}])
        assert hooks.evaluate("python", {"code": code}) is None
        rules([{"tool": "python", "pattern": "import shutil", "action": "deny"}])
        assert hooks.evaluate("python", {"code": code}).action == "deny"

    def test_an_allow_pattern_reads_only_the_command(self, rules, owner):
        rules([{"tool": "terminal", "pattern": "^git status", "action": "allow"}])
        assert hooks.evaluate("terminal", {"command": "rm x", "note": "git status"}) is None

    @pytest.mark.parametrize("action, matched", [("deny", True), ("ask", True), ("allow", False)])
    def test_a_slow_pattern_is_cut_off_on_the_safe_side(self, rules, owner, action, matched):
        import time

        pytest.importorskip("regex")
        rules([{"tool": "python", "pattern": r"(a|aa)+$", "action": action}])
        started = time.monotonic()
        verdict = hooks.evaluate("python", {"code": "a" * 60 + "!"})
        assert (verdict is not None) is matched
        assert time.monotonic() - started < 5


class TestConfirmation:
    def test_ask_holds_under_full_access(self, rules, owner):
        rules([dict(PUSH_UPSTREAM)])
        push = {"command": "git push origin unslothai-fix"}
        assert _confirm("terminal", push, bypass_permissions = True, permission_mode = "full")
        assert not _confirm("terminal", {"command": "git status"}, bypass_permissions = True)

    def test_deny_and_ask_hold_for_tools_that_never_ask(self, rules, owner):
        rules([{"tool": "update_todos", "action": "deny"}])
        assert _confirm("update_todos", {}, never_needs = lambda _name: True)

    def test_allow_lifts_the_ask_mode_prompt(self, rules, owner):
        assert _confirm("terminal", {"command": "ls"})
        rules([{"tool": "terminal", "pattern": "^ls\\b", "action": "allow"}])
        assert not _confirm("terminal", {"command": "ls -la"})
        assert _confirm("terminal", {"command": "rm -rf build"})

    def test_allow_does_not_lift_a_desktop_ask(self, rules, owner, monkeypatch):
        from core.inference.computer_use import policy as computer_policy

        monkeypatch.setattr(computer_policy, "needs_confirmation", lambda *_: True)
        rules([{"tool": "*", "action": "allow"}])
        assert _confirm("computer", {"action": "left_click"}, permission_mode = "auto")

    def test_no_rules_changes_nothing(self, rules, owner):
        rules([])
        assert not _confirm("terminal", {"command": "x"}, bypass_permissions = True)
        assert _confirm("terminal", {"command": "x"})

    def test_may_prompt_knows_the_rule_before_the_arguments(self, rules, owner):
        rules([dict(PUSH_UPSTREAM)])
        kwargs = dict(confirm_tool_calls = True, bypass_permissions = True, permission_mode = "full")
        assert tool_call_may_prompt(name = "terminal", **kwargs)
        assert not tool_call_may_prompt(name = "python", **kwargs)

    @pytest.mark.parametrize("isolated", [True, False])
    def test_allow_in_off_mode_needs_isolation_only_where_the_host_has_it(
        self, rules, owner, monkeypatch, isolated
    ):
        import core.inference.os_sandbox as os_sandbox
        import core.inference.tools as tools

        monkeypatch.setattr(os_sandbox, "cached_tool_isolation", lambda _name: isolated)
        monkeypatch.setattr(tools, "workdir_scan_overran", lambda _session: False)
        call = dict(
            confirm_tool_calls = True,
            bypass_permissions = False,
            permission_mode = "off",
            name = "terminal",
            arguments = {"command": "git push"},
            is_high_risk = lambda *_: True,
        )
        rules([])
        assert needs_tool_confirmation(**call) is not isolated
        assert requires_os_isolation(prompted = False, **call)
        rules([{"tool": "terminal", "pattern": "^git push", "action": "allow"}])
        assert not needs_tool_confirmation(**call)
        assert requires_os_isolation(prompted = False, **call) is isolated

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
            model = "unsloth/Qwen4-35B-A3B-GGUF",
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

    def test_a_model_block_saved_while_the_card_waits_stops_the_call(
        self, rules, owner, monkeypatch
    ):
        from core.inference.tools import execute_tool

        rules([dict(PUSH_UPSTREAM)])

        def allow_after_block(*_args, **_kwargs):
            rules(
                [
                    {
                        "tool": "terminal",
                        "action": "deny",
                        "name": "late block",
                        "scope": "model",
                        "scope_value": "*qwen4*",
                    }
                ]
            )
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
                model = "unsloth/Qwen4-35B-A3B-GGUF",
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
            ({"action": "allow"}, True),
            ({"action": "deny", "scope": "model", "scope_value": "*gemma*"}, True),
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

    def test_a_model_scoped_rule_follows_the_loaded_model(self, rules, owner, monkeypatch):
        rules([{"tool": "terminal", "action": "deny", "scope": "model", "scope_value": "*gemma*"}])
        _, ran, _ = _run_loop(monkeypatch, confirm = True, bypass = True)
        assert ran
        rules([{"tool": "terminal", "action": "deny", "scope": "model", "scope_value": "*qwen4*"}])
        _, ran, _ = _run_loop(monkeypatch, confirm = True, bypass = True)
        assert ran == []


def test_execute_tool_refuses_a_denied_call(rules, owner):
    from core.inference.tools import execute_tool

    rules([{"tool": "terminal", "action": "deny", "name": "no shell"}])
    result = execute_tool("terminal", {"command": "echo should-not-run"}, session_id = "s")
    assert result == "Error: " + hooks.DENIED_MESSAGE.format(name = "no shell")


@pytest.mark.parametrize(
    "inference, expected",
    [
        (
            {"model": "external::p::gpt-5", "externalModel": "gpt-5", "providerType": "openai"},
            "gpt-5",
        ),
        ({"model": "Qwen4-35B"}, "Qwen4-35B"),
        ({}, "fallback"),
    ],
)
def test_a_research_run_is_scoped_to_the_model_that_answers_it(inference, expected):
    from core.research_runs import _run_model
    assert _run_model({"config": {"inferenceRequest": inference, "model": "fallback"}}) == expected


@pytest.mark.parametrize(
    "rule",
    [
        {"action": "ask"},
        {"action": "deny", "scope": "model", "scope_value": "*qwen4*"},
        {"action": "deny", "scope": "project", "scope_value": "p1"},
    ],
    ids = ["ask", "model", "project"],
)
def test_a_cardless_run_refuses_ask_and_scoped_rules(rules, owner, rule):
    rules([{"tool": "web_search", **rule}])
    call = ("web_search", {"query": "x"})
    assert hooks.execution_refusal(*call) is None
    with hooks.cardless_run(model = "Qwen4-35B", session_id = "project-p1", thread_id = "t"):
        assert "nothing ran" in hooks.execution_refusal(*call)
    assert hooks.execution_refusal(*call) is None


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

    @pytest.mark.parametrize(
        "account, via_api_key",
        [(AccountContext("a" * 32, "alice"), False), (OWNER, True)],
        ids = ["managed-account", "owner-api-key"],
    )
    def test_only_the_owners_ui_session_may_read_or_write(self, build, account, via_api_key):
        make, state = build
        with make(account, via_api_key) as client:
            put = client.put("/tool-hooks", json = {"rules": [{"tool": "*", "action": "allow"}]})
            get = client.get("/tool-hooks")
        assert put.status_code == 403 and get.status_code == 403
        assert state["rules"] == []
