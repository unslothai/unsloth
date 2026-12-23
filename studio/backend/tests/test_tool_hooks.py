# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Owner tool rules: deny and ask hold under Full access, allow only lifts the prompt."""

import pytest

import core.inference.safetensors_agentic as agentic
import state.tool_hooks as hooks
from state.tool_policy import needs_tool_confirmation, tool_call_may_prompt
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

    def test_an_unreadable_store_adds_no_rule(self, monkeypatch, owner):
        def broken():
            raise OSError("database is locked")

        monkeypatch.setattr(hooks, "get_tool_hooks", broken)
        hooks.invalidate()
        assert hooks.evaluate("terminal", {"command": "ls"}) is None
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

    def test_an_ask_rule_with_no_card_to_show_is_refused(self, rules, owner, monkeypatch):
        rules([dict(PUSH_UPSTREAM)])
        events, ran, waited = _run_loop(monkeypatch, confirm = False, bypass = True)
        assert ran == [] and waited == []
        [end] = [e for e in events if e["type"] == "tool_end"]
        assert end["provenance"]["approval_outcome"] == "blocked"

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
    assert result == hooks.DENIED_MESSAGE.format(name = "no shell")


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
