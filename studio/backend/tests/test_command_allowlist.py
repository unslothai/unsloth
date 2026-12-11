# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The terminal command allowlist: segment-wise matching that fails closed, and the gate it short-circuits."""

import pytest

from core.inference import command_allowlist
from state import tool_policy


@pytest.fixture(autouse = True)
def stored_settings(monkeypatch):
    """An in-memory app_settings store; every test starts with an empty allowlist."""
    from storage import studio_db

    box: dict = {}
    monkeypatch.setattr(
        studio_db, "get_app_settings", lambda keys: {k: box[k] for k in keys if k in box}
    )
    monkeypatch.setattr(
        studio_db,
        "upsert_app_settings",
        lambda settings, *, read_back = True: box.update(settings) or settings,
    )
    command_allowlist.invalidate_allowlist_cache()
    yield box
    command_allowlist.invalidate_allowlist_cache()


# --- entry validation ---------------------------------------------------------------


def test_entries_are_normalized_deduplicated_and_capped():
    assert command_allowlist.normalize_entries(["  git   status ", "git status", "npm test"]) == [
        "git status",
        "npm test",
    ]
    with pytest.raises(ValueError):
        command_allowlist.normalize_entries(["ls; rm -rf ~"])
    # Backslashes are storable: a quoted Windows path on the command side keeps them.
    assert command_allowlist.normalize_entries([r"C:\Users\me\tool.exe"]) == [
        r"C:\Users\me\tool.exe"
    ]
    with pytest.raises(ValueError):
        command_allowlist.normalize_entries([42])
    many = [f"cmd{i}" for i in range(command_allowlist.MAX_COMMAND_ALLOWLIST_ENTRIES + 1)]
    with pytest.raises(ValueError):
        command_allowlist.normalize_entries(many)


def test_entries_that_could_never_match_are_refused():
    # A backtick or `$(` fails closed on the command side, so an entry holding one is dead.
    for dead in ("git `x`", "echo $(y)"):
        with pytest.raises(ValueError):
            command_allowlist.normalize_entries([dead])
    # Parens and bare variables are fine: they can match argument positions. Quotes are not —
    # shlex strips them from the command side, so test_quoted_entries_are_refused pins that.
    assert command_allowlist.normalize_entries(["git log $REF", "git commit -m (wip)"]) == [
        "git log $REF",
        "git commit -m (wip)",
    ]


def test_a_transient_store_error_does_not_poison_the_cache(stored_settings, monkeypatch):
    """A locked-database blip must not leave [] cached forever — and the next add must then
    read the real row instead of overwriting it with itself."""
    from storage import studio_db

    stored_settings[command_allowlist.SETTING_KEY] = ["git", "npm test"]
    command_allowlist.invalidate_allowlist_cache()
    real = studio_db.get_app_settings
    calls = {"n": 0}

    def flaky(keys):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("database is locked")
        return real(keys)

    monkeypatch.setattr(studio_db, "get_app_settings", flaky)
    assert command_allowlist.get_allowlist() == []  # this call fails closed...
    # ...but nothing was cached, so the add sees the true row and appends to it.
    assert command_allowlist.add_command("ls") == ["git", "npm test", "ls"]


def test_add_and_remove_commands_round_trip(stored_settings):
    assert command_allowlist.add_command("  git   status ") == ["git status"]
    # A duplicate under different spacing or case is a no-op, not a second entry.
    assert command_allowlist.add_command("GIT STATUS") == ["git status"]
    assert command_allowlist.get_allowlist() == ["git status"]
    assert command_allowlist.remove_command(" git  Status ") == []
    assert command_allowlist.get_allowlist() == []


# A wrapped command runs under ITS head: `sudo git status` is sudo, not git.
_LITERAL_BACKTICK = "git commit -m " + chr(92) + chr(96)


def test_only_the_command_word_matches_a_wrapped_head_does_not():
    assert not command_allowlist.command_is_allowed("sudo git status", allowlist = ["git"])
    assert not command_allowlist.command_is_allowed('bash -c "git status"', allowlist = ["git"])
    # An inert env prefix is not a wrapper: the head still runs.
    assert command_allowlist.command_is_allowed("CI=1 git status", allowlist = ["git"])


def test_a_literal_escaped_backtick_still_asks():
    # bash would run no code there, but reading it back takes real parsing; fail closed.
    assert not command_allowlist.command_is_allowed(_LITERAL_BACKTICK, allowlist = ["git"])


def test_only_known_inert_env_prefixes_are_skipped():
    inert = ["git"]
    for command in (
        "DEBUG=1 git status",
        "LC_ALL=C git log",
        "CI=1 git status",
        "ci=1 git status",
    ):
        assert command_allowlist.command_is_allowed(command, allowlist = inert), command
    # Everything else may load code before the head runs, so it fails closed.
    for prefix in (
        "GIT_PAGER=sh",
        "GIT_SSH_COMMAND=sh",
        "GCONV_PATH=/tmp/x",
        'JAVA_TOOL_OPTIONS="-agentlib:x"',
        'NODE_OPTIONS="--require /tmp/x.js"',
        "LD_AUDIT=/tmp/audit.so",
        "LD_PRELOAD=/tmp/evil.so",
        "BASH_ENV=/tmp/rc",
        "IFS=$'\\t'",
        "PYTHONHOME=/tmp/py",
        "RUBYOPT=--require=/tmp/x.rb",
        "PERL5OPT=-M/tmp/x",
        "RUBYLIB=/tmp/lib",
        "DYLD_INSERT_LIBRARIES=/tmp/evil.dylib",
        "PATH=.",
    ):
        assert not command_allowlist.command_is_allowed(
            f"{prefix} git status", allowlist = inert
        ), prefix


def test_fdup_redirections_glue_back_into_one_segment():
    # `2>&1` reaches shlex as "2>", "&", "1"; without the glue it reads as a second command.
    assert command_allowlist.command_is_allowed("git status 2>&1", allowlist = ["git"])
    assert command_allowlist.command_is_allowed("git log 2>&1 | wc -l", allowlist = ["git", "wc"])
    # A bare backgrounding & must NOT glue: the second half still has to match.
    assert not command_allowlist.command_is_allowed("git status & whoami", allowlist = ["git"])


def test_a_prefixed_entry_matches_only_its_own_form():
    entries = command_allowlist.normalize_entries(["CI=1 npm test"])
    assert entries == ["CI=1 npm test"]
    # The exact form the user trusted runs unasked...
    assert command_allowlist.command_is_allowed("CI=1 npm test", allowlist = entries)
    # ...bare `npm test` is a different, untrusted form and still prompts.
    assert not command_allowlist.command_is_allowed("npm test", allowlist = entries)


def test_quoted_entries_are_refused_as_dead_on_arrival():
    with pytest.raises(ValueError):
        command_allowlist.normalize_entries(['git commit -m "x"'])
    with pytest.raises(ValueError):
        command_allowlist.normalize_entries(["git log 'a'"])


def test_unicode_whitespace_normalizes_on_the_entry_side_only():
    # str.split() folds NBSP into a plain space, so the entry stays live...
    assert command_allowlist.normalize_entries(["git\u00a0status"]) == ["git status"]
    # ...while an NBSP inside the COMMAND is not shlex whitespace: it fails closed.
    assert not command_allowlist.command_is_allowed("git\u00a0status", allowlist = ["git"])


def test_a_headless_entry_is_refused_rather_than_stored_as_a_wildcard():
    # `CI=1` alone has no command word; as an entry it would let every CI=1-prefixed command,
    # rm -rf included, through the raw-text comparison.
    for headless in ("CI=1", "DEBUG=", "FOO=1 BAR=2"):
        with pytest.raises(ValueError):
            command_allowlist.normalize_entries([headless])
    assert not command_allowlist.command_is_allowed("CI=1 rm -rf /", allowlist = ["CI=1"])


def test_a_non_inert_prefix_entry_works_verbatim_and_covers_nothing_else():
    entries = command_allowlist.normalize_entries(["FOO=1 git status"])
    assert entries == ["FOO=1 git status"]
    # The exact prefix form is honored...
    assert command_allowlist.command_is_allowed("FOO=1 git status", allowlist = entries)
    # ...a different value for the same variable is not, and neither is the bare head.
    assert not command_allowlist.command_is_allowed("FOO=2 git status", allowlist = entries)
    assert not command_allowlist.command_is_allowed("git status", allowlist = entries)


def test_an_add_during_a_read_failure_does_not_truncate_the_row(stored_settings, monkeypatch):
    from storage import studio_db

    stored_settings[command_allowlist.SETTING_KEY] = ["git", "npm test"]
    command_allowlist.invalidate_allowlist_cache()

    def always_locked(keys):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(studio_db, "get_app_settings", always_locked)
    with pytest.raises(ValueError):
        command_allowlist.add_command("ls")
    # The row survived: the add aborted instead of saving over a stale empty read.
    assert stored_settings[command_allowlist.SETTING_KEY] == ["git", "npm test"]


def test_redirections_are_argument_text_under_a_trusted_head():
    # `entries are honored exactly as written` includes where they point; pinned so the
    # behavior is a decision, not an accident.
    assert command_allowlist.command_is_allowed("git log > out.txt", allowlist = ["git"])
    assert command_allowlist.command_is_allowed("git log >> out.txt 2>&1", allowlist = ["git"])


def test_the_scan_cap_boundary_is_exact():
    at_cap = "git " + "a" * (command_allowlist._MAX_COMMAND_SCAN_CHARS - 4)
    assert len(at_cap) == command_allowlist._MAX_COMMAND_SCAN_CHARS
    assert command_allowlist.command_is_allowed(at_cap, allowlist = ["git"])
    assert not command_allowlist.command_is_allowed(at_cap + "a", allowlist = ["git"])


def test_the_terminal_tool_schema_exposes_nothing_but_command():
    # The gate screens arguments["command"] only; if the tool ever grows an env/cwd/shell-style
    # parameter, this test is where the blind spot gets noticed.
    from core.inference.tools import TERMINAL_TOOL
    properties = TERMINAL_TOOL["function"]["parameters"]["properties"]
    assert set(properties) == {"command"}


def test_a_gate_call_without_a_command_asks(stored_settings):
    command_allowlist.add_command("git status")
    for arguments in ({}, None, {"command": 42}):
        assert tool_policy.needs_tool_confirmation(
            confirm_tool_calls = True,
            bypass_permissions = False,
            permission_mode = "ask",
            name = "terminal",
            arguments = arguments if arguments is not None else {},
        )


def test_compounds_without_spaces_around_separators_still_split():
    # The gate's whole safety rests on shlex splitting `;`/`&`/`|` inside words too; every
    # other compound case has spaces around the separator, so pin the no-space forms.
    assert not command_allowlist.command_is_allowed("git status;rm -rf ~", allowlist = ["git"])
    assert not command_allowlist.command_is_allowed("ls&&whoami", allowlist = ["ls"])
    assert not command_allowlist.command_is_allowed("git log|wc -l", allowlist = ["git"])
    # Both halves listed: the compound is exactly what it looks like.
    assert command_allowlist.command_is_allowed("git status;git log", allowlist = ["git"])


def test_trusting_a_runner_head_trusts_its_code_too():
    # "Entries are honored exactly as written" made visible: allowing python means the
    # os.system() inside its -c string, quoted or not.
    assert command_allowlist.command_is_allowed(
        # repr() supplies the double quotes bash would see around the -c program.
        "python -c " + repr("import os;os.system('rm -rf /')"),
        allowlist = ["python"],
    )
    # git is the entry people add most: `-c core.pager=` runs a program too, and that trust
    # is the documented bargain of "allowing git trusts git entirely".
    assert command_allowlist.command_is_allowed('git -c core.pager="sh -i" log', allowlist = ["git"])


def test_backslash_paths_match_quoted_forms_and_fail_closed_otherwise():
    # shlex-posix consumes UNQUOTED backslashes, so that command form can never equal an
    # entry; it prompts (fail closed) rather than matching something unintended.
    assert not command_allowlist.command_is_allowed(
        r"C:\Users\me\tool.exe arg", allowlist = ["C:/Users/me/tool.exe"]
    )
    # A quoted path keeps its backslashes through shlex and matches the same-shaped entry —
    # the reason entries may contain them at all.
    assert command_allowlist.command_is_allowed(
        'type "C:\\notes.txt"', allowlist = ["type C:\\notes.txt"]
    )


def test_the_gate_never_consults_the_allowlist_when_already_permitted(stored_settings, monkeypatch):
    from core.inference import command_allowlist as ca

    calls: list = []
    real = ca.command_is_allowed

    def spy(command, **kwargs):
        calls.append(command)
        return real(command, **kwargs)

    monkeypatch.setattr(ca, "command_is_allowed", spy)
    common = dict(
        confirm_tool_calls = True, bypass_permissions = False, permission_mode = "ask", name = "terminal"
    )
    tool_policy.needs_tool_confirmation(arguments = {"command": "git status"}, **common)
    assert calls == ["git status"], "an ask-mode terminal call must consult the list"
    # Full/bypass and a disarmed gate return before the matcher exists to be asked.
    for overrides in (
        {"bypass_permissions": True, "permission_mode": "full"},
        {"confirm_tool_calls": False},
    ):
        tool_policy.needs_tool_confirmation(
            arguments = {"command": "rm -rf /"}, **{**common, **overrides}
        )
    assert calls == ["git status"]


def test_word_boundary_holds():
    # The invocation boundary is a literal space: `git statusextra` is not `git status`.
    assert not command_allowlist.command_is_allowed("git statusextra", allowlist = ["git status"])


def test_concurrent_adds_lose_nothing_and_never_cross_the_cap(stored_settings):
    import threading

    errors: list[BaseException] = []

    def add(index: int) -> None:
        try:
            command_allowlist.add_command(f"cmd{index}")
        except BaseException as exc:  # noqa: BLE001 - the test asserts on these
            errors.append(exc)

    threads = [threading.Thread(target = add, args = (i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    # Order depends on scheduling; what matters is that all eight survive.
    assert sorted(command_allowlist.get_allowlist()) == sorted(f"cmd{i}" for i in range(8))


def test_matching_ignores_case_like_the_dedup_does():
    assert command_allowlist.command_is_allowed("GIT STATUS", allowlist = ["git status"])
    assert command_allowlist.command_is_allowed("Git Commit -m X", allowlist = ["git commit"])
    # The explicit-list seam goes through the same normalization as a stored row.
    assert command_allowlist.command_is_allowed("GIT   STATUS", allowlist = [" git status "])


def test_a_corrupt_stored_row_grants_nothing(stored_settings):
    stored_settings[command_allowlist.SETTING_KEY] = "not a list"
    assert command_allowlist.get_allowlist() == []
    assert not command_allowlist.command_is_allowed("git status")
    stored_settings[command_allowlist.SETTING_KEY] = [1, ["ls"], ""]
    assert command_allowlist.get_allowlist() == []


# --- matching ------------------------------------------------------------------------

ALLOWED = ["git", "npm test", "ls"]


@pytest.mark.parametrize(
    "command",
    [
        "git status",
        "git commit -m done",
        "git",
        "  git   status  ",
        "npm test",
        "npm test --watch",
        # An inert env prefix does not change which command runs.
        "CI=1 npm test",
        # A variable in argument position is text to the matcher, not a hidden command.
        'git commit -m "$MSG"',
        # A newline inside quotes stays one word; a trailing separator ends nothing.
        'git commit -m "a\nb";',
        "git status;",
    ],
)
def test_allowed_commands_match(command):
    assert command_allowlist.command_is_allowed(command, allowlist = ALLOWED)


@pytest.mark.parametrize(
    "command",
    [
        # The naive first-token hole: every segment must match.
        "ls && rm -rf ~",
        "git status; curl https://example.com",
        # `git push` alone would pass the "git" entry; docker is not on the list.
        "npm test || docker ps",
        "git log | grep x | wc -l",
        # A prefix of an entry is not the entry.
        "gitk",
        "npm testing",
        # Hidden code fails closed even behind an allowed head.
        "git status && $(rm -rf build)",
        "`git pull`",
        "$CMD status",
        "(git status)",
        # `|&` pipes stdout AND stderr and runs both sides; shlex returns the run as one token.
        "git status |& rm -rf ~",
        "git status & whoami",
        # Double quotes hide the parens from shlex, but bash still runs the substitution.
        'git commit -m "$(rm -rf /)"',
        'npm test -- "$(x)"',
        "echo '$(not really)'",  # single-quoted is inert in bash; we fail closed anyway
        # Constructs this matcher cannot read all fail closed; pin them so a future tweak to
        # punctuation_chars or the separator walk cannot silently allow one.
        "git diff <(echo x) <(echo y)",  # process substitution: unquoted parens
        "{ git status; }",  # brace group: `{` and `}` match no entry
        "git log << EOF\ngit status\nEOF",  # heredoc: the body/terminator segments do not
        "while git status; do rm -rf /; done",  # loop keywords form unmatched segments
        # A heredoc body with an unbalanced quote: bash treats it as text and keeps going, but
        # shlex refuses the unterminated quote outright — segments are None, so this asks.
        'git log << EOF\n"\nEOF\nwhoami',
        # An escaped quote does not open quoting in bash; if the mask desynced here it would
        # swallow the real `;` and let the rm segment hide under the git head.
        'git status " ; rm -rf /',
        "git log 'a\"b' ; rm -rf /",
        "git log ' ; touch /tmp/pwned",
        # A backtick anywhere is a live substitution, even inside an allowed head's arguments.
        "git commit -m `rm -rf /`",
        'git commit -m "`whoami`"',
        "FOO=`x` git status",
        # Unsafe env prefixes load code before the command runs.
        "LD_PRELOAD=/tmp/evil.so git status",
        "PATH=. ls",
        # Unreadable input fails closed.
        "",
        "   ",
        'git status "',
        None,
        42,
    ],
)
def test_everything_else_asks(command):
    assert not command_allowlist.command_is_allowed(command, allowlist = ALLOWED)


def test_a_quoted_operator_is_word_text_not_a_separator():
    # The `;` inside quotes is message text, not a second command: one allowed git call.
    assert command_allowlist.command_is_allowed('git commit -m "a;b"', allowlist = ["git"])
    # A real separator still splits: the quoted half alone would pass, the compound must not.
    assert not command_allowlist.command_is_allowed(
        'git commit -m "a;b"; rm -rf ~', allowlist = ["git"]
    )


def test_newlines_separate_commands_like_bash():
    assert command_allowlist.command_is_allowed("git status\ngit log", allowlist = ["git"])
    assert not command_allowlist.command_is_allowed("git status\nrm x", allowlist = ["git"])


def test_an_empty_or_absent_list_allows_nothing():
    assert not command_allowlist.command_is_allowed("git status")
    assert not command_allowlist.command_is_allowed("git status", allowlist = [])


# --- the gate itself ------------------------------------------------------------------


def _ask(mode, arguments):
    return tool_policy.needs_tool_confirmation(
        confirm_tool_calls = True,
        bypass_permissions = False,
        permission_mode = mode,
        name = "terminal",
        arguments = arguments,
    )


def test_ask_mode_runs_an_allowed_command_without_asking(stored_settings):
    command_allowlist.add_command("rm -rf build")
    # `rm -rf` is destructive: the built-in classifier would ask. The user's word beats it.
    assert not _ask("ask", {"command": "rm -rf build"})
    assert _ask("ask", {"command": "rm -rf dist && make install"})


def test_auto_mode_the_allowlist_extends_what_is_provably_safe(stored_settings):
    command_allowlist.add_command("git commit")
    # A mutating command the read-only classifier cannot prove safe now runs unasked.
    assert not _ask("auto", {"command": "git commit -m wip"})
    # Not on the list: a destructive command still asks, as the built-in classifier decides.
    assert _ask("auto", {"command": "rm -rf dist"})


def test_the_allowlist_never_touches_other_tools(stored_settings):
    command_allowlist.add_command("rm")

    # A python call is screened by its own classifier, never by the terminal's list.
    assert tool_policy.needs_tool_confirmation(
        confirm_tool_calls = True,
        bypass_permissions = False,
        permission_mode = "ask",
        name = "python",
        arguments = {"code": "import os; os.system('rm -rf /')"},
    )


def test_off_mode_listed_commands_skip_the_prompt_but_not_isolation(stored_settings):
    command_allowlist.add_command("rm -rf build")

    # The prompt is skipped...
    assert not _ask("off", {"command": "rm -rf build"})
    # ...while the isolation demand is unchanged: required at High, not demanded at Low.
    for level, isolated in (("high", True), ("low", False)):
        assert (
            tool_policy.requires_os_isolation(
                confirm_tool_calls = True,
                bypass_permissions = False,
                permission_mode = "off",
                name = "terminal",
                arguments = {"command": "rm -rf build"},
                prompted = False,
                sandbox_level = level,
            )
            is isolated
        )


def test_off_mode_still_asks_for_unlisted_commands(monkeypatch, stored_settings):
    from core.inference import os_sandbox

    # Not OS-isolated in this stub: off mode falls back to the risk classifier.
    monkeypatch.setattr(os_sandbox, "cached_tool_isolation", lambda name: False)
    command_allowlist.add_command("rm -rf build")
    assert not _ask("off", {"command": "rm -rf build"})
    assert _ask("off", {"command": "rm -rf dist"})


def test_bypass_and_disarmed_gates_are_unaffected(stored_settings):
    command_allowlist.add_command("git status")
    assert not tool_policy.needs_tool_confirmation(
        confirm_tool_calls = True,
        bypass_permissions = True,
        permission_mode = "full",
        name = "terminal",
        arguments = {"command": "anything"},
    )
    assert not tool_policy.needs_tool_confirmation(
        confirm_tool_calls = False,
        bypass_permissions = False,
        permission_mode = "ask",
        name = "terminal",
        arguments = {"command": "rm -rf /"},
    )


# --- routes ---------------------------------------------------------------------------


@pytest.fixture
def client(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from auth.authentication import get_current_subject
    from routes.command_allowlist import router

    app = FastAPI()
    app.include_router(router, prefix = "/api/command-allowlist")
    assert TestClient(app).get("/api/command-allowlist").status_code in (401, 403)
    app.dependency_overrides[get_current_subject] = lambda: "owner"
    return TestClient(app)


def test_non_owners_get_403_on_every_route(client, monkeypatch):
    from utils import account_context

    class NotOwner:
        is_owner = False

    monkeypatch.setattr(account_context, "current_account", lambda: NotOwner())
    assert client.get("/api/command-allowlist").status_code == 403
    added = client.post("/api/command-allowlist", json = {"command": "git"})
    assert added.status_code == 403
    removed = client.delete("/api/command-allowlist", params = {"command": "git"})
    assert removed.status_code == 403


def test_a_store_failure_on_add_is_a_retryable_server_error(client, monkeypatch):
    from storage import studio_db

    def locked(keys):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(studio_db, "get_app_settings", locked)
    response = client.post("/api/command-allowlist", json = {"command": "git"})
    assert response.status_code == 503


def test_the_allowlist_routes(client):
    listed = client.get("/api/command-allowlist")
    assert listed.status_code == 200 and listed.json() == {"commands": []}
    added = client.post("/api/command-allowlist", json = {"command": "git status"})
    assert added.status_code == 200 and added.json()["commands"] == ["git status"]
    duplicate = client.post("/api/command-allowlist", json = {"command": " GIT   STATUS "})
    assert duplicate.status_code == 200 and duplicate.json()["commands"] == ["git status"]
    compound = client.post("/api/command-allowlist", json = {"command": "ls; rm x"})
    assert compound.status_code == 400
    blank = client.post("/api/command-allowlist", json = {"command": "   "})
    assert blank.status_code == 400
    empty = client.post("/api/command-allowlist", json = {"command": ""})
    assert empty.status_code == 422
    assert client.get("/api/command-allowlist").json()["commands"] == ["git status"]
    removed = client.delete("/api/command-allowlist", params = {"command": "Git Status"})
    assert removed.status_code == 200 and removed.json()["commands"] == []
    # Removing an entry that is not listed is a no-op, not an error and not a rewrite.
    noop = client.delete("/api/command-allowlist", params = {"command": "never-listed"})
    assert noop.status_code == 200 and noop.json()["commands"] == []
    # A backslash entry stores fine: quoted command paths preserve their backslashes.
    added_backslash = client.post(
        "/api/command-allowlist", json = {"command": "C:\\Users\\me\\tool.exe"}
    )
    assert added_backslash.status_code == 200
    assert added_backslash.json()["commands"] == ["C:\\Users\\me\\tool.exe"]
