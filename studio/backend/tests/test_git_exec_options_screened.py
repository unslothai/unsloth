# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json

import pytest

from core.inference import tools

_CARRIERS = [
    'git ls-remote --upload-pa="{}" test',
    "git ls-remote --upload-pack '{}' test",
    "git ls-remote --exec='{}' test",
    "git clone -u '{}' src dst",
    "git -C repo clone -u '{}' src dst",
    "git push --receive-pack='{}' origin main",
    "git rebase -x '{}' main",
    "git -c alias.x='!{}' x",
    "git -c core.sshCommand='{}' ls-remote ssh://a/b",
    "git -c core.pager='{}' log",
    "git clone -c core.sshCommand='{}' ssh://a/b dst",
    "git clone --config core.sshCommand='{}' ssh://a/b dst",
    "git clone --config=core.sshCommand='{}' ssh://a/b dst",
    "git rebase -x'{}' main",
    "git difftool -y -x '{}' HEAD",
    "git difftool --extcmd='{}' HEAD",
    "GIT_SSH_COMMAND='{}' git fetch",
    "env GIT_PAGER='{}' git -p log",
    "export GIT_EXTERNAL_DIFF='{}'; git diff",
    "git -c protocol.ext.allow=always ls-remote 'ext::{}'",
    "cd repo && /usr/bin/git fetch --upload-pack='{}'",
    "X=1 timeout 5 git fetch --upload-pack='{}'",
    "if ! 2> log git fetch --upload-pack='{}'; then :; fi",
    "find . -maxdepth 1 -exec git ls-remote --upload-pack='{}' x +",
]


@pytest.mark.parametrize("carrier", _CARRIERS)
def test_a_command_inside_a_git_option_is_screened(carrier):
    assert "chmod" in tools._find_blocked_commands(carrier.format("chmod +x run.sh"), posix = True)
    assert tools._terminal_is_high_risk(carrier.format("cat /home/someone/notes.txt"))


@pytest.mark.parametrize(
    "command",
    [
        "git status",
        "git ls-remote --heads https://github.com/unslothai/unsloth",
        "git clone --depth 1 https://github.com/unslothai/unsloth repo",
        "git clone --upload-pack git-upload-pack src dst",
        "git push -u origin rm",
        "git fetch -u origin main",
        "git switch -c kill",
        "git grep -c core.pager=chmod",
        "git clean -n -x",
        "GIT_EDITOR=true git rebase --continue",
        "GIT_SSH=/usr/bin/ssh git fetch",
        "GIT_SSH_COMMAND='\"C:/Program Files/Git/usr/bin/ssh.exe\" -4' git fetch",
        "echo GIT_PAGER=chmod",
        "git -c user.name='Kill Bill' commit -m 'chmod the script'",
        "git -c core.pager=cat log --oneline",
        "git -c core.editor=true rebase --continue",
        "git rebase --exec 'python -m pytest \"a b\"' main",
        "git -c core.sshCommand='ssh -o ConnectTimeout=5' ls-remote origin",
        "git log; echo --upload-pack=chmod",
        "echo git --upload-pack='chmod +x run.sh'",
        "grep -rn git --upload-pack=chmod notes.txt",
    ],
)
def test_ordinary_git_is_neither_blocked_nor_asked_about(command):
    assert not tools._find_blocked_commands(command, posix = True)
    assert not tools._terminal_is_high_risk(command)


def test_the_software_sandbox_refuses_the_reported_command(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id: str(tmp_path))
    script = tmp_path / "run.sh"
    script.write_text("echo hi\n", encoding = "utf-8")
    script.chmod(0o644)
    result = tools._bash_exec(
        f'git ls-remote --upload-pa="chmod +x {script.as_posix()}" test',
        tool_execution_mode = "software",
    )
    assert result.startswith("Blocked command(s) for safety: chmod")


@pytest.mark.parametrize("blocked", [True, False])
def test_a_python_argv_list_is_screened_too(blocked):
    argv = ["git", "ls-remote", "--upload-pa=" + ("chmod +x a" if blocked else "true"), "test"]
    message = tools._check_code_safety(f"import subprocess\nsubprocess.run({json.dumps(argv)})")
    assert ("chmod" in (message or "")) is blocked


def test_a_leading_ssh_does_not_hide_a_second_command():
    for value in ("ssh; chmod +x a", "chmod +x /ssh", '\\"$(chmod +x a)/ssh\\"'):
        command = f'git -c core.sshCommand="{value}" fetch'
        assert "chmod" in tools._find_blocked_commands(command, posix = True), command


def test_too_many_git_commands_are_refused_instead_of_screened():
    command = "git fetch " + " ".join(f"--upload-pack=x{i}" for i in range(4000))
    assert tools._find_blocked_commands(command, posix = True)
    assert tools._git_exec_payloads(command.split()) is None
    assert tools._check_code_safety(f"import subprocess\nsubprocess.run({command.split()!r})")
    assert tools._git_exec_payloads(["git", *["--upload-pack=x"] * 4000]) == ["x"]
