# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import atexit
import os
import re
import subprocess
import threading
from dataclasses import dataclass, field
from typing import Optional

from core import project_files, project_git
from core.project_git import GitRefused, Repo
from core.project_pulls import find_program as _find

CHECK_SECONDS = 20.0
CODE_SECONDS = 30.0

_INSTALL = {
    "brew": "brew install gh",
    "winget": "winget install --id GitHub.cli",
    "apt": "sudo apt install gh",
    "dnf": "sudo dnf install gh",
    "pacman": "sudo pacman -S github-cli",
}
_URL = re.compile(r"https://(?:[^/?#]*@)?github\.com/", re.I)
_CODE = re.compile(r"one-time code\W+([A-Z0-9]{4}-[A-Z0-9]{4})\b")
_HELPER_KEYS = ("credential.helper", "credential.https://github.com.helper")
_ASKS_ITSELF = re.compile(r"\bmanager(-core)?(\.exe)?['\"]?$")


@dataclass
class _SignIn:
    process: subprocess.Popen
    root: str
    code: Optional[str] = None
    error: Optional[str] = None
    waiting: bool = True
    answered: threading.Event = field(default_factory = threading.Event)


_current: Optional[_SignIn] = None
_guard = threading.Lock()


def _start(gh: str, command: str, *args: str) -> subprocess.Popen:
    cwd = os.path.expanduser("~")
    env = {"GH_PROMPT_DISABLED": "1", "GH_NO_UPDATE_NOTIFIER": "1", "NO_COLOR": "1"}
    return subprocess.Popen(
        [gh, "auth", command, "--hostname", "github.com", *args],
        cwd = cwd,
        env = project_git._env(cwd, env),
        stdin = subprocess.DEVNULL,
        stdout = subprocess.PIPE,
        stderr = subprocess.STDOUT,
        encoding = "utf-8",
        errors = "replace",
        start_new_session = os.name != "nt",
        creationflags = project_files._CREATE_NO_WINDOW if os.name == "nt" else 0,
    )


def _tool(gh: str, command: str, *args: str) -> bool:
    with _start(gh, command, *args) as process:
        try:
            said = process.communicate(timeout = CHECK_SECONDS)[0]
        except subprocess.TimeoutExpired:
            project_git._stop(process)
            raise GitRefused("timeout") from None
    if args and "unknown flag" in said:
        return _tool(gh, command)
    return process.returncode == 0


def _helpers(repo: Repo) -> list[str]:
    found = []
    for item in repo.config:
        key, _, value = item.partition("=")
        if key in _HELPER_KEYS:
            if value:
                found.append(value)
            else:
                found.clear()
    return found


def _github_url(repo: Repo, read: bool) -> Optional[str]:
    branch = project_git._run(repo, "symbolic-ref", "-q", "--short", "HEAD", check = False).text
    push = project_git._push_remote(repo, branch)
    remotes = (repo.settings.get(f"branch.{branch}.remote"), push) if read else (push,)
    flags = () if read else ("--push",)
    for name in dict.fromkeys(remotes):
        if name and project_git._REMOTE_NAME.fullmatch(name):
            urls = project_git._run(repo, "remote", "get-url", *flags, "--all", name, check = False)
            if url := next(filter(_URL.match, urls.text.splitlines()), None):
                return url
    return None


def _signed_in(repo: Repo, url: str) -> bool:
    if any(map(_ASKS_ITSELF.search, _helpers(repo))):
        return True
    result = project_git._run(
        repo,
        "credential",
        "fill",
        data = f"url={url}\n\n".encode(),
        env = {"GCM_INTERACTIVE": "never"},
        timeout = CHECK_SECONDS,
        check = False,
    )
    return result.code == 0 and re.search(rb"^password=.", result.out, re.MULTILINE) is not None


def account(root: str, read: bool = False) -> dict:
    flow = _current
    if flow and flow.root != root:
        flow = None
    if flow and flow.waiting:
        return {"github": True, "signedIn": False, "tool": True, "code": flow.code, "error": None}
    repo = project_git.open_repo(root)
    url = _github_url(repo, read)
    if not url:
        return {"github": False}
    tool = _find("gh") is not None
    install = None if tool else next((_INSTALL[name] for name in _INSTALL if _find(name)), None)
    return {
        "github": True,
        "signedIn": _signed_in(repo, url),
        "completed": flow is not None and not flow.error,
        "tool": tool,
        "install": install,
        "code": None,
        "error": flow.error if flow else None,
    }


def _use_for_git(gh: str) -> None:
    if not _tool(gh, "setup-git"):
        raise GitRefused("failed")


def _follow(flow: _SignIn, gh: str) -> None:
    error = "failed"
    try:
        with flow.process as process:
            for line in process.stdout:
                found = _CODE.search(line)
                if found:
                    flow.code = found[1]
                    flow.answered.set()
                elif "access_denied" in line:
                    error = "access_denied"
                elif re.search(
                    r"expired_token|browser: (authentication timed out|context deadline exceeded)",
                    line,
                ):
                    error = "expired_token"
        with _guard:
            if _current is not flow:
                return
            if process.returncode:
                flow.error = error
            else:
                _use_for_git(gh)
    except (GitRefused, OSError):
        flow.error = "failed"
    finally:
        flow.waiting = False
        flow.answered.set()


def sign_in(root: str, read: bool = False) -> dict:
    global _current
    repo = project_git.open_repo(root)
    if not _github_url(repo, read):
        return {"github": False}
    gh = _find("gh")
    if gh is None:
        return account(root, read)
    with _guard:
        flow = _current
        if flow and flow.waiting:
            if flow.root != root:
                raise GitRefused("busy")
        else:
            ours = any("auth git-credential" in helper for helper in _helpers(repo))
            if not ours and _tool(gh, "status", "--active", "--no-refresh"):
                _current = None
                _use_for_git(gh)
                return {**account(root, read), "completed": True}
            flow = _current = _SignIn(_start(gh, "login", "--web", "--scopes", "workflow"), root)
            threading.Thread(target = _follow, args = (flow, gh), daemon = True).start()
    if not flow.answered.wait(CODE_SECONDS):
        with _guard:
            if _current is flow and not flow.answered.is_set():
                _current = None
                project_git._stop(flow.process)
                raise GitRefused("timeout")
    return account(root, read)


def cancel(root: Optional[str] = None) -> None:
    global _current
    with _guard:
        flow = _current
        if not flow or (root is not None and flow.root != root):
            return
        _current = None
        if flow.waiting and flow.process.poll() is None:
            project_git._stop(flow.process)


atexit.register(cancel)
