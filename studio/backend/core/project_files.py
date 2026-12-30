# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextvars
import difflib
import hashlib
import heapq
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
import unicodedata
from array import array
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Iterator, Optional

from utils.account_context import is_owner_context
from utils.paths.sensitive import is_sensitive_path_component

LIST_MAX_ENTRIES = 500
LIST_MAX_VISITED = 20000
SEARCH_MAX_DIRS = 5000
SEARCH_MAX_FILES = 50000
SEARCH_MAX_ENTRIES = 200000
SEARCH_BUDGET_SECONDS = 2.0
SEARCH_MAX_LIMIT = 200
CHANGES_MAX = 500
GIT_TIMEOUT_SECONDS = 5.0
GIT_AT_ONCE = 4
DIFF_MAX_BYTES = 512 * 1024
COUNT_MAX_BYTES = 8 * 1024 * 1024
_MAX_SEGMENT = 255
_MAX_RELATIVE_PATH = 4096
_SKIP_DIRS = frozenset({"node_modules", "__pycache__"})
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_DRIVE_RE = re.compile(r"\A[A-Za-z]:")
# Windows has no HOME: git finds the user's config through the others.
_ENV_KEYS = ("PATH", "HOME", "LANG", "SYSTEMROOT", "USERPROFILE", "HOMEDRIVE", "HOMEPATH")
_CREATE_NO_WINDOW = 0x08000000


class ProjectPathError(ValueError):
    """A requested path that is not a folder inside the root; routes answer 404 for it."""


def _within(root: str, path: str) -> bool:
    root, path = os.path.normcase(root), os.path.normcase(path)
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _hidden_name(name: str) -> bool:
    return is_sensitive_path_component(name) or bool(_CONTROL_RE.search(name))


def relative_parts(path: Optional[str]) -> list[str]:
    if not path:
        return []
    if len(path) > _MAX_RELATIVE_PATH or _CONTROL_RE.search(path):
        raise ProjectPathError(path)
    if (
        path[0] in "/\\"
        or _DRIVE_RE.match(path)
        or os.path.isabs(path)
        or os.path.splitdrive(path)[0]
    ):
        raise ProjectPathError(path)
    parts = []
    for segment in re.split(r"[\\/]", path):
        if segment in ("", "."):
            continue
        if (
            segment == ".."
            or segment.lower() == ".git"
            or len(segment) > _MAX_SEGMENT
            or is_sensitive_path_component(segment)
        ):
            raise ProjectPathError(path)
        parts.append(segment)
    return parts


def contained_dir(root: str, parts: list[str]) -> str:
    target = os.path.realpath(os.path.join(root, *parts))
    if not _within(root, target) or not os.path.isdir(target):
        raise ProjectPathError("/".join(parts))
    return target


def list_directory(
    root: str,
    path: Optional[str] = "",
    show_hidden: bool = False,
    skip_names: frozenset = frozenset(),
) -> dict:
    """One level of root/path; skip_names applies at the root only (the managed sandbox's bookkeeping)."""
    parts = relative_parts(path)
    empty = {"path": "/".join(parts), "entries": [], "truncated": False}
    if not os.path.isdir(root):
        if parts:
            raise ProjectPathError(path)
        return empty
    root = os.path.realpath(root)
    target = contained_dir(root, parts)
    entries = []
    visited = 0
    truncated = False
    try:
        with os.scandir(target) as listing:
            for entry in listing:
                visited += 1
                if visited > LIST_MAX_VISITED:
                    truncated = True
                    break
                name = entry.name
                hidden = name.startswith(".")
                if name == ".git" or (hidden and not show_hidden) or _hidden_name(name):
                    continue
                if not parts and name in skip_names:
                    continue
                try:
                    if entry.is_symlink():
                        real = os.path.realpath(entry.path)
                        if not _within(root, real):
                            continue
                        st = os.stat(real)
                    else:
                        st = entry.stat(follow_symlinks = False)
                except OSError:
                    continue
                if stat.S_ISDIR(st.st_mode):
                    entries.append({"name": name, "kind": "dir", "hidden": hidden})
                elif stat.S_ISREG(st.st_mode):
                    entries.append(
                        {"name": name, "kind": "file", "size": st.st_size, "hidden": hidden}
                    )
    except OSError as exc:
        raise ProjectPathError(path) from exc
    entries.sort(key = lambda e: (e["kind"] != "dir", e["name"].casefold(), e["name"]))
    if len(entries) > LIST_MAX_ENTRIES:
        entries = entries[:LIST_MAX_ENTRIES]
        truncated = True
    return {"path": "/".join(parts), "entries": entries, "truncated": truncated}


FILE_MAX_BYTES = 50 * 1024 * 1024


def _check_resolved(root: str, real: str, skip_names: frozenset, path: Optional[str]) -> None:
    resolved = relative_parts(os.path.relpath(real, root))
    if not resolved or (len(resolved) == 1 and resolved[0] in skip_names):
        raise ProjectPathError(path)


def open_file(
    root: str,
    path: Optional[str],
    skip_names: frozenset = frozenset(),
) -> tuple[int, int]:
    parts = relative_parts(path)
    if not parts or (len(parts) == 1 and parts[0] in skip_names) or not os.path.isdir(root):
        raise ProjectPathError(path)
    root = os.path.realpath(root)
    real = os.path.realpath(os.path.join(root, *parts))
    if not _within(root, real):
        raise ProjectPathError(path)
    # Judge a link by where it resolves.
    _check_resolved(root, real, skip_names, path)
    try:
        # NOFOLLOW: a link swapped in after realpath. NONBLOCK: a pipe would wait forever for a writer.
        handle = os.open(
            real,
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_BINARY", 0),
        )
    except OSError as exc:
        raise ProjectPathError(path) from exc
    try:
        info = os.fstat(handle)
        # A parent swapped for a link.
        again = os.path.realpath(os.path.join(root, *parts))
        checked = os.stat(again)
        if (
            not stat.S_ISREG(info.st_mode)
            or not _within(root, again)
            or (checked.st_dev, checked.st_ino) != (info.st_dev, info.st_ino)
        ):
            raise ProjectPathError(path)
    except BaseException:
        os.close(handle)
        raise
    return handle, info.st_size


def _is_subsequence(needle: str, haystack: str) -> bool:
    it = iter(haystack)
    return all(ch in it for ch in needle)


def match_rank(rel_path: str, query: str) -> Optional[int]:
    name = rel_path.rsplit("/", 1)[-1]
    subject = rel_path if "/" in query else name
    if subject == query:
        return 0
    if subject.startswith(query):
        return 1
    if "/" not in query and query in name:
        return 2
    if query in rel_path:
        return 3
    if _is_subsequence(query, rel_path):
        return 4
    return None


def fold_search_text(text: str) -> str:
    if text.isascii():
        return text.lower()
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not "\u0300" <= ch <= "\u036f")
    return unicodedata.normalize("NFC", stripped).casefold()


def match_terms_rank(rel_path: str, terms: list) -> Optional[int]:
    if len(terms) == 1:
        return match_rank(rel_path, terms[0])
    whole = match_rank(rel_path, " ".join(terms))
    if whole is not None and whole <= 3:
        return whole
    worst = 0
    for term in terms:
        rank = match_rank(rel_path, term)
        if rank is None or rank > 3:
            return None
        worst = max(worst, rank)
    return worst


def _skips_dir(base: str, name: str) -> bool:
    return name in _SKIP_DIRS or os.path.isfile(os.path.join(base, name, "pyvenv.cfg"))


def search_files(
    root: str,
    query: str,
    limit: int = 50,
    *,
    show_hidden: bool = False,
    skip_names: frozenset = frozenset(),
    clock = time.monotonic,
) -> dict:
    terms = fold_search_text((query or "").replace("\\", "/")).split()
    limit = max(1, min(int(limit), SEARCH_MAX_LIMIT))
    if not terms or not os.path.isdir(root):
        return {"results": [], "truncated": False}
    root = os.path.realpath(root)
    deadline = clock() + SEARCH_BUDGET_SECONDS
    pending = deque([("", root)])
    dirs_seen = 0
    entries_seen = 0
    files_seen = 0
    truncated = False
    directory_limit_reached = False
    scored = []
    while pending and not truncated:
        if dirs_seen >= SEARCH_MAX_DIRS or clock() > deadline:
            truncated = True
            break
        rel_dir, abs_dir = pending.popleft()
        dirs_seen += 1
        try:
            listing = os.scandir(abs_dir)
        except OSError:
            continue
        with listing:
            for entry in listing:
                entries_seen += 1
                if entries_seen > SEARCH_MAX_ENTRIES or clock() > deadline:
                    truncated = True
                    break
                name = entry.name
                if name == ".git" or _hidden_name(name) or (name[0] == "." and not show_hidden):
                    continue
                if not rel_dir and name in skip_names:
                    continue
                rel = f"{rel_dir}/{name}" if rel_dir else name
                try:
                    if entry.is_symlink():
                        # Never descend a link; a linked file counts only while it stays inside the root.
                        real = os.path.realpath(entry.path)
                        if not _within(root, real) or not os.path.isfile(real):
                            continue
                    elif entry.is_dir(follow_symlinks = False):
                        if _skips_dir(abs_dir, name):
                            continue
                        if dirs_seen + len(pending) >= SEARCH_MAX_DIRS:
                            directory_limit_reached = True
                        else:
                            pending.append((rel, entry.path))
                        continue
                    elif not entry.is_file(follow_symlinks = False):
                        continue
                except OSError:
                    continue
                files_seen += 1
                if files_seen > SEARCH_MAX_FILES:
                    truncated = True
                    break
                rank = match_terms_rank(fold_search_text(rel), terms)
                if rank is not None:
                    scored.append((rank, len(rel), rel.casefold(), rel, name))
    best = heapq.nsmallest(limit, scored)
    return {
        "results": [{"path": rel, "name": name} for _, _, _, rel, name in best],
        "truncated": truncated or directory_limit_reached,
    }


def _git_env(root: str) -> dict:
    env = {key: os.environ[key] for key in _ENV_KEYS if key in os.environ}
    env.update(
        {
            "GIT_OPTIONAL_LOCKS": "0",
            "GIT_TERMINAL_PROMPT": "0",
            # A partial clone fetches what it lacks, and its config names the program that serves it.
            "GIT_ALLOW_PROTOCOL": "",
            # A broken root/.git must not make git walk up and report an enclosing repository.
            "GIT_CEILING_DIRECTORIES": os.path.dirname(root),
        }
    )
    return env


class GitUnconfinable(PermissionError):
    pass


def _account_confinement():
    """A managed account's git runs under its tools' confinement, or not at all."""
    if is_owner_context():
        return None
    try:
        from core.inference.tool_confinement import account_confinement
        from core.inference.tools import _SANDBOX_SITE_DIR
        confinement = account_confinement(_SANDBOX_SITE_DIR)
    except Exception as exc:
        # The account can point .git at any repository the server can read.
        raise GitUnconfinable(
            "Git is unavailable for this account: this host cannot confine it to your workspace."
        ) from exc
    return confinement if confinement.confines else None


def _read_capped(argv: list[str], options: dict, remaining: float, max_bytes: int) -> bytes:
    process = subprocess.Popen(argv, **options)
    timed_out = threading.Event()

    def expire():
        timed_out.set()
        process.kill()

    timer = threading.Timer(remaining, expire)
    timer.start()
    try:
        with process.stdout as stream:
            data = stream.read(max_bytes + 1)
        cut = len(data) > max_bytes
        if cut:
            process.kill()
        code = process.wait()
    finally:
        timer.cancel()
    if timed_out.is_set():
        raise subprocess.TimeoutExpired(argv, remaining)
    if code != 0 and not cut:
        raise subprocess.CalledProcessError(code, argv)
    return data


def _run_git(
    git: str,
    root: str,
    args: list[str],
    config: list[str],
    deadline: float,
    max_bytes: Optional[int] = None,
) -> bytes:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise subprocess.TimeoutExpired(git, 0)
    flags = []
    for item in [
        "core.fsmonitor=false",
        "core.hooksPath=/dev/null",
        *config,
    ]:
        flags += ["-c", item]
    argv = [git, *flags, *args]
    env = _git_env(root)
    confinement = _account_confinement()
    preexec = None
    if confinement is not None:
        if confinement.mechanism == "sandbox-exec" and git == "/usr/bin/git":
            from core.inference.sandbox_macos import xcode_tools_first
            argv[0] = shutil.which("git", path = xcode_tools_first("/usr/bin")) or git
        argv = confinement.wrap(argv)
        preexec = confinement.preexec
        # The confined child cannot read the service user's git config or ignore file; unreadable is fatal.
        env.update(
            {
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull,
                "HOME": os.devnull,
                "XDG_CONFIG_HOME": os.devnull,
            }
        )
    options = {
        "cwd": root,
        "env": env,
        "preexec_fn": preexec,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.DEVNULL,
        "shell": False,
        # Desktop's backend has no console on Windows, so each call would flash a window.
        "creationflags": _CREATE_NO_WINDOW if os.name == "nt" else 0,
    }
    if max_bytes is not None:
        return _read_capped(argv, options, remaining, max_bytes)
    result = subprocess.run(argv, **options, timeout = remaining, check = False)
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, args)
    return result.stdout


def _together(*asks: Callable[[], Any]) -> list:
    """Answers of the reads in order; each thread copies this context so ``_run_git`` sees the account."""
    workers = min(GIT_AT_ONCE, len(asks), os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers = workers) as pool:
        asked = [pool.submit(contextvars.copy_context().run, ask) for ask in asks]
    return [answer.result() for answer in asked]


def _disabled_filters(git: str, root: str, deadline: float) -> list[str]:
    try:
        out = _run_git(git, root, ["config", "-z", "--get-regexp", r"^filter\."], [], deadline)
    except subprocess.CalledProcessError as exc:
        if exc.returncode == 1:
            return []
        raise
    names = set()
    for record in out.split(b"\0"):
        key = record.split(b"\n", 1)[0].decode("utf-8", "surrogateescape")
        if key.startswith("filter.") and key.count(".") >= 2:
            name = key[len("filter.") :].rsplit(".", 1)[0]
            if "=" in name:
                # `-c` splits at the first '=', so this driver could not be switched off.
                raise ValueError(f"unsupported git filter name {name!r}")
            names.add(name)
    config = []
    for name in sorted(names):
        for var, value in (("clean", ""), ("smudge", ""), ("process", ""), ("required", "false")):
            config.append(f"filter.{name}.{var}={value}")
    return config


def change_status(xy: str) -> Optional[str]:
    if xy == "??":
        return "untracked"
    if xy == "!!":
        return None
    if "U" in xy or xy in ("DD", "AA"):
        return "conflicted"
    if "R" in xy:
        return "renamed"
    if "D" in xy:
        return "deleted"
    if "A" in xy or "C" in xy:
        return "added"
    return "modified"


def parse_porcelain(data: bytes) -> list[dict]:
    fields = data.split(b"\0")
    changes = []
    i = 0
    while i < len(fields):
        field = fields[i]
        i += 1
        if len(field) < 4:
            continue
        xy = field[:2].decode("ascii", "replace")
        path = field[3:].decode("utf-8", "replace")
        if "R" in xy or "C" in xy:
            i += 1
        status = change_status(xy)
        if status is not None:
            changes.append({"path": path, "status": status})
    return changes


_DIFF_CONTEXT = 3
_DIFF_STEPS_MAX = 2_000_000
_NET_DIFF_FILE_MAX = 1024 * 1024
_DIFF_FLAGS = ["--no-color", "--no-ext-diff", "--no-textconv"]
_BASE_REFS = ("origin/main", "origin/master", "main", "master")


def _worktree_args(root: str) -> list[str]:
    # The repository's config must not point git outside the folder.
    return [f"--git-dir={os.path.join(root, '.git')}", f"--work-tree={root}", "--literal-pathspecs"]


def _branch_base(git: str, root: str, filters: list[str], deadline: float) -> Optional[tuple]:
    from utils.paths.folder_info import git_head_branch

    def ask(*args: str) -> str:
        try:
            out = _run_git(git, root, [*_worktree_args(root), *args], filters, deadline)
        except subprocess.CalledProcessError:
            return ""
        return out.decode("utf-8", "replace").strip()

    default = ask("symbolic-ref", "--short", "refs/remotes/origin/HEAD")
    branch = git_head_branch(root)
    for ref in dict.fromkeys([default, *_BASE_REFS]):
        if not ref:
            continue
        kind = "remotes" if ref.startswith("origin/") else "heads"
        commit = ask("merge-base", "HEAD", f"refs/{kind}/{ref}")
        if commit:
            name = ref.removeprefix("origin/")
            return None if name == branch else (name, commit)
    return None


def _parse_numstat(numstat: bytes) -> tuple[dict, dict]:
    """Counts by path, and old path by new. A rename is "counts, NUL, old, NUL, new"."""
    counts, renames = {}, {}
    records = iter(numstat.split(b"\0"))
    for record in records:
        fields = record.split(b"\t", 2)
        if len(fields) != 3:
            continue
        path = fields[2].decode("utf-8", "replace")
        if not path:
            old, path = (next(records, b"").decode("utf-8", "replace") for _ in range(2))
            renames[path] = old
        if fields[0].isdigit() and fields[1].isdigit():
            counts[path] = (int(fields[0]), int(fields[1]))
    return counts, renames


def _with_renames(root: str, changes: list[dict], counts: dict, renames: dict) -> list[dict]:
    for new in [new for new, old in renames.items() if not _shows_rename(root, old)]:
        counts.pop(new, None)
        del renames[new]
    listed = {c["path"] for c in changes}
    gone = {old for new, old in renames.items() if new in listed}
    out = []
    for change in changes:
        path = change["path"]
        if path in renames:
            change = {"path": path, "status": "renamed", "oldPath": renames[path]}
        elif path in gone and change["status"] == "deleted":
            continue
        out.append(change)
    return out


def _shows_rename(
    root: str,
    old: str,
    skip_names: frozenset = frozenset(),
) -> bool:
    """Not for a hidden old name, nor a folder there now, whose files the diff would match."""
    return not (
        old in skip_names
        or any(_hidden_name(part) for part in old.split("/"))
        or os.path.isdir(os.path.join(root, old))
    )


def _line_counts(root: str, counts: dict, changes: list[dict]) -> None:
    budget = COUNT_MAX_BYTES
    for change in changes:
        if change["path"] in counts:
            change["added"], change["removed"] = counts[change["path"]]
        elif change["status"] == "untracked" and budget > 0:
            try:
                handle, size = open_file(root, change["path"])
            except (OSError, ProjectPathError):
                continue
            with os.fdopen(handle, "rb") as opened:
                if size > DIFF_MAX_BYTES:
                    continue
                data = opened.read(DIFF_MAX_BYTES)
            budget -= len(data)
            if b"\0" not in data[:8000]:
                lines = data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)
                change["added"], change["removed"] = lines, 0


def _changes_since(git: str, root: str, commit: str, filters: list[str], deadline: float) -> list:
    out = _run_git(
        git,
        root,
        [
            *_worktree_args(root),
            "diff",
            *_DIFF_FLAGS,
            "--no-renames",
            "--ignore-submodules=dirty",
            "--name-status",
            "-z",
            commit,
            "--",
        ],
        filters,
        deadline,
    )
    fields = out.decode("utf-8", "replace").split("\0")
    found = {}
    for letter, path in zip(fields[::2], fields[1::2]):
        found.setdefault(path, change_status(f"{letter[:1]} ") or "modified")
    return [{"path": path, "status": status} for path, status in found.items()]


def git_changes(
    root: str,
    scope: str = "uncommitted",
    counts: bool = False,
) -> dict:
    """Lets ``TimeoutExpired`` escape rather than report a slow repository as missing."""
    none = {"repo": False, "branch": None, "changes": [], "truncated": False}
    if not os.path.isdir(root):
        return none
    root = os.path.realpath(root)
    if not os.path.lexists(os.path.join(root, ".git")):
        return none
    git = shutil.which("git")
    if not git:
        return none
    from utils.paths.folder_info import git_head_branch

    deadline = time.monotonic() + GIT_TIMEOUT_SECONDS
    try:
        filters = _disabled_filters(git, root, deadline)
        out = _run_git(
            git,
            root,
            [
                "status",
                "--porcelain=v1",
                "-z",
                "--untracked-files=all",
                "--ignore-submodules=dirty",
            ],
            [*filters, "status.renames=false"] if counts else filters,
            deadline,
        )
        found = parse_porcelain(out)
        base = None
        if counts or scope == "branch":
            try:
                base = _branch_base(git, root, filters, deadline)
            except subprocess.TimeoutExpired:
                if scope == "branch":
                    raise
        if base and scope == "branch":
            untracked = [c for c in found if c["status"] == "untracked"]
            found = _changes_since(git, root, base[1], filters, deadline)
            known = {c["path"] for c in found}
            found = sorted(
                [*found, *(c for c in untracked if c["path"] not in known)], key = lambda c: c["path"]
            )
    except subprocess.TimeoutExpired:
        raise
    except (OSError, subprocess.SubprocessError, ValueError):
        return none
    tallies: dict = {}
    if counts:
        since = base[1] if base and scope == "branch" else "HEAD"
        try:
            numstat = _run_git(
                git,
                root,
                [
                    *_worktree_args(root),
                    "diff",
                    *_DIFF_FLAGS,
                    "-M",
                    "--ignore-submodules=dirty",
                    "--numstat",
                    "-z",
                    since,
                    "--",
                ],
                filters,
                deadline,
            )
            tallies, renames = _parse_numstat(numstat)
            found = _with_renames(root, found, tallies, renames)
        except (OSError, subprocess.SubprocessError):
            pass
    changes = [c for c in found if not any(_hidden_name(part) for part in c["path"].split("/"))]
    truncated = len(changes) > CHANGES_MAX
    if counts:
        _line_counts(root, tallies, changes[:CHANGES_MAX])
    return {
        "repo": True,
        "branch": git_head_branch(root),
        "base": base[0] if base else None,
        "changes": changes[:CHANGES_MAX],
        "truncated": truncated,
    }


def _capped_text(data: bytes | bytearray) -> tuple[str, bool]:
    truncated = len(data) > DIFF_MAX_BYTES
    if truncated:
        data = data[:DIFF_MAX_BYTES].rpartition(b"\n")[0]
    return data.decode("utf-8", "replace"), truncated


def _added_diff(root: str, path: str) -> dict:
    handle, _ = open_file(root, path)
    with os.fdopen(handle, "rb") as opened:
        data = opened.read(DIFF_MAX_BYTES + 1)
    if b"\0" in data[:8000]:
        return {"diff": "", "binary": True, "truncated": False}
    text, truncated = _capped_text(data)
    lines = text.replace("\r\n", "\n").removesuffix("\n").split("\n") if text else []
    body = "".join(f"+{line}\n" for line in lines)
    return {
        "diff": f"@@ -0,0 +1,{len(lines)} @@\n{body}" if lines else "",
        "binary": False,
        "truncated": truncated,
    }


def _text_lines(data: Optional[bytes]) -> list[str]:
    text = (data or b"").decode("utf-8", "replace").replace("\r\n", "\n")
    return text.removesuffix("\n").split("\n") if text else []


def _fewest_changes(old: list[str], new: list[str]) -> Optional[list[tuple]]:
    """Equal (old, new, length) index runs of a shortest diff, by Myers' algorithm; None if too slow."""
    shared = set(old).intersection(new)
    if not shared:
        return []
    left = array("q", (index for index, line in enumerate(old) if line in shared))
    right = array("q", (index for index, line in enumerate(new) if line in shared))
    ends, trace, steps = {1: 0}, [], 0
    for depth in range(len(left) + len(right) + 1):
        trace.append(array("q", (ends.get(k, -1) for k in range(-depth - 1, depth + 2))))
        for k in range(-depth, depth + 1, 2):
            down = k == -depth or (k != depth and ends[k - 1] < ends[k + 1])
            x = start = ends[k + 1] if down else ends[k - 1] + 1
            while x < len(left) and x - k < len(right) and old[left[x]] == new[right[x - k]]:
                x += 1
            ends[k] = x
            steps += x - start + 1
            if x >= len(left) and x - k >= len(right):
                break
        else:
            if steps > _DIFF_STEPS_MAX:
                return None
            continue
        break
    runs: list[tuple] = []
    x, y = len(left), len(right)
    for depth in range(len(trace) - 1, -1, -1):
        reached, k = trace[depth], x - y
        before, after = reached[k + depth], reached[k + depth + 2]
        down = k == -depth or (k != depth and before < after)
        start = after if down else before + 1
        for at in range(x - 1, start - 1, -1):
            i, j = left[at], right[at - k]
            if runs and runs[-1][:2] == (i + 1, j + 1):
                runs[-1] = (i, j, runs[-1][2] + 1)
            else:
                runs.append((i, j, 1))
        x, y = (start, start - k - 1) if down else (start - 1, start - k)
    return runs[::-1]


def _diff_rows(old: list[str], new: list[str], runs: list[tuple]) -> Iterator[str]:
    matcher = difflib.SequenceMatcher()
    matcher.matching_blocks = [*runs, (len(old), len(new), 0)]
    for group in matcher.get_grouped_opcodes(_DIFF_CONTEXT):
        (_, a, _, c, _), (_, _, b, _, d) = group[0], group[-1]
        yield f"@@ -{a + (b > a)},{b - a} +{c + (d > c)},{d - c} @@\n"
        for tag, a, b, c, d in group:
            if tag == "equal":
                yield from (f" {old[at]}\n" for at in range(a, b))
            else:
                yield from (f"-{old[at]}\n" for at in range(a, b))
                yield from (f"+{new[at]}\n" for at in range(c, d))


def net_file_diff(path: str, before: Optional[bytes], after: Optional[bytes]) -> Optional[dict]:
    """Status, counts and diff of a change to a file; None if too large to compare.
    The diff is None when nothing can be shown: binary, empty, endings only, or too much changed."""
    if before == after:
        return {"path": path, "status": "unchanged"}
    status = "added" if before is None else "deleted" if after is None else "modified"
    unclear = {"path": path, "status": status, "diff": None}
    if any(b"\0" in (data or b"")[:8000] for data in (before, after)):
        return unclear
    if max(len(data or b"") for data in (before, after)) > _NET_DIFF_FILE_MAX:
        return None
    old, new = _text_lines(before), _text_lines(after)
    head = len(os.path.commonprefix([old, new]))
    tail = 0
    if head < min(len(old), len(new)):
        tail = len(os.path.commonprefix([old[head:][::-1], new[head:][::-1]]))
    old_end, new_end = len(old) - tail, len(new) - tail
    runs = [(0, 0, head)]
    if head < min(old_end, new_end):
        middle = _fewest_changes(old[head:old_end], new[head:new_end])
        if middle is None:
            return unclear
        runs.extend((head + i, head + j, size) for i, j, size in middle)
    runs.append((old_end, new_end, tail))
    rows = bytearray()
    for row in _diff_rows(old, new, runs):
        rows.extend(row.encode())
        if len(rows) > DIFF_MAX_BYTES:
            break
    if not rows:
        return unclear
    text, truncated = _capped_text(rows)
    kept = sum(run[2] for run in runs)
    return {
        "path": path,
        "status": status,
        "added": len(new) - kept,
        "removed": len(old) - kept,
        "diff": text,
        "truncated": truncated,
    }


_NET_DIFFS_KEPT_BYTES = 16 * 1024 * 1024
_net_diffs: OrderedDict[tuple, dict] = OrderedDict()
_net_diffs_bytes = 0
_net_diffs_lock = threading.Lock()


def _kept_bytes(change: dict) -> int:
    return 512 + sys.getsizeof(change["path"]) + sys.getsizeof(change["diff"])


def kept_net_file_diff(
    path: str, before: Optional[bytes], after: Optional[bytes]
) -> Optional[dict]:
    """``net_file_diff``, kept for the same contents: a running chat asks for all of its files after
    each tool call, and lines that moved take over a second to compare."""
    global _net_diffs_bytes
    if before == after:
        return net_file_diff(path, before, after)
    key = (path, *(data and hashlib.sha256(data).digest() for data in (before, after)))
    with _net_diffs_lock:
        change = _net_diffs.get(key)
        if change is not None:
            _net_diffs.move_to_end(key)
            return dict(change)
    change = net_file_diff(path, before, after)
    if change is not None:
        with _net_diffs_lock:
            if key not in _net_diffs:
                _net_diffs[key] = change
                _net_diffs_bytes += _kept_bytes(change)
            while _net_diffs_bytes > _NET_DIFFS_KEPT_BYTES:
                _net_diffs_bytes -= _kept_bytes(_net_diffs.popitem(last = False)[1])
        change = dict(change)
    return change


def _renamed_from(
    git: str,
    root: str,
    rel: str,
    since: str,
    skip_names: frozenset,
    filters: list[str],
    deadline: float,
) -> Optional[str]:
    out = _run_git(
        git,
        root,
        [
            *_worktree_args(root),
            "diff",
            *_DIFF_FLAGS,
            "-M",
            "--diff-filter=R",
            "--ignore-submodules=dirty",
            "--name-status",
            "-z",
            since,
            "--",
        ],
        filters,
        deadline,
    )
    fields = out.decode("utf-8", "replace").split("\0")
    for old, new in zip(fields[1::3], fields[2::3]):
        if new == rel:
            return old if _shows_rename(root, old, skip_names) else None
    return None


def git_file_diff(
    root: str,
    path: str,
    skip_names: frozenset = frozenset(),
    scope: str = "uncommitted",
) -> dict:
    parts = relative_parts(path)
    root = os.path.realpath(root)
    git = shutil.which("git")
    skipped = len(parts) == 1 and parts[0] in skip_names
    if not parts or skipped or not git or not os.path.lexists(os.path.join(root, ".git")):
        raise ProjectPathError(path)
    rel = "/".join(parts)
    deadline = time.monotonic() + GIT_TIMEOUT_SECONDS
    here = _worktree_args(root)
    filters = _disabled_filters(git, root, deadline)
    base = _branch_base(git, root, filters, deadline) if scope == "branch" else None
    since = base[1] if base else "HEAD"
    old = None
    try:
        names = _run_git(
            git,
            root,
            [
                *here,
                "diff",
                "--name-status",
                "--no-renames",
                "--ignore-submodules=dirty",
                "-z",
                since,
                "--",
                rel,
            ],
            filters,
            deadline,
        )
        # A folder matches every file below it, ones the listing hides included.
        fields = names.split(b"\0")
        if any(name != rel.encode() for name in fields[1::2]):
            raise ProjectPathError(path)
        if fields[0] == b"A":
            old = _renamed_from(git, root, rel, since, skip_names, filters, deadline)
        out = _run_git(
            git,
            root,
            [
                *here,
                "diff",
                *_DIFF_FLAGS,
                "-M" if old else "--no-renames",
                "--ignore-submodules=dirty",
                "--src-prefix=a/",
                "--dst-prefix=b/",
                since,
                "--",
                *([old] if old else []),
                rel,
            ],
            filters,
            deadline,
            max_bytes = DIFF_MAX_BYTES,
        )
        known = bool(out) or bool(
            _run_git(git, root, [*here, "ls-files", "-z", "--", rel], filters, deadline)
        )
    except subprocess.CalledProcessError:
        out, known = b"", False
    if not known:
        return _added_diff(root, rel)
    text, truncated = _capped_text(out)
    lines = "\n@@ " in text
    binary = not lines and "\nBinary files " in text
    plain = binary or (old is not None and not lines)
    return {"diff": "" if plain else text, "binary": binary, "truncated": truncated}
