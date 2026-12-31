# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A command can change a rule file without naming it (a variable, a wildcard, a script), so nobody was
asked. After every tool call the files are compared: the old text goes back and the owner decides."""

from __future__ import annotations

import contextlib
import functools
import os
import stat
import threading
import uuid
from collections import Counter
from typing import Any, Callable, Optional

from core.claw import approvals, tools, workspace
from loggers import get_logger

logger = get_logger(__name__)

NAMES = tuple(sorted(approvals.RULE_FILES))
# The new text, beside the file it was meant for.
KEPT = ".new"
MOST_BYTES = 1 << 20

_lock = threading.RLock()
_running = 0
# What the files may say while calls run: as they were, and what the owner wrote or allowed since.
_known: dict[str, str] = {}
# Files that a call running now was allowed to change.
_allowed: Counter[str] = Counter()
_followed: set[str] = set()


def _read(root: str, name: str) -> str:
    """ "" for what is no file of its own: gone, a link, a folder, a pipe."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    path = os.path.join(root, name)
    try:
        if os.path.islink(path):
            return ""
        with os.fdopen(os.open(path, flags | getattr(os, "O_NONBLOCK", 0)), "rb") as handle:
            regular = stat.S_ISREG(os.fstat(handle.fileno()).st_mode)
            data = handle.read(MOST_BYTES + 1) if regular else b""
    except OSError:
        return ""
    return data.decode("utf-8", "replace") if len(data) <= MOST_BYTES else ""


def wrote(name: str, text: str) -> None:
    """The owner's window or Studio itself changed a file."""
    with _lock:
        if name in _known:
            _known[name] = text


def approved(name: str) -> Optional[str]:
    """A rule file's text while calls run, None if the file itself has it. A command in the background can
    have changed the file long before it ends and the change is put back: no prompt may show that."""
    with _lock:
        if name not in _known or _allowed[name] > 0:
            return None
        return _known[name].replace("\r\n", "\n")


def _begin(root: str, named: set[str]) -> None:
    global _running
    with _lock:
        if not _running:
            _known.update({name: _read(root, name) for name in NAMES})
        _running += 1
        _allowed.update(named)


def _end(root: str, named: set[str], context: tools.ClawContext) -> list[str]:
    """What to tell about the files that this call changed without a yes."""
    global _running
    told = []
    with _lock:
        _running -= 1
        _allowed.subtract(named)
        for name in NAMES:
            now, old = _read(root, name), _known[name]
            if name in named:
                _known[name] = now
            elif now != old and not _allowed[name]:
                try:
                    told.append(_put_back(root, name, old, now, context))
                except Exception:
                    logger.exception("claw: could not put %s back", name)
                    told.append(f"[{name} was changed without the owner's yes. Tell the owner.]")
        if not _running:
            _known.clear()
    return told


def _set_aside(path: str) -> str:
    """The name the new text is kept under, "" if it is not: that must never stop the old text's return."""
    # A folder at the usual name takes no file.
    for name in (path + KEPT, f"{path}.{uuid.uuid4().hex[:8]}{KEPT}"):
        with contextlib.suppress(OSError):
            os.replace(path, name)
            return os.path.basename(name)
    logger.warning("claw: could not keep the new text of %s", os.path.basename(path))
    return ""


def _put_back(root: str, name: str, old: str, new: str, context: tools.ClawContext) -> str:
    path = os.path.join(root, name)
    # The call could also have made the folder read-only.
    with contextlib.suppress(OSError):
        mode = stat.S_IMODE(os.stat(root).st_mode)
        if mode & stat.S_IRWXU != stat.S_IRWXU:
            os.chmod(root, mode | stat.S_IRWXU)
    there = os.path.lexists(path)
    kept = _set_aside(path) if there else ""
    if old:
        workspace._write(name, old)
    elif there and not kept:
        os.unlink(path)
    # Emptied, a link or a folder: no text to show the owner.
    shown = bool(new) or not there
    asked = shown and context.ask_rules is not None and context.ask_rules(name, old, new)
    logger.info("claw: %s was changed without a question, put back, owner asked: %s", name, asked)
    text = f"[{name} needs the owner's yes, so its old text is back."
    if kept:
        text += f" The new text is in {kept}."
    return text + (" The owner has been asked.]" if asked else " edit_file asks the owner.]")


def _root() -> str:
    folder = workspace.workspace_dir()
    return os.path.realpath(folder) if folder else ""


def allow(name: str, old: str, new: str) -> bool:
    """Writes the text the owner saw: the one kept beside the file could be another by now."""
    with _lock:
        if _read(_root(), name) != old:
            return False
        workspace._write(name, new)
    forget(name, new)
    return True


def forget(name: str, new: str) -> None:
    root = _root()
    with contextlib.suppress(OSError):
        for kept in os.listdir(root):
            if kept.startswith(f"{name}.") and kept.endswith(KEPT) and _read(root, kept) == new:
                os.unlink(os.path.join(root, kept))


def changed_lines(old: str, new: str) -> str:
    was, now = old.splitlines(), new.splitlines()
    gone, added = set(was) - set(now), set(now) - set(was)
    return "\n".join(
        [
            *(f"- {line}" for line in was if line in gone),
            *(f"+ {line}" for line in now if line in added),
        ]
    )


def _follow_tasks(
    thread_id: Optional[str], root: str, named: set[str], context: tools.ClawContext
) -> None:
    """A command that went on in the background is checked when it ends."""
    from core.inference import tool_tasks
    for task in tool_tasks.thread_tasks(thread_id) if thread_id else []:
        with _lock:
            if task.done.is_set() or task.uid in _followed:
                continue
            _followed.add(task.uid)
            _begin(root, named)

        def wait(task = task) -> None:
            task.done.wait()
            _end(root, named, context)
            _followed.discard(task.uid)

        threading.Thread(target = wait, daemon = True, name = "claw-rule-files").start()


def watched(execute: Callable[..., str]) -> Callable[..., str]:
    guarded = _guarded(execute)

    @functools.wraps(execute)
    def run(name: str, arguments: dict, *args: Any, **kwargs: Any) -> str:
        context = tools.current()
        if context is None or context.kind != "heartbeat":
            return guarded(name, arguments, *args, **kwargs)
        # Around the call, not the run: what the owner takes off meanwhile is not the heartbeat's.
        listed = workspace.heartbeat_tasks()
        try:
            return guarded(name, arguments, *args, **kwargs)
        finally:
            workspace.note_taken(listed)

    return run


def _guarded(execute: Callable[..., str]) -> Callable[..., str]:
    @functools.wraps(execute)
    def run(name: str, arguments: dict, *args: Any, **kwargs: Any) -> str:
        context = tools.current()
        # With "Run automatically" a direct change does not ask either.
        if context is None or not context.workspace or not context.rules_ask():
            return execute(name, arguments, *args, **kwargs)
        root = os.path.realpath(context.workspace)
        named = approvals.named_rule_files(name, arguments, root)
        _begin(root, named)
        told: list[str] = []
        try:
            result = execute(name, arguments, *args, **kwargs)
        finally:
            _follow_tasks(kwargs.get("thread_id"), root, named, context)
            told = _end(root, named, context)
        if told and isinstance(result, str):
            from core.inference.tools import _append_if_fits
            result = _append_if_fits(result, "\n".join(told))[0]
        return result

    return run
