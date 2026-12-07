# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Background tasks: a python or terminal call still running at the chat's time limit keeps running.

The call runs on an owner thread for its whole life, so the parent-death signal (PDEATHSIG and bwrap
--die-with-parent follow the forking thread) and the executor's own cleanup stay bound to a living
thread. The caller waits for the window; past it, the call is handed off and the caller returns at
once. Nothing is relaunched, so the sandbox, rlimits and approval of the launch carry over unchanged.
"""

from __future__ import annotations

import contextvars
import hashlib
import os
import re
import secrets
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from loggers import get_logger

logger = get_logger(__name__)

BACKGROUND_TASK_TOOL_NAME = "background_task"

# A call started with background=true returns after this long, or with its normal result if it ended.
EXPLICIT_GRACE_S = 5.0


def _env_int(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, "") or default)
    except ValueError:
        return default
    return value if value >= 0 else default


def max_running_per_chat() -> int:
    return _env_int("UNSLOTH_STUDIO_BACKGROUND_TASKS_PER_CHAT", 4)


def max_running_total() -> int:
    return _env_int("UNSLOTH_STUDIO_BACKGROUND_TASKS_MAX", 16)


def task_ceiling_s() -> Optional[int]:
    """Total run time after which a task is stopped; 0 means none."""
    value = _env_int("UNSLOTH_STUDIO_BACKGROUND_TASK_MAX_S", 24 * 3600)
    return value or None


def background_disabled() -> bool:
    return os.environ.get("UNSLOTH_STUDIO_DISABLE_BACKGROUND_TASKS", "").strip() in ("1", "true")


# Latest output kept per task, in characters; the executor keeps its own head for the final result.
_RING_CHARS = 256 * 1024
_DEFAULT_LINES = 40
_MAX_LINES = 200
_HANDOFF_LINES = 30
_HANDOFF_CHARS = 4000
_LINE_CHARS = 2000
_DEFAULT_WAIT_S = 60
_MAX_WAIT_S = 600
# A status with no new output since the previous one waits this long for some.
_PACED_STATUS_WAIT_S = 15.0
_PACED_STATUS_WINDOW_S = 90.0
_POLL_S = 0.2
# Finished tasks kept per chat, and for how long.
_KEEP_FINISHED_PER_CHAT = 20
_KEEP_FINISHED_S = 24 * 3600

# Output of a backgrounded task is read at most this fast. Reading is Python work on Studio's own
# interpreter, so an endless flood (`yes`) would otherwise hold a core and slow every request for as
# long as it runs; past the cap the writer waits on the full pipe instead. Far above any real log.
_BACKGROUND_READ_RATE = 1024 * 1024  # characters per second
_PACE_EVERY = 64 * 1024

_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_SIGXCPU = 24

STOPPED_BY_TEXT = {
    "user": "stopped by the user",
    "model": "stopped by you",
    "chat_deleted": "stopped when the chat was deleted",
    "account": "stopped when the account was disabled",
    "shutdown": "stopped when Unsloth Studio shut down",
    "ceiling": "stopped at the background time limit",
}


@dataclass(eq = False)
class ToolTask:
    uid: str
    label: str
    kind: str
    command: str
    account_id: str
    thread_id: str
    session_id: Optional[str]
    started_at: float = field(default_factory = time.time)
    backgrounded_at: Optional[float] = None
    explicit: bool = False
    window_s: float = 0.0
    state: str = "foreground"  # foreground | running | finished | stopped
    ended_at: Optional[float] = None
    exit_code: Optional[int] = None
    stopped_by: Optional[str] = None
    result: Optional[str] = None
    proc_cancel: threading.Event = field(default_factory = threading.Event)
    done: threading.Event = field(default_factory = threading.Event)
    # Set once the process exists: the window counts from here, like the old timeout did.
    spawned: threading.Event = field(default_factory = threading.Event)
    # Set once the process has ended: its result is moments away, so it is not moved any more.
    exited: threading.Event = field(default_factory = threading.Event)
    lock: threading.Lock = field(default_factory = threading.Lock)
    ring: deque = field(default_factory = deque)
    ring_chars: int = 0
    total_chars: int = 0
    total_lines: int = 0
    _paced_chars: int = 0
    _pace_mark: float = 0.0
    forward: Optional[Callable[[str], None]] = None
    # Its chat was deleted: the record goes as soon as the process has ended.
    discard: bool = False
    # Of the whole source: `command` is a preview, so a long script would not match itself.
    source_digest: str = ""
    # The model has been told the task ended (by a status, or the completion note).
    end_seen: bool = False
    # Line count at the previous status, for "no new output" pacing.
    status_seen_lines: int = -1
    status_seen_at: float = 0.0
    running_answers: int = 0

    # -- output -----------------------------------------------------------------
    def tee(self, text: str) -> None:
        """Output sink handed to the executor: keeps the latest output and feeds the card while foreground."""
        if not text:
            return
        with self.lock:
            forward = self.forward
            self.ring.append(text)
            self.ring_chars += len(text)
            self.total_chars += len(text)
            self.total_lines += text.count("\n")
            while self.ring_chars > _RING_CHARS and len(self.ring) > 1:
                self.ring_chars -= len(self.ring.popleft())
        if forward is not None:
            try:
                forward(text)
            except Exception:  # noqa: BLE001 - an observer must never kill the tool
                logger.debug("background task forward raised", exc_info = True)
        elif self.state != "foreground":
            self._pace(len(text))

    def _pace(self, chars: int) -> None:
        """Runs on the executor's reader thread, so sleeping here throttles the pipe, not the server."""
        self._paced_chars += chars
        if self._paced_chars < _PACE_EVERY:
            return
        now = time.monotonic()
        due = self._pace_mark + self._paced_chars / _BACKGROUND_READ_RATE
        self._paced_chars = 0
        if due > now and not self.proc_cancel.is_set():
            time.sleep(min(due - now, 1.0))
            now = time.monotonic()
        self._pace_mark = now

    def output_lines(self) -> int:
        with self.lock:
            open_tail = bool(self.ring) and not self.ring[-1].endswith("\n")
            return self.total_lines + (1 if open_tail else 0)

    def tail(self, lines: int, max_chars: int) -> tuple[list[str], int]:
        """Latest `lines` lines (ANSI and carriage-return progress collapsed) and the total line count."""
        with self.lock:
            text = "".join(self.ring)
            total = self.total_lines + (1 if text and not text.endswith("\n") else 0)
        text = _ANSI_RE.sub("", text)
        rows = []
        for raw in text.split("\n"):
            # A progress bar redraws with \r: the last frame is what a terminal would show.
            row = raw.rstrip("\r").split("\r")[-1]
            if len(row) > _LINE_CHARS:
                row = row[:_LINE_CHARS] + " ..."
            rows.append(row)
        if rows and rows[-1] == "":
            rows.pop()
        rows = rows[-lines:] if lines > 0 else []
        # Character cap from the end, so the newest lines survive.
        kept: list[str] = []
        used = 0
        for row in reversed(rows):
            if kept and used + len(row) + 1 > max_chars:
                break
            kept.append(row)
            used += len(row) + 1
        kept.reverse()
        return kept, total

    # -- state ------------------------------------------------------------------
    def running(self) -> bool:
        return not self.done.is_set()

    def elapsed_s(self) -> float:
        end = self.ended_at if self.ended_at is not None else time.time()
        return max(0.0, end - self.started_at)

    def stop(self, by: str) -> bool:
        """Ask the process group to end; False when it had already ended."""
        with self.lock:
            if self.done.is_set():
                return False
            if self.stopped_by is None:
                self.stopped_by = by
        self.proc_cancel.set()
        return True

    def public(self, lines: int = _DEFAULT_LINES) -> dict:
        rows, total = self.tail(lines, 64 * 1024)
        return {
            "id": self.uid,
            "label": self.label,
            "kind": self.kind,
            "command": self.command[:2000],
            "thread_id": self.thread_id,
            "state": self.state if self.state != "foreground" else "running",
            "started_at": self.started_at,
            "backgrounded_at": self.backgrounded_at,
            "ended_at": self.ended_at,
            "elapsed_s": round(self.elapsed_s(), 1),
            "exit_code": self.exit_code,
            "stopped_by": self.stopped_by,
            "output_lines": total,
            "tail": "\n".join(rows),
        }


# -- registry --------------------------------------------------------------------

_registry_lock = threading.Lock()
_tasks: "dict[str, ToolTask]" = {}
# Random, not a counter: ids in a chat's stored results must not name a new task after a restart.
_LABEL_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"


def _new_label() -> str:
    # Called with task.lock held; task.lock is always taken before _registry_lock.
    with _registry_lock:
        used = {t.label for t in _tasks.values()}
        while True:
            label = "bg-" + "".join(secrets.choice(_LABEL_ALPHABET) for _ in range(4))
            if label not in used:
                return label


def _account_id() -> str:
    from utils.account_context import current_account_id
    return current_account_id()


def _expire_locked() -> None:
    """Records of ended tasks go after a day in every chat, not only in one that runs another task."""
    now = time.time()
    for uid, task in list(_tasks.items()):
        if task.done.is_set() and (task.discard or now - (task.ended_at or now) > _KEEP_FINISHED_S):
            _tasks.pop(uid, None)


def _prune_locked(account_id: str, thread_id: str) -> None:
    _expire_locked()
    ended = sorted(
        (
            t
            for t in _tasks.values()
            if t.account_id == account_id and t.thread_id == thread_id and t.done.is_set()
        ),
        key = lambda t: t.ended_at or 0,
        reverse = True,
    )
    for task in ended[_KEEP_FINISHED_PER_CHAT:]:
        _tasks.pop(task.uid, None)


def thread_tasks(thread_id: str, account_id: Optional[str] = None) -> list[ToolTask]:
    account_id = account_id or _account_id()
    with _registry_lock:
        _expire_locked()
        tasks = [
            t
            for t in _tasks.values()
            if t.account_id == account_id and t.thread_id == thread_id and t.state != "foreground"
        ]
    return sorted(tasks, key = lambda t: t.started_at)


def _room_locked(account_id: str, thread_id: str) -> bool:
    mine = total = 0
    for task in _tasks.values():
        if task.state != "running" or task.done.is_set():
            continue
        total += 1
        if task.account_id == account_id and task.thread_id == thread_id:
            mine += 1
    return mine < max_running_per_chat() and total < max_running_total()


def has_room(thread_id: str) -> bool:
    """Early check only: admission is decided again, atomically, when a call is handed off."""
    with _registry_lock:
        return _room_locked(_account_id(), thread_id)


def get_task(uid: str, account_id: Optional[str] = None) -> Optional[ToolTask]:
    account_id = account_id or _account_id()
    with _registry_lock:
        _expire_locked()
        task = _tasks.get(uid)
    if task is None or task.account_id != account_id or task.state == "foreground":
        return None
    return task


def _label_key(ref: Any) -> str:
    text = str(ref or "").strip().lower()
    text = re.sub(r"^(?:task\s*)?#?", "", text).strip()
    text = re.sub(r"^bg[-_ ]?", "", text)
    return text


def find_task(thread_id: str, ref: Any) -> Optional[ToolTask]:
    """Lenient: bg-k3f9, bgk3f9, k3f9, "task bg-k3f9" all name the same task."""
    key = _label_key(ref)
    if not key:
        return None
    for task in thread_tasks(thread_id):
        if _label_key(task.label) == key:
            return task
    return None


def _digest(source: str) -> str:
    return hashlib.sha256((source or "").strip().encode("utf-8", "surrogatepass")).hexdigest()


def running_duplicate(thread_id: str, kind: str, command: str) -> Optional[ToolTask]:
    wanted = _digest(command)
    for task in thread_tasks(thread_id):
        if task.running() and task.kind == kind and task.source_digest == wanted:
            return task
    return None


def stop_threads(
    thread_ids,
    by: str = "chat_deleted",
    account_id: Optional[str] = None,
) -> int:
    """Stop and forget this account's tasks of these chats. Thread ids are client-chosen and can
    repeat across accounts, so the account scopes it, as in active_generations.cancel_thread."""
    wanted = {str(t) for t in thread_ids or () if t}
    if not wanted:
        return 0
    scope = account_id or _account_id()
    with _registry_lock:
        tasks = [t for t in _tasks.values() if t.thread_id in wanted and t.account_id == scope]
        for task in tasks:
            task.discard = True
        _expire_locked()
    return sum(1 for task in tasks if task.stop(by))


def stop_account(account_id: str) -> int:
    with _registry_lock:
        tasks = [t for t in _tasks.values() if t.account_id == account_id]
    return sum(1 for task in tasks if task.stop("account"))


def stop_all(by: str = "shutdown", wait_s: float = 5.0) -> int:
    with _registry_lock:
        tasks = list(_tasks.values())
    stopped = [task for task in tasks if task.stop(by)]
    deadline = time.monotonic() + wait_s
    for task in stopped:
        task.done.wait(max(0.0, deadline - time.monotonic()))
    return len(stopped)


# -- running a call --------------------------------------------------------------


def _command_preview(text: str) -> str:
    text = (text or "").strip()
    return text if len(text) <= 4000 else text[:4000] + " ..."


def sleep_only(kind: str, command: str) -> bool:
    """A call that only waits is never moved: waiting for a task is what `wait` is for."""
    text = (command or "").strip()
    if kind == "terminal":
        return re.match(r"\A(?:sleep|timeout)\s+\S+\s*\Z", text) is not None
    if kind == "python":
        body = [
            line.strip()
            for line in text.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        return bool(body) and all(
            re.match(r"\A(?:import time|from time import sleep|(?:time\.)?sleep\(.*\))\Z", line)
            for line in body
        )
    return False


def run_backgroundable(
    kind: str,
    command: str,
    run: Callable[[ToolTask], str],
    *,
    thread_id: str,
    session_id: Optional[str],
    window_s: float,
    explicit: bool,
    turn_cancel: Optional[threading.Event],
    card_callback: Optional[Callable[[str], None]],
    enter: Callable[[], Any],
) -> str:
    """Run `run(task)` on an owner thread; return its result, or the background note past the window.

    `enter` returns a context manager entered on the owner thread around the call (the session's
    in-flight hold), so it lasts as long as the process does.
    """
    account_id = _account_id()
    task = ToolTask(
        uid = uuid.uuid4().hex,
        label = "",
        kind = kind,
        command = _command_preview(command),
        account_id = account_id,
        thread_id = thread_id,
        session_id = session_id,
        explicit = explicit,
        window_s = window_s,
        source_digest = _digest(command),
    )
    task.forward = card_callback
    with _registry_lock:
        _tasks[task.uid] = task

    def _owner() -> None:
        result: str
        try:
            with enter():
                result = run(task)
        except BaseException as exc:  # noqa: BLE001 - recorded as the task's result
            logger.warning("background task %s raised", task.uid, exc_info = True)
            result = f"Execution error: {exc}"
        with task.lock:
            task.result = result
            task.ended_at = time.time()
            if task.state != "foreground":
                task.state = "stopped" if task.stopped_by is not None else "finished"
            task.forward = None
        task.done.set()
        if task.state == "foreground" or task.discard:
            # Never handed off (an ordinary call), or its chat is gone.
            with _registry_lock:
                _tasks.pop(task.uid, None)
        else:
            with _registry_lock:
                _prune_locked(task.account_id, task.thread_id)

    owner = threading.Thread(
        target = contextvars.copy_context().run,
        args = (_owner,),
        daemon = True,
        name = f"tool-task-{kind}",
    )
    owner.start()

    deadline = None
    while True:
        if task.done.wait(_POLL_S):
            return task.result or ""
        if turn_cancel is not None and turn_cancel.is_set():
            # Stop during the foreground window: cancelled exactly as before.
            task.proc_cancel.set()
            task.done.wait(30)
            return task.result if task.result is not None else "Execution cancelled."
        if deadline is None:
            if task.spawned.is_set():
                deadline = time.monotonic() + max(0.0, window_s)
            continue
        if time.monotonic() >= deadline and not task.exited.is_set():
            break

    with task.lock:
        if task.done.is_set():
            return task.result or ""
        # Admission and the state change under one registry lock, so calls reaching the limit
        # together cannot all take the last slot.
        with _registry_lock:
            admitted = _room_locked(account_id, thread_id)
            if admitted:
                task.state = "running"
        if admitted:
            # Under the lock the owner also takes to record the end, so the task is never lost.
            task.label = _new_label()
            task.backgrounded_at = time.time()
            task.forward = None
    if not admitted:
        return _refused_at_handoff(task)
    return handoff_text(task)


# -- model-facing text --------------------------------------------------------------


def format_duration(seconds: float) -> str:
    seconds = int(round(max(0.0, seconds)))
    if seconds < 60:
        return f"{seconds} second{'s' if seconds != 1 else ''}"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes} minute{'s' if minutes != 1 else ''}"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min" if minutes else f"{hours} h"


def _defuse(text: str) -> str:
    from .tools import _defuse_sentinels
    return _defuse_sentinels(text)


def _tail_block(task: ToolTask, lines: int, max_chars: int, *, heading: str) -> str:
    rows, total = task.tail(lines, max_chars)
    if not rows:
        return "No output yet."
    if total > len(rows):
        note = f"{heading} (last {len(rows)} of {total} lines):"
    else:
        note = f"{heading}:"
    return note + "\n" + _defuse("\n".join(rows))


def _ref(task: ToolTask) -> str:
    return f'{{"task_id": "{task.label}"}}'


def _refused_at_handoff(task: ToolTask) -> str:
    """No room left when the window ended: the call is stopped as it was before this feature."""
    task.proc_cancel.set()
    task.done.wait(30)
    body = _tail_block(task, _HANDOFF_LINES, _HANDOFF_CHARS, heading = "Output so far")
    status = "" if task.explicit else f"\nExecution timed out after {int(task.window_s)} seconds."
    return (
        f"{body}{status}\n[Not moved to the background, so it was stopped: this chat already has "
        f"the most background tasks running at once. Stop one with {BACKGROUND_TASK_TOOL_NAME} first.]"
    ) + _ui_envelope(task.result or "")


def _ui_envelope(result: str) -> str:
    """The executor's file and image sentinels, which stay last; the card reads its chips from them."""
    starts = [i for i in (result.find("\n__FILES__:"), result.find("\n__IMAGES__:")) if i != -1]
    return result[min(starts) :] if starts else ""


def _estimated_tokens(text: str) -> float:
    # Conservative: dense output runs near 3 characters a token.
    return len(text) / 3 + 1


def handoff_text(task: ToolTask) -> str:
    """The task id always survives; the output tail gets what the request's result budget leaves."""
    from .tools import _fit_tail_to_room, _request_result_room

    if task.explicit:
        opening = f"Started in the background as task {task.label}, and it keeps running."
    else:
        opening = (
            f"Still running after {format_duration(task.window_s)}, so it moved to the "
            f"background as task {task.label} and keeps running."
        )
    # The card recognizes the handoff by this opening and the progress line, in both forms.
    compact = (
        f"[{opening} Do not start it again.\n"
        f"- See its progress: {BACKGROUND_TASK_TOOL_NAME} with {_ref(task)}]"
    )
    status = (
        f"[{opening} Do not start it again.\n"
        f"- See its progress: {BACKGROUND_TASK_TOOL_NAME} with {_ref(task)}\n"
        f'- Wait for it to finish: {BACKGROUND_TASK_TOOL_NAME} with {{"task_id": "{task.label}", "action": "wait"}}\n'
        f'- Stop it: {BACKGROUND_TASK_TOOL_NAME} with {{"task_id": "{task.label}", "action": "stop"}}\n'
        "If there is nothing else to do now, tell the user it is running in the background and end your reply.]"
    )
    room = _request_result_room()
    if room is not None and _estimated_tokens(status) * 2 > room:
        status = compact
    rows, total = task.tail(_HANDOFF_LINES, _HANDOFF_CHARS)
    if not rows:
        return f"No output yet.\n{status}"
    text = _defuse("\n".join(rows))
    heading_reserve = _estimated_tokens("Output so far (last 30 of 100000 lines):")
    fitted = _fit_tail_to_room(text, _estimated_tokens(status) + heading_reserve)
    if not fitted:
        return f"Output so far: left out to fit this chat's room.\n{status}"
    shown = fitted.count("\n") + 1
    heading = (
        f"Output so far (last {shown} of {total} lines):" if total > shown else "Output so far:"
    )
    return f"{heading}\n{fitted}\n{status}"


def _cpu_limit_s() -> Optional[int]:
    try:
        return int(os.environ.get("UNSLOTH_STUDIO_SANDBOX_CPU_S", "600"))
    except ValueError:
        return None


def _state_line(task: ToolTask) -> str:
    elapsed = format_duration(task.elapsed_s())
    if task.running():
        moved = (
            ""
            if task.explicit or task.backgrounded_at is None
            else f" (moved to the background after {format_duration(task.window_s)})"
        )
        return f"State: running for {elapsed}{moved}"
    if task.state == "stopped" and task.stopped_by:
        return f"State: {STOPPED_BY_TEXT.get(task.stopped_by, 'stopped')} after {elapsed}"
    code = task.exit_code
    if code is None:
        return f"State: ended after {elapsed}"
    line = f"State: finished after {elapsed}, exit code {code}"
    if code in (-_SIGXCPU, 128 + _SIGXCPU):
        limit = _cpu_limit_s()
        line += " (stopped by the sandbox CPU-time limit" + (
            f" of {limit} CPU seconds)" if limit else ")"
        )
    return line


def _first_line(command: str, limit: int = 200) -> str:
    first = command.strip().splitlines()[0] if command.strip() else ""
    more = len(command.strip().splitlines()) > 1
    if len(first) > limit:
        first, more = first[:limit], True
    return first + (" ..." if more else "")


def status_text(
    task: ToolTask,
    lines: int,
    *,
    heading: str = "Output",
) -> str:
    head = f"Task {task.label} ({task.kind}): {_first_line(task.command)}\n{_state_line(task)}"
    return head + "\n" + _tail_block(task, lines, 12000, heading = heading)


def list_text(thread_id: str) -> str:
    tasks = thread_tasks(thread_id)
    if not tasks:
        return "There are no background tasks in this chat."
    rows = []
    for task in tasks:
        state = _state_line(task).removeprefix("State: ")
        rows.append(f"- {task.label}: {state}: {_first_line(task.command, 120)}")
    return (
        "Background tasks in this chat:\n"
        + "\n".join(rows)
        + f'\nCall {BACKGROUND_TASK_TOOL_NAME} with {{"task_id": "<id>"}} to see a task\'s output.'
    )


def completion_notes(
    thread_id: Optional[str],
    *,
    skip: Optional[ToolTask] = None,
    max_chars: Optional[int] = None,
) -> str:
    """One line per task that ended since the model last looked; each is reported once.

    With `max_chars`, a note that does not fit is kept for a later result instead.
    """
    if not thread_id:
        return ""
    notes: list[str] = []
    used = 0
    for task in thread_tasks(thread_id):
        if task is skip or task.running() or task.end_seen:
            continue
        state = _state_line(task).removeprefix("State: ")
        note = (
            f"[Background task {task.label} ({_first_line(task.command, 80)}) has ended: {state}. "
            f"See its output with {BACKGROUND_TASK_TOOL_NAME} {_ref(task)}.]"
        )
        if max_chars is not None and used + len(note) + 2 > max_chars:
            continue
        task.end_seen = True
        used += len(note) + 2
        notes.append(note)
    return "\n".join(notes)


def notes_room(result: str) -> Optional[int]:
    """Characters left for completion notes after `result`, or None when the room is not priced."""
    from .tools import _request_result_room

    room = _request_result_room()
    if room is None:
        return None
    return max(0, int((room - _estimated_tokens(result)) * 3))


def append_notes(result: str, notes: str) -> str:
    """Before the UI sentinels, which must stay last."""
    if not notes:
        return result
    cut = len(result)
    for marker in ("\n__FILES__:", "\n__IMAGES__:"):
        index = result.find(marker)
        if index != -1:
            cut = min(cut, index)
    return result[:cut].rstrip("\n") + "\n\n" + notes + result[cut:]


def _int_arg(value: Any, default: int, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


_ACTIONS = {
    "status": "status",
    "check": "status",
    "log": "status",
    "logs": "status",
    "tail": "status",
    "output": "status",
    "read": "status",
    "wait": "wait",
    "stop": "stop",
    "kill": "stop",
    "cancel": "stop",
    "terminate": "stop",
    "list": "list",
}


def execute_background_task(
    arguments: Any,
    *,
    thread_id: Optional[str],
    cancel_event: Optional[threading.Event] = None,
    timeout: Optional[float] = None,
    output_callback: Optional[Callable[[str], None]] = None,
) -> str:
    if not thread_id:
        return "Error: background tasks are only available in a saved chat."
    args = arguments if isinstance(arguments, dict) else {"task_id": arguments}
    ref = next(
        (
            args.get(key)
            for key in ("task_id", "id", "task", "taskId")
            if args.get(key) not in (None, "")
        ),
        None,
    )
    action = _ACTIONS.get(str(args.get("action") or "status").strip().lower())
    if action is None:
        return 'Error: action must be "status", "wait" or "stop".'
    lines = _int_arg(args.get("lines"), _DEFAULT_LINES, 1, _MAX_LINES)
    tasks = thread_tasks(thread_id)
    if action == "list" or (ref is None and action == "status" and len(tasks) != 1):
        return list_text(thread_id)
    if ref is None:
        if len(tasks) == 1:
            task = tasks[0]
        elif action == "stop":
            return "Error: say which task to stop with task_id.\n" + list_text(thread_id)
        else:
            running = [t for t in tasks if t.running()]
            if len(running) != 1:
                return "Error: say which task with task_id.\n" + list_text(thread_id)
            task = running[0]
    else:
        task = find_task(thread_id, ref)
        if task is None:
            return (
                f'Error: there is no background task "{ref}" in this chat. Background tasks end '
                "when Unsloth Studio restarts, and ended ones are forgotten after a day.\n"
                + list_text(thread_id)
            )

    if action == "stop":
        if not task.stop("model"):
            task.end_seen = True
            return "It had already ended.\n" + status_text(task, min(lines, 20))
        task.done.wait(10)
        task.end_seen = True
        return f"Stopped task {task.label}.\n" + status_text(
            task, min(lines, 20), heading = "Last output"
        )

    if action == "wait":
        limit = _MAX_WAIT_S if timeout is None else max(1, min(_MAX_WAIT_S, int(timeout)))
        wait_s = _int_arg(
            args.get("wait_seconds", args.get("seconds")), min(_DEFAULT_WAIT_S, limit), 1, limit
        )
        waited = _wait_for(task, wait_s, cancel_event, output_callback)
        if task.running():
            prefix = (
                "Stopped waiting; the task is still running.\n"
                if cancel_event is not None and cancel_event.is_set()
                else f"Waited {format_duration(waited)}; it is still running.\n"
            )
            task.running_answers += 1
            return prefix + status_text(task, lines) + _loop_hint(task)
        task.end_seen = True
        task.running_answers = 0
        return status_text(task, lines)

    # status
    now = time.monotonic()
    prefix = ""
    if (
        task.running()
        and task.status_seen_lines == task.output_lines()
        and now - task.status_seen_at < _PACED_STATUS_WINDOW_S
    ):
        _wait_for(task, _PACED_STATUS_WAIT_S, cancel_event, output_callback, until_output = True)
        if task.running() and task.output_lines() == task.status_seen_lines:
            prefix = "No new output since the last check.\n"
    task.status_seen_lines = task.output_lines()
    task.status_seen_at = time.monotonic()
    if task.running():
        task.running_answers += 1
        return prefix + status_text(task, lines) + _loop_hint(task)
    task.end_seen = True
    task.running_answers = 0
    return status_text(task, lines)


def _loop_hint(task: ToolTask) -> str:
    if task.running_answers >= 3:
        return (
            "\n[It is still running. Checking again and again uses up this reply; if there is "
            "nothing else to do, tell the user it is running in the background and end your reply.]"
        )
    return ""


def _wait_for(
    task: ToolTask,
    seconds: float,
    cancel_event: Optional[threading.Event],
    output_callback: Optional[Callable[[str], None]],
    *,
    until_output: bool = False,
) -> float:
    """Wait for the task to end (or, with until_output, for new output); streams new lines to the card."""
    start = time.monotonic()
    deadline = start + seconds
    seen_lines = task.output_lines()
    with task.lock:
        seen_total = task.total_chars
    streamed = 0
    while time.monotonic() < deadline:
        if task.done.wait(_POLL_S * 2.5):
            break
        if cancel_event is not None and cancel_event.is_set():
            break
        if until_output and task.output_lines() != seen_lines:
            break
        if output_callback is not None and streamed < 200_000:
            with task.lock:
                fresh = task.total_chars - seen_total
                text = "".join(task.ring) if fresh > 0 else ""
                seen_total = task.total_chars
            if fresh > 0:
                chunk = text[-fresh:]
                streamed += len(chunk)
                try:
                    output_callback(_ANSI_RE.sub("", chunk))
                except Exception:  # noqa: BLE001
                    pass
    return time.monotonic() - start


BACKGROUND_TASK_TOOL = {
    "type": "function",
    "function": {
        "name": BACKGROUND_TASK_TOOL_NAME,
        "description": (
            "Check on, wait for, or stop a python or terminal call running in the background in "
            "this chat. A call still running at the time limit moves to the background by itself, "
            'and its result gives the task id (for example bg-k3f9). action "status" (the default) '
            "shows whether it is still running, its exit code, and its latest output; with no "
            'task_id it lists this chat\'s tasks. "wait" waits until it finishes or wait_seconds '
            'pass. "stop" ends it. Use "wait" instead of sleep.'
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "The task id from the earlier result, for example bg-k3f9.",
                },
                "action": {
                    "type": "string",
                    "enum": ["status", "wait", "stop"],
                    "description": "Default status.",
                },
                "lines": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": _MAX_LINES,
                    "description": f"How many of the latest output lines to show. Default {_DEFAULT_LINES}.",
                },
                "wait_seconds": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": _MAX_WAIT_S,
                    "description": f"For wait: the longest to wait. Default {_DEFAULT_WAIT_S}.",
                },
            },
            "required": [],
        },
    },
}

BACKGROUND_PARAM = {
    "type": "boolean",
    "description": (
        "Set true only for a server or a job that keeps running for minutes: you get a task id "
        "after a few seconds and check it with background_task. A call that ends sooner returns "
        "its normal result. Calls still running at the time limit move to the background anyway."
    ),
}


def offers_background_tasks(tools) -> bool:
    """A loop moves long calls to the background only when the model can check on them."""
    return any(
        isinstance(tool, dict)
        and (tool.get("function") or {}).get("name") == BACKGROUND_TASK_TOOL_NAME
        for tool in tools or ()
    )


def with_background_tools(tools: list[dict]) -> list[dict]:
    """Add `background` to python/terminal and offer background_task; never mutates the input."""
    if background_disabled():
        # Never offered while off: a model would expect a handoff that cannot come.
        return tools
    names = {(t.get("function") or {}).get("name") for t in tools if isinstance(t, dict)}
    if not names & {"python", "terminal"}:
        return tools
    out: list[dict] = []
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if fn and fn.get("name") in ("python", "terminal"):
            params = fn.get("parameters") or {}
            props = dict(params.get("properties") or {})
            props["background"] = BACKGROUND_PARAM
            tool = {
                **tool,
                "function": {**fn, "parameters": {**params, "properties": props}},
            }
        out.append(tool)
    if BACKGROUND_TASK_TOOL_NAME not in names:
        out.append(BACKGROUND_TASK_TOOL)
    return out
