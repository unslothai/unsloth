# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Claw jobs: create and edit them, build a run's prompt, and decide what reaches the owner."""

from __future__ import annotations

import difflib
import re
import unicodedata
from datetime import datetime, timezone as dt_timezone
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

from core.claw import store, workspace

HEARTBEAT_SLUG = "heartbeat"
MAX_JOBS = 50
MIN_TIMEOUT_S = 60
MAX_TIMEOUT_S = 7200

_ACTION_ALIASES = {
    "add": "add",
    "create": "add",
    "new": "add",
    "schedule": "add",
    "make": "add",
    "update": "update",
    "edit": "update",
    "modify": "update",
    "change": "update",
    "set": "update",
    "focus": "update",
    "pause": "pause",
    "disable": "pause",
    "stop": "pause",
    "suspend": "pause",
    "resume": "resume",
    "enable": "resume",
    "unpause": "resume",
    "start": "resume",
    "delete": "delete",
    "remove": "delete",
    "rm": "delete",
    "cancel": "delete",
    "drop": "delete",
    "run": "run",
    "run_now": "run",
    "trigger": "run",
    "now": "run",
    "test": "run",
    "list": "list",
    "ls": "list",
    "show": "list",
    "get": "list",
    "status": "list",
}
_ARG_ALIASES = {
    "name": ("name", "job", "title", "id", "slug", "job_name"),
    "schedule": ("schedule", "when", "cron", "every", "time", "frequency", "interval", "at"),
    "goal": (
        "goal",
        "instructions",
        "prompt",
        "task",
        "description",
        "message",
        "what",
        "instruction",
    ),
    "focus": ("focus", "current_focus"),
    "deliver": ("deliver", "notify", "delivery", "report"),
    "enabled": ("enabled", "active"),
    "max_minutes": ("max_minutes", "timeout_minutes", "timeout"),
}
_DELIVER_ALIASES = {
    "on_finding": "on_finding",
    "finding": "on_finding",
    "findings": "on_finding",
    "on finding": "on_finding",
    "on-finding": "on_finding",
    "onfinding": "on_finding",
    "yes": "on_finding",
    "true": "on_finding",
    "important": "on_finding",
    "changes": "on_finding",
    "always": "always",
    "all": "always",
    "every": "always",
    "every run": "always",
    "each": "always",
    "never": "never",
    "no": "never",
    "false": "never",
    "none": "never",
    "silent": "never",
}


def _run_limit_s(value: Any) -> int:
    """max_minutes as seconds, within MIN_TIMEOUT_S and MAX_TIMEOUT_S."""
    try:
        minutes = float(str(value).strip().lower().removesuffix("min").removesuffix("m"))
    except ValueError:
        raise JobError(
            f"max_minutes must be a number of minutes, {MIN_TIMEOUT_S // 60} to "
            f"{MAX_TIMEOUT_S // 60}."
        ) from None
    return max(MIN_TIMEOUT_S, min(MAX_TIMEOUT_S, round(minutes * 60)))


class JobError(ValueError):
    pass


def _pick(args: dict, key: str) -> Any:
    for alias in _ARG_ALIASES[key]:
        if alias in args and args[alias] not in (None, ""):
            return args[alias]
    return None


def normalize_action(value: Any) -> str:
    action = str(value or "list").strip().lower().replace("-", "_").replace(" ", "_")
    return _ACTION_ALIASES.get(action, action)


def normalize_deliver(value: Any) -> str:
    if isinstance(value, bool):
        return "on_finding" if value else "never"
    text = " ".join(str(value or "on_finding").strip().lower().replace("_", " ").split())
    resolved = _DELIVER_ALIASES.get(text) or _DELIVER_ALIASES.get(text.replace(" ", "_"))
    if resolved is None:
        raise JobError(f"deliver must be one of on_finding, always, never (got '{value}').")
    return resolved


def _local(ms: Optional[int], tz: str) -> str:
    if not ms:
        return "never"
    try:
        zone = ZoneInfo(tz)
    except Exception:
        zone = ZoneInfo("UTC")
    return (
        datetime.fromtimestamp(ms / 1000, tz = dt_timezone.utc)
        .astimezone(zone)
        .strftime("%a %Y-%m-%d %H:%M")
    )


_DELIVERY_WORDS = {"always": "always sends", "on_finding": "sends findings", "never": "silent"}
_OUTCOME_WORDS = {
    "finding": "found something",
    "nothing": "nothing new",
    "finding-repeat": "repeat, held back",
    "unreported": "no report",
}


def _when(ms: Optional[int], tz: str) -> str:
    """A time as it reads on a phone: today 09:00, tomorrow 09:00, Mon 09:00 within the week,
    else Mon 6 Apr 09:00."""
    if not ms:
        return "never"
    try:
        zone = ZoneInfo(tz)
    except Exception:
        zone = ZoneInfo("UTC")
    when = datetime.fromtimestamp(ms / 1000, tz = dt_timezone.utc).astimezone(zone)
    today = datetime.fromtimestamp(store.now_ms() / 1000, tz = dt_timezone.utc).astimezone(zone)
    days = (when.date() - today.date()).days
    clock = when.strftime("%H:%M")
    named = {0: "today", 1: "tomorrow", -1: "yesterday"}
    if days in named:
        return f"{named[days]} {clock}"
    if 0 < days < 7:
        return f"{when:%a} {clock}"
    return f"{when:%a} {when.day} {when:%b} {clock}"


def describe(job: dict) -> str:
    """A Markdown list item: name and schedule, then delivery, state and last run in italics."""
    from core.claw.schedule_text import describe_schedule

    tz = job["timezone"]
    detail = [_DELIVERY_WORDS.get(job["deliver"], job["deliver"])]
    detail.append(f"next {_when(job['nextRunAt'], tz)}" if job["enabled"] else "paused")
    last = next(iter(store.recent_runs(job["id"], 1)), None)
    if last and last["status"] in ("queued", "running"):
        detail.append(
            f"{last['status']} since {_when(last.get('startedAt') or last['createdAt'], tz)}"
        )
    elif last:
        outcome = last.get("outcome") or last.get("errorCode") or last["status"]
        outcome = _OUTCOME_WORDS.get(outcome, str(outcome).replace("_", " "))
        detail.append(f"last {_when(last.get('finishedAt') or last['createdAt'], tz)}: {outcome}")
    return f"- **{job['slug']}** · {describe_schedule(job['schedule'])}\n  _{' · '.join(detail)}_"


def list_text() -> str:
    jobs = [job for job in store.list_jobs() if job["kind"] == "job"]
    if not jobs:
        return "No jobs yet."
    jobs.sort(key = lambda job: (not job["enabled"], job["nextRunAt"] or 0))
    on = sum(1 for job in jobs if job["enabled"])
    counts = [f"{n} {word}" for n, word in ((on, "on"), (len(jobs) - on, "paused")) if n]
    return f"**Jobs** · {', '.join(counts)}\n" + "\n".join(describe(job) for job in jobs)


def _find(name: Any, *, heartbeat: bool = False) -> dict:
    """A job by its exact name; the heartbeat too when `heartbeat`, as only a run applies to it."""
    slug = workspace.slugify(str(name or ""))
    if not slug:
        raise JobError("name is required. Use job with action list to see the jobs.")
    job = store.get_job(slug)
    if job is not None and (job["kind"] == "job" or heartbeat):
        return job
    if job is not None:
        raise JobError(
            "The heartbeat can only be run now. It is turned on and off with /heartbeat on|off "
            "or in the Jobs tab."
        )
    # Exact names only: guessing the closest job would let a typo delete or change another one.
    jobs = [j for j in store.list_jobs() if j["kind"] == "job"]
    close = difflib.get_close_matches(slug, [j["slug"] for j in jobs], n = 1, cutoff = 0.6)
    hint = f" Did you mean '{close[0]}'?" if close else ""
    names = ", ".join(j["slug"] for j in jobs) or "none"
    raise JobError(f"No job named '{slug}'.{hint} Jobs: {names}.")


def _schedule(text: Any, tz: str) -> dict:
    from core.claw.schedule_text import ScheduleTextError, parse_schedule_text
    if isinstance(text, dict):
        from core.claw.schedule_text import validate_schedule
        try:
            return validate_schedule(text)
        except ScheduleTextError as exc:
            raise JobError(str(exc)) from None
    try:
        return parse_schedule_text(str(text or ""), tz, store.now_ms())
    except ScheduleTextError as exc:
        raise JobError(str(exc)) from None


def _next_run(
    schedule: dict,
    tz: str,
    anchor: Optional[int] = None,
) -> Optional[int]:
    from core.claw.schedule_text import next_run_ms
    return next_run_ms(schedule, tz, store.now_ms(), anchor)


def _first_run(schedule: dict, tz: str) -> int:
    first = _next_run(schedule, tz)
    if first is None:
        raise JobError("That schedule has no run in the future. Pick a later time.")
    return first


def create(
    name: Any,
    schedule_text: Any,
    goal: Any,
    deliver: Any,
    tz: str,
    *,
    timeout_s: int = 900,
    model: Optional[str] = None,
    focus: Optional[str] = None,
) -> dict:
    slug = workspace.slugify(str(name or ""))
    if not slug:
        raise JobError("name is required, e.g. morning-news.")
    if slug == HEARTBEAT_SLUG:
        raise JobError("'heartbeat' is reserved. Pick another name.")
    goal_text = str(goal or "").strip()
    if not goal_text:
        raise JobError("goal is required: what every run of the job must do.")
    if store.get_job(slug) is not None:
        raise JobError(f"A job named '{slug}' already exists. Use action update to change it.")
    if len([j for j in store.list_jobs() if j["kind"] == "job"]) >= MAX_JOBS:
        raise JobError(f"There are already {MAX_JOBS} jobs. Delete one first.")
    schedule = _schedule(schedule_text, tz)
    next_run = _first_run(schedule, tz)
    workspace.write_job_goal(slug, goal_text, focus)
    title = goal_text.splitlines()[0][:80]
    return store.create_job(
        slug,
        title,
        schedule,
        tz,
        normalize_deliver(deliver),
        next_run,
        timeout_s = max(MIN_TIMEOUT_S, min(MAX_TIMEOUT_S, int(timeout_s))),
        model = model,
    )


def confirmation(job: dict, verb: str) -> str:
    from core.claw.schedule_text import describe_schedule
    return (
        f"Job '{job['slug']}' {verb}: {describe_schedule(job['schedule'])} ({job['timezone']}), "
        f"next run {_local(job['nextRunAt'], job['timezone'])}, delivers {job['deliver']}, "
        f"up to {round(job['timeoutS'] / 60)} min a run"
        + ("" if job["enabled"] else ", paused")
        + "."
    )


def manage(
    args: dict,
    tz: str,
    *,
    default_timeout_s: int = 900,
    wake: Optional[Callable[[], None]] = None,
) -> str:
    """The `job` tool and slash commands. Returns text for the model or the owner."""
    if not isinstance(args, dict):
        args = {}
    action = normalize_action(args.get("action"))
    try:
        if action == "list":
            return list_text()
        if action == "add":
            job = create(
                _pick(args, "name"),
                _pick(args, "schedule"),
                _pick(args, "goal"),
                _pick(args, "deliver"),
                tz,
                timeout_s = (
                    _run_limit_s(_pick(args, "max_minutes"))
                    if _pick(args, "max_minutes") is not None
                    else default_timeout_s
                ),
                focus = _pick(args, "focus"),
            )
            if wake:
                wake()
            return confirmation(job, "created")
        job = _find(_pick(args, "name"), heartbeat = action == "run")
        if action == "update":
            fields: dict[str, Any] = {}
            schedule = _pick(args, "schedule")
            if schedule is not None:
                fields["schedule"] = _schedule(schedule, job["timezone"])
                fields["nextRunAt"] = _first_run(fields["schedule"], job["timezone"])
                fields["anchorAt"] = fields["nextRunAt"]
            goal = _pick(args, "goal")
            focus = _pick(args, "focus")
            if goal is not None:
                _, old_focus = workspace.read_job_goal(job["slug"])
                workspace.write_job_goal(
                    job["slug"], str(goal), str(focus) if focus is not None else old_focus
                )
                fields["title"] = str(goal).strip().splitlines()[0][:80]
            elif focus is not None:
                workspace.set_job_focus(job["slug"], str(focus))
            deliver = _pick(args, "deliver")
            if deliver is not None:
                fields["deliver"] = normalize_deliver(deliver)
            enabled = _pick(args, "enabled")
            if enabled is not None:
                fields["enabled"] = str(enabled).strip().lower() not in ("false", "0", "no", "off")
            limit = _pick(args, "max_minutes")
            if limit is not None:
                fields["timeoutS"] = _run_limit_s(limit)
            if not fields and goal is None and focus is None:
                return (
                    "Error: nothing to update. Give schedule, goal, focus, deliver, enabled or "
                    "max_minutes."
                )
            job = store.update_job(job["id"], **fields) if fields else store.get_job(job["slug"])
            if wake:
                wake()
            return confirmation(job, "updated") + (" Focus changed." if focus is not None else "")
        if action == "pause":
            job = store.update_job(job["id"], enabled = False)
            # A pause stops the schedule; a run already going is not cut short.
            last = next(iter(store.recent_runs(job["id"], 1)), None)
            running = last is not None and last["status"] == "running"
            return confirmation(job, "paused") + (
                " Its current run keeps going until it finishes." if running else ""
            )
        if action == "resume":
            next_run = _next_run(job["schedule"], job["timezone"], job.get("anchorAt"))
            job = store.update_job(
                job["id"], enabled = True, nextRunAt = next_run, consecutiveFailures = 0
            )
            if wake:
                wake()
            return confirmation(job, "resumed")
        if action == "delete":
            store.delete_job(job["id"])
            workspace.remove_job_files(job["slug"])
            return f"Job '{job['slug']}' deleted."
        if action == "run":
            # A manual run of its own, as Studio's Run now: the schedule and a pause stay as they are.
            if job["kind"] == "heartbeat":
                return _run_heartbeat(job, wake)
            if not store.request_run(job["id"]):
                return f"Job '{job['slug']}' is already running."
            if wake:
                wake()
            paused = "" if job["enabled"] else " The job stays paused afterwards."
            return (
                f"Job '{job['slug']}' will run now. Its result is delivered when it finishes "
                f"({job['deliver']}).{paused}"
            )
        return (
            f"Error: unknown action '{args.get('action')}'. Use one of list, add, update, pause, "
            "resume, delete, run."
        )
    except JobError as exc:
        return f"Error: {exc}"


def _run_heartbeat(job: dict, wake: Optional[Callable[[], None]]) -> str:
    tasks = workspace.heartbeat_tasks()
    if not tasks:
        # A scheduled heartbeat with nothing to check is skipped; one asked for says why it can't.
        raise JobError(
            "HEARTBEAT.md has no active tasks, so the heartbeat has nothing to check. Add one "
            "under ## Active first."
        )
    if not store.request_run(job["id"]):
        return "The heartbeat is already running."
    if wake:
        wake()
    count = "its task" if len(tasks) == 1 else f"its {len(tasks)} tasks"
    off = "" if job["enabled"] else " The heartbeat stays off afterwards."
    return (
        f"The heartbeat will check {count} now. It sends a message only if something needs "
        f"attention.{off}"
    )


def run_user_message(job: dict, now_ms: int, previous: Optional[dict]) -> str:
    goal, focus = workspace.read_job_goal(job["slug"])
    state = workspace.read_job_state(job["slug"])
    if previous:
        outcome = previous.get("outcome") or previous.get("errorCode") or previous["status"]
        last = f"last run {_local(previous.get('finishedAt') or previous['createdAt'], job['timezone'])}: {outcome}"
    else:
        last = "first run"
    stamp = _local(now_ms, job["timezone"])
    return (
        f"[Scheduled job \"{job['slug']}\" · {stamp} {job['timezone']} · {last}]\n\n"
        f"GOAL:\n{goal or '(empty)'}\n\n"
        f"CURRENT FOCUS:\n{focus or '(none)'}\n\n"
        f"PREVIOUS STATE:\n{state or 'First run, no state yet.'}\n\n"
        f"JOB DIRECTORY (for files and logs): jobs/{job['slug']}/\n"
        f"DELIVERY: {job['deliver']} "
        + {
            "on_finding": "(notify only when the goal's reporting condition is met)",
            "always": "(the message is always delivered; keep it short)",
            "never": "(nothing is delivered; still record the state)",
        }[job["deliver"]]
        + "\n\nDo the run now, then call job_done."
    )


def heartbeat_user_message(
    tasks: list[str], now_ms: int, tz: str, last_delivered: Optional[str]
) -> str:
    listing = "\n".join(f"- {task}" for task in tasks)
    last = (
        f"\n\nLast heartbeat message the owner received: {last_delivered}" if last_delivered else ""
    )
    # What the last check found, from its job_done state, as a job's run gets its own.
    state = workspace.read_job_state(HEARTBEAT_SLUG)
    return (
        f"[Heartbeat · {_local(now_ms, tz)} {tz}]\n\nActive tasks:\n{listing}{last}\n\n"
        f"PREVIOUS STATE:\n{state or 'First check, no state yet.'}\n\n"
        "Check the active tasks now, then call job_done."
    )


_ERROR_REPLY = re.compile(
    r"^\s*(error\b|http \d{3}|50[0-9]\b|loading model|connection (error|refused)|traceback \(most recent call last\))",
    re.IGNORECASE,
)


def looks_like_error(text: str) -> bool:
    text = (text or "").strip()
    return bool(text) and len(text) <= 400 and bool(_ERROR_REPLY.search(text))


# Numbers keep their sign and decimals: "-5%" and "+5%" are different findings.
_WORD = re.compile(r"[-+\u2212]?\d+(?:[.,]\d+)*|\w+|[^\w\s]")


def _words(text: Optional[str]) -> list[str]:
    # Symbols count as words ("Deploy: ✅" then "Deploy: ❌" is news); punctuation does not.
    return [
        word
        for word in _WORD.findall((text or "").lower())
        if len(word) > 1 or word.isalnum() or unicodedata.category(word).startswith("S")
    ]


def is_repeat(message: str, previous: Optional[str]) -> bool:
    """A word-for-word repeat of the last message sent, case and punctuation aside: the model
    decides what is news, and a changed word, number or status symbol may be it."""
    words = _words(message)
    return bool(words) and words == _words(previous)
