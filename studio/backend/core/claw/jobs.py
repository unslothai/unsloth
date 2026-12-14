# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Claw jobs: create and edit them, build a run's prompt, and decide what reaches the owner."""

from __future__ import annotations

import difflib
import re
from datetime import datetime, timezone as dt_timezone
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

from core.claw import store, workspace

DELIVER_VALUES = ("on_finding", "always", "never")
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


def describe(job: dict) -> str:
    from core.claw.schedule_text import describe_schedule

    state = "on" if job["enabled"] else "paused"
    last = next(iter(store.recent_runs(job["id"], 1)), None)
    last_text = ""
    if last:
        outcome = last.get("outcome") or last.get("errorCode") or last["status"]
        last_text = f", last run {_local(last.get('finishedAt') or last['createdAt'], job['timezone'])} ({outcome})"
    return (
        f"{job['slug']}: {describe_schedule(job['schedule'])} [{state}], delivers {job['deliver']}, "
        f"next {_local(job['nextRunAt'], job['timezone'])}{last_text}"
    )


def list_text() -> str:
    jobs = [job for job in store.list_jobs() if job["kind"] == "job"]
    if not jobs:
        return "No jobs yet."
    return "\n".join(describe(job) for job in jobs)


def _find(name: Any) -> dict:
    slug = workspace.slugify(str(name or ""))
    if not slug:
        raise JobError("name is required. Use job with action list to see the jobs.")
    job = store.get_job(slug)
    if job is not None and job["kind"] == "job":
        return job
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
        f"next run {_local(job['nextRunAt'], job['timezone'])}, delivers {job['deliver']}"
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
                _pick(args, "deliver") or "on_finding",
                tz,
                timeout_s = default_timeout_s,
                focus = _pick(args, "focus"),
            )
            if wake:
                wake()
            return confirmation(job, "created")
        job = _find(_pick(args, "name"))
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
            if not fields and goal is None and focus is None:
                return "Error: nothing to update. Give schedule, goal, focus, deliver or enabled."
            job = store.update_job(job["id"], **fields) if fields else store.get_job(job["slug"])
            if wake:
                wake()
            return confirmation(job, "updated") + (" Focus changed." if focus is not None else "")
        if action == "pause":
            job = store.update_job(job["id"], enabled = False)
            return confirmation(job, "paused")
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
    listing = "\n".join(f"{i + 1}. {task}" for i, task in enumerate(tasks))
    last = (
        f"\n\nLast heartbeat message the owner received: {last_delivered}" if last_delivered else ""
    )
    return f"[Heartbeat · {_local(now_ms, tz)} {tz}]\n\nActive tasks:\n{listing}{last}\n\nCheck them now, then call job_done."


_ERROR_REPLY = re.compile(
    r"^\s*(error\b|http \d{3}|50[0-9]\b|loading model|connection (error|refused)|traceback \(most recent call last\))",
    re.IGNORECASE,
)


def looks_like_error(text: str) -> bool:
    text = (text or "").strip()
    return bool(text) and len(text) <= 400 and bool(_ERROR_REPLY.search(text))


# A number keeps its sign and decimals: "-5%" and "+5%" are different findings.
_NUMBER = re.compile(r"[-+\u2212]?\d+(?:[.,]\d+)*")
_WORD = re.compile(_NUMBER.pattern + r"|\w+")


def normalized(text: str) -> str:
    return " ".join(_WORD.findall((text or "").lower()))


def is_repeat(
    message: str,
    previous: Optional[str],
    threshold: float = 0.9,
) -> bool:
    if not previous or not message:
        return False
    a, b = normalized(message).split(), normalized(previous).split()
    if a == b:
        return True
    # A changed number is news ("10 GB left", then "1 GB left"), however alike the words.
    if [w for w in a if _NUMBER.fullmatch(w)] != [w for w in b if _NUMBER.fullmatch(w)]:
        return False
    # By words, without autojunk: on long texts autojunk drops every common character, so a
    # lightly reworded finding would never count as a repeat.
    return difflib.SequenceMatcher(None, a, b, autojunk = False).ratio() >= threshold
