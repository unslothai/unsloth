# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import difflib
import math
import re
import threading
import unicodedata
from typing import Any, Callable, Optional

from core.claw import fit, store, workspace

HOUR_MS = 3600 * 1000
FINISHED_KEEP_MS = 7 * 24 * HOUR_MS
LATE_MS = 10 * 60 * 1000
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
    "stop": "stop",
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
    "model": ("model", "model_id", "llm"),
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
    try:
        minutes = float(str(value).strip().lower().removesuffix("min").removesuffix("m"))
        if not minutes >= 0:
            raise ValueError
    except ValueError:
        raise JobError(
            f"max_minutes must be a number of minutes, {MIN_TIMEOUT_S // 60} to "
            f"{MAX_TIMEOUT_S // 60}, or 0 for no limit."
        ) from None
    # Rounded up: only 0 itself means no limit.
    return _bounded(math.ceil(min(minutes, MAX_TIMEOUT_S) * 60))


def _bounded(seconds: int) -> int:
    return max(MIN_TIMEOUT_S, min(MAX_TIMEOUT_S, seconds)) if seconds > 0 else 0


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
    return store.local_time(ms, tz).strftime("%a %Y-%m-%d %H:%M")


_DELIVERY_WORDS = {"always": "always sends", "on_finding": "sends findings", "never": "silent"}
_OUTCOME_WORDS = {
    "finding": "found something",
    "nothing": "nothing new",
    "finding-repeat": "repeat, held back",
    "unreported": "no report",
}


def _when(ms: Optional[int], tz: str) -> str:
    if not ms:
        return "never"
    when = store.local_time(ms, tz)
    today = store.local_time(store.now_ms(), tz)
    days = (when.date() - today.date()).days
    clock = when.strftime("%H:%M")
    named = {0: "today", 1: "tomorrow", -1: "yesterday"}
    if days in named:
        return f"{named[days]} {clock}"
    if 0 < days < 7:
        return f"{when:%a} {clock}"
    return f"{when:%a} {when.day} {when:%b} {clock}"


def is_finished(job: dict) -> bool:
    return job["kind"] == "job" and job["schedule"].get("kind") == "once" and not job["nextRunAt"]


def describe(job: dict) -> str:
    from core.claw.schedule_text import describe_schedule

    tz = job["timezone"]
    detail = [_DELIVERY_WORDS.get(job["deliver"], job["deliver"])]
    if not job["enabled"]:
        detail.append("paused")
    elif not is_finished(job):
        detail.append(f"next {_when(job['nextRunAt'], tz)}")
    last = next(iter(store.recent_runs(job["id"], 1)), None)
    if last and last["retryAt"]:
        detail.append(f"failed ({last['errorCode']}), retrying {_when(last['retryAt'], tz)}")
    elif last and last["status"] in ("queued", "running"):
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
    jobs.sort(key = lambda job: (not job["enabled"], is_finished(job), job["nextRunAt"] or 0))
    done = sum(1 for job in jobs if job["enabled"] and is_finished(job))
    on = sum(1 for job in jobs if job["enabled"]) - done
    paused = len(jobs) - on - done
    counts = [f"{n} {word}" for n, word in ((on, "on"), (paused, "paused"), (done, "done")) if n]
    return f"**Jobs** · {', '.join(counts)}\n" + "\n".join(describe(job) for job in jobs)


def _find(name: Any, *, heartbeat: bool = False) -> dict:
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


def _first_run(schedule: dict, tz: str, text: Any) -> int:
    from core.claw.schedule_text import first_run_ms

    first = first_run_ms(text, schedule, tz, store.now_ms())
    if first is None:
        raise JobError("That schedule has no run in the future. Pick a later time.")
    return first


def _goal(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        raise JobError("goal is required: what every run of the job must do.")
    size = len(text.encode("utf-8"))
    if size > workspace.JOB_GOAL_CAP:
        raise JobError(
            f"goal is too long ({size // 1024 + 1} KB; at most {workspace.JOB_GOAL_CAP // 1024} KB). "
            "Put long material in a workspace file and name the file in the goal."
        )
    return text


# From looking at whose a job's folder is until it is written or removed.
_folders = threading.RLock()


def _owns_folder(job: dict) -> bool:
    """A deleted job's run can still be going, and a new job of the same name can have the folder."""
    if job["id"] is None:
        return True
    now = store.get_job(job["slug"])
    return now is not None and now["id"] == job["id"]


def save_state(job: dict, state: str) -> None:
    with _folders:
        if _owns_folder(job):
            workspace.write_job_state(job["slug"], state)


def log_run(job: dict, line: str) -> None:
    with _folders:
        if _owns_folder(job):
            workspace.log_job_run(job["slug"], line)


def remove_files(job: dict) -> None:
    with _folders:
        if store.get_job(job["slug"]) is None:
            workspace.remove_job_files(job["slug"])


def create(
    name: Any,
    schedule_text: Any,
    goal: Any,
    deliver: Any,
    tz: str,
    *,
    timeout_s: int = 0,
    model: Optional[str] = None,
    focus: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
) -> dict:
    slug = workspace.slugify(str(name or ""))
    if not slug:
        raise JobError("name is required, e.g. morning-news.")
    if slug == HEARTBEAT_SLUG:
        raise JobError("'heartbeat' is reserved. Pick another name.")
    goal_text = _goal(goal)
    schedule = _schedule(schedule_text, tz)
    next_run = _first_run(schedule, tz, schedule_text)
    title = goal_text.splitlines()[0][:80]
    deliver, limit = normalize_deliver(deliver), _bounded(int(timeout_s))
    with _folders:
        if store.get_job(slug) is not None:
            raise JobError(f"A job named '{slug}' already exists. Use action update to change it.")
        if (
            len([j for j in store.list_jobs() if j["kind"] == "job" and not is_finished(j)])
            >= MAX_JOBS
        ):
            raise JobError(f"There are already {MAX_JOBS} jobs. Delete one first.")
        # What an earlier job of this name left is not this one's.
        workspace.remove_job_files(slug)
        workspace.write_job_goal(slug, goal_text, focus)
        return store.create_job(
            slug,
            title,
            schedule,
            tz,
            deliver,
            next_run,
            timeout_s = limit,
            model = model,
            reasoning_effort = reasoning_effort,
        )


def _model(value: Any, find: Optional[Callable[[str], Optional[str]]]) -> Optional[str]:
    text = str(value or "").strip()
    if text.lower() in ("", "same", "default", "agent", "none"):
        return None
    found = find(text) if find else None
    if not found:
        raise JobError(
            f"No model named '{text}' is downloaded or connected. Use its full name, or 'same' for "
            "the model you use."
        )
    return found


def confirmation(job: dict, verb: str) -> str:
    from core.claw.schedule_text import describe_schedule
    on = job["enabled"]
    return (
        f"Job '{job['slug']}' {verb}: {describe_schedule(job['schedule'])} ({job['timezone']}), "
        + (f"next run {_local(job['nextRunAt'], job['timezone'])}, " if on else "")
        + f"delivers {job['deliver']}"
        + (f", up to {round(job['timeoutS'] / 60)} min a run" if job["timeoutS"] else "")
        + (f", runs on {_model_name(job['model'])}" if job.get("model") else "")
        + ("" if on or verb == "paused" else ", paused")
        + "."
    )


def _model_name(model: str) -> str:
    from core.claw.models import model_name
    return model_name(model)


def limit_reached(job: dict) -> str:
    text = f"No answer within its {round(job['timeoutS'] / 60)}-minute time limit."
    if job["kind"] == "heartbeat":
        return text
    return f"{text} To give it more time or no limit, edit the job or ask me."


def manage(
    args: dict,
    tz: str,
    *,
    default_timeout_s: int = 0,
    wake: Optional[Callable[[], None]] = None,
    stop: Optional[Callable[[str], str]] = None,
    find_model: Optional[Callable[[str], Optional[str]]] = None,
) -> str:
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
                model = _model(_pick(args, "model"), find_model),
            )
            if wake:
                wake()
            return confirmation(job, "created")
        if action == "stop" and stop:
            return stop(str(_pick(args, "name") or ""))
        job = _find(_pick(args, "name"), heartbeat = action == "run")
        if action == "update":
            fields: dict[str, Any] = {}
            goal = _pick(args, "goal")
            goal = _goal(goal) if goal is not None else None
            schedule = _pick(args, "schedule")
            if schedule is not None:
                fields["schedule"] = _schedule(schedule, job["timezone"])
                fields["nextRunAt"] = _first_run(fields["schedule"], job["timezone"], schedule)
                fields["anchorAt"] = fields["nextRunAt"]
            focus = _pick(args, "focus")
            if goal is not None:
                fields["title"] = goal.splitlines()[0][:80]
            deliver = _pick(args, "deliver")
            if deliver is not None:
                fields["deliver"] = normalize_deliver(deliver)
            enabled = _pick(args, "enabled")
            if enabled is not None:
                fields["enabled"] = str(enabled).strip().lower() not in ("false", "0", "no", "off")
            limit = _pick(args, "max_minutes")
            if limit is not None:
                fields["timeoutS"] = _run_limit_s(limit)
            model = _pick(args, "model")
            if model is not None:
                fields["model"] = _model(model, find_model)
            if not fields and goal is None and focus is None:
                return (
                    "Error: nothing to update. Give schedule, goal, focus, deliver, enabled, "
                    "max_minutes or model."
                )
            # Last, so that a value refused above leaves the job as it was.
            with _folders:
                if store.get_job_by_id(job["id"]) is None:
                    raise JobError(f"Job '{job['slug']}' was deleted meanwhile.")
                if goal is not None:
                    _, old_focus = workspace.read_job_goal(job["slug"])
                    workspace.write_job_goal(
                        job["slug"], goal, str(focus) if focus is not None else old_focus
                    )
                elif focus is not None:
                    workspace.set_job_focus(job["slug"], str(focus))
                if fields:
                    job = store.update_job(job["id"], **fields)
            if wake:
                wake()
            return confirmation(job, "updated") + (" Focus changed." if focus is not None else "")
        if action == "pause":
            job = store.update_job(job["id"], enabled = False)
            last = next(iter(store.recent_runs(job["id"], 1)), None)
            running = last is not None and last["status"] == "running"
            return confirmation(job, "paused") + (
                f" Its current run keeps going. /stop {job['slug']} stops it." if running else ""
            )
        if action == "resume":
            if is_finished(job):
                raise JobError(
                    f"'{job['slug']}' was a one-time job and has run. Give it a new schedule, or "
                    "run it now."
                )
            next_run = _next_run(job["schedule"], job["timezone"], job.get("anchorAt"))
            job = store.update_job(
                job["id"], enabled = True, nextRunAt = next_run, consecutiveFailures = 0
            )
            if wake:
                wake()
            return confirmation(job, "resumed")
        if action == "delete":
            store.delete_job(job["id"])
            remove_files(job)
            if wake:
                wake()
            return f"Job '{job['slug']}' deleted."
        if action == "run":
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
            "resume, delete, run, stop."
        )
    except JobError as exc:
        return f"Error: {exc}"


def stopped_text(job: dict) -> str:
    if job["kind"] == "heartbeat":
        what, following = "heartbeat check", "check"
    else:
        what, following = f"current run of '{job['slug']}'", "run"
    fresh = store.get_job_by_id(job["id"])
    if not fresh or not fresh["enabled"] or not fresh["nextRunAt"]:
        return f"Stopped the {what}."
    return f"Stopped the {what}. Next {following} {_when(fresh['nextRunAt'], fresh['timezone'])}."


def not_running_text(job: dict) -> str:
    if job["kind"] == "heartbeat":
        return "The heartbeat is not checking anything now."
    return f"Job '{job['slug']}' is not running now. Pause it to stop its future runs."


def _run_heartbeat(job: dict, wake: Optional[Callable[[], None]]) -> str:
    tasks = workspace.heartbeat_tasks()
    if not tasks:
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


def move_time_zone(tz: str) -> None:
    now = store.now_ms()
    for job in store.list_jobs():
        if job["kind"] != "job" or job["timezone"] == tz:
            continue
        fields: dict[str, Any] = {"timezone": tz}
        # Only a plain interval counts elapsed time; hours with a window or weekdays are read off the clock.
        schedule = job["schedule"]
        elapsed = schedule.get("kind") in ("interval", "hourly") and not (
            schedule.get("between") or schedule.get("days")
        )
        if not elapsed and job["nextRunAt"]:
            following = _next_run(job["schedule"], tz)
            if job["nextRunAt"] > now and following is not None:
                fields["nextRunAt"] = fields["anchorAt"] = following
        store.update_job(job["id"], **fields)


def prune_finished() -> int:
    cutoff = store.now_ms() - FINISHED_KEEP_MS
    removed = 0
    for job in store.list_jobs():
        if not is_finished(job):
            continue
        last = next(iter(store.recent_runs(job["id"], 1)), None)
        if (
            last is None
            or last["status"] != "succeeded"
            or (last["finishedAt"] or cutoff) >= cutoff
        ):
            continue
        store.delete_job(job["id"])
        remove_files(job)
        removed += 1
    return removed


def quiet_until(settings: dict, tz: str, ms: int) -> Optional[int]:
    from datetime import datetime, timedelta

    start, end = settings.get("quiet_start"), settings.get("quiet_end")
    if not start or not end or start == end:
        return None
    local = store.local_time(ms, tz)
    clock = local.strftime("%H:%M")
    inside = start <= clock < end if start < end else clock >= start or clock < end
    if not inside:
        return None
    hour, minute = (int(part) for part in end.split(":"))
    day = local.date() + timedelta(days = 1 if clock >= end else 0)
    until = datetime(day.year, day.month, day.day, hour, minute, tzinfo = local.tzinfo)
    # A clock change can put that wall time at or before `ms`; the heartbeat still moves forward.
    return max(int(until.timestamp() * 1000), ms + 60_000)


def _lateness(run: Optional[dict], now_ms: int, tz: str) -> str:
    notes = []
    due = (run or {}).get("scheduledFor")
    if due and now_ms - due > LATE_MS and run["source"] == "schedule":
        notes.append(
            f"This run was due {_local(due, tz)} and starts late (Unsloth was off, busy or had no "
            "model). If the time matters, say so in the message."
        )
    if (run or {}).get("restarts"):
        notes.append(
            "An earlier start of this run was cut short. Check what it already did before doing "
            "it again."
        )
    return "".join(f"NOTE: {note}\n\n" for note in notes)


def run_user_message(
    job: dict,
    now_ms: int,
    previous: Optional[dict],
    run: Optional[dict] = None,
    window: Optional[int] = None,
) -> str:
    goal, focus = workspace.read_job_goal(job["slug"])
    goal = _shown(
        job["slug"], "The goal", "GOAL.md", goal.encode("utf-8"), window, workspace.JOB_GOAL_CAP
    )
    focus = _shown(
        job["slug"], "The focus", "FOCUS.md", focus.encode("utf-8"), window, workspace.JOB_FOCUS_CAP
    )
    state = _state_shown(job["slug"], window)
    if previous:
        outcome = previous.get("outcome") or previous.get("errorCode") or previous["status"]
        last = f"last run {_local(previous.get('finishedAt') or previous['createdAt'], job['timezone'])}: {outcome}"
    else:
        last = "first run"
    stamp = _local(now_ms, job["timezone"])
    return (
        f"[Scheduled job \"{job['slug']}\" · {stamp} {job['timezone']} · {last}]\n\n"
        f"{_lateness(run, now_ms, job['timezone'])}"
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


def _state_shown(slug: str, window: Optional[int]) -> str:
    """A state written with a larger window must not leave a smaller one without room for the run."""
    state = workspace.job_state_bytes(slug)
    return _shown(slug, "The state", "STATE.md", state, window, workspace.JOB_STATE_CAP)


def _shown(slug: str, what: str, file: str, text: bytes, window: Optional[int], most: int) -> str:
    cap = fit.job_bytes(window, most)
    # The text itself is kept outside the folder that a run can read.
    path = workspace.show_job_file(slug, file, text if len(text) > cap else None)
    where = f" Read {path} for the rest." if path else ""
    return workspace._capped(what, text, cap, where)


def heartbeat_user_message(
    tasks: list[str],
    now_ms: int,
    tz: str,
    last_delivered: Optional[str],
    window: Optional[int] = None,
) -> str:
    listing = workspace._capped(
        "The list",
        "\n".join(f"- {task}" for task in tasks).encode("utf-8"),
        fit.job_bytes(window, workspace.JOB_GOAL_CAP),
        f" Read {workspace.HEARTBEAT_FILE} for the rest.",
    )
    last_delivered = workspace._capped(
        "The message",
        (last_delivered or "").encode("utf-8"),
        fit.job_bytes(window, workspace.TEXT_NOW_CAP),
    )
    last = (
        f"\n\nLast heartbeat message the owner received: {last_delivered}" if last_delivered else ""
    )
    state = _state_shown(HEARTBEAT_SLUG, window)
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


_WORD = re.compile(r"[-+\u2212]?\d+(?:[.,]\d+)*|\w+|[^\w\s]")


def _words(text: Optional[str]) -> list[str]:
    return [
        word
        for word in _WORD.findall((text or "").lower())
        if len(word) > 1 or word.isalnum() or unicodedata.category(word).startswith("S")
    ]


def is_repeat(message: str, previous: Optional[str]) -> bool:
    words = _words(message)
    return bool(words) and words == _words(previous)
