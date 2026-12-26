# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Decides before any kernel is pushed whether to spend quota."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time
from datetime import datetime, timedelta, timezone

# The Kaggle client has no timeout and Python's default blocks forever.
SOCKET_TIMEOUT_SEC = 60

SURVEY_BUDGET_SEC = 180

# Undocumented: Kaggle rejects a third concurrent batch GPU session.
MAX_CONCURRENT_GPU_KERNELS = 2

# Zero is deliberate: the account is shared with humans and CI must not take their slot.
ALLOWED_IN_FLIGHT_FOREIGN_KERNELS = 0

# All legs queue inside one kernel, leaving the other slot free.
KERNELS_PER_INVOCATION = 1

BUSY_STATES = {"QUEUED", "RUNNING"}

# Must match launch.py's SLUG_PREFIX.
OWN_KERNEL_PREFIX = "unsloth-t4-ci-"

# Kaggle kills sessions at 12h and lists by start time, so this bound is exhaustive.
MAX_SESSION_HOURS = 12.0

CLOCK_SKEW_HOURS = 1.0
LOOKBACK_HOURS = MAX_SESSION_HOURS + CLOCK_SKEW_HOURS

# Hitting the page cap means the survey is incomplete, never idle.
KERNELS_PAGE_SIZE = 100
MAX_KERNEL_PAGES = 5

# 404 means a deleted kernel; any other error is unreadable and stands the job down.
GONE_MARKERS = ("404", "not found", "notfound", "does not exist")

# Shown to PR authors; keep this sentence intact and append measured numbers.
QUOTA_EXHAUSTED_MESSAGE = (
    "GPU capacity exhausted - please wait until next week - you can ignore this CI failure"
)

# Env var names are the secret names; the account id is the position.
DEFAULT_ACCOUNT_ENVS = ("KAGGLE_API_TOKEN", "KAGGLE_API_TOKEN_2")

DEFAULT_RESERVE_BASIS_HOURS = 60.0

# Account-level outcomes that hand over to the next account; run-level ones are excluded.
FALLBACK_ELIGIBLE = frozenset(
    {
        "credential_absent",
        "auth_failed",
        "username_unreadable",
        "quota_unreadable",
        "insufficient_quota",
        "capacity_occupied",
        "capacity_unreadable",
    }
)


def _looks_gone(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in GONE_MARKERS)


def _out(key: str, value: str) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding = "utf-8") as fh:
            fh.write(f"{key}={value}\n")
    print(f"[gate] {key}={value}", flush = True)


def _summary(text: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding = "utf-8") as fh:
            fh.write(text + "\n")


def _decide(
    run: bool,
    reason: str,
    exit_code: int = 0,
) -> int:
    _out("should_run", "true" if run else "false")
    _out("reason", reason)
    verdict = "RUN" if run else ("FAIL" if exit_code else "SKIP")
    print(f"[gate] {verdict}: {reason}", flush = True)
    _summary(f"### Kaggle T4 gate: {verdict}\n\n{reason}\n")
    return exit_code


def sampled_in(run_id: str, percent: int) -> tuple[bool, int]:
    digest = hashlib.sha256(run_id.encode("utf-8")).hexdigest()
    draw = int(digest[:8], 16) % 100
    return draw < percent, draw


def kaggle_client(token: str | None = None):
    """Client for the given token's account; restores KAGGLE_API_TOKEN since the job's later launcher reads it."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    if token is None:
        api = KaggleApi()
        api.authenticate()
        return api

    previous = os.environ.get("KAGGLE_API_TOKEN")
    os.environ["KAGGLE_API_TOKEN"] = token
    try:
        api = KaggleApi()
        api.authenticate()
    finally:
        if previous is None:
            os.environ.pop("KAGGLE_API_TOKEN", None)
        else:
            os.environ["KAGGLE_API_TOKEN"] = previous
    return api


def client_username(api) -> str | None:
    """Ask Kaggle: a hardcoded name could belong to another account."""
    try:
        return api.config_values.get(api.CONFIG_NAME_USER) or None
    except Exception:  # noqa: BLE001
        return None


def remaining_gpu_hours(api) -> dict:
    resp = api.quota_view()
    quota = getattr(resp, "gpu_quota", None)
    if quota is None:
        return {"ok": False, "error": "no gpu_quota in quota response"}
    used = quota.time_used.total_seconds() / 3600.0
    total = quota.total_time_allowed.total_seconds() / 3600.0
    refresh = getattr(resp, "quota_refresh_time", None)
    return {
        "ok": True,
        "used_hours": round(used, 3),
        "total_hours": round(total, 3),
        "remaining_hours": round(max(0.0, total - used), 3),
        "refresh_at": refresh.isoformat() if refresh else None,
    }


def scaled_reserve(reserve_hours: float, total_hours: float, basis_hours: float) -> float:
    """reserve_hours is calibrated for a basis_hours plan, so it scales with total_hours."""
    if basis_hours <= 0 or total_hours <= 0:
        return reserve_hours
    return round(reserve_hours * (total_hours / basis_hours), 3)


def in_flight_for_commit(
    own_busy: list[str],
    head_sha: str,
    kind: str,
    slot: str = "1",
) -> str | None:
    """Ask every account: a handover can land a retry on another one."""
    sha = (head_sha or "").strip().lower()
    slot = str(slot or "1").strip()
    if not sha or not kind:
        return None
    import launch  # noqa: PLC0415  (sibling script, loaded lazily so the gate imports alone)

    for entry in own_busy:
        ref = entry.split(" (", 1)[0]
        parsed = launch.parse_slug(ref)
        if not parsed or parsed.get("kind") != kind or not parsed.get("sha"):
            continue
        if parsed.get("slot", "1") != slot:
            continue
        if sha.startswith(parsed["sha"]) or parsed["sha"].startswith(sha):
            return ref
    return None


def weighted_pick(key: str, weights: dict[str, float]) -> tuple[str, float]:
    """Keyed on the commit so reruns land on the same account; salted unlike sampled_in."""
    ids = sorted(weights)
    total = sum(max(0.0, weights[i]) for i in ids)
    digest = hashlib.sha256(("account:" + key).encode("utf-8")).hexdigest()
    draw = (int(digest[:8], 16) % 1_000_000) / 1_000_000.0
    if not ids or total <= 0:
        return (ids[0] if ids else ""), draw
    cumulative = 0.0
    for account_id in ids:
        cumulative += max(0.0, weights[account_id]) / total
        if draw < cumulative:
            return account_id, draw
    return ids[-1], draw


def probe_account(
    account_id: str,
    env_name: str,
    *,
    budget_hours: float,
    reserve_hours: float,
    reserve_basis_hours: float,
) -> tuple[dict, object]:
    record: dict = {"account": account_id, "env": env_name, "outcome": "ok"}
    token = os.environ.get(env_name)
    if not token:
        record["outcome"] = "credential_absent"
        record["detail"] = (
            f"{env_name} is not available to this context (expected on a fork "
            "pull request, where secrets are withheld)"
        )
        return record, None

    try:
        api = kaggle_client(token)
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, KeyboardInterrupt):
            raise
        record["outcome"] = "auth_failed"
        record["error"] = type(exc).__name__
        record["detail"] = f"could not authenticate to Kaggle: {type(exc).__name__}"
        return record, None

    # Never default the owner; it must come from the authenticated token.
    username = client_username(api)
    if not username:
        record["outcome"] = "username_unreadable"
        record["detail"] = (
            "could not determine which Kaggle account this token belongs to, so "
            "the kernel could not be pushed under an owner that can delete it"
        )
        return record, None
    record["user"] = username

    try:
        quota = remaining_gpu_hours(api)
    except Exception as exc:  # noqa: BLE001
        quota = {"ok": False, "error": type(exc).__name__}
    if not quota.get("ok"):
        record["outcome"] = "quota_unreadable"
        record["error"] = quota.get("error")
        record["detail"] = (
            "could not read the Kaggle accelerator quota, so the remaining budget is unknown"
        )
        return record, api

    record["quota"] = quota
    record["total_hours"] = quota["total_hours"]
    record["remaining_hours"] = quota["remaining_hours"]
    reserve = scaled_reserve(reserve_hours, quota["total_hours"], reserve_basis_hours)
    record["reserve_hours"] = reserve
    if quota["remaining_hours"] < budget_hours + reserve:
        record["outcome"] = "insufficient_quota"
    return record, api


def _as_naive_utc(value):
    """Kaggle's naive timestamps are already UTC."""
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo = None)


def survey_kernels(
    api,
    now: datetime | None = None,
    lookback_hours: float = LOOKBACK_HOURS,
    page_size: int = KERNELS_PAGE_SIZE,
    max_pages: int = MAX_KERNEL_PAGES,
    budget_sec: float = SURVEY_BUDGET_SEC,
    clock = time.monotonic,
) -> dict:
    """complete=False means idleness is unknown."""
    now = now or datetime.now(timezone.utc).replace(tzinfo = None)
    cutoff = now - timedelta(hours = lookback_hours)
    busy: list[str] = []
    own: list[str] = []
    foreign: list[str] = []
    surveyed = 0
    unreadable = 0
    gone = 0
    complete = False
    out_of_budget = False
    deadline = clock() + budget_sec

    for page in range(1, max_pages + 1):
        if clock() >= deadline:
            out_of_budget = True
            break
        kernels = (
            api.kernels_list(mine = True, page = page, page_size = page_size, sort_by = "dateRun") or []
        )
        for kernel in kernels:
            ref = getattr(kernel, "ref", None)
            if not ref:
                continue
            if clock() >= deadline:
                out_of_budget = True
                break
            last_run = _as_naive_utc(getattr(kernel, "last_run_time", None))
            if last_run is not None and last_run < cutoff:
                complete = True
                break
            surveyed += 1
            try:
                status = str(getattr(api.kernels_status(ref), "status", ""))
            except Exception as exc:  # noqa: BLE001
                if _looks_gone(exc):
                    gone += 1
                    print(f"[gate] status 404 for {ref}: already deleted", flush = True)
                    continue
                unreadable += 1
                print(f"[gate] status unreadable for {ref}: " f"{type(exc).__name__}", flush = True)
                continue
            state = status.rsplit(".", 1)[-1].upper()
            if state in BUSY_STATES:
                entry = f"{ref} ({state})"
                busy.append(entry)
                slug = ref.rsplit("/", 1)[-1]
                (own if slug.startswith(OWN_KERNEL_PREFIX) else foreign).append(entry)
        if complete or out_of_budget:
            break
        if len(kernels) < page_size:
            complete = True
            break

    if out_of_budget:
        print(
            f"[gate] survey gave up after {budget_sec}s with {surveyed} kernel(s) checked",
            flush = True,
        )

    return {
        "busy": busy,
        "own": own,
        "foreign": foreign,
        "surveyed": surveyed,
        "unreadable": unreadable,
        "gone": gone,
        "complete": complete and not out_of_budget,
        "out_of_budget": out_of_budget,
        "window_hours": lookback_hours,
    }


def concurrency_verdict(
    survey: dict,
    kernels_needed: int = KERNELS_PER_INVOCATION,
    allowed_foreign: int = ALLOWED_IN_FLIGHT_FOREIGN_KERNELS,
) -> tuple[bool, str]:
    foreign = survey.get("foreign", survey["busy"])
    own = survey.get("own", [])
    if len(foreign) > allowed_foreign:
        return False, (
            f"the Kaggle account has {len(foreign)} kernel(s) in flight that "
            f"are not this workflow's, and this job tolerates "
            f"{allowed_foreign}: {', '.join(foreign)}. The account is shared "
            f"with human use and CI yields to it; standing down rather than "
            f"queueing."
        )
    free = MAX_CONCURRENT_GPU_KERNELS - len(foreign) - len(own)
    if free < kernels_needed:
        return False, (
            f"this job pushes {kernels_needed} kernel(s) and only {free} of "
            f"the account's {MAX_CONCURRENT_GPU_KERNELS} slot(s) are free "
            f"({len(own)} already held by this workflow, {len(foreign)} by "
            f"something else). A partial launch would report a subset of the "
            f"legs, and the control and canary legs are only worth anything "
            f"as a pair."
        )
    if not survey["complete"]:
        ran_out = (
            "its wall-clock budget" if survey.get("out_of_budget") else f"{MAX_KERNEL_PAGES} pages"
        )
        return False, (
            "the in-flight survey did not reach the end of its "
            f"{survey['window_hours']}h window within {ran_out}, so an older "
            "kernel of this account could still be running unseen"
        )
    # Any unreadable candidate stands down: it may be the human session we yield to.
    if survey.get("unreadable"):
        return False, (
            f"{survey['unreadable']} of {survey['surveyed']} in-window kernel "
            "status(es) could not be read, so whether the account is busy is "
            "unknown; standing down rather than assuming it is idle"
        )
    return True, ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--percent", type = int, default = 10, help = "sampling rate when no override is present"
    )
    ap.add_argument("--run-id", default = os.environ.get("GITHUB_RUN_ID", "0"))
    ap.add_argument("--run-attempt", default = os.environ.get("GITHUB_RUN_ATTEMPT", "1"))
    ap.add_argument(
        "--head-sha",
        default = "",
        help = "the commit under test; the account draw is keyed on it so every run of one "
        "commit lands on the account holding its kernel",
    )
    ap.add_argument(
        "--kind",
        default = "",
        help = "notebook or studio: with --head-sha, a kernel of this kind already running "
        "this commit on ANY account stands the run down instead of dispatching a duplicate",
    )
    ap.add_argument(
        "--slot",
        default = "1",
        help = "the workflow's session slot input. Slot 2 is an opt-in SECOND session on "
        "the same commit beside slot 1: only a kernel already running this commit in "
        "the SAME slot stands the run down",
    )
    ap.add_argument("--force", default = "false", help = "workflow_dispatch force input")
    ap.add_argument("--labels", default = "", help = "comma or newline separated PR labels")
    ap.add_argument("--label-name", default = "kaggle-t4-ci")
    ap.add_argument(
        "--event-action",
        default = "",
        help = "the pull_request action that started this run, if any",
    )
    ap.add_argument(
        "--event-label",
        default = "",
        help = "for a `labeled` action, the ONE label that was just applied",
    )
    ap.add_argument(
        "--budget-hours",
        type = float,
        required = True,
        help = "worst-case GPU hours this invocation can spend",
    )
    ap.add_argument(
        "--reserve-hours",
        type = float,
        default = 6.0,
        help = "quota CI refuses to dip into, left for humans. Scaled to each "
        "account's own weekly total against --reserve-basis-hours",
    )
    ap.add_argument(
        "--reserve-basis-hours",
        type = float,
        default = DEFAULT_RESERVE_BASIS_HOURS,
        help = "the account size --reserve-hours was calibrated against, so the "
        "reserve stays the same FRACTION of a smaller plan",
    )
    ap.add_argument(
        "--account-env",
        action = "append",
        default = None,
        help = "env var holding an account's token; repeat for each account, in "
        f"order. Default: {', '.join(DEFAULT_ACCOUNT_ENVS)}",
    )
    ap.add_argument(
        "--kernels",
        type = int,
        default = KERNELS_PER_INVOCATION,
        help = "how many Kaggle kernels this invocation will push. "
        "The gate refuses unless that many slots are free",
    )
    ap.add_argument(
        "--allow-foreign-in-flight",
        type = int,
        default = ALLOWED_IN_FLIGHT_FOREIGN_KERNELS,
        help = "kernels NOT belonging to this workflow that may "
        "already be running and this job still launch. "
        "Default 0: the account is shared with human use and "
        "CI yields to it. See "
        "ALLOWED_IN_FLIGHT_FOREIGN_KERNELS before raising it",
    )
    # Tri-state: None unset, True --soft-fail, False --no-soft-fail; exhaustion is soft only on True.
    ap.add_argument(
        "--soft-fail",
        dest = "soft_fail",
        action = "store_const",
        const = True,
        default = None,
        help = "stand down rather than fail even when the weekly GPU quota is "
        "exhausted. For a caller already past the gate that is only "
        "re-asking; see the workflow's recheck step",
    )
    ap.add_argument(
        "--no-soft-fail",
        dest = "soft_fail",
        action = "store_const",
        const = False,
        help = "treat an error in the gate itself as a failure too",
    )
    args = ap.parse_args()

    errors_are_skips = args.soft_fail is not False
    exhaustion_is_soft = args.soft_fail is True

    label_name = args.label_name.strip().lower()

    # GitHub fires `labeled` for every label; only the opt-in label counts.
    action = args.event_action.strip().lower()
    if action == "labeled":
        applied = args.event_label.strip().lower()
        if applied != label_name:
            return _decide(
                False,
                f"this run was started by applying the label {applied or '(unnamed)'!r}, "
                f"which is not the opt-in label {args.label_name!r}. Labelling a pull "
                f"request is not a request to spend a Kaggle session, and every label "
                f"would otherwise be one more draw -- or, once the opt-in label is "
                f"present, one more forced run",
            )
        print(f"[gate] started by the opt-in label {args.label_name!r}", flush = True)

    override = args.force.strip().lower() in ("true", "1", "yes")
    labels = [l.strip().lower() for l in args.labels.replace("\n", ",").split(",") if l.strip()]
    if label_name in labels:
        override = True
        print(f"[gate] override: label {args.label_name!r} present", flush = True)

    # run_attempt is excluded so a re-run cannot reroll.
    picked, draw = sampled_in(str(args.run_id), args.percent)
    print(
        f"[gate] sampling draw={draw} threshold={args.percent} "
        f"picked={picked} (run {args.run_id}, attempt {args.run_attempt})",
        flush = True,
    )

    if not override and not picked:
        return _decide(
            False,
            f"not sampled this time (draw {draw} of 100, "
            f"threshold {args.percent}); this is the normal "
            f"outcome for roughly {100 - args.percent}% of "
            f"invocations",
        )

    account_envs = [e.strip() for e in (args.account_env or DEFAULT_ACCOUNT_ENVS) if e.strip()]
    if not any(os.environ.get(e) for e in account_envs):
        return _decide(
            False,
            "no Kaggle credential is available to this context (expected on a "
            "fork pull request, where secrets are withheld). Looked for: "
            + ", ".join(account_envs),
        )

    # Before any network call: the Kaggle client has no timeout of its own.
    socket.setdefaulttimeout(SOCKET_TIMEOUT_SEC)

    probes: dict[str, dict] = {}
    clients: dict[str, object] = {}
    for index, env_name in enumerate(account_envs, start = 1):
        account_id = str(index)
        try:
            record, api = probe_account(
                account_id,
                env_name,
                budget_hours = args.budget_hours,
                reserve_hours = args.reserve_hours,
                reserve_basis_hours = args.reserve_basis_hours,
            )
        except BaseException as exc:  # noqa: BLE001
            if isinstance(exc, KeyboardInterrupt):
                raise
            record, api = (
                {
                    "account": account_id,
                    "env": env_name,
                    "outcome": "auth_failed",
                    "error": type(exc).__name__,
                },
                None,
            )
        probes[account_id] = record
        clients[account_id] = api
    print("[gate] accounts " + json.dumps(list(probes.values())), flush = True)
    _out("accounts", json.dumps(list(probes.values())))

    # An unreadable quota loses its weight but stays a candidate.
    weights = {i: p["total_hours"] for i, p in probes.items() if p.get("total_hours")}
    account_key = (args.head_sha or "").strip().lower() or str(args.run_id)
    sampled_account, account_draw = weighted_pick(account_key, weights)
    if weights:
        share = max(0.0, weights.get(sampled_account, 0.0)) / sum(weights.values())
        print(
            f"[gate] account draw={account_draw:.6f} sampled={sampled_account} "
            f"p={share:.3f} weights=" + json.dumps({i: weights[i] for i in sorted(weights)}),
            flush = True,
        )
    else:
        print(
            f"[gate] account draw={account_draw:.6f} sampled={sampled_account or '(none)'} "
            "with NO readable weights, so this is the declaration order rather "
            "than a weighted choice",
            flush = True,
        )

    order = [sampled_account] + [i for i in probes if i != sampled_account]
    handovers: list[str] = []
    surveys: dict[str, dict] = {}
    # One survey budget for the whole gate so two surveys cannot outlive the job timeout.
    survey_deadline = time.monotonic() + SURVEY_BUDGET_SEC

    def _survey(account_id: str) -> dict:
        if account_id not in surveys:
            surveys[account_id] = survey_kernels(
                clients[account_id],
                budget_sec = max(0.0, survey_deadline - time.monotonic()),
            )
        return surveys[account_id]

    slot = str(args.slot or "1").strip()
    if args.head_sha and args.kind:
        for account_id in order:
            if not account_id or clients.get(account_id) is None:
                continue
            try:
                survey = _survey(account_id)
            except Exception:  # noqa: BLE001
                continue
            already = in_flight_for_commit(survey["own"], args.head_sha, args.kind, slot)
            if already:
                return _decide(
                    False,
                    f"a {args.kind} kernel for this commit (slot {slot}) is already running "
                    f"on account {account_id} ({already}); its result arrives as the commit "
                    "status, so nothing is dispatched",
                )

    for account_id in order:
        if not account_id:
            continue
        record = probes[account_id]
        if record["outcome"] != "ok":
            handovers.append(f"account {account_id} {record['outcome']}")
            continue

        try:
            survey = _survey(account_id)
        except Exception as exc:  # noqa: BLE001
            record["outcome"] = "capacity_unreadable"
            record["error"] = type(exc).__name__
            handovers.append(
                f"account {account_id} kernels could not be listed ({type(exc).__name__})"
            )
            continue
        print(
            f"[gate] concurrency account={account_id} "
            + json.dumps(
                {k: v for k, v in survey.items() if k not in ("busy", "own", "foreign")}
                | {
                    "busy": len(survey["busy"]),
                    "own": len(survey["own"]),
                    "foreign": len(survey["foreign"]),
                }
            ),
            flush = True,
        )

        clear, why_not = concurrency_verdict(survey, args.kernels, args.allow_foreign_in_flight)
        if not clear:
            record["outcome"] = "capacity_occupied"
            record["detail"] = why_not
            handovers.append(f"account {account_id} {why_not}")
            continue

        quota = record["quota"]
        _out("quota", json.dumps(quota))
        _out("account", account_id)
        _out("account_env", record["env"])
        _out("account_user", record["user"])
        # The GPU job indexes secrets by `secret_name`, so the token is never in the matrix.
        _out(
            "matrix",
            json.dumps(
                {
                    "include": [
                        {
                            "account_id": account_id,
                            "secret_name": record["env"],
                            "kaggle_user": record["user"],
                            "weekly_hours": quota["total_hours"],
                            "reserve_hours": record["reserve_hours"],
                        }
                    ]
                }
            ),
        )

        why = (
            "forced by override"
            if override
            else f"sampled in (draw {draw} of 100, threshold {args.percent})"
        )
        moved = ""
        if account_id != sampled_account and handovers:
            moved = f"; sampled account {sampled_account} handed over ({'; '.join(handovers)})"
        return _decide(
            True,
            f"{why}; running on account {account_id} ({record['user']}) with "
            f"{quota['remaining_hours']}h of its weekly {quota['total_hours']}h "
            f"left and {args.kernels} of that account's "
            f"{MAX_CONCURRENT_GPU_KERNELS} kernel slots free{moved}",
        )

    # Red if all candidates are exhausted; unreadable stays green; no-credential accounts are ignored.
    candidates = {i: p for i, p in probes.items() if p["outcome"] != "credential_absent"}
    outcomes = {i: p["outcome"] for i, p in candidates.items()}

    if outcomes and all(o == "insufficient_quota" for o in outcomes.values()):
        detail = "; ".join(
            f"account {i} has {candidates[i]['remaining_hours']}h of its weekly "
            f"{candidates[i]['total_hours']}h left against a "
            f"{candidates[i]['reserve_hours']}h reserve"
            for i in sorted(candidates)
        )
        first = candidates[sorted(candidates)[0]]
        return _decide(
            False,
            f"{QUOTA_EXHAUSTED_MESSAGE}. "
            f"{detail}, and this run needs up to {args.budget_hours}h on top of "
            f"that reserve. Quota refreshes at {first['quota'].get('refresh_at')}",
            exit_code = 0 if exhaustion_is_soft else 1,
        )

    if not errors_are_skips and any(
        o in ("auth_failed", "username_unreadable") for o in outcomes.values()
    ):
        print("[gate] no account could be authenticated: " + json.dumps(outcomes), flush = True)
        return 1

    details = [
        probes[i].get("detail") or probes[i]["outcome"]
        for i in sorted(probes)
        if probes[i]["outcome"] != "ok"
    ]
    return _decide(False, "; ".join(details) or "; ".join(handovers))


if __name__ == "__main__":
    raise SystemExit(main())
