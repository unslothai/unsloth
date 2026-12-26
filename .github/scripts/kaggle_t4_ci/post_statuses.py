# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Post collect.py's statuses in the only step with a GitHub token; a failed post keeps its kernel, a vanished sha frees it."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from collect import STATUS_CONTEXTS  # noqa: E402

STATES = ("error", "failure", "pending", "success")
FULL_SHA = re.compile(r"^[0-9a-f]{40}$")


def _gh(args: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(["gh", *args], capture_output = True, text = True)
    return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()


# Only this message releases the kernel: 404 and 422 also mean unreadable or ambiguous.
MISSING_MARKERS = ("no commit found",)


def resolve_sha(repo: str, sha: str) -> tuple[str, str | None]:
    """ "missing" means the repository no longer has the commit; "error" means the lookup itself failed."""
    code, out, err = _gh(["api", f"repos/{repo}/commits/{sha}", "-q", ".sha"])
    if code == 0 and FULL_SHA.match(out):
        return "ok", out
    text = f"{out} {err}".lower()
    if any(m in text for m in MISSING_MARKERS):
        return "missing", None
    return "error", None


def post_one(repo: str, full_sha: str, status: dict) -> bool:
    code, _out, _err = _gh(
        [
            "api",
            f"repos/{repo}/statuses/{full_sha}",
            "-f",
            f"state={status['state']}",
            "-f",
            f"context={status['context']}",
            "-f",
            f"description={status['description']}",
            "-f",
            f"target_url={status.get('target_url') or ''}",
            "--silent",
        ]
    )
    return code == 0


def valid(status: dict) -> str | None:
    """Why a status must not be posted, or None; the token signs only what is checked here."""
    if status.get("state") not in STATES:
        return f"state {status.get('state')!r} is not one of {STATES}"
    if status.get("context") not in STATUS_CONTEXTS.values():
        return f"context {status.get('context')!r} is not a Kaggle CI context"
    if not re.fullmatch(r"[0-9a-f]{8,40}", str(status.get("sha") or "")):
        return f"sha {status.get('sha')!r} is not a hex commit id"
    return None


def merge_by_commit(resolved: list[tuple[str, dict]]) -> list[tuple[str, dict]]:
    """Failure wins per (full sha, context); wait for full shas, as 8-char shas can collide."""
    out: dict[tuple[str, str], dict] = {}
    for full, status in resolved:
        key = (full, status["context"])
        prior = out.get(key)
        if prior is None:
            out[key] = dict(status, slugs = list(status.get("slugs") or [status.get("slug")]))
            continue
        slugs = prior["slugs"] + list(status.get("slugs") or [status.get("slug")])
        if status["state"] == "failure" and prior["state"] != "failure":
            out[key] = dict(status, slugs = slugs)
        else:
            prior["slugs"] = slugs
    return [(k[0], s) for k, s in out.items()]


def post_all(statuses: list[dict], repo: str) -> dict:
    outcome: dict[str, list[str]] = {"ok": [], "failed": [], "unresolved": [], "invalid": []}
    resolved: list[tuple[str, dict]] = []
    for status in statuses:
        slugs = list(status.get("slugs") or [status.get("slug")])
        why = valid(status)
        if why:
            print(f"::warning title=Malformed status record::{why}; not posted")
            outcome["invalid"].extend(slugs)
            continue
        found, full = resolve_sha(repo, status["sha"])
        if found == "missing":
            print(
                f"::warning title=Could not resolve a collected commit::{status['sha']} is "
                f"no longer a commit in this repository, so its {status['context']} result "
                "cannot be posted. The kernel is released; nothing will ever post for it."
            )
            outcome["unresolved"].extend(slugs)
            continue
        if found != "ok":
            print(
                f"::warning title=Commit lookup failed::could not ask GitHub about "
                f"{status['sha']} this pass; the kernel is kept so the next pass can try again"
            )
            outcome["failed"].extend(slugs)
            continue
        resolved.append((full, status))
    for full, status in merge_by_commit(resolved):
        slugs = status["slugs"]
        print(f"posting {status['context']}={status['state']} for {full}")
        if post_one(repo, full, status):
            outcome["ok"].extend(slugs)
        else:
            print(
                f"::warning title=Could not post a commit status::{status['context']} for "
                f"{full}; the kernel is kept so the next pass can try again"
            )
            outcome["failed"].extend(slugs)
    return outcome


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required = True, help = "collect_result.json from collect.py")
    ap.add_argument("--out", required = True, help = "where to write posted.json")
    ap.add_argument("--repo", default = os.environ.get("GITHUB_REPOSITORY", ""))
    args = ap.parse_args()
    if not args.repo:
        ap.error("--repo (or GITHUB_REPOSITORY) is required")

    data = json.loads(Path(args.result).read_text(encoding = "utf-8"))
    statuses = data.get("statuses") or []
    outcome = post_all(statuses, args.repo)
    Path(args.out).write_text(json.dumps(outcome, indent = 2), encoding = "utf-8")
    if not statuses:
        print("no statuses to post this pass")
    return 1 if outcome["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
