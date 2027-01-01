# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Decide from the Windows machines' reports whether the installers may be published (#25581).

Those machines can hang for good once Smart App Control is on, so this runs elsewhere and waits for
the reports a bounded time. Exit 1: an installer is refused. No answer at all is a warning."""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Iterator

STARTS, USE = "sac-verdict-", "sac-use-"
# Test-InstalledStudio.ps1's own limit plus up to three more questions about a refusal.
USE_SECONDS = 840
UNREADABLE = (subprocess.SubprocessError, OSError, ValueError, KeyError, zipfile.BadZipFile)
SUBMIT = "https://www.microsoft.com/en-us/wdsi/filesubmission"


def gh(path: str) -> bytes:
    return subprocess.run(
        ["gh", "api", path], check = True, stdout = subprocess.PIPE, timeout = 60
    ).stdout


def attempt_began() -> str:
    attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1")
    if attempt == "1":
        return ""
    run = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    return json.loads(gh(f"{run}/attempts/{attempt}"))["run_started_at"]


def new_reports(seen: set[int]) -> Iterator[tuple[str, dict, str]]:
    """Reports uploaded since the last call, oldest first; an unreadable one is left for the next call."""
    run = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions"
    listing = json.loads(gh(f"{run}/runs/{os.environ['GITHUB_RUN_ID']}/artifacts?per_page=100"))
    for artifact in sorted(listing["artifacts"], key = lambda a: a["created_at"]):
        if artifact["id"] in seen or not artifact["name"].startswith((STARTS, USE)):
            continue
        try:
            with zipfile.ZipFile(io.BytesIO(gh(f"{run}/artifacts/{artifact['id']}/zip"))) as z:
                report = {
                    key: json.loads(z.read(f"{key}.json").decode("utf-8-sig"))
                    for key in ("installers", "verdict", "use")
                    if f"{key}.json" in z.namelist()
                }
        except UNREADABLE as e:
            print(f"could not read {artifact['name']}, trying again: {e}", flush = True)
            continue
        seen.add(artifact["id"])
        yield artifact["name"], report, artifact["created_at"]


def collect(
    hashes: set[str],
    machines: int,
    uses: int,
    timeout: float,
    use: float,
    grace: float,
    poll: float,
) -> dict:
    """The `use` limit counts from the last installer answer, because a runner can start minutes late."""
    reports: dict[str, dict] = {}
    earlier: dict[str, dict] = {}
    seen: set[int] = set()
    start = time.monotonic()
    began = answered = finished = None
    while True:
        try:
            if began is None:
                began = attempt_began()
            for name, report, created in new_reports(seen):
                # A run started again signs new files: a report about the old ones says nothing.
                about = set(report.get("installers", []))
                if not about or not about <= hashes:
                    print(f"{name}: not about these files, ignored", flush = True)
                    continue
                # Microsoft may have cleared the same files since an earlier attempt: ask again first.
                if created < began:
                    earlier[name] = report
                    continue
                reports[name] = report
                if name.startswith(STARTS) and "verdict" in report:
                    answered = time.monotonic()
                print(f"{name}: {'answered' if proven(report) else 'cannot tell'}", flush = True)
        except UNREADABLE as e:
            print(f"could not read the reports, trying again: {e}", flush = True)
        now = time.monotonic()
        done = [report for name, report in reports.items() if name.startswith(USE)]
        starts = [report for name, report in reports.items() if name.startswith(STARTS)]
        if (
            finished is None
            and sum("use" in report for report in done) >= uses - 1
            and hashes <= told_about(reports)
        ):
            finished = now
        refused = any(row["refused"] for row in rows_of(reports))
        if (
            refused
            or (len(done) >= uses and len(starts) >= machines)
            or (finished is not None and now - finished >= grace)
            or (answered is not None and now - answered >= use)
            or now - start >= timeout
        ):
            # Without a new answer about a file the earlier ones stand, a refusal included.
            told = told_about(reports)
            for name, report in earlier.items():
                rows = [row for row in report.get("verdict", []) if row["sha256"] not in told]
                if rows:
                    reports[f"{name} earlier"] = {**report, "verdict": rows}
            return reports
        time.sleep(poll)


def proven(report: dict) -> bool:
    """Smart App Control refused the unsigned program before and after the installers were tried."""
    return any(row["proven"] for row in report.get("verdict", []))


def rows_of(reports: dict) -> list[dict]:
    rows = [row for report in reports.values() for row in report.get("verdict", [])]
    for report in reports.values():
        used = [r for r in report.get("verdict", []) if r["file"].endswith("installed and opened")]
        if "use" in report and used:
            use = report["use"]
            label = used[0]["file"].replace("installed and opened", "set up and used")
            rows.append(
                {**used[0], "file": label, "refused": use["refused"], "reason": use["reason"]}
            )
    return rows


def told_about(reports: dict) -> set[str]:
    return {row["sha256"] for row in rows_of(reports) if row["proven"] or row["refused"]}


def cell(text) -> str:
    return " ".join(str(text).split()).replace("|", "\\|").replace("<", "&lt;").replace("`", "'")


def not_checked(reports: dict, installers: dict[str, str]) -> list[str]:
    """Installers no machine could tell about; each machine has only some of them."""
    told = told_about(reports)
    return sorted(name for sha256, name in installers.items() if sha256 not in told)


def render(
    reports: dict, installers: dict[str, str], machines: int, users: int
) -> tuple[str, bool, int]:
    """The summary, whether an installer is refused, and how many machines could tell."""
    rows: dict[str, dict] = {}
    for row in rows_of(reports):
        # One refusal is enough, however many machines allow the file.
        old = rows.get(row["file"])
        if old is None or row["refused"] or (row["proven"] and not old["refused"]):
            rows[row["file"]] = row
    told = {n.split("-")[2].split()[0] for n, report in reports.items() if proven(report)}
    refused = any(row["refused"] for row in rows.values())
    out = ["## Windows installers with Smart App Control and Defender on", ""]
    if not told:
        out += [
            "> [!WARNING]",
            "> **No machine could tell. Smart App Control was NOT checked.**",
            "",
        ]
    out += [
        f"{len(told)} of {machines} Windows 11 machines gave an answer.",
        "",
        "| Installer | Allowed | Reason | SHA-256 |",
        "| --- | --- | --- | --- |",
    ]
    for name in sorted(set(installers.values()) | set(rows)):
        row = rows.get(name)
        state = "not checked"
        if row and (row["refused"] or row["proven"]):
            state = "**refused**" if row["refused"] else "yes"
        elif row:
            state = "by Defender; Smart App Control not checked"
        sha256 = next((k for k, v in installers.items() if name.startswith(v)), "")
        out.append(f"| {name} | {state} | {cell(row['reason']) if row else ''} | {sha256} |")
    if refused:
        out += ["", f"Report each refused file at {SUBMIT} (signed in, **Software developer**, "
                "**Incorrectly detected**). This clears Defender and Smart App Control."]  # fmt: skip
    uses = {
        name[len(USE) :]: report["use"]
        for name, report in sorted(reports.items())
        if "use" in report
    }
    if reports:
        out += ["", f"The app was set up and used on {len(uses)} of {users} machines."]
    if uses:
        out += ["", "### Real use: set Studio up, load a tiny model, chat", "",
                "| Machine | Step | Result | Seconds | Detail |", "| --- | --- | --- | ---: | --- |"]  # fmt: skip
    for machine, use in uses.items():
        for step in use["steps"]:
            state = "ok" if step["ok"] else "**failed**"
            out.append(
                f"| {machine} | {step['name']} | {state} | {step['seconds']} | {cell(step['detail'])} |"
            )
    events = [(machine, event) for machine, use in uses.items() for event in use["events"]]
    if events:
        out += ["", "Refused by Windows meanwhile (3077: Smart App Control, 1116 and 1117: Defender):", "",
                "| Machine | Event | File | Reason | Times | Signed by us |", "| --- | --- | --- | --- | ---: | --- |"]  # fmt: skip
    for machine, event in events:
        ours = "yes" if event["ours"] else "no"
        out.append(
            f"| {machine} | {event['id']} | {cell(event['file'])} | {cell(event['reason'])} "
            f"| {event['times']} | {ours} |"
        )
    return "\n".join(out) + "\n", refused, len(told)


def main(argv = None) -> int:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("installers", type = Path)
    parser.add_argument("--machines", type = int, required = True)
    parser.add_argument("--uses", type = int, required = True, help = "machines that also use the app")
    parser.add_argument("--timeout-seconds", type = float, default = 1200)
    parser.add_argument("--use-seconds", type = float, default = USE_SECONDS)
    parser.add_argument("--grace-seconds", type = float, default = 240)
    parser.add_argument("--poll-seconds", type = float, default = 15)
    parser.add_argument("--report-only", action = "store_true")
    parser.add_argument("--output-markdown", type = Path)
    args = parser.parse_args(argv)
    installers = {
        hashlib.sha256(path.read_bytes()).hexdigest(): path.name
        for path in sorted(args.installers.glob("*.exe"))
    }
    if not installers:
        print(f"::error::no installers in {args.installers}")
        return 1
    reports = collect(
        set(installers),
        args.machines,
        args.uses,
        args.timeout_seconds,
        args.use_seconds,
        args.grace_seconds,
        args.poll_seconds,
    )
    text, refused, told = render(reports, installers, args.machines, args.uses)
    print(text)
    if args.output_markdown:
        args.output_markdown.write_text(text, encoding = "utf-8")
    if not told:
        print(
            "::warning title=Smart App Control NOT checked::On no machine did Smart App Control refuse an unsigned "
            "program, so what it does with these installers is not known. The release is not held back for it."
        )
    elif told < args.machines and not refused:
        print(
            f"::warning::Only {told} of {args.machines} machines could check the Windows installers."
        )
        for name in not_checked(reports, installers):
            print(f"::warning::No machine could tell what Smart App Control does with {name}.")
    used = sum("use" in report for report in reports.values())
    if reports and used < args.uses and not refused:
        print(
            f"::warning::Only {used} of {args.uses} machines finished setting the app up and using it."
        )
    for name, report in reports.items():
        use = report.get("use", {"steps": [], "events": []})
        for step in use["steps"]:
            if not step["ok"]:
                print(f"::warning::{name}: {step['name']} failed: {cell(step['detail'])}")
        for event in use["events"]:
            print(
                f"::warning::{name}: Windows refused {event['file']} ({event['id']}, {event['reason']})"
            )
    return int(refused and not args.report_only)


if __name__ == "__main__":
    sys.exit(main())
