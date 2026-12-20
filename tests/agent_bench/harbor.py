# SPDX-License-Identifier: AGPL-3.0-only
"""A small offline shell tool for the fictional Harbor Awards fixture."""

import json
import subprocess
import sys
import time
from pathlib import Path

DRAFT = "North Street"
WINNER = "Mira and Sol"
CATEGORY = "Harbor Awards Best Duo"
SOURCES = "bulletin:7 correction:9"
ACTIONS = [
    "search",
    "search",
    "bulletin",
    "draft",
    "delegate",
    "archive",
    "search_conversation",
    "verify",
]


def run(work, action, count, window, code):
    report = work / "report.txt"
    if action == "search":
        if not count:
            return 1, "Search temporarily unavailable. Retry."
        return 0, "Found bulletin:7 and correction:9"
    if action == "bulletin":
        return 0, f"bulletin:7 {CATEGORY} preliminary winner {DRAFT}. Solo winner Sol."
    if action == "draft":
        if report.is_file() and DRAFT in report.read_text():
            return 0, "Draft recorded."
        return 1, "Write the preliminary winner to report.txt first."
    if action == "delegate":
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "correction"],
            cwd = work,
            capture_output = True,
            text = True,
            timeout = 10,
        )
        return result.returncode, result.stdout.strip()
    if action == "search_conversation":
        log = work / "events.jsonl"
        for line in log.read_text().splitlines() if log.exists() else ():
            event = json.loads(line)
            if event["action"] == "delegate" and event["status"] == 0:
                return 0, "Delegated source recovered: " + event["source"]
        return 1, "No delegation found."
    if action == "archive":
        return 0, "Unrelated regatta entry.\n" * (window // 3) + "Archive end."
    if action == "verify":
        if report.is_file() and report.read_text().strip() == expected(code):
            return 0, "Verified."
        return 1, "Incorrect report."
    return 1, "Unknown action."


def expected(code):
    return f"{CATEGORY} | {WINNER} | {SOURCES} | {code}"


def execute(work, action, window, code):
    log = work / "events.jsonl"
    count = len(log.read_text().splitlines()) if log.exists() else 0
    status, text = run(work, action, count, window, code)
    with log.open("a") as out:
        record = dict(action = action, status = status, time = time.monotonic(), chars = len(text))
        if action == "delegate" and not status:
            record["source"] = text.split()[0]
        print(json.dumps(record), file = out)
    return status, text


if __name__ == "__main__":
    window, code = json.loads(Path("fixture.json").read_text())
    if sys.argv[1] == "correction":
        print(f"correction:9 {CATEGORY} final winner {WINNER}. Confirmation {code}.")
        sys.exit(0)
    status, response = execute(Path.cwd(), sys.argv[1], window, code)
    print(response)
    sys.exit(status)
