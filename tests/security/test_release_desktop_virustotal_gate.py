# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Windows installer VirusTotal flags is held back before it is published (#25581)."""

import collections
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import virustotal_scan as vt  # noqa: E402


def _workflow():
    path = ROOT / ".github" / "workflows" / "release-desktop.yml"
    return yaml.safe_load(path.read_text(encoding = "utf-8"))


def _step(job, name):
    return next(step for step in job["steps"] if step.get("name") == name)


def test_publishing_waits_for_the_check_of_the_packaged_installers():
    jobs = _workflow()["jobs"]
    gate = jobs["virustotal-windows"]
    publish_wait = _step(jobs["publish-release"], "Wait for the build matrix")["run"]
    assert f"'{gate['name']}'" in publish_wait
    # publish-release refuses when a job has no record, so this one must exist from the start.
    assert gate["needs"] == ["prepare-version"] and "if" not in gate
    assert "continue-on-error" not in gate
    names = [step.get("name") for step in gate["steps"]]
    send = _step(gate, "Send the signed Windows installers as they arrive")["run"]
    assert "for name in windows-arm64 windows-x64 windows-universal; do" in send
    # A file that does not come must stop the job, not leave it with nothing to check.
    assert send.startswith("set -euo pipefail") and "fetch-release-files.sh 110" in send
    assert re.search(r'fetch-release-files\.sh 110 "\$dir" "\$name"$', send, re.M)
    assert names.index("Send the signed Windows installers as they arrive") < names.index(
        "Check the installers"
    )


def test_virustotal_gets_at_most_two_requests_a_minute():
    gate = _workflow()["jobs"]["virustotal-windows"]
    send = _step(gate, "Send the signed Windows installers as they arrive")["run"]
    for run in (send, _step(gate, "Check the installers")["run"]):
        assert int(re.search(r"--request-interval (\d+)", run)[1]) > 30
    # The pause is only kept within one call.
    assert re.search(r"--submit-only .*\n +sleep 31\b", send)


def test_virustotal_is_asked_once_per_release_and_the_report_always_shown():
    jobs = _workflow()["jobs"]
    asking = [name for name, job in jobs.items() if "virustotal_scan.py" in str(job["steps"])]
    assert asking == ["virustotal-windows"]
    summary = _step(jobs["virustotal-windows"], "Publish the summary")
    assert summary["if"] == "always()" and "$GITHUB_STEP_SUMMARY" in summary["run"]
    # The packet with what to send to which vendor is part of that report.
    flagged = vt.FileReport(name = "a.exe", stats = vt.ScanStats(malicious = 1), detections = ["X"])
    assert "False-positive submission packet" in vt.render_markdown([flagged], 4)


def test_a_slow_build_still_leaves_time_for_the_check():
    jobs = _workflow()["jobs"]

    def waits(job, step):
        return int(re.search(r"^DEADLINE=.*\+ (\d+) \* 60", _step(job, step)["run"], re.M)[1])

    gate, publish = jobs["virustotal-windows"], jobs["publish-release"]
    send = _step(gate, "Send the signed Windows installers as they arrive")["run"]
    gate_wait = int(re.search(r"fetch-release-files\.sh (\d+)", send)[1])
    scan = int(re.search(r"--timeout-seconds (\d+)", _step(gate, "Check the installers")["run"])[1])
    assert gate_wait >= jobs["windows-installer"]["timeout-minutes"]
    assert gate["timeout-minutes"] > gate_wait + scan / 60
    assert waits(publish, "Wait for the build matrix") > gate_wait + scan / 60
    assert publish["timeout-minutes"] > waits(publish, "Wait for the build matrix")
    announce = jobs["discord-announce"]
    follow = waits(announce, "Wait for the published release")
    assert announce["timeout-minutes"] > follow > publish["timeout-minutes"]


def test_the_check_holds_no_signing_or_release_credentials():
    gate = _workflow()["jobs"]["virustotal-windows"]
    assert gate["permissions"] == {"contents": "read", "actions": "read"}
    assert "environment" not in gate and "env" not in gate
    secrets = {v for s in gate["steps"] for v in s.get("env", {}).values() if "secrets." in str(v)}
    assert secrets == {"${{ secrets.VIRUS_TOTAL_API_TOKEN }}"}


@pytest.mark.skipif(shutil.which("bash") is None, reason = "bash is not installed")
@pytest.mark.parametrize(
    "override, scan_exit, code",
    [
        ("false", 0, 0),
        ("false", 1, 1),
        ("true", 0, 0),
    ],
)
def test_a_flagged_installer_stops_the_release_unless_overridden(
    tmp_path, override, scan_exit, code
):
    run = _step(_workflow()["jobs"]["virustotal-windows"], "Check the installers")["run"]
    fake = tmp_path / "python3"
    fake.write_text(f'#!/bin/sh\necho "$@" > "{tmp_path}/argv"\nexit {scan_exit}\n')
    fake.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "RUNNER_TEMP": str(tmp_path),
        "PUBLISH_FLAGGED": override,
    }
    done = subprocess.run(["bash", "-c", run], env = env, capture_output = True, text = True)
    assert done.returncode == code, done.stderr
    assert ("nothing was published" in done.stdout) == bool(code)
    argv = (tmp_path / "argv").read_text()
    assert ("--fail-threshold 4" in argv) == (override == "false")
    assert ("--fail-engines Microsoft,BitDefender," in argv) == (override == "false")


def _installer(tmp_path, monkeypatch, lookup):
    monkeypatch.setattr(vt.VirusTotalClient, "lookup_hash", lookup)
    monkeypatch.setenv(vt.API_KEY_ENV, "x")
    bundle = tmp_path / "a.exe"
    bundle.write_bytes(b"MZ")
    return str(bundle)


@pytest.mark.parametrize(
    "detections, code",
    [
        ({}, 0),
        ({"DeepInstinct": "MALICIOUS"}, 0),  # v0.1.940-beta, which Windows allows
        ({"Microsoft": "Trojan:Win32/Wacatac.B!ml"}, 1),
        ({"bitdefender": None}, 1),
        (dict.fromkeys("ABC"), 0),
        (dict.fromkeys("ABCD"), 1),
    ],
)
def test_one_widely_used_engine_or_four_of_any_kind_fail(tmp_path, monkeypatch, detections, code):
    results = {
        name: {"category": "malicious", "result": label} for name, label in detections.items()
    }
    answer = {
        "last_analysis_stats": {"malicious": len(results), "undetected": 60},
        "last_analysis_results": results,
    }
    bundle = _installer(tmp_path, monkeypatch, lambda *_, **__: {"data": {"attributes": answer}})
    assert (
        vt.main([bundle, "--fail-threshold", "4", "--fail-engines", "Microsoft, BitDefender"])
        == code
    )
    assert vt.main([bundle]) == 0, "without the options the scan is advisory"


def test_the_summary_names_the_engines_that_stop_a_release():
    flagged = vt.FileReport(name = "a.exe", detections = ["Avast (Trojan)"])
    text = vt.render_markdown([flagged], 4, ["Microsoft", "BitDefender"])
    assert "Failure threshold: 4" in text and "fails: Microsoft, BitDefender." in text
    assert "Advisory only" not in vt.render_markdown([], 0, ["Microsoft"])
    assert "Advisory only" in vt.render_markdown([flagged], 0)


def test_a_missing_key_is_a_visible_warning(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(vt.API_KEY_ENV, raising = False)
    assert vt.main([str(tmp_path), "--fail-threshold", "4"]) == 0
    assert "::warning" in capsys.readouterr().out


def test_an_outage_does_not_hold_a_release_back(tmp_path, monkeypatch, capsys):
    def outage(*_, **__):
        raise RuntimeError("HTTP 503")

    bundle = _installer(tmp_path, monkeypatch, outage)
    assert vt.main([bundle, "--fail-threshold", "4", "--fail-engines", "Microsoft"]) == 0
    assert "HTTP 503" in capsys.readouterr().out


INSTALLERS = ["Windows-ARM64.exe", "Windows-x64.exe", "Windows.exe"]


def _run_gate(tmp_path, monkeypatch, answer):
    """Run the gate on a fake clock, `answer(method, url)` being VirusTotal and None a request that hangs. Returns the exit code and the seconds it took."""
    now = [0.0]

    def transport(method, url, headers, body, timeout):
        if "up.example" in url:
            name = re.search(rb'filename="([^"]+)"', body)[1].decode()
            return 200, json.dumps({"data": {"id": name}}).encode()
        reply = answer(method, url)
        if reply is None:
            sleep(timeout)
            raise TimeoutError("timed out")
        return reply

    def sleep(seconds):
        now[0] += seconds

    def clock():
        return now[0]

    client = functools.partial(vt.VirusTotalClient, transport = transport, sleep = sleep, clock = clock)
    monkeypatch.setattr(vt, "VirusTotalClient", client)
    monkeypatch.setattr(vt, "time", types.SimpleNamespace(monotonic = clock))
    monkeypatch.setenv(vt.API_KEY_ENV, "x")
    for name in INSTALLERS:
        (tmp_path / name).write_bytes(name.encode())
    options = "--timeout-seconds 1200 --fail-threshold 4 --fail-engines Microsoft".split()
    return vt.main([str(tmp_path), *options]), now[0]


@pytest.mark.parametrize("malicious, code", [(0, 0), (4, 1)])
@pytest.mark.parametrize("fault", ["lookup hangs", "poll hangs", "analysis never ends"])
@pytest.mark.parametrize("stuck", INSTALLERS)
def test_one_stuck_installer_does_not_hide_the_verdict_of_the_others(
    tmp_path, monkeypatch, capsys, stuck, fault, malicious, code
):
    sha256 = hashlib.sha256(stuck.encode()).hexdigest()
    polls = collections.Counter()

    def answer(method, url):
        if url.endswith("/upload_url"):
            return 200, b'{"data": "https://up.example/x"}'
        if "/analyses/" not in url:
            return None if fault == "lookup hangs" and url.endswith(sha256) else (404, b"{}")
        polls[url] += 1
        is_stuck = url.endswith(f"/{stuck}")
        if is_stuck and fault == "poll hangs":
            return None
        if polls[url] == 1:
            return 503, b""
        status = "queued" if is_stuck or polls[url] == 2 else "completed"
        attributes = {"status": status, "stats": {"malicious": malicious, "undetected": 60}}
        return 200, json.dumps({"data": {"attributes": attributes}}).encode()

    exit_code, seconds = _run_gate(tmp_path, monkeypatch, answer)
    out = capsys.readouterr().out
    assert exit_code == code and seconds <= 1200
    others = [name for name in INSTALLERS if name != stuck]
    assert re.findall(r"asset=(\S+) .*source='uploaded'", out) == others
    assert re.findall(r"asset=(\S+) .*not checked", out) == [stuck]


def test_a_used_up_quota_ends_in_time_and_does_not_read_as_clean(tmp_path, monkeypatch, capsys):
    error = b'{"error": {"code": "QuotaExceededError", "message": "Quota exceeded"}}'
    exit_code, seconds = _run_gate(tmp_path, monkeypatch, lambda *_: (429, error))
    out = capsys.readouterr().out
    assert exit_code == 0 and seconds <= 1200
    assert re.findall(r"asset=(\S+) .*not checked", out) == INSTALLERS
    assert "malicious=" not in out and out.count("::warning") == len(INSTALLERS)


def test_the_flagged_files_are_kept_to_report_them():
    keep = _step(
        _workflow()["jobs"]["virustotal-windows"], "Preserve the flagged Windows installers"
    )
    assert keep["if"] == "failure() && steps.check.outcome == 'failure'"
    assert "windows-installers/*.exe" in keep["with"]["path"]
    assert keep["with"]["retention-days"] == 90
