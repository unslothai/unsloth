# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Windows installer VirusTotal flags is held back before it is published (#25581)."""

import os
import re
import shutil
import subprocess
import sys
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
    wait = _step(gate, "Wait for the signed Windows installers")["run"]
    assert f"LEGS=('{jobs['windows-installer']['name']}')" in wait
    download = _step(gate, "Download the signed Windows installers")
    assert download["with"]["pattern"] == "desktop-release-windows-*"


def test_a_slow_build_still_leaves_time_for_the_check():
    jobs = _workflow()["jobs"]

    def waits(job, step):
        return int(re.search(r"^DEADLINE=.*\+ (\d+) \* 60", _step(job, step)["run"], re.M)[1])

    gate, publish = jobs["virustotal-windows"], jobs["publish-release"]
    gate_wait = waits(gate, "Wait for the signed Windows installers")
    scan = int(re.search(r"--timeout-seconds (\d+)", _step(gate, "Check the installers")["run"])[1])
    assert gate_wait >= jobs["windows-installer"]["timeout-minutes"]
    assert gate["timeout-minutes"] > gate_wait + scan / 60
    assert waits(publish, "Wait for the build matrix") > gate_wait + scan / 60
    assert publish["timeout-minutes"] > waits(publish, "Wait for the build matrix")
    for name in ("discord-announce", "virustotal-scan"):
        follow = waits(jobs[name], "Wait for the published release")
        assert jobs[name]["timeout-minutes"] > follow > publish["timeout-minutes"]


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
    text = vt.render_markdown([vt.FileReport(name = "a.exe")], 4, ["Microsoft", "BitDefender"])
    assert "Failure threshold: 4" in text and "Microsoft, BitDefender" in text
    assert "Advisory only" not in vt.render_markdown([], 0, ["Microsoft"])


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


def test_the_flagged_files_are_kept_to_report_them():
    keep = _step(
        _workflow()["jobs"]["virustotal-windows"], "Preserve the flagged Windows installers"
    )
    assert keep["if"] == "failure() && steps.check.outcome == 'failure'"
    assert "windows-installers/*.exe" in keep["with"]["path"]
    assert keep["with"]["retention-days"] == 90
