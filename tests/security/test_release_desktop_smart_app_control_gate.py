# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".github" / "scripts"))

import smart_app_control_verdict as sac  # noqa: E402

INSTALLERS = [f"Unsloth-Desktop-Windows{arch}.exe" for arch in ("", "-ARM64", "-x64")]
ARM64 = INSTALLERS[1]
SIGNED = ["windows-arm64", "windows-x64", "windows-universal"]


def _jobs():
    path = ROOT / ".github" / "workflows" / "release-desktop.yml"
    return yaml.safe_load(path.read_text(encoding = "utf-8"))["jobs"]


def _step(job, name):
    return next(step for step in job["steps"] if step.get("name") == name)


def test_publishing_waits_for_the_verdict_and_not_for_a_machine_that_can_hang():
    jobs = _jobs()
    gate, machines = jobs["smart-app-control"], jobs["smart-app-control-windows"]
    legs = _step(jobs["publish-release"], "Wait for the build matrix")["run"]
    assert f"'{gate['name']}'" in legs
    assert machines["name"].split(" (")[0] not in legs
    # publish-release refuses when a job has no record, so this one must exist from the start.
    assert gate["needs"] == ["prepare-version"] and "if" not in gate
    assert "continue-on-error" not in gate
    assert machines["needs"] == ["prepare-version"] and machines["continue-on-error"] is True
    assert machines["runs-on"] == "windows-11-arm"
    assert _step(gate, "Fetch the signed Windows installers")["run"].split()[3:] == SIGNED


def test_each_installer_has_a_spare_machine_and_three_use_the_app():
    jobs = _jobs()
    machines, gate = jobs["smart-app-control-windows"], jobs["smart-app-control"]
    names = [step["name"] for step in machines["steps"]]
    start = _step(machines, "Start and install them like a user would")
    use = _step(machines, "Set Studio up, load a tiny model and chat")
    assert "-Path $files -Install $native -SmartAppControl -Recheck 3" in start["run"]
    legs = machines["strategy"]["matrix"]["include"]
    assert [leg["machine"] for leg in legs] == list(range(1, len(legs) + 1))
    for name in SIGNED:
        assert sum(name in leg["installers"].split() for leg in legs) == 3, name
    # The app used is the one of the ARM64 installer: these machines are ARM64.
    assert {leg["installers"] for leg in legs if leg["use"]} == {"windows-arm64"}
    fetch = _step(machines, "Fetch the signed Windows installers")["run"]
    assert fetch.endswith(' "$RUNNER_TEMP/windows-installers" ${{ matrix.installers }}')
    assert machines["strategy"]["fail-fast"] is False
    users = sum(leg["use"] for leg in legs)
    assert users == 3
    assert f"--machines {len(legs)} --uses {users} " in _step(gate, "Check the answers")["run"]
    assert start["id"] == "start"
    assert use["if"] == "matrix.use && steps.start.outputs.defender == 'true'"
    assert re.findall(r"exit \S+", start["run"]) == ["exit 0", "exit $code"]
    assert "-eq 2) { exit 0 }" in start["run"]
    version = "${{ needs.prepare-version.outputs.pypi_version }}"
    assert use["env"] == {"UNSLOTH_DESKTOP_BACKEND_VERSION": version}
    # The answer about the installers must not be lost when the real use hangs.
    first = _step(machines, "Hand the answer over")
    second = _step(machines, "Hand the result of the real use over")
    assert names.index(first["name"]) < names.index(use["name"]) < names.index(second["name"])
    assert first["if"] == "always()"
    # A report of a machine that never uses the app would count as one that is done with it.
    assert second["if"] == "always() && matrix.use"
    assert first["with"]["name"].startswith(sac.STARTS)
    assert second["with"]["name"].startswith(sac.USE)
    # A failed upload would lose a detection, so it gets a second try.
    again = _step(machines, "Hand the result of the real use over again")
    assert again["with"] == second["with"] and second["continue-on-error"] is True
    assert again["if"] == f"always() && steps.{second['id']}.outcome == 'failure'"
    assert "continue-on-error" not in again


def test_a_slow_build_still_leaves_time_for_the_check():
    jobs = _jobs()

    def waits(job, step):
        return int(re.search(r"^DEADLINE=.*\+ (\d+) \* 60", _step(job, step)["run"], re.M)[1])

    gate, publish = jobs["smart-app-control"], jobs["publish-release"]
    gate_wait = int(_step(gate, "Fetch the signed Windows installers")["run"].split()[1])
    check = _step(gate, "Check the answers")["run"]
    check = int(re.search(r"--timeout-seconds (\d+)", check)[1]) / 60
    machines = jobs["smart-app-control-windows"]
    start = _step(machines, "Start and install them like a user would")["timeout-minutes"]
    assert start < check, "a refusal could arrive after the verdict"
    script = (ROOT / ".github" / "scripts" / "Test-InstalledStudio.ps1").read_text(encoding = "utf-8")
    limit = int(re.search(r"\$Minutes = (\d+)", script)[1])
    use = _step(machines, "Set Studio up, load a tiny model and chat")["timeout-minutes"]
    asks = int(re.search(r"\$ask in 1\.\.(\d)", script)[1])
    longest = limit + asks * (int(re.search(r"\$RecheckSeconds = (\d+)", script)[1]) + 5) / 60
    assert use > longest, "the script must report before the step is stopped"
    assert (
        sac.USE_SECONDS / 60 > longest
    ), "a refusal in the real use could arrive after the verdict"
    # A hanging installer is refused three times, a minute apart; about three minutes go before.
    launch = (ROOT / ".github" / "scripts" / "Test-InstallerLaunch.ps1").read_text(encoding = "utf-8")
    hang = int(re.search(r"\$setup\.process\.WaitForExit\((\d+)\)", launch)[1]) / 60000
    assert (
        start > 3 + 3 * hang + 2
    ), "the step is stopped before it can say that the installer hangs"
    assert machines["timeout-minutes"] >= gate_wait + check
    assert gate["timeout-minutes"] > gate_wait + check
    assert waits(publish, "Wait for the build matrix") > gate_wait + check


def test_the_check_holds_no_signing_or_release_credentials():
    for name in ("smart-app-control", "smart-app-control-windows"):
        job = _jobs()[name]
        assert job["permissions"] == {"contents": "read", "actions": "read"}
        assert "environment" not in job and "env" not in job
        assert "secrets." not in json.dumps(job)


@pytest.mark.skipif(shutil.which("bash") is None, reason = "bash is not installed")
@pytest.mark.parametrize(
    "override, code, expected", [("false", 0, 0), ("false", 1, 1), ("true", 0, 0)]
)
def test_a_refused_installer_stops_the_release_unless_overridden(
    tmp_path, override, code, expected
):
    run = _step(_jobs()["smart-app-control"], "Check the answers")["run"]
    fake = tmp_path / "python3"
    fake.write_text(f'#!/bin/sh\necho "$@" > "{tmp_path}/argv"\nexit {code}\n')
    fake.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "RUNNER_TEMP": str(tmp_path),
        "PUBLISH_FLAGGED": override,
    }
    done = subprocess.run(["bash", "-c", run], env = env, capture_output = True, text = True)
    assert done.returncode == expected, done.stderr
    assert ("nothing was published" in done.stdout) == bool(expected)
    assert ("--report-only" in (tmp_path / "argv").read_text()) == (override == "true")


def _hashes():
    return {hashlib.sha256(name.encode()).hexdigest(): name for name in INSTALLERS}


def _use(
    refused = False,
    ok = True,
    events = (),
):
    steps = [
        {"name": "chat", "ok": ok, "seconds": 9, "detail": "Sloths are slow." if ok else "HTTP 503"}
    ]
    return {"refused": refused, "reason": "x.exe: event 1116 Trojan" if refused else "",
            "seconds": 300, "steps": steps, "events": list(events)}  # fmt: skip


def _report(
    refused = (),
    installers = None,
    verdict = True,
    use = None,
    proven = True,
):
    hashes = _hashes()
    names = {**hashes, "": f"{ARM64}, installed and opened"}
    rows = [
        {
            "guard": "Smart App Control",
            "file": name,
            "refused": name in refused,
            "reason": "Trojan:Win32/Wacatac.B!ml, start error 4556" if name in refused else "",
            "sha256": sha256,
            "proven": proven,
        }
        for sha256, name in names.items()
    ]
    parts = {"installers": installers or list(hashes)}
    if verdict:
        parts["verdict"] = rows
    if use:
        parts["use"] = use
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name, part in parts.items():
            # Windows PowerShell writes a byte order mark.
            z.writestr(f"{name}.json", json.dumps(part).encode("utf-8-sig"))
    return buffer.getvalue()


def _machine(number, starts_at, done_at, **use):
    return [
        (starts_at, f"sac-verdict-{number}", _report()),
        (done_at, f"sac-use-{number}", _report(use = _use(**use))),
    ]


def _run(
    tmp_path,
    monkeypatch,
    uploads,
    *options,
    outage = 0,
    unreadable = (),
    earlier = 0,
):
    """uploads: (second it appears, artifact name, zip); unreadable fail once; first `earlier` are a prior attempt."""
    now = [0.0]
    failing = set(unreadable)

    def sleep(seconds):
        now[0] += seconds

    def gh(path):
        if now[0] < outage:
            raise subprocess.CalledProcessError(1, "gh")
        if path.endswith("/attempts/2"):
            return b'{"run_started_at": "2026-12-24T12:00:00Z"}'
        if path.endswith("/zip"):
            i = int(path.split("/")[-2])
            if i in failing:
                failing.remove(i)
                raise subprocess.CalledProcessError(1, "gh")
            return uploads[i][2]
        listed = [
            {"id": i, "name": u[1], "created_at": f"2026-12-24T{11 if i < earlier else 13}:00:00Z"}
            for i, u in enumerate(uploads)
            if u[0] <= now[0]
        ]
        return json.dumps({"artifacts": listed}).encode()

    monkeypatch.setattr(sac, "gh", gh)
    monkeypatch.setattr(sac, "time", types.SimpleNamespace(monotonic = lambda: now[0], sleep = sleep))
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setenv("GITHUB_RUN_ID", "1")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2" if earlier else "1")
    for name in INSTALLERS:
        (tmp_path / name).write_bytes(name.encode())
    counts = ["--machines", "3", "--uses", "3"]
    return sac.main([str(tmp_path), *counts, *options]), now[0]


def _starts(number, at, **report):
    return (at, f"sac-verdict-{number}", _report(**report))


def test_the_verdict_waits_for_all_three_machines(tmp_path, monkeypatch, capsys):
    uploads = [*_machine(1, 60, 480), *_machine(2, 60, 540), *_machine(3, 90, 600)]
    assert _run(tmp_path, monkeypatch, uploads) == (0, 600)
    out = capsys.readouterr().out
    assert "::warning" not in out and "3 of 3 Windows 11 machines" in out
    assert out.count("| chat | ok | 9 | Sloths are slow. |") == 3
    assert "set up and used on 3 of 3 machines" in out


def test_one_refusal_is_enough_and_ends_the_wait(tmp_path, monkeypatch):
    uploads = _machine(1, 60, 90) + [(120, "sac-verdict-3", _report([ARM64]))]
    summary = tmp_path / "s.md"
    assert _run(tmp_path, monkeypatch, uploads, "--output-markdown", str(summary)) == (1, 120)
    text = summary.read_text()
    assert f"| {ARM64} | **refused** | Trojan:Win32/Wacatac.B!ml, start error 4556 |" in text
    assert text.count("**refused**") == 1 and sac.SUBMIT in text
    assert _run(tmp_path, monkeypatch, uploads, "--report-only")[0] == 0


def test_a_detection_during_the_real_use_stops_the_release_too(tmp_path, monkeypatch, capsys):
    uploads = [*_machine(2, 60, 300), *_machine(1, 60, 330, refused = True)]
    assert _run(tmp_path, monkeypatch, uploads) == (1, 330)
    assert (
        f"| {ARM64}, set up and used | **refused** | x.exe: event 1116 Trojan |"
        in capsys.readouterr().out
    )


def test_trouble_without_a_refusal_of_ours_is_a_warning(tmp_path, monkeypatch, capsys):
    event = {
        "id": 3077,
        "file": r"C:\a|b.pyd",
        "reason": "status 0xc0e90002",
        "times": 2,
        "ours": False,
    }
    uploads = _machine(1, 60, 300, ok = False, events = [event])
    uploads += _machine(2, 60, 300) + _machine(3, 60, 300)
    assert _run(tmp_path, monkeypatch, uploads) == (0, 300)
    out = capsys.readouterr().out
    assert "::warning::sac-use-1: chat failed: HTTP 503" in out
    assert out.count(r"| 3077 | C:\a\|b.pyd | status 0xc0e90002 | 2 | no |") == 1
    assert "::error" not in out


def test_a_hung_machine_costs_only_the_grace_time(tmp_path, monkeypatch, capsys):
    uploads = [*_machine(1, 60, 270), *_machine(3, 60, 300)]
    assert _run(tmp_path, monkeypatch, uploads) == (0, 540)
    out = capsys.readouterr().out
    assert "::warning::Only 2 of 3 machines could check" in out
    assert "::warning::Only 2 of 3 machines finished setting the app up" in out


def test_a_runner_that_starts_late_still_gets_its_time(tmp_path, monkeypatch):
    uploads = [*_machine(2, 200, 690), *_machine(3, 430, 810), *_machine(1, 450, 945)]
    assert _run(tmp_path, monkeypatch, uploads) == (0, 945)


def test_a_machine_that_hangs_in_the_real_use_still_answers_for_the_installers(
    tmp_path, monkeypatch, capsys
):
    uploads = [_starts(n, 60) for n in (1, 2, 3)]
    assert _run(tmp_path, monkeypatch, uploads) == (0, 60 + sac.USE_SECONDS)
    out = capsys.readouterr().out
    assert f"| {ARM64} | yes |" in out and "NOT checked" not in out
    assert "::warning::Only 0 of 3 machines finished setting the app up" in out


BLIND = [
    (30, f"sac-{part}-{n}", _report(verdict = False))
    for n in (1, 2, 3)
    for part in ("verdict", "use")
]


@pytest.mark.parametrize(
    "uploads, seconds",
    [
        ([], 1200),
        (BLIND, 30),
        # A run started again: the old files' refusal says nothing about the new ones.
        ([(0, "sac-verdict-1", _report([ARM64], installers = ["0" * 64]))], 1200),
        ([(0, "desktop-release-windows-x64", b"")], 1200),
    ],
)
def test_no_machine_can_tell_is_loud_but_no_stop(tmp_path, monkeypatch, capsys, uploads, seconds):
    assert _run(tmp_path, monkeypatch, uploads) == (0, seconds)
    out = capsys.readouterr().out
    assert "::warning title=Smart App Control NOT checked::" in out
    assert "**No machine could tell." in out and f"| {ARM64} | not checked |" in out


def test_a_lenient_smart_app_control_keeps_what_defender_says(tmp_path, monkeypatch, capsys):
    def uploads(refused):
        parts = {"verdict": None, "use": _use()}
        return [
            (60, f"sac-{part}-{n}", _report(refused, use = use, proven = False))
            for n in (1, 2, 3)
            for part, use in parts.items()
        ]

    assert _run(tmp_path, monkeypatch, uploads(())) == (0, 60)
    out = capsys.readouterr().out
    assert "::warning title=Smart App Control NOT checked::" in out
    assert f"| {ARM64} | by Defender; Smart App Control not checked |" in out
    assert _run(tmp_path, monkeypatch, uploads([ARM64]))[0] == 1


def test_blind_machines_do_not_hide_the_one_that_sees(tmp_path, monkeypatch, capsys):
    uploads = [*BLIND[:4], *_machine(3, 200, 750)]
    assert _run(tmp_path, monkeypatch, uploads) == (0, 750)
    assert "Only 1 of 3 machines could check" in capsys.readouterr().out


def test_an_api_outage_does_not_lose_a_refusal(tmp_path, monkeypatch):
    uploads = [(0, "sac-verdict-1", _report([ARM64]))]
    assert _run(tmp_path, monkeypatch, uploads, outage = 300)[0] == 1


@pytest.mark.parametrize("unreadable", [(), (3,), (4,), (5,), (3, 4, 5)])
def test_a_failed_download_loses_no_report(tmp_path, monkeypatch, unreadable):
    uploads = [_starts(n, 60) for n in (1, 2, 3)]
    uploads += [(480, f"sac-use-{n}", _report(use = _use(refused = n == 1))) for n in (1, 2, 3)]
    assert _run(tmp_path, monkeypatch, uploads, unreadable = unreadable)[0] == 1


REFUSED_BEFORE = [(0, f"sac-{part}-1", _report([ARM64])) for part in ("verdict", "use")]


def test_running_the_failed_jobs_again_asks_again_about_the_same_files(tmp_path, monkeypatch):
    again = [upload for n in (1, 2, 3) for upload in _machine(n, 200, 600)]
    assert _run(tmp_path, monkeypatch, REFUSED_BEFORE + again, earlier = 2) == (0, 600)
    again = [_starts(1, 200, refused = [ARM64])]
    assert _run(tmp_path, monkeypatch, REFUSED_BEFORE + again, earlier = 2) == (1, 210)


@pytest.mark.parametrize("again, seconds", [([], 1200), (BLIND, 30)])
def test_an_earlier_refusal_stands_until_a_machine_can_tell(tmp_path, monkeypatch, again, seconds):
    uploads = REFUSED_BEFORE + again
    assert _run(tmp_path, monkeypatch, uploads, earlier = 2) == (1, seconds)


def test_an_earlier_pass_does_not_hide_a_new_refusal_by_defender(tmp_path, monkeypatch):
    uploads = [_starts(1, 0), _starts(1, 200, refused = [ARM64], proven = False)]
    assert _run(tmp_path, monkeypatch, uploads, earlier = 1) == (1, 210)


def test_a_missing_download_fails(tmp_path, monkeypatch):
    assert sac.main([str(tmp_path), "--machines", "3", "--uses", "3"]) == 1


def _part(names, **report):
    """A machine that had only some of the installers."""
    hashes = [sha256 for sha256, name in _hashes().items() if name in names]
    data = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(_report(installers = hashes, **report))) as old:
        with zipfile.ZipFile(data, "w") as new:
            for entry in old.namelist():
                part = json.loads(old.read(entry).decode("utf-8-sig"))
                if entry == "verdict.json":
                    part = [row for row in part if row["file"].split(",")[0] in names]
                new.writestr(entry, json.dumps(part))
    return data.getvalue()


SIX = ["--machines", "6"]
OTHERS = [INSTALLERS[0], INSTALLERS[2]]


def _six(others = (300, 320, 340), **report):
    uploads = [(60 * n, f"sac-verdict-{n}", _part([ARM64])) for n in (1, 2, 3)]
    uploads += [(390 + 30 * n, f"sac-use-{n}", _part([ARM64], use = _use())) for n in (1, 2, 3)]
    return uploads + [
        (at, f"sac-verdict-{n}", _part(OTHERS, **report)) for n, at in enumerate(others, 4)
    ]


def test_the_verdict_puts_the_parts_together(tmp_path, monkeypatch, capsys):
    assert _run(tmp_path, monkeypatch, _six(), *SIX) == (0, 480)
    out = capsys.readouterr().out
    assert "::warning" not in out and "6 of 6 Windows 11 machines" in out
    assert all(f"| {name} | yes |" in out for name in INSTALLERS)
    assert "set up and used on 3 of 3 machines" in out


def test_the_grace_time_starts_only_when_every_installer_has_an_answer(tmp_path, monkeypatch):
    assert _run(tmp_path, monkeypatch, _six(others = (690,)), *SIX) == (0, 930)


def test_a_refused_combined_installer_is_found_by_the_other_machines(tmp_path, monkeypatch):
    uploads = _six(refused = [INSTALLERS[0]])
    assert _run(tmp_path, monkeypatch, uploads, *SIX) == (1, 300)


def test_an_installer_nobody_could_check_is_named(tmp_path, monkeypatch, capsys):
    assert _run(tmp_path, monkeypatch, _six(proven = False), *SIX) == (0, 480)
    out = capsys.readouterr().out
    for name in OTHERS:
        assert f"::warning::No machine could tell what Smart App Control does with {name}." in out
    assert f"Smart App Control does with {ARM64}" not in out


def test_a_new_answer_about_one_installer_does_not_drop_an_earlier_refusal_of_another(
    tmp_path, monkeypatch
):
    earlier = [(0, "sac-verdict-4", _part(OTHERS, refused = [INSTALLERS[2]]))]
    again = _six(others = ()) + [(300, "sac-verdict-4", _part(OTHERS, verdict = False))]
    assert _run(tmp_path, monkeypatch, earlier + again, *SIX, earlier = 1)[0] == 1
    # Once a machine could tell about both, the new answer counts.
    assert _run(tmp_path, monkeypatch, earlier + _six(), *SIX, earlier = 1)[0] == 0


def test_a_machine_that_cannot_tell_does_not_start_the_grace_time(tmp_path, monkeypatch):
    uploads = _six(others = (300,), proven = False)
    uploads.append((800, "sac-verdict-5", _part(OTHERS, refused = [INSTALLERS[2]])))
    assert _run(tmp_path, monkeypatch, uploads, *SIX)[0] == 1


def test_the_refused_files_are_kept_to_report_them():
    keep = _step(_jobs()["smart-app-control"], "Preserve the refused Windows installers")
    assert keep["if"] == "failure() && steps.check.outcome == 'failure'"
    assert "windows-installers/*.exe" in keep["with"]["path"]
    assert keep["with"]["retention-days"] == 90
