# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One Windows machine runs every Studio phase, so a phase must neither hide, skip nor help another."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOW = REPO / ".github" / "workflows" / "studio-windows-ui-smoke.yml"
HOME_SCRIPT = REPO / ".github" / "scripts" / "studio-home-as-installed.sh"
JOB = "ui-smoke"

# Phase number -> what it must run and the artifacts it must upload.
PHASES = {
    0: (
        [
            "PowerShell installer unit tests",
            "uninstall.ps1 unit tests (argument guard, dual-install icon preserve)",
            "PSModulePath normalization unit tests",
            "uninstall.ps1 argument guard under Windows PowerShell 5.1",
            "Assert install.ps1 used the Windows llama.cpp prebuilt",
            "Assert Unsloth launcher chain (no VBS, hidden PowerShell shortcut)",
            "Launch Unsloth via the shortcut and assert health",
        ],
        [],
    ),
    1: (["Drive the UI suites in two parallel lanes"], ["windows-studio-ui-smoke-artifacts"]),
    2: (["Run Unsloth API & Auth tests"], ["windows-studio-api-smoke-log"]),
    3: (
        [
            "Password rotation (old must fail, new must work)",
            "Multi-turn determinism via OpenAI + Anthropic SDKs",
        ],
        ["windows-openai-anthropic-log"],
    ),
    4: (["Tool calling, server-side tools, thinking on/off"], ["windows-tool-calling-log"]),
    5: (["JSON schema decoding + image input"], ["windows-json-images-log"]),
    6: (
        [
            "First update should be a no-op (prebuilt already validated)",
            "Update must keep the --no-torch install GGUF-only",
            "Second update must also be a no-op",
            "Boot Unsloth briefly to confirm the install is still usable",
            "Uninstall and verify clean",
        ],
        ["windows-studio-update-log"],
    ),
}
# The outcomes every phase may wait for; any other one must come from the phase itself.
SHARED = {"checkout", "install", "assert-prebuilt", "shim", "cache-hf", "prime-hf"}
# Fetched during the install, or used by two phases: a failure costs only the phases that need them.
SHARED_FETCHES = {"sdks", "cache-gguf-tools", "cache-hf-vision"}


def _steps() -> list[dict]:
    return yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))["jobs"][JOB]["steps"]


def _phased() -> list[tuple[int, dict]]:
    phase, out = 0, []
    for step in _steps():
        found = re.match(r"Phase (\d+) environment", str(step.get("name", "")))
        phase = int(found.group(1)) if found else phase
        out.append((phase, step))
    return out


def _exports(phase: int) -> dict[str, str]:
    for number, step in _phased():
        if number == phase and str(step.get("name", "")).startswith("Phase "):
            return dict(re.findall(r'echo "([A-Z_]+)=(.*?)" >> "\$GITHUB_ENV"', step["run"]))
    raise AssertionError(phase)


def _name(step: dict) -> str:
    return str(step.get("name") or step.get("uses"))


@pytest.mark.parametrize("phase", sorted(PHASES))
def test_every_check_and_log_of_the_former_jobs_is_in_its_phase(phase):
    checks, artifacts = PHASES[phase]
    steps = [step for number, step in _phased() if number == phase]
    missing = set(checks) - {_name(step) for step in steps}
    assert not missing, f"phase {phase} no longer runs {sorted(missing)}, and nothing else does"
    uploads = [s for s in steps if "upload-artifact" in str(s.get("uses", ""))]
    assert [s["with"]["name"] for s in uploads] == artifacts
    assert all("always()" in str(s.get("if")) for s in uploads)


def test_the_phases_run_in_order_and_the_uninstall_is_last():
    numbers = [number for number, _ in _phased()]
    assert numbers == sorted(numbers) and set(numbers) == set(PHASES)
    names = [_name(step) for step in _steps()]
    after = names[names.index("Uninstall and verify clean") + 1 :]
    assert after == ["Upload update logs"], f"run without an install: {after}"


def test_a_failure_never_skips_another_phase():
    owners: dict[str, int] = {}
    for phase, step in _phased():
        if "id" in step:
            assert step["id"] not in owners, f"two steps have the id {step['id']}"
            owners[step["id"]] = phase
    for index, (phase, step) in enumerate(_phased()):
        # `wait:` takes no `if:`. Before the units are collected there is nothing to skip for.
        if "wait" in step or step.get("id") == "checkout" or step.get("id", "").startswith("ps"):
            continue
        cond = str(step.get("if", ""))
        assert "cancelled()" in cond or "always()" in cond, (
            f"{_name(step)!r} has the implicit success(), so any earlier failure skips it "
            f"and the log shows nothing about its phase"
        )
        for used in re.findall(r"steps\.([\w-]+)\.", cond):
            assert used in owners, f"{_name(step)!r} waits for an unknown step {used!r}"
            assert used in SHARED | SHARED_FETCHES or owners[used] == phase, (
                f"{_name(step)!r} (phase {phase}) waits for {used!r} of phase {owners[used]}, "
                f"so a failure there hides this phase"
            )


def test_a_failure_is_never_swallowed():
    allowed = {"Collect llama-server logs", "Upload logs"}
    soft = [s for s in _steps() if s.get("continue-on-error")]
    wrong = [
        _name(s)
        for s in soft
        if _name(s) not in allowed and "cache/restore" not in str(s.get("uses"))
    ]
    # Each phase installs its own packages again, and that step is not soft.
    assert wrong == ["Fetch the browser and the Python packages early"], wrong
    early = next(s for s in soft if _name(s) == wrong[0])["run"]
    later = "\n".join(str(s.get("run", "")) for s in _steps() if not s.get("continue-on-error"))
    packages = re.findall(r"'([^']+)'", early)
    assert len(packages) == 4 and all(f"'{package}'" in later for package in packages)
    assert "playwright install chromium" in later


def test_no_two_phases_share_a_port():
    used: dict[int, set[int]] = {}
    lane = (REPO / ".github" / "scripts" / "run-studio-ui-lane.sh").read_text(encoding = "utf-8")
    texts = [(1, lane)] + [
        (phase, f"{step.get('run', '')}\n{step.get('env', '')}")
        for phase, step in _phased()
        if not _name(step).startswith("Stop everything")
    ]
    for phase, text in texts:
        for port in re.findall(r"\b(188\d\d)\b", text):
            used.setdefault(int(port), set()).add(phase)
    assert len(used) >= 8, used
    shared = {port: sorted(phases) for port, phases in used.items() if len(phases) > 1}
    assert not shared, f"a server left by one phase would answer another: {shared}"

    final = next(s["run"] for s in _steps() if _name(s).startswith("Stop everything"))
    checked = {int(port) for port in re.findall(r"188\d\d", final)}
    booted = {port for port, phases in used.items() if phases != {6}}
    assert checked == booted, "the update must start with every earlier port free"


def test_each_phase_sets_its_own_model_and_log():
    for phase in (1, 2, 3, 4, 5):
        assert {"GGUF_REPO", "GGUF_FILE", "HF_HOME"} <= set(_exports(phase)), phase
    for phase in (2, 3, 4, 5):
        assert "STUDIO_PORT" in _exports(phase), phase
    logs: dict[str, set[int]] = {}
    for phase, step in _phased():
        for log in re.findall(r"(?:--log|>) (logs/studio[\w-]*\.log)", str(step.get("run", ""))):
            logs.setdefault(log, set()).add(phase)
        if "boot-studio-api-only.sh" in str(step.get("run", "")) and "--log" not in step["run"]:
            logs.setdefault("logs/studio.log", set()).add(phase)
    assert len(logs) == 5 and all(len(phases) == 1 for phases in logs.values()), logs


def test_the_studio_home_is_put_back_where_a_phase_had_a_machine_of_its_own():
    names = [_name(step) for step in _steps()]
    saved = names.index("List what the installer left in the Studio home")
    assert names.index("Launch Unsloth via the shortcut and assert health") > saved
    for phase in (2, 3):
        runs = [str(s.get("run", "")) for number, s in _phased() if number == phase]
        restore = next(i for i, r in enumerate(runs) if "studio-home-as-installed.sh restore" in r)
        assert restore < next(i for i, r in enumerate(runs) if "boot-studio-api-only.sh" in r)


def test_the_update_waits_only_for_a_stopped_studio():
    first = next(s for _, s in _phased() if s.get("id") == "update_first")
    assert set(re.findall(r"steps\.([\w-]+)\.", first["if"])) == {"shim", "install", "stop_all"}


def test_every_background_step_is_collected_before_it_is_used():
    running: set[str] = set()
    collected: set[str] = set()
    for step in _steps():
        for used in re.findall(r"steps\.([\w-]+)\.", str(step.get("if", ""))):
            assert used not in running, f"{_name(step)!r} reads {used!r} while it still runs"
        if step.get("background"):
            running.add(step["id"])
        for done in step.get("wait") or []:
            running.remove(done)
            collected.add(done)
        if step.get("id") == "install":
            assert not {r for r in running if r.startswith("ps")}, "the install skews their timings"
    assert not running and len(collected) >= 7


@pytest.mark.skipif(os.name != "posix" or not shutil.which("bash"), reason = "needs bash")
def test_the_home_script_removes_only_what_came_after_the_install(tmp_path):
    home, work = tmp_path / "home", tmp_path / "work"
    installed = home / ".unsloth" / "studio"
    work.mkdir()
    (installed / "unsloth_studio" / "python").mkdir(parents = True)
    (installed / "cache" / "wheels").mkdir(parents = True)

    def run(mode):
        return subprocess.run(
            ["bash", str(HOME_SCRIPT), mode],
            cwd = work,
            env = {**os.environ, "HOME": str(home)},
            capture_output = True,
            text = True,
        )

    assert run("restore").returncode == 1, "without a list it must not guess"
    assert run("save").returncode == 0
    new_files = ("studio/auth/auth.db", "studio/studio db", "studio/cache/hub/a.json", "note")
    for new in (*new_files, "studio/unsloth_studio/python/x.pyc"):
        path = home / ".unsloth" / new
        path.parent.mkdir(exist_ok = True)
        path.write_text("x")
    done = run("restore")
    assert done.returncode == 0, done.stderr
    left = sorted(p.relative_to(home).as_posix() for p in home.rglob("*"))
    assert left == [
        ".unsloth",
        ".unsloth/studio",
        ".unsloth/studio/cache",
        ".unsloth/studio/cache/wheels",
        ".unsloth/studio/unsloth_studio",
        ".unsloth/studio/unsloth_studio/python",
        ".unsloth/studio/unsloth_studio/python/x.pyc",
    ]
