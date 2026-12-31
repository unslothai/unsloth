# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import re
from fnmatch import fnmatch
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
DRIVERS = sorted((REPO / "tests" / "studio").glob("playwright_*.py"))

NOT_IN_CI = {
    # Needs the Tauri desktop shell, which no Linux runner here builds.
    "playwright_tauri_python_tool_images.py",
    # Needs huggingface_hub dataset/model resolution; UI workflows boot API-only.
    "playwright_train_pickers.py",
    "playwright_thread_weight.py",
    "playwright_collapse_layout.py",
    # WebKit is not installed in Frontend CI; thread-fast-copy.test.ts covers gate branches.
    "playwright_thread_fast_copy.py",
}


def _uncommented(text: str) -> str:
    return "\n".join(re.sub(r"(?:^|(?<=\s))#.*", "", line) for line in text.splitlines())


def _invoked(name: str, text: str) -> bool:
    pattern = (
        rf"(?:^|[\s;&|(])(?:python3?|node|bash|sh)\s+(?:-\S+\s+)*[^\s;&|<>'\"]*{re.escape(name)}\b"
    )
    return re.search(pattern, _uncommented(text), re.M) is not None


def _executable_text(path: Path) -> str:
    """Trigger paths name files without running them."""
    document = yaml.safe_load(path.read_text(encoding = "utf-8"))
    if not isinstance(document, dict):
        return ""
    parts: list[str] = []
    for job in (document.get("jobs") or {}).values():
        if not isinstance(job, dict):
            continue
        parts.append(str(job.get("uses", "")))
        for step in job.get("steps") or []:
            if isinstance(step, dict):
                parts.append(str(step.get("run", "")))
                parts.append(str(step.get("uses", "")))
                parts.append(str(step.get("with", "")))
    return "\n".join(parts)


def _ci_text() -> str:
    helpers = [
        path
        for directory in ((REPO / ".github" / "scripts"), (REPO / ".github" / "actions"))
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    ]
    parts = [
        _executable_text(path)
        for path in sorted((REPO / ".github" / "workflows").rglob("*"))
        if path.is_file() and path.suffix in (".yml", ".yaml")
    ]
    text = "\n".join(parts)
    remaining = list(helpers)
    added = True
    while added:
        added = False
        for path in list(remaining):
            rel = path.relative_to(REPO).as_posix()
            # A composite action is referenced by its DIRECTORY, never by its action.yml.
            if path.name in ("action.yml", "action.yaml"):
                reached = path.parent.relative_to(REPO).as_posix() in text
            else:
                reached = _invoked(path.name, text) or _invoked(rel, text)
            if reached:
                parts.append(path.read_text(encoding = "utf-8", errors = "replace"))
                remaining.remove(path)
                text = "\n".join(parts)
                added = True
    return text


def test_every_playwright_driver_is_invoked_by_ci():
    text = _ci_text()
    orphans = sorted(
        driver.name
        for driver in DRIVERS
        if driver.name not in NOT_IN_CI and not _invoked(driver.name, text)
    )
    assert not orphans, (
        f"{len(orphans)} Playwright suite(s) under tests/studio are not named by any workflow "
        f"or CI script, so they run nowhere and every job stays green: {orphans}. Add the step, "
        f"or add the file to NOT_IN_CI with the reason."
    )


def test_mcp_argument_driver_launches_the_managed_studio_python():
    document = yaml.safe_load(
        (REPO / ".github" / "workflows" / "studio-ui-smoke.yml").read_text(encoding = "utf-8")
    )
    steps = document["jobs"]["ui-smoke"]["steps"]
    run = next(
        str(step["run"])
        for step in steps
        if step.get("name") == "MCP arguments end to end (Playwright)"
    )
    driver = (REPO / "tests" / "studio" / "playwright_mcp_arguments.py").read_text(encoding = "utf-8")

    assert 'export STUDIO_MCP_PYTHON="$studio_home/unsloth_studio/bin/python"' in run
    assert 'os.environ.get("STUDIO_MCP_PYTHON", sys.executable)' in driver


def test_the_exemptions_are_still_exempt_and_still_exist():
    names = {driver.name for driver in DRIVERS}
    missing = sorted(NOT_IN_CI - names)
    assert not missing, f"NOT_IN_CI names files that no longer exist: {missing}"
    text = _ci_text()
    now_covered = sorted(name for name in NOT_IN_CI if _invoked(name, text))
    assert not now_covered, (
        f"{now_covered} are exempted from CI coverage but CI now names them. Remove them from "
        f"NOT_IN_CI so the check keeps guarding them."
    )


def test_the_ui_smoke_npm_install_enforces_the_script_allowlist():
    document = yaml.safe_load(
        (REPO / ".github" / "workflows" / "studio-ui-smoke.yml").read_text(encoding = "utf-8")
    )
    steps = document["jobs"]["ui-smoke"]["steps"]
    run = next(
        str(step["run"])
        for step in steps
        if step.get("name") == "Drive MTP companion download visibility"
    )
    upgrade = "npm install -g npm@^11"
    version_gate = "11.1[6-9].*|11.[2-9][0-9].*|1[2-9].*"
    install = "npm --prefix studio/frontend ci --strict-allow-scripts"
    assert upgrade in run
    assert version_gate in run
    assert install in run
    assert run.index(upgrade) < run.index(version_gate) < run.index(install)
    installs = [
        line
        for step in steps
        for line in _uncommented(str(step.get("run", ""))).splitlines()
        if re.search(r"\bnpm\b.*\bci\b", line)
    ]
    assert installs and all("--strict-allow-scripts" in line for line in installs), installs


def test_the_linux_job_still_drives_all_three_browser_engines():
    document = yaml.safe_load(
        (REPO / ".github" / "workflows" / "studio-ui-smoke.yml").read_text(encoding = "utf-8")
    )
    job = document["jobs"]["ui-smoke"]
    runs = _uncommented(
        "\n".join(
            str(step.get("run", ""))
            for step in job["steps"]
            if isinstance(step, dict)
            and "run-studio-indicator-browser.sh" in str(step.get("run", ""))
        )
    )
    steps = [s for s in job["steps"] if "run-studio-indicator-browser.sh" in str(s.get("run", ""))]
    assert len(steps) == 1 and steps[0]["background"] is True
    after = job["steps"][job["steps"].index(steps[0]) + 1 :]
    waits = [s for s in after if steps[0]["id"] in (s.get("wait") or ())]
    # GitHub rejects a workflow whose `wait:` step has an `if:`.
    assert len(waits) == 1 and "if" not in waits[0]
    assert "continue-on-error" not in steps[0] and "continue-on-error" not in waits[0]
    assert (
        "run-studio-indicator-browser.sh" in runs
    ), "the ui-smoke job no longer invokes the cross-browser indicator helper at all"
    missing = [
        engine
        for engine in ("chromium", "firefox", "webkit")
        if not re.search(rf"(?<![\w-]){re.escape(engine)}(?![\w-])", runs)
    ]
    assert not missing, (
        f"the ui-smoke job no longer drives {missing}. That is the cross-browser "
        f"coverage this step exists to keep, and the repo-wide check above cannot "
        f"see it go: the Mac and Windows workflows name the same helper."
    )
    disabled = _uncommented(
        "\n".join(
            f"# bash run-studio-indicator-browser.sh 18899 {e}" for e in ("chromium", "webkit")
        )
    )
    assert "chromium" not in disabled and "webkit" not in disabled


def test_no_build_gate_sits_behind_a_browser_smoke():
    document = yaml.safe_load(
        (REPO / ".github" / "workflows" / "studio-frontend-ci.yml").read_text(encoding = "utf-8")
    )
    names = [str(step.get("name", "")) for step in document["jobs"]["build"]["steps"]]
    gates = [
        "Build",
        "Built bundle must not contain Unsloth's unstable_Provider call site",
        "Bundle size budget (75 MB)",
        "Startup bundle budget",
    ]
    missing = [gate for gate in gates if gate not in names]
    assert not missing, f"renamed or deleted build gates: {missing}; update this list"
    first_smoke = min(index for index, name in enumerate(names) if name.startswith("Browser smoke"))
    late = [gate for gate in gates if names.index(gate) > first_smoke]
    assert not late, (
        f"{late} run after {names[first_smoke]!r}, so a red browser smoke skips them and the "
        f"checks that decide whether the app ships never report. Move them above the smokes."
    )


def test_the_scan_reads_the_workflows_it_claims_to():
    assert len(DRIVERS) > 10, f"only found {len(DRIVERS)} drivers; the glob is wrong"
    text = _ci_text()
    assert "run-studio-indicator-browser.sh" in text
    assert "playwright_loaded_models_indicator.py" in text, (
        "the indicator driver is named by a CI script, so a scan that misses it is not "
        "reading .github/scripts"
    )
    assert "actions/install-unsloth-local" in text
    assert "The POSIX `install.sh --local --no-torch` bootstrap" in text, (
        "the composite action's own contents are not in the text, so a driver launched "
        "from inside one would read as an orphan"
    )


def test_every_smoke_report_is_covered_by_the_failure_upload():
    workflow = yaml.safe_load(
        (REPO / ".github" / "workflows" / "studio-frontend-ci.yml").read_text(encoding = "utf-8")
    )
    steps = workflow["jobs"]["build"]["steps"]
    upload = next(s for s in steps if s.get("name") == "Upload browser smoke artifacts")
    patterns = [line.strip() for line in str(upload["with"]["path"]).splitlines() if line.strip()]

    run = " ".join(str(s.get("run", "")) for s in steps)
    smokes = [d for d in DRIVERS if d.name in run]
    assert len(smokes) >= 5, f"expected the browser smokes to be wired up, found {len(smokes)}"

    uncovered = []
    for driver in smokes:
        text = driver.read_text(encoding = "utf-8")
        for out in sorted(set(re.findall(r'"(logs/[^"]+)"', text))):
            stem = out.split("%")[0].split("{")[0]
            if not any(fnmatch(stem, p) or stem.startswith(p.rstrip("*")) for p in patterns):
                uncovered.append(f"{driver.name} -> {out}")
    assert not uncovered, (
        f"these smoke reports are not in the failure upload: {uncovered}; a failing smoke "
        f"would upload every report except its own. Upload patterns: {patterns}"
    )


def test_a_continue_on_error_smoke_can_still_upload_its_report():
    """continue-on-error hides a smoke's failure from failure()."""
    workflow = yaml.safe_load(
        (REPO / ".github" / "workflows" / "studio-frontend-ci.yml").read_text(encoding = "utf-8")
    )
    steps = workflow["jobs"]["build"]["steps"]
    upload = next(s for s in steps if s.get("name") == "Upload browser smoke artifacts")
    condition = str(upload.get("if", ""))

    lenient = [
        s
        for s in steps
        if s.get("continue-on-error") and str(s.get("name", "")).startswith("Browser smoke")
    ]
    assert lenient, "expected at least one continue-on-error browser smoke; did one get renamed?"

    unseen = []
    for step in lenient:
        step_id = step.get("id")
        if not step_id:
            unseen.append(f"{step['name']!r} has no id, so the upload cannot reference it")
        elif f"steps.{step_id}.outcome" not in condition:
            unseen.append(f"{step['name']!r} (id {step_id}) is not in the upload condition")
    assert not unseen, (
        f"{unseen}; a continue-on-error smoke that fails alone leaves conclusion=success, so "
        f"`{condition}` skips the upload and its report is lost."
    )
