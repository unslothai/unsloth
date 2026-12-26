# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import yaml


REPO = Path(__file__).resolve().parents[2]
WORKFLOW = REPO / ".github" / "workflows" / "version-compat-ci.yml"
SUITE_DIRS = ("tests/version_compat", "tests/vllm_compat")

BUNDLE_JOB = "pinned-symbol-matrix"

# Collects the whole folder except its RUN_ELSEWHERE list, so a new suite needs no wiring.
FAKE_RUN_JOB = "grpo-fake-run"

SWEEP_JOB = "daily-fresh-fetch"
# A None in sys.modules makes `import` raise and find_spec return None.
NOT_IN_THE_SWEEP = ("torch", "numpy", "transformers", "trl", "peft", "accelerate", "unsloth_zoo")

# The cron-only `daily-fresh-fetch` job sweeps these: they need real torch or TRL.
CRON_ONLY = {
    "tests/version_compat/test_import_leaves_torch_globals_alone.py",
    "tests/version_compat/test_trl_vllm_generation_lora_patch.py",
}

# The Core job runs these on PRs.
CORE_WORKFLOW = REPO / ".github" / "workflows" / "consolidated-tests-ci.yml"
CORE_JOB = "consolidated"
RUN_BY_CORE = {
    "tests/version_compat/test_sft_assistant_mask_fallback_trainer.py",
    "tests/version_compat/test_sft_end_of_turn_eos_trainer.py",
    "tests/version_compat/test_vllm_generation_sampling_params_all_trainers.py",
}


def _doc() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8")) or {}


def _jobs() -> dict:
    return _doc().get("jobs") or {}


def _runs_on_pull_request(job: dict) -> bool:
    cond = str(job.get("if", ""))
    if not cond:
        return True
    return "pull_request" in cond or not re.search(r"schedule|workflow_dispatch", cond)


def _named_paths(job: dict) -> set[str]:
    named: set[str] = set()
    for step in job.get("steps") or []:
        body = str(step.get("run", ""))
        for m in re.finditer(r"tests/[\w/]+\.py", body):
            named.add(m.group(0))
        for m in re.finditer(r"(tests/(?:version_compat|vllm_compat))/(?:\s|\\|$)", body):
            named.add(m.group(1) + "/")
    return named


def _covers(named: set[str], suite: str) -> bool:
    return suite in named or any(n.endswith("/") and suite.startswith(n) for n in named)


def _all_suites() -> set[str]:
    found = set()
    for d in SUITE_DIRS:
        for p in sorted((REPO / d).glob("test_*.py")):
            found.add(f"{d}/{p.name}")
    return found


def _left_out(job: dict) -> set[str]:
    return set(
        re.findall(
            r"--ignore=(tests/[\w/]+\.py)", str((job.get("env") or {}).get("RUN_ELSEWHERE", ""))
        )
    )


def _suites_run_by(job: dict) -> set[str]:
    named, left_out = _named_paths(job), _left_out(job)
    return {s for s in _all_suites() if s in named or (s not in left_out and _covers(named, s))}


def test_every_suite_still_runs_on_a_pull_request() -> None:
    pr_named: set[str] = set()
    for job in _jobs().values():
        if _runs_on_pull_request(job):
            pr_named |= _suites_run_by(job)

    uncovered = sorted(_all_suites() - CRON_ONLY - RUN_BY_CORE - pr_named)
    assert not uncovered, (
        f"these version-compat suites are not run by any pull_request job: {uncovered}. "
        f"Either a path was dropped from {BUNDLE_JOB}'s pytest line -- which removes a "
        f"compat surface without failing anything -- or a new suite was added and never "
        f"wired up. If a suite genuinely cannot run on a PR, add it to CRON_ONLY with the "
        f"reason."
    )


def _core_job_misses(doc: dict) -> list[str]:
    on = doc.get("on", doc.get(True)) or {}
    job = (doc.get("jobs") or {}).get(CORE_JOB)
    if "pull_request" not in on or job is None or not _runs_on_pull_request(job):
        return sorted(RUN_BY_CORE)
    named: set[str] = set()
    for step in job.get("steps") or []:
        # A step run from another checkout collects that repo's tests/, not ours.
        if step.get("working-directory"):
            continue
        named |= _named_paths({"steps": [step]})
    return sorted(s for s in RUN_BY_CORE if s not in named)


def test_suites_left_to_the_core_job_run_there() -> None:
    assert RUN_BY_CORE.isdisjoint(CRON_ONLY)
    assert RUN_BY_CORE <= _all_suites(), sorted(RUN_BY_CORE - _all_suites())
    doc = yaml.safe_load(CORE_WORKFLOW.read_text(encoding = "utf-8")) or {}
    missed = _core_job_misses(doc)
    assert not missed, (
        f"{CORE_JOB} no longer runs {missed} on a pull request (job gone, not PR-triggered, path dropped, "
        f"or the step moved under another checkout's working-directory). Name it in a PR job or move it to CRON_ONLY."
    )


def test_the_core_job_check_is_not_vacuous() -> None:
    suite = sorted(RUN_BY_CORE)[0]

    def load():
        return yaml.safe_load(CORE_WORKFLOW.read_text(encoding = "utf-8")) or {}

    def naming_steps(doc):
        return [st for st in doc["jobs"][CORE_JOB]["steps"] if suite in str(st.get("run", ""))]

    doc = load()
    assert naming_steps(doc), f"{CORE_JOB} names {suite} in no step"
    for st in naming_steps(doc):
        st["run"] = st["run"].replace(suite, "tests/version_compat/")
    assert suite in _core_job_misses(doc)

    doc = load()
    for st in naming_steps(doc):
        st["working-directory"] = "${{ runner.temp }}/unsloth-zoo"
    assert suite in _core_job_misses(doc)

    doc = load()
    doc["jobs"][CORE_JOB]["if"] = "github.event_name == 'schedule'"
    assert suite in _core_job_misses(doc)


def test_the_bundle_exists_and_names_suites_explicitly() -> None:
    job = _jobs().get(BUNDLE_JOB)
    assert job is not None, f"{BUNDLE_JOB} no longer exists; retarget or delete this file"
    named = _named_paths(job)
    assert named, f"{BUNDLE_JOB} names no test paths at all"
    sweeps = sorted(n for n in named if n.endswith("/"))
    assert not sweeps, (
        f"{BUNDLE_JOB} sweeps {sweeps} rather than naming files. That pulls in the suites "
        f"belonging to the install-bearing jobs, which have no torch here."
    )


def test_the_bundle_does_not_duplicate_the_install_bearing_jobs() -> None:
    bundle = _suites_run_by(_jobs()[BUNDLE_JOB])
    for jid, job in _jobs().items():
        if jid == BUNDLE_JOB or not _runs_on_pull_request(job):
            continue
        overlap = sorted(bundle & _suites_run_by(job))
        assert not overlap, (
            f"{jid} and {BUNDLE_JOB} both run {overlap} on a pull request, so every commit "
            f"pays for it twice"
        )


def test_the_fake_run_job_leaves_out_only_what_runs_elsewhere() -> None:
    job = _jobs()[FAKE_RUN_JOB]
    elsewhere = _suites_run_by(_jobs()[BUNDLE_JOB]) | RUN_BY_CORE | CRON_ONLY
    folder = "tests/version_compat/"
    assert (
        _left_out(job) == {s for s in elsewhere if s.startswith(folder)}
    ), f"RUN_ELSEWHERE of {FAKE_RUN_JOB} must list exactly the suites of {folder} that another job runs"
    runs = [str(s["run"]) for s in job["steps"] if "-m pytest" in str(s.get("run", ""))]
    assert runs
    for run in runs:
        assert re.search(rf"pytest {folder} \$RUN_ELSEWHERE\s", run), run


def test_the_daily_sweep_skips_what_it_cannot_import() -> None:
    sweep = _named_paths(_jobs()[SWEEP_JOB])
    bundle = _named_paths(_jobs()[BUNDLE_JOB])
    suites = sorted(s for s in _all_suites() if _covers(sweep, s) and s not in bundle)
    assert suites, f"{SWEEP_JOB} sweeps none of {SUITE_DIRS}; retarget this test"

    hide = f"import sys\nfor m in {NOT_IN_THE_SWEEP!r}: sys.modules[m] = None\nimport pytest\nsys.exit(pytest.main())"
    proc = subprocess.run(
        [sys.executable, "-c", hide, "-q", "-p", "no:cacheprovider", *suites],
        cwd = REPO,
        env = {**os.environ, "PYTHONPATH": str(REPO)},
        capture_output = True,
        text = True,
        timeout = 600,
    )
    failed = [line for line in proc.stdout.splitlines() if line.startswith(("FAILED", "ERROR"))]
    assert proc.returncode == 0 and not failed, (
        f"{SWEEP_JOB} would go red: these fail without {NOT_IN_THE_SWEEP[0]} rather than skip. Guard them the way "
        f"their neighbours do, `if importlib.util.find_spec('torch') is None: pytest.skip(...)`.\n"
        + ("\n".join(failed[:20]) or proc.stdout[-3000:] + proc.stderr[-3000:])
    )


def test_the_bundle_stays_parallel_and_file_scoped() -> None:
    """-n 8 is throttled upstream; loadfile keeps each file on one worker."""
    steps = _jobs()[BUNDLE_JOB].get("steps") or []
    body = "\n".join(str(s.get("run", "")) for s in steps)
    assert re.search(r"-n\s+4\b", body), (
        "the bundled job lost its `-n 4`, so six jobs' worth of suites now run one after "
        "another on a single runner -- slower than the six jobs it replaced"
    )
    assert "--dist loadfile" in body, (
        "the bundled job lost `--dist loadfile`, so one suite's tests can be split across "
        "workers and interleaved with another's"
    )


def test_the_install_bearing_jobs_were_not_folded_in() -> None:
    """Mutually exclusive TRL pins; one venv cannot hold both."""
    for jid in ("zoo-imports-under-spoof", "grpo-fake-run"):
        assert jid in _jobs(), (
            f"{jid} is gone. It installs a torch + TRL stack that conflicts with its "
            f"sibling's pins, so it cannot have been merged into anything -- check it was "
            f"not folded into {BUNDLE_JOB}, which has no torch at all."
        )


def test_every_test_file_a_job_runs_triggers_the_workflow() -> None:
    from fnmatch import fnmatch

    doc = _doc()
    # PyYAML reads the bare `on:` key as True.
    triggers = doc.get("on", doc.get(True)) or {}
    patterns = (triggers.get("pull_request") or {}).get("paths") or []
    assert patterns, "version-compat-ci.yml lost its pull_request paths filter"
    named = set()
    for job in _jobs().values():
        named |= {p for p in _named_paths(job) if not p.endswith("/") and (REPO / p).is_file()}
    assert named, "no test file found in any run step"
    missing = sorted(p for p in named if not any(fnmatch(p, pattern) for pattern in patterns))
    assert not missing, f"run by version-compat-ci.yml but not in its pull_request paths: {missing}"
