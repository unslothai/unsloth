# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO / ".github" / "workflows"

# Kaggle spends an external GPU quota rather than runner minutes.
QUOTA_BOUND = frozenset({"kaggle-t4-notebook-ci.yml", "kaggle-t4-studio-gpu-ci.yml"})

PER_COMMIT_ALLOWED = frozenset()

# Runs must finish in order, and each builds the main and pip tips, so a push may replace a pending nightly.
ONE_SLOT_FOR_EVERY_EVENT = frozenset({"dependency-snapshot.yml"})

# A shared group's PENDING main run is replaced by the next push, so such claims are false.
CLAIMS_PROTECTION = re.compile(
    r"never on main|never cancelled on main|not cancelled on main|never cancels on main"
    r"|unique per commit on main|grouped per commit on main|one group per commit on main",
    re.IGNORECASE,
)


def _documents() -> dict[str, dict]:
    out = {}
    for path in sorted(WORKFLOWS.glob("*.y*ml")):
        try:
            document = yaml.safe_load(path.read_text(encoding = "utf-8"))
        except yaml.YAMLError:
            continue
        if isinstance(document, dict):
            out[path.name] = document
    return out


def _group(document: dict) -> str:
    concurrency = document.get("concurrency")
    if isinstance(concurrency, str):
        return concurrency
    if isinstance(concurrency, dict):
        return str(concurrency.get("group", ""))
    return ""


MAIN = "refs/heads/main"
A_PULL_REQUEST = "refs/pull/9082/merge"

_INTERPOLATION = re.compile(r"\$\{\{(.*?)\}\}", re.S)
_COMPARISON = re.compile(r"(.+?)(==|!=)(.+)")
_TERNARY = re.compile(r"(.+?)&&(.+?)\|\|(.+)")


class Unparsed(Exception):
    """Raised rather than guessed: a guessed answer would silently misreport how a group behaves on main."""


def _term(text: str, context: dict[str, str]) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] == "'":
        return text[1:-1]
    if text in context:
        return context[text]
    raise Unparsed(text)


def _condition(text: str, context: dict[str, str]) -> bool:
    match = _COMPARISON.fullmatch(text.strip())
    if not match:
        return bool(_term(text, context))
    left, right = _term(match.group(1), context), _term(match.group(3), context)
    return left == right if match.group(2) == "==" else left != right


def _evaluate(expression: str, context: dict[str, str]) -> str:
    ternary = _TERNARY.fullmatch(expression.strip())
    if ternary:
        taken = ternary.group(2) if _condition(ternary.group(1), context) else ternary.group(3)
        return _term(taken, context)
    if _COMPARISON.fullmatch(expression.strip()):
        return "true" if _condition(expression, context) else "false"
    return _term(expression, context)


def _render(
    group: str,
    *,
    ref: str,
    sha: str,
    event_name: str = "push",
) -> str:
    context = {
        "github.workflow": "a-workflow",
        "github.ref": ref,
        "github.sha": sha,
        "github.event_name": event_name,
        "github.repository": "unslothai/unsloth",
        "github.ref_name": ref.rsplit("/", 1)[-1],
    }
    return _INTERPOLATION.sub(lambda m: _evaluate(m.group(1), context), group)


def _is_per_commit_on_main(group: str) -> bool:
    """Rendered, not grepped: a substring check passes with the SHA on the wrong branch."""
    return _render(group, ref = MAIN, sha = "a" * 40) != _render(group, ref = MAIN, sha = "b" * 40)


def _runs_on_main_push(document: dict) -> bool:
    triggers = document.get(True) or document.get("on") or {}
    push = triggers.get("push") if isinstance(triggers, dict) else None
    return isinstance(push, dict) and "main" in (push.get("branches") or [])


def _protected() -> dict[str, dict]:
    return {
        name: document
        for name, document in _documents().items()
        if name not in QUOTA_BOUND and _runs_on_main_push(document)
    }


def _cancel_setting(document: dict) -> str:
    concurrency = document.get("concurrency")
    if isinstance(concurrency, dict):
        return str(concurrency.get("cancel-in-progress", False)).lower()
    return "false"


def _cancels_on_main_push(document: dict) -> bool:
    rendered = _render(_cancel_setting(document), ref = MAIN, sha = "a" * 40, event_name = "push")
    return rendered.strip().lower() == "true"


def _coalescing() -> dict[str, dict]:
    return {name: doc for name, doc in _protected().items() if name not in PER_COMMIT_ALLOWED}


def test_every_workflow_that_runs_on_main_coalesces_a_merge_burst():
    offenders = sorted(
        name for name, document in _coalescing().items() if _is_per_commit_on_main(_group(document))
    )
    assert not offenders, (
        f"{offenders} give every main commit its own concurrency group, so each main commit "
        f"runs the whole workflow and nothing is ever superseded. Use "
        f"${{{{ github.workflow }}}}-${{{{ github.ref }}}}-${{{{ github.event_name }}}} with "
        f"cancel-in-progress false on main, or add the file to PER_COMMIT_ALLOWED with a reason."
    )


def test_a_running_main_run_is_never_cancelled():
    offenders = {
        name: _cancel_setting(document)
        for name, document in _protected().items()
        if _cancels_on_main_push(document)
    }
    assert not offenders, (
        f"{offenders} cancel a running main run when the next commit lands, so a merge burst "
        f"can leave main with no finished run at all. Gate it on github.event_name == 'pull_request'."
    )


def test_a_push_never_replaces_a_nightly_or_a_dispatch_on_main():
    offenders = {}
    for name, document in _coalescing().items():
        if name in ONE_SLOT_FOR_EVERY_EVENT:
            continue
        triggers = document.get(True) or document.get("on") or {}
        group = _group(document)
        push = _render(group, ref = MAIN, sha = "a" * 40, event_name = "push")
        for event in ("schedule", "workflow_dispatch", "repository_dispatch"):
            if (
                event in triggers
                and _render(group, ref = MAIN, sha = "a" * 40, event_name = event) == push
            ):
                offenders.setdefault(name, []).append(event)
    assert not offenders, (
        f"{offenders} share the push group on main with another trigger, so a merge burst "
        f"replaces a pending nightly or dispatch. Put ${{{{ github.event_name }}}} in the group."
    )


# GitHub reads `a || b && c` as `a || (b && c)`, so in this repo such an `if` is true for every event.
ALWAYS_HERE = "github.repository == 'unslothai/unsloth' || "


def _reads_the_event(document: dict) -> list[str]:
    found = []
    parts = [{"env": document.get("env")}]
    for job in document["jobs"].values():
        always = str(job.get("if", "")).startswith(ALWAYS_HERE)
        parts.append({key: value for key, value in job.items() if not (key == "if" and always)})
        for step in job["steps"]:
            if "actions/checkout@" in step.get("uses", "") and not step.get("with", {}).get("ref"):
                found.append("a checkout without ref")
    return found + re.findall(
        r"\bgithub\.(?:event(?!\.repository\b)[\w.]*|(?:sha|ref|ref_name|head_ref)\b)"
        r"|\binputs\.\w+|\bGITHUB_(?:EVENT|SHA|REF)\w*",
        yaml.safe_dump(parts, width = 10_000),
    )


def test_a_workflow_with_one_slot_does_the_same_work_for_every_event():
    documents = _documents()
    for name in ONE_SLOT_FOR_EVERY_EVENT:
        assert not _reads_the_event(documents[name]), (
            f"{name} no longer does the same work for every trigger: {_reads_the_event(documents[name])}. "
            f"Take it out of ONE_SLOT_FOR_EVERY_EVENT and put github.event_name in its group."
        )


def test_the_per_commit_allowance_still_names_workflows_that_exist():
    documents = _documents()
    missing = sorted(name for name in PER_COMMIT_ALLOWED if name not in documents)
    assert not missing, f"PER_COMMIT_ALLOWED names workflows that no longer exist: {missing}"


def test_the_scan_actually_found_the_workflows():
    protected = _protected()
    assert len(protected) > 20, f"only found {len(protected)} main workflows; the scan is wrong"
    assert "studio-backend-ci.yml" in protected
    assert len(_coalescing()) > 20, "the coalescing scan found almost nothing; the scan is wrong"


def test_this_guard_runs_on_a_workflow_only_pull_request():
    """Only workflow-trigger-lint.yml, with no paths filter, sees workflow-only PRs, so it must run this."""
    lint = WORKFLOWS / "workflow-trigger-lint.yml"
    text = lint.read_text(encoding = "utf-8")
    assert Path(__file__).name in text, (
        f"{lint.name} no longer runs {Path(__file__).name}. Backend CI does not filter on "
        f".github/workflows/**, so this guard would then be absent from exactly the pull "
        f"requests it exists to check: the ones that edit a workflow and nothing else."
    )
    triggers = yaml.safe_load(text).get(True) or yaml.safe_load(text).get("on") or {}
    pull_request = triggers.get("pull_request")
    assert isinstance(pull_request, dict) or pull_request is None, pull_request
    assert not (pull_request or {}).get("paths"), (
        f"{lint.name} gained a paths filter, so it stopped being the job that sees every "
        f"pull request and this guard is skippable again"
    )


def test_the_quota_bound_exemptions_still_exist():
    documents = _documents()
    missing = sorted(name for name in QUOTA_BOUND if name not in documents)
    assert not missing, f"QUOTA_BOUND names workflows that no longer exist: {missing}"


def test_a_pull_request_still_gets_latest_only():
    offenders = {}
    for name, document in _protected().items():
        group = _group(document)
        first = _render(group, ref = A_PULL_REQUEST, sha = "a" * 40, event_name = "pull_request")
        second = _render(group, ref = A_PULL_REQUEST, sha = "b" * 40, event_name = "pull_request")
        if first != second:
            offenders[name] = group
    assert not offenders, (
        f"{offenders} put two commits on the same pull request in different concurrency "
        f"groups, so pushes stop superseding each other and every abandoned run keeps "
        f"burning a runner. Gate the SHA on github.ref == 'refs/heads/main'."
    )


def test_every_group_expression_is_understood():
    unreadable = {}
    for name, document in _protected().items():
        group = _group(document)
        try:
            _render(group, ref = MAIN, sha = "a" * 40)
        except Unparsed as exc:
            unreadable[name] = f"{group!r} contains {exc}"
    assert not unreadable, (
        f"the concurrency evaluator in this file cannot read {unreadable}, so it cannot say "
        f"whether those workflows survive a merge burst. Extend _term/_evaluate to cover the "
        f"new syntax rather than removing the workflow from the scan."
    )


def test_the_evaluator_reads_which_branch_supplies_the_sha():
    gated = "${{ github.ref }}-${{ github.ref == 'refs/heads/main' && github.sha || '' }}"
    reversed_ = "${{ github.ref }}-${{ github.ref != 'refs/heads/main' && github.sha || '' }}"
    wrong_branch = "${{ github.ref }}-${{ github.ref == 'refs/heads/main' && '' || github.sha }}"
    unconditional = "${{ github.ref }}-${{ github.sha }}"

    assert _is_per_commit_on_main(gated)
    assert not _is_per_commit_on_main(reversed_), "a reversed conditional shares one main group"
    assert not _is_per_commit_on_main(wrong_branch), "the SHA is on the pull request branch"
    assert _is_per_commit_on_main(unconditional)

    def _same_on_a_pull_request(group: str) -> bool:
        return _render(group, ref = A_PULL_REQUEST, sha = "a" * 40) == _render(
            group, ref = A_PULL_REQUEST, sha = "b" * 40
        )

    assert _same_on_a_pull_request(gated)
    assert not _same_on_a_pull_request(unconditional)


def test_no_workflow_claims_a_main_protection_it_does_not_have():
    offenders = []
    for path in sorted(WORKFLOWS.glob("*.y*ml")):
        text = path.read_text(encoding = "utf-8")
        if not CLAIMS_PROTECTION.search(text):
            continue
        try:
            document = yaml.safe_load(text)
        except yaml.YAMLError:
            continue
        if isinstance(document, dict) and not _is_per_commit_on_main(_group(document)):
            offenders.append(path.name)
    assert not offenders, (
        f"{offenders} claim main runs are per commit or never cancelled while sharing one "
        f"concurrency group across main commits, where a newer push replaces the pending run. "
        f"Describe what the group does (see studio-backend-ci.yml)."
    )
