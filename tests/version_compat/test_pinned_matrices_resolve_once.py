# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Every version matrix the pinned-symbol job builds from the network at import is resolved once per run. Each
xdist worker imports the module itself; one worker whose PyPI fetch times out falls back to the hand-kept list,
collects other tests than the rest, and xdist aborts the run ("Different tests were collected between gw0 and
gw2" on the vLLM matrix)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "version-compat-ci.yml"
SUITES = ("tests/version_compat", "tests/vllm_compat")


def _calls(node) -> set[str]:
    """Names called or referenced under `node`: a fetcher handed to a resolver counts as reached."""
    names = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            func = sub.func
            names.add(func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", ""))
        elif isinstance(sub, ast.Name):
            names.add(sub.id)
    return names


def _network_matrices(path: Path) -> list[str]:
    """Module-level names assigned from a call that reaches the network through this module's own functions."""
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    funcs = {n.name: _calls(n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    reaches = {name for name, calls in funcs.items() if calls & {"urlopen", "read_url"}}
    grew = True
    while grew:
        grew = False
        for name, calls in funcs.items():
            if name not in reaches and calls & reaches:
                reaches.add(name)
                grew = True
    return [
        target.id
        for node in tree.body
        if isinstance(node, ast.Assign) and _calls(node.value) & reaches
        for target in node.targets
        if isinstance(target, ast.Name)
    ]


def _modules():
    for suite in SUITES:
        for path in sorted((ROOT / suite).glob("*.py")):
            if _network_matrices(path):
                yield path


def test_the_scan_finds_the_known_matrices():
    found = {p.name for p in _modules()}
    assert {"test_vllm_pinned_symbols.py", "test_transformers_pinned_symbols.py"} <= found, found


def test_every_network_matrix_is_resolved_once_by_the_workflow():
    workflow = WORKFLOW.read_text(encoding = "utf-8")
    step = workflow[workflow.index("- name: Resolve the") :]
    step = step[: step.index("- name:", 2)]
    problems = []
    for path in _modules():
        rel = path.relative_to(ROOT)
        envs = set(re.findall(r'"(PYTEST_\w+_MATRIX_FILE)"', path.read_text(encoding = "utf-8")))
        if not envs:
            problems.append(
                f"{rel}: builds {_network_matrices(path)} from the network without a matrix cache file"
            )
            continue
        module = ".".join(rel.with_suffix("").parts)
        if f"import {module}" not in step:
            problems.append(f"{rel}: the workflow's resolve step does not import {module}")
        for env in envs:
            if f"{env}=" not in step:
                problems.append(f"{rel}: the resolve step does not export {env}")
    assert problems == [], "\n".join(problems)
