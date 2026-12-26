# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Actions are SHA-pinned: a moved tag would run new code with our secrets."""

import fnmatch
import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
GITHUB = REPO / ".github"

_SHA = re.compile(r"^[0-9a-f]{40}$")

# A SHA-pinned reference to a gone or renamed repo cannot change, so it is out of scope.
DELIBERATELY_UNPINNED = {
    # Each entry needs its reason here; the goal is empty.
}


DELIBERATELY_SPLIT: dict[str, str] = {
    # An entry needs a real reason.
}


def _owner_repo(ref_repo: str) -> str:
    parts = ref_repo.split("/")
    return "/".join(parts[:2]) if len(parts) > 2 else ref_repo


def _sources():
    for path in sorted(GITHUB.rglob("*.y*ml")):
        yield path, path.read_text(encoding = "utf-8", errors = "ignore")


_REPO_PART = re.compile(r"""^[A-Za-z0-9][\w.-]*/[\w.-]+(?:/[\w.\-/]+)?$""")


def _split_ref(value: str):
    r"""Split at the first `@`: repo names cannot contain it, but tags like v@1 can."""
    if "@" not in value:
        return None
    repo, _, rev = value.partition("@")
    if not rev or not rev.strip() or any(c.isspace() for c in rev):
        return None
    if not _REPO_PART.match(repo):
        return None
    return repo, rev


def _uses_values(node):
    """Walks the parsed YAML: enumerating spellings of the `uses` key does not converge."""
    if isinstance(node, dict):
        for key, value in node.items():
            if str(key).strip() == "uses" and isinstance(value, str):
                yield value.strip()
            else:
                yield from _uses_values(value)
    elif isinstance(node, list):
        for item in node:
            yield from _uses_values(item)


def _references():
    for path, text in _sources():
        try:
            doc = yaml.safe_load(text)
        except yaml.YAMLError:
            continue
        for ref in _uses_values(doc):
            if ref.startswith(".") or ref.startswith("docker://"):
                continue
            parts = _split_ref(ref)
            if parts is None:
                continue
            index = text.find(ref)
            lineno = text.count("\n", 0, index) + 1 if index >= 0 else 0
            yield path, lineno, ref, parts[0], parts[1]


def test_the_scan_finds_the_references_it_claims_to():
    refs = list(_references())
    assert len(refs) >= 200, (
        f"only found {len(refs)} third-party `uses:` references; the scan is wrong. This "
        f"tree has hundreds across .github/workflows and .github/actions."
    )
    repos = {repo for _, _, _, repo, _ in refs}
    for expected in ("actions/checkout", "step-security/harden-runner"):
        assert expected in repos, f"{expected} is used here but the scan missed it"


def test_the_sha_predicate_reads_the_revision():
    forty = "3d3c42e5aac5ba805825da76410c181273ba90b1"
    cases = [
        (forty, True),
        (forty.upper(), False),
        (forty[:39], False),
        (forty + "a", False),
        ("v7", False),
        ("v7.0.1", False),
        ("main", False),
        ("master", False),
        ("", False),
    ]
    for rev, expected in cases:
        assert bool(_SHA.match(rev)) is expected, f"_SHA.match({rev!r})"


def test_the_scan_reads_every_spelling_of_a_step_mapping():
    spellings = [
        "steps:\n  - uses: actions/checkout@v4\n",
        'steps:\n  - "uses": actions/checkout@v4\n',
        "steps:\n  - 'uses': actions/checkout@v4\n",
        "steps:\n  - uses : actions/checkout@v4\n",
        "steps:\n  - {uses: actions/checkout@v4}\n",
        "steps: [{uses: actions/checkout@v4}]\n",
        'steps:\n  - uses: "actions/checkout@v4"\n',
        "runs:\n  using: composite\n  steps:\n    - uses: actions/checkout@v4\n",
    ]
    for source in spellings:
        found = list(_uses_values(yaml.safe_load(source)))
        assert found == ["actions/checkout@v4"], f"{source!r} produced {found!r}"

    assert list(_uses_values(yaml.safe_load("steps:\n  - uses: ./.github/actions/x\n"))) == [
        "./.github/actions/x"
    ]
    assert list(_uses_values(yaml.safe_load("steps:\n  - name: uses a cache\n"))) == []


def test_the_reference_predicate_reads_owner_repo_at_ref():
    cases = [
        ("actions/checkout@v4", True),
        ("actions/cache/restore@v4", True),
        ("owner/repo@0123456789abcdef0123456789abcdef01234567", True),
        ("./.github/actions/x", False),
        ("docker://alpine:3", False),
        ("actions/checkout", False),
        ("notapath@v4", False),
        ("", False),
    ]
    for ref, expected in cases:
        assert bool(_split_ref(ref)) is expected, f"_split_ref({ref!r})"


def test_every_third_party_action_is_pinned_to_a_commit_sha():
    offenders = []
    for path, lineno, ref, _repo, rev in _references():
        if _SHA.match(rev):
            continue
        if ref in DELIBERATELY_UNPINNED:
            continue
        offenders.append(f"{path.relative_to(GITHUB).as_posix()}:{lineno}: {ref}")

    assert not offenders, (
        f"these `uses:` references name a mutable tag or branch instead of a commit:\n  "
        + "\n  ".join(sorted(offenders))
        + "\n\nA tag is a pointer the upstream owner can move, so each of these runs "
        "whatever that repository contains on the day CI runs, inside a job holding this "
        "repo's secrets and token permissions. That is the tj-actions/changed-files "
        "compromise, which needed nothing but a moved tag.\n\n"
        "Pin to the 40-character commit the tag currently points at and keep the version "
        "in a trailing comment, which is what the rest of this tree does:\n"
        "  uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1  # v7.0.1\n\n"
        "`gh api repos/<owner>/<repo>/commits/<tag> --jq .sha` resolves it. If a reference "
        "genuinely cannot be pinned, add it to DELIBERATELY_UNPINNED with the reason."
    )


def test_every_exemption_still_exists_and_still_needs_one():
    live = {ref for _, _, ref, _, _ in _references()}
    for ref in DELIBERATELY_UNPINNED:
        assert ref in live, (
            f"{ref} is exempted here but no longer referenced anywhere under .github, so "
            f"the exemption describes nothing. Remove it from DELIBERATELY_UNPINNED."
        )


@pytest.mark.parametrize(
    "repo",
    sorted({_owner_repo(r) for _, _, _, r, _ in _references()}),
)
def test_an_action_is_pinned_to_one_sha_everywhere_it_is_used(repo):
    revs = {rev for _, _, _, r, rev in _references() if _owner_repo(r) == repo and _SHA.match(rev)}
    if len(revs) <= 1:
        return
    if repo in DELIBERATELY_SPLIT:
        return
    sites = sorted(
        f"{p.relative_to(GITHUB).as_posix()}:{ln}: {rev[:12]}"
        for p, ln, _, r, rev in _references()
        if _owner_repo(r) == repo and _SHA.match(rev)
    )
    pytest.fail(
        f"{repo} is pinned to {len(revs)} different commits, so different jobs run "
        f"different versions of it:\n  " + "\n  ".join(sites) + "\n\n"
        f"Settle on one commit, usually the newest reviewed one. If the split really is "
        f"deliberate, add {repo!r} to DELIBERATELY_SPLIT in this file with the reason a "
        f"single commit will not do."
    )


def test_every_split_exemption_still_exists_and_still_needs_one():
    live = {r for _, _, _, r, _ in _references()}
    for repo, reason in DELIBERATELY_SPLIT.items():
        assert reason.strip(), f"{repo} is exempted with no reason written; add one"
        assert repo in live, (
            f"{repo} is exempted from the one-commit rule but is no longer used anywhere "
            f"under .github, so the exemption describes nothing. Remove it."
        )
        revs = {rev for _, _, _, r, rev in _references() if r == repo and _SHA.match(rev)}
        assert len(revs) > 1, (
            f"{repo} is exempted from the one-commit rule but is now pinned to a single "
            f"commit, so the exemption is stale. Remove it from DELIBERATELY_SPLIT."
        )


def test_the_reference_predicate_accepts_valid_git_ref_punctuation():
    for ref in (
        "owner/action@v1+build",
        "owner/action@release~1",
        "owner/action@v1.2.3",
        "owner/action@v@1",
    ):
        parts = _split_ref(ref)
        assert parts is not None, f"{ref} is a valid mutable reference and must be seen"
        assert parts[0] == "owner/action", ref
        assert not _SHA.match(parts[1]), f"{ref} is not a pin"

    for ref in ("./.github/actions/x", "docker://alpine:3", "actions/checkout", ""):
        assert _split_ref(ref) is None, ref


def test_a_sub_action_is_pinned_with_its_repository():
    assert _owner_repo("actions/cache/save") == "actions/cache"
    assert _owner_repo("actions/cache/restore") == "actions/cache"
    assert _owner_repo("actions/cache") == "actions/cache"
    assert _owner_repo("actions/checkout") == "actions/checkout"
    assert _owner_repo("owner/repo/a/b/c") == "owner/repo"
    groups = {_owner_repo(r) for _, _, _, r, _ in _references()}
    assert "actions/cache/save" not in groups


def _version_group(name: str, groups: dict):
    for group_name, group in groups.items():
        if group.get("applies-to", "version-updates") != "version-updates":
            continue
        if any(fnmatch.fnmatchcase(name, p) for p in group.get("exclude-patterns", [])):
            continue
        if any(fnmatch.fnmatchcase(name, p) for p in group.get("patterns", [])):
            return group_name, group
    return None, {}


def _groups_that_split_an_action(names, groups: dict) -> list[str]:
    """Dependabot names sub-paths separately, and split PRs would each fail the one-SHA test."""
    by_repo: dict[str, set[str]] = {}
    for name in names:
        by_repo.setdefault(_owner_repo(name), set()).add(name)
    bad = []
    for repo, subs in sorted(by_repo.items()):
        if len(subs) < 2:
            continue
        placed = {n: _version_group(n, groups) for n in sorted(subs)}
        landed = {group_name for group_name, _ in placed.values()}
        per_name = any(g.get("group-by") == "dependency-name" for _, g in placed.values())
        if len(landed) != 1 or None in landed or per_name:
            bad.append(f"{repo}: {', '.join(f'{n} -> {g[0]}' for n, g in placed.items())}")
    return bad


def _actions_groups() -> dict:
    config = yaml.safe_load((GITHUB / "dependabot.yml").read_text(encoding = "utf-8"))
    for update in config["updates"]:
        if update.get("package-ecosystem") == "github-actions":
            return update.get("groups") or {}
    raise AssertionError("no github-actions entry in .github/dependabot.yml")


def test_the_split_check_reads_groups_in_order():
    names = ["github/codeql-action/init", "github/codeql-action/analyze", "actions/checkout"]
    per_name = {"actions": {"patterns": ["*"], "group-by": "dependency-name"}}
    assert _groups_that_split_an_action(names, per_name) == [
        "github/codeql-action: github/codeql-action/analyze -> actions, "
        "github/codeql-action/init -> actions"
    ]
    grouped = {"codeql": {"patterns": ["github/codeql-action*"]}, **per_name}
    assert _groups_that_split_an_action(names, grouped) == []
    security_only = {
        "codeql": {"patterns": ["github/codeql-action*"], "applies-to": "security-updates"},
        **per_name,
    }
    assert _groups_that_split_an_action(names, security_only)


def test_dependabot_bumps_every_sub_path_action_in_one_pr():
    names = {repo for _, _, _, repo, _ in _references()}
    assert any(len(n.split("/")) > 2 for n in names), "no sub-path action found; the scan broke"
    assert _groups_that_split_an_action(names, _actions_groups()) == []
