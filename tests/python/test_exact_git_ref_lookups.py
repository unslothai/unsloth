# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-Present the Unsloth team. See /studio/LICENSE.AGPL-3.0

"""ls-remote matches by suffix: tag v0.1.944-beta also listed refs/heads/release/v0.1.944-beta, first."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from tests.python.test_docker_update_helpers import (
    STUDIO_UPDATE,
    _calls,
    _run,
    _stub,
    _studio_env,
    _zoo_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
BUILD_SH = REPO_ROOT / "docker" / "build.sh"
URLS = [f"https://github.com/unslothai/{name}" for name in ("unsloth", "unsloth-zoo", "notebooks")]

# (workflow, step id): the steps that turn a name into a commit and stop when there is none.
PUBLISH_STEPS = [
    (workflow, step)
    for workflow in ("docker-publish.yml", "docker-publish-rocm.yml")
    for step in ("unsloth_ref", "zoo_ref", "notebooks")
]
# These leave the commit empty instead; their GPU job reports it and starts nothing.
KAGGLE_STEPS = [
    ("kaggle-t4-notebook-ci.yml", "ref"),
    ("kaggle-t4-studio-gpu-ci.yml", "ref"),
]
# Its remote is the zoo, and a branch goes before a tag of the same name.
CONSOLIDATED = ("consolidated-tests-ci.yml", "resolve")

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("git") is None,
    reason = "needs bash and git",
)


def _git(repo: Path, *args: str) -> str:
    ident = ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    ident += ["-c", "tag.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    res = subprocess.run(
        ["git", *ident, "-C", str(repo), *args], capture_output = True, text = True, check = True
    )
    return res.stdout.strip()


@pytest.fixture(scope = "module")
def remote(tmp_path_factory) -> tuple[Path, dict]:
    """main, vX (lightweight) and vY (annotated), each with a branch that ends in the same name."""
    repo = tmp_path_factory.mktemp("remote")
    _git(repo, "init", "-q", "-b", "main")
    sha = {}
    for name in ("release/vX", "release/vY", "release/vZ", "fix/main", "both", "main"):
        _git(repo, "commit", "-q", "--allow-empty", "-m", name)
        sha[name] = _git(repo, "rev-parse", "HEAD")
        if name != "main":
            _git(repo, "branch", name)
    for name, extra in (("vX", []), ("vY", ["-a", "-m", "vY"]), ("both", [])):
        _git(repo, "commit", "-q", "--allow-empty", "-m", "tag " + name)
        sha["tag " + name] = _git(repo, "rev-parse", "HEAD")
        _git(repo, "tag", *extra, name)
    _git(repo, "reset", "-q", "--soft", sha["main"])
    return repo, sha


def _remote_env(repo: Path) -> dict:
    """Real git, with every github.com URL of ours answered by the local repository."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM = "1", GIT_CONFIG_GLOBAL = os.devnull)
    pairs = [url + suffix for url in URLS for suffix in ("", ".git")]
    env["GIT_CONFIG_COUNT"] = str(len(pairs))
    for i, url in enumerate(pairs):
        env[f"GIT_CONFIG_KEY_{i}"] = f"url.{repo.as_uri()}.insteadOf"
        env[f"GIT_CONFIG_VALUE_{i}"] = url
    return env


def _workflow_step(where: tuple, repo: Path, ref: str, tmp_path: Path):
    workflow, step_id = where
    doc = yaml.safe_load((WORKFLOWS / workflow).read_text(encoding = "utf-8"))
    job = "gate" if where in KAGGLE_STEPS else "prepare"
    job = "resolve-zoo-ref" if where == CONSOLIDATED else job
    script = next(s["run"] for s in doc["jobs"][job]["steps"] if s.get("id") == step_id)
    out = tmp_path / "github_output"
    out.write_text("", encoding = "utf-8")
    env = _remote_env(repo)
    for name in ("INPUT_REF", "INPUT_ZOO_REF", "UNSLOTH_REF", "REF"):
        env[name] = ref
    for name in ("TAG_REF", "PUSH_SHA", "TAG_NAME", "HEAD_SHA"):
        env[name] = ""
    env.update(IS_TAG = "false", GITHUB_OUTPUT = str(out))
    _stub(tmp_path / "bin", "sleep", "exit 0\n")
    env["PATH"] = f"{tmp_path / 'bin'}{os.pathsep}{env['PATH']}"
    path = tmp_path / "step.sh"
    path.write_text(re.sub(r"\$\{\{[^}]*\}\}", "", script), encoding = "utf-8")
    res = subprocess.run(
        ["bash", "-e", str(path)], capture_output = True, text = True, env = env, timeout = 60
    )
    return res, out.read_text(encoding = "utf-8").strip().partition("=")[2]


def _build_sh(name: str, repo: Path, ref: str, tmp_path: Path):
    argv = tmp_path / "argv"
    _stub(tmp_path / "bin", "docker", f'printf "%s\\n" "$@" > "{argv}"\n')
    _stub(tmp_path / "bin", "curl", "exit 1\n")
    env = _remote_env(repo)
    for other in ("UNSLOTH_REF", "UNSLOTH_ZOO_REF", "UNSLOTH_NOTEBOOKS_REF"):
        env[other] = ref if other == name else "main"
    env["PATH"] = f"{tmp_path / 'bin'}{os.pathsep}{env['PATH']}"
    res = subprocess.run(
        ["bash", str(BUILD_SH)], capture_output = True, text = True, env = env, timeout = 60
    )
    passed = argv.read_text(encoding = "utf-8").splitlines() if argv.exists() else []
    return res, next((a.partition("=")[2] for a in passed if a.startswith(name + "=")), "")


def _lookup(where: tuple, *args):
    return _build_sh(where[1], *args) if where[0] == "build.sh" else _workflow_step(where, *args)


BUILD_SH_REFS = [
    ("build.sh", name) for name in ("UNSLOTH_REF", "UNSLOTH_ZOO_REF", "UNSLOTH_NOTEBOOKS_REF")
]


@pytest.mark.parametrize("where", PUBLISH_STEPS + KAGGLE_STEPS + BUILD_SH_REFS, ids = "-".join)
@pytest.mark.parametrize(
    ("ref", "want"),
    [
        ("vX", "tag vX"),
        ("vY", "tag vY"),
        ("both", "tag both"),
        ("main", "main"),
        ("release/vX", "release/vX"),
        ("refs/heads/both", "both"),
        ("refs/tags/vY", "tag vY"),
    ],
)
def test_only_the_exact_name_is_frozen(remote, where: tuple, ref: str, want: str, tmp_path: Path):
    repo, sha = remote
    res, got = _lookup(where, repo, ref, tmp_path)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    names = {v: k for k, v in sha.items()}
    assert got == sha[want], f"{ref!r} froze to {names.get(got, got)!r}, not {want!r}"


@pytest.mark.parametrize("where", PUBLISH_STEPS + BUILD_SH_REFS, ids = "-".join)
@pytest.mark.parametrize("ref", ["X", "vZ", "release"])
def test_an_unknown_name_stops_the_build(remote, where: tuple, ref: str, tmp_path: Path):
    res, got = _lookup(where, remote[0], ref, tmp_path)
    assert res.returncode != 0 and got == "", f"passed on {got!r}\n{res.stdout}{res.stderr}"
    assert f"no tag or branch named '{ref}'" in res.stdout + res.stderr


@pytest.mark.parametrize("where", KAGGLE_STEPS, ids = "-".join)
@pytest.mark.parametrize("ref", ["X", "vZ", "release"])
def test_an_unknown_name_gives_the_kaggle_gate_no_commit(
    remote, where: tuple, ref: str, tmp_path: Path
):
    res, got = _lookup(where, remote[0], ref, tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr
    assert got == "", f"{ref!r} is no tag or branch, yet the gate took {got}"
    assert "(unresolved)" in res.stdout


@pytest.mark.parametrize(
    ("ref", "want"),
    [
        ("vX", "tag vX"),
        ("vY", "tag vY"),
        ("both", "both"),
        ("main", "main"),
        ("refs/tags/vY", "tag vY"),
        ("heads/main", "main"),
        ("vZ", None),
        ("X", None),
    ],
)
def test_the_consolidated_tests_take_only_the_exact_zoo_ref(
    remote, ref: str, want: str | None, tmp_path: Path
):
    repo, sha = remote
    res, got = _lookup(CONSOLIDATED, repo, ref, tmp_path)
    assert (res.returncode == 0) == (want is not None), res.stdout + res.stderr
    assert got == (sha[want] if want else "")


@pytest.mark.parametrize(
    ("ref", "zoo"),
    [
        ("vX", "vX"),
        ("release/vZ", "release/vZ"),
        ("refs/tags/vY", "refs/tags/vY"),
        # Only release/vZ and nothing named vZ: pip would be sent for a name the zoo lacks.
        ("vZ", "main"),
    ],
)
def test_the_studio_update_mirrors_only_a_ref_the_zoo_has(
    remote, ref: str, zoo: str, tmp_path: Path
):
    env = _studio_env(tmp_path)
    stub = tmp_path / "bin" / "git"
    body = stub.read_text(encoding = "utf-8")
    assert "  ls-remote) exit 0 ;;\n" in body
    real = f'  ls-remote) exec "{shutil.which("git")}" "$@" ;;\n'
    stub.write_text(body.replace("  ls-remote) exit 0 ;;\n", real), encoding = "utf-8")
    env = {k: v for k, v in env.items() if not k.startswith("GIT_")}
    env.update({k: v for k, v in _remote_env(remote[0]).items() if k.startswith("GIT_")})
    res = _run(STUDIO_UPDATE, ["--ref", ref, "--no-restart"], env)
    assert res.returncode == 0, res.stderr + res.stdout
    assert _zoo_spec(_calls(env)).endswith(f"@{zoo}#egg=unsloth_zoo"), _calls(env)
