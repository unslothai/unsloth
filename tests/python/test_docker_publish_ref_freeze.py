# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-Present the Unsloth team. See /studio/LICENSE.AGPL-3.0

"""A failed git ls-remote is lost in a pipe under bash -e, publishing an unfrozen ref=main."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml


def _shared_setup_1(bin_dir, manifest_digest_step, tmp_path):
    out = tmp_path / "github_output"
    out.write_text("", encoding = "utf-8")
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}" + env["PATH"]
    env["GITHUB_OUTPUT"] = str(out)
    env["DOCKER_METADATA_OUTPUT_JSON"] = (
        '{"tags":["' + IMAGE + ':core","' + IMAGE + ':core-build-123"]}'
    )
    path = tmp_path / "digest_step.sh"
    path.write_text(_expand(manifest_digest_step), encoding = "utf-8")
    res = subprocess.run(
        ["bash", "-e", str(path)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 60,
        cwd = str(_digests_dir(tmp_path)),
    )
    return out, res


REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "docker-publish.yml"
ROCM_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "docker-publish-rocm.yml"

RESOLVER_STEPS = ("unsloth_ref", "zoo_ref", "notebooks")

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None,
    reason = "needs bash",
)


def _resolver_steps(workflow: Path) -> dict:
    assert workflow.is_file(), f"missing {workflow}"
    doc = yaml.safe_load(workflow.read_text(encoding = "utf-8"))
    found = {}
    for step in doc["jobs"]["prepare"]["steps"]:
        if step.get("id") in RESOLVER_STEPS:
            found[step["id"]] = step["run"]
    missing = set(RESOLVER_STEPS) - set(found)
    assert not missing, f"resolver steps missing from {workflow.name}'s prepare job: {missing}"
    return found


@pytest.fixture(scope = "module")
def steps() -> dict:
    return _resolver_steps(WORKFLOW)


@pytest.fixture(scope = "module", params = [WORKFLOW, ROCM_WORKFLOW], ids = ["cuda", "rocm"])
def any_steps(request) -> dict:
    return _resolver_steps(request.param)


def test_the_workflow_never_pins_a_shell_so_bash_e_has_no_pipefail(steps: dict):
    # Without `shell: bash` there is no pipefail; these guards are the only protection.
    doc = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))
    assert "shell" not in doc.get("defaults", {}).get("run", {}), (
        "this test models the default `bash -e` shell; update it if a default "
        "shell with pipefail is introduced"
    )


@pytest.mark.parametrize("step_id", RESOLVER_STEPS)
def test_an_unreachable_remote_fails_the_step(steps: dict, step_id: str, tmp_path: Path):
    script = _expand(steps[step_id])
    res = _run_with_failing_ls_remote(script, tmp_path)
    assert res.returncode != 0, (
        "a transport failure must fail the prepare job, not fall through to the "
        f"mutable ref:\nstdout={res.stdout}\nstderr={res.stderr}"
    )


@pytest.mark.parametrize("step_id", RESOLVER_STEPS)
def test_an_unreachable_remote_never_emits_a_mutable_ref(steps: dict, step_id: str, tmp_path: Path):
    script = _expand(steps[step_id])
    res = _run_with_failing_ls_remote(script, tmp_path)
    emitted = (
        (tmp_path / "github_output").read_text(encoding = "utf-8")
        if (tmp_path / "github_output").exists()
        else ""
    )
    for line in emitted.splitlines():
        key, _, value = line.partition("=")
        assert re.fullmatch(r"[0-9a-f]{40}", value), (
            f"{step_id} published {key}={value!r}, which the three builds each "
            "resolve again, so they can bake different revisions"
        )
    assert res.returncode != 0


# `bash -e` lacks pipefail, and `tag=latest` is re-resolved by consumers, so it is no pin.


@pytest.fixture(scope = "module")
def llama_step() -> str:
    doc = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))
    for step in doc["jobs"]["prepare"]["steps"]:
        if step.get("id") == "llama":
            return step["run"]
    raise AssertionError("the llama tag resolver step is missing from the prepare job")


def test_an_unresolvable_llama_release_fails_the_step(llama_step: str, tmp_path: Path):
    res = _run_llama_step(llama_step, tmp_path, curl_exit = 6)
    assert res.returncode != 0, (
        "a failed /releases/latest lookup must fail the prepare job:\n"
        f"stdout={res.stdout}\nstderr={res.stderr}"
    )


def test_an_unresolvable_llama_release_never_emits_a_mutable_tag(llama_step: str, tmp_path: Path):
    res = _run_llama_step(llama_step, tmp_path, curl_exit = 6)
    emitted = (tmp_path / "github_output").read_text(encoding = "utf-8")
    assert "latest" not in emitted, (
        f"the step published {emitted.strip()!r}; every consumer resolves that "
        "mutable tag again, so the two arch legs and Studio can bake different "
        "llama.cpp versions under one manifest"
    )
    assert res.returncode != 0


def test_a_resolved_llama_release_is_forwarded_verbatim(llama_step: str, tmp_path: Path):
    res = _run_llama_step(llama_step, tmp_path, curl_exit = 0)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert (tmp_path / "github_output").read_text(encoding = "utf-8").strip() == (
        "tag=b10107-mix-1911198"
    )


def _run_llama_step(script: str, tmp_path: Path, *, curl_exit: int):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents = True, exist_ok = True)
    stub = bin_dir / "curl"
    if curl_exit:
        stub.write_text(
            "#!/usr/bin/env bash\n"
            'echo "curl: (6) Could not resolve host: github.com" >&2\n'
            f"exit {curl_exit}\n",
            encoding = "utf-8",
        )
    else:
        stub.write_text(
            "#!/usr/bin/env bash\n"
            "printf '%s' "
            "'https://github.com/unslothai/llama.cpp/releases/tag/b10107-mix-1911198'\n",
            encoding = "utf-8",
        )
    stub.chmod(0o755)
    out = tmp_path / "github_output"
    out.write_text("", encoding = "utf-8")
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}" + env["PATH"]
    env["GITHUB_OUTPUT"] = str(out)
    env["INPUT_TAG"] = ""
    path = tmp_path / "llama_step.sh"
    path.write_text(_expand(script), encoding = "utf-8")
    return subprocess.run(
        ["bash", "-e", str(path)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 60,
    )


def _expand(run: str) -> str:
    return re.sub(r"\$\{\{[^}]*\}\}", "", run)


def _run_with_failing_ls_remote(script: str, tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents = True, exist_ok = True)
    stub = bin_dir / "git"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        'if [ "$1" = "ls-remote" ]; then\n'
        '  echo "fatal: unable to access: Could not resolve host" >&2\n'
        "  exit 128\n"
        "fi\n"
        "exit 0\n",
        encoding = "utf-8",
    )
    stub.chmod(0o755)
    out = tmp_path / "github_output"
    out.write_text("", encoding = "utf-8")
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}" + env["PATH"]
    env["GITHUB_OUTPUT"] = str(out)
    for name in ("INPUT_REF", "TAG_REF", "PUSH_SHA"):
        env[name] = ""
    path = tmp_path / "step.sh"
    path.write_text(script, encoding = "utf-8")
    return subprocess.run(
        ["bash", "-e", str(path)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 60,
    )


# git ls-remote exits 2 for no matching refs; other non-zero means unreachable.

ZOO_TAG = "v2026.9.1"
ZOO_MAIN_SHA = "1" * 40
ZOO_TAG_SHA = "2" * 40
ZOO_TAG_OBJECT_SHA = "3" * 40


def _expand_tag_trigger(run: str) -> str:
    run = run.replace("${{ github.event.inputs.unsloth_zoo_ref }}", "")
    run = run.replace("${{ startsWith(github.ref, 'refs/tags/') }}", "true")
    run = run.replace("${{ github.ref_name }}", ZOO_TAG)
    return re.sub(r"\$\{\{[^}]*\}\}", "", run)


def _tag_refs(tag: str, commit: str, tag_object: str | None) -> dict:
    # An annotated tag advertises its own object plus a peeled `^{}` entry for the commit.
    if tag_object is None:
        return {f"refs/tags/{tag}": commit}
    return {f"refs/tags/{tag}": tag_object, f"refs/tags/{tag}^{{}}": commit}


def _write_fake_git(bin_dir: Path, refs: dict, probe_exit: int) -> None:
    # Like real ls-remote, a pattern matches a ref equal to it or ending in "/<pattern>".
    table = bin_dir / "remote_refs.tsv"
    table.write_text("".join(f"{sha}\t{ref}\n" for ref, sha in refs.items()), encoding = "utf-8")
    stub = bin_dir / "git"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        '[ "$1" = "ls-remote" ] || exit 0\n'
        "shift\n"
        "pats=()\n"
        'for a in "$@"; do\n'
        '  case "$a" in\n'
        "    --exit-code)\n"
        + (
            '      echo "fatal: unable to access: Could not resolve host" >&2\n'
            if probe_exit not in (0, 2)
            else ""
        )
        + f"      exit {probe_exit} ;;\n"
        "    -*|*://*) ;;\n"
        '    *) pats+=("$a") ;;\n'
        "  esac\n"
        "done\n"
        "while IFS=$'\\t' read -r sha ref; do\n"
        '  for p in "${pats[@]}"; do\n'
        '    if [ "$ref" = "$p" ] || [[ "$ref" == */"$p" ]]; then\n'
        '      printf "%s\\t%s\\n" "$sha" "$ref"\n'
        "      break\n"
        "    fi\n"
        "  done\n"
        f'done < "{table}"\n'
        "exit 0\n",
        encoding = "utf-8",
    )
    stub.chmod(0o755)


def _run_resolver(
    script: str,
    tmp_path: Path,
    refs: dict,
    *,
    env = None,
    probe_exit: int = 2,
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents = True, exist_ok = True)
    _write_fake_git(bin_dir, refs, probe_exit)
    out = tmp_path / "github_output"
    out.write_text("", encoding = "utf-8")
    full_env = dict(os.environ)
    full_env["PATH"] = f"{bin_dir}{os.pathsep}" + full_env["PATH"]
    full_env["GITHUB_OUTPUT"] = str(out)
    for name in ("INPUT_REF", "TAG_REF", "PUSH_SHA", "IS_TAG", "TAG_NAME"):
        full_env[name] = ""
    full_env.update(env or {})
    path = tmp_path / "resolver_step.sh"
    path.write_text(script, encoding = "utf-8")
    res = subprocess.run(
        ["bash", "-e", str(path)],
        capture_output = True,
        text = True,
        env = full_env,
        timeout = 60,
    )
    return res, out.read_text(encoding = "utf-8")


def _run_zoo_step(
    script: str,
    tmp_path: Path,
    *,
    probe_exit: int,
    annotated: bool = False,
):
    refs = {"refs/heads/main": ZOO_MAIN_SHA}
    refs.update(_tag_refs(ZOO_TAG, ZOO_TAG_SHA, ZOO_TAG_OBJECT_SHA if annotated else None))
    # docker-publish.yml inlines the expressions; docker-publish-rocm.yml reads them from env.
    return _run_resolver(
        _expand_tag_trigger(script),
        tmp_path,
        refs,
        env = {"IS_TAG": "true", "TAG_NAME": ZOO_TAG},
        probe_exit = probe_exit,
    )


def test_an_unreachable_zoo_probe_fails_instead_of_taking_main(steps: dict, tmp_path: Path):
    res, emitted = _run_zoo_step(steps["zoo_ref"], tmp_path, probe_exit = 128)
    assert res.returncode != 0, (
        "a transport failure in the tag probe must fail the prepare job; taking "
        "'main' pairs the requested unsloth tag with an unrelated zoo revision:\n"
        f"stdout={res.stdout}\nstderr={res.stderr}"
    )
    assert f"ref={ZOO_MAIN_SHA}" not in emitted, emitted


def test_a_missing_zoo_tag_still_falls_back_to_main(steps: dict, tmp_path: Path):
    res, emitted = _run_zoo_step(steps["zoo_ref"], tmp_path, probe_exit = 2)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert emitted.strip() == f"ref={ZOO_MAIN_SHA}", emitted


def test_a_present_zoo_tag_is_mirrored(steps: dict, tmp_path: Path):
    res, emitted = _run_zoo_step(steps["zoo_ref"], tmp_path, probe_exit = 0)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert emitted.strip() == f"ref={ZOO_TAG_SHA}", emitted


# uv refuses an annotated tag object's sha as a commit, which stopped images shipping.

RELEASE_TAG = "v0.1.911-beta"
RELEASE_COMMIT = "4" * 40
RELEASE_TAG_OBJECT = "5" * 40
OTHER_MAIN_SHA = "6" * 40

_TAG_OBJECT_MSG = (
    "froze the annotated tag's own object sha, which is not a commit: "
    "`uv pip install pkg @ git+...@<that sha>` fails and the release never publishes"
)


def _release_refs(annotated: bool) -> dict:
    refs = {"refs/heads/main": OTHER_MAIN_SHA}
    refs.update(_tag_refs(RELEASE_TAG, RELEASE_COMMIT, RELEASE_TAG_OBJECT if annotated else None))
    return refs


@pytest.mark.parametrize("annotated", [True, False], ids = ["annotated", "lightweight"])
def test_a_pushed_release_tag_freezes_unsloth_to_its_commit(
    any_steps: dict, annotated: bool, tmp_path: Path
):
    res, emitted = _run_resolver(
        _expand(any_steps["unsloth_ref"]),
        tmp_path,
        _release_refs(annotated),
        env = {"TAG_REF": RELEASE_TAG},
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert emitted.strip() == f"ref={RELEASE_COMMIT}", f"{emitted.strip()!r}: {_TAG_OBJECT_MSG}"


def test_an_annotated_zoo_tag_is_frozen_to_its_commit(any_steps: dict, tmp_path: Path):
    res, emitted = _run_zoo_step(any_steps["zoo_ref"], tmp_path, probe_exit = 0, annotated = True)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert emitted.strip() == f"ref={ZOO_TAG_SHA}", f"{emitted.strip()!r}: {_TAG_OBJECT_MSG}"


def test_an_annotated_notebooks_ref_is_frozen_to_its_commit(any_steps: dict, tmp_path: Path):
    res, emitted = _run_resolver(
        _expand(any_steps["notebooks"]),
        tmp_path,
        _release_refs(annotated = True),
        env = {"INPUT_REF": RELEASE_TAG},
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert emitted.strip() == f"commit={RELEASE_COMMIT}", f"{emitted.strip()!r}: {_TAG_OBJECT_MSG}"


@pytest.mark.parametrize("step_id", ["unsloth_ref", "notebooks"])
def test_a_branch_still_freezes_to_its_head(any_steps: dict, step_id: str, tmp_path: Path):
    res, emitted = _run_resolver(
        _expand(any_steps[step_id]),
        tmp_path,
        _release_refs(annotated = True),
        env = {"INPUT_REF": "main"},
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert emitted.strip().endswith(f"={OTHER_MAIN_SHA}"), emitted


# ls-remote matches by suffix: tag v0.1.944-beta also listed refs/heads/release/v0.1.944-beta, first.

STEP_URLS = {
    "unsloth_ref": "https://github.com/unslothai/unsloth",
    "zoo_ref": "https://github.com/unslothai/unsloth-zoo",
    "notebooks": "https://github.com/unslothai/notebooks",
}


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
    for name in ("release/vX", "release/vY", "fix/main", "both", "main"):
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


def _run_against(script: str, step_id: str, repo: Path, ref: str, tmp_path: Path):
    out = tmp_path / "github_output"
    out.write_text("", encoding = "utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        GITHUB_OUTPUT = str(out),
        INPUT_REF = ref,
        INPUT_ZOO_REF = ref,
        TAG_REF = "",
        PUSH_SHA = "",
        IS_TAG = "false",
        TAG_NAME = "",
        GIT_CONFIG_NOSYSTEM = "1",
        GIT_CONFIG_GLOBAL = os.devnull,
        GIT_CONFIG_COUNT = "1",
        GIT_CONFIG_KEY_0 = f"url.{repo.as_uri()}.insteadOf",
        GIT_CONFIG_VALUE_0 = STEP_URLS[step_id],
    )
    path = tmp_path / "step.sh"
    path.write_text(_expand(script), encoding = "utf-8")
    res = subprocess.run(
        ["bash", "-e", str(path)], capture_output = True, text = True, env = env, timeout = 60
    )
    return res, out.read_text(encoding = "utf-8").strip()


@pytest.mark.parametrize("step_id", RESOLVER_STEPS)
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
def test_only_the_exact_name_is_frozen(
    any_steps: dict, remote, step_id: str, ref: str, want: str, tmp_path: Path
):
    repo, sha = remote
    res, emitted = _run_against(any_steps[step_id], step_id, repo, ref, tmp_path)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    got = emitted.partition("=")[2]
    names = {v: k for k, v in sha.items()}
    assert got == sha[want], f"{ref!r} froze to {names.get(got, got)!r}, not {want!r}"


@pytest.mark.parametrize("step_id", RESOLVER_STEPS)
@pytest.mark.parametrize("ref", ["X", "vZ", "release"])
def test_an_unknown_name_fails_the_step(
    any_steps: dict, remote, step_id: str, ref: str, tmp_path: Path
):
    res, emitted = _run_against(any_steps[step_id], step_id, remote[0], ref, tmp_path)
    assert res.returncode != 0 and emitted == "", f"emitted {emitted!r}\n{res.stdout}{res.stderr}"
    assert f"no tag or branch named '{ref}'" in res.stdout


# `.tags[0]` on main is the mutable `:core`, which another run can retag.

OTHER_RUN_DIGEST = "sha256:" + "a" * 64
THIS_RUN_DIGEST = "sha256:" + "b" * 64
IMAGE = "docker.io/unsloth/unsloth"

ARCH_DIGESTS = ("a" * 64, "c" * 64)


def _digests_dir(tmp_path: Path, digests = ARCH_DIGESTS) -> Path:
    d = tmp_path / "digests"
    d.mkdir(parents = True, exist_ok = True)
    for h in digests:
        (d / h).write_text("", encoding = "utf-8")
    return d


def _docker_stub(bin_dir: Path, body: str) -> None:
    bin_dir.mkdir(parents = True, exist_ok = True)
    stub = bin_dir / "docker"
    stub.write_text("#!/usr/bin/env bash\n" + body, encoding = "utf-8")
    stub.chmod(0o755)


def _raw_index(children = ARCH_DIGESTS) -> str:
    inner = ",".join('{\\"digest\\":\\"sha256:%s\\"}' % h for h in children)
    return '{\\"manifests\\":[' + inner + "]}"


# With provenance/SBOM the merged index lists each arch index's children, not its digest.
PER_ARCH_CHILDREN = {
    ARCH_DIGESTS[0]: ("a1" * 32, "a2" * 32),
    ARCH_DIGESTS[1]: ("c1" * 32, "c2" * 32),
}
FLATTENED = tuple(h for pair in PER_ARCH_CHILDREN.values() for h in pair)


def _raw_case(merged_children) -> str:
    arms = "".join(
        f'    *@sha256:{h}) printf "{_raw_index(kids)}" ;;\n'
        for h, kids in PER_ARCH_CHILDREN.items()
    )
    return (
        '  --raw) case "$5" in\n'
        + arms
        + f'    *) printf "{_raw_index(merged_children)}" ;;\n'
        + "  esac ;;\n"
    )


@pytest.fixture(scope = "module")
def manifest_digest_step() -> str:
    doc = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))
    for step in doc["jobs"]["merge"]["steps"]:
        if step.get("id") == "manifest_digest":
            return step["run"]
    raise AssertionError("the manifest digest export step is missing from the merge job")


@pytest.mark.skipif(shutil.which("jq") is None, reason = "needs jq")
def test_the_exported_digest_comes_from_this_runs_tag(manifest_digest_step: str, tmp_path: Path):
    bin_dir = tmp_path / "bin"
    _docker_stub(
        bin_dir,
        'case "$4" in\n'
        f'  --raw) printf "{_raw_index()}" ;;\n'
        f"  *core-build-*) printf '\"{THIS_RUN_DIGEST}\"' ;;\n"
        f"  *) printf '\"{OTHER_RUN_DIGEST}\"' ;;\n"
        "esac\n",
    )
    out, res = _shared_setup_1(bin_dir, manifest_digest_step, tmp_path)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert out.read_text(encoding = "utf-8").strip() == f"digest={THIS_RUN_DIGEST}", (
        "the step read the digest through the mutable :core tag, so an overlapping "
        "main run can hand build-studio another commit's base image"
    )


@pytest.mark.skipif(shutil.which("jq") is None, reason = "needs jq")
def test_the_digest_export_still_works_without_a_handle_tag(
    manifest_digest_step: str, tmp_path: Path
):
    bin_dir = tmp_path / "bin"
    _docker_stub(
        bin_dir,
        'case "$4" in\n'
        f'  --raw) printf "{_raw_index()}" ;;\n'
        f"  *) printf '\"{THIS_RUN_DIGEST}\"' ;;\n"
        "esac\n",
    )
    out = tmp_path / "github_output"
    out.write_text("", encoding = "utf-8")
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}" + env["PATH"]
    env["GITHUB_OUTPUT"] = str(out)
    env["DOCKER_METADATA_OUTPUT_JSON"] = '{"tags":["' + IMAGE + ':core-v2026.9.1"]}'
    path = tmp_path / "digest_step.sh"
    path.write_text(_expand(manifest_digest_step), encoding = "utf-8")
    res = subprocess.run(
        ["bash", "-e", str(path)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 60,
        cwd = str(_digests_dir(tmp_path)),
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert out.read_text(encoding = "utf-8").strip() == f"digest={THIS_RUN_DIGEST}"


@pytest.mark.skipif(shutil.which("jq") is None, reason = "needs jq")
def test_the_digest_export_refuses_another_runs_manifest(manifest_digest_step: str, tmp_path: Path):
    bin_dir = tmp_path / "bin"
    _docker_stub(
        bin_dir,
        'case "$4" in\n'
        + _raw_case(("d" * 64, "e" * 64))
        + f"  *) printf '\"{THIS_RUN_DIGEST}\"' ;;\n"
        "esac\n",
    )
    out, res = _shared_setup_1(bin_dir, manifest_digest_step, tmp_path)
    assert res.returncode != 0, (
        "the step accepted a manifest that does not contain this run's arches, so an "
        "overlapping ref at the same commit silently becomes the published base:\n"
        + res.stdout
        + res.stderr
    )
    assert "digest=" not in out.read_text(
        encoding = "utf-8"
    ), "a digest was exported despite the mismatch"


@pytest.mark.skipif(shutil.which("jq") is None, reason = "needs jq")
def test_the_digest_export_accepts_the_flattened_per_arch_indexes(
    manifest_digest_step: str, tmp_path: Path
):
    bin_dir = tmp_path / "bin"
    _docker_stub(
        bin_dir,
        'case "$4" in\n' + _raw_case(FLATTENED) + f"  *) printf '\"{THIS_RUN_DIGEST}\"' ;;\n"
        "esac\n",
    )
    out, res = _shared_setup_1(bin_dir, manifest_digest_step, tmp_path)
    assert res.returncode == 0, (
        "the step rejected a merged index that holds every child of this run's "
        "per-arch indexes, i.e. the manifest buildx actually produces:\n" + res.stdout + res.stderr
    )
    assert f"digest={THIS_RUN_DIGEST}" in out.read_text(encoding = "utf-8")
