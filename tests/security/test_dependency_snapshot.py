# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import fnmatch
import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from scripts import dependency_snapshot as ds

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "dependency-snapshot.yml"
SHA = "a" * 40


def _specs(root: Path, file: str) -> set:
    return {spec for site in ds.find_installs(root) if site.file == file for spec in site.specs}


def test_every_install_in_the_code_is_read():
    sites, unknown, unused = ds.apply_review(ds.find_installs(REPO_ROOT), REPO_ROOT)
    assert not unknown, (
        "scripts/dependency_snapshot.py cannot tell which package these lines install, so "
        "Dependabot would not warn about it. Write the package as a literal or a constant, or add "
        "the line to scripts/dependency_snapshot_reviewed.json with what it installs (a package "
        "without a version goes to unpinned_packages):\n" + "\n".join(unknown)
    )
    assert not unused, f"entries of dependency_snapshot_reviewed.json that match nothing: {unused}"
    assert not ds.stale_versions(REPO_ROOT), "a pin moved: update dependency_snapshot_reviewed.json"

    files = {site.file for site in sites}
    for expected in (
        "install.sh",
        "install.ps1",
        "studio/setup.sh",
        "studio/setup.ps1",
        "docker/Dockerfile",
        "studio/install_python_stack.py",
        "studio/backend/utils/transformers_version.py",
        "unsloth/save.py",
    ):
        assert expected in files, f"no install found in {expected}"
    stack = {
        s for site in sites if site.file == "studio/install_python_stack.py" for s in site.specs
    }
    assert {"anyio<4.14.0", "certifi>=2026.10.19", "ziglang>=0.13.0"} <= stack
    assert "boto3>=1.34.0" in {s for site in sites for s in site.specs}


PYTHON_FILE = "studio/backend/utils/s3_runtime.py"
READABLE = [
    (PYTHON_FILE, 'subprocess.run([sys.executable, "-m", "pip", "install", "fake-package==1.2"])'),
    (
        PYTHON_FILE,
        'PIN = "fake-package==1.2"\ndef f(uv):\n    cmd = [uv, "pip", "install"]\n    cmd += ["-U", PIN]',
    ),
    (
        PYTHON_FILE,
        'def g(*a):\n    run(["uv", "pip", "install", *a])\ng("--index-url", url(), "fake-package==1.2")',
    ),
    (PYTHON_FILE, 'os.system("pip install -q fake-package==1.2")'),
    (
        PYTHON_FILE,
        'def j(cmd):\n    run([*cmd, "--no-deps", "fake-package==1.2"])\n'
        'def f():\n    pip = ["pip", "install"]\n    j(cmd = pip)',
    ),
    (
        PYTHON_FILE,
        'def j(cmd):\n    cmd += ["fake-package==1.2"]\n    run(cmd)\nj(["pip", "install", "-U"])',
    ),
    ("install.sh", 'uv pip install --python "$_VENV_PY" "fake-package==1.2"'),
    (
        "install.sh",
        'FAKE_PIN="fake-package==1.2"\nrun_install_cmd "x" uv pip install \\\n    "$FAKE_PIN"',
    ),
    ("studio/setup.sh", 'fast_install --no-deps "fake-package==1.2"'),
    (
        "studio/setup.ps1",
        '$fakePin = "fake-package==1.2"\nFast-Install --no-deps $fakePin | Out-Null',
    ),
    ("docker/Dockerfile", 'RUN ${VENV}/bin/pip install -U \\\n    "fake-package==1.2"'),
]


def _copy_with(tmp_path: Path, file: str, code: str) -> Path:
    target = tmp_path / file
    target.parent.mkdir(parents = True, exist_ok = True)
    shutil.copy(REPO_ROOT / file, target)
    with target.open("a", encoding = "utf-8") as handle:
        handle.write(f"\n{code}\n")
    return tmp_path


@pytest.mark.parametrize("file, code", READABLE)
def test_a_new_install_is_found(tmp_path, file, code):
    assert "fake-package==1.2" in _specs(_copy_with(tmp_path, file, code), file)


@pytest.mark.parametrize(
    "second",
    [
        'run([*pip, "--no-deps", "small==2"])',
        'def j(cmd):\n        run([*cmd, "--no-deps", "small==2"])\n    j(pip)',
    ],
)
def test_no_deps_of_one_use_does_not_hide_the_dependencies_of_another(tmp_path, second):
    code = f'def f():\n    pip = ["pip", "install"]\n    run(pip + ["big==1"])\n    {second}\n'
    (tmp_path / "a.py").write_text(code, encoding = "utf-8")
    (site,) = ds.find_installs(tmp_path)
    assert set(site.specs) == {"big==1", "small==2"} and not site.no_deps
    (tmp_path / "a.py").write_text(code.replace('pip + ["big==1"]', "[]"), encoding = "utf-8")
    (site,) = ds.find_installs(tmp_path)
    assert site.specs == ["small==2"] and site.no_deps


UNREADABLE = [
    (PYTHON_FILE, 'subprocess.run([sys.executable, "-m", "pip", "install", pick_a_package()])'),
    (PYTHON_FILE, 'def h(names):\n    subprocess.run(["pip", "install", *names])'),
    (
        PYTHON_FILE,
        'def k(x):\n    for x in x:\n        subprocess.run(["pip", "install", "-U", x])\nk(k)',
    ),
    (PYTHON_FILE, 'subprocess.run(["pip", "install", specs_for(index_url)])'),
    (
        PYTHON_FILE,
        'def j(old, cmd):\n    run([*cmd, f"fake-package=={old}"])\n'
        'def f():\n    pip = ["pip", "install"]\n    run(pip + ["boto3>=1"])\n    j(version(), pip)',
    ),
    ("install.sh", 'uv pip install "$(pick_a_package)"'),
    ("studio/setup.ps1", "Fast-Install $pickedAtRunTime"),
    ("install.sh", "uv pip install fake-package"),
]


@pytest.mark.parametrize("file, code", UNREADABLE)
def test_an_install_nobody_can_read_is_reported(tmp_path, file, code):
    before = tmp_path / "before"
    after = tmp_path / "after"
    _, known, _ = ds.apply_review(ds.find_installs(_copy_with(before, file, "")), before)
    _, unknown, _ = ds.apply_review(ds.find_installs(_copy_with(after, file, code)), after)
    assert not known
    assert unknown


def test_a_moved_pin_makes_its_review_entry_stale(tmp_path, monkeypatch):
    entry = {"file": "install.sh", "code": "$X", "reason": "", "packages": ["uv==9.9.9"]}
    monkeypatch.setitem(ds.reviewed(), "installs", [entry])
    monkeypatch.setitem(ds.reviewed(), "downloads", [])
    (tmp_path / "install.sh").write_text("UV=9.9.8\n")
    assert ds.stale_versions(tmp_path)
    (tmp_path / "install.sh").write_text("UV=9.9.9\n")
    assert not ds.stale_versions(tmp_path)


def test_messages_and_comments_are_not_installs(tmp_path):
    (tmp_path / "a.sh").write_text('# pip install one==1\necho "run: pip install two==2"\n')
    (tmp_path / "b.py").write_text('raise ImportError("pip install three==3")\n')
    assert ds.find_installs(tmp_path) == []


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("torch[device-gfx1151]==2.11.0+rocm7.14.0", "torch==2.11.0"),
        ("unsloth-zoo>=2026.1.1", None),
        ("diffusers @ git+https://github.com/huggingface/diffusers", None),
        ("triton>=3.8,<3.9", "triton>=3.8,<3.9"),
    ],
)
def test_normalize(spec, expected):
    assert ds.normalize(spec) == expected


def test_every_architecture_a_file_installs_on_is_resolved():
    """Windows on ARM and Intel Macs get older releases, `cryptography` for one."""
    assert set(ds.platforms_of("studio/install_python_stack.py", "boto3")) == set(ds.PLATFORMS)
    assert ds.platforms_of("install.ps1", "uv") == ["windows", "windows-arm"]
    assert ds.platforms_of("docker/Dockerfile", "uv") == ["linux", "linux-arm"]
    assert "macos-intel" in ds.platforms_of("install.sh", "uv")
    assert ds.platforms_of("studio/install_python_stack.py", "mlx-vlm") == ["macos"]


class FakeResolver(ds.Resolver):
    def compile(self, specs, platform, python, no_deps, constraints):
        found = {ds.base_name(s): "1.0" for s in specs}
        return found if no_deps else {**found, "shared-dependency": "2.0"}


def _trees(tmp_path: Path) -> tuple:
    main, pip = tmp_path / "main", tmp_path / "pip"
    for tree in (main, pip):
        (tree / "studio/backend/requirements/engines").mkdir(parents = True)
        (tree / "install.sh").write_text('UV="0.13.5"\nuv pip install "boto3>=1.34.0"\n')
    (pip / "pyproject.toml").write_text(
        '[project]\nname = "unsloth"\ndependencies = ["unsloth_zoo>=1", "numpy"]\n'
        "[project.optional-dependencies]\n"
        'studio = ["fastapi==0.1"]\nbase = ["unsloth[studio]"]\ncu118 = ["old-torch==1.0"]\n'
    )
    (pip / "studio/backend/requirements/studio.txt").write_text("uvicorn==0.5  # note\n")
    (pip / "studio/backend/requirements/engines/vllm.txt").write_text(
        "vllm==0.9 \\\n    --hash=sha256:00\n"
    )
    return main, pip


def test_snapshot_format(tmp_path):
    pytest.importorskip("tomllib")
    main, pip = _trees(tmp_path)
    manifests, unknown = ds.build_manifests(main, pip, FakeResolver())
    data = ds.snapshot(manifests, SHA, "refs/heads/main", "unslothai/unsloth")
    assert not unknown
    assert {"version", "sha", "ref", "job", "detector", "scanned", "manifests"} == set(data)
    assert {"correlator", "id"} <= set(data["job"]) and {"name", "version", "url"} == set(
        data["detector"]
    )
    json.dumps(data)

    by_name = {name: set(m["resolved"]) for name, m in data["manifests"].items()}
    pyproject = by_name["pip branch (PyPI releases): pyproject.toml"]
    assert pyproject == {"numpy@1.0", "fastapi@1.0", "shared-dependency@2.0"}
    assert "uvicorn@1.0" in by_name["pip branch: Studio requirements"]
    assert by_name["pip branch: Studio engine locks"] == {"vllm@0.9"}
    assert "boto3@1.0" in by_name["install.sh (packages this file installs)"]
    for name, item in data["manifests"].items():
        assert item["name"] == name and not item["file"]["source_location"].startswith("/")
        for key, package in item["resolved"].items():
            assert package["package_url"] == f"pkg:pypi/{key}"
            assert package["relationship"] in ("direct", "indirect")


def test_pins_dependabot_already_reads_on_main_are_left_out(tmp_path):
    main, _ = _trees(tmp_path)
    (main / "studio/backend/requirements/studio.txt").write_text(
        "shared-dependency==2.0; python_version >= '3.10'\n"
        "shared-dependency==1.5; python_version < '3.10'\n"
    )
    manifests, _ = ds.build_manifests(main, None, FakeResolver())
    assert (
        "shared-dependency@2.0"
        not in manifests["install.sh (packages this file installs)"]["resolved"]
    )


def test_pip_lists_a_pin_only_while_main_does_not_have_it(tmp_path):
    pytest.importorskip("tomllib")
    main, pip = _trees(tmp_path)
    lock = "studio/backend/requirements/engines/vllm.txt"
    engines = "pip branch: Studio engine locks"
    (main / lock).write_text((pip / lock).read_text(encoding = "utf-8"), encoding = "utf-8")
    same, _ = ds.build_manifests(main, pip, FakeResolver())
    assert same[engines]["resolved"] == {} and same[engines]["metadata"]["packages_read"] == 1
    (main / lock).write_text("vllm==1.0 \\\n    --hash=sha256:00\n")
    behind, _ = ds.build_manifests(main, pip, FakeResolver())
    assert set(behind[engines]["resolved"]) == {"vllm@0.9"}


def _good_snapshot() -> dict:
    limits = ds.reviewed()["minimum"]
    sizes = {f"filler {i}": 0 for i in range(limits["manifests"])} | limits["packages"]
    sizes["filler 0"] = limits["total"]
    rows = {n: {(f"p{i}", "1"): (True, []) for i in range(c)} for n, c in sizes.items()}
    manifests = {
        name: ds.manifest(name, "install.sh", r, {"packages_read": len(r)})
        for name, r in rows.items()
    }
    return ds.snapshot(manifests, SHA, "refs/heads/main", "unslothai/unsloth")


def test_a_hollow_snapshot_is_refused():
    assert ds.refusal(_good_snapshot()) is None
    limits = ds.reviewed()["minimum"]
    assert limits["total"] > 500 and limits["manifests"] > 10
    assert ds.refusal({**_good_snapshot(), "manifests": {}})
    assert ds.refusal({**_good_snapshot(), "sha": ""})
    assert ds.refusal({**_good_snapshot(), "ref": "main"})
    for name in limits["packages"]:
        hollow = _good_snapshot()
        hollow["manifests"][name]["metadata"]["packages_read"] -= 1
        assert name in ds.refusal(hollow)
    small = _good_snapshot()
    small["manifests"]["filler 0"]["metadata"]["packages_read"] = 0
    assert ds.refusal(small)
    nothing = _good_snapshot()
    for item in nothing["manifests"].values():
        item["resolved"] = {}
    assert ds.refusal(nothing) == "no packages"


def test_submit_does_not_send_a_refused_snapshot(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setenv("GITHUB_TOKEN", "not-a-token")
    monkeypatch.setattr(ds, "submit", lambda *args: sent.append(args) or "")
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps({**_good_snapshot(), "manifests": {}}))
    assert ds.main(["submit", str(path)]) == 1 and not sent
    path.write_text(json.dumps(_good_snapshot()))
    assert ds.main(["submit", str(path)]) == 0 and len(sent) == 1


def test_an_unresolved_package_fails_the_build(tmp_path, monkeypatch):
    class Offline(FakeResolver):
        def compile(self, *args):
            raise LookupError("could not connect")

    main, _ = _trees(tmp_path)
    monkeypatch.setattr(ds, "Resolver", Offline)
    command = ["build", "--tree", str(main), "--sha", SHA, "--output", str(tmp_path / "s.json")]
    assert ds.main(command) == 1
    monkeypatch.setattr(ds, "Resolver", FakeResolver)
    assert ds.main(command) == 0


def test_one_platform_that_could_not_be_read_fails_the_build():
    class WindowsOffline(FakeResolver):
        problem = "error: Failed to fetch: `https://pypi.org/simple/boto3/`"

        def compile(self, specs, platform, *args):
            if platform == "windows":
                raise LookupError(self.problem)
            return super().compile(specs, platform, *args)

    resolver = WindowsOffline()
    resolver.resolve(["boto3>=1.34.0"], ["linux", "windows"], False)
    assert len(resolver.failed) == 1 and "windows" in resolver.failed[0]
    resolver = WindowsOffline()
    resolver.problem = "error: No solution found when resolving dependencies"
    assert resolver.resolve(["boto3>=1.34.0"], ["linux", "windows"], False)
    assert not resolver.failed


def test_a_package_without_wheels_is_never_built(monkeypatch):
    calls = []

    def run(command, **_):
        config = Path(command[command.index("--config-file") + 1]).read_text(encoding = "utf-8")
        calls.append((command, config))
        if len(calls) == 1:
            problem = "error: No solution found Because old-one>=4.9,<=4.9.3 has no usable wheels"
            return subprocess.CompletedProcess(command, 1, "", problem)
        return subprocess.CompletedProcess(command, 0, "old-one==4.9.3\nparent==1.0\n", "")

    monkeypatch.setattr(ds.subprocess, "run", run)
    found = ds.Resolver().compile(["parent==1.0"], "linux", "3.13", False, None)
    assert found == {"old-one": "4.9.3", "parent": "1.0"}
    first, second = calls
    assert "--no-binary" not in first[0] and not first[1]
    assert second[0][second[0].index("--no-binary") + 1] == "old-one"
    assert 'name = "old-one"\nrequires-dist = []' in second[1]
    assert all(c[c.index("--only-binary") + 1] == ":all:" for c, _ in calls)


@pytest.mark.parametrize(
    "result, sent", [("SUCCESS", True), ("ACCEPTED", True), ("INVALID", False)]
)
def test_a_snapshot_github_calls_invalid_fails_the_job(monkeypatch, result, sent):
    answer = io.BytesIO(json.dumps({"id": 1, "result": result, "message": "why"}).encode())
    monkeypatch.setattr(ds.urllib.request, "urlopen", lambda *_, **__: answer)
    if sent:
        assert "why" in ds.submit(_good_snapshot(), "unslothai/unsloth", "not-a-token")
    else:
        with pytest.raises(SystemExit, match = "INVALID: why"):
            ds.submit(_good_snapshot(), "unslothai/unsloth", "not-a-token")


def test_the_workflow_is_safe_to_hold_a_write_token():
    document = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))
    triggers = document.get(True) or document.get("on")
    assert set(triggers) == {"push", "schedule", "workflow_dispatch"}
    # Merges on main would replace the waiting run again and again: main has the daily run.
    assert triggers["push"]["branches"] == ["pip"] and triggers["schedule"]
    assert document["permissions"] == {"contents": "read"}
    assert document["concurrency"] == {
        "group": "${{ github.workflow }}",
        "cancel-in-progress": False,
    }
    build, submit = document["jobs"]["build"], document["jobs"]["submit"]
    assert "permissions" not in build and submit["permissions"] == {"contents": "write"}
    assert submit["needs"] == "build"
    runs = [step.get("run", "") for step in build["steps"]]
    assert sum("pip-branch" in run for run in runs) == 1
    assert not any("pip-branch/" in run for run in runs)
    assert "pip-branch" not in json.dumps(submit)
    for step in [*build["steps"], *submit["steps"]]:
        if "actions/checkout" in step.get("uses", ""):
            assert step["with"]["persist-credentials"] is False


def test_installers_start_the_workflow_and_other_code_does_not():
    document = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))
    paths = (document.get(True) or document.get("on"))["push"]["paths"]

    def starts(file: str) -> bool:
        return any(fnmatch.fnmatchcase(file, path) for path in paths)

    installers = {site.file for site in ds.shell_sites(REPO_ROOT)}
    assert "install.sh" in installers
    installers |= {"pyproject.toml", "studio/install_python_stack.py"}
    missing = [f for f in sorted(installers) if not starts(f)]
    assert not missing, f"add these to the paths of dependency-snapshot.yml: {missing}"
    assert not starts("unsloth/save.py") and not starts("studio/backend/main.py")
