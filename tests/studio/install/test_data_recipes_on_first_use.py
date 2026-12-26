# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Setup leaves the Data Recipes packages out; the backend adds them with --install-data-recipes."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import pytest
from unsloth_pwsh_runner import PWSH, run_pwsh

ROOT = Path(__file__).resolve().parents[3]
STUDIO = ROOT / "studio"
STACK_PATH = STUDIO / "install_python_stack.py"


def _load():
    sys.path.insert(0, str(STUDIO))
    try:
        spec = importlib.util.spec_from_file_location("studio_stack_data_recipes", STACK_PATH)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(STUDIO))
    return module


stack = _load()
manifest = stack.install_manifest


@pytest.mark.parametrize(
    "installed, prefetch, wanted",
    [(None, None, False), ("0.5.4", None, True), (None, "1", True), (None, "0", False)],
)
def test_setup_and_updates_take_only_what_was_used_before(monkeypatch, installed, prefetch, wanted):
    monkeypatch.setattr(stack, "_installed_distribution_version", lambda name: installed)
    monkeypatch.delenv("UNSLOTH_DATA_RECIPES_PREFETCH", raising = False)
    if prefetch is not None:
        monkeypatch.setenv("UNSLOTH_DATA_RECIPES_PREFETCH", prefetch)
    assert stack._data_recipes_wanted() is wanted


def test_the_full_pass_installs_them_only_when_wanted():
    source = STACK_PATH.read_text(encoding = "utf-8")
    body = source[source.index("\ndef install_python_stack() -> int:") :]
    gate = body.index("if _data_recipes_wanted():")
    assert body.count("_data_recipes_steps()") == 1
    assert gate < body.index("_data_recipes_steps()") < body.index('"on-demand")\n\n    # 11b.')
    assert "data-designer" not in body


@pytest.fixture
def first_use(monkeypatch, tmp_path):
    """The steps alone, on a folder that stands for site-packages."""
    site = tmp_path / "site-packages"
    site.mkdir()
    monkeypatch.setattr(stack.sysconfig, "get_path", lambda name: str(site))
    monkeypatch.setattr(manifest, "venv_root", lambda: tmp_path)
    monkeypatch.setattr(manifest, "_metadata_scan_paths", lambda: [str(site)])
    monkeypatch.setattr(stack, "_bootstrap_uv", lambda: True)
    monkeypatch.setattr(stack, "_run_patch_metadata", lambda: None)
    monkeypatch.setattr(stack.time, "sleep", lambda seconds: None)
    monkeypatch.setenv("UV_OVERRIDE", "bundled.txt")
    done = tmp_path / "done"
    monkeypatch.setattr(
        manifest,
        "data_recipes_missing",
        lambda: []
        if done.exists() and not manifest.data_recipes_pending_path().exists()
        else ["x"],
    )

    def package(name, complete = True):
        info = site / f"{name}-1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Name: {name}\nVersion: 1.0\n", encoding = "utf-8")
        (info / "RECORD").write_text(f"{name}.py,,3\n", encoding = "utf-8")
        if complete:
            (site / f"{name}.py").write_text("1\n\n", encoding = "utf-8")
        return info

    return types.SimpleNamespace(
        steps = lambda run: monkeypatch.setattr(stack, "_data_recipes_steps", run),
        package = package,
        done = done,
        pending = tmp_path / ".unsloth-data-recipes-pending",
    )


def test_a_killed_install_is_repaired_by_the_next_one(first_use):
    before = first_use.package("numpy", complete = False)

    def killed():
        first_use.package("faker")
        first_use.package("duckdb", complete = False)
        raise SystemExit(1)

    first_use.steps(killed)
    assert stack._install_data_recipes() == 2
    assert json.loads(first_use.pending.read_text(encoding = "utf-8")) == [before.name]

    def again():
        left = sorted(path.name for path in before.parent.glob("*.dist-info"))
        # uv would skip duckdb if its half-written record were still there; numpy is not ours.
        assert left == ["faker-1.0.dist-info", "numpy-1.0.dist-info"]
        first_use.done.touch()

    first_use.steps(again)
    assert stack._install_data_recipes() == 0
    assert not first_use.pending.exists()


def test_two_installs_at_once_wait_and_do_it_once(first_use, monkeypatch, capsys):
    turns = iter([False, False, True])

    @contextmanager
    def lock():
        free = next(turns)
        if free:
            first_use.done.touch()  # the other one finished
        yield free

    monkeypatch.setattr(manifest, "pass_lock", lock)
    first_use.steps(lambda: pytest.fail("installed twice"))
    assert stack._install_data_recipes() == 0
    assert capsys.readouterr().out.count("UNSLOTH_DATA_RECIPES|waiting|") == 1


def test_what_the_running_studio_has_loaded_is_not_replaced(first_use):
    seen = {}

    def steps():
        bundled, kept = os.environ["UV_OVERRIDE"].split(" ")
        seen.update(bundled = bundled, kept = Path(kept).read_text(encoding = "utf-8"))
        first_use.done.touch()

    first_use.steps(steps)
    assert stack._install_data_recipes() == 0
    assert seen["bundled"] == "bundled.txt"
    assert re.search(r"(?m)^pytest==", seen["kept"])


def test_downloads_are_passed_on_while_uv_runs(capsys):
    script = "print('Resolved 3 packages'); print('Downloading duckdb (20.6MiB)'); print(' Downloaded duckdb')"
    ran = stack._run_with_download_lines(
        [sys.executable, "-c", script], stdout = subprocess.PIPE, stderr = subprocess.STDOUT
    )
    assert ran.returncode == 0 and b"Resolved" in ran.stdout
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("UNSLOTH")]
    assert lines == [
        "UNSLOTH_DATA_RECIPES|downloading|duckdb",
        "UNSLOTH_DATA_RECIPES|downloaded|duckdb",
    ]


def test_missing_is_read_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setattr(manifest, "venv_root", lambda: tmp_path)
    names = manifest.data_recipes_missing()
    present = {name for name in ("duckdb", "sqlfluff") if importlib.util.find_spec(name)}
    assert {"duckdb", "sqlfluff"} - present <= set(names) and not present & set(names)
    assert set(manifest.DATA_RECIPES_PLUGINS) == {path.name for path in stack._DATA_RECIPES_PLUGINS}
    manifest.data_recipes_pending_path().touch()
    assert manifest.data_recipes_missing() == [manifest.DATA_RECIPES_PENDING]


def test_windows_on_arm_does_not_wait_for_what_its_installer_leaves_out(monkeypatch, tmp_path):
    """Else Data Recipes would install again on every use, and never open."""
    monkeypatch.setattr(manifest, "venv_root", lambda: tmp_path)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: None)
    everywhere = set(manifest.data_recipes_missing())
    monkeypatch.setattr("sysconfig.get_platform", lambda: "win-arm64")
    left_out = everywhere - set(manifest.data_recipes_missing())
    assert left_out == everywhere & stack.WINDOWS_ARM64_SKIP_PACKAGES == {"tiktoken"}


def test_new_installations_keep_the_fsspec_that_data_recipes_accepts():
    single_env = STUDIO / "backend" / "requirements" / "single-env"
    wanted = re.search(
        r"(?m)^fsspec(<\d+)", (single_env / "data-designer-deps.txt").read_text(encoding = "utf-8")
    )[1]
    assert f"\nfsspec{wanted}\n" in (single_env / "constraints.txt").read_text(encoding = "utf-8")


@pytest.mark.parametrize("name", ["Dockerfile.studio", "Dockerfile.studio-rocm"])
def test_the_docker_images_build_them_in(name):
    text = (ROOT / "docker" / name).read_text(encoding = "utf-8")
    env = re.search(r"(?m)^ENV UNSLOTH_STUDIO_HOME=(?:.*\\\n)+", text)
    assert "UNSLOTH_DATA_RECIPES_PREFETCH=1" in env[0]
    assert env.start() < text.index("bash install.sh --local")


@pytest.mark.skipif(sys.platform == "win32" or not shutil.which("sh"), reason = "needs sh")
@pytest.mark.parametrize("had_it", [True, False])
def test_a_rebuilt_environment_keeps_them_on_linux_and_mac(tmp_path, had_it):
    source = (ROOT / "install.sh").read_text(encoding = "utf-8")
    function = re.search(r"(?ms)^_start_studio_venv_replacement\(\) \{.*?^\}", source)[0]
    site = tmp_path / "unsloth_studio" / "lib" / "python3.13" / "site-packages"
    site.mkdir(parents = True)
    if had_it:
        (site / "data_designer-0.5.4.dist-info").mkdir()
    script = f"set -e\nsubstep() {{ :; }}\nSTUDIO_HOME='{tmp_path}'\n{function}\n"
    script += f"_start_studio_venv_replacement '{tmp_path}/unsloth_studio'\n"
    script += "sh -c 'echo \"[$UNSLOTH_DATA_RECIPES_PREFETCH]\"'\n"
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_DATA_RECIPES_PREFETCH"}
    ran = subprocess.run(["sh", "-c", script], capture_output = True, text = True, env = env)
    assert ran.stdout.strip() == ("[1]" if had_it else "[]"), ran.stderr


@pytest.mark.skipif(not PWSH, reason = "needs PowerShell")
@pytest.mark.parametrize("had_it", [True, False])
def test_a_rebuilt_environment_keeps_them_on_windows(tmp_path, had_it):
    source = (ROOT / "install.ps1").read_text(encoding = "utf-8-sig")
    function = re.search(r"(?ms)^    function Start-StudioVenvRollback \{.*?^    \}", source)[0]
    old = tmp_path / "unsloth_studio"
    site = old / "Lib" / "site-packages"
    site.mkdir(parents = True)
    if had_it:
        (site / "data_designer-0.5.4.dist-info").mkdir()
    script = f"""
$ErrorActionPreference = 'Stop'
$env:UNSLOTH_DATA_RECIPES_PREFETCH = ''
function substep {{ }}
$StudioHome = '{tmp_path}'
$script:StudioNoRollback = $false
{function}
Start-StudioVenvRollback -ExistingDir '{old}'
Write-Output "[$env:UNSLOTH_DATA_RECIPES_PREFETCH]"
"""
    if sys.platform != "win32":
        script = script.replace("Lib\\site-packages", "Lib/site-packages")
    file = tmp_path / "run.ps1"
    file.write_text(script, encoding = "utf-8-sig")
    command = [
        PWSH,
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(file),
    ]
    ran = run_pwsh(command, capture_output = True, text = True, timeout = 120)
    assert "[1]" in ran.stdout if had_it else "[]" in ran.stdout, ran.stderr
