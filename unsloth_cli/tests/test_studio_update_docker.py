# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""`unsloth studio update` inside our Docker image hands over to the image's own updater."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from unsloth_cli.commands import studio

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "the Docker image is Linux")


class SetupReached(Exception):
    pass


@pytest.fixture
def update(tmp_path, monkeypatch):
    """Runs the command as root in an image whose updater leaves a note and exits 3."""
    marker, updater = tmp_path / "unsloth-studio-image", tmp_path / "unsloth-studio-update"
    marker.write_text("unsloth/unsloth\n")
    updater.write_text(f'#!/bin/sh\necho "$# arguments" > {tmp_path}/ran\nexit 3\n')
    updater.chmod(0o755)
    monkeypatch.setattr(studio, "_DOCKER_IMAGE_FILE", marker)
    monkeypatch.setattr(studio, "_DOCKER_UPDATER", updater)
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(os, "execv", lambda _, argv: sys.exit(subprocess.run(argv).returncode))

    def setup():
        raise SetupReached

    monkeypatch.setattr(studio._studio_runtime_gate, "consume_runtime_gate_handoff", setup)

    def run(*args):
        result = CliRunner().invoke(studio.studio_app, ["update", *args])
        ran = tmp_path / "ran"
        return result, ran.read_text().strip() if ran.exists() else None

    run.marker, run.updater = marker, updater
    return run


def test_the_image_updater_runs_and_its_exit_code_counts(update):
    result, ran = update()
    assert ran == "0 arguments" and result.exit_code == 3
    assert "unsloth-studio-update" in result.output


def test_ctrl_c_lets_the_updater_put_the_previous_install_back(update, tmp_path):
    started, restored = tmp_path / "started", tmp_path / "restored"
    update.updater.write_text(
        f"#!/bin/sh\ntrap 'sleep 1; touch {restored}; exit 130' INT\ntouch {started}\nsleep 30\n"
    )
    code = (
        "import os, sys, pathlib; from unsloth_cli.commands import studio; os.geteuid = lambda: 0; "
        "studio._DOCKER_IMAGE_FILE, studio._DOCKER_UPDATER = map(pathlib.Path, sys.argv[1:]); "
        "studio.studio_app(['update'])"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", code, str(update.marker), str(update.updater)],
        cwd = Path(studio.__file__).parents[2],
        start_new_session = True,
    )
    deadline = time.monotonic() + 60
    while not started.exists() and process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    os.killpg(process.pid, signal.SIGINT)
    assert process.wait(timeout = 60) == 130
    assert restored.exists()


@pytest.mark.parametrize("pin", ["", "cu130"])
def test_a_pinned_cuda_version_is_named_as_ignored(update, monkeypatch, pin):
    monkeypatch.setenv("UNSLOTH_TORCH_INDEX_FAMILY", pin)
    monkeypatch.delenv("UNSLOTH_TORCH_INDEX_URL", raising = False)
    result, ran = update()
    assert ran == "0 arguments"
    assert ("own CUDA version" in result.output) == bool(pin)


def test_an_image_without_an_updater_names_the_image_to_pull(update):
    update.updater.unlink()
    update.marker.write_text("unsloth/unsloth-rocm:studio\n")
    result, ran = update()
    assert ran is None and result.exit_code == 1
    assert "docker pull unsloth/unsloth-rocm:studio" in result.output


def test_another_user_gets_the_command_for_the_host(update, monkeypatch):
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    result, ran = update()
    assert ran is None and result.exit_code == 1
    assert "docker exec -u root <container> unsloth-studio-update" in result.output


@pytest.mark.parametrize("args", [("--local",), ("--package", "another")])
def test_a_local_or_test_update_stays_as_it_is(update, monkeypatch, tmp_path, args):
    (tmp_path / "pyproject.toml").touch()
    monkeypatch.setenv("STUDIO_LOCAL_REPO", str(tmp_path))
    result, ran = update(*args)
    assert ran is None and isinstance(result.exception, SetupReached)


def test_outside_the_image_nothing_changes(update):
    update.marker.unlink()
    result, ran = update()
    assert ran is None and isinstance(result.exception, SetupReached)
