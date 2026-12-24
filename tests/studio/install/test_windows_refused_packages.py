# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Smart App Control refuses grpcio, rapidfuzz and torch-c-dlpack-ext. Studio does not need them, so Windows does not
install them."""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from packaging.requirements import Requirement

REQUIREMENTS = Path(__file__).resolve().parents[3] / "studio" / "backend" / "requirements"


def _names(file: str, platform: str) -> set[str]:
    env = {"sys_platform": platform, "python_version": "3.13", "platform_machine": "AMD64"}
    names = set()
    for line in (REQUIREMENTS / file).read_text(encoding = "utf-8").splitlines():
        line = line.split(" #", 1)[0].strip()
        if line and not line.startswith(("#", "-")):
            requirement = Requirement(line)
            if requirement.marker is None or requirement.marker.evaluate(env):
                names.add(requirement.name.lower())
    return names


def test_windows_gets_tensorboard_without_grpcio():
    assert "tensorboard" not in _names("extras.txt", "win32")
    assert "absl-py" in _names("extras.txt", "win32")
    assert "tensorboard" in _names("extras-no-deps.txt", "win32")


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_other_systems_keep_the_tensorboard_viewer(platform):
    assert "tensorboard" in _names("extras.txt", platform)
    assert "tensorboard" not in _names("extras-no-deps.txt", platform)


@pytest.mark.parametrize("platform", ["win32", "linux", "darwin"])
def test_packages_nothing_uses_are_not_installed(platform):
    installed = _names("extras.txt", platform) | _names("extras-no-deps.txt", platform)
    assert not installed & {"jiwer", "rapidfuzz", "torch-c-dlpack-ext"}


def test_the_log_writer_works_without_grpcio(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("tensorboard")
    code = f"""
        import sys
        for name in ("grpc", "werkzeug", "markdown", "tensorboard_data_server"):
            sys.modules[name] = None
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter({str(tmp_path)!r})
        writer.add_scalar("loss", 1.0, 1)
        writer.add_text("note", "x")
        writer.add_hparams({{"lr": 1.0}}, {{"loss": 1.0}})
        writer.close()
    """
    run = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output = True, text = True
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert list(tmp_path.glob("events.out.tfevents.*"))
