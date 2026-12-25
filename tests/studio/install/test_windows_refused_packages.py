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


@pytest.mark.parametrize("platform", ["win32", "linux", "darwin"])
def test_windows_does_not_install_the_library_of_the_jsonpath_filter(platform):
    names = _names("single-env/data-designer-deps.txt", platform)
    assert ("jsonpath-rust-bindings" in names) is (platform != "win32")


def test_windows_gets_tensorboard_without_grpcio():
    assert "tensorboard" not in _names("extras.txt", "win32")
    assert "absl-py" in _names("extras.txt", "win32")
    assert "tensorboard" in _names("extras-no-deps.txt", "win32")


def test_an_old_protobuf_is_replaced():
    """The log writer refuses to load with a protobuf outside the range tensorboard asks for."""
    line = next(
        line.split(" #", 1)[0]
        for line in (REQUIREMENTS / "extras.txt").read_text(encoding = "utf-8").splitlines()
        if line.startswith("protobuf")
    )
    asked = Requirement(line)
    assert asked.marker.evaluate({"sys_platform": "win32"})
    assert not asked.marker.evaluate({"sys_platform": "linux"})
    pytest.importorskip("tensorboard")
    from importlib.metadata import requires, version

    if version("tensorboard") == "2.21.0":
        needs = next(r for r in map(Requirement, requires("tensorboard")) if r.name == "protobuf")
        assert asked.specifier == needs.specifier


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


def test_windows_gets_no_scipy_scikit_learn_or_numba():
    with_dependencies = _names("extras.txt", "win32") | _names(
        "single-env/data-designer-deps.txt", "win32"
    )
    # Each would pull in scipy, scikit-learn, numba or librosa, so these four install without dependencies.
    alone = {"pyloudnorm", "openai-whisper", "pystoi", "torch-stoi"}
    assert not with_dependencies & (alone | {"scipy", "scikit-learn", "numba", "librosa"})
    assert alone <= _names("extras-no-deps.txt", "win32")
    assert {"soxr", "tiktoken", "inflect"} <= _names("extras.txt", "win32")


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_other_systems_keep_scipy_and_the_rest(platform):
    names = _names("extras.txt", platform)
    assert {"scikit-learn", "librosa", "openai-whisper", "pyloudnorm", "pystoi"} <= names
    assert "scipy" in _names("single-env/data-designer-deps.txt", platform)
