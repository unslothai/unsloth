# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Smart App Control refuses grpcio, rapidfuzz and torch-c-dlpack-ext on Windows."""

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
    assert not installed & {"inflect", "markdown2", "pystoi", "torch-stoi", "tabulate"}
    assert "prompt-toolkit" not in _names("single-env/data-designer.txt", platform)
    assert "hf_transfer" not in _names("no-torch-runtime.txt", platform)


def test_what_a_removed_package_used_to_bring_is_named():
    for platform in ("linux", "darwin"):
        assert "torchaudio" in _names("extras.txt", platform)


def test_windows_gets_matplotlib_without_contourpy():
    with_dependencies = _names("extras.txt", "win32") | _names("studio.txt", "win32")
    assert not with_dependencies & {"matplotlib", "contourpy"}
    assert "matplotlib" in _names("extras-no-deps.txt", "win32")
    assert "pillow" in _names(
        "studio.txt", "win32"
    ), "the backend needs it, and only matplotlib brought it"
    assert {"cycler", "kiwisolver", "pyparsing", "fonttools"} <= with_dependencies


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_other_systems_get_all_of_matplotlib(platform):
    assert "matplotlib" in _names("extras.txt", platform)
    assert "matplotlib" not in _names("extras-no-deps.txt", platform)


def test_charts_work_without_contourpy(tmp_path):
    pytest.importorskip("matplotlib")
    code = f"""
        import sys
        sys.modules["contourpy"] = None
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        _, ax = plt.subplots()
        ax.plot([1, 2, 3], label = "loss")
        ax.scatter([1, 2], [2, 1])
        ax.bar([1], [2])
        ax.imshow([[1, 2], [3, 4]])
        ax.legend()
        for kind in ("png", "pdf", "svg"):
            plt.savefig({str(tmp_path)!r} + "/chart." + kind)
    """
    run = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output = True, text = True
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert len(list(tmp_path.iterdir())) == 3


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


@pytest.mark.parametrize("platform", ["win32", "linux", "darwin"])
def test_no_system_gets_scipy_scikit_learn_or_numba(platform):
    with_dependencies = _names("extras.txt", platform) | _names(
        "single-env/data-designer-deps.txt", platform
    )
    # Each would pull in scipy, scikit-learn, numba or librosa, so these install without dependencies.
    alone = {"pyloudnorm", "openai-whisper"}
    assert not with_dependencies & (alone | {"scipy", "scikit-learn", "numba", "librosa"})
    assert alone <= _names("extras-no-deps.txt", platform)
    assert {"soxr", "tiktoken", "more-itertools"} <= _names("extras.txt", platform)


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_the_versions_studio_adds_on_demand_are_scanned(platform):
    names = _names("on-demand.txt", platform)
    assert names == {"scipy", "scikit-learn", "numba", "librosa"}
    assert "msgpack" in _names("extras.txt", platform), "datasets needs it, librosa brought it"
    audit = REQUIREMENTS.parents[2] / ".github" / "workflows" / "security-audit.yml"
    assert audit.read_text(encoding = "utf-8").count("on-demand") >= 4


def test_the_numpy_that_is_installed_leaves_room_for_numba():
    env = {"sys_platform": "linux", "python_version": "3.13", "platform_machine": "x86_64"}
    text = (REQUIREMENTS / "single-env" / "constraints.txt").read_text(encoding = "utf-8")
    rows = [
        Requirement(line.split(" #")[0]) for line in text.splitlines() if line.startswith("numpy")
    ]
    limits = [row.specifier for row in rows if row.marker.evaluate(env)]
    assert limits and not any("2.6.0" in limit for limit in limits)
