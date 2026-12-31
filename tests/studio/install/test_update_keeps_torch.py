# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""`unsloth studio update` does not swap a torch that works for the one that the newest xformers asks for."""

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from studio import install_python_stack as ips

UV = shutil.which("uv")
needs_uv = pytest.mark.skipif(UV is None, reason = "needs uv")

# name, version, requirements. The order in unsloth matters: uv takes the newest xformers before it looks at torch.
INDEX = [
    ("torch", "2.3.0", []),
    ("torch", "2.8.1", []),
    ("torch", "2.9.1+rocm6.4", []),
    ("torch", "2.9.1+cpu", []),
    ("torch", "2.11.0+cu128", []),
    ("torch", "2.16.0", ["cuda-toolkit"]),
    ("cuda-toolkit", "13.2", []),
    ("xformers", "0.0.33", ["torch==2.9.1"]),
    ("xformers", "0.0.36", ["torch>=2.10"]),
    # Old enough to know nothing of xformers: the way out that uv must not take.
    ("unsloth", "0.5", []),
    ("unsloth", "1.0", ["unsloth-zoo", "xformers", "torch>=2.4,<2.17"]),
    ("unsloth", "2.0", ["unsloth-zoo", "xformers", "torch>=2.4,<2.17"]),
    ("unsloth-zoo", "1.0", []),
    ("unsloth-zoo", "2.0", []),
]


MOVES_TORCH = [
    "_cuda_torch_needs_dependency_pass",
    "_amd_torch_needs_dependency_pass",
    "_xpu_torch_needs_dependency_pass",
    "_explicit_cpu_torch_index_url",
    "_rocm_miscomputing_host",
]


def _wheel(folder, name, version, needs):
    flat = name.replace("-", "_")
    info = f"{flat}-{version}.dist-info"
    meta = ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}"]
    files = {
        f"{flat}/__init__.py": f"__version__ = {version!r}\n",
        f"{info}/METADATA": "\n".join(meta + [f"Requires-Dist: {n}" for n in needs]) + "\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: t\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    record = "".join(f"{path},,\n" for path in [*files, f"{info}/RECORD"])
    with zipfile.ZipFile(folder / f"{flat}-{version}-py3-none-any.whl", "w") as wheel:
        for path, text in {**files, f"{info}/RECORD": record}.items():
            wheel.writestr(path, text)


@pytest.fixture
def update(monkeypatch, tmp_path):
    links = tmp_path / "links"
    links.mkdir()
    for row in INDEX:
        _wheel(links, *row)
    limits = tmp_path / "constraints.txt"
    limits.write_text("")
    for name in [n for n in os.environ if n.startswith(("UV_", "PIP_"))]:
        monkeypatch.delenv(name)
    monkeypatch.delenv("UNSLOTH_TORCH_UPGRADE", raising = False)
    config = tmp_path / "uv.toml"
    config.write_text(f"no-index = true\nfind-links = [{links.as_posix()!r}]\n", encoding = "utf-8")
    monkeypatch.setenv("UV_CONFIG_FILE", str(config))
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "cache"))
    venv = tmp_path / "venv"
    subprocess.run([UV, "venv", "-q", "--python", sys.executable, str(venv)], check = True)
    python = str(venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))

    def versions():
        listed = subprocess.run(
            [UV, "pip", "freeze", "--color", "never", "--python", python],
            capture_output = True,
            text = True,
            check = True,
        )
        return dict(line.split("==") for line in listed.stdout.split())

    for step in MOVES_TORCH:
        monkeypatch.setattr(ips, step, lambda: False)

    def run(
        *installed,
        wanted = ("unsloth", "unsloth-zoo"),
        broken = False,
    ):
        subprocess.run(
            [UV, "pip", "install", "-q", "--no-deps", "--python", python, *installed], check = True
        )
        have = versions()

        def resident(name):
            if name not in have:
                raise ips.importlib.metadata.PackageNotFoundError(name)
            return have[name]

        monkeypatch.setattr(ips.importlib.metadata, "version", resident)
        monkeypatch.setattr(ips.sys, "executable", python)
        monkeypatch.setattr(ips, "USE_UV", True)
        monkeypatch.setattr(ips, "UV_NEEDS_SYSTEM", False)
        monkeypatch.setattr(ips, "CONSTRAINTS", limits)
        monkeypatch.setattr(ips, "_TORCH_FREEZE_ACTIVE", False)
        monkeypatch.setattr(ips, "_is_win_arm64_interpreter", lambda: False)
        monkeypatch.setattr(ips, "_probe_torch_runtime", lambda: (True, not broken, "", "", ""))
        specs = ips._specs_that_hold_torch(*wanted)
        ips.pip_install(
            "Updating core packages",
            "--no-cache-dir",
            "--upgrade-package",
            "unsloth",
            "--upgrade-package",
            "unsloth-zoo",
            *wanted,
            *specs,
        )
        return specs, versions()

    return run


@needs_uv
def test_torch_stays_and_xformers_fits_it(update):
    specs, after = update("torch==2.9.1+rocm6.4", "unsloth==1.0", "unsloth-zoo==1.0")
    assert specs == ["torch==2.9.1+rocm6.4", "unsloth==2.0", "unsloth-zoo==2.0"]
    assert after == {
        "torch": "2.9.1+rocm6.4",
        "xformers": "0.0.33",
        "unsloth": "2.0",
        "unsloth-zoo": "2.0",
    }


@needs_uv
def test_torch_stays_where_uv_is_told_to_color_its_plan(update, monkeypatch):
    monkeypatch.setenv("FORCE_COLOR", "1")
    specs, after = update("torch==2.9.1+rocm6.4", "unsloth==1.0")
    assert specs and after["torch"] == "2.9.1+rocm6.4"


@needs_uv
def test_a_release_that_is_already_there_is_held_too(update):
    specs, after = update("torch==2.9.1+rocm6.4", "unsloth==2.0", "unsloth-zoo==2.0")
    assert specs[1:] == ["unsloth==2.0", "unsloth-zoo==2.0"]
    assert after["torch"] == "2.9.1+rocm6.4" and after["unsloth"] == "2.0"


@needs_uv
def test_a_torch_that_fits_runs_the_same_command_as_before(update):
    specs, after = update("torch==2.11.0+cu128", "unsloth==1.0")
    assert specs == [] and after["torch"] == "2.11.0+cu128" and after["xformers"] == "0.0.36"


@needs_uv
@pytest.mark.parametrize(
    "torch", ["2.3.0", "2.8.1"], ids = ["below the floor of unsloth", "no xformers"]
)
def test_a_torch_that_nothing_fits_moves_as_before(update, torch):
    # Never by way of an unsloth so old that it asks for neither.
    specs, after = update(f"torch=={torch}", "unsloth==1.0")
    assert specs == [] and after["torch"] == "2.16.0" and after["unsloth"] == "2.0"


@needs_uv
def test_a_torch_that_does_not_import_moves_as_before(update):
    specs, after = update("torch==2.9.1+rocm6.4", "unsloth==1.0", broken = True)
    assert specs == [] and after["torch"] == "2.16.0"


@needs_uv
@pytest.mark.parametrize("step", MOVES_TORCH)
def test_a_pass_that_moves_torch_anyway_resolves_as_before(update, monkeypatch, step):
    # As after a change of the card: the xformers for the old torch would have to go again.
    monkeypatch.setattr(ips, step, lambda: "https://download.pytorch.org/whl/cpu")
    specs, after = update("torch==2.9.1+rocm6.4", "unsloth==1.0")
    assert specs == [] and after["xformers"] == "0.0.36"


@needs_uv
def test_a_cpu_torch_stays_where_the_cpu_index_is_chosen(update, monkeypatch):
    monkeypatch.setattr(ips, "_explicit_cpu_torch_index_url", lambda: "https://x/whl/cpu")
    specs, after = update("torch==2.9.1+cpu", "unsloth==1.0")
    assert specs and after["torch"] == "2.9.1+cpu"


@needs_uv
def test_an_asked_for_torch_upgrade_moves_as_before(update, monkeypatch):
    monkeypatch.setenv("UNSLOTH_TORCH_UPGRADE", "1")
    specs, after = update("torch==2.9.1+rocm6.4", "unsloth==1.0")
    assert specs == [] and after["torch"] == "2.16.0"


@pytest.mark.parametrize(
    "torch, card, held",
    [
        ("2.9.1+cpu", "nvidia", False),
        ("2.9.1+rocm6.4", "nvidia", False),
        ("2.9.1+cu128", "amd", False),
        ("2.9.1+cpu", "amd", False),
        ("2.9.1+cu128", "nvidia", True),
        ("2.9.1+rocm6.4", "amd", True),
        ("2.9.1+cpu", None, True),
    ],
)
def test_a_change_of_the_card_is_seen_by_the_real_checks(monkeypatch, torch, card, held):
    for name in [n for n in os.environ if n.startswith("UNSLOTH_") or n.endswith("_DEVICES")]:
        monkeypatch.delenv(name)
    gfx = ["gfx1100"] if card == "amd" else []
    build = torch.partition("+")[2]
    probe = (True, True, torch, "6.4" if "rocm" in build else "", "12.8" if "cu1" in build else "")
    for name, value in {
        "USE_UV": True,
        "NO_TORCH": False,
        "IS_LINUX": True,
        "IS_WINDOWS": False,
        "IS_MACOS": False,
        "_TORCH_FREEZE_ACTIVE": False,
        "_TORCH_BACKEND": "",
        "_RECORDED_TORCH_TAG": build,
        "_RECORDED_TORCH_TAG_PINNED": False,
        "_RECORDED_ROCM_TORCH_REQUESTED": False,
    }.items():
        monkeypatch.setattr(ips, name, value)
    for name, value in {
        "_is_win_arm64_interpreter": False,
        "_resident_torch_trio_pins": [f"torch=={torch}"],
        "_probe_torch_runtime": probe,
        "_installed_torch_label_on_disk": torch,
        "_installed_rocm_wheel_family": None,
        "_has_usable_nvidia_gpu": card == "nvidia",
        "_host_compute_sms": [86],
        "_detect_cuda_torch_index_family": "cu128",
        "_has_rocm_gpu": card == "amd",
        "_detect_amd_gfx_codes": gfx,
        "_kfd_gfx_targets": gfx,
        "_physical_amd_gfx_archs": gfx,
        "_infer_linux_amd_gfx_arch": None,
        "_detect_rocm_version": (6, 4) if card == "amd" else None,
        "_intel_xpu_listed_alone": False,
    }.items():
        monkeypatch.setattr(ips, name, lambda *a, value = value, **k: value)
    monkeypatch.setattr(ips.platform, "machine", lambda: "x86_64")

    def uv(cmd, **kwargs):
        moves = f"torch=={torch}" not in cmd
        out = b" - torch==2.9.1\n + unsloth==2.0\n + unsloth-zoo==2.0\n" if moves else b""
        return subprocess.CompletedProcess(cmd, 0, out)

    monkeypatch.setattr(ips.subprocess, "run", uv)
    assert bool(ips._specs_that_hold_torch("unsloth", "unsloth-zoo")) is held


@pytest.mark.parametrize("off", ["frozen", "arm64", "pip", "no torch"])
def test_nothing_is_planned_where_torch_is_held_or_cannot_be(monkeypatch, off):
    monkeypatch.delenv("UNSLOTH_TORCH_UPGRADE", raising = False)
    monkeypatch.setattr(ips, "USE_UV", off != "pip")
    monkeypatch.setattr(ips, "_TORCH_FREEZE_ACTIVE", off == "frozen")
    monkeypatch.setattr(ips, "_is_win_arm64_interpreter", lambda: off == "arm64")
    pins = [] if off == "no torch" else ["torch==2.9.1"]
    monkeypatch.setattr(ips, "_resident_torch_trio_pins", lambda: pins)
    monkeypatch.setattr(ips.subprocess, "run", lambda *a, **k: pytest.fail("asked uv"))
    assert ips._specs_that_hold_torch("unsloth", "unsloth-zoo") == []


def test_both_core_updates_ask():
    source = Path(ips.__file__).read_text(encoding = "utf-8")
    assert source.count("*_specs_that_hold_torch(") == 2
