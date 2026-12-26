# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A torch 2.15 Studio (cu132 builds only) gets the isolated fallback engine until a release built on
2.15 is locked; adding that lock is a data change (a PROFILES row plus its files) that then shares."""

import copy
import hashlib
import importlib.util
import json
import sys

import pytest

from core.inference import engine_install as install
from core.inference import wsl_host

_LINUX = pytest.mark.skipif(sys.platform != "linux", reason = "local engine host is Linux only")
_RUNTIME = {"torch", "triton", "nvidia-cublas", "nvidia-nccl-cu13"}


@pytest.fixture(autouse = True)
def nvidia_host(monkeypatch):
    monkeypatch.setattr(install, "gpu_platform", lambda: "cuda")
    monkeypatch.setattr(wsl_host, "active", lambda: False)
    # This host's GPUs and driver must not decide release gates.
    monkeypatch.setattr(install, "_driver_rows", lambda gpu_id, wait = True: None)


def _studio(monkeypatch, torch, **others):
    packages = {
        "torch": torch,
        "triton": "3.9.0",
        "nvidia-cublas": "13.2.1",
        "nvidia-nccl-cu13": "2.31.0",
        **others,
    }
    monkeypatch.setattr(install, "_studio_packages", lambda: dict(packages))
    monkeypatch.setattr(install, "_torch_runtime", lambda: set(_RUNTIME))
    monkeypatch.setattr(install, "_studio_site", lambda: [])
    monkeypatch.setattr(install.sys, "version_info", (3, 13, 0))
    monkeypatch.setattr(install.sys.implementation, "name", "cpython")


def _stub_lock(
    monkeypatch,
    tmp_path,
    engine,
    version,
    torch,
    cuda = "cu132",
    overrides = None,
):
    """A torch 2.15 lock as engine_releases.py writes it, registered as the newest release."""
    for path in install._REQUIREMENTS.iterdir():
        if path.is_file():
            (tmp_path / path.name).write_bytes(path.read_bytes())
    stem = f"{engine}-linux-{cuda}-torch215"
    lines = {
        engine: version,
        "torch": torch,
        "triton": "3.9.0",
        "nvidia-cublas": "13.2.1",
        "nvidia-nccl-cu13": "2.31.0",
        "numpy": "2.4.6",
    }
    lock = tmp_path / f"{stem}.txt"
    lock.write_text(
        "".join(f"{name}=={pin} \\\n    --hash=sha256:{'0' * 64}\n" for name, pin in lines.items())
    )
    compat = {
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "requires": {},
        "sizes": {name: 1 for name in lines},
    }
    (tmp_path / f"{stem}.compat.json").write_text(json.dumps(compat))
    monkeypatch.setattr(install, "_REQUIREMENTS", tmp_path)
    profiles = copy.deepcopy(install.PROFILES)
    row = {"version": version, "torch": torch, "lock": stem, "cuda": cuda}
    if overrides:
        row["overrides"] = overrides
    profiles[engine]["releases"] = (row, *profiles[engine]["releases"])
    monkeypatch.setattr(install, "PROFILES", profiles)
    return stem


@_LINUX
@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("torch", ["2.15.0+cu132", "2.15.1+cu132", "2.15.0"])
def test_torch215_studio_without_a_215_lock_gets_the_isolated_fallback(monkeypatch, engine, torch):
    _studio(monkeypatch, torch)
    chosen = install.profile(engine)
    assert chosen.get("fallback") is True and chosen["torch"] == "2.13.0"
    plan = install.install_plan(engine)
    assert plan["shared"] is False and plan["provided"] == {}
    assert "torch==2.13.0" in plan["requirements"]


@_LINUX
@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_a_215_lock_is_picked_and_shares_studio_torch(monkeypatch, tmp_path, engine):
    stem = _stub_lock(monkeypatch, tmp_path, engine, "9.0.0", "2.15.0")
    _studio(monkeypatch, "2.15.0+cu132", numpy = "2.4.6")
    chosen = install.profile(engine)
    assert (chosen["lock"], chosen["cuda"], chosen["version"]) == (stem, "cu132", "9.0.0")
    plan = install.install_plan(engine)
    assert plan["shared"] is True
    assert plan["provided"]["torch"] == "2.15.0+cu132"
    assert "torch==" not in plan["requirements"] and f"{engine}==9.0.0" in plan["requirements"]
    assert "assert torch.version.cuda == '13.2'" in install._smoke_source(engine)
    # The same lock never captures another torch or a torch 2.13 Studio.
    for other, lock in (
        ("2.15.1+cu132", "torch213"),
        ("2.15.0+cu130", "torch213"),
        ("2.13.0+cu130", "torch213"),
    ):
        _studio(monkeypatch, other)
        assert install.profile(engine)["lock"].endswith(lock), other


@_LINUX
def test_a_patch_override_lets_a_215_0_release_share_a_215_1_studio(monkeypatch, tmp_path):
    # As vLLM 0.35.0 (torch==2.14.0) shares a 2.14.1 Studio: lock torch 2.15.1 with --overrides.
    stem = _stub_lock(monkeypatch, tmp_path, "vllm", "9.0.0", "2.15.1", overrides = ("torch",))
    _studio(monkeypatch, "2.15.1+cu132", numpy = "2.4.6")
    assert install.profile("vllm")["lock"] == stem
    assert install.profile("vllm")["overrides"] == ("torch",)
    assert install.install_plan("vllm")["shared"] is True


def test_cuda_flavour_maps_to_the_version_torch_reports():
    assert install._cuda_version("cu130") == "13.0"
    assert install._cuda_version("cu132") == "13.2"
    assert install._cuda_version("cu128") == "12.8"


def _releases_script():
    spec = importlib.util.spec_from_file_location(
        "engine_releases", install._REQUIREMENTS / "engine_releases.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_release_finder_picks_the_newest_stable_release_per_torch_minor():
    finder = _releases_script()
    pins = {
        "0.5.21": finder.exact_pins(["torch==2.13.0", "torchaudio==2.11.0", "torchvision"]),
        "1.0.0": finder.exact_pins(
            ["torch==2.14.1", 'torchcodec==0.17.0; sys_platform != "linux"']
        ),
        "0.5.23": finder.exact_pins(["torch==2.14.1"]),
        "1.1.0rc1": finder.exact_pins(["torch==2.15.0"]),
        "1.1.0.dev3": finder.exact_pins(["torch==2.15.0"]),
        "0.0.1": finder.exact_pins(["torch>=2.0"]),
    }
    assert pins["0.5.21"] == {"torch": "2.13.0", "torchaudio": "2.11.0"}
    assert finder.newest_per_torch_minor(pins) == {
        "2.13": ("0.5.21", "2.13.0"),
        "2.14": ("1.0.0", "2.14.1"),
    }
    # A stable release on torch 2.15 is the trigger for engine_releases.py lock.
    pins["1.1.0"] = {"torch": "2.15.0"}
    assert finder.newest_per_torch_minor(pins)["2.15"] == ("1.1.0", "2.15.0")


def test_release_finder_drafts_the_in_file_from_the_newest_template():
    finder = _releases_script()
    template = (install._REQUIREMENTS / "sglang-linux-cu130-torch214.in").read_text(
        encoding = "utf-8"
    )
    text = finder.draft_in(
        template, "sglang", "1.1.0", "2.15.0", {"torch": "2.15.0", "transformers": "5.30.0"}
    )
    assert (
        "sglang==1.1.0\n" in text and "torch==2.15.0\n" in text and "transformers==5.30.0\n" in text
    )
    # Pins the release does not set keep the template's, and comments survive.
    assert "kernels==0.14.1\n" in text and text.startswith("# ")


def test_release_finder_reads_every_committed_lock_and_starts_from_the_newest_torch():
    finder = _releases_script()
    locked = finder.locked_releases()
    # A torch minor whose newest release is not the locked one still reports its lock.
    assert ("0.30.0", "2.13.0", "vllm-linux-cu130-torch213") in locked["vllm"]["2.13"]
    assert finder.newest_template("sglang").name == "sglang-linux-cu130-torch214.in"


def test_a_drafted_lock_keeps_the_overrides_of_other_packages_than_torch():
    finder = _releases_script()
    template = install._REQUIREMENTS / "sglang-linux-cu130-torch214.in"
    assert finder.carried_overrides(template) == ["pillow>=13.0.0"]
    assert not finder.carried_overrides(install._REQUIREMENTS / "vllm-linux-cu130-torch214.in")
    assert not finder.carried_overrides(install._REQUIREMENTS / "vllm-linux-cu130.in")


def test_the_drafted_row_omits_exactly_what_the_lock_excludes():
    finder = _releases_script()
    omit = finder.excluded(install._REQUIREMENTS / "sglang-linux-cu130-torch214.excludes")
    # The committed SGLang 1.0.0 row omits the same packages its lock was compiled without.
    row = next(r for r in install.PROFILES["sglang"]["releases"] if r["version"] == "1.0.0")
    assert set(omit) == set(row["omit"]) and "cuda-tile" in omit
