# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""A PC with an old and a new NVIDIA card gets the CUDA build of the new one: no published build covers both."""

import itertools
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "studio"))
import install_llama_prebuilt as m  # noqa: E402

# runtime line and capabilities of the bundles in release b13729
_BUNDLES = {
    ("cuda12", "legacy", 5): "50 52 60 61",
    ("cuda12", "older", 10): "70 75 80 86 89",
    ("cuda12", "newer", 20): "86 89 90 100 103 120",
    ("cuda12", "portable", 30): "70 75 80 86 89 90 100 103 120",
    ("cuda13", "older", 40): "75 80 86 89",
    ("cuda13", "newer", 50): "86 89 90 100 103 120",
    ("cuda13", "portable", 60): "75 80 86 89 90 100 103 120",
}
_CARDS = ("5.2", "6.1", "7.0", "7.5", "8.6", "8.9", "12.0")
_DRIVERS = ((12, 2), (12, 8), (13, 0))
_NEVER_TOGETHER = [
    (a, b)
    for a, b in itertools.combinations(_CARDS, 2)
    if a in ("5.2", "6.1") and b not in ("6.1",)
]


@pytest.fixture(autouse = True)
def _pc(monkeypatch):
    monkeypatch.setattr(m, "log", lambda *_a, **_k: None)
    for system in ("linux", "windows"):
        monkeypatch.setattr(
            m, f"detected_{system}_runtime_lines", lambda *_a, **_k: (["cuda13", "cuda12"], {})
        )


def _release(windows):
    system, ext = ("win", "zip") if windows else ("linux", "tar.gz")
    artifacts = [
        m.PublishedLlamaArtifact(
            asset_name = f"app-{system}-x64-{line}-{kind}.{ext}",
            install_kind = "windows-cuda" if windows else "linux-cuda",
            runtime_line = line,
            coverage_class = kind,
            supported_sms = sms.split(),
            min_sm = int(sms.split()[0]),
            max_sm = int(sms.split()[-1]),
            bundle_profile = f"{line}-{kind}",
            rank = rank,
        )
        for (line, kind, rank), sms in _BUNDLES.items()
    ]
    names = dict.fromkeys(
        (
            "source_repo source_repo_url source_ref_kind requested_source_ref resolved_source_ref "
            "source_commit source_commit_short"
        ).split()
    )
    return m.PublishedReleaseBundle(
        repo = "unslothai/llama.cpp",
        release_tag = "b13729-mix",
        upstream_tag = "b13729",
        assets = {a.asset_name: f"https://example.com/{a.asset_name}" for a in artifacts},
        manifest_asset_name = "llama-prebuilt-manifest.json",
        artifacts = artifacts,
        selection_log = [],
        **names,
    )


def _host(
    windows,
    caps,
    driver = (13, 0),
    **more,
):
    sms = m.normalize_compute_caps(caps)
    values = dict(
        system = "Windows" if windows else "Linux",
        machine = "AMD64" if windows else "x86_64",
        is_windows = windows,
        is_linux = not windows,
        is_macos = False,
        is_x86_64 = True,
        is_arm64 = False,
        nvidia_smi = "nvidia-smi",
        driver_cuda_version = driver,
        compute_caps = sms,
        physical_compute_caps = sms,
        visible_cuda_devices = None,
        has_physical_nvidia = True,
        has_usable_nvidia = True,
    )
    return m.HostInfo(**{**values, **more})


def _picks(
    windows,
    caps,
    driver = (13, 0),
    **more,
):
    host, release = _host(windows, caps, driver, **more), _release(windows)
    if windows:
        return [a.bundle_profile for a in m.published_windows_cuda_attempts(host, release, None)]
    choice = m.linux_cuda_choice_from_release(host, release)
    return [a.bundle_profile for a in choice.attempts] if choice else []


_ON_BOTH = pytest.mark.parametrize("windows", [False, True], ids = ["linux", "windows"])


@_ON_BOTH
@pytest.mark.parametrize("driver", _DRIVERS)
@pytest.mark.parametrize(("old", "new"), _NEVER_TOGETHER)
def test_the_new_card_gets_the_build_it_gets_alone(windows, driver, old, new):
    alone = _picks(windows, [new], driver)
    # CUDA 12.2 is below the oldest driver any build runs on.
    assert bool(alone) == (driver >= (12, 8))
    assert _picks(windows, [old, new], driver) == alone
    assert _picks(windows, [new, old], driver) == alone


@_ON_BOTH
@pytest.mark.parametrize("driver", _DRIVERS[1:])
def test_a_build_for_all_cards_still_wins(windows, driver):
    old_lines = ["cuda12-legacy"]
    assert _picks(windows, ["5.2", "6.1"], driver) == old_lines
    assert _picks(windows, ["6.1"], driver) == old_lines
    # A Titan V beside an RTX card: the CUDA 12 builds have code for both.
    assert _picks(windows, ["7.0", "8.6"], driver) == ["cuda12-older", "cuda12-portable"]
    assert "cuda12-portable" in _picks(windows, ["7.5", "12.0"], driver)


@_ON_BOTH
def test_three_generations_drop_only_the_oldest(windows):
    assert _picks(windows, ["6.1", "7.0", "8.6"]) == ["cuda12-older", "cuda12-portable"]


@_ON_BOTH
def test_a_card_chosen_with_the_mask_keeps_its_own_build(windows):
    picks = _picks(windows, ["6.1"], physical_compute_caps = ["61", "86"], visible_cuda_devices = "0")
    assert picks == ["cuda12-legacy"]


@_ON_BOTH
def test_the_log_names_the_card_left_out(windows, monkeypatch):
    lines = []
    monkeypatch.setattr(m, "log", lines.append)
    m._LEFT_OUT_CARDS_LOGGED.clear()
    _picks(windows, ["6.1", "8.6"])
    _picks(windows, ["6.1", "8.6"])
    said = [line for line in lines if "stays unused" in line]
    assert len(said) == 1 and "sm_61" in said[0] and "sm_86" in said[0]
    lines.clear()
    _picks(windows, ["7.5", "8.6"])
    assert not [line for line in lines if "stays unused" in line]


@_ON_BOTH
def test_an_installed_build_for_the_new_card_is_kept(windows):
    marker = {
        "backend": "cuda",
        "runtime_line": "cuda13",
        "supported_sms": ["75", "80", "86", "89"],
    }
    assert m._kept_install_covers_host(marker, _host(windows, ["6.1", "8.6"]))
    assert not m._kept_install_covers_host(marker, _host(windows, ["6.1", "12.0"]))
    assert not m._kept_install_covers_host(marker, _host(windows, ["6.1"]))
    legacy = {**marker, "runtime_line": "cuda12", "supported_sms": ["50", "52", "60", "61"]}
    assert not m._kept_install_covers_host(legacy, _host(windows, ["6.1", "8.6"]))


def test_setup_without_pytorch_downloads_the_runtime_of_the_new_card(monkeypatch):
    monkeypatch.setattr(m, "detected_linux_runtime_lines", lambda *_a, **_k: ([], {}))
    wheels = {
        caps: json.dumps(m._linux_cuda_runtime_wheels_to_supply(_host(False, caps)))
        for caps in (("6.1",), ("8.6",), ("6.1", "8.6"))
    }
    assert wheels[("6.1", "8.6")] == wheels[("8.6",)] != wheels[("6.1",)]


@pytest.mark.parametrize("caps", [("7.0", "8.6"), ("6.1", "7.0", "8.6"), ("6.1",), ("7.0",)])
def test_a_cuda13_pytorch_still_gets_the_cuda12_runtime_a_titan_v_needs(monkeypatch, caps):
    monkeypatch.setattr(m, "detected_linux_runtime_lines", lambda *_a, **_k: (["cuda13"], {}))
    wheels = m._linux_cuda_runtime_wheels_to_supply(_host(False, caps))
    assert wheels and all("cu12" in str(wheel) for wheel in wheels)


@pytest.mark.parametrize("caps", [("6.1", "8.6"), ("8.6",), ("5.2", "12.0")])
def test_a_cuda13_pytorch_downloads_nothing_more_for_an_unused_card(monkeypatch, caps):
    monkeypatch.setattr(m, "detected_linux_runtime_lines", lambda *_a, **_k: (["cuda13"], {}))
    assert m._linux_cuda_runtime_wheels_to_supply(_host(False, caps)) == ()
