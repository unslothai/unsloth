# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""#12842: no CUDA 12 prebuilt for a driver below CUDA 12.4 (compressed device code)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = PACKAGE_ROOT / "studio" / "install_llama_prebuilt.py"
MODULE_NAME = "studio_install_llama_prebuilt"
if MODULE_NAME in sys.modules:
    m = sys.modules[MODULE_NAME]
else:
    SPEC = importlib.util.spec_from_file_location(MODULE_NAME, MODULE_PATH)
    assert SPEC is not None and SPEC.loader is not None
    m = importlib.util.module_from_spec(SPEC)
    sys.modules[MODULE_NAME] = m
    SPEC.loader.exec_module(m)


# Trimmed from the b11443-mix-d65395f llama-prebuilt-manifest.json, as published.
TAG = "b11443-mix-d65395f"
_PROFILES = {
    "cuda12-legacy": ("cuda12", "legacy", ["50", "52", "60", "61"], 5, "12.8"),
    "cuda12-older": ("cuda12", "older", ["70", "75", "80", "86", "89"], 10, "12.8"),
    "cuda12-portable": (
        "cuda12",
        "portable",
        ["70", "75", "80", "86", "89", "90", "100", "103", "120"],
        30,
        "12.8",
    ),
    "cuda13-older": ("cuda13", "older", ["75", "80", "86", "89"], 40, "13.3"),
    "cuda13-portable": (
        "cuda13",
        "portable",
        ["75", "80", "86", "89", "90", "100", "103", "120"],
        60,
        "13.3",
    ),
}


def _manifest_artifacts(platform, install_kind, ext):
    rows = []
    for profile, (line, coverage, sms, rank, toolkit) in _PROFILES.items():
        rows.append(
            {
                "asset_name": f"app-{TAG}-{platform}-{profile}.{ext}",
                "install_kind": install_kind,
                "bundle_profile": profile,
                "runtime_line": line,
                "coverage_class": coverage,
                "supported_sms": sms,
                "min_sm": int(sms[0]),
                "max_sm": int(sms[-1]),
                "rank": rank,
                "toolkit_version": toolkit,
            }
        )
    return rows


def _release():
    raw = _manifest_artifacts("windows-x64", "windows-cuda", "zip") + _manifest_artifacts(
        "linux-x64", "linux-cuda", "tar.gz"
    )
    artifacts = [a for a in (m.parse_published_artifact(r) for r in raw) if a is not None]
    assert len(artifacts) == len(raw)
    return m.PublishedReleaseBundle(
        repo = "unslothai/llama.cpp",
        release_tag = TAG,
        upstream_tag = "b11443",
        assets = {a.asset_name: f"https://example.com/{a.asset_name}" for a in artifacts},
        artifacts = artifacts,
    )


RELEASE = _release()


def host(
    system,
    driver,
    caps = ("86",),
):
    return m.HostInfo(
        system = system,
        machine = "AMD64" if system == "Windows" else "x86_64",
        is_windows = system == "Windows",
        is_linux = system == "Linux",
        is_macos = False,
        is_x86_64 = True,
        is_arm64 = False,
        nvidia_smi = "nvidia-smi",
        driver_cuda_version = driver,
        compute_caps = list(caps),
        physical_compute_caps = list(caps),
        visible_cuda_devices = None,
        has_physical_nvidia = True,
        has_usable_nvidia = True,
    )


@pytest.fixture(autouse = True)
def _isolated(monkeypatch):
    for key in ("UNSLOTH_LLAMA_CPP_BACKEND", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setattr(
        m, "detect_torch_cuda_runtime_preference", lambda *a, **k: m.CudaRuntimePreference(None, [])
    )
    monkeypatch.setattr(m, "detected_windows_runtime_lines", lambda: ([], {}))
    # Both runtimes on disk, so only the driver decides on Linux.
    monkeypatch.setattr(
        m,
        "detected_linux_runtime_lines",
        lambda: (["cuda13", "cuda12"], {"cuda13": ["/usr/lib"], "cuda12": ["/usr/lib"]}),
    )


def windows_profiles(driver, caps = ("86",)):
    return [
        a.bundle_profile
        for a in m.published_windows_cuda_attempts(host("Windows", driver, caps), RELEASE, None)
    ]


def linux_profiles(driver, caps = ("86",)):
    selection = m.linux_cuda_choice_from_release(host("Linux", driver, caps), RELEASE)
    return [] if selection is None else [a.bundle_profile for a in selection.attempts]


@pytest.mark.parametrize("driver", [(12, 0), (12, 2), (12, 3)])
class TestADriverBelowCuda124GetsNoCudaPrebuilt:
    def test_windows(self, driver):
        assert m.compatible_windows_runtime_lines(host("Windows", driver)) == []
        assert windows_profiles(driver) == []
        # Pascal included: the legacy bundle is a 12.8 build too.
        assert windows_profiles(driver, caps = ("61",)) == []

    def test_linux(self, driver):
        assert m.compatible_linux_runtime_lines(host("Linux", driver)) == []
        assert linux_profiles(driver) == []

    def test_the_selection_says_why(self, driver, capsys):
        m.published_windows_cuda_attempts(host("Windows", driver), RELEASE, None)
        m.linux_cuda_choice_from_release(host("Linux", driver), RELEASE)
        err = capsys.readouterr().err
        assert err.count(f"NVIDIA driver reports CUDA {driver[0]}.{driver[1]}") == 2
        assert "CUDA 12.4+" in err

    def test_a_kept_cuda12_install_no_longer_covers_the_host(self, driver):
        marker = {"backend": "cuda", "runtime_line": "cuda12", "supported_sms": ["86"]}
        assert not m._kept_install_covers_host(marker, host("Windows", driver))
        assert not m._kept_install_covers_host(marker, host("Linux", driver))


@pytest.mark.parametrize("driver", [(12, 4), (12, 8)])
class TestACuda12DriverFromTheFloorStillGetsCuda12:
    def test_windows(self, driver):
        assert windows_profiles(driver) == ["cuda12-older", "cuda12-portable"]
        assert windows_profiles(driver, caps = ("61",)) == ["cuda12-legacy"]

    def test_linux(self, driver):
        assert linux_profiles(driver) == ["cuda12-older", "cuda12-portable"]

    def test_a_kept_cuda12_install_still_covers_the_host(self, driver):
        marker = {"backend": "cuda", "runtime_line": "cuda12", "supported_sms": ["86"]}
        assert m._kept_install_covers_host(marker, host("Windows", driver))
        assert m._kept_install_covers_host(marker, host("Linux", driver))


def test_a_cuda13_driver_keeps_cuda13_first_then_cuda12():
    order = ["cuda13-older", "cuda13-portable", "cuda12-older", "cuda12-portable"]
    assert windows_profiles((13, 0)) == order
    assert linux_profiles((13, 0)) == order


def test_an_unknown_driver_is_not_gated_by_the_floor():
    assert m.driver_below_cuda_prebuilt_floor(host("Windows", None)) is False


@pytest.mark.parametrize("system", ["Windows", "Linux"])
def test_a_driver_below_the_floor_stops_the_release_walk(monkeypatch, system):
    walked = []

    def releases(*_args, **_kwargs):
        for _ in range(20):
            walked.append(1)
            yield type("Resolved", (), {"bundle": RELEASE, "checksums": None})()

    monkeypatch.setattr(m, "iter_resolved_published_releases", releases)
    monkeypatch.setattr(m, "apply_approved_hashes", lambda attempts, _checksums: attempts)
    monkeypatch.setattr(m, "github_release_assets", lambda _repo, _tag: {})
    with pytest.raises(m.PrebuiltFallback, match = "older than the CUDA 12.4"):
        m._fork_manifest_release_plans("latest", host(system, (12, 2)), "unslothai/llama.cpp", "")
    assert len(walked) == 1


def _release_with(*kinds):
    rows = {
        "windows-vulkan": ("windows-vulkan-x64", 60),
        "windows-cpu": ("windows-cpu-x64", 1000),
        "linux-vulkan": ("linux-vulkan-x64", 60),
    }
    extra = []
    for kind in kinds:
        profile, rank = rows[kind]
        artifact = m.parse_published_artifact(
            {
                "asset_name": f"app-{TAG}-{kind.replace('windows-', 'windows-x64-')}.zip",
                "install_kind": kind,
                "bundle_profile": profile,
                "runtime_line": None,
                "coverage_class": None,
                "rank": rank,
            }
        )
        assert artifact is not None
        extra.append(artifact)
    return m.PublishedReleaseBundle(
        repo = RELEASE.repo,
        release_tag = RELEASE.release_tag,
        upstream_tag = RELEASE.upstream_tag,
        assets = {
            **RELEASE.assets,
            **{a.asset_name: f"https://example.com/{a.asset_name}" for a in extra},
        },
        artifacts = [*RELEASE.artifacts, *extra],
    )


class TestWindowsBelowTheFloorGetsTheVulkanBundle:
    def _choices(
        self,
        monkeypatch,
        driver,
        kinds = ("windows-vulkan", "windows-cpu"),
    ):
        monkeypatch.setattr(m, "apply_approved_hashes", lambda attempts, _checksums: attempts)
        monkeypatch.setattr(m, "github_release_assets", lambda _repo, _tag: {})
        return m.resolve_release_asset_choice(
            host("Windows", driver), "b11443", _release_with(*kinds), None
        )

    # (10, 1) on sm_30 is #13662's GT 650M; a pre-12 driver used to source-build.
    @pytest.mark.parametrize(
        "driver, caps", [((12, 2), ("86",)), ((11, 8), ("61",)), ((10, 1), ("30",))]
    )
    def test_a_driver_below_the_floor_gets_vulkan_then_cpu(self, monkeypatch, driver, caps):
        monkeypatch.setattr(m, "apply_approved_hashes", lambda attempts, _checksums: attempts)
        choices = m.resolve_release_asset_choice(
            host("Windows", driver, caps),
            "b11443",
            _release_with("windows-vulkan", "windows-cpu"),
            None,
        )
        assert [c.install_kind for c in choices] == ["windows-vulkan", "windows-cpu"]
        assert choices[0].name == f"app-{TAG}-windows-x64-vulkan.zip"

    def test_a_masked_gpu_stays_off_vulkan(self, monkeypatch):
        # Vulkan ignores CUDA_VISIBLE_DEVICES, so a hidden card must not be reached through it.
        monkeypatch.setattr(m, "apply_approved_hashes", lambda attempts, _checksums: attempts)
        masked = m.dataclasses_replace(
            host("Windows", (12, 2)),
            compute_caps = [],
            visible_cuda_devices = "-1",
            has_usable_nvidia = False,
        )
        choices = m.resolve_release_asset_choice(
            masked, "b11443", _release_with("windows-vulkan", "windows-cpu"), None
        )
        assert [c.install_kind for c in choices] == ["windows-cpu"]

    @pytest.mark.parametrize("driver", [(12, 2), (10, 1)])
    def test_without_a_vulkan_bundle_it_gets_the_cpu_bundle(self, monkeypatch, driver):
        choices = self._choices(monkeypatch, driver, kinds = ("windows-cpu",))
        assert [c.install_kind for c in choices] == ["windows-cpu"]

    @pytest.mark.parametrize("driver", [(12, 4), (13, 0)])
    def test_a_driver_from_the_floor_keeps_cuda(self, monkeypatch, driver):
        choices = self._choices(monkeypatch, driver)
        assert choices and all(c.install_kind == "windows-cuda" for c in choices)

    def test_without_either_bundle_a_pre_12_driver_still_source_builds(self, monkeypatch):
        with pytest.raises(m.PrebuiltFallback, match = "no published Windows CUDA bundle"):
            self._choices(monkeypatch, (11, 8), kinds = ())


class TestTheSourceStageDoesNotKeepABrokenCudaPrebuilt:
    def _tree(self, tmp_path, marker):
        if marker is not None:
            (tmp_path / "UNSLOTH_PREBUILT_INFO.json").write_text(
                json.dumps(marker), encoding = "utf-8"
            )
        return tmp_path

    def test_a_cuda_prebuilt_below_the_floor_is_rebuilt(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "_existing_install_runs", lambda *_a: True)
        tree = self._tree(tmp_path, {"backend": "cuda", "runtime_line": "cuda12"})
        assert not m.reusable_existing_install(tree, host("Linux", (12, 2)))

    @pytest.mark.parametrize("driver", [(12, 4), (13, 0), None])
    def test_from_the_floor_it_is_kept_as_before(self, tmp_path, monkeypatch, driver):
        monkeypatch.setattr(m, "_existing_install_runs", lambda *_a: True)
        tree = self._tree(tmp_path, {"backend": "cuda", "runtime_line": "cuda12"})
        assert m.reusable_existing_install(tree, host("Linux", driver))

    def test_a_genuine_source_build_is_kept_as_before(self, tmp_path):
        assert m.reusable_existing_install(self._tree(tmp_path, None), host("Linux", (12, 2)))

    def test_a_cpu_prebuilt_is_kept_as_before(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "_existing_install_runs", lambda *_a: True)
        tree = self._tree(tmp_path, {"backend": "cpu"})
        assert m.reusable_existing_install(tree, host("Linux", (12, 2)))


class TestAStoredCudaChoiceBelowTheFloorFallsBackToDetection:
    def _select(self, monkeypatch, driver):
        def no_plans(*_args, **_kwargs):
            raise m.PrebuiltFallback("no compatible Linux prebuilt asset was found")

        monkeypatch.setattr(m, "resolve_simple_install_release_plans", no_plans)
        return m.select_backend_install(
            backend = "cuda",
            llama_tag = "latest",
            published_repo = "unslothai/llama.cpp",
            published_release_tag = "",
            host = host("Linux", driver),
        )

    def test_below_the_floor_it_reads_as_unavailable(self, monkeypatch):
        with pytest.raises(m.BackendUnavailable):
            self._select(monkeypatch, (12, 2))

    def test_from_the_floor_the_failure_is_unchanged(self, monkeypatch):
        with pytest.raises(m.PrebuiltFallback) as excinfo:
            self._select(monkeypatch, (12, 8))
        assert not isinstance(excinfo.value, m.BackendUnavailable)

    def test_the_vulkan_bundle_does_not_hide_the_driver(self, monkeypatch):
        monkeypatch.delenv("GGML_VK_VISIBLE_DEVICES", raising = False)
        monkeypatch.setattr(m, "_nvcc_available", lambda: False)
        monkeypatch.setattr(
            m, "_vulkan_gpu_devices", lambda: (m._VulkanGpuName("card", 0x10DE, 4),)
        )
        monkeypatch.setattr(m, "apply_approved_hashes", lambda attempts, _checksums: attempts)
        monkeypatch.setattr(
            m,
            "iter_resolved_published_releases",
            lambda *_a, **_k: iter(
                [m.ResolvedPublishedRelease(_release_with("linux-vulkan"), None)]
            ),
        )
        select = {
            "llama_tag": "latest",
            "published_repo": "unslothai/llama.cpp",
            "published_release_tag": "",
            "host": host("Linux", (12, 2)),
        }
        with pytest.raises(m.BackendUnavailable, match = "NVIDIA driver reports CUDA 12.2"):
            m.select_backend_install(backend = "cuda", **select)
        assert m.select_backend_install(backend = "auto", **select).choice.install_kind == (
            "linux-vulkan"
        )


class TestLinuxBelowTheFloorTakesTheVulkanBundle:
    """A Linux PC with driver 535 compiled llama.cpp for the processor; Windows already took Vulkan."""

    @staticmethod
    def _kinds(
        monkeypatch,
        driver = (12, 2),
        vendors = (0x10DE,),
        nvcc = False,
        **changes,
    ):
        monkeypatch.setattr(m, "_nvcc_available", lambda: nvcc)
        monkeypatch.setattr(
            m, "_vulkan_gpu_devices", lambda: tuple(m._VulkanGpuName("card", v, 4) for v in vendors)
        )
        pc = m.dataclasses_replace(host("Linux", driver), **changes)
        return [
            a.install_kind for a in m._linux_published_attempts(pc, _release_with("linux-vulkan"))
        ]

    @pytest.mark.parametrize("driver", [(12, 0), (12, 2), (12, 3), (11, 4)])
    def test_with_a_working_vulkan_driver(self, monkeypatch, driver):
        monkeypatch.delenv("GGML_VK_VISIBLE_DEVICES", raising = False)
        assert self._kinds(monkeypatch, driver) == ["linux-vulkan"]

    def test_else_the_source_build_as_before(self, monkeypatch):
        monkeypatch.delenv("GGML_VK_VISIBLE_DEVICES", raising = False)
        assert self._kinds(monkeypatch, vendors = ()) == []
        # Only the integrated GPU answers Vulkan.
        assert self._kinds(monkeypatch, vendors = (0x8086,)) == []
        # A CUDA toolkit builds an engine that loads on this driver.
        assert self._kinds(monkeypatch, nvcc = True) == []
        assert self._kinds(monkeypatch, is_x86_64 = False, is_arm64 = True) == []
        monkeypatch.setenv("GGML_VK_VISIBLE_DEVICES", "0")
        assert self._kinds(monkeypatch) == []

    @pytest.mark.parametrize("driver", [(12, 4), (12, 8), (13, 0)])
    def test_newer_drivers_keep_cuda(self, monkeypatch, driver):
        monkeypatch.delenv("GGML_VK_VISIBLE_DEVICES", raising = False)
        assert set(self._kinds(monkeypatch, driver)) == {"linux-cuda"}


@pytest.mark.parametrize("system", ["Windows", "Linux"])
def test_settings_name_the_driver_that_brings_cuda_back(system):
    hint = m._old_driver_hint(host(system, (12, 2)))
    assert "supports CUDA 12.2" in hint and "550 or newer" in hint
    assert m._old_driver_hint(host(system, (12, 4))) is None
    assert m._old_driver_hint(host(system, None)) is None


@pytest.mark.parametrize(
    "driver_library, absent, named",
    [
        (True, {"libEGL.so.1", "libXext.so.6"}, "or install libegl1 libxext6 "),
        (True, set(), None),
        # A driver without its Vulkan half: these packages would not help.
        (False, {"libEGL.so.1", "libXext.so.6"}, None),
    ],
)
def test_the_sentence_names_the_packages_vulkan_lacks(
    monkeypatch, tmp_path, driver_library, absent, named
):
    import ctypes

    if driver_library:
        (tmp_path / "libGLX_nvidia.so.0").touch()

    def load(name, *_args, **_kwargs):
        if name in absent:
            raise OSError(name)

    monkeypatch.setattr(ctypes, "CDLL", load)
    monkeypatch.setattr(m, "_NVIDIA_VULKAN_LIBRARY_DIRS", (str(tmp_path),))
    hint = m._old_driver_hint(host("Linux", (12, 2)))
    assert "550 or newer" in hint
    assert (named in hint) if named else ("install" not in hint)
    assert "install" not in m._old_driver_hint(host("Windows", (12, 2)))


@pytest.mark.parametrize("vulkan", [False, True])
def test_setup_names_the_driver_only_without_a_working_vulkan(tmp_path, monkeypatch, capfd, vulkan):
    """setup.sh prints the sentence after this marker when its build ends on the processor."""
    monkeypatch.setattr(m, "detect_host", lambda *a, **k: host("Linux", (12, 2)))
    monkeypatch.setattr(m, "_old_nvidia_driver_takes_vulkan", lambda _host: vulkan)

    def no_bundle(*a, **k):
        raise m.PrebuiltFallback("no prebuilt")

    monkeypatch.setattr(m, "resolve_simple_install_release_plans", no_bundle)
    with pytest.raises(SystemExit) as stop:
        m.install_prebuilt(tmp_path / "llama.cpp", "latest", "unslothai/llama.cpp", "")
    assert stop.value.code == m.EXIT_FALLBACK
    out = "".join(capfd.readouterr())
    assert out.count(m.NO_CUDA_PREBUILT_NOTICE) == (0 if vulkan else 1)
    assert ("550 or newer" in out) is not vulkan
