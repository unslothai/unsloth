# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Opt-in UNSLOTH_LLAMA_COMPANION_VULKAN: ggml-vulkan.dll beside a Windows x64 CUDA bundle.

Manifests, checksums and archives are faked in memory; nothing touches the network.
"""

from __future__ import annotations

import importlib
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

_studio = Path(__file__).resolve().parent.parent.parent
if str(_studio) not in sys.path:
    sys.path.insert(0, str(_studio))

ilp = importlib.import_module("install_llama_prebuilt")

if not hasattr(ilp, "attach_companion_vulkan"):
    pytest.skip("companion Vulkan symbols not present - check branch", allow_module_level = True)

TAG = "b9000"
CUDA_ASSET = f"llama-{TAG}-bin-win-cuda-12.4-x64.zip"
VULKAN_ASSET = f"llama-{TAG}-bin-win-vulkan-x64.zip"
VULKAN_SHA = "a" * 64
CUDA_SHA = "b" * 64


def _host(**kw):
    base = dict(
        system = "Windows",
        machine = "AMD64",
        is_windows = True,
        is_linux = False,
        is_macos = False,
        is_x86_64 = True,
        is_arm64 = False,
        nvidia_smi = "nvidia-smi",
        driver_cuda_version = (12, 8),
        compute_caps = ["86"],
        visible_cuda_devices = None,
        has_physical_nvidia = True,
        has_usable_nvidia = True,
    )
    base.update(kw)
    return ilp.HostInfo(**base)


def _cuda_choice(**kw):
    base = dict(
        repo = ilp.UPSTREAM_REPO,
        tag = TAG,
        name = CUDA_ASSET,
        url = "https://example.invalid/cuda.zip",
        source_label = "upstream",
        install_kind = "windows-cuda",
        expected_sha256 = CUDA_SHA,
    )
    base.update(kw)
    return ilp.AssetChoice(**base)


def _checksums(artifacts: dict[str, str]):
    return ilp.ApprovedReleaseChecksums(
        repo = ilp.DEFAULT_PUBLISHED_REPO,
        release_tag = TAG,
        upstream_tag = TAG,
        artifacts = {
            name: ilp.ApprovedArtifactHash(asset_name = name, sha256 = sha, repo = None, kind = None)
            for name, sha in artifacts.items()
        },
    )


def _write_zip(path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)


@pytest.fixture
def logs(monkeypatch):
    lines: list[str] = []
    monkeypatch.setattr(ilp, "log", lambda message: lines.append(message))
    return lines


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv(ilp.COMPANION_VULKAN_ENV, "1")


class TestCompanionVulkanEnabled:
    @pytest.mark.parametrize("value", ["1", "true", "YES", " on "])
    def test_truthy(self, monkeypatch, value):
        monkeypatch.setenv(ilp.COMPANION_VULKAN_ENV, value)
        assert ilp.companion_vulkan_enabled()

    @pytest.mark.parametrize("value", ["", "0", "false", "off", "vulkan"])
    def test_falsy(self, monkeypatch, value):
        monkeypatch.setenv(ilp.COMPANION_VULKAN_ENV, value)
        assert not ilp.companion_vulkan_enabled()

    def test_unset(self, monkeypatch):
        monkeypatch.delenv(ilp.COMPANION_VULKAN_ENV, raising = False)
        assert not ilp.companion_vulkan_enabled()


class TestAttachCompanionVulkan:
    def test_disabled_leaves_attempts_untouched(self, monkeypatch, logs):
        monkeypatch.delenv(ilp.COMPANION_VULKAN_ENV, raising = False)
        attempt = _cuda_choice()
        ilp.attach_companion_vulkan(
            [attempt], {VULKAN_ASSET: "u"}, [VULKAN_ASSET], {VULKAN_ASSET: VULKAN_SHA}
        )
        assert attempt.companion_vulkan_url is None
        assert logs == []

    def test_pairs_only_windows_x64_cuda_with_approved_sha(self, enabled, logs):
        cuda = _cuda_choice()
        arm = _cuda_choice(name = "arm.zip", install_kind = "windows-arm64-cuda")
        cpu = _cuda_choice(name = "cpu.zip", install_kind = "windows-cpu")
        ilp.attach_companion_vulkan(
            [cuda, arm, cpu],
            {VULKAN_ASSET: "https://example.invalid/vk.zip"},
            ilp.companion_vulkan_asset_candidates(TAG),
            ilp._approved_hash_map(_checksums({CUDA_ASSET: CUDA_SHA, VULKAN_ASSET: VULKAN_SHA})),
        )
        assert cuda.companion_vulkan_name == VULKAN_ASSET
        assert cuda.companion_vulkan_url == "https://example.invalid/vk.zip"
        assert cuda.companion_vulkan_sha256 == VULKAN_SHA
        assert arm.companion_vulkan_url is None
        assert cpu.companion_vulkan_url is None

    def test_unlisted_in_sha256_json_is_skipped(self, enabled, logs):
        attempt = _cuda_choice()
        ilp.attach_companion_vulkan(
            [attempt],
            {VULKAN_ASSET: "u"},
            [VULKAN_ASSET],
            ilp._approved_hash_map(_checksums({CUDA_ASSET: CUDA_SHA})),
        )
        assert attempt.companion_vulkan_url is None
        assert any("no approved SHA256" in line for line in logs)

    def test_no_checksum_asset_attaches_unverified_with_warning(self, enabled, logs):
        attempt = _cuda_choice()
        ilp.attach_companion_vulkan([attempt], {VULKAN_ASSET: "u"}, [VULKAN_ASSET], {})
        assert attempt.companion_vulkan_url == "u"
        assert attempt.companion_vulkan_sha256 is None
        assert any("unverified" in line for line in logs)

    def test_require_hash_without_digest_skips(self, enabled, logs):
        attempt = _cuda_choice()
        ilp.attach_companion_vulkan(
            [attempt], {VULKAN_ASSET: "u"}, [VULKAN_ASSET], {}, require_hash = True
        )
        assert attempt.companion_vulkan_url is None

    def test_missing_vulkan_asset_fails_soft(self, enabled, logs):
        attempt = _cuda_choice()
        out = ilp.attach_companion_vulkan([attempt], {CUDA_ASSET: "c"}, [VULKAN_ASSET], {})
        assert out == [attempt]
        assert attempt.companion_vulkan_url is None
        assert any("no Windows x64 Vulkan archive" in line for line in logs)


class TestResolveReleaseAssetChoice:
    def test_published_cuda_attempt_gets_manifest_vulkan_x64(self, monkeypatch, enabled, logs):
        release = ilp.PublishedReleaseBundle(
            repo = ilp.DEFAULT_PUBLISHED_REPO,
            release_tag = "rel-1",
            upstream_tag = TAG,
            assets = {
                "app-cuda.zip": "https://example.invalid/app-cuda.zip",
                "app-vulkan-arm64.zip": "https://example.invalid/arm.zip",
                "app-vulkan-x64.zip": "https://example.invalid/vk-x64.zip",
            },
            artifacts = [
                ilp.PublishedLlamaArtifact(
                    asset_name = name,
                    install_kind = kind,
                    runtime_line = None,
                    coverage_class = None,
                    supported_sms = [],
                    min_sm = None,
                    max_sm = None,
                    bundle_profile = None,
                    rank = 0,
                )
                for name, kind in (
                    ("app-vulkan-arm64.zip", "windows-vulkan"),
                    ("app-vulkan-x64.zip", "windows-vulkan"),
                )
            ],
        )
        checksums = _checksums(
            {
                "app-cuda.zip": CUDA_SHA,
                "app-vulkan-x64.zip": VULKAN_SHA,
                "app-vulkan-arm64.zip": "c" * 64,
            }
        )
        published = _cuda_choice(
            repo = release.repo,
            tag = release.release_tag,
            name = "app-cuda.zip",
            url = release.assets["app-cuda.zip"],
            source_label = "published",
        )
        monkeypatch.setattr(ilp, "driver_below_cuda_prebuilt_floor", lambda host: False)
        monkeypatch.setattr(
            ilp,
            "detect_torch_cuda_runtime_preference",
            lambda *a, **k: SimpleNamespace(runtime_line = None, selection_log = []),
        )
        monkeypatch.setattr(ilp, "published_windows_cuda_attempts", lambda *a, **k: [published])
        monkeypatch.setattr(ilp, "_drop_blackwell_incapable_windows_cuda", lambda host, a: a)

        attempts = ilp.resolve_release_asset_choice(_host(), TAG, release, checksums)

        assert attempts == [published]
        assert published.expected_sha256 == CUDA_SHA
        assert published.companion_vulkan_name == "app-vulkan-x64.zip"
        assert published.companion_vulkan_sha256 == VULKAN_SHA


class TestInstallFromArchives:
    CUDA_MEMBERS = {
        "llama-server.exe": b"server",
        "llama-quantize.exe": b"quantize",
        "llama.dll": b"llama",
        "ggml.dll": b"cuda-ggml",
        "ggml-base.dll": b"cuda-ggml-base",
        "ggml-cuda.dll": b"cuda-backend",
        "ggml-cpu.dll": b"cuda-cpu",
    }
    VULKAN_MEMBERS = {
        "llama-server.exe": b"vk-server",
        "ggml.dll": b"vk-ggml",
        "ggml-base.dll": b"vk-ggml-base",
        "ggml-cuda.dll": b"vk-bogus-cuda",
        "ggml-vulkan.dll": b"vk-backend",
    }

    def _run(
        self,
        monkeypatch,
        tmp_path,
        vulkan_members,
        *,
        fail_vulkan = False,
    ):
        calls: list[tuple[str, str | None]] = []

        def fake_download(
            url,
            destination,
            *,
            expected_sha256 = None,
            label = "",
        ):
            calls.append((Path(destination).name, expected_sha256))
            if Path(destination).name == VULKAN_ASSET:
                if fail_vulkan:
                    raise RuntimeError("sha256 mismatch")
                _write_zip(Path(destination), vulkan_members)
            else:
                _write_zip(Path(destination), self.CUDA_MEMBERS)

        monkeypatch.setattr(ilp, "download_file_verified", fake_download)
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        install_dir = tmp_path / "llama.cpp"
        choice = _cuda_choice(
            companion_vulkan_name = VULKAN_ASSET,
            companion_vulkan_url = "https://example.invalid/vk.zip",
            companion_vulkan_sha256 = VULKAN_SHA,
        )
        server, _ = ilp.install_from_archives(choice, _host(), install_dir, work_dir)
        return server.parent, calls

    def test_extracts_only_ggml_vulkan_dll(self, monkeypatch, tmp_path, enabled, logs):
        bin_dir, calls = self._run(monkeypatch, tmp_path, self.VULKAN_MEMBERS)
        assert (VULKAN_ASSET, VULKAN_SHA) in calls
        assert (bin_dir / "ggml-vulkan.dll").read_bytes() == b"vk-backend"
        assert (bin_dir / "ggml.dll").read_bytes() == b"cuda-ggml"
        assert (bin_dir / "ggml-base.dll").read_bytes() == b"cuda-ggml-base"
        assert (bin_dir / "ggml-cuda.dll").read_bytes() == b"cuda-backend"
        assert (bin_dir / "llama-server.exe").read_bytes() == b"server"

    def test_nested_member_path_is_flattened(self, monkeypatch, tmp_path, enabled, logs):
        bin_dir, _ = self._run(
            monkeypatch, tmp_path, {"build/bin/../ggml-vulkan.dll": b"vk-nested"}
        )
        assert (bin_dir / "ggml-vulkan.dll").read_bytes() == b"vk-nested"
        assert not (tmp_path / "ggml-vulkan.dll").exists()

    def test_verification_failure_fails_soft(self, monkeypatch, tmp_path, enabled, logs):
        bin_dir, _ = self._run(monkeypatch, tmp_path, self.VULKAN_MEMBERS, fail_vulkan = True)
        assert not (bin_dir / "ggml-vulkan.dll").exists()
        assert (bin_dir / "ggml-cuda.dll").read_bytes() == b"cuda-backend"
        assert any("could not install ggml-vulkan.dll" in line for line in logs)

    def test_archive_without_dll_fails_soft(self, monkeypatch, tmp_path, enabled, logs):
        bin_dir, _ = self._run(monkeypatch, tmp_path, {"ggml.dll": b"vk-ggml"})
        assert not (bin_dir / "ggml-vulkan.dll").exists()
        assert (bin_dir / "ggml.dll").read_bytes() == b"cuda-ggml"
        assert any("has no ggml-vulkan.dll" in line for line in logs)

    def test_disabled_at_install_time_skips_download(self, monkeypatch, tmp_path, logs):
        monkeypatch.delenv(ilp.COMPANION_VULKAN_ENV, raising = False)
        bin_dir, calls = self._run(monkeypatch, tmp_path, self.VULKAN_MEMBERS)
        assert [name for name, _ in calls] == [CUDA_ASSET]
        assert not (bin_dir / "ggml-vulkan.dll").exists()
