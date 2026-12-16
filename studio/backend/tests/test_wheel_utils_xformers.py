# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""wheel_utils must resolve a CUDA-matched xFormers wheel on Windows, not fall back to unpinned pip."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from utils import wheel_utils  # noqa: E402


def _env(**overrides) -> dict[str, str]:
    env = {
        "python_tag": "cp313",
        "torch_mm": "2.10",
        "torch_version": "2.10.0+cu130",
        "cuda_version": "13.0",
        "cuda_major": "13",
        "hip_version": "",
        "cxx11abi": "TRUE",
        "platform_tag": "win_amd64",
    }
    env.update(overrides)
    return env


class TestWheelPlatformTag:
    def test_windows_x64_emits_win_amd64(self, monkeypatch):
        monkeypatch.setattr(wheel_utils.sys, "platform", "win32")
        monkeypatch.setattr(wheel_utils.platform, "machine", lambda: "AMD64")
        assert wheel_utils.wheel_platform_tag() == "win_amd64"

    def test_windows_on_arm_is_named_but_has_no_xformers_wheel(self, monkeypatch):
        """NVIDIA publishes win_arm64 CUDA torch and flash-attn, so the tag is named; xFormers still has no win_arm64 asset."""
        monkeypatch.setattr(wheel_utils.sys, "platform", "win32")
        monkeypatch.setattr(wheel_utils.platform, "machine", lambda: "ARM64")
        assert wheel_utils.wheel_platform_tag() == "win_arm64"
        env = {
            "platform_tag": "win_arm64",
            "torch_version": "2.14.0+cu134",
            "cuda_version": "13.4",
        }
        assert wheel_utils.xformers_wheel_url(env) is None

    @pytest.mark.parametrize(
        ("machine", "expected"),
        [("x86_64", "linux_x86_64"), ("aarch64", "linux_aarch64")],
    )
    def test_linux_tags_are_unchanged(self, monkeypatch, machine, expected):
        monkeypatch.setattr(wheel_utils.sys, "platform", "linux")
        monkeypatch.setattr(wheel_utils.platform, "machine", lambda: machine)
        assert wheel_utils.wheel_platform_tag() == expected

    def test_macos_still_has_no_wheel(self, monkeypatch):
        monkeypatch.setattr(wheel_utils.sys, "platform", "darwin")
        monkeypatch.setattr(wheel_utils.platform, "machine", lambda: "arm64")
        assert wheel_utils.wheel_platform_tag() is None

    def test_probe_stays_linux_only_by_default(self, monkeypatch):
        """flash-attn, causal-conv1d and mamba-ssm ship no win_amd64 assets, so existing callers
        must keep getting None on Windows even though the platform tag now resolves."""
        monkeypatch.setattr(wheel_utils, "wheel_platform_tag", lambda: "win_amd64")
        assert wheel_utils.probe_torch_wheel_env() is None
        assert wheel_utils.probe_torch_wheel_env(timeout = 5) is None


class TestXformersCudaFamily:
    @pytest.mark.parametrize(
        ("cuda_version", "expected"),
        [
            ("13.0", "cu130"),
            ("12.8", "cu128"),
            ("12.6", "cu126"),
            ("12.9", "cu129"),
            ("11.8", "cu118"),
        ],
    )
    def test_maps_torch_cuda_to_the_index_leaf(self, cuda_version, expected):
        assert wheel_utils.xformers_cuda_family(cuda_version) == expected

    @pytest.mark.parametrize("value", ["", None, "rocm6.4", "abc"])
    def test_non_cuda_builds_have_no_family(self, value):
        assert wheel_utils.xformers_cuda_family(value) is None


class TestXformersWheelUrl:
    @pytest.mark.parametrize(
        ("torch_version", "cuda_version", "expected_family", "expected_version"),
        [
            ("2.10.0+cu130", "13.0", "cu130", "0.0.34"),
            ("2.10.0+cu128", "12.8", "cu128", "0.0.34"),
            ("2.10.0+cu126", "12.6", "cu126", "0.0.34"),
            ("2.9.1+cu130", "13.0", "cu130", "0.0.33.post2"),
            ("2.9.0+cu128", "12.8", "cu128", "0.0.33.post1"),
            ("2.8.0+cu129", "12.9", "cu129", "0.0.32.post2"),
        ],
    )
    def test_windows_url_matches_the_resident_cuda_build(
        self, torch_version, cuda_version, expected_family, expected_version
    ):
        url = wheel_utils.xformers_wheel_url(
            _env(torch_version = torch_version, cuda_version = cuda_version)
        )
        assert url == (
            f"https://download.pytorch.org/whl/{expected_family}"
            f"/xformers-{expected_version}-cp39-abi3-win_amd64.whl"
        )

    def test_linux_keeps_its_own_platform_leaf(self):
        url = wheel_utils.xformers_wheel_url(_env(platform_tag = "linux_x86_64"))
        assert url == (
            "https://download.pytorch.org/whl/cu130"
            "/xformers-0.0.34-cp39-abi3-manylinux_2_28_x86_64.whl"
        )

    def test_url_is_interpreter_independent(self):
        """xformers 0.0.31..0.0.34 ship one cp39-abi3 wheel, so no interpreter may leak into the
        URL; 0.0.30 and earlier had per-cpXY wheels (why torch 2.7.0 is not in the matrix)."""
        urls = {
            wheel_utils.xformers_wheel_url(_env(python_tag = tag))
            for tag in ("cp39", "cp310", "cp311", "cp312", "cp313", "cp314")
        }
        assert len(urls) == 1 and None not in urls

    @pytest.mark.parametrize(
        ("torch_version", "cuda_version", "why"),
        [
            ("2.8.0+cu130", "13.0", "no cu130 xFormers build exists for torch 2.8"),
            ("2.7.0+cu128", "12.8", "xFormers 0.0.30 predates abi3 and stops at cp312"),
            (
                "2.9.0+cu118",
                "11.8",
                "cu118 stops before the abi3 switch, so its wheels "
                "are per-interpreter and unnameable here",
            ),
            ("2.10.0+cu124", "12.4", "cu124 stopped at xFormers 0.0.29"),
            (
                "2.11.0+cu124",
                "12.4",
                "cu124 stopped at xFormers 0.0.29, so the stable-ABI era does not rescue it",
            ),
            ("2.10.0.dev20260101+cu130", "13.0", "a nightly torch has no matching wheel"),
            ("2.6.0+cu126", "12.6", "below the oldest row"),
        ],
    )
    def test_unmatched_pairs_resolve_to_nothing(self, torch_version, cuda_version, why):
        """The whole point: no match must mean "install nothing", never "install the
        closest thing" -- a neighbouring CUDA family is exactly the reported bug."""
        assert (
            wheel_utils.xformers_wheel_url(
                _env(torch_version = torch_version, cuda_version = cuda_version)
            )
            is None
        ), why

    @pytest.mark.parametrize(
        "overrides",
        [
            {"cuda_version": "", "cuda_major": ""},
            {"platform_tag": "linux_aarch64"},  # no aarch64 xFormers wheels
            {"platform_tag": ""},
            {"torch_version": ""},
        ],
    )
    def test_missing_inputs_resolve_to_nothing(self, overrides):
        assert wheel_utils.xformers_wheel_url(_env(**overrides)) is None

    def test_none_env_is_tolerated(self):
        assert wheel_utils.xformers_wheel_url(None) is None


def test_flash_attn_resolution_is_untouched():
    """Both resolvers share the env dict; the two new keys must not change any flash-attn URL."""
    env = _env(platform_tag = "linux_x86_64", python_tag = "cp312", cuda_major = "12")
    assert wheel_utils.flash_attn_wheel_url(env) == (
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.1"
        "/flash_attn-2.8.1+cu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
    )


def test_filename_python_tag_is_ranged_not_open_ended():
    """An unknown xFormers release must resolve to nothing: a guessed wheel tag gives 404 URLs."""
    assert wheel_utils.xformers_filename_python_tag("0.0.31.post1") == "cp39-abi3"
    assert wheel_utils.xformers_filename_python_tag("0.0.34") == "cp39-abi3"
    assert wheel_utils.xformers_filename_python_tag("0.0.35") == "py39-none"
    for unknown in ("0.0.30", "0.0.29.post3", "0.0.36", "0.1.0", "", "nonsense"):
        assert wheel_utils.xformers_filename_python_tag(unknown) is None, unknown


def test_every_matrix_version_has_a_known_filename_tag():
    for families in wheel_utils._XFORMERS_WHEEL_VERSIONS.values():
        for version in families.values():
            assert wheel_utils.xformers_filename_python_tag(version) is not None, version


@pytest.mark.parametrize("platform_tag", ["win_amd64", "linux_x86_64"])
def test_every_url_the_matrix_can_produce_is_live(platform_tag):
    """The matrix is hand-maintained, so only a live request proves a row is real: a 404 fails that
    row, a network outage skips, matching tests/version_compat/_fetch.py."""
    import urllib.error
    import urllib.request

    cuda_for_family = {"cu126": "12.6", "cu128": "12.8", "cu129": "12.9", "cu130": "13.0"}
    urls: set[str] = set()
    for release, families in wheel_utils._XFORMERS_WHEEL_VERSIONS.items():
        for family, _version in families.items():
            assert family in cuda_for_family, f"unmapped CUDA family {family}"
            for python_tag in ("cp39", "cp310", "cp311", "cp312", "cp313", "cp314"):
                url = wheel_utils.xformers_wheel_url(
                    _env(
                        torch_version = f"{release}+{family}",
                        cuda_version = cuda_for_family[family],
                        python_tag = python_tag,
                        platform_tag = platform_tag,
                    )
                )
                if url is not None:
                    urls.add(url)
    assert urls, "the matrix produced no URLs at all"

    dead = []
    for url in sorted(urls):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method = "HEAD"), timeout = 30):
                pass
        except urllib.error.HTTPError as exc:
            # Only a 404 means a missing wheel; 403/429/5xx are CDN noise.
            if exc.code == 404:
                dead.append(f"{exc.code} {url}")
            else:
                pytest.skip(f"download.pytorch.org returned {exc.code} for {url}")
        except (urllib.error.URLError, TimeoutError) as exc:
            pytest.skip(f"download.pytorch.org unreachable: {exc}")
    assert dead == [], "matrix rows pointing at wheels that do not exist:\n" + "\n".join(dead)


class TestStableAbiPatchReleases:
    """Supported torch patch releases resolve with no table row; exact-key matrices lag new releases."""

    @pytest.mark.parametrize(
        "torch_version",
        ["2.10.1+cu130", "2.11.1+cu130", "2.12.4+cu130", "2.14.0+cu130", "2.13.2+cu128"],
    )
    def test_a_patch_release_above_the_floor_resolves_to_the_stable_abi_wheel(self, torch_version):
        family = torch_version.split("+", 1)[1]
        cuda = {"cu126": "12.6", "cu128": "12.8", "cu130": "13.0"}[family]
        url = wheel_utils.xformers_wheel_url(_env(torch_version = torch_version, cuda_version = cuda))
        assert url is not None and "xformers-0.0.35-py39-none-win_amd64.whl" in url
        assert f"/{family}/" in url

    def test_an_exact_row_still_wins_over_the_fallback(self):
        # 2.10.0 is the last exact-pinned era release: it must keep resolving to 0.0.34.
        url = wheel_utils.xformers_wheel_url(
            _env(torch_version = "2.10.0+cu130", cuda_version = "13.0")
        )
        assert url is not None and "xformers-0.0.34-" in url

    @pytest.mark.parametrize(
        ("torch_version", "cuda_version", "why"),
        [
            ("2.9.2+cu130", "13.0", "below the floor there is no stable ABI to lean on"),
            ("2.11.0.dev20260101+cu130", "13.0", "a nightly is not a released torch"),
            ("2.12.0+cu124", "12.4", "cu124 publishes nothing in the stable-ABI era"),
        ],
    )
    def test_the_fallback_stays_bounded(self, torch_version, cuda_version, why):
        assert (
            wheel_utils.xformers_wheel_url(
                _env(torch_version = torch_version, cuda_version = cuda_version)
            )
            is None
        ), why


class TestPytorchMirror:
    def test_the_wheel_url_follows_the_configured_mirror(self, monkeypatch):
        monkeypatch.setenv("UNSLOTH_PYTORCH_MIRROR", "https://mirror.example/pytorch/whl/")
        url = wheel_utils.xformers_wheel_url(_env())
        assert url is not None
        assert url.startswith("https://mirror.example/pytorch/whl/cu130/xformers-")

    def test_a_query_token_mirror_keeps_its_token(self, monkeypatch):
        """Put the wheel path before the query string, or it lands inside the token value."""
        monkeypatch.setenv("UNSLOTH_PYTORCH_MIRROR", "https://mirror.example/whl?token=abc")
        url = wheel_utils.xformers_wheel_url(_env())
        assert url is not None
        assert url.startswith("https://mirror.example/whl/cu130/xformers-")
        assert url.endswith("?token=abc")

    def test_a_fragment_survives_the_join_too(self):
        assert (
            wheel_utils.join_wheel_url("https://m/whl#frag", "cu130/x.whl")
            == "https://m/whl/cu130/x.whl#frag"
        )
        assert wheel_utils.join_wheel_url("https://m/whl/", "cu130/x.whl") == (
            "https://m/whl/cu130/x.whl"
        )

    def test_the_default_is_unchanged_without_the_mirror(self, monkeypatch):
        monkeypatch.delenv("UNSLOTH_PYTORCH_MIRROR", raising = False)
        url = wheel_utils.xformers_wheel_url(_env())
        assert url is not None and url.startswith("https://download.pytorch.org/whl/cu130/")


@pytest.mark.parametrize("torch_version", ["2.14.0+cu130", "2.14.1+cu130"])
def test_torch_2_14_stays_on_the_compiled_0_0_35(torch_version):
    """0.0.36 is pure Python and needs MSLK, which has no torch 2.14 build, so 2.14 keeps 0.0.35."""
    from utils import wheel_utils

    release = torch_version.split("+", 1)[0]
    assert wheel_utils.xformers_wheel_version(release, "cu130") == "0.0.35"
    assert wheel_utils._XFORMERS_WHEEL_VERSIONS["2.14.0"]["cu130"] == "0.0.35"
