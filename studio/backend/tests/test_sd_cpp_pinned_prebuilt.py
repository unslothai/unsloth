# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The pinned sd.cpp prebuilt against what is keyed on it: every tag allowlist in sd_cpp_args must
name DEFAULT_TAG (a pin bump that forgets one silently turns its feature off), and the shipped asset
list must carry the per-GPU-family CUDA bundles of the pinned release, so the family pick works even
when the releases API is rate limited. CPU only: no network, every host fact is monkeypatched."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import install_sd_cpp_prebuilt as sdmod  # noqa: E402
from core.inference import sd_cpp_args  # noqa: E402

TAG = sdmod.DEFAULT_TAG

# The CUDA rows of the pinned release's sd-prebuilt-manifest.json (its sha256 is in
# PINNED_RELEASE_ASSETS): (os, runtime_line, coverage_class) -> (rank, supported_sms, min, max, ptx).
_ROWS = {
    ("linux", "cuda12", "portable"): (
        30,
        ["70", "75", "80", "86", "89", "90", "100", "103", "120"],
        70,
        120,
        ["100"],
    ),
    ("linux", "cuda12", "older"): (10, ["70", "75", "80", "86", "89"], 70, 89, ["89"]),
    ("linux", "cuda12", "newer"): (20, ["86", "89", "90", "100", "103", "120"], 86, 120, ["100"]),
    ("linux", "cuda13", "portable"): (
        60,
        ["75", "80", "86", "89", "90", "100", "103", "120"],
        75,
        120,
        ["100"],
    ),
    ("linux", "cuda13", "older"): (40, ["75", "80", "86", "89"], 75, 89, ["89"]),
    ("linux", "cuda13", "newer"): (50, ["86", "89", "90", "100", "103", "120"], 86, 120, ["100"]),
}
_ROWS.update({("windows",) + k[1:]: v for k, v in list(_ROWS.items())})


def _asset(os_: str, line: str, klass: str) -> str:
    if klass == "portable":
        if os_ == "linux":
            return f"sd-{TAG}-bin-Linux-Ubuntu-22.04-x86_64-{line}.zip"
        return f"sd-{TAG}-bin-win-{line}-x64.zip"
    return f"sd-{TAG}-{os_}-x64-{line}-{klass}.{'tar.gz' if os_ == 'linux' else 'zip'}"


def _manifest() -> dict:
    assets = []
    for (os_, line, klass), (rank, sms, lo, hi, ptx) in _ROWS.items():
        assets.append(
            {
                "name": _asset(os_, line, klass),
                "backend": "cuda",
                "os": os_,
                "arch": "x64",
                "runtime_line": line,
                "coverage_class": klass,
                "rank": rank,
                "supported_sms": sms,
                "min_sm": lo,
                "max_sm": hi,
                "ptx_sms": ptx,
            }
        )
    return {"schema": 1, "tag": TAG, "assets": assets}


_FEATURES = {
    "metal_implicit_gemm_conv": "9455ee1",
    "vulkan_pageable_offload": "6bc0f39",
    "vae_attn_chunked": "e027360",
}


@pytest.mark.parametrize("feature", sorted(_FEATURES))
def test_release_features_hold_for_the_pin_and_every_later_release(tmp_path, feature):
    """A feature that is off for the pinned prebuilt turns off on every fresh install."""

    def has(tag):
        d = tmp_path / (tag or "bare")
        d.mkdir()
        if tag:
            (d / sd_cpp_args._INSTALL_RECORD).write_text(f'{{"tag": "{tag}"}}', encoding = "utf-8")
        (d / "sd-cli").write_text("", encoding = "utf-8")
        return getattr(sd_cpp_args, feature)(str(d / "sd-cli"))

    first, releases = _FEATURES[feature], sd_cpp_args._FORK_982_RELEASES
    sd_cpp_args._installed_sd_cpp_tag.cache_clear()
    try:
        assert has(TAG) is True
        assert has("master-982-0518b34-u1cffa3d") is True  # published after the last listed one
        assert has("master-982-0518b34-u0123456") is True  # a release nobody has listed
        assert has("master-1100-0123456-u0123456") is True
        assert [r for r in releases if has(f"master-982-0518b34-u{r}")] == list(
            releases[releases.index(first) :]
        )
        # Older bases, upstream's own builds and binaries without an install record.
        assert has("master-968-8cd731e-ubdb47d1") is False
        assert has("master-1100-0123456") is False
        assert has(None) is False
        assert getattr(sd_cpp_args, feature)(None) is False
    finally:
        sd_cpp_args._installed_sd_cpp_tag.cache_clear()


def test_the_shipped_asset_list_carries_every_cuda_family_bundle():
    shipped = set(sdmod.PINNED_RELEASE_ASSETS[TAG])
    want = {_asset(*key) for key in _ROWS}
    assert want <= shipped, sorted(want - shipped)
    assert sdmod.SD_MANIFEST_ASSET in shipped
    # No family bundle is in the shipped list that the manifest rows above do not describe.
    family = {n for n in shipped if re.search(r"-x64-cuda\d+-(older|newer)\.", n)}
    assert family == {_asset(*key) for key in _ROWS if key[2] != "portable"}
    assert all(re.fullmatch(r"[0-9a-f]{64}", d) for d in sdmod.PINNED_RELEASE_ASSETS[TAG].values())


def _route(
    monkeypatch,
    sms,
    *,
    system = "Linux",
    machine = "x86_64",
    drop = (),
    manifest = "real",
):
    release = sdmod._pinned_release_offline(sdmod.DEFAULT_REPO, TAG)
    assert release is not None
    release["assets"] = [a for a in release["assets"] if a["name"] not in drop]
    monkeypatch.setattr(sdmod, "_fetch_release", lambda *a, **k: release)
    monkeypatch.setattr(
        sdmod, "_fetch_manifest", lambda rel, **k: _manifest() if manifest == "real" else manifest
    )
    monkeypatch.setattr(sdmod, "host_cuda_sms", lambda: (list(sms), list(sms)))
    monkeypatch.setattr(sdmod.platform, "system", lambda: system)
    monkeypatch.setattr(sdmod.platform, "machine", lambda: machine)


def _chosen(major):
    _rel, chosen = sdmod._resolve_repo_asset(
        sdmod.DEFAULT_REPO, TAG, "cuda", None, allow_latest = False, cuda_major = major
    )
    return chosen


@pytest.mark.parametrize(
    "system, machine, os_", [("Linux", "x86_64", "linux"), ("Windows", "AMD64", "windows")]
)
@pytest.mark.parametrize("major", ["12", "13"])
@pytest.mark.parametrize(
    "sms, klass",
    [
        (["75"], "older"),  # T4
        (["86"], "older"),  # RTX 30: in both families, the tighter one wins
        (["89"], "older"),  # L4, RTX 40
        (["90"], "newer"),  # H100
        (["100"], "newer"),  # B200
        (["120"], "newer"),  # RTX 50
        (["75", "120"], "portable"),  # a mix no family covers
        ([], "portable"),  # unknown compute capability
    ],
)
def test_the_pin_installs_the_family_bundle_for_the_detected_gpu(
    monkeypatch, system, machine, os_, major, sms, klass
):
    _route(monkeypatch, sms, system = system, machine = machine)
    assert _chosen(major) == _asset(os_, f"cuda{major}", klass)


@pytest.mark.parametrize("major", ["12", "13"])
def test_a_family_bundle_missing_from_the_pin_falls_back_to_the_single_bundle(monkeypatch, major):
    line = f"cuda{major}"
    _route(monkeypatch, ["90"], drop = {_asset("linux", line, "newer")})
    assert _chosen(major) == _asset("linux", line, "portable")


def test_every_family_bundle_missing_falls_back_to_the_single_bundle(monkeypatch):
    families = {_asset(*k) for k in _ROWS if k[2] != "portable"}
    _route(monkeypatch, ["89"], drop = families, system = "Windows", machine = "AMD64")
    assert _chosen("12") == _asset("windows", "cuda12", "portable")


def test_an_unreadable_manifest_falls_back_to_the_single_bundle(monkeypatch):
    _route(monkeypatch, ["75"], manifest = None)
    assert _chosen("12") == _asset("linux", "cuda12", "portable")


def test_a_card_no_bundle_serves_keeps_the_single_bundle(monkeypatch):
    _route(monkeypatch, ["61"])  # Pascal: below every family and every PTX
    assert _chosen("12") == _asset("linux", "cuda12", "portable")
