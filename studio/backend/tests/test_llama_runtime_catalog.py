# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Curated runtime catalog parser and eligibility (synthetic assets only)."""

import copy
import json

import pytest


def _manifest():
    return {
        "schema": 1,
        "version": 1,
        "distributions": [
            {
                "id": "sample",
                "name": "Sample fork",
                "publisher": "Sample",
                "homepage": "https://github.com/example/sample",
                "license": "MIT",
                "format_notes": ["Example qualification only"],
                "source_note": "Synthetic test",
                "releases": [
                    {
                        "key": "sample-r1-win-x64-vulkan",
                        "source_revision": "a" * 40,
                        "tag": "r1",
                        "reviewed_sequence": 1,
                        "platform": "windows",
                        "architecture": "x64",
                        "accelerator": "vulkan",
                        "device_families": ["gfx1101"],
                        "executable": "bin/llama-server.exe",
                        "qualification": {
                            "evidence": "Synthetic evidence reference",
                            "protocol_verified": True,
                            "driver": "Synthetic driver",
                            "formats": ["Q4_K_M"],
                            "graphs": ["llama"],
                        },
                        "artifacts": [
                            {
                                "kind": "primary",
                                "repository": "example/sample",
                                "asset_id": "123",
                                "filename": "sample-r1.zip",
                                "url": "https://github.com/example/sample/releases/download/r1/sample-r1.zip",
                                "redirect_hosts": ["release-assets.githubusercontent.com"],
                                "size_bytes": 1024,
                                "sha256": "b" * 64,
                                "archive_prefix": "",
                                "expanded_size_bytes": 4,
                                "files": [
                                    {
                                        "path": "bin/llama-server.exe",
                                        "size_bytes": 4,
                                        "sha256": "c" * 64,
                                    }
                                ],
                                "provenance": "Synthetic approved digest",
                            }
                        ],
                    }
                ],
            }
        ],
    }


def _release(manifest):
    return manifest["distributions"][0]["releases"][0]


def _parse(manifest):
    from utils.prebuilt import runtime_catalog
    return runtime_catalog.parse_catalog(json.dumps(manifest))


def test_bundled_catalog_lists_useful_forks_without_unverified_downloads():
    from utils.prebuilt import runtime_catalog

    catalog = runtime_catalog.load_bundled_catalog()
    assert {item.id for item in catalog.distributions} == {
        "prismml",
        "rdna-boosts",
        "neutrino2-vulkan",
        "dory2",
    }
    prism = next(item for item in catalog.distributions if item.id == "prismml")
    assert {r.accelerator for r in prism.releases} == {"vulkan", "hip"}
    assert all(r.qualification.native is not None for r in prism.releases)
    assert all(not item.releases for item in catalog.distributions if item.id != "prismml")
    rows = runtime_catalog.catalog_options(
        catalog, platform = "windows", architecture = "x64", accelerators = {"vulkan"}
    )
    assert {row["status"] for row in rows} == {
        "informational",
        "awaiting_device_validation",
        "unavailable",
    }
    assert not any(row["status"] == "eligible" for row in rows)


def test_qualified_release_is_filtered_by_host_and_exact_device():
    from utils.prebuilt import runtime_catalog

    catalog = _parse(_manifest())
    release = catalog.distributions[0].releases[0]
    assert release.artifacts[0].sha256 == "b" * 64
    assert release.executable == "bin/llama-server.exe"
    cases = [
        ("windows", "x64", {"vulkan"}, None, "awaiting_device_validation"),
        ("windows", "x64", {"vulkan"}, {"gfx1101"}, "eligible"),
        ("windows", "x64", {"vulkan"}, {"gfx1200"}, "unavailable"),
        ("linux", "x64", {"vulkan"}, {"gfx1101"}, "unavailable"),
        ("windows", "arm64", {"vulkan"}, {"gfx1101"}, "unavailable"),
        ("windows", "x64", {"hip"}, {"gfx1101"}, "unavailable"),
    ]
    for platform, architecture, accelerators, families, expected in cases:
        rows = runtime_catalog.catalog_options(
            catalog,
            platform = platform,
            architecture = architecture,
            accelerators = accelerators,
            device_families = families,
        )
        assert rows[0]["status"] == expected


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sha256", ""),
        ("sha256", "g" * 64),
        ("size_bytes", 0),
        ("size_bytes", True),
        ("filename", "../sample.zip"),
        ("filename", "CON.zip"),
        ("url", "http://github.com/example/sample/releases/download/r1/sample-r1.zip"),
        ("url", "https://evil.example/sample-r1.zip"),
        ("url", "https://github.com/example/other/releases/download/r1/sample-r1.zip"),
        ("url", "https://user@github.com/example/sample/releases/download/r1/sample-r1.zip"),
        ("redirect_hosts", ["evil.example"]),
        ("archive_prefix", "../escape"),
        ("provenance", ""),
    ],
)
def test_artifact_metadata_fails_closed(field, value):
    manifest = _manifest()
    _release(manifest)["artifacts"][0][field] = value
    with pytest.raises(ValueError, match = "catalog"):
        _parse(manifest)


def test_duplicate_releases_and_changed_digest_under_same_asset_fail_closed():
    manifest = _manifest()
    duplicate = copy.deepcopy(_release(manifest))
    duplicate["key"] = "same-release-different-key"
    manifest["distributions"][0]["releases"].append(duplicate)
    with pytest.raises(ValueError, match = "catalog"):
        _parse(manifest)

    duplicate["tag"] = "r2"
    duplicate["reviewed_sequence"] = 2
    duplicate["source_revision"] = "c" * 40
    duplicate["artifacts"][0]["url"] = (
        "https://github.com/example/sample/releases/download/r2/sample-r1.zip"
    )
    duplicate["artifacts"][0]["sha256"] = "d" * 64
    with pytest.raises(ValueError, match = "catalog"):
        _parse(manifest)


def test_unqualified_or_invalid_release_cannot_be_installable():
    manifest = _manifest()
    _release(manifest)["qualification"]["protocol_verified"] = False
    with pytest.raises(ValueError, match = "catalog"):
        _parse(manifest)

    manifest = _manifest()
    _release(manifest)["executable"] = "../llama-server.exe"
    with pytest.raises(ValueError, match = "catalog"):
        _parse(manifest)


def test_catalog_rejects_duplicate_json_keys_and_unknown_fields():
    from utils.prebuilt import runtime_catalog

    with pytest.raises(ValueError, match = "catalog"):
        runtime_catalog.parse_catalog('{"schema":1,"schema":2,"version":1,"distributions":[]}')
    manifest = _manifest()
    _release(manifest)["artifacts"][0]["unreviewed_script"] = "run anything"
    with pytest.raises(ValueError, match = "catalog"):
        _parse(manifest)


def test_bundled_catalog_is_explicitly_packaged_in_studio():
    from pathlib import Path

    tomllib = pytest.importorskip("tomllib")

    root = Path(__file__).resolve().parents[3]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding = "utf-8"))
    package_data = config["tool"]["setuptools"]["package-data"]["studio"]
    assert "backend/utils/prebuilt/runtime_catalog.json" in package_data


@pytest.mark.parametrize(
    "mutate",
    [
        lambda a: a.pop("files"),
        lambda a: a.update(expanded_size_bytes = 5),
        lambda a: a["files"][0].update(path = "bin/../llama-server.exe"),
        lambda a: a["files"][0].update(path = "bin/COM\u00b9.exe"),
        lambda a: a["files"][0].update(path = "bin/llama-server.exe:stream"),
        lambda a: a["files"][0].update(sha256 = "bad"),
        lambda a: a["files"][0].update(path = "bin/other.exe"),
        lambda a: a["files"][0].update(path = "bin/setup.ps1"),
        lambda a: a["files"].append(dict(a["files"][0], path = "BIN/LLAMA-SERVER.EXE")),
    ],
)
def test_exact_reviewed_archive_layout_is_mandatory(mutate):
    manifest = _manifest()
    mutate(_release(manifest)["artifacts"][0])
    with pytest.raises(ValueError, match = "catalog"):
        _parse(manifest)


def test_exact_artifact_file_metadata_is_retained():
    artifact = _parse(_manifest()).distributions[0].releases[0].artifacts[0]
    assert artifact.expanded_size_bytes == 4
    assert [(f.path, f.size_bytes, f.sha256) for f in artifact.files] == [
        ("bin/llama-server.exe", 4, "c" * 64)
    ]
