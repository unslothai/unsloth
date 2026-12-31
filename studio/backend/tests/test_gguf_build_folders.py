# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Q4_K_M/ and Q4_K_M-Paired/ in one repo are two builds, not one quant (#28958)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.inference.llama_cpp import _resolve_variant_gguf_files
from core.inference.local_model_resolver import _legacy_variant_aliases
from hub.services.models import deletion
from hub.utils import download_manifest, gguf
from hub.utils.download_manifest import ExpectedFile
from hub.utils.gguf_plan import resolve_variant_plan
from utils.models import model_config

REPO = "nokeepai/Qwen4-35B-A3B-Unbound-GGUF"
NAME = "Qwen4-35B-A3B-Unbound"


def _shards(folder: str) -> list[str]:
    return [f"{folder}/{NAME}-{folder}-0000{i}-of-00002.gguf" for i in (1, 2)]


def _family(folder: str) -> str:
    return f"{folder}/{NAME}-{folder}"


BUILDS = ("Q4_K_M-Paired", "Q4_K_M", "RCO-IQ3_XXS", "IQ3_XXS-Paired", "IQ3_XXS")
FILES = [name for folder in BUILDS for name in _shards(folder)]
SIBLINGS = [SimpleNamespace(rfilename = name, size = 100, lfs = None, blob_id = name) for name in FILES]


@pytest.mark.parametrize(
    "path, key",
    [
        (_shards("Q4_K_M-Paired")[0], _family("Q4_K_M-Paired")),
        (_shards("RCO-IQ3_XXS")[0], _family("RCO-IQ3_XXS")),
        ("Q4_K_M_STOCK/Ling-Q4_K_M_STOCK.gguf", "Q4_K_M_STOCK/Ling-Q4_K_M_STOCK"),
        ("Q4_K_M-Paired\\M-Q4_K_M-Paired.gguf", "Q4_K_M-Paired/M-Q4_K_M-Paired"),
        # Unchanged: the folder is the quant, repeats the whole file name, or is not in it.
        (_shards("Q4_K_M")[0], "Q4_K_M"),
        ("UD-Q4_K_XL/M-UD-Q4_K_XL-00001-of-00002.gguf", "UD-Q4_K_XL"),
        ("M-Instruct-Q6_K/M-Instruct-Q6_K-00001-of-00002.gguf", "Q6_K"),
        ("Q4_K_M-GGUF/M-Q4_K_M.gguf", "Q4_K_M"),
        ("IQ4_XS-3.53bpw/M-IQ4_XS-3.53bpw.gguf", "IQ4_XS-3.53bpw"),
        ("UD-Q2_K_MXFP4/M-UD-Q2_K_MXFP4.gguf", gguf.quant_token_with_bpw("M-UD-Q2_K_MXFP4.gguf")),
        ("M-Q4_K_M-Paired.gguf", "Q4_K_M"),
    ],
)
def test_a_folder_that_tags_the_quant_is_its_own_key(path, key):
    assert gguf.gguf_variant_key(path) == key
    assert model_config._gguf_variant_key(path) == key


@pytest.mark.parametrize("folder", BUILDS)
def test_each_build_downloads_and_loads_its_own_files(folder):
    key = gguf.gguf_variant_key(_shards(folder)[0])
    assert resolve_variant_plan(SIBLINGS, key, REPO).main_filenames == set(_shards(folder))
    main, extra = _resolve_variant_gguf_files(REPO, key, files = FILES)
    assert [main, *extra] == _shards(folder)


def test_the_hub_listing_has_a_row_per_build():
    grouped = gguf.group_gguf_variant_files((name, 100) for name in FILES)
    assert {key: first for key, (first, _size) in grouped.items()} == {
        _family("Q4_K_M-Paired"): _shards("Q4_K_M-Paired")[0],
        "Q4_K_M": _shards("Q4_K_M")[0],
        _family("RCO-IQ3_XXS"): _shards("RCO-IQ3_XXS")[0],
        _family("IQ3_XXS-Paired"): _shards("IQ3_XXS-Paired")[0],
        "IQ3_XXS": _shards("IQ3_XXS")[0],
    }


def test_the_default_is_the_plain_build():
    assert gguf.pick_best_gguf(FILES) == _shards("Q4_K_M")[0]
    assert gguf.pick_best_gguf(_shards("Q4_K_M-Paired")) == _shards("Q4_K_M-Paired")[0]


def test_an_old_name_still_reaches_the_only_build():
    tagged = [
        SimpleNamespace(quant = _family(folder), filename = _shards(folder)[0])
        for folder in ("Q4_K_M-Paired", "RCO-IQ3_XXS", "IQ3_XXS-Paired")
    ]
    assert dict(_legacy_variant_aliases(tagged)) == {"q4_k_m": _family("Q4_K_M-Paired")}
    plain = SimpleNamespace(quant = "Q4_K_M", filename = _shards("Q4_K_M")[0])
    assert dict(_legacy_variant_aliases([*tagged, plain])) == {}


def _record(folder: str, variant: str, cache) -> None:
    files = [ExpectedFile(path = name, size = 1) for name in (*_shards(folder), "mmproj-BF16.gguf")]
    assert download_manifest.write_manifest(
        "model", REPO, variant, files, "http", hub_cache = cache, commit_hash = "a" * 40
    )


def _recorded(cache) -> set[str]:
    return {
        variant
        for variant, _path in download_manifest.iter_variant_manifests(
            "model", REPO, hub_cache = cache
        )
    }


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setattr("hub.utils.state_dir.state_root", lambda *a, **k: tmp_path / "state")
    monkeypatch.setattr(download_manifest, "state_root", lambda *a, **k: tmp_path / "state")
    cache = tmp_path / "hub"
    cache.mkdir()
    return cache


def test_an_old_record_moves_to_its_build(state):
    _record("Q4_K_M-Paired", "Q4_K_M", state)
    download_manifest.write_cancel_marker("model", REPO, "Q4_K_M", "xet", hub_cache = state)

    assert download_manifest.rekey_own_build_state() == 1
    assert download_manifest.rekey_own_build_state() == 0

    own = _family("Q4_K_M-Paired")
    assert _recorded(state) == {own}
    manifest = download_manifest.read_manifest("model", REPO, own, hub_cache = state)
    assert [file.path for file in manifest.expected_files][:2] == _shards("Q4_K_M-Paired")
    assert not download_manifest.has_cancel_marker("model", REPO, "Q4_K_M", hub_cache = state)
    assert (
        download_manifest.read_cancel_marker_transport("model", REPO, own, hub_cache = state) == "xet"
    )


def test_a_newer_record_of_the_build_wins(state):
    _record("Q4_K_M-Paired", "Q4_K_M", state)
    own = _family("Q4_K_M-Paired")
    files = [ExpectedFile(path = name, size = 2) for name in _shards("Q4_K_M-Paired")]
    download_manifest.write_manifest("model", REPO, own, files, "http", hub_cache = state)

    assert download_manifest.rekey_own_build_state() == 1
    manifest = download_manifest.read_manifest("model", REPO, own, hub_cache = state)
    assert {file.size for file in manifest.expected_files} == {2}


@pytest.mark.parametrize("folder, variant", [("Q4_K_M", "Q4_K_M"), ("Q4_K_M-Paired", "Q8_0")])
def test_other_records_stay(state, folder, variant):
    _record(folder, variant, state)
    assert download_manifest.rekey_own_build_state() == 0
    assert _recorded(state) == {variant}


@pytest.mark.parametrize("variant", [_family("Q4_K_M-Paired"), "Q4_K_M-Paired"])
def test_deleting_a_build_removes_only_its_empty_folder(tmp_path, variant):
    snapshot = tmp_path / "snapshots" / ("a" * 40)
    for folder in ("Q4_K_M", "Q4_K_M-Paired"):
        (snapshot / folder).mkdir(parents = True)
    repo = SimpleNamespace(repo_path = tmp_path)
    assert deletion._remove_empty_variant_dirs([repo], variant) == (1, [])
    assert [path.name for path in snapshot.iterdir()] == ["Q4_K_M"]
