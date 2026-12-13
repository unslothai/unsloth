# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest
from fastapi import HTTPException

pq = pytest.importorskip("pyarrow.parquet")
pa = pytest.importorskip("pyarrow")
pytest.importorskip("datasets")

from hub.schemas.datasets import CheckFormatRequest
from hub.services.datasets import formatting
from hub.utils import dataset_cache, hf_cache_state

REPO = "org/chat"
FILES = {
    "train_sft": "data/train_sft-00000-of-00001.parquet",
    "test_sft": "data/test_sft-00000-of-00001.parquet",
    "train_gen": "data/train_gen-00000-of-00001.parquet",
    "test_gen": "data/test_gen-00000-of-00001.parquet",
    "holdout": "data/unlabeled.parquet",
}


@pytest.fixture
def cached_repo(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    hub = tmp_path / "hub"
    repo_dir = hub / "datasets--org--chat"
    snapshot = repo_dir / "snapshots" / ("a" * 40)
    (snapshot / "data").mkdir(parents = True)
    card = ["---", "configs:", "- config_name: default", "  data_files:"]
    for split, path in FILES.items():
        card += [f"  - split: {split}", f"    path: {path}"]
        pq.write_table(
            pa.table({"text": [f"{split} row {i}" for i in range(3)]}),
            snapshot / path,
        )
    (snapshot / "README.md").write_text("\n".join(card + ["---", ""]), encoding = "utf-8")
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda *a, **k: [hub])
    return repo_dir


def _check_format_rows(repo_dir, split):
    response = formatting.check_format_response(
        CheckFormatRequest(
            dataset_name = REPO,
            train_split = split,
            prefer_local_cache = True,
            local_path = str(repo_dir),
        )
    )
    return [row["text"] for row in response.preview_samples]


def _token_preview_rows(repo_dir, split):
    from models.training import TokenPreviewRequest
    from routes import training as training_routes

    rows = training_routes._token_preview_rows(
        TokenPreviewRequest(
            model_name = "unsloth/Qwen3-0.6B",
            dataset_name = REPO,
            train_split = split,
            dataset_local_path = str(repo_dir),
            dataset_known_cached = True,
        ),
        None,
    )
    return [row["text"] for row in rows]


@pytest.mark.parametrize("split", list(FILES))
def test_cached_preview_reads_the_selected_split(cached_repo, tmp_path, split):
    expected = [f"{split} row {i}" for i in range(3)]

    assert _check_format_rows(cached_repo, split) == expected
    assert _token_preview_rows(cached_repo, split) == expected
    assert not list((tmp_path / "studio").rglob("*.arrow"))
    trained = dataset_cache.load_cached_hf_dataset(
        REPO, str(cached_repo), subset = None, split = split
    )["text"]
    assert trained == expected


def test_cached_preview_of_an_unknown_split_is_a_cache_miss(cached_repo):
    with pytest.raises(HTTPException) as exc:
        _check_format_rows(cached_repo, "validation")

    assert exc.value.status_code == 404
    assert exc.value.detail["code"] == "dataset_local_cache_miss"


@pytest.mark.parametrize(
    "split, expected",
    [
        ("train_sft[1:]", ["train_sft row 1", "train_sft row 2"]),
        (
            "test_sft+train_sft",
            ["test_sft row 0", "test_sft row 1", "test_sft row 2", "train_sft row 0"],
        ),
    ],
)
def test_cached_preview_caps_a_split_expression(cached_repo, split, expected):
    rows, _ = formatting.load_preview_slice(
        CheckFormatRequest(
            dataset_name = REPO,
            train_split = split,
            prefer_local_cache = True,
            local_path = str(cached_repo),
        ),
        None,
        4,
    )

    assert rows["text"] == expected


@pytest.mark.parametrize("subset", ["en", "en_long"])
@pytest.mark.parametrize("split", ["train", "train_sft"])
def test_cached_preview_reads_the_selected_subset(cached_repo, tmp_path, subset, split):
    snapshot = cached_repo / "snapshots" / ("a" * 40)
    card = ["---", "configs:"]
    for config in ("en", "en_long"):
        card += [f"- config_name: {config}", "  data_files:"]
        for name in ("train", "train_sft"):
            path = f"{config}/{name}.parquet"
            card += [f"  - split: {name}", f"    path: {path}"]
            (snapshot / config).mkdir(exist_ok = True)
            pq.write_table(pa.table({"text": [f"{config} {name}"]}), snapshot / path)
    (snapshot / "README.md").write_text("\n".join(card + ["---", ""]), encoding = "utf-8")

    rows, _ = formatting.load_preview_slice(
        CheckFormatRequest(
            dataset_name = REPO,
            subset = subset,
            train_split = split,
            prefer_local_cache = True,
            local_path = str(cached_repo),
        ),
        None,
        2,
    )

    assert rows["text"] == [f"{subset} {split}"]
    assert not list((tmp_path / "studio").rglob("*.arrow"))
