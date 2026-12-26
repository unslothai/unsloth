# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from contextlib import nullcontext
import io
import json
import time
import types

import pytest
from fastapi import HTTPException

pytest.importorskip("datasets")

from hub.schemas.datasets import CheckFormatRequest
from hub.services.datasets import formatting, row_counts
from hub.services.datasets.viewer_rows import (
    ViewerSplit,
    exact_rows,
    starts_with_row,
    viewer_split,
)

STRING = {"dtype": "string", "_type": "Value"}
INT = {"dtype": "int64", "_type": "Value"}
FLOAT = {"dtype": "float64", "_type": "Value"}
SHARDS = ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"]
CARD = {
    "configs": [
        {
            "config_name": "default",
            "data_files": [
                {"split": "train", "path": "data/train-*"},
                {"split": "test", "path": "data/test-*"},
            ],
        }
    ]
}


def _body(
    rows,
    features,
    total = None,
):
    return {
        "features": [{"name": name, "type": kind} for name, kind in features.items()],
        "rows": [{"row_idx": i, "row": row, "truncated_cells": []} for i, row in enumerate(rows)],
        "num_rows_total": len(rows) if total is None else total,
    }


ROWS = [{"instruction": f"q {i}", "input": "", "output": f"a {i}"} for i in range(10)]
FEATURES = {"instruction": STRING, "input": STRING, "output": STRING}


@pytest.fixture
def hub(monkeypatch):
    import httpx
    import huggingface_hub
    import pyarrow as pa
    import pyarrow.parquet as pq

    shard_bytes = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(ROWS), shard_bytes)
    state = types.SimpleNamespace(
        calls = [],
        files = [*SHARDS, "README.md"],
        card = CARD,
        sha = "c1",
        viewer_sha = "c1",
        status = 200,
        body = _body(ROWS, FEATURES, total = 500),
        shard_data = shard_bytes.getvalue(),
        range_status = 206,
        content_range = None,
        streamed = ROWS,
        info_delay = 0.0,
    )

    class FakeApi:
        def __init__(self, *args, **kwargs):
            pass

        def dataset_info(
            self,
            repo,
            token = None,
            timeout = None,
        ):
            state.calls.append(("info", token))
            time.sleep(state.info_delay)
            card = types.SimpleNamespace(to_dict = lambda: state.card) if state.card else None
            siblings = [types.SimpleNamespace(rfilename = name) for name in state.files]
            return types.SimpleNamespace(siblings = siblings, card_data = card, sha = state.sha)

        def list_repo_files(
            self,
            repo,
            repo_type = None,
            token = None,
        ):
            state.calls.append(("list", token))
            return state.files

    def fake_get(
        url,
        params = None,
        headers = None,
        timeout = None,
    ):
        assert url.endswith("/rows"), url
        state.calls.append(("rows", params["config"], params["split"], headers))
        return types.SimpleNamespace(
            status_code = state.status,
            headers = {"x-revision": state.viewer_sha},
            json = lambda: state.body,
        )

    def fake_stream(method, url, *, headers, timeout, follow_redirects):
        assert method == "GET"
        state.calls.append(("range", url, headers))
        size = int(headers["Range"].removeprefix("bytes=-"))
        length = len(state.shard_data)
        start = max(0, length - size)
        content_range = state.content_range or f"bytes {start}-{length - 1}/{length}"
        return nullcontext(
            httpx.Response(
                state.range_status,
                headers = {"Content-Range": content_range},
                content = state.shard_data[start:],
                request = httpx.Request(method, url),
            )
        )

    def fake_load(**kwargs):
        state.calls.append(("stream", kwargs.get("data_files")))
        return iter(state.streamed)

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(httpx, "stream", fake_stream)
    monkeypatch.setattr("datasets.load_dataset", fake_load)
    monkeypatch.setattr(row_counts, "start_hub_split_rows", lambda *a, **k: lambda: 500)
    monkeypatch.setattr(formatting, "refuse_unauthorized_dataset_preview", lambda *a, **k: None)
    monkeypatch.setattr(formatting, "_check_viewer_timeouts", 0, raising = False)
    monkeypatch.setattr(formatting, "_check_viewer_paused_until", 0.0, raising = False)
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_SERVER", "HF_ENDPOINT"):
        monkeypatch.delenv(var, raising = False)
    return state


def _check(token = "hf_x", **request):
    return formatting.check_format_response(
        CheckFormatRequest(dataset_name = "org/data", **request), token
    )


def _streamed(hub):
    return any(call[0] == "stream" for call in hub.calls)


def test_identical_viewer_rows_replace_the_stream(hub):
    response = _check()
    assert not _streamed(hub)
    assert ("rows", "default", "train", {"Authorization": "Bearer hf_x"}) in hub.calls
    _, shard_url, headers = next(call for call in hub.calls if call[0] == "range")
    assert shard_url.endswith(f"/resolve/c1/{SHARDS[0]}")
    assert headers["Authorization"] == "Bearer hf_x"
    assert headers["Range"] == "bytes=-524288"
    hub.calls.clear()
    hub.status = 503
    assert _check() == response
    assert _streamed(hub)
    assert response.detected_format == "alpaca" and response.total_rows == 500


@pytest.mark.parametrize(
    "change",
    [
        {"status": 401},
        {"viewer_sha": "older"},
        {"range_status": 200},
        {"range_status": 416},
        {"content_range": "bytes 0-100/200"},
        {"shard_data": b"not a Parquet footer"},
        {"files": [*SHARDS, "data.py"]},
        {
            "card": {
                **CARD,
                "dataset_info": {
                    "config_name": "b",
                    "features": [{"name": "x", "dtype": "not_a_type"}],
                },
            }
        },
        {"body": {"error": "not ready"}},
        {"body": _body(ROWS[:4], FEATURES, total = 500)},
        {"body": _body(ROWS, {**FEATURES, "output": {"_type": "Image"}}, total = 500)},
    ],
)
def test_any_doubt_streams_as_before(hub, change):
    for name, value in change.items():
        setattr(hub, name, value)
    assert [row["output"] for row in _check().preview_samples] == [r["output"] for r in ROWS]
    assert _streamed(hub)


@pytest.mark.parametrize("name", ["train.json", "train.jsonl", "rows.jsonl"])
def test_a_json_file_must_start_with_the_viewers_first_row(hub, monkeypatch, name):
    heads = [json.dumps(ROWS)[:200], json.dumps([{**ROWS[0], "output": "newer"}])]
    monkeypatch.setattr(formatting, "_repo_file_head", lambda *a: heads.pop(0))
    hub.files, hub.card = [name], None
    _check()
    assert not _streamed(hub)
    _check()
    assert _streamed(hub)


def test_format_preview_stays_in_the_first_shard(hub, tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    first_shard = tmp_path / "first.parquet"
    later_shard = tmp_path / "later.parquet"
    first = pa.Table.from_pylist(ROWS[:1])
    # Parquet metadata can make a one-row file larger than an entire preview.
    with pq.ParquetWriter(first_shard, first.schema) as writer:
        writer.add_key_value_metadata({"description": "x" * (300 * 1024)})
        writer.write_table(first)
    pq.write_table(pa.Table.from_pylist(ROWS[1:]), later_shard)
    hub.shard_data = first_shard.read_bytes()
    assert len(hub.shard_data) > 8 * len(json.dumps(hub.body).encode()) + 256 * 1024
    assert pq.read_metadata(first_shard).num_rows == 1

    def stream_shards(**kwargs):
        paths = (
            [first_shard]
            if kwargs.get("data_files") == {"train": [SHARDS[0]]}
            else [first_shard, later_shard]
        )
        hub.calls.append(("stream", kwargs.get("data_files")))
        return iter(pq.read_table(paths).to_pylist())

    monkeypatch.setattr("datasets.load_dataset", stream_shards)

    assert _check().preview_samples == ROWS[:1]
    assert _streamed(hub)


def test_format_preview_uses_the_named_reader_for_text_shards(hub):
    hub.files = ["train-0.jsonl", "train-1.jsonl"]
    hub.card = None
    hub.streamed = ROWS[:1]

    assert _check().preview_samples == ROWS[:1]
    assert _streamed(hub)
    assert not any(call[0] in {"rows", "range"} for call in hub.calls)


def test_starts_with_row():
    row = {"b": 64, "a": [{"c": "é"}]}
    assert starts_with_row('\ufeff[\n {"b": 64, "a": [{"c": "é"}]}, {"d"', row)
    assert starts_with_row('{"b": 64, "a": [{"c": "é"}]}\n{"a": 2}\n', row)
    assert not starts_with_row('{"b": 64.0, "a": [{"c": "é"}]}', row)
    assert not starts_with_row('{"a": [{"c": "é"}], "b": 64}', row)
    assert not starts_with_row('[{"b": "cut', row)


def test_the_access_gate_answers_before_anything_is_asked(hub, monkeypatch):
    def refuse(*args, **kwargs):
        raise HTTPException(status_code = 404, detail = "gate")

    monkeypatch.setattr(formatting, "refuse_unauthorized_dataset_preview", refuse)
    with pytest.raises(HTTPException) as caught:
        _check()
    assert caught.value.detail == "gate"
    assert hub.calls == []


def test_offline_and_mirror_requests_never_ask(hub, monkeypatch):
    from utils import hf_endpoint

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    _check()
    monkeypatch.delenv("HF_HUB_OFFLINE")
    monkeypatch.setattr(hf_endpoint, "browser_hf_endpoint", lambda: "https://hf-mirror.com")
    _check()
    assert not any(call[0] in ("info", "rows") for call in hub.calls)


def test_a_slow_viewer_is_left_after_the_wait_and_then_paused(hub, monkeypatch):
    monkeypatch.setattr(formatting, "_CHECK_VIEWER_WAIT_S", 0.05)
    hub.info_delay = 0.4
    for _ in range(3):
        assert _check().detected_format == "alpaca"
    assert sum(call[0] == "info" for call in hub.calls) == 2
    assert sum(call[0] == "stream" for call in hub.calls) == 3


def _split(
    files,
    card = None,
    subset = None,
    split = "train",
    tier1_file = None,
):
    return viewer_split(
        "org/data", files, card or {}, subset = subset, split = split, tier1_file = tier1_file
    )


def test_the_split_is_the_one_the_reader_would_open():
    assert _split(SHARDS, CARD) == ViewerSplit("default", SHARDS[0], False, True)
    assert _split(SHARDS, CARD, tier1_file = SHARDS[0]).file_by_name
    assert _split(SHARDS) == ViewerSplit("default", SHARDS[0], False, True)
    assert _split(["rows.jsonl", "README.md"]).first_file == "rows.jsonl"
    assert _split(["b.parquet", "a.parquet", "logo.png"]).first_file == "a.parquet"
    assert _split(["train.csv", "test.csv"], split = "test").first_file == "test.csv"
    configs = {
        "configs": [
            {"config_name": "a", "data_files": [{"split": "train", "path": "a/train-*"}]},
            {"config_name": "b", "data_files": "b/*.parquet"},
        ]
    }
    files = ["a/train-0.parquet", "b/x.parquet"]
    assert _split(files, configs, tier1_file = files[0]).config == "a"
    assert _split(files, configs, subset = "b").first_file == "b/x.parquet"


@pytest.mark.parametrize(
    "case",
    [
        dict(files = SHARDS, card = CARD, tier1_file = SHARDS[1]),
        dict(files = [*SHARDS, "data.py"], card = CARD),
        dict(files = [*SHARDS, ".huggingface.yaml"], card = CARD),
        dict(files = SHARDS, card = CARD, subset = "other"),
        dict(files = SHARDS, card = CARD, split = "validation"),
        dict(files = ["x/train.jsonl", "y/train.jsonl"]),
        dict(files = ["train/a.jsonl", "a.jsonl"]),
        dict(files = ["a.jsonl", "b.csv"]),
        dict(files = ["train.jsonl.gz"]),
        dict(
            files = ["a.csv"],
            card = {"configs": [{"config_name": "default", "data_files": "a.csv", "sep": ";"}]},
        ),
        dict(
            files = ["a.csv", "b.csv"],
            card = {
                "configs": [
                    {"config_name": "a", "data_files": "a.csv"},
                    {"config_name": "b", "data_files": "b.csv"},
                ]
            },
        ),
    ],
)
def test_an_uncertain_split_is_refused(case):
    assert _split(**case) is None


PARQUET = ViewerSplit("default", "a.parquet", False, False)
JSONL = ViewerSplit("default", "a.jsonl", False, False)


@pytest.mark.parametrize(
    "kind, cell, exact",
    [
        (STRING, "x", True),
        (STRING, None, True),
        (INT, 2**63 - 1, True),
        (INT, 1.0, False),
        (INT, "9223372036854775808", False),
        (FLOAT, 1.0, True),
        (FLOAT, 1, False),
        (FLOAT, None, False),
        ({"dtype": "bool", "_type": "Value"}, True, True),
        ({"dtype": "timestamp[ns]", "_type": "Value"}, "2023-01-01T00:00:00", False),
        ({"dtype": "date32", "_type": "Value"}, "2023-01-01", False),
        ({"dtype": "decimal128(10, 2)", "_type": "Value"}, "1.50", False),
        ({"dtype": "binary", "_type": "Value"}, "AAEC", False),
        ({"dtype": "float16", "_type": "Value"}, 1.5, False),
        ({"names": ["neg", "pos"], "_type": "ClassLabel"}, 1, True),
        ({"_type": "Image"}, {"src": "https://x"}, False),
        ({"_type": "Json"}, {"a": 1}, False),
        ([{"role": STRING, "content": STRING}], [{"role": "user", "content": "hi"}], True),
        ({"_type": "List", "feature": {"a": INT}}, [{"a": 1}, {"a": None}], True),
        ({"_type": "List", "feature": FLOAT}, [1.5, None], False),
        ({"_type": "Sequence", "feature": {"a": INT}}, {"a": [1]}, False),
        ({"b": INT, "a": INT}, {"a": 1, "b": 2}, False),
        ({"a": INT}, None, True),
    ],
)
def test_only_cells_json_keeps_exactly_are_taken(kind, cell, exact):
    rows = [{"text": "t", "cell": cell}]
    got = exact_rows(_body(rows, {"text": STRING, "cell": kind}), {}, PARQUET, 10)
    assert got == (rows if exact else None)


def test_text_the_json_reader_may_turn_into_a_date_is_refused():
    body = _body([{"day": "2023-01-01"}], {"day": STRING})
    assert exact_rows(body, {}, JSONL, 10) is None
    assert exact_rows(body, {}, PARQUET, 10) == [{"day": "2023-01-01"}]


def test_a_file_read_by_name_follows_the_default_config():
    default = {"config_name": "default", "data_files": "data/*/*"}
    dump = {"config_name": "dump", "data_files": "data/dump/*"}
    path = "data/dump/train-0.parquet"
    columns = [{"name": "date", "dtype": "string"}]
    typed = {"configs": [{**default, "features": columns}, dump]}
    assert _split([path], typed, tier1_file = path) is None
    assert _split([path], typed, subset = "dump").config == "dump"
    card = {"configs": [default, dump]}
    assert _split([path], card, subset = "dump", tier1_file = path).config == "dump"
    card["dataset_info"] = {"features": columns}
    assert _split([path], card, tier1_file = path).config == "default"
    assert _split([path], card, subset = "dump", tier1_file = path) is None


@pytest.mark.parametrize("name", ["a.csv", "a.json"])
def test_floats_read_by_pandas_are_refused(name):
    body = _body([{"score": 0.9961210191249849}], {"score": FLOAT})
    assert exact_rows(body, {}, ViewerSplit("default", name, False, False), 10) is None
    assert exact_rows(body, {}, JSONL, 10) == [{"score": 0.9961210191249849}]


def test_a_cut_cell_or_another_column_order_is_refused():
    body = _body([{"a": "1", "b": "2"}], {"a": STRING, "b": STRING})
    columns = [{"name": "b", "dtype": "string"}, {"name": "a", "dtype": "string"}]
    assert exact_rows(body, {"dataset_info": {"features": columns[::-1]}}, PARQUET, 10)
    assert exact_rows(body, {"dataset_info": {"features": columns}}, PARQUET, 10) is None
    body["rows"][0]["truncated_cells"] = ["a"]
    assert exact_rows(body, {}, PARQUET, 10) is None
