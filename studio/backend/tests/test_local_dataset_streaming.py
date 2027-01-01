# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A streamed local file must give the rows a full load of it gives, without a copy on disk."""

from __future__ import annotations

import datetime
import json
import os
import pickle
import sys
from itertools import islice
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

datasets = pytest.importorskip("datasets")
pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

from utils.datasets import local_stream  # noqa: E402
from utils.datasets.cache_safe import load_dataset_cache_safe  # noqa: E402
from utils.datasets.cells import csv_as_text_kwargs, text_cell_check  # noqa: E402
from utils.datasets.local_stream import stream_local_files, stream_saved_dataset  # noqa: E402


def _lines(rows):
    return "".join(json.dumps(row, ensure_ascii = False) + "\n" for row in rows)


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_bytes(text.encode("utf-8"))
    return str(path)


def _full(loader, files, tmp_path):
    return load_dataset_cache_safe(
        loader,
        data_files = files,
        split = "train",
        cache_dir = str(tmp_path / "full"),
        **csv_as_text_kwargs(files),
    )


def _chat(*contents):
    return {"messages": [{"role": "user", "content": content} for content in contents]}


_TEXT_PART = [{"type": "text", "text": "hi"}]
_JSON = {
    "dates stay as written": _lines(
        [
            {"day": "2024-01-01", "at": {"t": ["2024-01-02T03:04:05Z"]}},
            {"day": "2024-02-30", "at": None},
        ]
    ),
    "text beside content parts": _lines([_chat("one", "null"), _chat(_TEXT_PART, '{"a": 1}')]),
    "objects with other keys": _lines([{"args": {"a": 1}}, {"args": {"b": "x"}}, {"args": None}]),
    "a key only later turns have": _lines(
        [_chat("a"), {"messages": [{"role": "tool", "content": "b", "name": "f"}]}]
    ),
    "a column only the last row has": _lines([{"a": 1}] * 40 + [{"a": 2, "system": "s"}]),
    "whole numbers among fractions": _lines([{"a": 1}, {"a": 2.5}, {"a": None}]),
    "a column of nulls": _lines([{"a": None, "b": True}, {"a": None, "b": False}]),
    "numbers as text": _lines([{"a": "1"}, {"a": "02"}]),
    "bom": "\ufeff" + _lines([{"a": "é"}, {"a": "\u2028"}]),
    "crlf and blank lines": _lines([{"a": "x"}, {"a": "y"}]).replace("\n", "\r\n\r\n"),
    "duplicate keys": '{"a": 1, "a": 2}\n{"a": 3}\n',
    "no last newline": '{"a": 1}\n{"a": 2}',
    "one object in a .json": '{"a": 1, "b": [1, 2]}',
}


@pytest.mark.parametrize("text", _JSON.values(), ids = _JSON.keys())
def test_json_rows_match_the_full_load(tmp_path, text):
    path = _write(tmp_path, "rows.jsonl", text)
    rows = list(stream_local_files("json", [path]))
    assert repr(rows) == repr(list(_full("json", [path], tmp_path)))


def test_text_in_one_row_and_an_object_in_another(tmp_path):
    written = [{"a": "x", "n": 1}, {"a": {"k": 1}, "n": 2}]
    path = _write(tmp_path, "rows.jsonl", _lines(written))
    try:
        full = list(_full("json", [path], tmp_path))
    except datasets.exceptions.DatasetGenerationError:
        # Older datasets have no type for this, so neither load may make one up.
        with pytest.raises(datasets.exceptions.DatasetGenerationError):
            stream_local_files("json", [path])
        return
    assert list(stream_local_files("json", [path])) == full == written


@pytest.mark.parametrize("at", ["2024-01-02", "2024-01-02 03:04:05", "2024-01-02T03:04:05Z"])
def test_dates_beside_a_column_of_mixed_types_match_the_full_load(tmp_path, at):
    rows = [{"answer": answer, "created_at": at} for answer in ("x", 1, None)]
    files = [_write(tmp_path, "a.jsonl", _lines(rows))]
    try:
        full = _full("json", files, tmp_path).to_list()
    except datasets.exceptions.DatasetGenerationError:
        pytest.skip("this datasets version cannot load a column of mixed types")
    assert list(stream_local_files("json", files)) == full


def test_a_json_array_is_decoded_row_by_row(tmp_path, monkeypatch):
    monkeypatch.setattr(local_stream, "_READ_CHARS", 7)
    rows = [{"a": f'"]}},[{{\\{i}é', "d": "2024-01-01", "n": {"x": [i, -1.5]}} for i in range(50)]
    for name, text in {
        "compact.json": json.dumps(rows),
        "indented.json": "\ufeff \n" + json.dumps(rows, indent = 2, ensure_ascii = False) + "\n",
    }.items():
        assert list(stream_local_files("json", [_write(tmp_path, name, text)])) == rows


def test_csv_rows_match_the_full_load(tmp_path):
    first = _write(tmp_path, "b.csv", 'q,a,n\nx,NA,1\n"two\nlines",02,\n,2024-01-01,3\n')
    second = _write(tmp_path, "a.csv", "a,q,n\nnull,y,4.5\n")
    full, stream = (
        _full("csv", [first, second], tmp_path),
        stream_local_files("csv", [first, second]),
    )
    assert list(stream) == list(full)
    assert [row["q"] for row in stream] == ["x", "two\nlines", None, "y"]
    full_text, stream_text = text_cell_check(full), text_cell_check(stream)
    for column in full.column_names:
        for cell in ("NA", "1"):
            assert stream_text(column, cell) == full_text(column, cell)


def test_csv_files_with_other_columns_are_refused(tmp_path):
    files = [_write(tmp_path, "a.csv", "a,b\n1,x\n"), _write(tmp_path, "b.csv", "a\n2\n")]
    with pytest.raises(ValueError, match = "different columns cannot be streamed"):
        stream_local_files("csv", files)


def test_parquet_rows_match_the_full_load(tmp_path):
    day = datetime.datetime(2024, 1, 1, 2, 3)
    table = pa.table({"n": [1, 2, 3], "at": [day] * 3, "m": [[{"r": "u", "c": None}]] * 3})
    files = [str(tmp_path / name) for name in ("2.parquet", "1.parquet")]
    table = table.cast(table.schema.set(1, pa.field("at", pa.timestamp("ms", "UTC"))))
    pq.write_table(table, files[0], row_group_size = 2)
    pq.write_table(table.select(["m", "at", "n"]).slice(1), files[1])
    rows = list(stream_local_files("parquet", files))
    assert rows == list(_full("parquet", files, tmp_path))
    assert [row["n"] for row in rows] == [1, 2, 3, 2, 3]
    pq.write_table(pa.table({"n": [1], "other": [2]}), files[1])
    with pytest.raises(Exception, match = "column names don't match"):
        list(stream_local_files("parquet", files))


def test_parquet_rows_keep_the_types_datasets_saved(tmp_path):
    saved = datasets.Dataset.from_dict({"label": ["no", "yes"], "text": ["a", None]})
    saved = saved.class_encode_column("label")
    path = str(tmp_path / "rows.parquet")
    saved.to_parquet(path)
    stream = stream_local_files("parquet", [path])
    assert stream.features == saved.features
    assert list(stream) == list(_full("parquet", [path], tmp_path)) == list(saved)


def test_a_saved_dataset_streams_its_chosen_columns(tmp_path):
    saved = datasets.Dataset.from_dict({"a": [1, 2, 3], "b": ["x", "y", "z"]}).select([2, 0])
    assert list(stream_saved_dataset(saved)) == [{"a": 3, "b": "z"}, {"a": 1, "b": "x"}]
    chosen = saved.with_format(None, columns = ["b"])
    assert list(stream_saved_dataset(chosen)) == list(chosen) == [{"b": "z"}, {"b": "x"}]


def test_files_keep_their_order_and_pickle(tmp_path):
    files = [
        _write(tmp_path, "z.jsonl", _lines([{"a": "z", "n": 1}])),
        _write(tmp_path, "empty.jsonl", ""),
        _write(tmp_path, "m.json", json.dumps([{"a": "m", "n": 2}, {"a": "m", "n": 3}])),
        _write(tmp_path, "a.jsonl", _lines([{"a": "a", "n": 4, "late": "x"}])),
    ]
    stream = stream_local_files("json", files)
    rows = list(stream)
    assert rows == list(_full("json", files, tmp_path))
    assert [row["n"] for row in rows] == [1, 2, 3, 4]
    # Spawned data loader workers get the dataset pickled, and a resume skips rows.
    assert list(pickle.loads(pickle.dumps(stream))) == rows
    assert list(stream.skip(1).take(2)) == rows[1:3]


def test_a_sample_spread_over_the_files_finds_late_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(local_stream, "_SAMPLE_BYTES", 4000)
    monkeypatch.setattr(local_stream, "_SAMPLE_WINDOWS", 8)
    rows = [{"n": i, "text": f"row {i} é"} for i in range(4000)]
    for i in range(3000, 4000):
        rows[i]["late"] = "x"
    files = [
        _write(tmp_path, "1.jsonl", _lines(rows[:1500])),
        _write(tmp_path, "2.jsonl", _lines(rows[1500:])),
    ]
    assert list(stream_local_files("json", files)) == list(_full("json", files, tmp_path))


@pytest.mark.parametrize("size", [1, 7, 31, 100])
def test_sample_windows_read_each_line_once(tmp_path, monkeypatch, size):
    monkeypatch.setattr(local_stream, "_SAMPLE_WINDOWS", size)
    rows = [{"n": i, "t": "é" * (i % 9)} for i in range(60)]
    files = [_write(tmp_path, f"{i}.jsonl", _lines(rows[i * 20 : i * 20 + 20])) for i in range(3)]
    folder = tmp_path / "samples"
    folder.mkdir()
    samples = local_stream._write_samples(files, str(folder))
    read = [json.loads(line) for path in samples for line in open(path, encoding = "utf-8")]
    assert read == rows


@pytest.mark.parametrize(
    "late, named",
    [
        ({"n": 1, "t": "x", "extra": 1}, "extra"),
        ({"n": 1.5, "t": "x"}, "n"),
        ({"n": 1, "t": 5}, "t"),
        ({"n": 1, "t": {"a": 1}}, "t"),
        ({"n": True, "t": "x"}, "n"),
    ],
)
def test_a_row_unlike_the_sample_stops_the_run(tmp_path, monkeypatch, late, named):
    monkeypatch.setattr(local_stream, "_SAMPLE_BYTES", 300)
    monkeypatch.setattr(local_stream, "_SAMPLE_WINDOWS", 3)
    rows = [{"n": i, "t": "x" * 20} for i in range(500)]
    rows.insert(250, late)
    path = _write(tmp_path, f"{'0' * 32}_rows.jsonl", _lines(rows))
    stream = stream_local_files("json", [path])
    assert list(islice(stream, 250)) == rows[:250]
    with pytest.raises(ValueError, match = rf"^rows.jsonl, line 251: '{named}' differs"):
        list(stream)


def test_a_late_key_inside_an_object_and_a_late_value_among_nulls_are_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(local_stream, "_SAMPLE_BYTES", 300)
    monkeypatch.setattr(local_stream, "_SAMPLE_WINDOWS", 3)
    rows = [{"o": {"a": i}, "v": None, "t": "x" * 20} for i in range(500)]
    rows.insert(250, {"o": {"a": 1, "b": "late"}, "v": 0.5, "t": ""})
    stream = stream_local_files("json", [_write(tmp_path, "rows.jsonl", _lines(rows))])
    assert list(stream) == rows


@pytest.mark.parametrize(
    "name, text, reason",
    [
        ("bad.jsonl", '{"a": 1}\n{"a":\n', "is not valid JSON"),
        ("list.json", '["a", "b"]', "row 1 is not a JSON object"),
        ("object.json", '{\n "a": 1\n}', "is not valid JSON"),
        ("cut.json", '[{"a": 1}, {"a": 2}', "row 3 is not valid JSON"),
        ("two.json", '[{"a": 1}]\n[{"a": 2}]', "followed by more data"),
        ("utf16.jsonl", '{"a": "\u0100"}\n'.encode("utf-16"), "is not UTF-8"),
        ("empty.jsonl", "", "no rows"),
    ],
)
def test_files_that_cannot_stream_say_why(tmp_path, name, text, reason):
    path = tmp_path / name
    path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    with pytest.raises(ValueError, match = reason):
        list(stream_local_files("json", [str(path)]))


@pytest.mark.parametrize("loader", ["json", "csv", "parquet"])
def test_a_file_that_changes_while_training_stops_the_run(tmp_path, monkeypatch, loader):
    monkeypatch.setattr(local_stream, "_CHECK_ROWS", 10)
    rows = [{"a": "x" * 1000} for _ in range(3000)]
    path = str(tmp_path / f"rows.{loader}")
    if loader == "parquet":
        pq.write_table(pa.Table.from_pylist(rows), path)
    else:
        _write(tmp_path, f"rows.{loader}", _lines(rows) if loader == "json" else "a\nx\n" * 9000)
    stream = stream_local_files(loader, [path])
    reading = iter(stream)
    next(reading)
    os.utime(path, (1, 1))
    for again in (reading, stream):
        with pytest.raises(ValueError, match = "changed while training"):
            list(again)


def test_streaming_writes_no_copy(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", str(cache))
    monkeypatch.setattr(local_stream.tempfile, "tempdir", str(temp))
    rows = [{"text": "x" * 1000, "n": i} for i in range(2000)]
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, tmp_path / "rows.parquet")
    for loader, path in {
        "json": _write(tmp_path, "rows.jsonl", _lines(rows)),
        "csv": _write(tmp_path, "rows.csv", "text\n" + ("x" * 1000 + "\n") * 2000),
        "parquet": str(tmp_path / "rows.parquet"),
    }.items():
        assert sum(1 for _ in stream_local_files(loader, [path])) == 2000
    written = [
        os.path.getsize(Path(at) / name) for at, _, names in os.walk(cache) for name in names
    ]
    assert sum(written) < 1000
    assert list(temp.iterdir()) == []


# The trainer's whole load path.
from test_csv_cells_as_written import trainer  # noqa: E402, F401


def _texts(result):
    info, evaluation = result
    return [row["text"] for row in info["dataset"]], (
        None if evaluation is None else [row["text"] for row in evaluation]
    )


_CHATS = [
    {"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]}
    for i in range(30)
]
_ALPACA = [{"instruction": f"i{i}", "input": "", "output": f"o{i}"} for i in range(30)]


@pytest.mark.parametrize("kind", ["jsonl", "json", "csv", "parquet", "folder", "saved"])
def test_the_trainer_formats_a_stream_like_the_full_load(trainer, tmp_path, kind):  # noqa: F811
    def make(name):
        folder = tmp_path / name
        folder.mkdir()
        if kind == "csv":
            text = "instruction,input,output\n" + "".join(f"i{i},,o{i}\n" for i in range(30))
            return _write(folder, "rows.csv", text)
        if kind == "saved":
            datasets.Dataset.from_list(_ALPACA).save_to_disk(str(folder / "saved"))
            return str(folder / "saved")
        if kind == "parquet":
            pq.write_table(pa.Table.from_pylist(_ALPACA), folder / "rows.parquet")
            return str(folder / "rows.parquet")
        if kind == "json":
            return _write(folder, "rows.json", json.dumps(_ALPACA))
        _write(folder, "1.jsonl", _lines(_ALPACA[:10]))
        path = _write(folder, "2.jsonl", _lines(_ALPACA[10:]))
        return str(folder) if kind == "folder" else path

    options = {
        "local_datasets": [make("train")],
        "local_eval_datasets": [make("eval")],
        "eval_steps": 0.1,
        "dataset_slice_start": 3,
        "dataset_slice_end": 12,
    }
    full = trainer.load_and_format_dataset(None, **options)
    streamed = trainer.load_and_format_dataset(None, dataset_streaming = True, **options)
    for part in (streamed[0]["dataset"], streamed[1]):
        assert isinstance(part, datasets.IterableDataset)
    assert streamed[0]["final_format"] == full[0]["final_format"]
    assert _texts(streamed) == _texts(full)
    assert len(_texts(streamed)[0]) == 10


def test_streamed_evaluation_is_capped_and_raw_text_streams(trainer, tmp_path):  # noqa: F811
    path = _write(tmp_path, "train.jsonl", _lines([{"text": f"t{i}"} for i in range(600)]))
    result = trainer.load_and_format_dataset(
        None,
        local_datasets = [path],
        local_eval_datasets = [path],
        eval_steps = 0.1,
        dataset_streaming = True,
        is_cpt = True,
    )
    train, evaluation = _texts(result)
    assert train == [f"t{i}</s>" for i in range(600)]
    assert evaluation == train[:500]


def test_a_streamed_chat_file_formats_like_the_full_load(trainer, tmp_path):  # noqa: F811
    seen = []
    trainer.tokenizer.apply_chat_template = lambda chat, **_: seen.append(chat) or json.dumps(chat)
    path = _write(tmp_path, "chat.jsonl", _lines(_CHATS))
    full = trainer.load_and_format_dataset(None, local_datasets = [path])
    streamed = trainer.load_and_format_dataset(None, local_datasets = [path], dataset_streaming = True)
    assert _texts(streamed) == _texts(full)
    assert seen
