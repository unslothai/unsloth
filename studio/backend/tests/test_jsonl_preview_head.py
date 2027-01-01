# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""JSON Lines previews skip the datasets loader, whose threaded pyarrow JSON reader segfaulted the server (#15681)."""

from __future__ import annotations

import json

import pytest

from hub.services.datasets import local


def _write_jsonl(
    path,
    rows,
    tail = "",
):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows) + tail, encoding = "utf-8")


@pytest.fixture
def loader_calls(monkeypatch):
    import datasets

    calls = []
    real = datasets.load_dataset

    def spy(*args, **kwargs):
        calls.append(args[0] if args else kwargs.get("path"))
        return real(*args, **kwargs)

    monkeypatch.setattr(datasets, "load_dataset", spy)
    return calls


def test_jsonl_preview_skips_the_threaded_loader(tmp_path, loader_calls):
    rows = [
        {
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "search", "parameters": {"type": "object"}},
                }
            ],
            "messages": [
                {"role": "user", "content": "q" * 50_000},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c0",
                            "type": "function",
                            "function": {"name": "search", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "c0", "content": "r" * 50_000},
            ],
        }
        for _ in range(8)
    ]
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, rows)
    dataset, total = local._stream_file_preview_slice(path, 3)
    assert loader_calls == []
    assert total is None and len(dataset) == 3
    assert dataset.column_names == ["tools", "messages"]
    assert dataset[0]["messages"][2]["content"] == "r" * 50_000


def test_mixed_nested_types_raise_without_the_threaded_loader(tmp_path, loader_calls):
    def row(search):
        call = {"function": {"name": "s", "arguments": {"json_body": {"searchContent": search}}}}
        return {"messages": [{"role": "assistant", "content": "", "tool_calls": [call]}]}

    path = tmp_path / "train.jsonl"
    _write_jsonl(path, [row("text"), row({"q": "x"})] * 50)
    # Token preview reads 100 rows: an Arrow column cannot be both string and struct.
    with pytest.raises((TypeError, ValueError)):
        local._stream_file_preview_slice(path, 100)
    assert loader_calls == []


@pytest.mark.parametrize(
    "lines, expected",
    [
        (['{"id": 9223372036854775808}', '{"id": 1}'], [9223372036854775808.0, 1.0]),
        (['{"id": 9223372036854775807}', '{"id": 9223372036854775808}'], [2.0**63, 2.0**63]),
        (['{"v": 9007199254740993}', '{"v": 1.5}'], [9007199254740992.0, 1.5]),
    ],
)
def test_large_numbers_preview_like_the_loader(tmp_path, loader_calls, lines, expected):
    path = tmp_path / "train.jsonl"
    path.write_text("".join(line + "\n" for line in lines), encoding = "utf-8")
    dataset, _ = local._stream_file_preview_slice(path, 10)
    assert dataset[dataset.column_names[0]] == expected and loader_calls == []


def test_a_float_after_the_preview_rows_types_the_column_like_the_loader(tmp_path, loader_calls):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, [{"output": 7}] * 20 + [{"output": 1.5}])
    dataset, _ = local._stream_file_preview_slice(path, 10)
    assert dataset["output"] == [7.0] * 10 and isinstance(dataset["output"][0], float)


def test_columns_are_the_union_over_rows(tmp_path, loader_calls):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, [{"text": "a"}, {"text": "b", "label": 1}])
    dataset, _ = local._stream_file_preview_slice(path, 10)
    assert dataset.column_names == ["text", "label"]
    assert dataset["label"] == [None, 1]


def test_a_column_first_seen_after_the_preview_rows_is_kept(tmp_path, loader_calls):
    path = tmp_path / "train.jsonl"
    rows = [{"question": "Q", "answer": "A"}] * 10 + [
        {"question": "Q", "answer": "A", "system": "S"}
    ]
    _write_jsonl(path, rows)
    dataset, _ = local._stream_file_preview_slice(path, 10)
    assert dataset.column_names == ["question", "answer", "system"] and len(dataset) == 10


def test_reading_stops_at_the_preview_size(tmp_path, loader_calls):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, [{"text": str(i)} for i in range(3)], tail = "{not json\n")
    dataset, _ = local._stream_file_preview_slice(path, 3)
    assert dataset["text"] == ["0", "1", "2"] and loader_calls == []
    undecodable = tmp_path / "tail.jsonl"
    _write_jsonl(undecodable, [{"text": str(i)} for i in range(3)])
    undecodable.write_bytes(undecodable.read_bytes() + b"\xff\n")
    assert local._stream_file_preview_slice(undecodable, 3)[0]["text"] == ["0", "1", "2"]


def test_blank_lines_are_skipped_and_an_empty_file_has_no_preview(tmp_path, loader_calls):
    path = tmp_path / "train.jsonl"
    path.write_text('\n{"text": "a"}\n\n{"text": "b"}\n', encoding = "utf-8")
    assert local._stream_file_preview_slice(path, 10)[0]["text"] == ["a", "b"]
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding = "utf-8")
    assert local._stream_file_preview_slice(empty, 10) is None
    assert loader_calls == []


@pytest.mark.parametrize(
    "text",
    [
        json.dumps([{"text": "a"}, {"text": "b"}]),
        json.dumps([{"text": "a"}, {"text": "b"}], indent = 2),
    ],
)
def test_a_file_that_is_not_json_lines_keeps_the_loader(tmp_path, loader_calls, text):
    path = tmp_path / "train.json"
    path.write_text(text, encoding = "utf-8")
    dataset, _ = local._stream_file_preview_slice(path, 10)
    assert loader_calls == ["json"]
    assert dataset["text"] == ["a", "b"]


def test_a_minified_json_array_is_handed_to_the_loader_unread(tmp_path, monkeypatch):
    path = tmp_path / "rows.json"
    path.write_text(" \n" + json.dumps([{"a": i} for i in range(1000)]), encoding = "utf-8")
    parsed = []
    real_loads = json.loads
    monkeypatch.setattr(
        local.json, "loads", lambda s, *a, **k: parsed.append(len(s)) or real_loads(s, *a, **k)
    )
    assert local._jsonl_head(path, 10) is None
    assert parsed == []


@pytest.mark.parametrize("suffix", [".jsonl", ".json"])
def test_dates_preview_as_written(tmp_path, suffix):
    rows = [{"q": "a", "when": "1945-05-08"}, {"q": "b", "when": "2021-05-03T10:00:00Z"}]
    path = tmp_path / f"train{suffix}"
    if suffix == ".json":
        path.write_text(json.dumps(rows), encoding = "utf-8")
    else:
        _write_jsonl(path, rows)
    dataset, _ = local._stream_file_preview_slice(path, 10, dates_as_written = True)
    assert dataset.to_list() == rows


def test_dates_next_to_an_int_past_int64_preview(tmp_path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path, [{"when": "1945-05-08", "id": 9223372036854775808, "m": {"t": "2021-05-03"}}]
    )
    dataset, _ = local._stream_file_preview_slice(path, 10, dates_as_written = True)
    assert dataset.to_list() == [{"when": "1945-05-08", "id": 2.0**63, "m": {"t": "2021-05-03"}}]


def test_dated_json_array_preview_keeps_a_column_first_seen_later(tmp_path):
    rows = [{"q": str(i), "when": "1945-05-08"} for i in range(12)]
    rows[11]["system"] = "be brief"
    path = tmp_path / "train.json"
    path.write_text(json.dumps(rows), encoding = "utf-8")
    dataset, _ = local._stream_file_preview_slice(path, 10, dates_as_written = True)
    assert dataset.column_names == ["q", "when", "system"]
    assert dataset[0] == {"q": "0", "when": "1945-05-08", "system": None}


def test_dated_preview_keeps_the_loader_types_of_other_columns(tmp_path):
    rows = [{"when": "1945-05-08", "output": 7}] * 10 + [{"when": "1945-05-09", "output": 1.5}]
    path = tmp_path / "train.jsonl"
    path.write_bytes(b"\xef\xbb\xbf" + "".join(json.dumps(r) + "\n" for r in rows).encode())
    dataset, _ = local._stream_file_preview_slice(path, 10, dates_as_written = True)
    assert dataset[0] == {"when": "1945-05-08", "output": 7.0}


def test_cached_hub_previews_keep_the_loader_dates(tmp_path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, [{"when": "1945-05-08"}])
    dataset, _ = local._stream_file_preview_slice(path, 10)
    assert str(dataset[0]["when"]) == "1945-05-08 00:00:00"


def test_dated_preview_fills_its_rows_past_a_byte_bounded_chunk(tmp_path, monkeypatch):
    import utils.datasets.json_rows as json_rows

    monkeypatch.setattr(json_rows, "_CHUNK_BYTES", 1)
    path = tmp_path / "train.jsonl"
    path.write_bytes(
        b"\xef\xbb\xbf" + b"".join(b'{"when": "1945-05-0%d"}\n' % i for i in range(1, 6))
    )
    dataset, _ = local._stream_file_preview_slice(path, 3, dates_as_written = True)
    assert dataset["when"] == ["1945-05-01", "1945-05-02", "1945-05-03"]


def test_a_broken_line_in_mixed_chats_is_named(tmp_path):
    row = {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "q"}]},
            {"role": "assistant", "content": "a"},
        ]
    }
    path = tmp_path / "chat.jsonl"
    _write_jsonl(path, [row, row], tail = '{"messages": [{"role": "user" "content": "x"}]}\n')

    with pytest.raises(ValueError) as caught:
        local._stream_file_preview_slice(path, 10)
    assert str(caught.value) == "Invalid JSON at chat.jsonl:3: Expecting ',' delimiter"


@pytest.mark.parametrize("name", ["chat.jsonl", "chat.json"])
def test_mixed_chats_preview_in_the_shape_training_loads(tmp_path, name):
    from utils.datasets.cache_safe import load_dataset_cache_safe

    rows = [
        {
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": f"q{i}"}]},
                {"role": "assistant", "content": '{"a": 1}' if i % 2 else "null"},
            ]
        }
        for i in range(12)
    ]
    path = tmp_path / name
    if name == "chat.json":
        path.write_text(json.dumps(rows), encoding = "utf-8")
    else:
        _write_jsonl(path, rows)

    preview, total = local._load_local_preview_slice(
        dataset_path = path, train_split = "train", preview_size = 5
    )
    trained = load_dataset_cache_safe(
        "json", data_files = str(path), split = "train", cache_dir = str(tmp_path / "cache")
    )

    assert preview.to_list() == trained.select(range(5)).to_list()
    assert preview[1]["messages"][1]["content"] == [{"type": "text", "text": '{"a": 1}'}]
    assert total == 12


def test_a_plain_text_in_quotes_does_not_read_the_whole_file(tmp_path, monkeypatch):
    import utils.datasets.json_rows as json_rows

    monkeypatch.setattr(
        json_rows, "file_text_beside_parts", lambda *args: pytest.fail("read the whole file")
    )
    rows = [{"messages": [{"role": "user", "content": f'"Hi" {i}'}]} for i in range(20)]
    path = tmp_path / "chat.json"
    path.write_text("\n".join(map(json.dumps, rows)), encoding = "utf-8")

    dataset, _ = local._stream_file_preview_slice(path, 5)
    assert dataset.to_list() == rows[:5]


def test_a_large_json_array_is_shown_without_reading_all_of_it(tmp_path, monkeypatch):
    """The loader parses an array as a whole, several times its size in RAM."""
    rows = [{"day": "2024-01-01", "text": f"row {i}"} for i in range(200_000)]
    path = tmp_path / "train.json"
    path.write_text(json.dumps(rows), encoding = "utf-8")
    before, _ = local._stream_file_preview_slice(path, 3, dates_as_written = True)

    monkeypatch.setattr(local, "_JSON_ARRAY_LOAD_MAX_BYTES", 0)
    with path.open("r+b") as file:
        file.seek(path.stat().st_size // 2)
        file.write(b"\xff" * 100)
    after, total = local._stream_file_preview_slice(path, 3, dates_as_written = True)
    assert after.to_list() == before.to_list() == rows[:3] and total is None
