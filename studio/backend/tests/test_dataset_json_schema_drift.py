# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
import sys
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from datasets.exceptions import DatasetGenerationError

from utils.datasets.cache_safe import load_dataset_cache_safe
from utils.datasets.json_rows import json_rows_features

# A tiny block makes datasets type the file from its first rows, as it does a large upload.
_SMALL_BLOCKS = {"chunksize": 256}


def _chat(index, **assistant_keys):
    return {
        "messages": [
            {"role": "user", "content": f"question {index}"},
            {"role": "assistant", "content": f"answer {index}", **assistant_keys},
        ]
    }


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding = "utf-8")
    return str(path)


def _load(files, tmp_path, **kwargs):
    return load_dataset_cache_safe(
        "json",
        data_files = files,
        split = "train",
        cache_dir = str(tmp_path / "cache"),
        **kwargs,
    )


def test_optional_message_key_after_first_block_loads(tmp_path):
    rows = [_chat(i) for i in range(40)] + [_chat(40, weight = 0)]
    path = _write_jsonl(tmp_path / "chat.jsonl", rows)
    with pytest.raises(DatasetGenerationError):
        from datasets import load_dataset
        load_dataset(
            "json", data_files = path, split = "train", cache_dir = str(tmp_path / "raw"), **_SMALL_BLOCKS
        )

    dataset = _load(path, tmp_path, **_SMALL_BLOCKS)

    assert len(dataset) == 41
    assert dataset[0]["messages"][1] == {"role": "assistant", "content": "answer 0", "weight": None}
    assert dataset[40]["messages"][1]["weight"] == 0


def test_tool_calls_only_in_a_later_file_load(tmp_path):
    tool_call = {"type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    first = _write_jsonl(tmp_path / "a.jsonl", [_chat(0), _chat(1)])
    second = _write_jsonl(
        tmp_path / "b.jsonl", [{**_chat(2, tool_calls = [tool_call]), "source": "x"}]
    )

    dataset = _load([first, second], tmp_path)

    assert len(dataset) == 3
    assert dataset[0]["messages"][1]["tool_calls"] is None
    assert dataset[0]["source"] is None
    assert dataset[2]["messages"][1]["tool_calls"] == [tool_call]
    assert dataset[2]["source"] == "x"


def test_json_array_file_is_unified(tmp_path):
    path = tmp_path / "chat.json"
    path.write_text(json.dumps([{"a": {"x": 1}}, {"a": {"x": 2, "y": "z"}}]), encoding = "utf-8")

    features = json_rows_features([str(path)])

    assert set(features["a"]) == {"x", "y"}


def test_conflicting_types_still_raise(tmp_path):
    rows = [{"score": i} for i in range(40)] + [{"score": "high"}]
    path = _write_jsonl(tmp_path / "bad.jsonl", rows)

    assert json_rows_features([path]) is None
    with pytest.raises(DatasetGenerationError):
        _load(path, tmp_path, **_SMALL_BLOCKS)


def test_explicit_features_are_not_overridden(tmp_path, monkeypatch):
    from datasets import Features, Value

    import utils.datasets.json_rows as json_rows

    monkeypatch.setattr(json_rows, "json_rows_features", lambda files: pytest.fail("retried"))
    rows = [_chat(i) for i in range(40)] + [_chat(40, weight = 0)]
    path = _write_jsonl(tmp_path / "chat.jsonl", rows)

    with pytest.raises(Exception):
        _load(
            path,
            tmp_path,
            features = Features({"messages": [{"role": Value("string")}]}),
            **_SMALL_BLOCKS,
        )


@pytest.mark.parametrize("bom_files", [("first",), ("second",), ("first", "second")])
@pytest.mark.parametrize("drift", ["column", "message_field"])
def test_jsonl_bom_does_not_disable_schema_recovery(tmp_path, bom_files, drift):
    first, second = _chat(0), _chat(1)
    first["messages"][0]["content"] = "Keep \ufeff inside café text"
    if drift == "column":
        second["source"] = "new shard"
    else:
        second["messages"][1]["weight"] = 0
    files = []
    for name, row in (("first", first), ("second", second)):
        path = tmp_path / f"{name}.jsonl"
        path.write_text(
            json.dumps(row, ensure_ascii = False) + "\n",
            encoding = "utf-8-sig" if name in bom_files else "utf-8",
        )
        files.append(str(path))

    dataset = _load(files, tmp_path)

    assert len(dataset) == 2
    for index, row in enumerate((first, second)):
        assert [(t["role"], t["content"]) for t in dataset[index]["messages"]] == [
            (t["role"], t["content"]) for t in row["messages"]
        ]
    if drift == "column":
        assert dataset[0]["source"] is None
        assert dataset[1]["source"] == "new shard"
    else:
        assert dataset[0]["messages"][1]["weight"] is None
        assert dataset[1]["messages"][1]["weight"] == 0


def test_optional_message_key_after_a_bom_first_block_loads(tmp_path):
    rows = [_chat(i) for i in range(40)] + [_chat(40, weight = 0)]
    path = tmp_path / "bom.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding = "utf-8-sig")

    dataset = _load(str(path), tmp_path, **_SMALL_BLOCKS)

    assert len(dataset) == 41
    assert dataset[0]["messages"][1]["weight"] is None
    assert dataset[40]["messages"][1]["weight"] == 0


def test_bom_jsonl_with_a_fixed_schema_keeps_its_text(tmp_path):
    rows = [{"text": "café"}, {"text": "\ufeffkeep this character"}]
    path = tmp_path / "fixed.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii = False) + "\n" for row in rows),
        encoding = "utf-8-sig",
    )
    assert _load(str(path), tmp_path).to_list() == rows


def test_bom_schema_recovery_keeps_invalid_utf8_as_an_error(tmp_path):
    import codecs

    first = _write_jsonl(tmp_path / "first.jsonl", [{"text": "valid"}])
    path = tmp_path / "invalid.jsonl"
    path.write_bytes(codecs.BOM_UTF8 + b'{"text":"bad\xff","source":"new"}\n')
    assert json_rows_features([first, str(path)]) is None
    with pytest.raises(DatasetGenerationError):
        _load([first, str(path)], tmp_path)


def test_date_strings_load_as_written(tmp_path):
    rows = [
        {"date": "1945-05-08", "stamp": "2021-05-03T10:00:00Z", "meta": {"day": "2024-02-29"}},
        {"date": "1945-05-09", "stamp": "2021-05-04T10:00:00Z", "meta": {"day": "2024-03-01"}},
    ]
    jsonl = _write_jsonl(tmp_path / "dates.jsonl", rows)
    array = tmp_path / "dates.json"
    array.write_text(json.dumps(rows), encoding = "utf-8")

    assert _load(jsonl, tmp_path).to_list() == rows
    assert _load(str(array), tmp_path).to_list() == rows


def test_dates_next_to_an_int_past_int64_still_load(tmp_path):
    path = tmp_path / "big.jsonl"
    path.write_text('{"date": "1945-05-08", "id": 9223372036854775808}\n', encoding = "utf-8")

    assert len(_load(str(path), tmp_path)) == 1


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason = "needs POSIX permissions")
def test_dates_rebuild_falls_back_when_the_shared_cache_is_read_only(tmp_path, monkeypatch):
    import utils.datasets.cache_safe as cache_safe
    from datasets import load_dataset

    path = _write_jsonl(tmp_path / "dates.jsonl", [{"q": "hi", "when": "2024-03-04"}])
    shared = tmp_path / "shared"
    load_dataset("json", data_files = path, split = "train", cache_dir = str(shared))
    fallback = tmp_path / "fallback"
    monkeypatch.setattr(cache_safe, "studio_datasets_cache", lambda: str(fallback))
    dirs = [root for root, _, _ in os.walk(shared)]
    for root in dirs:
        os.chmod(root, 0o555)
    try:
        dataset = load_dataset_cache_safe(
            "json", data_files = path, split = "train", cache_dir = str(shared)
        )
    finally:
        for root in dirs:
            os.chmod(root, 0o755)

    assert dataset.to_list() == [{"q": "hi", "when": "2024-03-04"}]


def test_dates_in_rows_that_drift_load_as_written(tmp_path):
    rows = [{"when": "1945-05-08", **_chat(i)} for i in range(40)]
    rows.append({"when": "1945-05-09", **_chat(40, weight = 0)})
    path = _write_jsonl(tmp_path / "chat.jsonl", rows)

    dataset = _load(path, tmp_path, **_SMALL_BLOCKS)

    assert dataset["when"][0] == "1945-05-08"
    assert dataset[40]["messages"][1]["weight"] == 0


_ANSWERS = ["1", "null", "true", '{"a": 1}', "[1, 2]", "1945-05-08", "plain", ""]
_CALL = {"id": "c", "type": "function", "function": {"name": "add", "arguments": '{"a": 1}'}}


def _part(text):
    return [{"type": "text", "text": text}]


def _mixed_chat(
    index,
    parts = True,
    call = False,
):
    """The usual OpenAI layout: text for system and assistant, a list of parts for the user."""
    answer = _ANSWERS[index % len(_ANSWERS)]
    messages = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": _part(f"question {index}") if parts else f"question {index}"},
        {"role": "assistant", "content": answer},
    ]
    if call:
        messages.insert(2, {"role": "assistant", "content": None, "tool_calls": [_CALL]})
    return {"messages": messages}


def _as_parts(
    rows,
    column = "messages",
    key = "content",
):
    return [
        [_part(t[key]) if isinstance(t[key], str) else t[key] for t in row[column]] for row in rows
    ]


@pytest.mark.parametrize("kind", ["first_row", "later_row", "tool_calls", "array", "second_file"])
def test_chats_that_mix_text_and_parts_load_as_parts(tmp_path, kind):
    rows = [
        _mixed_chat(i, parts = kind != "later_row" or i >= 3000, call = kind == "tool_calls")
        for i in range(3200 if kind == "later_row" else 24)
    ]
    if kind == "second_file":
        plain = [_mixed_chat(i, parts = False) for i in range(8)]
        files = [
            _write_jsonl(tmp_path / "a.jsonl", plain),
            _write_jsonl(tmp_path / "b.jsonl", rows),
        ]
        rows = plain + rows
    elif kind == "array":
        files = str(tmp_path / "chat.json")
        Path(files).write_text(json.dumps(rows, indent = 1), encoding = "utf-8")
    else:
        files = _write_jsonl(tmp_path / "chat.jsonl", rows)

    dataset = _load(files, tmp_path)

    assert [[t["content"] for t in row["messages"]] for row in dataset] == _as_parts(rows)
    if kind == "tool_calls":
        assert dataset[0]["messages"][2]["tool_calls"] == [_CALL]
    assert _load(files, tmp_path)._fingerprint == dataset._fingerprint


def test_only_the_mixed_column_changes(tmp_path):
    rows = [
        {
            "prompt": _mixed_chat(i)["messages"][:2],
            "chosen": [{"role": "assistant", "content": "1"}],
            "turns": [{"from": "human", "value": "a"}, {"from": "gpt", "value": _part("b")}],
            "note": "content",
        }
        for i in range(4)
    ]
    dataset = _load(_write_jsonl(tmp_path / "pairs.jsonl", rows), tmp_path)

    assert [[t["content"] for t in row["prompt"]] for row in dataset] == _as_parts(rows, "prompt")
    assert [[t["value"] for t in r["turns"]] for r in dataset] == _as_parts(rows, "turns", "value")
    assert dataset["chosen"][0] == rows[0]["chosen"]
    assert dataset["note"][0] == "content"


@pytest.mark.parametrize("content", [str, _part], ids = ["text", "parts"])
def test_chats_of_one_kind_keep_their_route(tmp_path, monkeypatch, content):
    import utils.datasets.cache_safe as cache_safe

    monkeypatch.setattr(
        cache_safe, "_json_rows_rebuild", lambda files, kwargs: pytest.fail("rebuilt")
    )
    rows = [{"messages": [{"role": "user", "content": content(f"q{i}")}]} for i in range(4)]

    assert _load(_write_jsonl(tmp_path / "chat.jsonl", rows), tmp_path).to_list() == rows


def test_mixed_chats_load_without_a_writable_cache(tmp_path):
    from utils.datasets.json_rows import json_rows_dataset, json_rows_in_memory

    path = _write_jsonl(tmp_path / "chat.jsonl", [_mixed_chat(i) for i in range(9)])

    saved = json_rows_dataset([path], cache_dir = str(tmp_path / "cache"))
    assert json_rows_in_memory([path]).to_list() == saved.to_list()


def test_text_beside_lists_that_are_no_chat_text_is_not_touched(tmp_path):
    from utils.datasets.json_rows import file_text_beside_parts
    rows = [_chat(0, tool_calls = "none"), _chat(1, tool_calls = [_CALL])]

    assert not file_text_beside_parts([_write_jsonl(tmp_path / "calls.jsonl", rows)])


@pytest.mark.parametrize("value", [["p", "q"], [{"x": 1}]], ids = ["strings", "objects"])
def test_lists_that_are_no_message_parts_are_not_touched(tmp_path, value):
    from utils.datasets.json_rows import file_text_beside_parts
    rows = [{"facts": [{"key": "a", "value": "1"}, {"key": "b", "value": value}]}]

    assert not file_text_beside_parts([_write_jsonl(tmp_path / "facts.jsonl", rows)])


def test_the_first_look_is_bounded(tmp_path, monkeypatch):
    import utils.datasets.json_rows as json_rows

    path = _write_jsonl(tmp_path / "chat.jsonl", [_mixed_chat(i) for i in range(50)])
    assert json_rows.start_mixed([path])
    monkeypatch.setattr(json_rows, "_PEEK_BYTES", 1000)
    assert json_rows.start_mixed([path])
    monkeypatch.setattr(json_rows, "_PEEK_BYTES", 100)
    assert not json_rows.start_mixed([path])
    assert _load(path, tmp_path)[0]["messages"][0]["content"] == _part("be brief")


def test_mixed_tool_arguments_do_not_reread_the_file(tmp_path, monkeypatch):
    import utils.datasets.cache_safe as cache_safe
    import utils.datasets.json_rows as json_rows

    calls = [{**_CALL, "function": {"name": "add", "arguments": a}} for a in ('{"a": 1}', {"a": 1})]
    rows = [_chat(i, tool_calls = [calls[i % 2]]) for i in range(6)]
    path = _write_jsonl(tmp_path / "calls.jsonl", rows)
    try:
        dataset = _load(path, tmp_path)
    except DatasetGenerationError:
        pytest.skip("this datasets version has no Json type")
    monkeypatch.setattr(json_rows, "_row_chunks", lambda *args: pytest.fail("reread"))
    monkeypatch.setattr(cache_safe, "_json_rows_rebuild", lambda *args: pytest.fail("rebuilt"))

    assert _load(path, tmp_path)._fingerprint == dataset._fingerprint


def test_a_failed_load_rebuilds_once(tmp_path, monkeypatch):
    import utils.datasets.cache_safe as cache_safe

    monkeypatch.setattr(cache_safe, "_load_with_cache_retries", _raise_generation_error)
    tries = []
    monkeypatch.setattr(cache_safe, "_json_rows_rebuild", lambda *args: tries.append(args))
    path = _write_jsonl(tmp_path / "chat.jsonl", [_mixed_chat(0)])

    with pytest.raises(DatasetGenerationError):
        _load(path, tmp_path)
    assert len(tries) == 1


def _raise_generation_error(*args):
    raise DatasetGenerationError("no")


def test_a_failed_rewrite_keeps_the_file(tmp_path, monkeypatch):
    import utils.datasets.json_rows as json_rows

    path = Path(_write_jsonl(tmp_path / "seed.jsonl", [_mixed_chat(0)]))
    before = path.read_bytes()

    def full(*args):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(json_rows.os, "replace", full)
        with pytest.raises(OSError):
            json_rows.write_text_as_parts(path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
    json_rows.write_text_as_parts(path)
    assert json.loads(path.read_text())["messages"][0]["content"] == _part("be brief")
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("row", [_chat(1), _mixed_chat(1)], ids = ["text", "mixed"])
@pytest.mark.parametrize("array", [False, True], ids = ["lines", "array"])
def test_invalid_json_names_its_line(tmp_path, row, array):
    bad = '{"messages": [{"role": "user" "content": "x"}]}'
    lines = [json.dumps(row), json.dumps(row), bad]
    path = tmp_path / ("0" * 32 + "_chat" + (".json" if array else ".jsonl"))
    path.write_text("[" + ",\n".join(lines) + "]" if array else "\n".join(lines), encoding = "utf-8")

    with pytest.raises(Exception) as caught:
        _load(str(path), tmp_path)
    if "generating the dataset" in str(caught.value) or "Invalid JSON" in str(caught.value):
        name = "chat.json" if array else "chat.jsonl"
        assert str(caught.value) == f"Invalid JSON at {name}:3: Expecting ',' delimiter"
