# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import csv
import importlib.util
import io
import json
import os
import unicodedata
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]


def _load(mod_name, rel_path):
    spec = importlib.util.spec_from_file_location(mod_name, _BACKEND / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s3_dataset = _load("s3_dataset_audio_tests", "core/training/s3_dataset.py")


class _FakePaginator:
    def __init__(self, keys):
        self._keys = keys

    def paginate(self, **kwargs):
        prefix = kwargs.get("Prefix")
        contents = [{"Key": k} for k in self._keys if prefix is None or k.startswith(prefix)]
        mid = len(contents) // 2
        yield {"Contents": contents[:mid]}
        yield {"Contents": contents[mid:]}


class _FakeS3Client:
    """The house fake, plus per-key content so a manifest can hold real rows."""

    def __init__(
        self,
        keys,
        contents = None,
    ):
        self._keys = list(keys)
        self._contents = contents or {}
        self.downloaded = []

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        return _FakePaginator(self._keys)

    def download_file(self, bucket, key, local_path, **kwargs):
        self.downloaded.append((bucket, key, local_path))
        callback = kwargs.get("Callback")
        if callback is not None:
            callback(1)
        content = self._contents.get(key, f"content-of:{key}")
        if key.lower().endswith(".parquet") and isinstance(content, str):
            content = _parquet_bytes([{"text": content}])
        if isinstance(content, bytes):
            Path(local_path).write_bytes(content)
        else:
            with open(local_path, "w", encoding = "utf-8", newline = "") as f:
                f.write(content)


def _parquet_bytes(rows, schema = None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    buffer = io.BytesIO()
    table = rows if isinstance(rows, pa.Table) else pa.Table.from_pylist(rows, schema = schema)
    pq.write_table(table, buffer)
    return buffer.getvalue()


def _parquet_rows(path):
    import pyarrow.parquet as pq
    return pq.ParquetFile(path).read().to_pylist()


def _install(
    monkeypatch,
    keys,
    contents = None,
):
    client = _FakeS3Client(keys, contents)
    monkeypatch.setattr(s3_dataset, "boto3_available", lambda: True)
    monkeypatch.setattr(s3_dataset, "_build_s3_client", lambda cfg: client)
    return client


def _cfg(**overrides):
    base = {
        "bucket": "my-bucket",
        "region": "us-east-1",
        "prefix": "datasets/",
        "access_key_id": "AKIA_TEST",
        "secret_access_key": "secret",
        "use_iam_role": False,
    }
    base.update(overrides)
    return base


def _rows(jsonl_path):
    with open(jsonl_path, encoding = "utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_audio_files_download_beside_the_manifest_preserving_structure(monkeypatch, tmp_path):
    _install(
        monkeypatch,
        [
            "datasets/metadata.jsonl",
            "datasets/audio/a.wav",
            "datasets/audio/b.mp3",
            "datasets/notes.txt",
        ],
        contents = {"datasets/metadata.jsonl": '{"audio": "audio/a.wav", "text": "hi"}\n'},
    )

    files = s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))

    assert [os.path.basename(f) for f in files] == ["metadata.jsonl"]
    assert (tmp_path / "audio" / "a.wav").exists()
    assert (tmp_path / "audio" / "b.mp3").exists()
    assert not (tmp_path / "notes.txt").exists()


def test_training_manifest_can_share_a_held_out_clip(monkeypatch, tmp_path):
    train = "datasets/train/rows.csv"
    clip = "datasets/test/shared.wav"
    client = _install(
        monkeypatch,
        [train, "datasets/test/rows.csv", clip, "datasets/test/unused.wav"],
        contents = {train: "audio,text\n../test/shared.wav,hi\n"},
    )
    download = s3_dataset.prepare_s3_dataset_download(_cfg(), dest_dir = str(tmp_path))

    assert [key for _, key, _ in client.downloaded] == [train, clip]
    with open(download.files[0], encoding = "utf-8", newline = "") as f:
        path = next(csv.DictReader(f))["audio"]
    assert download.audio_paths == {path}
    assert Path(path).is_file()


def test_a_manifest_beside_audio_is_not_a_mixed_format_error(monkeypatch, tmp_path):
    _install(
        monkeypatch,
        ["datasets/metadata.csv", "datasets/a.wav", "datasets/b.mp3"],
        contents = {"datasets/metadata.csv": "audio,text\na.wav,hi\n"},
    )
    files = s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    assert [os.path.basename(f) for f in files] == ["metadata.csv"]


def test_two_manifest_formats_beside_audio_is_still_a_mixed_format_error(monkeypatch, tmp_path):
    client = _install(
        monkeypatch,
        ["datasets/metadata.csv", "datasets/extra.parquet", "datasets/a.wav"],
    )
    with pytest.raises(ValueError, match = "mixed dataset formats"):
        s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    assert client.downloaded == []


def test_audio_with_no_manifest_names_whats_missing(monkeypatch, tmp_path):
    _install(monkeypatch, ["datasets/audio/a.wav", "datasets/audio/b.mp3"])
    with pytest.raises(ValueError, match = "manifest"):
        s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))


@pytest.mark.parametrize("suffix", [".jsonl", ".json"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids = ["lf", "crlf"])
def test_s3_json_lines_preserves_unicode_transcript(monkeypatch, tmp_path, suffix, newline):
    rows = [
        {"audio": "audio/a.wav", "text": "first\u0085second\u2028third\u2029fourth"},
        {"audio": "audio/a.wav", "text": "last"},
    ]
    manifest = "".join(json.dumps(row, ensure_ascii = False) + newline for row in rows)
    key = f"datasets/train{suffix}"
    _install(monkeypatch, [key, "datasets/audio/a.wav"], contents = {key: manifest})

    result = s3_dataset.prepare_s3_dataset_download(_cfg(), dest_dir = str(tmp_path))

    audio_path = tmp_path / "audio" / "a.wav"
    assert audio_path.is_file()
    assert _rows(result.files[0]) == [{**row, "audio": str(audio_path)} for row in rows]


def test_jsonl_audio_references_are_rewritten_to_local_paths(monkeypatch, tmp_path):
    manifest = "\n".join(
        [
            json.dumps({"audio": "audio/a.wav", "text": "one"}),
            json.dumps({"audio": "s3://my-bucket/datasets/audio/b.mp3", "text": "two"}),
            json.dumps({"audio": {"path": "audio/a.wav"}, "text": "three"}),
            json.dumps({"audio": "https://example.com/c.wav", "text": "four"}),
            json.dumps({"audio": [{"path": "audio/a.wav"}, "audio/b.mp3"], "text": "five"}),
        ]
    )
    _install(
        monkeypatch,
        ["datasets/metadata.jsonl", "datasets/audio/a.wav", "datasets/audio/b.mp3"],
        contents = {"datasets/metadata.jsonl": manifest + "\n"},
    )

    files = s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    rows = _rows(files[0])

    local_a = str(tmp_path / "audio" / "a.wav")
    local_b = str(tmp_path / "audio" / "b.mp3")
    assert rows[0]["audio"] == local_a
    assert rows[1]["audio"] == local_b
    assert rows[2]["audio"]["path"] == local_a
    assert rows[3]["audio"] == "https://example.com/c.wav"
    assert rows[4]["audio"] == [{"path": local_a}, local_b]
    assert all(os.path.isabs(p) for p in (rows[0]["audio"], rows[1]["audio"]))
    assert rows[0]["text"] == "one"


def test_json_lines_in_a_json_manifest_are_rewritten(monkeypatch, tmp_path):
    manifest = "".join(
        json.dumps({"audio": name, "text": "hi"}) + "\n" for name in ("a.wav", "b.wav")
    )
    _install(
        monkeypatch,
        ["datasets/train.json", "datasets/a.wav", "datasets/b.wav"],
        contents = {"datasets/train.json": manifest},
    )
    files = s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    assert [row["audio"] for row in _rows(files[0])] == [
        str(tmp_path / "a.wav"),
        str(tmp_path / "b.wav"),
    ]


@pytest.mark.parametrize("layout", ["object", "jsonl", "array"])
@pytest.mark.parametrize("audio_value", ["a.wav", {"path": "a.wav", "bytes": None}])
def test_single_record_manifest_rewrites_audio(monkeypatch, tmp_path, layout, audio_value):
    row = {"audio": audio_value, "text": "hello", "speaker": "speaker-1"}
    suffix = ".jsonl" if layout == "jsonl" else ".json"
    key = "datasets/train" + suffix
    payload = [row] if layout == "array" else row
    _install(
        monkeypatch,
        [key, "datasets/a.wav"],
        contents = {key: json.dumps(payload) + "\n"},
    )
    files = s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    loaded = json.loads(Path(files[0]).read_text(encoding = "utf-8"))
    result = loaded[0] if layout == "array" else loaded
    local_audio = str(tmp_path / "a.wav")
    expected_audio = (
        {"path": local_audio, "bytes": None} if isinstance(audio_value, dict) else local_audio
    )
    assert result == {**row, "audio": expected_audio}
    assert Path(local_audio).is_file()


def test_json_manifest_non_record_layout_is_unchanged(tmp_path):
    # A column-oriented object of indexed columns is not a row of audio paths.
    payload = {"audio": {"0": "a.wav"}, "text": {"0": "hello"}}
    path = tmp_path / "train.json"
    path.write_text(json.dumps(payload), encoding = "utf-8")
    s3_dataset._rewrite_json_manifest(
        str(path), lambda value: "/local/a.wav" if value == "a.wav" else None
    )
    assert json.loads(path.read_text(encoding = "utf-8")) == payload


def test_manifest_relative_references_resolve_against_the_manifest_dir(monkeypatch, tmp_path):
    _install(
        monkeypatch,
        ["datasets/train/metadata.jsonl", "datasets/train/clips/a.wav"],
        contents = {
            "datasets/train/metadata.jsonl": json.dumps({"audio": "clips/a.wav", "text": "hi"})
            + "\n"
        },
    )
    files = s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    rows = _rows(files[0])
    assert rows[0]["audio"] == str(tmp_path / "train" / "clips" / "a.wav")


@pytest.mark.parametrize("suffix", [".jsonl", ".json", ".csv"])
@pytest.mark.parametrize(
    "reference,root_audio,nested_audio,expected",
    [
        ("clips/a.wav", True, True, None),
        ("./clips/a.wav", True, True, "train/clips/a.wav"),
        ("s3://my-bucket/datasets/train/clips/a.wav", True, True, "train/clips/a.wav"),
        ("s3://my-bucket/datasets/clips/a.wav", True, True, "clips/a.wav"),
        ("clips/a.wav", False, True, "train/clips/a.wav"),
        ("clips/a.wav", True, False, "clips/a.wav"),
        ("missing.wav", True, True, "missing.wav"),
    ],
)
def test_audio_reference_ambiguity(
    monkeypatch, tmp_path, suffix, reference, root_audio, nested_audio, expected
):
    manifest_key = "datasets/train/rows" + suffix
    row = {"audio": reference, "text": "transcript for selected clip"}
    if suffix == ".csv":
        content = f"audio,text\n{reference},{row['text']}\n"
    else:
        content = json.dumps([row] if suffix == ".json" else row) + "\n"
    keys = [manifest_key]
    if root_audio:
        keys.append("datasets/clips/a.wav")
    if nested_audio:
        keys.append("datasets/train/clips/a.wav")
    client = _install(monkeypatch, keys, contents = {manifest_key: content})

    if expected is None:
        with pytest.raises(ValueError, match = "Ambiguous audio reference") as error:
            s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
        assert reference in str(error.value)
        assert manifest_key in str(error.value)
        assert "./" in str(error.value) and "s3://" in str(error.value)
        assert (tmp_path / "train" / ("rows" + suffix)).read_text() == content
        assert [key for _, key, _ in client.downloaded] == [manifest_key]
        return

    files = s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    with open(files[0], encoding = "utf-8") as handle:
        if suffix == ".csv":
            result = next(csv.DictReader(handle))
        else:
            result = json.load(handle)
            if suffix == ".json":
                result = result[0]
    expected_path = expected if expected == "missing.wav" else str(tmp_path / expected)
    assert result == {"audio": expected_path, "text": row["text"]}


def test_prefix_and_manifest_relative_candidates_can_be_the_same_file(monkeypatch, tmp_path):
    _install(
        monkeypatch,
        ["datasets/metadata.jsonl", "datasets/clips/a.wav"],
        contents = {"datasets/metadata.jsonl": '{"audio": "clips/a.wav", "text": "hi"}\n'},
    )
    files = s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    assert _rows(files[0])[0]["audio"] == str(tmp_path / "clips/a.wav")


def test_csv_audio_references_are_rewritten_to_local_paths(monkeypatch, tmp_path):
    _install(
        monkeypatch,
        ["datasets/metadata.csv", "datasets/audio/a.wav"],
        contents = {
            "datasets/metadata.csv": "audio,text\naudio/a.wav,hello there\nmissing.wav,kept\n"
        },
    )
    files = s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    with open(files[0], encoding = "utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["audio"] == str(tmp_path / "audio" / "a.wav")
    assert rows[0]["text"] == "hello there"
    assert rows[1]["audio"] == "missing.wav"


def test_tabular_only_prefixes_keep_the_flat_layout(monkeypatch, tmp_path):
    _install(monkeypatch, ["datasets/sub/train.parquet", "datasets/other/train.parquet"])
    files = s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    assert sorted(os.path.basename(f) for f in files) == ["train.parquet", "train_1.parquet"]
    assert not (tmp_path / "sub").exists()


def test_a_key_with_dotdot_segments_cannot_escape_the_download_dir(monkeypatch, tmp_path):
    client = _install(
        monkeypatch,
        ["datasets/metadata.jsonl", "datasets/../../evil.wav"],
        contents = {"datasets/metadata.jsonl": '{"audio": "a.wav", "text": "hi"}\n'},
    )
    target = tmp_path / "download"
    target.mkdir()
    with pytest.raises(ValueError, match = "\\.\\."):
        s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(target))
    escaped = tmp_path / "evil.wav"
    assert not escaped.exists()
    assert all("evil" not in key for (_b, key, _p) in client.downloaded)


@pytest.mark.parametrize(
    "parts",
    [
        ["C:evil.txt"],
        ["C:\\Users\\victim\\Startup\\evil.bat"],
        ["\\\\server\\share\\evil.wav"],
        ["audio", "..\\..\\evil.wav"],
        ["\\evil.wav"],
        ["datasets", ".. ", "evil.wav"],
        ["datasets", ". .", "evil.wav"],
        ["datasets\\.. \\evil.wav"],
    ],
)
def test_windows_shaped_keys_cannot_escape_the_download_dir(parts):
    import ntpath
    with pytest.raises(ValueError, match = "S3 key"):
        s3_dataset._contained_local_path("C:\\data\\download", parts, pathmod = ntpath)


@pytest.mark.parametrize(
    "parts", [["train.parquet"], ["audio", "a.wav"], ["audio", "x..y.wav"], ["a\\b.wav"]]
)
def test_ordinary_keys_stay_inside_the_download_dir(parts, tmp_path):
    import ntpath
    assert s3_dataset._contained_local_path(str(tmp_path), parts) == os.path.join(
        str(tmp_path), *parts
    )
    if "\\" not in parts[-1]:
        win = s3_dataset._contained_local_path("C:\\data\\download", parts, pathmod = ntpath)
        assert win == ntpath.join("C:\\data\\download", *parts)


@pytest.mark.parametrize("manifest_format", ["jsonl", "json", "csv"])
@pytest.mark.parametrize(
    "names",
    [
        ("audio/clip.wav", "audio//clip.wav"),
        ("audio/clip.wav", "audio/./clip.wav"),
        ("audio/A.wav", "audio/a.wav"),
        ("audio/caf\u00e9.wav", "audio/cafe\u0301.wav"),
        ("Audio/clip.wav", "audio/clip.wav"),
        ("caf\u00e9/clip.wav", "cafe\u0301/clip.wav"),
    ],
)
def test_audio_aliases_keep_each_recording_and_its_transcript(
    monkeypatch, tmp_path, names, manifest_format
):
    keys = [f"datasets/{name}" for name in names]
    records = [
        {"audio": f"s3://my-bucket/{key}", "text": f"transcript-{i}, heard"}
        for i, key in enumerate(keys)
    ]
    if manifest_format == "csv":
        handle = io.StringIO()
        writer = csv.DictWriter(handle, fieldnames = ["audio", "text"])
        writer.writeheader()
        writer.writerows(records)
        manifest = handle.getvalue()
    elif manifest_format == "json":
        manifest = json.dumps(records)
    else:
        manifest = "\n".join(map(json.dumps, records))
    manifest_key = f"datasets/train.{manifest_format}"
    _install(
        monkeypatch,
        [manifest_key, *keys],
        contents = {
            manifest_key: manifest + "\n",
            keys[0]: "FIRST",
            keys[1]: "SECOND",
        },
    )
    files = s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    if manifest_format == "csv":
        with open(files[0], encoding = "utf-8", newline = "") as handle:
            rows = list(csv.DictReader(handle))
    elif manifest_format == "json":
        rows = json.loads(Path(files[0]).read_text(encoding = "utf-8"))
    else:
        rows = _rows(files[0])
    paths = [row["audio"] for row in rows]
    assert len({unicodedata.normalize("NFC", path).casefold() for path in paths}) == 2
    assert [Path(path).read_text() for path in paths] == ["FIRST", "SECOND"]
    assert [row["text"] for row in rows] == ["transcript-0, heard", "transcript-1, heard"]


@pytest.mark.parametrize(
    "names",
    [("train.jsonl", "./train.jsonl"), ("TRAIN.jsonl", "train.jsonl")],
)
def test_manifest_aliases_keep_all_training_rows(monkeypatch, tmp_path, names):
    keys = [f"datasets/{name}" for name in names]
    _install(
        monkeypatch,
        [*keys, "datasets/audio/clip.wav"],
        contents = {
            key: json.dumps({"audio": "audio/clip.wav", "text": f"transcript-{i}"}) + "\n"
            for i, key in enumerate(keys)
        },
    )
    files = s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    assert len({unicodedata.normalize("NFC", path).casefold() for path in files}) == 2
    assert [row["text"] for path in files for row in _rows(path)] == [
        "transcript-0",
        "transcript-1",
    ]
    assert all(Path(_rows(path)[0]["audio"]).is_file() for path in files)


def test_audio_alias_suffixes_do_not_overwrite_another_object(monkeypatch, tmp_path):
    keys = ["datasets/audio/clip.wav", "datasets/audio//clip.wav", "datasets/audio/clip_1.wav"]
    _install(
        monkeypatch,
        ["datasets/metadata.jsonl", *keys],
        contents = {
            "datasets/metadata.jsonl": "\n".join(
                json.dumps({"audio": f"s3://my-bucket/{key}"}) for key in keys
            )
            + "\n",
            **{key: f"recording-{i}" for i, key in enumerate(keys)},
        },
    )
    files = s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    assert [Path(row["audio"]).read_text() for row in _rows(files[0])] == [
        "recording-0",
        "recording-1",
        "recording-2",
    ]


@pytest.mark.parametrize("existing_name", ["metadata.jsonl", "audio/clip.wav"])
def test_structured_download_keeps_existing_local_files(monkeypatch, tmp_path, existing_name):
    existing = tmp_path / existing_name
    existing.parent.mkdir(parents = True, exist_ok = True)
    existing.write_text("KEEP")
    _install(
        monkeypatch,
        ["datasets/metadata.jsonl", "datasets/audio/clip.wav"],
        contents = {
            "datasets/metadata.jsonl": '{"audio":"audio/clip.wav","text":"new sample"}\n',
            "datasets/audio/clip.wav": "NEW",
        },
    )
    files = s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    assert existing.read_text() == "KEEP"
    assert Path(_rows(files[0])[0]["audio"]).read_text() == "NEW"


@pytest.mark.parametrize("names", [("clip.wav", "/clip.wav"), ("A.wav", "a.wav")])
def test_parquet_audio_aliases_download_every_object(monkeypatch, tmp_path, names):
    keys = [f"datasets/audio/{name}" for name in names]
    _install(
        monkeypatch,
        ["datasets/train.parquet", *keys],
        contents = {keys[0]: "FIRST", keys[1]: "SECOND"},
    )
    files = s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    assert files == [str(tmp_path / "train.parquet")]
    audio = sorted(path.read_text() for path in (tmp_path / "audio").iterdir())
    assert audio == ["FIRST", "SECOND"]


def test_parquet_download_keeps_existing_audio(monkeypatch, tmp_path):
    existing = tmp_path / "clip.wav"
    existing.write_text("KEEP")
    _install(monkeypatch, ["datasets/train.parquet", "datasets/clip.wav"])
    files = s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    assert files == [str(tmp_path / "train.parquet")]
    assert existing.read_text() == "KEEP"
    assert (tmp_path / "clip_1.wav").read_text() == "content-of:datasets/clip.wav"


@pytest.mark.parametrize("second_key", ["./train.parquet", "TRAIN.parquet"])
def test_parquet_manifest_aliases_keep_both_shards(monkeypatch, tmp_path, second_key):
    _install(
        monkeypatch,
        ["datasets/train.parquet", f"datasets/{second_key}", "datasets/clip.wav"],
        contents = {
            "datasets/train.parquet": "FIRST",
            f"datasets/{second_key}": "SECOND",
        },
    )
    files = s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    assert [_parquet_rows(path)[0]["text"] for path in files] == ["FIRST", "SECOND"]
    assert (tmp_path / "clip.wav").is_file()


def test_parquet_audio_without_collisions_keeps_its_paths(monkeypatch, tmp_path):
    _install(monkeypatch, ["datasets/train.parquet", "datasets/audio/clip.wav"])
    files = s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    assert files == [str(tmp_path / "train.parquet")]
    assert (tmp_path / "audio" / "clip.wav").read_text() == "content-of:datasets/audio/clip.wav"


@pytest.mark.parametrize("layout", ["string", "struct", "list"])
@pytest.mark.parametrize(
    "reference", ["audio/a.wav", "./audio/a.wav", "s3://my-bucket/datasets/train/audio/a.wav"]
)
def test_parquet_audio_references_resolve_to_the_downloaded_recording(
    monkeypatch, tmp_path, layout, reference
):
    value = reference if layout == "string" else {"path": reference, "bytes": None}
    if layout == "list":
        value = [value, None]
    row = {"audio": value, "text": "transcript", "speaker_id": 7}
    _install(
        monkeypatch,
        ["datasets/train/rows.parquet", "datasets/train/audio/a.wav"],
        contents = {"datasets/train/rows.parquet": _parquet_bytes([row])},
    )
    download = s3_dataset.prepare_s3_dataset_download(_cfg(), dest_dir = str(tmp_path))
    path = str(tmp_path / "train" / "audio" / "a.wav")
    expected = path if layout == "string" else {"path": path, "bytes": None}
    if layout == "list":
        expected = [expected, None]
    assert _parquet_rows(download.files[0]) == [{**row, "audio": expected}]
    assert Path(path).is_file()


def test_parquet_rewrite_preserves_hf_audio_schema_and_embedded_bytes(monkeypatch, tmp_path):
    import struct
    import wave

    import datasets
    import pyarrow.parquet as pq

    features = datasets.Features(
        {"audio": datasets.Audio(decode = False), "text": datasets.Value("string")}
    )
    rows = [
        {"audio": {"path": "a.wav", "bytes": None}, "text": "external"},
        {"audio": {"path": None, "bytes": b"embedded recording"}, "text": "embedded"},
        {"audio": None, "text": "missing"},
    ]
    schema = features.arrow_schema.with_metadata(
        {**features.arrow_schema.metadata, b"source": b"keep metadata"}
    )
    recording = io.BytesIO()
    samples = struct.pack("<4h", 42, 2048, -42, -2048)
    with wave.open(recording, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(samples)
    _install(
        monkeypatch,
        ["datasets/rows.parquet", "datasets/a.wav"],
        contents = {
            "datasets/rows.parquet": _parquet_bytes(rows, schema),
            "datasets/a.wav": recording.getvalue(),
        },
    )
    download = s3_dataset.prepare_s3_dataset_download(_cfg(), dest_dir = str(tmp_path))
    assert pq.ParquetFile(download.files[0]).schema_arrow.equals(schema, check_metadata = True)
    loaded = datasets.load_dataset("parquet", data_files = download.files, split = "train")
    assert loaded.features == features
    assert loaded[0]["audio"]["path"] == str(tmp_path / "a.wav")
    with wave.open(loaded[0]["audio"]["path"], "rb") as wav:
        assert wav.getframerate() == 16000
        assert wav.readframes(4) == samples
    assert loaded[1] == rows[1] and loaded[2] == rows[2]


def test_parquet_rewrite_uses_the_allocated_names_for_colliding_audio(monkeypatch, tmp_path):
    keys = ["datasets/audio/clip.wav", "datasets/audio//clip.wav"]
    rows = [{"audio": f"s3://my-bucket/{key}", "text": key} for key in keys]
    _install(
        monkeypatch,
        ["datasets/rows.parquet", *keys],
        contents = {
            "datasets/rows.parquet": _parquet_bytes(rows),
            keys[0]: "FIRST",
            keys[1]: "SECOND",
        },
    )
    download = s3_dataset.prepare_s3_dataset_download(_cfg(), dest_dir = str(tmp_path))
    loaded = _parquet_rows(download.files[0])
    assert loaded[0]["audio"] != loaded[1]["audio"]
    assert [Path(row["audio"]).read_text() for row in loaded] == ["FIRST", "SECOND"]
    assert [row["text"] for row in loaded] == keys


def test_parquet_without_matching_references_stays_byte_identical(monkeypatch, tmp_path):
    rows = [
        {"audio": None, "text": "keep"},
        {"audio": "https://example.com/a.wav", "text": "remote"},
    ]
    original = _parquet_bytes(rows)
    _install(
        monkeypatch,
        ["datasets/rows.parquet", "datasets/a.wav"],
        contents = {"datasets/rows.parquet": original},
    )
    download = s3_dataset.prepare_s3_dataset_download(_cfg(), dest_dir = str(tmp_path))
    assert Path(download.files[0]).read_bytes() == original


def test_parquet_ambiguity_in_a_later_batch_preserves_the_manifest(monkeypatch, tmp_path):
    rows = [{"audio": "s3://my-bucket/datasets/a.wav", "text": "safe"}] * 1100
    rows.append({"audio": "a.wav", "text": "ambiguous"})
    original = _parquet_bytes(rows)
    client = _install(
        monkeypatch,
        ["datasets/train/rows.parquet", "datasets/a.wav", "datasets/train/a.wav"],
        contents = {"datasets/train/rows.parquet": original},
    )
    with pytest.raises(ValueError, match = "Ambiguous audio reference"):
        s3_dataset.prepare_s3_dataset_download(_cfg(), dest_dir = str(tmp_path))
    manifest = tmp_path / "train" / "rows.parquet"
    assert manifest.read_bytes() == original
    assert list(manifest.parent.iterdir()) == [manifest]
    assert [key for _, key, _ in client.downloaded] == ["datasets/train/rows.parquet"]


def test_parquet_write_failure_preserves_the_manifest_and_removes_staging(monkeypatch, tmp_path):
    import errno
    import pyarrow.parquet as pq

    original = _parquet_bytes([{"audio": "a.wav", "text": "keep on failure"}])
    client = _install(
        monkeypatch,
        ["datasets/rows.parquet", "datasets/a.wav"],
        contents = {"datasets/rows.parquet": original},
    )

    def full_disk(*args, **kwargs):
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(pq.ParquetWriter, "write_table", full_disk)
    with pytest.raises(OSError, match = "disk full"):
        s3_dataset.prepare_s3_dataset_download(_cfg(), dest_dir = str(tmp_path))
    manifest = tmp_path / "rows.parquet"
    assert manifest.read_bytes() == original
    assert list(tmp_path.iterdir()) == [manifest]
    assert [key for _, key, _ in client.downloaded] == ["datasets/rows.parquet"]


@pytest.mark.parametrize("kind", ["time", "timestamp", "uuid"])
@pytest.mark.parametrize("reference", ["a.wav", "other.wav"])
def test_parquet_rewrite_keeps_unrelated_arrow_columns(monkeypatch, tmp_path, kind, reference):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if kind == "uuid":
        metadata = pa.array([bytes(range(16)), None], type = pa.uuid())
    else:
        value, dtype = (
            (45_296_789_123_456, pa.time64("ns"))
            if kind == "time"
            else (253_402_300_800_000, pa.timestamp("ms"))
        )
        metadata = pa.array([value, None], type = pa.int64()).cast(dtype)
    schema = pa.schema(
        [pa.field("audio", pa.string()), pa.field("metadata", metadata.type)],
        metadata = {b"source": b"keep metadata"},
    )
    table = pa.Table.from_arrays([pa.array([reference, None]), metadata], schema = schema)
    original = _parquet_bytes(table)
    _install(
        monkeypatch,
        ["datasets/rows.parquet", "datasets/a.wav"],
        contents = {"datasets/rows.parquet": original},
    )

    download = s3_dataset.prepare_s3_dataset_download(_cfg(), dest_dir = str(tmp_path))

    actual = pq.read_table(download.files[0])
    assert actual.schema.equals(schema, check_metadata = True)
    assert actual["metadata"].equals(table["metadata"])
    expected = str(tmp_path / "a.wav") if reference == "a.wav" else reference
    assert actual["audio"].to_pylist() == [expected, None]
    if reference != "a.wav":
        assert Path(download.files[0]).read_bytes() == original


@pytest.mark.parametrize("layout", ["struct", "list", "large-list", "fixed-list"])
@pytest.mark.parametrize("kind", ["time", "timestamp"])
def test_parquet_audio_path_keeps_its_nested_metadata(monkeypatch, tmp_path, layout, kind):
    import pyarrow as pa
    import pyarrow.parquet as pq

    value, dtype = (
        (45_296_789_123_456, pa.time64("ns"))
        if kind == "time"
        else (253_402_300_800_000, pa.timestamp("ms"))
    )
    metadata = pa.array([value, None, value + 1, value + 2], type = pa.int64()).cast(dtype)

    def audio(paths):
        values = pa.StructArray.from_arrays(
            [pa.array(paths), metadata, pa.array(["a.wav"] * 4)],
            names = ["path", "metadata", "label"],
            mask = pa.array([False, True, False, False]),
        )
        if layout == "struct":
            return values
        if layout == "fixed-list":
            return pa.FixedSizeListArray.from_arrays(values, 2)
        if layout == "large-list":
            return pa.LargeListArray.from_arrays(pa.array([0, 2, 2, 4], type = pa.int64()), values)
        return pa.ListArray.from_arrays(pa.array([0, 2, 2, 4], type = pa.int32()), values)

    original = _parquet_bytes(
        pa.Table.from_arrays([audio(["a.wav", None, "remote.wav", "a.wav"])], names = ["audio"])
    )
    _install(
        monkeypatch,
        ["datasets/rows.parquet", "datasets/a.wav"],
        contents = {"datasets/rows.parquet": original},
    )

    download = s3_dataset.prepare_s3_dataset_download(_cfg(), dest_dir = str(tmp_path))

    local = str(tmp_path / "a.wav")
    expected = pq.read_table(
        io.BytesIO(
            _parquet_bytes(
                pa.Table.from_arrays([audio([local, None, "remote.wav", local])], names = ["audio"])
            )
        )
    )
    assert pq.read_table(download.files[0]).equals(expected, check_metadata = True)


@pytest.mark.parametrize("kind", ["large-string", "string-view", "dictionary"])
def test_parquet_rewrite_keeps_supported_string_types(monkeypatch, tmp_path, kind):
    import pyarrow as pa
    import pyarrow.parquet as pq

    dtype = {
        "large-string": pa.large_string(),
        "string-view": pa.string_view(),
        "dictionary": pa.dictionary(pa.int8(), pa.string()),
    }[kind]
    original = _parquet_bytes(pa.table({"audio": pa.array(["a.wav", None], type = dtype)}))
    _install(
        monkeypatch,
        ["datasets/rows.parquet", "datasets/a.wav"],
        contents = {"datasets/rows.parquet": original},
    )

    download = s3_dataset.prepare_s3_dataset_download(_cfg(), dest_dir = str(tmp_path))

    actual = pq.read_table(download.files[0])
    assert actual.schema.equals(pq.read_schema(io.BytesIO(original)), check_metadata = True)
    assert actual["audio"].to_pylist() == [str(tmp_path / "a.wav"), None]


def test_parquet_nested_audio_metadata_survives_batch_boundaries(monkeypatch, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    count = 1100
    metadata = pa.array(range(45_296_789_123_456, 45_296_789_123_456 + count * 2)).cast(
        pa.time64("ns")
    )

    def audio(path):
        values = pa.StructArray.from_arrays(
            [pa.array([path, None] * count), metadata], names = ["path", "metadata"]
        )
        return pa.ListArray.from_arrays(pa.array(range(0, count * 2 + 1, 2)), values)

    original = _parquet_bytes(pa.Table.from_arrays([audio("a.wav")], names = ["audio"]))
    _install(
        monkeypatch,
        ["datasets/rows.parquet", "datasets/a.wav"],
        contents = {"datasets/rows.parquet": original},
    )

    download = s3_dataset.prepare_s3_dataset_download(_cfg(), dest_dir = str(tmp_path))

    expected = pq.read_table(
        io.BytesIO(
            _parquet_bytes(pa.Table.from_arrays([audio(str(tmp_path / "a.wav"))], names = ["audio"]))
        )
    )
    assert pq.read_table(download.files[0]).equals(expected, check_metadata = True)


@pytest.mark.parametrize("large", [False, True])
def test_parquet_rewrite_accepts_sliced_list_batches(monkeypatch, tmp_path, large):
    import pyarrow as pa
    import pyarrow.parquet as pq

    dtype = pa.large_list(pa.string()) if large else pa.list_(pa.string())
    rows = [[], ["a.wav"], None, ["other.wav"]]
    original = _parquet_bytes(pa.table({"audio": pa.array(rows, type = dtype)}))
    _install(
        monkeypatch,
        ["datasets/rows.parquet", "datasets/a.wav"],
        contents = {"datasets/rows.parquet": original},
    )
    iterate = pq.ParquetFile.iter_batches

    def sliced_batches(self, *args, **kwargs):
        for batch in iterate(self, *args, **kwargs):
            padded = pa.RecordBatch.from_arrays(
                [pa.concat_arrays([pa.nulls(1, type = col.type), col]) for col in batch.columns],
                schema = batch.schema,
            )
            yield padded.slice(1)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", sliced_batches)

    download = s3_dataset.prepare_s3_dataset_download(_cfg(), dest_dir = str(tmp_path))

    assert _parquet_rows(download.files[0]) == [
        {"audio": []},
        {"audio": [str(tmp_path / "a.wav")]},
        {"audio": None},
        {"audio": ["other.wav"]},
    ]


def _clip_keys(count):
    return [f"datasets/clips/c{i:02d}.wav" for i in range(count)]


def _clip_manifest(count):
    return "".join(
        json.dumps({"audio": f"clips/c{i:02d}.wav", "text": f"t{i}"}) + "\n" for i in range(count)
    )


def _tree(root):
    found = {}
    for path in sorted(Path(root).rglob("*")):
        if path.is_file():
            data = path.read_bytes()
            # The manifest stores the root JSON-escaped (doubled backslashes on Windows).
            for form in (json.dumps(str(root))[1:-1], str(root)):
                data = data.replace(form.encode(), b"<ROOT>")
            found[path.relative_to(root).as_posix()] = data
    return found


def test_parallel_audio_download_matches_the_serial_result(monkeypatch, tmp_path):
    keys = ["datasets/metadata.jsonl", *_clip_keys(20), "datasets/other/c00.wav"]
    contents = {"datasets/metadata.jsonl": _clip_manifest(20)}
    results = {}
    for workers in (1, 8):
        monkeypatch.setattr(s3_dataset, "_AUDIO_DOWNLOAD_WORKERS", workers)
        client = _install(monkeypatch, keys, contents)
        dest = tmp_path / f"w{workers}"
        download = s3_dataset.prepare_s3_dataset_download(_cfg(), dest_dir = str(dest))
        relative = lambda path: os.path.relpath(path, dest)
        results[workers] = (
            [relative(f) for f in download.files],
            sorted(relative(p) for p in download.audio_paths),
            sorted(key for _, key, _ in client.downloaded),
            _tree(dest),
        )
    assert results[1] == results[8]
    assert len(results[8][1]) == 21


def test_manifests_download_serially_before_any_audio(monkeypatch, tmp_path):
    import threading

    client = _install(
        monkeypatch,
        ["datasets/a.jsonl", "datasets/b.jsonl", *_clip_keys(10)],
        {"datasets/a.jsonl": _clip_manifest(10), "datasets/b.jsonl": _clip_manifest(1)},
    )
    threads = {}
    original = client.download_file

    def download_file(bucket, key, local_path, **kwargs):
        threads[key] = threading.current_thread() is threading.main_thread()
        original(bucket, key, local_path, **kwargs)

    client.download_file = download_file
    s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    order = [key for _, key, _ in client.downloaded]
    assert order[:2] == ["datasets/a.jsonl", "datasets/b.jsonl"]
    assert threads["datasets/a.jsonl"] and threads["datasets/b.jsonl"]
    assert not any(threads[key] for key in _clip_keys(10))


def test_pooled_audio_downloads_use_one_connection_each(monkeypatch, tmp_path):
    pytest.importorskip("boto3")
    client = _install(
        monkeypatch,
        ["datasets/a.jsonl", *_clip_keys(4)],
        {"datasets/a.jsonl": _clip_manifest(4)},
    )
    configs = {}
    original = client.download_file

    def download_file(bucket, key, local_path, **kwargs):
        configs[key] = kwargs.get("Config")
        original(bucket, key, local_path, **kwargs)

    client.download_file = download_file
    s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    assert configs["datasets/a.jsonl"] is None
    for key in _clip_keys(4):
        assert configs[key].use_threads is False
        assert configs[key].preferred_transfer_client == "classic"


def test_bad_manifest_fails_before_any_of_many_audio_downloads(monkeypatch, tmp_path):
    manifest = "datasets/train/rows.jsonl"
    client = _install(
        monkeypatch,
        [manifest, "datasets/clips/a.wav", "datasets/train/clips/a.wav", *_clip_keys(10)],
        {manifest: json.dumps({"audio": "clips/a.wav", "text": "x"}) + "\n"},
    )
    with pytest.raises(ValueError, match = "Ambiguous audio reference"):
        s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    assert [key for _, key, _ in client.downloaded] == [manifest]


def test_parallel_audio_errors_raise_the_earliest_key(monkeypatch, tmp_path):
    import threading
    import time

    keys = _clip_keys(30)
    client = _install(
        monkeypatch, ["datasets/metadata.jsonl", *keys], {"datasets/metadata.jsonl": "{}\n"}
    )
    later_failed = threading.Event()
    earliest_failed = threading.Event()
    original = client.download_file

    def download_file(bucket, key, local_path, **kwargs):
        if key == keys[3]:
            later_failed.wait(5)
            time.sleep(0.05)
            earliest_failed.set()
            raise OSError(f"boom {key}")
        if key == keys[10]:
            later_failed.set()
            raise OSError(f"boom {key}")
        if key in keys[11:]:
            # Later keys hold their slots until keys[3] fails, so keys[-1] starts only on a submission bug.
            earliest_failed.wait(5)
        original(bucket, key, local_path, **kwargs)

    client.download_file = download_file
    with pytest.raises(OSError, match = "boom datasets/clips/c03.wav"):
        s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    started = {key for _, key, _ in client.downloaded}
    assert keys[-1] not in started
    assert len(started) < len(keys)


def test_parallel_audio_cancel_stops_new_downloads(monkeypatch, tmp_path):
    import threading

    keys = _clip_keys(40)
    client = _install(
        monkeypatch, ["datasets/metadata.jsonl", *keys], {"datasets/metadata.jsonl": "{}\n"}
    )
    monkeypatch.setattr(s3_dataset.tempfile, "mkdtemp", lambda **kwargs: str(tmp_path / "owned"))
    cancelled = threading.Event()
    lock = threading.Lock()
    started_before_cancel = []
    started_after_cancel = []
    original = client.download_file

    def download_file(bucket, key, local_path, **kwargs):
        # Cancel on the sixth start, whichever key; a descheduled worker can reorder keys.
        with lock:
            if cancelled.is_set():
                started_after_cancel.append(key)
            else:
                started_before_cancel.append(key)
                if len(started_before_cancel) == 6:
                    cancelled.set()
        original(bucket, key, local_path, **kwargs)

    client.download_file = download_file
    with pytest.raises(s3_dataset.S3DownloadCancelled):
        s3_dataset.prepare_s3_dataset_download(_cfg(), cancel_callback = cancelled.is_set)
    assert len(started_before_cancel) == 6
    # Nothing is submitted once cancelled: only futures already queued can still start.
    assert len(started_after_cancel) < s3_dataset._AUDIO_DOWNLOAD_WORKERS
    assert len(client.downloaded) < 6 + s3_dataset._AUDIO_DOWNLOAD_WORKERS
    assert not (tmp_path / "owned").exists()


def test_tabular_only_downloads_stay_serial(monkeypatch, tmp_path):
    def no_pool(*args, **kwargs):
        raise AssertionError("the manifest-only path must not use a thread pool")

    monkeypatch.setattr(s3_dataset, "ThreadPoolExecutor", no_pool)
    _install(monkeypatch, [f"datasets/s{i}/train.parquet" for i in range(5)])
    files = s3_dataset.download_s3_dataset(_cfg(), dest_dir = str(tmp_path))
    assert len(files) == 5
