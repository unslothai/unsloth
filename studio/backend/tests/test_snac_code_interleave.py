# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Rows, skips, progress and stop boundaries must match a per-scalar .item() loop."""

import ast
import re
import sys
import tempfile
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from datasets import Dataset

from utils.datasets.audio_rows import ArrowRows

_TRAINER = Path(__file__).resolve().parents[1] / "core" / "training" / "trainer.py"


def _load_method(name = "_preprocess_snac_dataset"):
    source = _TRAINER.read_text(encoding = "utf-8")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return textwrap.dedent(ast.get_source_segment(source, node))
    raise AssertionError(f"{name} not found")


_OLD_LOOP = """\
for i in range(codes[0].shape[1]):
    all_codes.append(codes[0][0][i].item() + AUDIO_OFFSET)
    all_codes.append(codes[1][0][2 * i].item() + AUDIO_OFFSET + 4096)
    all_codes.append(codes[2][0][4 * i].item() + AUDIO_OFFSET + (2 * 4096))
    all_codes.append(codes[2][0][(4 * i) + 1].item() + AUDIO_OFFSET + (3 * 4096))
    all_codes.append(codes[1][0][(2 * i) + 1].item() + AUDIO_OFFSET + (4 * 4096))
    all_codes.append(codes[2][0][(4 * i) + 2].item() + AUDIO_OFFSET + (5 * 4096))
    all_codes.append(codes[2][0][(4 * i) + 3].item() + AUDIO_OFFSET + (6 * 4096))
"""


def _old_method(method):
    match = re.search(r"\n( +)all_codes = \[\]\n(.*?)\n\1if len\(all_codes\) == 0:", method, re.S)
    assert match, "SNAC interleave block not found"
    loop = textwrap.indent(_OLD_LOOP, match.group(1))
    return method[: match.start(2)] + loop + method[match.end(2) :]


def _codes_for(row, dtype):
    if row % 11 == 5:
        frames = 0
    else:
        frames = 3 + row % 7
    levels = [
        (torch.arange(frames * rate, dtype = torch.int64) * (row + 1) % 4096).to(dtype).reshape(1, -1)
        for rate in (1, 2, 4)
    ]
    if frames > 2 and row % 3 == 0:
        levels[0][0, 1] = levels[0][0, 0]  # a repeated frame the dedupe drops
        levels[1][0, 2:4] = levels[1][0, 0:2]
        levels[2][0, 4:8] = levels[2][0, 0:4]
    if row % 13 == 6:
        levels[1] = levels[1][:, :1]  # short middle level: catch-and-skip
    if row % 17 == 7:
        levels[2] = levels[2][:, : 4 * frames - 1]
    if row % 19 == 8:
        levels[2] = torch.cat([levels[2], levels[2]], dim = 1)  # longer than needed: ignored
    if row % 23 == 9:
        levels[0] = levels[0].reshape(1, 1, -1)  # 3-D: .item() raises inside the loop
    if row % 29 == 10:
        levels = [level[:, ::1].t().contiguous().t() for level in levels]
    if frames and row % 31 == 11:
        levels[1] = levels[1][:0]  # empty batch (encode always gets batch 1)
    return levels


def _run(
    method,
    rows,
    *,
    stop_after,
    dtype,
    events,
    monkeypatch,
    first_speaker = None,
):
    class Codec:
        @classmethod
        def from_pretrained(cls, name):
            events.append(("codec_load", name))
            return cls()

        def to(self, device):
            events.append(("codec_to", str(device)))
            return self

        def eval(self):
            return self

        def encode(self, waveform):
            return _codes_for(int(waveform[0, 0, 0].item()), dtype)

    class Logger:
        def info(self, message):
            events.append(("info", message))

        def warning(self, message):
            # Malformed codes raise on both sides, with different exception text.
            events.append(("warning", message.split(":")[0]))

    class Tokenizer:
        def encode(
            self,
            text,
            add_special_tokens = True,
        ):
            return [1] + [ord(char) for char in text]

    class Owner:
        max_seq_length = 96
        tokenizer = Tokenizer()

        def __init__(self):
            self.checks = 0
            self.rows_dir = tempfile.TemporaryDirectory()

        def _audio_rows(self, writer_batch_size = 8):
            return ArrowRows(self.rows_dir.name, writer_batch_size)

        @property
        def should_stop(self):
            self.checks += 1
            events.append(("stop_check", self.checks))
            return stop_after is not None and self.checks > stop_after

        def _update_progress(self, **kwargs):
            events.append(("progress", kwargs))

    class Rows:
        column_names = ["audio", "text", "speaker"]

        def __init__(self, count):
            self.rows = [
                {
                    "audio": {"array": np.array([i], dtype = np.float32), "sampling_rate": 24000},
                    "text": "say %d" % i,
                    "speaker": first_speaker if i == 0 else ("alice" if i % 2 else None),
                }
                for i in range(count)
            ]
            if count > 4:
                self.rows[3]["text"] = ""
                self.rows[4]["audio"] = None

        def cast_column(self, column, feature):
            return self

        def __getitem__(self, index):
            return self.rows[index]

        def __len__(self):
            return len(self.rows)

    snac = types.ModuleType("snac")
    snac.SNAC = Codec
    monkeypatch.setitem(sys.modules, "snac", snac)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    namespace = {
        "logger": Logger(),
        "Dataset": Dataset,
        "gc": types.SimpleNamespace(collect = lambda: None),
        "clear_gpu_cache": lambda: None,
        "require_audio_columns": lambda dataset, mapping, label: ("audio", "text", "speaker"),
    }
    exec(method, namespace)
    for helper in ("_encode_audio_rows", "_release_audio_codec_memory"):
        exec(_load_method(helper), namespace)
        setattr(Owner, helper, namespace[helper])
    owner = Owner()
    try:
        dataset = namespace["_preprocess_snac_dataset"](owner, Rows(rows))
    except ValueError as error:
        return ("raised", str(error)), events
    return dataset.to_dict(), events


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32, torch.int16, torch.uint8])
@pytest.mark.parametrize("stop_after", [None, 57])
def test_host_copy_matches_scalar_loop(monkeypatch, dtype, stop_after):
    method = _load_method()
    calls = {"tolist": 0, "item": 0}
    real_tolist, real_item = torch.Tensor.tolist, torch.Tensor.item

    def counting_tolist(self):
        calls["tolist"] += 1
        return real_tolist(self)

    def counting_item(self):
        calls["item"] += 1
        return real_item(self)

    monkeypatch.setattr(torch.Tensor, "tolist", counting_tolist)
    monkeypatch.setattr(torch.Tensor, "item", counting_item)

    results, counts = [], []
    for source in (method, _old_method(method)):
        events = []
        result = _run(
            source,
            120,
            stop_after = stop_after,
            dtype = dtype,
            events = events,
            monkeypatch = monkeypatch,
        )
        results.append((result, events))
        counts.append(dict(calls))
        calls.update(tolist = 0, item = 0)

    assert results[0] == results[1]
    assert any(event[0] == "warning" for event in results[0][1])
    new, old = counts
    assert new["tolist"] > 0 and old["tolist"] == 0
    assert new["item"] < old["item"] // 5


def test_stop_before_any_row_raises_the_same_error(monkeypatch):
    method = _load_method()
    outcomes = []
    for source in (method, _old_method(method)):
        events = []
        result = _run(
            source,
            3,
            stop_after = 0,
            dtype = torch.int64,
            events = events,
            monkeypatch = monkeypatch,
        )
        outcomes.append((result, events))
    assert outcomes[0] == outcomes[1]


def test_the_codec_is_freed_when_no_row_survives(monkeypatch):
    events = []
    result = _run(
        _load_method(),
        3,
        stop_after = 0,
        dtype = torch.int64,
        events = events,
        monkeypatch = monkeypatch,
    )
    assert result[0][0] == "raised"
    assert events.count(("codec_to", "cpu")) == 2


def test_numeric_speaker_zero_gets_the_same_prompt_as_string_zero(monkeypatch):
    method = _load_method()

    def ids(speaker):
        result, _ = _run(
            method,
            1,
            stop_after = None,
            dtype = torch.int64,
            events = [],
            monkeypatch = monkeypatch,
            first_speaker = speaker,
        )
        return result["input_ids"][0]

    assert ids(0) == ids("0")
    assert ids(0) != ids(None)
    assert ids("") == ids(None)
    assert ids(1) == ids("1")


@pytest.mark.parametrize("name", ["_preprocess_snac_dataset", "_preprocess_bicodec_dataset"])
def test_orpheus_and_spark_name_speaker_zero(name):
    (prompt,) = [
        node
        for node in ast.walk(ast.parse(_load_method(name)))
        if isinstance(node, ast.IfExp) and isinstance(node.body, ast.JoinedStr)
    ]
    code = compile(ast.Expression(prompt), name, "eval")

    def text(speaker):
        example = {"source": speaker}
        return eval(
            code, {"example": example, "speaker_col": "source", "has_source": True, "text": "hi"}
        )

    assert [text(speaker) for speaker in (0, 1, "0", "", None)] == [
        "0: hi",
        "1: hi",
        "0: hi",
        "hi",
        "hi",
    ]
