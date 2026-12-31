# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import gc
import importlib
import sys
import types
import weakref
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import transformers
from datasets import Audio, Dataset, Features, Value

from utils.datasets.audio_rows import ArrowRows

_STUBBED: list = []


def _stub_if_missing(name, attrs):
    if name in sys.modules:
        return
    try:
        importlib.import_module(name)
        return
    except Exception:  # noqa: BLE001 - any import failure means "not usable here", so stub it
        pass
    _STUBBED.append(name)
    mod = types.ModuleType(name)
    mod.__spec__ = None
    for attr in attrs:
        setattr(mod, attr, MagicMock())
    sys.modules[name] = mod


_stub_if_missing("unsloth", ("FastLanguageModel", "FastVisionModel", "is_bfloat16_supported"))
_stub_if_missing("unsloth.chat_templates", ("get_chat_template",))
_stub_if_missing("trl", ("SFTTrainer", "SFTConfig"))

from core.training import trainer as tmod  # noqa: E402

for _name in reversed(_STUBBED):
    sys.modules.pop(_name, None)


def _csm_row(i, samples = 4000):
    g = torch.Generator().manual_seed(i)
    return {
        "input_ids": torch.randint(0, 1000, (256,), generator = g),
        "attention_mask": torch.ones(256, dtype = torch.long),
        "labels": torch.randint(-100, 1000, (256,), generator = g),
        "input_values": torch.randn(1, samples, generator = g),
        "input_values_cutoffs": torch.tensor([samples - i]),
    }


def _assert_same(a: Dataset, b: Dataset):
    assert a.features == b.features
    assert a.data.table.combine_chunks().equals(b.data.table.combine_chunks())
    assert a.to_dict() == b.to_dict()


@pytest.mark.parametrize("n, batch", [(1, 8), (8, 8), (19, 8), (19, 100)])
@pytest.mark.parametrize(
    "make",
    [
        _csm_row,
        lambda i: {"input_ids": list(range(i, 3 * i + 5)), "labels": list(range(i, 3 * i + 5))},
        lambda i: {"text": f"<|speaker|> row {i} " * (i + 1)},
    ],
    ids = ["csm", "token_ids", "text"],
)
def test_arrow_rows_build_the_from_list_dataset(tmp_path, n, batch, make):
    rows = ArrowRows(tmp_path, writer_batch_size = batch)
    for i in range(n):
        rows.append(make(i))
    assert len(rows) == n
    built = rows.dataset()
    assert built.cache_files and built.cache_files[0]["filename"] == rows.path
    _assert_same(built, Dataset.from_list([make(i) for i in range(n)]))


def test_arrow_rows_hold_no_more_than_one_writer_batch(tmp_path):
    rows = ArrowRows(tmp_path, writer_batch_size = 4)
    first = _csm_row(0)
    alive = weakref.ref(first["input_values"])
    rows.append(first)
    del first
    for i in range(1, 8):
        rows.append(_csm_row(i))
    gc.collect()
    # A list (the old path) kept every row's tensors until from_list.
    assert alive() is None
    assert len(rows.dataset()) == 8


def test_an_empty_arrow_rows_closes_without_a_dataset(tmp_path):
    rows = ArrowRows(tmp_path)
    assert not rows
    rows.close()


class _Clips:
    column_names = ["audio", "text", "source"]

    def __init__(
        self,
        n,
        damaged = (),
        texts = None,
        speakers = (),
    ):
        self.n, self.damaged, self.texts = n, damaged, texts or {}
        self.speakers = dict(enumerate(speakers))

    def cast_column(self, *args, **kwargs):
        return self

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        if idx in self.damaged:
            raise RuntimeError("could not decode clip")
        return {
            "audio": {"array": np.full(1000 + idx, idx, dtype = np.float32), "sampling_rate": 24000},
            "text": self.texts.get(idx, f"clip {idx}"),
            "source": self.speakers.get(idx, str(idx % 2)),
        }


class _Processor:
    def __init__(
        self,
        trainer = None,
        stop_after = None,
        bad = (),
    ):
        self.tokenizer = types.SimpleNamespace(init_kwargs = {})
        self.trainer, self.stop_after, self.bad, self.calls = trainer, stop_after, bad, 0
        self.turns = []

    def apply_chat_template(self, conversation, **kwargs):
        self.calls += 1
        turn = conversation[0]
        if not turn["role"].isdigit():
            raise ValueError("The role must be an integer or a stringified integer")
        self.turns.append((turn["role"], turn["content"][0]["text"]))
        if self.stop_after is not None and self.calls == self.stop_after:
            self.trainer.should_stop = True
        audio = torch.from_numpy(conversation[0]["content"][1]["path"])
        idx = int(audio[0])
        if idx in self.bad:
            raise RuntimeError("bad clip")
        out = _csm_row(idx, samples = audio.numel())
        return {k: v[None] for k, v in out.items()}


@pytest.fixture
def csm_trainer(monkeypatch):
    monkeypatch.setattr(tmod, "should_use_mlx_training_backend", lambda: False)
    t = tmod.UnslothTrainer()
    t.model_name = "org/csm"

    def run(
        n,
        damaged = (),
        texts = None,
        speakers = (),
        mapping = None,
        **processor_kwargs,
    ):
        processor = _Processor(t, **processor_kwargs)
        t.turns = processor.turns
        monkeypatch.setattr(
            transformers.AutoProcessor, "from_pretrained", lambda *a, **k: processor
        )
        t.should_stop = False
        return t._preprocess_csm_dataset(_Clips(n, damaged, texts, speakers), mapping)

    return t, run


@pytest.mark.parametrize(
    "n, kwargs, kept",
    [
        (11, {}, list(range(11))),
        (11, {"bad": (3, 9)}, [0, 1, 2, 4, 5, 6, 7, 8, 10]),
        # A stop during the fifth clip still keeps that clip's row.
        (11, {"stop_after": 5}, [0, 1, 2, 3, 4]),
        (4, {"damaged": (0, 2)}, [1, 3]),
        (4, {"texts": {1: None, 2: ""}}, [0, 3]),
    ],
)
def test_csm_preprocessing_builds_the_from_list_dataset(csm_trainer, n, kwargs, kept):
    t, run = csm_trainer
    built = run(n, **kwargs)
    expected = Dataset.from_list([_csm_row(i, samples = 1000 + i) for i in kept])
    _assert_same(built, expected)
    assert built.cache_files[0]["filename"].startswith(t._audio_rows_dir.name)


def test_csm_preprocessing_with_no_valid_clip_still_raises(csm_trainer):
    _, run = csm_trainer
    with pytest.raises(ValueError, match = "No valid examples after CSM preprocessing"):
        run(3, bad = (0, 1, 2))


def test_when_no_clip_can_be_read_the_error_names_the_cause(csm_trainer):
    _, run = csm_trainer
    with pytest.raises(ValueError, match = r"\(skipped 3\): could not decode clip"):
        run(3, damaged = (0, 1, 2))


def test_a_failed_row_write_is_not_counted_as_a_bad_clip(csm_trainer, monkeypatch):
    _, run = csm_trainer

    def full_disk(self, row):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(ArrowRows, "append", full_disk)
    with pytest.raises(OSError, match = "No space left on device"):
        run(3)


def test_each_clip_is_decoded_once(csm_trainer, monkeypatch):
    _, run = csm_trainer
    reads = []

    class Clip(dict):
        def __getitem__(self, key):
            reads.append(key)
            return super().__getitem__(key)

        def get(
            self,
            key,
            default = None,
        ):
            return self[key] if key in self else default

    row = _Clips.__getitem__
    monkeypatch.setattr(
        _Clips,
        "__getitem__",
        lambda self, idx: {**row(self, idx), "audio": Clip(row(self, idx)["audio"])},
    )
    run(3)

    assert reads.count("array") == 3


@pytest.mark.parametrize(
    "speakers, mapping, roles",
    [
        ((None, 0, "", float("nan"), " ", "3"), None, "000003"),
        # pandas saves a number column with gaps as floats.
        ((0.0, float("nan"), 2.0), None, "002"),
        # The user left the existing source column unmapped.
        (("ann", "8"), {"audio": "audio", "text": "text"}, "00"),
        # An eval file without the column the training file was mapped with.
        (("7", "8"), {"audio": "audio", "text": "text", "narrator": "speaker_id"}, "00"),
    ],
)
def test_csm_rows_without_a_speaker_are_speaker_0(csm_trainer, speakers, mapping, roles):
    t, run = csm_trainer
    run(len(speakers), speakers = speakers, mapping = mapping)
    assert t.turns == [(role, f"clip {i}") for i, role in enumerate(roles)]
    assert not t.training_progress.warnings


@pytest.mark.parametrize("raw, rows_cast", [(True, 2), (False, 3)], ids = ["raw", "audio"])
def test_csm_copies_a_selection_only_for_raw_clips(csm_trainer, monkeypatch, raw, rows_cast):
    t, _ = csm_trainer
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **k: _Processor())
    columns = {"text": ["a", "b", "c"], "source": ["ann", "bob", "cy"]}
    if raw:
        columns["audio"] = [{"array": [0.0], "sampling_rate": 24000}] * 3
        features = None
    else:
        columns["audio"] = ["a.wav", "b.wav", "c.wav"]
        features = Features(text = Value("string"), source = Value("string"), audio = Audio())
    cast = []

    def cast_column(self, *args, **kwargs):
        cast.append(self)
        raise InterruptedError

    monkeypatch.setattr(Dataset, "cast_column", cast_column)
    with pytest.raises(InterruptedError):
        t._preprocess_csm_dataset(
            Dataset.from_dict(columns, features = features).select([2, 0]),
            {"audio": "audio", "text": "text"},
        )
    assert cast[0].data.num_rows == rows_cast
    assert list(cast[0]["text"]) == ["c", "a"]


def test_csm_says_that_rows_with_a_named_speaker_are_skipped(csm_trainer):
    t, run = csm_trainer
    assert len(run(3, speakers = ("ann", None, 1.5))) == 1
    assert any("2 of 3 rows were skipped" in w for w in t.training_progress.warnings)


def test_a_transcript_can_be_a_number(csm_trainer):
    t, run = csm_trainer
    run(4, texts = {0: 0, 1: 7, 2: float("nan")})
    assert [text for _, text in t.turns] == ["0", "7", "clip 3"]
