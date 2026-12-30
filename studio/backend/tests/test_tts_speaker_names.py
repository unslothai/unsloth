# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which speakers Orpheus and Spark-TTS training text names, from the dataset file to the rows."""

import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from test_audio_eval_dataset import audio_trainer, tmod  # noqa: F401
from utils.datasets.audio_rows import text_with_speaker

soundfile = pytest.importorskip("soundfile")

NAN = float("nan")


class _Snac:
    from_pretrained = classmethod(lambda cls, name: cls())
    to = eval = lambda self, *args: self

    def encode(self, waveform):
        return [torch.zeros(1, rate, dtype = torch.int64) for rate in (1, 2, 4)]


class _BiCodec:
    config = {"sample_rate": 16000}

    def __init__(self, *args):
        hidden = types.SimpleNamespace(hidden_states = [torch.zeros(1, 1, 1)] * 17)
        self.feature_extractor = MagicMock(return_value = hidden, device = "cpu")
        self.processor = lambda *args, **kwargs: types.SimpleNamespace(
            input_values = torch.zeros(1, 1)
        )
        tokens = torch.zeros(1, 2, dtype = torch.int64)
        self.model = MagicMock(tokenize = lambda batch: (tokens, tokens))

    def get_ref_clip(self, audio):
        return audio


class _Tokenizer:
    def encode(
        self,
        text,
        add_special_tokens = True,
    ):
        return [ord(char) for char in text]


@pytest.fixture(params = ["snac", "bicodec"])
def texts(request, audio_trainer, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setitem(sys.modules, "snac", types.SimpleNamespace(SNAC = _Snac))
    transforms = types.ModuleType("torchaudio.transforms")
    monkeypatch.setitem(sys.modules, "torchaudio", types.SimpleNamespace(transforms = transforms))
    monkeypatch.setitem(sys.modules, "torchaudio.transforms", transforms)
    monkeypatch.setattr(tmod, "ensure_spark_tts_source", lambda root: "source")
    monkeypatch.setattr(
        tmod,
        "import_sparktts_module",
        lambda name, source: types.SimpleNamespace(
            BiCodecTokenizer = _BiCodec, audio_volume_normalize = None
        ),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    audio_trainer._audio_type = request.param
    audio_trainer.tokenizer = _Tokenizer()
    audio_trainer._spark_tts_repo_dir = str(tmp_path)
    clip = tmp_path / "clip.wav"
    soundfile.write(clip, np.zeros(1600, dtype = np.float32), 16000)

    def write(name, speakers):
        table = {"text": ["hi"] * len(speakers), "audio": [{"path": str(clip)}] * len(speakers)}
        # Not through pandas, which would turn NaN into null.
        table["source"] = pa.array(speakers, from_pandas = False)
        pq.write_table(pa.table(table), tmp_path / name)
        return [str(tmp_path / name)]

    def read(row):
        if request.param == "bicodec":
            return row["text"].split("<|start_content|>")[1].split("<|end_content|>")[0]
        return "".join(map(chr, row["input_ids"][1 : row["input_ids"].index(128009)]))

    def run(train, evaluation = None):
        result = audio_trainer.load_and_format_dataset(
            None,
            local_datasets = write("train.parquet", train),
            local_eval_datasets = evaluation and write("eval.parquet", evaluation),
            eval_steps = 0.1,
        )
        assert result is not None, audio_trainer.training_progress.error
        rows, eval_rows = result
        rows = rows["dataset"] if isinstance(rows, dict) else rows
        return [[read(row) for row in split] for split in (rows, eval_rows) if split is not None]

    return run


@pytest.mark.parametrize(
    "speakers, expected",
    [
        ([0, 1, None], ["0: hi", "1: hi", "hi"]),
        ([0, 0], ["hi", "hi"]),
        ([0, None], ["hi", "hi"]),
        ([1, 1], ["1: hi", "1: hi"]),
        (["0", "0"], ["0: hi", "0: hi"]),
        (["0", "ann", "", None], ["0: hi", "ann: hi", "hi", "hi"]),
        ([0.0, 1.0, NAN], ["0.0: hi", "1.0: hi", "hi"]),
        ([0.0, NAN], ["hi", "hi"]),
    ],
)
def test_training_text_names_speakers(texts, speakers, expected):
    assert texts(speakers) == [expected]


def test_the_train_split_decides_for_the_eval_split(texts):
    assert texts([0, 1], [0, 0]) == [["0: hi", "1: hi"], ["0: hi", "0: hi"]]
    assert texts([0, 0], [0, 1]) == [["hi", "hi"], ["hi", "1: hi"]]


def test_numpy_speakers():
    assert text_with_speaker("hi", np.int64(0), True) == "0: hi"
    assert text_with_speaker("hi", np.int64(0), False) == "hi"
    assert text_with_speaker("hi", np.int64(3), False) == "3: hi"
    assert text_with_speaker("hi", np.float64("nan"), True) == "hi"
