# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which speaker name Orpheus, Spark-TTS and CSM read before the text of a row."""

import importlib
import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import transformers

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


class _Clips:
    def __init__(
        self,
        speakers,
        texts = None,
    ):
        texts = texts or ["hi"] * len(speakers)
        clip = {"array": np.zeros(16000, dtype = np.float32), "sampling_rate": 16000}
        self.rows = [
            {"audio": clip, "text": text, "speaker": speaker}
            for speaker, text in zip(speakers, texts)
        ]
        self.column_names = ["audio", "text", "speaker"]

    def cast_column(self, *args, **kwargs):
        return self

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        return [row[key] for row in self.rows] if isinstance(key, str) else self.rows[key]


@pytest.fixture(params = ["snac", "bicodec"])
def prompts(request, monkeypatch):
    """prompts(clips, evaluation) -> the texts a codec model reads for the clips, or for the evaluation clips."""
    codec = request.param
    monkeypatch.setattr(tmod, "should_use_mlx_training_backend", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(tmod, "clear_gpu_cache", lambda: None)
    trainer = tmod.UnslothTrainer()
    trainer.max_seq_length = 4096

    if codec == "snac":
        model = MagicMock()
        model.to.return_value = model
        model.eval.return_value = model
        model.encode = lambda waveform: [torch.arange(2 * n).view(1, -1) for n in (1, 2, 4)]
        snac = types.ModuleType("snac")
        snac.SNAC = MagicMock()
        snac.SNAC.from_pretrained.return_value = model
        monkeypatch.setitem(sys.modules, "snac", snac)
        # 1 is the start token, so a character is its code plus 2.
        trainer.tokenizer = types.SimpleNamespace(
            encode = lambda text, add_special_tokens = True: [1] + [ord(c) + 2 for c in text]
        )
        read = (
            lambda row: "".join(  # noqa: E731
                chr(token - 2) for token in row["input_ids"][2 : row["input_ids"].index(128009)]
            )
        )
    else:
        tokenizer = MagicMock()
        tokenizer.config = {"sample_rate": 16000}
        tokenizer.get_ref_clip = lambda wav: wav
        tokenizer.feature_extractor.device = "cpu"
        tokenizer.feature_extractor.return_value.hidden_states = [torch.zeros(1, 2, 2)] * 17
        tokenizer.processor.return_value.input_values = torch.zeros(1, 4)
        tokenizer.model.tokenize = lambda batch: (torch.arange(4)[None], torch.arange(4)[None])
        module = types.SimpleNamespace(
            BiCodecTokenizer = lambda *args: tokenizer, audio_volume_normalize = None
        )
        monkeypatch.setattr(tmod, "ensure_spark_tts_source", lambda repo: "code")
        monkeypatch.setattr(tmod, "import_sparktts_module", lambda *args: module)
        monkeypatch.setattr(trainer, "resolve_spark_tts_repo", lambda: None)
        monkeypatch.setattr(trainer, "_spark_tts_repo_dir", "repo", raising = False)
        torchaudio = types.ModuleType("torchaudio")
        torchaudio.transforms = types.ModuleType("torchaudio.transforms")
        monkeypatch.setitem(sys.modules, "torchaudio", torchaudio)
        monkeypatch.setitem(sys.modules, "torchaudio.transforms", torchaudio.transforms)
        read = lambda row: (  # noqa: E731
            row["text"].split("<|start_content|>")[1].split("<|end_content|>")[0]
        )

    preprocess = getattr(trainer, f"_preprocess_{codec}_dataset")

    def run(clips, evaluation = None):
        built = preprocess(clips) if evaluation is None else preprocess(evaluation, train = clips)
        return [read(row) for row in built]

    return run


def test_speaker_0_is_a_name_like_any_other(prompts):
    assert prompts(_Clips([0, 1, 2])) == ["0: hi", "1: hi", "2: hi"]
    assert prompts(_Clips([0, 1, 2])) == prompts(_Clips(["0", "1", "2"]))


def test_a_row_without_a_speaker_has_no_name(prompts):
    assert prompts(_Clips(["", None, "tara"])) == ["hi", "hi", "tara: hi"]
    assert prompts(_Clips([float("nan"), 1.0])) == ["hi", "1.0: hi"]


def test_a_column_of_only_zeros_is_one_speaker(prompts):
    # Studio generates from the bare text, so one speaker trains on it too.
    assert prompts(_Clips([0, 0, None])) == ["hi", "hi", "hi"]
    assert prompts(_Clips(["0", "0"])) == ["0: hi", "0: hi"]


def test_an_eval_split_names_its_speakers_like_its_training_rows(prompts):
    zeros = _Clips([0, 0])
    assert prompts(_Clips([0, 1]), zeros) == ["0: hi", "0: hi"]
    assert prompts(_Clips([0, 0]), _Clips([0, None])) == ["hi", "hi"]


def test_a_transcript_of_0_is_trained(prompts):
    assert prompts(_Clips(["a", "a", "a"], [0, 7, None])) == ["a: 0", "a: 7"]


def test_a_csm_row_without_a_speaker_is_speaker_0(monkeypatch):
    monkeypatch.setattr(tmod, "should_use_mlx_training_backend", lambda: False)
    roles = []

    class Processor:
        tokenizer = types.SimpleNamespace(init_kwargs = {})

        def apply_chat_template(self, conversation, **kwargs):
            roles.append(conversation[0]["role"])
            keys = ("input_ids", "attention_mask", "labels", "input_values", "input_values_cutoffs")
            return {key: torch.zeros(1, 4) for key in keys}

    monkeypatch.setattr(
        transformers.AutoProcessor, "from_pretrained", lambda *args, **kwargs: Processor()
    )
    trainer = tmod.UnslothTrainer()
    trainer.model_name = "org/csm"
    trainer._preprocess_csm_dataset(_Clips([None, 0, 1, "", "2"]))
    assert roles == ["0", "0", "1", "0", "2"]
