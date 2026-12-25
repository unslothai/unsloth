# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""label_smoothing_factor, neftune_noise_alpha and block_cuda_graphs reach Unsloth from the start request."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import pytest  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from pydantic import ValidationError  # noqa: E402

_STUBBED: list[str] = []


def _stub_if_missing(name, attrs):
    if name in sys.modules:
        return
    try:
        importlib.import_module(name)
        return
    except Exception:  # noqa: BLE001 - stub unusable imports
        pass
    _STUBBED.append(name)
    mod = types.ModuleType(name)
    mod.__spec__ = None
    for attr in attrs:
        setattr(mod, attr, MagicMock())
    sys.modules[name] = mod
    parent, _, child = name.rpartition(".")
    if parent and parent in sys.modules:
        setattr(sys.modules[parent], child, mod)


_stub_if_missing("unsloth", ("FastLanguageModel", "FastVisionModel", "is_bfloat16_supported"))
_stub_if_missing("unsloth.chat_templates", ("get_chat_template",))
_stub_if_missing("trl", ("SFTTrainer", "SFTConfig"))

from core.training import trainer as tmod  # noqa: E402

for _name in reversed(_STUBBED):
    sys.modules.pop(_name, None)

from models.training import TrainingStartRequest  # noqa: E402

REGULARIZERS = {"label_smoothing_factor": 0.1, "neftune_noise_alpha": 5.0}


def _req(**kw):
    kw.setdefault("training_type", "LoRA/QLoRA")
    kw.setdefault("format_type", "auto")
    return TrainingStartRequest(model_name = "m", **kw)


def _load_route():
    spec = importlib.util.spec_from_file_location(
        "training_route_module_regularizers", _BACKEND / "routes" / "training.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.setattr(tmod, "should_use_mlx_training_backend", lambda *a, **k: False)
    t = tmod.UnslothTrainer()
    t.model_name = "unsloth/csm-1b"
    return t


def _sft_config_args(trainer, tmp_path, monkeypatch, **extra):
    captured = {}

    class _FakeSFTConfig:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class _FakeSFTTrainer:
        def __init__(self, **kwargs):
            pass

        def add_callback(self, cb):
            pass

        def train(self, **kwargs):
            pass

    muon = types.ModuleType("unsloth.optimizers.muon")
    muon.build_training_args = lambda args_cls, **kwargs: args_cls(**kwargs)
    monkeypatch.setitem(sys.modules, "unsloth.optimizers.muon", muon)
    monkeypatch.setattr(tmod, "SFTConfig", _FakeSFTConfig, raising = False)
    monkeypatch.setattr(tmod, "SFTTrainer", _FakeSFTTrainer, raising = False)
    monkeypatch.setattr(tmod, "resolve_output_dir", lambda p: tmp_path, raising = True)
    monkeypatch.setattr(tmod, "ensure_dir", lambda p: p, raising = True)
    monkeypatch.setattr(tmod, "_drop_hf_stdout_callbacks", lambda trainer: None, raising = True)
    monkeypatch.setattr(
        tmod.UnslothTrainer, "_finalize_training", lambda self, *a, **k: None, raising = True
    )
    monkeypatch.setattr(
        tmod.UnslothTrainer, "_preflight_first_batch", lambda self: None, raising = True
    )
    trainer._audio_type = "bicodec"
    trainer.model = object()
    trainer.tokenizer = object()
    trainer.model_name = "unsloth/spark-tts"
    with contextlib.suppress(AttributeError, TypeError, ValueError, KeyError):
        trainer._train_worker(
            {"dataset": [{"text": "a"}, {"text": "b"}], "final_format": "audio_bicodec"},
            batch_size = 2,
            gradient_accumulation_steps = 1,
            max_steps = 8,
            warmup_steps = 0,
            output_dir = str(tmp_path),
            **extra,
        )
    assert captured, "the config was never built, so this asserts nothing"
    return captured


# --- label smoothing / NEFTune ------------------------------------------------------------------


def test_regularizers_reach_the_sft_config(trainer, tmp_path, monkeypatch):
    args = _sft_config_args(trainer, tmp_path, monkeypatch, **REGULARIZERS)
    assert {k: args.get(k) for k in REGULARIZERS} == REGULARIZERS


@pytest.mark.parametrize("value", [None, 0, 0.0])
def test_unset_or_zero_regularizers_keep_the_trainer_defaults(
    trainer, tmp_path, monkeypatch, value
):
    args = _sft_config_args(
        trainer,
        tmp_path,
        monkeypatch,
        label_smoothing_factor = value,
        neftune_noise_alpha = value,
    )
    assert not set(REGULARIZERS) & set(args)


def test_audio_config_takes_the_regularizers(trainer, tmp_path):
    config = trainer._build_audio_training_args(
        {"max_steps": 8, "label_smoothing_factor": 0.05}, str(tmp_path)
    )
    assert config["label_smoothing_factor"] == 0.05
    assert "neftune_noise_alpha" not in config
    plain = trainer._build_audio_training_args({"max_steps": 8}, str(tmp_path))
    assert not set(REGULARIZERS) & set(plain)


def test_regularization_overrides_helper():
    from core.training.training import _regularization_overrides

    assert _regularization_overrides({}) == {}
    assert (
        _regularization_overrides({"label_smoothing_factor": 0, "neftune_noise_alpha": None}) == {}
    )
    assert _regularization_overrides({"neftune_noise_alpha": 5}) == {"neftune_noise_alpha": 5.0}


def test_text_diffusion_drops_label_smoothing():
    source = (_BACKEND / "core/training/trainer.py").read_text(encoding = "utf-8")
    block = source[source.index("diffusion_args = {k: v for k, v in config_args.items()") :]
    block = block[: block.index("DiffusionTrainer(**trainer_kwargs)")]
    assert 'diffusion_args.pop("label_smoothing_factor", None)' in block


def test_worker_hands_the_regularizers_to_the_cuda_trainer():
    text = (_BACKEND / "core/training/worker.py").read_text(encoding = "utf-8")
    call = text[text.index("trainer._train_worker(") :]
    call = call[: call.index("resume_from_checkpoint = resume_from_checkpoint")]
    for key in REGULARIZERS:
        assert f'{key} = config.get("{key}")' in call


def test_route_forwards_the_new_fields():
    text = (_BACKEND / "routes/training.py").read_text(encoding = "utf-8")
    for key in (*REGULARIZERS, "block_cuda_graphs"):
        assert f'"{key}": request.{key},' in text


def test_start_request_defaults_are_unchanged():
    fields = TrainingStartRequest.model_fields
    assert all(fields[k].default is None for k in REGULARIZERS)
    assert fields["block_cuda_graphs"].default == "auto"
    request = _req()
    assert request.label_smoothing_factor is None and request.neftune_noise_alpha is None


@pytest.mark.parametrize(
    "kw",
    [
        {"label_smoothing_factor": 1.0},
        {"label_smoothing_factor": -0.1},
        {"neftune_noise_alpha": -1},
        {"neftune_noise_alpha": float("inf")},
        {"block_cuda_graphs": "maybe"},
    ],
)
def test_start_request_rejects_bad_values(kw):
    with pytest.raises(ValidationError) as exc:
        _req(**kw)
    assert any(err["loc"] == (next(iter(kw)),) for err in exc.value.errors())


def test_worker_config_keeps_the_new_fields():
    from core.training.training import _build_training_worker_config

    config = _build_training_worker_config(
        {"model_name": "m", "block_cuda_graphs": "off", **REGULARIZERS}
    )
    assert {k: config[k] for k in REGULARIZERS} == REGULARIZERS
    assert config["block_cuda_graphs"] == "off"
    unset = _build_training_worker_config({"model_name": "m"})
    assert all(unset[k] is None for k in REGULARIZERS)
    assert unset["block_cuda_graphs"] == "auto"
    with pytest.raises(ValueError, match = "neftune_noise_alpha"):
        _build_training_worker_config({"model_name": "m", "neftune_noise_alpha": -2})


def _route_refusal(mlx = False, **kw):
    route = _load_route()
    request = _req(**kw)
    with patch("core.training.training.should_use_mlx_training_backend", return_value = mlx):
        try:
            route._validate_regularizers(request)
        except HTTPException as exc:
            assert exc.status_code == 400
            return exc.detail
    return None


def test_route_admits_regularizers_on_supervised_runs():
    assert _route_refusal(**REGULARIZERS) is None
    assert _route_refusal(training_type = "Continued Pretraining", **REGULARIZERS) is None
    assert _route_refusal(is_dataset_image = True, label_smoothing_factor = 0.1) is None
    # Unset never refuses, even where the regularizers do not apply.
    assert _route_refusal(mlx = True) is None
    assert _route_refusal(is_embedding = True, neftune_noise_alpha = 0) is None


@pytest.mark.parametrize(
    "kw, where",
    [
        ({"is_embedding": True}, "embedding"),
        ({"is_decision": True}, "decision"),
    ],
)
def test_route_refuses_regularizers_on_unsupported_runs(kw, where):
    detail = _route_refusal(label_smoothing_factor = 0.1, **kw)
    assert detail and where in detail and "label_smoothing_factor" in detail


def test_route_refuses_regularizers_on_mlx():
    detail = _route_refusal(mlx = True, neftune_noise_alpha = 5)
    assert detail and "MLX" in detail and "neftune_noise_alpha" in detail


def test_route_refuses_regularizers_on_rl_runs():
    route = _load_route()
    request = _req(**REGULARIZERS)
    request.rl_method = "dpo"
    with patch("core.training.training.should_use_mlx_training_backend", return_value = False):
        with pytest.raises(HTTPException) as exc:
            route._validate_regularizers(request)
    assert "DPO" in exc.value.detail


def test_route_refuses_regularizers_on_objective_runs():
    detail = _route_refusal(objective = "dpo", **REGULARIZERS)
    assert detail and "DPO training" in detail


def test_route_runs_the_regularizer_check():
    text = (_BACKEND / "routes/training.py").read_text(encoding = "utf-8")
    assert "    _validate_regularizers(request)\n" in text


def test_openai_batcher_skips_runs_with_the_new_settings():
    from routes import openai_fine_tuning

    base = dict(local_datasets = ["/tmp/x.jsonl"], lora_dropout = 0)
    with (
        patch("core.training.training.should_use_mlx_training_backend", return_value = False),
        patch("core.training.multi_lora_trainer.embedding_targets", return_value = False),
    ):
        # The plain twin batches, so each refusal below comes from the new settings.
        assert openai_fine_tuning._batchable(_req(**base)) is True
        assert openai_fine_tuning._batchable(_req(**base, block_cuda_graphs = "auto")) is True
        for kw in (
            {"label_smoothing_factor": 0.1},
            {"neftune_noise_alpha": 5.0},
            {"block_cuda_graphs": "off"},
            {"block_cuda_graphs": "on"},
        ):
            assert openai_fine_tuning._batchable(_req(**base, **kw)) is False
    source = (_BACKEND / "routes/openai_fine_tuning.py").read_text(encoding = "utf-8")
    assert 'request.block_cuda_graphs == "auto"' in source


# --- block CUDA graphs --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "choice, preset, expected",
    [
        ("auto", None, None),
        (None, None, None),
        ("auto", "1", "1"),  # auto leaves the user's own environment alone
        ("on", None, "1"),
        ("off", None, "0"),
        ("off", "1", "0"),
        ("ON", None, "1"),
    ],
)
def test_block_cuda_graphs_env(monkeypatch, choice, preset, expected):
    from core.training import worker

    if preset is None:
        monkeypatch.delenv("UNSLOTH_BLOCK_CUDAGRAPHS", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_BLOCK_CUDAGRAPHS", preset)
    worker._apply_block_cuda_graphs({"block_cuda_graphs": choice})
    assert os.environ.get("UNSLOTH_BLOCK_CUDAGRAPHS") == expected


def test_block_cuda_graphs_env_values_match_unsloth():
    # Unsloth's _cudagraph_mode: "1" on, unset / "auto" decided per run, anything else off.
    from core.training import worker
    assert worker._BLOCK_CUDA_GRAPHS_ENV == {"on": "1", "off": "0"}


def test_worker_applies_block_cuda_graphs_before_unsloth_loads():
    source = (_BACKEND / "core/training/worker.py").read_text(encoding = "utf-8")
    start = source.index(
        "    _apply_gguf_int8_base(config)\n    _apply_training_env_toggles(config)\n"
    )
    assert source.index("    _apply_block_cuda_graphs(config)\n", start) - start < 200


class _FakeWhisperProcessor:
    """Pads like WhisperProcessor: features stacked, label ids padded with an attention mask."""

    class _Features:
        def pad(
            self,
            features,
            return_tensors = "pt",
        ):
            import torch
            return {"input_features": torch.tensor([f["input_features"] for f in features])}

    class _Tokenizer:
        pad_token_id = 99

        def pad(
            self,
            features,
            return_tensors = "pt",
        ):
            import torch

            width = max(len(f["input_ids"]) for f in features)
            ids = [
                f["input_ids"] + [self.pad_token_id] * (width - len(f["input_ids"]))
                for f in features
            ]
            mask = [
                [1] * len(f["input_ids"]) + [0] * (width - len(f["input_ids"])) for f in features
            ]
            from transformers import BatchEncoding

            return BatchEncoding(
                {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}
            )

    feature_extractor = _Features()
    tokenizer = _Tokenizer()


def _whisper_batch(**kw):
    from utils.datasets.data_collators import DataCollatorSpeechSeq2SeqWithPadding

    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor = _FakeWhisperProcessor(), decoder_start_token_id = 50, **kw
    )
    features = [
        {"input_features": [[0.0, 1.0]], "labels": [50, 5, 6, 7]},
        {"input_features": [[1.0, 0.0]], "labels": [50, 8]},
    ]
    return collator(features)


def test_whisper_collator_builds_decoder_inputs_for_label_smoothing():
    # The label smoother pops labels before the forward; Whisper then needs decoder inputs from the batch.
    shift = pytest.importorskip("transformers.models.whisper.modeling_whisper").shift_tokens_right
    plain = _whisper_batch()
    assert "decoder_input_ids" not in plain
    batch = _whisper_batch(decoder_inputs_from_labels = True, pad_token_id = 7)
    assert batch["labels"].tolist() == plain["labels"].tolist() == [[5, 6, 7], [8, -100, -100]]
    # Byte equal to what Whisper's forward builds from labels with the model's pad / start ids.
    assert batch["decoder_input_ids"].tolist() == shift(batch["labels"], 7, 50).tolist()
    assert batch["decoder_input_ids"].tolist() == [[50, 5, 6], [50, 8, 7]]
    assert _whisper_batch(decoder_inputs_from_labels = True)["decoder_input_ids"].tolist()[1] == [
        50,
        8,
        99,
    ]


def test_whisper_trainer_wires_decoder_inputs_and_csm_drops_label_smoothing():
    source = (_BACKEND / "core/training/trainer.py").read_text(encoding = "utf-8")
    whisper = source[
        source.index(
            'elif self._audio_type == "whisper":\n                from transformers import Seq2SeqTrainer'
        ) :
    ]
    whisper = whisper[: whisper.index("Seq2SeqTrainer(**trainer_kwargs)")]
    assert 'decoder_inputs_from_labels = bool(config.get("label_smoothing_factor"))' in whisper
    assert 'pad_token_id = getattr(self.model.config, "pad_token_id", None)' in whisper
    csm = source[source.index('if self._audio_type == "csm":') :]
    csm = csm[: csm.index('"args": build_training_args(TrainingArguments, **config)')]
    assert 'config.pop("label_smoothing_factor", None)' in csm
