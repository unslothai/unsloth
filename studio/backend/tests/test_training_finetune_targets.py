# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

from models import TrainingStartRequest


def _request(**overrides):
    fields = {
        "model_name": "unsloth/Llama-3.2-1B-Instruct",
        "training_type": "LoRA/QLoRA",
        "format_type": "alpaca",
    }
    fields.update(overrides)
    return TrainingStartRequest(**fields)


def test_lora_targets_default_on():
    request = _request()

    assert request.finetune_language_layers is True
    assert request.finetune_attention_modules is True
    assert request.finetune_mlp_modules is True
    assert request.finetune_vision_layers is False


def test_request_layer_does_not_guess_the_branch():
    # Whether these are read depends on the model, so the worker settles it after detection.
    for flags in (
        {},
        {"is_dataset_image": True},
        {"is_dataset_audio": True},
        {"is_dataset_image": True, "is_dataset_audio": True},
        {"training_type": "Continued Pretraining", "is_dataset_image": True},
        {"training_type": "Full Finetuning"},
    ):
        request = _request(
            finetune_vision_layers = False,
            finetune_language_layers = False,
            finetune_attention_modules = False,
            finetune_mlp_modules = False,
            **flags,
        )

        assert request.finetune_language_layers is False


class _Trainer:
    def __init__(
        self,
        is_vlm = False,
        is_audio_vlm = False,
    ):
        self.is_vlm = is_vlm
        self.is_audio_vlm = is_audio_vlm


def _config(**overrides):
    config = {"training_type": "LoRA/QLoRA"}
    config.update(overrides)
    return config


_ALL_OFF = {
    "finetune_vision_layers": False,
    "finetune_language_layers": False,
    "finetune_attention_modules": False,
    "finetune_mlp_modules": False,
}


def test_worker_rejects_audio_vlm_with_no_targets():
    from core.training.worker import _check_finetune_targets_after_detect
    with pytest.raises(ValueError, match = "Nothing to train"):
        _check_finetune_targets_after_detect(_Trainer(is_audio_vlm = True), _config(**_ALL_OFF))


def test_worker_allows_codec_audio_with_no_targets():
    # Codec/whisper models build adapters from target_modules, so all-false is valid.
    from core.training.worker import _check_finetune_targets_after_detect
    _check_finetune_targets_after_detect(_Trainer(), _config(**_ALL_OFF))


def test_worker_rejects_vision_vlm_with_no_targets():
    from core.training.worker import _check_finetune_targets_after_detect
    with pytest.raises(ValueError, match = "Nothing to train"):
        _check_finetune_targets_after_detect(_Trainer(is_vlm = True), _config(**_ALL_OFF))


def test_worker_rejects_audio_vlm_with_a_module_type_but_no_layer_family():
    # get_peft_regex needs a layer family; mlp alone is not enough.
    from core.training.worker import _check_finetune_targets_after_detect
    config = _config(**{**_ALL_OFF, "finetune_mlp_modules": True})

    with pytest.raises(ValueError, match = "Nothing to train"):
        _check_finetune_targets_after_detect(_Trainer(is_audio_vlm = True), config)


def test_worker_allows_audio_vlm_with_a_family_and_a_module_type():
    from core.training.worker import _check_finetune_targets_after_detect
    config = _config(**{**_ALL_OFF, "finetune_language_layers": True, "finetune_mlp_modules": True})
    _check_finetune_targets_after_detect(_Trainer(is_audio_vlm = True), config)


def test_worker_rejects_vision_family_with_no_module_type():
    from core.training.worker import _check_finetune_targets_after_detect
    config = _config(**{**_ALL_OFF, "finetune_vision_layers": True})

    with pytest.raises(ValueError, match = "Nothing to train"):
        _check_finetune_targets_after_detect(_Trainer(is_vlm = True), config)


def test_worker_allows_vision_family_with_a_module_type():
    from core.training.worker import _check_finetune_targets_after_detect
    config = _config(
        **{**_ALL_OFF, "finetune_vision_layers": True, "finetune_attention_modules": True}
    )
    _check_finetune_targets_after_detect(_Trainer(is_vlm = True), config)


def test_worker_counts_the_audio_tower_as_a_layer_family():
    from core.training.worker import _check_finetune_targets_after_detect

    off = dict(finetune_vision_layers = False, finetune_language_layers = False)
    trainer = _Trainer(is_audio_vlm = True)
    _check_finetune_targets_after_detect(trainer, _config(**off, finetune_audio_layers = True))
    for more in (
        dict(finetune_audio_layers = False),
        # Without images the vision tower gets no gradient.
        dict(finetune_audio_layers = False, finetune_vision_layers = True),
        dict(finetune_audio_layers = None),
    ):
        with pytest.raises(ValueError, match = "Nothing to train"):
            _check_finetune_targets_after_detect(trainer, _config(**{**off, **more}))
    images = {**off, "finetune_vision_layers": True, "is_dataset_image": True}
    _check_finetune_targets_after_detect(trainer, _config(**images, finetune_audio_layers = False))
    # An image run has no audio tower to train.
    with pytest.raises(ValueError, match = "Nothing to train"):
        _check_finetune_targets_after_detect(
            _Trainer(is_vlm = True), _config(**off, finetune_audio_layers = True)
        )


def test_requests_without_the_audio_switch_leave_it_unset():
    from core.training.training import _build_training_worker_config
    assert _request().finetune_audio_layers is None
    for value in (None, True, False):
        config = _build_training_worker_config(_request(finetune_audio_layers = value).model_dump())
        assert config["finetune_audio_layers"] is value


def test_worker_defaults_count_as_selected():
    from core.training.worker import _check_finetune_targets_after_detect
    _check_finetune_targets_after_detect(_Trainer(is_audio_vlm = True), _config())


def test_worker_exempts_continued_pretraining():
    from core.training.worker import _check_finetune_targets_after_detect
    config = _config(training_type = "Continued Pretraining", **_ALL_OFF)
    _check_finetune_targets_after_detect(_Trainer(is_audio_vlm = True), config)


def test_worker_exempts_full_finetuning():
    from core.training.worker import _check_finetune_targets_after_detect
    config = _config(training_type = "Full Finetuning", **_ALL_OFF)
    _check_finetune_targets_after_detect(_Trainer(is_vlm = True), config)


def test_worker_rejection_is_not_mistaken_for_a_cache_problem():
    # Must not read as a corrupt download and be retried via the cache fallback.
    from core.training.worker import _is_model_cache_artifact_error
    error = ValueError(
        "Nothing to train: select at least one layer family (finetune_language_layers or "
        "finetune_vision_layers) and at least one module type (finetune_attention_modules "
        "or finetune_mlp_modules)."
    )

    assert _is_model_cache_artifact_error(error) is False


def test_mlx_rejects_no_module_types():
    from core.training.worker import _check_mlx_finetune_targets
    with pytest.raises(ValueError, match = "Nothing to train"):
        _check_mlx_finetune_targets(_config(**_ALL_OFF))


def test_mlx_rejects_text_run_with_no_module_types():
    # No is_vlm gate on MLX: text models get the selectors too.
    from core.training.worker import _check_mlx_finetune_targets
    config = _config(**{**_ALL_OFF, "finetune_language_layers": True})

    with pytest.raises(ValueError, match = "Nothing to train"):
        _check_mlx_finetune_targets(config)


def test_mlx_allows_empty_layer_family_when_a_module_type_is_on():
    # The caller back-fills finetune_language_layers, so this trains fine on MLX.
    from core.training.worker import _check_mlx_finetune_targets
    config = _config(**{**_ALL_OFF, "finetune_attention_modules": True})
    _check_mlx_finetune_targets(config)


def test_mlx_allows_defaults():
    from core.training.worker import _check_mlx_finetune_targets
    _check_mlx_finetune_targets(_config())


def test_cuda_rejects_empty_layer_family():
    from core.training.worker import _check_finetune_targets_after_detect
    config = _config(**{**_ALL_OFF, "finetune_attention_modules": True})

    with pytest.raises(ValueError, match = "Nothing to train"):
        _check_finetune_targets_after_detect(_Trainer(is_vlm = True), config)


def _start_cpt(target_modules, **overrides):
    import queue

    from core.training.worker import _validate_training_worker_config

    events = queue.Queue()
    config = {
        "model_name": "unsloth/SmolLM2-135M",
        "training_type": "Continued Pretraining",
        "target_modules": target_modules,
        **overrides,
    }
    started = _validate_training_worker_config(config, events)
    return started, [events.get_nowait() for _ in range(events.qsize())]


@pytest.mark.parametrize(
    "target_modules", [["embed_tokens", "lm_head"], ["model.embed_tokens"], ["lm_head"]]
)
def test_cpt_with_only_embedding_targets_stops_before_training(target_modules):
    started, events = _start_cpt(target_modules)

    assert started is False
    assert [event["type"] for event in events] == ["error"]
    assert "projection module" in events[0]["error"]


@pytest.mark.parametrize(
    "target_modules, overrides",
    [
        ([], {}),
        (["q_proj", "embed_tokens", "lm_head"], {}),
        (["embed_tokens", "lm_head", "q_proj"], {}),
        (["all-linear", "embed_tokens"], {}),
        (["embed_tokens", "lm_head"], {"resume_from_checkpoint": "/runs/cpt/checkpoint-10"}),
        (["embed_tokens", "lm_head"], {"training_type": "LoRA/QLoRA"}),
        (["embed_tokens", "lm_head"], {"is_embedding": True}),
        (
            ["embed_tokens", "lm_head"],
            {"model_format": "adapter", "model_name": "/runs/cpt/adapter"},
        ),
    ],
)
def test_cpt_with_a_lora_target_or_no_target_list_still_starts(target_modules, overrides):
    started, events = _start_cpt(target_modules, **overrides)

    assert started is True
    assert events == []


def test_cpt_continuing_a_saved_adapter_without_model_format_still_starts(tmp_path):
    import json

    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "unsloth/SmolLM2-135M"})
    )
    started, events = _start_cpt(
        ["embed_tokens", "lm_head"],
        model_name = str(tmp_path),
        adapter_base_pin = "unsloth/SmolLM2-135M",
    )

    assert started is True
    assert events == []
