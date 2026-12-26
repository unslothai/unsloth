# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A processor `processing_class` on a text-only dataset may pack; media or mRoPE keeps the block."""

from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
datasets = pytest.importorskip("datasets")
from torch import nn  # noqa: E402
from transformers import ProcessorMixin  # noqa: E402

try:
    import unsloth.trainer as trainer_module  # noqa: E402
    from unsloth.trainer import _is_text_only_dataset, _uses_multimodal_rope  # noqa: E402
except ImportError:
    import unsloth
    if getattr(unsloth, "DEVICE_TYPE", None) != "mlx":
        raise
    pytest.skip("unsloth.trainer is the MLX shim here", allow_module_level = True)


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_RETURN_LOGITS", raising = False)
    monkeypatch.delenv("UNSLOTH_PROCESSOR_TEXT_PACKING", raising = False)
    monkeypatch.setattr(trainer_module.trl, "__version__", "1.13.0")
    for name in ("enable_padding_free_metadata", "enable_sample_packing"):
        monkeypatch.setattr(trainer_module, name, lambda model, trainer: None)


class _Proc(ProcessorMixin):
    """A processor without running ProcessorMixin.__init__ (no real sub-processors needed)."""

    def __init__(self, tokenizer = object()):
        self.tokenizer = tokenizer


class _Cfg:
    def __init__(self, **extra):
        self.model_type = "gemma4"
        self.vision_config = {}
        self.__dict__.update(extra)

    def to_dict(self):
        return dict(self.__dict__)


class _Model(nn.Module):
    def __init__(self, config = None):
        super().__init__()
        self.config = config if config is not None else _Cfg()

    def forward(
        self,
        input_ids = None,
        **kwargs,
    ):
        return None


def _patched(raise_on = None, collator = None):
    calls = []

    class _StubSFTTrainer:
        def __init__(
            self,
            model = None,
            args = None,
            **kwargs,
        ):
            calls.append(
                (bool(getattr(args, "packing", False)), getattr(args, "padding_free", None))
            )
            if raise_on is not None and (args.packing or args.padding_free):
                raise ValueError(raise_on)
            self.model = model
            self.args = args
            self.data_collator = collator

        def get_eval_dataloader(self, eval_dataset = None):
            return self.data_collator

        def get_test_dataloader(self, test_dataset):
            return self.data_collator

    module = SimpleNamespace(SFTTrainer = _StubSFTTrainer)
    trainer_module._patch_sft_trainer_auto_packing(module)
    return module, calls


def _config(packing = False):
    return SimpleNamespace(packing = packing, padding_free = None, max_length = 512)


TEXT = datasets.Dataset.from_dict({"text": ["a b c", "d e"]})


@pytest.mark.parametrize("packing", [False, True])
def test_text_only_processor_is_unblocked(packing):
    module, _ = _patched()
    t = module.SFTTrainer(
        model = _Model(), args = _config(packing), train_dataset = TEXT, processing_class = _Proc()
    )
    assert t.args.padding_free is True
    assert bool(t.args.packing) is packing


def test_kill_switch_restores_the_block(monkeypatch):
    monkeypatch.setenv("UNSLOTH_PROCESSOR_TEXT_PACKING", "0")
    module, _ = _patched()
    t = module.SFTTrainer(
        model = _Model(), args = _config(True), train_dataset = TEXT, processing_class = _Proc()
    )
    assert t.args.padding_free is False and t.args.packing is False


def _blocked(**kwargs):
    module, _ = _patched()
    kw = dict(model = _Model(), args = _config(True), train_dataset = TEXT, processing_class = _Proc())
    kw.update(kwargs)
    t = module.SFTTrainer(**kw)
    return t.args.padding_free is False and t.args.packing is False


@pytest.mark.parametrize(
    "column",
    ["image", "images", "audio", "input_features", "pixel_values", "video", "mm_token_type_ids"],
)
def test_media_columns_stay_blocked(column):
    ds = datasets.Dataset.from_dict({"text": ["a"], column: [[0]]})
    assert _blocked(train_dataset = ds)


def test_an_image_feature_nested_in_messages_stays_blocked():
    feats = datasets.Features(
        {
            "messages": [
                {
                    "role": datasets.Value("string"),
                    "content": [{"type": datasets.Value("string"), "image": datasets.Image()}],
                }
            ]
        }
    )
    ds = datasets.Dataset.from_dict(
        {"messages": [[{"role": "user", "content": [{"type": "text", "image": None}]}]]},
        features = feats,
    )
    assert not _is_text_only_dataset(ds)
    assert _blocked(train_dataset = ds)


@pytest.mark.parametrize(
    "column", ["image_path", "audio_url", "input_values", "image_patches", "Video_File"]
)
def test_media_named_string_columns_stay_blocked(column):
    ds = datasets.Dataset.from_dict({"text": ["a"], column: ["x"]})
    assert not _is_text_only_dataset(ds)
    assert _blocked(train_dataset = ds)


def test_an_image_path_string_inside_messages_stays_blocked():
    ds = datasets.Dataset.from_dict(
        {"messages": [[{"role": "user", "content": [{"type": "image", "image": "cat.png"}]}]]}
    )
    assert not _is_text_only_dataset(ds)
    assert _blocked(train_dataset = ds)


def _chat(*parts):
    return datasets.Dataset.from_dict({"messages": [[{"role": "user", "content": list(parts)}]]})


@pytest.mark.parametrize(
    "part",
    [
        {"type": "audio", "url": "speech.wav"},
        {"type": "image", "url": "https://example.com/cat.png"},
        {"type": "video", "path": "clip.mp4"},
        {"type": "image", "base64": "aGk="},
    ],
)
def test_a_media_part_named_only_by_its_type_stays_blocked(part):
    ds = _chat({"type": "text", "text": "hi"}, part)
    assert not _is_text_only_dataset(ds)
    assert _blocked(train_dataset = ds)


def test_text_parts_and_a_top_level_type_column_stay_text():
    assert _is_text_only_dataset(_chat({"type": "text", "text": "hi"}))
    assert _is_text_only_dataset(
        datasets.Dataset.from_dict({"text": ["a"], "type": ["news"], "source": ["web"]})
    )


@pytest.mark.parametrize("model_type", ["mllama", "paligemma", "llava", "mistral3", "qwen2_vl"])
def test_an_unlisted_family_that_cannot_be_checked_stays_blocked(model_type):
    """These stand-ins have no weights, so there is nothing to run packed rows through."""
    assert _blocked(model = _Model(_Cfg(model_type = model_type)))


@pytest.mark.parametrize(
    "verdict, blocked",
    [("as_is", False), ("text_prepended", False), ("mixes", True), (None, True), ("raise", True)],
)
def test_an_unlisted_family_packs_only_when_its_packed_rows_stay_apart(
    monkeypatch, verdict, blocked
):
    def probe(*args, **kwargs):
        if verdict == "raise":
            raise RuntimeError("the weights are offloaded")
        return verdict

    monkeypatch.setattr("unsloth._packed_rows._packed_rows_verdict", probe)
    monkeypatch.setattr(trainer_module, "_install_text_prepended_position_ids", lambda model: None)
    assert _blocked(model = _Model(_Cfg(model_type = "mistral3"))) is blocked
    img = datasets.Dataset.from_dict({"text": ["a"], "images": [[0]]})
    assert _blocked(model = _Model(_Cfg(model_type = "mistral3")), train_dataset = img)


def _small_vision_model(name):
    import torch
    import transformers as tf

    torch.manual_seed(0)
    text = dict(
        vocab_size = 128, hidden_size = 32, intermediate_size = 48, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 256,
    )  # fmt: skip
    if name == "mistral3":
        vision = dict(
            hidden_size = 32, intermediate_size = 48, num_hidden_layers = 1, num_attention_heads = 2,
            image_size = 28, patch_size = 14,
        )  # fmt: skip
        config = tf.Mistral3Config(
            text_config = dict(text, model_type = "mistral", head_dim = 8),
            vision_config = dict(vision, model_type = "pixtral"),
        )
        return tf.Mistral3ForConditionalGeneration(config)
    rope = dict(mrope_section = [1, 1, 2], rope_type = "default", type = "default", rope_theta = 1e4)
    five = "rope_parameters" in tf.LlamaConfig().to_dict()
    config = tf.Qwen2_5_VLConfig(
        text_config = dict(text, **{"rope_parameters" if five else "rope_scaling": rope}),
        vision_config = dict(
            depth = 1, hidden_size = 32, intermediate_size = 48, num_heads = 2, out_hidden_size = 32,
            fullatt_block_indexes = [0],
        ),
    )  # fmt: skip
    return tf.Qwen2_5_VLForConditionalGeneration(config)


@pytest.mark.parametrize("name", ["mistral3", "qwen2_5_vl"])
def test_real_vision_models_outside_the_list_pack_text_rows(name):
    """Ministral 3 and Qwen2.5-VL with their processor on text: packing = True was ignored."""
    model = _small_vision_model(name)
    assert model.config.model_type == name
    assert not _blocked(model = model)


def test_a_vision_model_that_mixes_packed_rows_stays_blocked():
    """The probe finds a model that ignores where a document starts, whatever its family."""
    model = _small_vision_model("mistral3")
    language = model.model.language_model
    stock = language.forward

    def crossed(*args, **kwargs):
        if kwargs.get("position_ids") is not None:
            ids = kwargs["position_ids"]
            kwargs["position_ids"] = ids * 0 + ids.new_tensor(range(ids.shape[-1]))
        return stock(*args, **kwargs)

    language.forward = crossed
    assert _blocked(model = model)


@pytest.mark.parametrize(
    "model_type",
    ["gemma3", "gemma3_text", "gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text"],
)
def test_verified_families_are_unblocked(model_type):
    assert not _blocked(model = _Model(_Cfg(model_type = model_type)))


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe", "qwen4_exp"])
def test_qwen3_5_processor_on_text_is_unblocked_despite_mrope(model_type):
    """Qwen3.5 text models take 2D position_ids as the text row, so packed text rows stay per document."""
    cfg = _Cfg(
        model_type = model_type,
        text_config = {"rope_parameters": {"mrope_section": [11, 11, 10], "mrope_interleaved": True}},
    )
    assert _uses_multimodal_rope(cfg)
    assert not _blocked(model = _Model(cfg))
    img = datasets.Dataset.from_dict({"text": ["a"], "images": [[0]]})
    assert _blocked(model = _Model(cfg), train_dataset = img)


@pytest.mark.parametrize("value", ["false", "OFF", "no"])
def test_kill_switch_spellings(monkeypatch, value):
    monkeypatch.setenv("UNSLOTH_PROCESSOR_TEXT_PACKING", value)
    assert _blocked()


def test_unknown_schema_stays_blocked():
    assert _blocked(train_dataset = [{"text": "a"}])


def test_an_eval_split_with_images_stays_blocked():
    img = datasets.Dataset.from_dict({"text": ["a"], "images": [[0]]})
    assert _blocked(eval_dataset = {"a": TEXT, "b": img})
    assert not _blocked(eval_dataset = {"a": TEXT})


def test_custom_collator_and_tokenizerless_processor_stay_blocked():
    assert _blocked(data_collator = lambda x: x)
    assert _blocked(processing_class = _Proc(tokenizer = None))


def test_multimodal_rope_models_stay_blocked():
    """Qwen2-VL family builds the packed mask only from 4-row position_ids, so 2D ids leak."""
    cfg = _Cfg(
        model_type = "qwen2_5_vl", text_config = {"rope_parameters": {"mrope_section": [1, 1, 0]}}
    )
    assert _uses_multimodal_rope(cfg)
    assert _blocked(model = _Model(cfg))
    assert not _uses_multimodal_rope(
        _Cfg(text_config = {"rope_parameters": {"rope_type": "default"}})
    )


def test_a_transformed_dataset_stays_blocked():
    """with_transform rows can add images the stored columns do not show."""
    ds = TEXT.with_transform(lambda batch: batch)
    assert not _is_text_only_dataset(ds)
    assert _blocked(train_dataset = ds)


@pytest.mark.parametrize("version", ["0.22.2", "0.24.0", "1.9.2"])
def test_trl_before_1_10_never_tries_a_processor(monkeypatch, version):
    """TRL < 1.10 refuses packing / padding-free for any processor: no doomed __init__ first."""
    monkeypatch.setattr(trainer_module.trl, "__version__", version)
    module, calls = _patched(raise_on = "Packing is not supported for vision-language models.")
    t = module.SFTTrainer(
        model = _Model(), args = _config(True), train_dataset = TEXT, processing_class = _Proc()
    )
    assert calls == [(False, False)]
    assert t.args.padding_free is False and t.args.packing is False


@pytest.mark.parametrize(
    "message",
    [
        "Packing is not supported for vision-language models. Please set `packing=False` in the SFTConfig.",
        "Padding-free training is yet not supported for vision-language models. Please set "
        "`padding_free=False` in the `SFTConfig`.",
        "Packing is not supported for vision datasets. Please set `packing=False` in the SFTConfig.",
        "Padding-free training is yet not supported for vision datasets. Please set `padding_free=False` in "
        "the `SFTConfig`.",
    ],
)
def test_a_trl_refusal_falls_back_to_the_old_block(message):
    """A refusal TRL still raises falls back to exactly the old behaviour."""
    module, calls = _patched(raise_on = message)
    packing = message.startswith("Packing")
    t = module.SFTTrainer(
        model = _Model(), args = _config(packing), train_dataset = TEXT, processing_class = _Proc()
    )
    assert len(calls) == 2
    assert calls[-1] == (False, False)
    assert t.args.padding_free is False and t.args.packing is False


class _TextCollator:
    """TRL's DataCollatorForLanguageModeling exposes `padding_free` as a plain field."""

    padding_free = True


@pytest.mark.parametrize("packing", [False, True])
def test_evaluation_keeps_the_text_collator(packing):
    """Only UnslothVisionDataCollator evaluates from an unpacked copy; a text collator copy
    would drop the packed_seq_lengths wrapper and eval_loss would cross documents."""
    collator = _TextCollator()
    module, _ = _patched(collator = collator)
    t = module.SFTTrainer(
        model = _Model(), args = _config(packing), train_dataset = TEXT, processing_class = _Proc()
    )
    assert t.args.padding_free is True
    assert t.get_eval_dataloader() is collator
    assert t.get_test_dataloader(TEXT) is collator


def test_an_unrelated_value_error_still_propagates():
    module, _ = _patched(raise_on = "something else entirely")
    with pytest.raises(ValueError, match = "something else"):
        module.SFTTrainer(
            model = _Model(), args = _config(False), train_dataset = TEXT, processing_class = _Proc()
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
