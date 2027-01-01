# SPDX-License-Identifier: AGPL-3.0-only

import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
from safetensors.torch import save_file

_CHILD = Path(__file__).resolve().parents[1] / "unsloth" / "_compressed_quantize.py"
_spec = importlib.util.spec_from_file_location("compressed_quantize_towers", _CHILD)
child = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(child)


def _matches(name, patterns):
    return any(re.match(p[3:], name) if p.startswith("re:") else p == name for p in patterns)


@pytest.mark.parametrize(
    "family",
    "Gemma3 Gemma4 Mistral3 Llama4 Lfm2Vl Qwen2_5_VL InternVL Voxtral Kimi_K25".split(),
)
def test_only_the_text_model_is_quantized(family):
    cls = getattr(transformers, f"{family}ForConditionalGeneration", None)
    if cls is None:
        pytest.skip(f"this transformers has no {family}")
    towers = {"vision_config": {}, "audio_config": {}} if family == "Gemma4" else {}
    config = cls.config_class(**towers)
    with torch.device("meta"):
        model = cls(config)
    linear = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    text = {n for n in linear if "language_model." in n and not n.endswith("lm_head")}
    assert text and any(n not in text and not n.endswith("lm_head") for n in linear)
    ignore = child.compressed_ignore_patterns(config)
    assert {n for n in linear if not _matches(n, ignore)} == text


@pytest.mark.parametrize(
    "name",
    [
        "Qwen3ForSequenceClassification",
        "Qwen3ForTokenClassification",
        "RobertaForSequenceClassification",
        "DebertaV2ForSequenceClassification",
        "DistilBertForSequenceClassification",
        "ModernBertForSequenceClassification",
        "XLNetForSequenceClassification",
        "T5ForSequenceClassification",
        "BertForQuestionAnswering",
    ],
)
def test_the_whole_head_of_a_classifier_stays_in_16_bits(name):
    cls = getattr(transformers, name)
    config = cls.config_class()
    with torch.device("meta"):
        model = cls(config)
    text = {id(m) for m in getattr(model, model.base_model_prefix).modules()}
    linear = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    ignore = child._ignored_layers(config, model, "FP8_DYNAMIC")
    left = {n for n in linear if _matches(n, ignore)}
    assert left and left == {n for n, m in linear.items() if id(m) not in text}


def test_a_text_model_has_no_task_head():
    with torch.device("meta"):
        model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config())
    assert child.task_head(model) == []


def test_a_name_counts_only_as_a_whole():
    ignore = child.compressed_ignore_patterns(None)
    for name in (
        "vision_tower.blocks.0.attn",
        "model.vision_encoder.layers.0.fc1",
        "model.vision_adapter.fc1",
        "model.vision_projection.linear_1",
        "model.vision_embed_tokens",
        "visual_tokenizer.head.0",
        "base_model.model.model.audio_tower.layers.0.fc1",
        "model.embed_vision.embedding_projection",
        "model.embed_audio.embedding_projection",
        "model.projector.linear_1",
        "mm_projector.linear_1",
        "model.connector.modality_projection.proj",
        "model.aligner.fc1",
        "model.merger.linear_1",
        "mlp_AR.linear_1",
        "model.resampler_model.mlp",
        "language_model.lm_head",
    ):
        assert _matches(name, ignore), name
    for name in (
        "model.layers.0.mlp.down_proj",
        "model.language_model.layers.0.mlp.vision_moe.experts.0.up_proj",
        "model.layers.0.self_attn.q_proj_vision_model",
    ):
        assert not _matches(name, ignore), name


class _VisionModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        linear = lambda: torch.nn.Linear(32, 32)
        self.config = types.SimpleNamespace(vision_config = object())
        self.language_model = torch.nn.ModuleDict({"up_proj": linear()})
        self.spatial_projectors = torch.nn.ModuleList([linear()])
        self.vision_tower = linear()
        self.lm_head = linear()

    def get_decoder(self):
        return self.language_model


def test_a_part_with_an_unknown_name_stays_in_16_bits_too():
    model = _VisionModel()
    named = child.compressed_ignore_patterns(model.config)
    assert child._ignored_layers(model.config, model, "FP8_DYNAMIC") == [
        *named,
        "spatial_projectors.0",
    ]
    model.config.is_encoder_decoder = True
    assert child._ignored_layers(model.config, model, "FP8_DYNAMIC") == named


def _export(
    monkeypatch,
    tmp_path,
    *flags,
    config = None,
    pickled = False,
):
    recipe = {}
    fake = types.ModuleType("llmcompressor.modifiers.quantization")
    fake.QuantizationModifier = lambda **kwargs: recipe.update(kwargs)
    fake.oneshot = lambda **_: None
    for name in ("llmcompressor", "llmcompressor.modifiers", fake.__name__):
        monkeypatch.setitem(sys.modules, name, fake)
    model = torch.nn.Module()
    model.config, model.head = config, torch.nn.MultiheadAttention(4, 1)
    if pickled:
        torch.save(model.state_dict(), tmp_path / "pytorch_model.bin")
    else:
        save_file(model.state_dict(), tmp_path / "model.safetensors")

    def save_pretrained(out, **_):
        save_file(model.state_dict(), Path(out, "model.safetensors"))
        written = {"quantization_config": {"ignore": ["lm_head"]}}
        Path(out, "config.json").write_text(json.dumps(written))

    model.save_pretrained = save_pretrained
    tokenizer = types.SimpleNamespace(save_pretrained = lambda out: None)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_, **__: tokenizer)
    monkeypatch.setattr(child, "_from_pretrained", lambda *_: model)
    monkeypatch.setattr(child, "_use_the_cpu_without_a_card", lambda: None)
    monkeypatch.setattr(child, "_build_calibration_dataset", lambda *_: None)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["x", "--model", str(tmp_path), "--out", str(out), *flags])
    child.main()
    written = json.loads((out / "config.json").read_text())
    return recipe["ignore"], written["quantization_config"]["ignore"]


def test_calibration_on_text_skips_the_layers_that_look_at_the_image(tmp_path, monkeypatch):
    text = types.SimpleNamespace(cross_attention_layers = [3, 8])
    config = types.SimpleNamespace(text_config = text)
    for flags in (["--scheme", "NVFP4", "--needs-calibration"], ["--scheme", "FP8_DYNAMIC"]):
        ignore, _ = _export(monkeypatch, tmp_path, *flags, config = config)
        skipped = [i for i in range(40) if _matches(f"model.language_model.layers.{i}.mlp", ignore)]
        assert skipped == ([3, 8] if len(flags) == 3 else [])


@pytest.mark.parametrize("pickled", [False, True])
def test_the_output_layer_of_a_multihead_attention_is_listed(tmp_path, monkeypatch, pickled):
    # compressed-tensors leaves it out, and Transformers 4 then looks for quantized weights.
    flags = ("--scheme", "NVFP4", "--needs-calibration")
    _, listed = _export(monkeypatch, tmp_path, *flags, pickled = pickled)
    assert listed == ["lm_head", "head.out_proj"]
