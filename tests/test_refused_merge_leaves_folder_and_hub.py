# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A merged save that is refused leaves the output folder as it was and creates no Hub repository."""

import json
import os

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
pytest.importorskip("transformers")

import unsloth_zoo.saving_utils as zoo_saving_utils  # noqa: E402
from unsloth import save as unsloth_save  # noqa: E402

needs_zoo_refusal = pytest.mark.skipif(
    not hasattr(zoo_saving_utils, "_refuse_packed_quant_base"),
    reason = "needs the refusal in unsloth_zoo",
)
_FILES = ["adapter_config.json", "adapter_model.safetensors"]


def _model(tmp_path, quant = None):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 2,
    )
    base = LlamaForCausalLM(config)
    base.save_pretrained(tmp_path / "base")
    if quant is not None:
        path = tmp_path / "base" / "config.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "quantization_config": quant}))
        base.config.quantization_config = quant
    base.config._name_or_path = str(tmp_path / "base")
    return peft.get_peft_model(base, peft.LoraConfig(r = 4, target_modules = ["q_proj"]))


@pytest.fixture(autouse = True)
def _offline(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "cpu")
    monkeypatch.setattr(unsloth_save, "_prewarm_base_model_hub_cache", lambda *a, **k: None)


def _adapter_folder(model, tmp_path):
    out = tmp_path / "out"
    model.save_pretrained(out)
    return out, {name: (out / name).read_bytes() for name in _FILES}


def _tokenizer(tmp_path):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    return PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(models.WordLevel({"a": 0}, unk_token = "a")), unk_token = "a"
    )


@pytest.mark.parametrize("route", ["merged", "gguf"])
def test_a_refused_merge_puts_the_adapter_back(tmp_path, monkeypatch, route):
    model = _model(tmp_path)
    out, before = _adapter_folder(model, tmp_path)

    def refuse(*args, **kwargs):
        assert not (out / "adapter_config.json").exists()  # moved while the merge runs
        raise RuntimeError("refused")

    monkeypatch.setattr(zoo_saving_utils, "merge_and_overwrite_lora", refuse)
    with pytest.raises(RuntimeError, match = "refused"):
        if route == "merged":
            unsloth_save.unsloth_generic_save(model, None, str(out), save_method = "merged_16bit")
        else:
            unsloth_save.unsloth_save_pretrained_gguf(model, str(out), _tokenizer(tmp_path))
    assert {name: (out / name).read_bytes() for name in _FILES} == before
    assert not (out / "lora_adapter_before_merge").exists()


def test_the_adapter_stays_aside_once_merged_weights_exist(tmp_path, monkeypatch):
    model = _model(tmp_path)
    out, before = _adapter_folder(model, tmp_path)

    def fail_late(*args, **kwargs):
        (out / "model-00001-of-00002.safetensors").write_bytes(b"merged")
        raise RuntimeError("disk full")

    monkeypatch.setattr(zoo_saving_utils, "merge_and_overwrite_lora", fail_late)
    with pytest.raises(RuntimeError, match = "disk full"):
        unsloth_save.unsloth_generic_save(model, None, str(out), save_method = "merged_16bit")
    moved = out / "lora_adapter_before_merge"
    assert {name: (moved / name).read_bytes() for name in _FILES} == before
    assert not (out / "adapter_config.json").exists()


@needs_zoo_refusal
@pytest.mark.parametrize(
    "method,save_method",
    [
        ("gptq", "merged_16bit"),
        ("gptq", "merged_4bit_forced"),
        ("intel/auto-round", "merged_16bit"),
        ("torchao", "merged_16bit"),
        ("bitnet", "merged_16bit"),
    ],
)
@pytest.mark.parametrize("options", [{"create_pr": True}, {"revision": "candidate"}])
def test_a_refused_push_creates_no_repository(tmp_path, monkeypatch, options, method, save_method):
    model = _model(tmp_path, {"quant_method": method})
    monkeypatch.setattr(unsloth_save, "HfApi", lambda *a, **k: pytest.fail("the Hub was called"))
    with pytest.raises(
        RuntimeError, match = "(packed with [A-Z-]+|a torchao quantized copy), .*Nothing was written"
    ):
        unsloth_save.unsloth_generic_save(
            model,
            None,
            "someone/merged",
            save_method = save_method,
            push_to_hub = True,
            token = "x",
            **options,
        )


@needs_zoo_refusal
@pytest.mark.parametrize("method", ["hqq", "torchao"])
def test_a_model_quantized_while_loading_still_reaches_the_merge(tmp_path, method):
    from unsloth.models.quantized_base_export import refuse_packed_merge

    model = _model(tmp_path)
    model.config.quantization_config = {"quant_method": method}
    refuse_packed_merge(model, "merged_16bit")


@needs_zoo_refusal
@pytest.mark.parametrize("route", ["compressed", "torchao", "openvino"])
def test_a_refused_quantized_push_creates_no_repository(tmp_path, monkeypatch, route):
    import huggingface_hub

    model = _model(tmp_path, {"quant_method": "gptq"})
    for module in (huggingface_hub, unsloth_save):
        monkeypatch.setattr(module, "HfApi", lambda *a, **k: pytest.fail("the Hub was called"))
    # Skips the llm-compressor install and version checks.
    monkeypatch.setattr(unsloth_save, "_compressed_quantize_pythonpath", lambda: "shadow")
    if route == "compressed":
        args = (unsloth_save._unsloth_save_compressed_tensors, "FP8_DYNAMIC", False, "fp8")
    elif route == "torchao":
        pytest.importorskip("torchao")
        args = (unsloth_save._unsloth_save_torchao, "fp8", "torchao-fp8")
    else:
        monkeypatch.setattr(unsloth_save, "_openvino_export_args", lambda *a: [])
        monkeypatch.setattr(unsloth_save, "_openvino_transformers_mismatch", lambda *a: None)
        args = (unsloth_save._unsloth_save_openvino,)
    export, *rest = args
    with pytest.raises(RuntimeError, match = "packed with GPTQ, .*Nothing was written"):
        export(model, "someone/merged", None, *rest, push_to_hub = True, token = "x")


@needs_zoo_refusal
def test_an_adapter_push_from_a_packed_base_is_not_refused(tmp_path):
    from unsloth.models.quantized_base_export import refuse_packed_merge
    refuse_packed_merge(_model(tmp_path, {"quant_method": "gptq"}), "lora")


@needs_zoo_refusal
def test_a_load_in_fp8_copy_is_judged_by_its_16bit_source(tmp_path):
    from unsloth.models.quantized_base_export import refuse_packed_merge

    model = _model(tmp_path / "copy", {"quant_method": "torchao"})
    _model(tmp_path / "source")
    record = {"model_name": str(tmp_path / "source" / "base"), "revision": None}
    (tmp_path / "copy" / "base" / "unsloth_fp8_source.json").write_text(json.dumps(record))
    refuse_packed_merge(model, "merged_16bit")
