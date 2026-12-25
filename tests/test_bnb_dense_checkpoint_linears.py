# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A Linear a bitsandbytes 4-bit checkpoint stores unquantized must stay a plain Linear, whatever its skip list calls it."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")

try:
    from transformers.core_model_loading import rename_source_key  # noqa: F401
    from transformers.quantizers.quantizers_utils import should_convert_module
except Exception:  # transformers 4.x matches skip entries as substrings
    pytest.skip("transformers 5 only", allow_module_level = True)

from transformers import BitsAndBytesConfig  # noqa: E402
from transformers.quantizers.quantizer_bnb_4bit import Bnb4BitHfQuantizer  # noqa: E402
from transformers.quantizers.quantizer_bnb_8bit import Bnb8BitHfQuantizer  # noqa: E402

from unsloth.import_fixes import fix_transformers_bnb_dense_checkpoint_linears  # noqa: E402

TEXT = dict(
    hidden_size = 16,
    intermediate_size = 32,
    num_hidden_layers = 2,
    num_attention_heads = 2,
    num_key_value_heads = 2,
    vocab_size = 64,
)


def _qwen2_vl():
    from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration

    rope = {"rope_type": "default", "mrope_section": [1, 1, 2], "rope_theta": 10000.0}
    config = Qwen2VLConfig(
        text_config = {**TEXT, "rope_parameters": rope},
        vision_config = dict(depth = 2, embed_dim = 16, hidden_size = 16, num_heads = 2, mlp_ratio = 2),
    )
    old = lambda name: name.replace("model.language_model.", "model.").replace(
        "model.visual.", "visual."
    )
    dense = ("model.visual.", "model.language_model.layers.1.mlp.", "lm_head")
    skip = ["lm_head", "visual.blocks.0.attn", "visual.blocks.0.mlp", "visual.blocks.1.attn"]
    skip += ["visual.blocks.1.mlp", "visual.merger.mlp", "model.layers.1.mlp"]
    return Qwen2VLForConditionalGeneration, config, old, dense, skip


def _gemma3():
    from transformers import Gemma3Config, Gemma3ForConditionalGeneration

    vision = dict(hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2)
    config = Gemma3Config(
        text_config = {**TEXT, "head_dim": 8},
        vision_config = {**vision, "image_size": 28, "patch_size": 14},
    )

    def old(name):
        for new_prefix, old_prefix in (
            ("model.vision_tower.vision_model.", "vision_tower.vision_model."),
            ("model.vision_tower.", "vision_tower.vision_model."),
            ("model.language_model.", "language_model.model."),
            ("lm_head", "language_model.lm_head"),
        ):
            if name.startswith(new_prefix):
                return old_prefix + name[len(new_prefix) :]
        return name

    dense = ("model.vision_tower.", "model.language_model.layers.0.mlp.", "lm_head")
    skip = ["lm_head", "language_model.model.layers.0.mlp"]
    skip += [f"vision_tower.vision_model.encoder.layers.0.{x}" for x in ("self_attn", "mlp")]
    return Gemma3ForConditionalGeneration, config, old, dense, skip


def _llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    # A text checkpoint with a skip list that names nothing: only the file knows layer 1's MLP is dense.
    dense = ("model.layers.1.mlp.", "lm_head")
    return LlamaForCausalLM, LlamaConfig(**TEXT), lambda name: name, dense, ["lm_head"]


def _checkpoint(path, case):
    model_class, config, old, dense, skip = case()
    with torch.device("meta"):
        model = model_class(config)
    linears = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    kept = {n for n in linears if n.startswith(dense)}
    assert kept and linears - kept
    tensors = {}
    for name in linears:
        tensors[old(name + ".weight")] = torch.zeros(2, 2)
        if name not in kept:
            tensors[old(name) + ".weight.quant_state.bitsandbytes__nf4"] = torch.zeros(1)
    file = str(path / "model.safetensors")
    safetensors_torch.save_file(tensors, file)
    return model, linears, kept, skip, file


def _converted(
    monkeypatch,
    quantizer_cls,
    config,
    model,
    file,
    pre_quantized = True,
):
    """The linears transformers would turn into bitsandbytes layers; needs no bitsandbytes."""
    import transformers.integrations as integrations

    seen = {}

    def record(
        model,
        modules_to_not_convert = None,
        **kwargs,
    ):
        seen["names"] = {
            name
            for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear)
            and should_convert_module(name, modules_to_not_convert)
        }
        return model

    monkeypatch.setattr(integrations, "replace_with_bnb_linear", record, raising = False)
    quantizer = quantizer_cls(config, pre_quantized = pre_quantized)
    quantizer._process_model_before_weight_loading(
        model, device_map = {"": "cpu"}, checkpoint_files = [file]
    )
    assert "get_modules_to_not_convert" not in vars(quantizer)
    return seen["names"]


@pytest.fixture(autouse = True)
def _fix():
    fix_transformers_bnb_dense_checkpoint_linears()
    fix_transformers_bnb_dense_checkpoint_linears()  # a second call changes nothing


@pytest.mark.parametrize("case", [_qwen2_vl, _gemma3, _llama])
def test_dense_checkpoint_linears_are_not_converted(monkeypatch, tmp_path, case):
    model, linears, kept, skip, file = _checkpoint(tmp_path, case)
    config = BitsAndBytesConfig(load_in_4bit = True, llm_int8_skip_modules = list(skip))
    names = _converted(monkeypatch, Bnb4BitHfQuantizer, config, model, file)
    assert names == linears - kept
    assert config.llm_int8_skip_modules == skip  # what the model is saved with


def test_checkpoint_without_a_skip_list(monkeypatch, tmp_path):
    model, linears, kept, _, file = _checkpoint(tmp_path, _llama)
    config = BitsAndBytesConfig(load_in_4bit = True)
    names = _converted(monkeypatch, Bnb4BitHfQuantizer, config, model, file)
    assert names == linears - kept and config.llm_int8_skip_modules is None


def test_quantizing_while_loading_is_untouched(monkeypatch, tmp_path):
    model, linears, _, _, file = _checkpoint(tmp_path, _llama)
    config = BitsAndBytesConfig(load_in_4bit = True, llm_int8_skip_modules = ["lm_head"])
    names = _converted(monkeypatch, Bnb4BitHfQuantizer, config, model, file, pre_quantized = False)
    assert names == linears - {"lm_head"}


def test_llm_int8_checkpoint(monkeypatch, tmp_path):
    model, linears, kept, skip, _ = _checkpoint(tmp_path, _llama)
    file = str(tmp_path / "int8.safetensors")
    tensors = {name + ".weight": torch.zeros(2, 2) for name in linears}
    tensors.update({name + ".SCB": torch.zeros(2) for name in linears - kept})
    safetensors_torch.save_file(tensors, file)
    config = BitsAndBytesConfig(load_in_8bit = True, llm_int8_skip_modules = list(skip))
    names = _converted(monkeypatch, Bnb8BitHfQuantizer, config, model, file)
    assert names == linears - kept
