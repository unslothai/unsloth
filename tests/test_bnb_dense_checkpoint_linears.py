# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A Linear a bitsandbytes 4-bit checkpoint stores unquantized must stay a plain Linear, whatever its skip list calls it."""

import json
import os

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")

TRANSFORMERS_5 = int(transformers.__version__.split(".")[0]) >= 5
if TRANSFORMERS_5:
    from transformers.quantizers.quantizers_utils import should_convert_module
else:
    pytest.importorskip("bitsandbytes", reason = "BitsAndBytesConfig of transformers 4.x needs it")

    def should_convert_module(name, skip):
        """The rule inside transformers 4.x's _replace_with_bnb_linear."""
        return name.split(".")[-1] not in skip and not any(
            k + "." in name or k == name for k in skip
        )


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

    rope = {"rope_type": "default", "mrope_section": [1, 1, 2]}
    if TRANSFORMERS_5:
        rope = {"rope_parameters": {**rope, "rope_theta": 10000.0}}
    else:
        rope = {"rope_scaling": rope}
    config = Qwen2VLConfig(
        text_config = {**TEXT, **rope},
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
    if TRANSFORMERS_5:
        files = {"checkpoint_files": [file]}
    else:  # 4.x does not pass the files on
        files = {}
        model.config._name_or_path = os.path.dirname(file)
    quantizer._process_model_before_weight_loading(model, device_map = {"": "cpu"}, **files)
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
    os.remove(str(tmp_path / "model.safetensors"))
    config = BitsAndBytesConfig(load_in_8bit = True, llm_int8_skip_modules = list(skip))
    names = _converted(monkeypatch, Bnb8BitHfQuantizer, config, model, file)
    assert names == linears - kept


def test_real_load_keeps_dense_layers_dense(tmp_path):
    """A 4-bit Gemma 3 whose skip list has the names from before the rename loads and runs, and matches the original."""
    bnb = pytest.importorskip("bitsandbytes")
    model_class, config, _, dense, skip = _gemma3()
    names = [
        "lm_head",
        "multi_modal_projector",
        "model.vision_tower",
        "model.language_model.layers.0.mlp",
    ]
    cpu = {"torch_dtype": torch.float32, "device_map": {"": "cpu"}}
    quant = dict(load_in_4bit = True, bnb_4bit_quant_type = "nf4", bnb_4bit_compute_dtype = torch.float32)
    torch.manual_seed(0)
    model_class(config).save_pretrained(tmp_path / "full")
    try:
        model = model_class.from_pretrained(
            tmp_path / "full",
            quantization_config = BitsAndBytesConfig(**quant, llm_int8_skip_modules = names),
            **cpu,
        )
        ids = torch.arange(8)[None]
        with torch.no_grad():
            expected = model(input_ids = ids).logits
    except Exception as error:
        pytest.skip(f"no bitsandbytes 4-bit on this CPU: {error}")
    model.save_pretrained(tmp_path / "4bit")
    path = tmp_path / "4bit" / "config.json"
    saved = json.loads(path.read_text(encoding = "utf-8"))
    saved["quantization_config"]["llm_int8_skip_modules"] = [*skip, "multi_modal_projector"]
    path.write_text(json.dumps(saved), encoding = "utf-8")

    loaded = model_class.from_pretrained(tmp_path / "4bit", **cpu)
    for name, module in loaded.named_modules():
        if isinstance(module, torch.nn.Linear):
            assert isinstance(module, bnb.nn.Linear4bit) != name.startswith(dense), name
    with torch.no_grad():
        assert torch.allclose(loaded(input_ids = ids).logits, expected, atol = 1e-5)
