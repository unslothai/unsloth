# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""merged_16bit and GGUF exports without a LoRA adapter write real 16-bit weights for an NVFP4 / FP8 base."""

from __future__ import annotations

import glob
import json
import os

import pytest
import torch

if not hasattr(torch, "float8_e4m3fn"):
    pytest.skip("float8_e4m3fn unavailable", allow_module_level = True)
transformers = pytest.importorskip("transformers")
save = pytest.importorskip("unsloth.save", exc_type = ImportError)
zoo_saving = pytest.importorskip("unsloth_zoo.saving_utils", exc_type = ImportError)

from safetensors.torch import load_file, save_file

if not hasattr(zoo_saving, "_inspect_compressed_nvfp4"):
    pytest.skip("needs the NVFP4 merge of unsloth_zoo", allow_module_level = True)

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


@pytest.fixture(autouse = True)
def _no_card(monkeypatch):
    # UNSLOTH_ALLOW_CPU keeps the device type "cuda" on a runner without one.
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: "NoGPU")
    monkeypatch.setattr(zoo_saving, "_active_merge_device", lambda: "cpu")


def _pack_nvfp4(weight):
    weight = weight.float()
    rows, cols = weight.shape
    global_scale = (448 * 6 / weight.abs().max()).reshape(1)
    groups = weight.view(rows, -1, 16)
    scale = (groups.abs().amax(-1) / 6 * global_scale).clamp(2**-6, 448).to(torch.float8_e4m3fn)
    step = (scale.float() / global_scale).unsqueeze(-1)
    codes = ((groups / step).abs().unsqueeze(-1) - _E2M1).abs().argmin(-1)
    decoded = (torch.where(groups < 0, -_E2M1[codes], _E2M1[codes]) * step).view(rows, cols)
    codes = (codes + 8 * (groups < 0)).view(rows, cols).to(torch.uint8)
    state = {
        "weight_packed": codes[:, ::2] | (codes[:, 1::2] << 4),
        "weight_scale": scale,
        "weight_global_scale": global_scale,
        "input_global_scale": torch.tensor([12.5]),
    }
    return state, decoded.to(torch.bfloat16)


def _pack_fp8(weight):
    weight = weight.float()
    scale = (weight.abs().amax(1, keepdim = True) / 448).to(torch.bfloat16)
    packed = (weight / scale).to(torch.float8_e4m3fn)
    return {"weight": packed, "weight_scale": scale}, (packed.float() * scale.float()).to(
        torch.bfloat16
    )


def _quant_config(kind):
    nvfp4 = {
        "num_bits": 4,
        "type": "float",
        "strategy": "tensor_group",
        "group_size": 16,
        "symmetric": True,
    }
    fp8 = {"num_bits": 8, "type": "float", "strategy": "channel", "symmetric": True}
    groups = {
        "nvfp4": {"format": "nvfp4-pack-quantized", "targets": ["Linear"], "weights": nvfp4},
        "fp8": {"format": "float-quantized", "targets": ["re:.*self_attn.*"], "weights": fp8},
    }
    if kind != "mixed":
        groups = {kind: groups[kind]}
    fmt = "mixed-precision" if kind == "mixed" else groups[kind]["format"]
    return {
        "quant_method": "compressed-tensors",
        "format": fmt,
        "config_groups": groups,
        "ignore": ["lm_head"],
    }


def _model_on_checkpoint(
    folder,
    kind,
    dense_in_memory = False,
):
    """(model as a load leaves it, {key: decoded bf16 tensor}); the checkpoint it came from is `folder`."""
    config = transformers.LlamaConfig(
        hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 4,
        num_key_value_heads = 2, vocab_size = 96, max_position_embeddings = 64, tie_word_embeddings = False,
    )  # fmt: skip
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config).to(torch.bfloat16)
    decoded = {k: v.clone() for k, v in model.state_dict().items()}
    on_disk = dict(decoded)
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear) or name == "lm_head":
            continue
        fp8 = kind == "fp8" or (kind == "mixed" and "self_attn" in name)
        state, decoded[name + ".weight"] = (_pack_fp8 if fp8 else _pack_nvfp4)(module.weight.data)
        on_disk.pop(name + ".weight")
        on_disk.update({f"{name}.{k}": v for k, v in state.items()})
        del module._parameters["weight"]
        live = {**state, "weight": decoded[name + ".weight"].clone()} if dense_in_memory else state
        if dense_in_memory:
            live.pop("weight_packed", None)
        for key, value in live.items():
            module.register_parameter(key, torch.nn.Parameter(value, requires_grad = False))
    os.makedirs(folder)
    save_file(
        {k: v.contiguous() for k, v in on_disk.items()},
        os.path.join(folder, "model.safetensors"),
        metadata = {"format": "pt"},
    )
    with open(os.path.join(folder, "config.json"), "w") as f:
        json.dump(
            {
                **config.to_dict(),
                "architectures": ["LlamaForCausalLM"],
                "quantization_config": _quant_config(kind),
            },
            f,
        )
    model.config._name_or_path = folder
    model.config.quantization_config = _quant_config(kind)
    model.config._pre_quantization_dtype = torch.bfloat16
    return model, decoded


def _written(folder):
    out = {}
    for path in glob.glob(os.path.join(folder, "*.safetensors")):
        out.update(load_file(path))
    with open(os.path.join(folder, "config.json")) as f:
        return out, json.load(f)


def _assert_dense(folder, decoded):
    out, config = _written(folder)
    assert "quantization_config" not in config
    assert set(out) == set(decoded)
    for key, value in decoded.items():
        assert out[key].dtype == torch.bfloat16 and torch.equal(out[key], value), key


@pytest.mark.parametrize("kind", ["nvfp4", "mixed", "fp8"])
@pytest.mark.parametrize("trained_in_place", [False, True])
def test_merged_16bit_without_an_adapter_is_16bit(kind, trained_in_place, tmp_path):
    model, decoded = _model_on_checkpoint(str(tmp_path / "base"), kind)
    if trained_in_place:
        # merge_and_unload() left one layer dense: the checkpoint on disk is no longer the model.
        layer = model.model.layers[0].mlp.up_proj
        layer._parameters.clear()
        layer.weight = torch.nn.Parameter(torch.randn(64, 32, dtype = torch.bfloat16))
        decoded["model.layers.0.mlp.up_proj.weight"] = layer.weight.data
        model._unsloth_peft_unloaded = True
    out = str(tmp_path / "out")
    save.unsloth_generic_save(model, None, out, save_method = "merged_16bit")
    _assert_dense(out, decoded)
    assert model.config.quantization_config == _quant_config(kind)


@pytest.mark.parametrize("kind", ["nvfp4", "fp8"])
def test_full_finetuned_weights_are_not_scaled_again(kind, tmp_path):
    # Full finetuning trains the decompressed weights; the old scales are still registered beside them.
    model, decoded = _model_on_checkpoint(str(tmp_path / "base"), kind, dense_in_memory = True)
    weight = model.model.layers[1].self_attn.q_proj.weight
    weight.data += 1
    decoded["model.layers.1.self_attn.q_proj.weight"] = weight.data
    model._unsloth_full_finetuning = True
    out = str(tmp_path / "out")
    save.unsloth_generic_save(model, None, out, save_method = "merged_16bit")
    _assert_dense(out, decoded)


@pytest.mark.parametrize(
    "kind, state", [("nvfp4", "loaded"), ("mixed", "loaded"), ("fp8", "finetuned"), ("fp8", "hub")]
)
def test_gguf_converter_reads_16bit_weights(kind, state, tmp_path, monkeypatch):
    model, decoded = _model_on_checkpoint(
        str(tmp_path / "base"), kind, dense_in_memory = state != "loaded"
    )
    model._unsloth_full_finetuning = state == "finetuned"
    if state == "hub":
        model.config._name_or_path = "unsloth-tests/not-a-real-repo"
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    class _Reached(Exception):
        pass

    seen = {}

    def converter(
        *args,
        model_directory = None,
        **kwargs,
    ):
        folder = model_directory or next(a for a in args if isinstance(a, str) and os.path.isdir(a))
        seen["written"] = _written(folder)
        raise _Reached

    class _Tokenizer:
        chat_template = None
        bos_token = eos_token = None

        def save_pretrained(self, save_directory):
            pass

    monkeypatch.setattr(save, "save_to_gguf", converter)
    monkeypatch.setattr(save, "fix_tokenizer_bos_token", lambda tokenizer: (False, None))
    with pytest.raises((_Reached, RuntimeError)):
        save.unsloth_save_pretrained_gguf(
            model, str(tmp_path / "out"), _Tokenizer(), quantization_method = "bf16"
        )
    out, config = seen["written"]
    assert "quantization_config" not in config and set(out) == set(decoded)
    assert all(torch.equal(out[k], v) for k, v in decoded.items())


def test_a_local_fp8_checkpoint_is_still_converted_in_place(tmp_path):
    model, _ = _model_on_checkpoint(str(tmp_path / "base"), "fp8")
    assert save._gguf_reused_checkpoint_dir(model) == str(tmp_path / "base")


def _hub(monkeypatch, model, head):
    import huggingface_hub

    model.config._name_or_path = "unsloth-tests/repo"
    model.config._commit_hash = "a" * 40
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda name, file, **kwargs: f"/hub/{head}/{file}"
    )


def test_only_the_checkpoint_that_was_loaded_is_read_from_disk(tmp_path, monkeypatch):
    from unsloth.models.quantized_base_export import _unchanged_checkpoint_folder

    model, _ = _model_on_checkpoint(str(tmp_path / "base"), "nvfp4")
    assert _unchanged_checkpoint_folder(model) == str(tmp_path / "base")
    model._unsloth_hub_subfolder = "sub"
    assert _unchanged_checkpoint_folder(model) is None
    del model._unsloth_hub_subfolder
    _hub(monkeypatch, model, head = "a" * 40)
    assert _unchanged_checkpoint_folder(model) == "/hub/" + "a" * 40
    # Loaded with `revision = ...`, or the repo changed since: the default branch holds other weights.
    _hub(monkeypatch, model, head = "b" * 40)
    assert _unchanged_checkpoint_folder(model) is None


def test_a_layout_unsloth_zoo_refuses_is_written_from_memory(tmp_path):
    model, decoded = _model_on_checkpoint(str(tmp_path / "base"), "nvfp4", dense_in_memory = True)
    path = tmp_path / "base" / "config.json"
    config = json.loads(path.read_text())
    group = config["quantization_config"]["config_groups"]["nvfp4"]
    group["output_activations"] = {"num_bits": 8, "type": "float"}
    path.write_text(json.dumps(config))
    out = str(tmp_path / "out")
    save.unsloth_generic_save(model, None, out, save_method = "merged_16bit")
    _assert_dense(out, decoded)


@pytest.mark.parametrize(
    "kind, name, value",
    [
        ("nvfp4", "weight_packed", torch.zeros(64, 8, dtype = torch.int32)),
        ("nvfp4", "weight_g_idx", torch.zeros(32, dtype = torch.int32)),
        ("fp8", "weight", torch.ones(64, 32, dtype = torch.int8)),
    ],
)
def test_weights_no_decoder_reads_are_refused(kind, name, value, tmp_path):
    model, _ = _model_on_checkpoint(str(tmp_path / "base"), kind)
    layer = model.model.layers[0].mlp.up_proj
    layer.register_parameter(name, torch.nn.Parameter(value, requires_grad = False))
    model._unsloth_peft_unloaded = True
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match = "Nothing was written"):
        save.unsloth_generic_save(model, None, str(out), save_method = "merged_16bit")
    assert not out.exists() or not os.listdir(out)


@pytest.mark.parametrize("method", ["merged_4bit_forced", "forced_merged_4bit"])
def test_merged_4bit_names_the_quantized_base(method, tmp_path):
    model, _ = _model_on_checkpoint(str(tmp_path / "base"), "nvfp4")
    with pytest.raises(RuntimeError, match = "merged_16bit"):
        save.unsloth_generic_save(model, None, str(tmp_path / "out"), save_method = method)
    assert not (tmp_path / "out").exists()


def test_other_bases_are_left_alone():
    from unsloth.models import quantized_base_export as export
    config = lambda quant: type(
        "M", (), {"config": type("C", (), {"quantization_config": quant, "_name_or_path": "x"})()}
    )()  # noqa: E731
    for quant in (
        None,
        {"quant_method": "bitsandbytes", "load_in_4bit": True},
        {"quant_method": "mxfp4"},
        {"quant_method": "torchao"},
    ):
        assert export.quantized_base_format(config(quant)) is None
        export.refuse_merged_4bit(config(quant))
