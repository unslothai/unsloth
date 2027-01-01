# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os

import pytest
import torch
import transformers
from safetensors.torch import load_file, save_file

from unsloth.models import _missing_weights as mw
from unsloth.models._utils import RaiseUninitialized

FIVE = int(transformers.__version__.split(".")[0]) >= 5


def _moe(layers = 2):
    config = transformers.Qwen3MoeConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 32,
        moe_intermediate_size = 16,
        num_experts = 2,
        num_experts_per_tok = 1,
        num_hidden_layers = layers,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 16,
        tie_word_embeddings = False,
    )
    return transformers.Qwen3MoeForCausalLM(config)


def _gemma3():
    text = dict(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 16,
        pad_token_id = 0,
    )
    vision = dict(
        hidden_size = 16,
        intermediate_size = 16,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        image_size = 28,
        patch_size = 14,
    )
    config = transformers.Gemma3Config(
        text_config = text, vision_config = vision, mm_tokens_per_image = 4, image_token_index = 5
    )
    return transformers.Gemma3ForConditionalGeneration(config)


def _save(
    model,
    path,
    drop = None,
):
    model.save_pretrained(path)
    file = os.path.join(path, "model.safetensors")
    state = load_file(file)
    if drop is not None:
        state = {k: v for k, v in state.items() if drop not in k}
        save_file(state, file, metadata = {"format": "pt"})
    return str(path)


def _load(
    path,
    model_class = transformers.Qwen3MoeForCausalLM,
    **kwargs,
):
    guard = RaiseUninitialized()
    try:
        return model_class.from_pretrained(path, **kwargs)
    finally:
        guard.remove()


def _quantized(path):
    """Marks the repo as packed; its FP8 part is one projection, the rest is 16 bit."""
    pytest.importorskip("compressed_tensors")
    file = os.path.join(path, "config.json")
    with open(file) as f:
        config = json.load(f)
    weights = dict(num_bits = 8, type = "float", symmetric = True, strategy = "channel", dynamic = False)
    config["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "quantization_status": "compressed",
        "config_groups": {
            "group_0": {
                "targets": ["re:.*layers.0.self_attn.o_proj$"],
                "weights": weights,
                "format": "float-quantized",
            }
        },
        "ignore": ["lm_head"],
    }
    with open(file, "w") as f:
        json.dump(config, f)
    state = load_file(os.path.join(path, "model.safetensors"))
    name = "model.layers.0.self_attn.o_proj.weight"
    w = state[name].float()
    scale = (w.abs().amax(1, keepdim = True) / 448).clamp(min = 1e-12)
    state[name], state[name + "_scale"] = (w / scale).to(torch.float8_e4m3fn), scale
    save_file(state, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})
    return path


@pytest.mark.parametrize("drop", ["experts", "self_attn.q_proj", "input_layernorm"])
def test_a_kind_missing_in_every_layer_stops_the_load(tmp_path, drop):
    with pytest.raises(Exception, match = "random values|not initialized") as error:
        _load(_save(_moe(), tmp_path, drop))
    assert drop in str(error.value)
    if FIVE:
        assert str(error.value).endswith("UNSLOTH_WARN_UNINITIALIZED=0.")


@pytest.mark.skipif(not FIVE, reason = "the transformers 4 check stays as it is")
@pytest.mark.parametrize(
    "drop", ["layers.1.mlp.experts", "layers.0.self_attn.q_proj", "lm_head", "model.norm"]
)
def test_a_16_bit_repo_gets_one_warning(tmp_path, capsys, drop):
    _load(_save(_moe(), tmp_path, drop))
    out = capsys.readouterr().out
    assert out.count("Unsloth: Warning:") == 1 and drop in out and "random values" in out
    assert out.strip().endswith("UNSLOTH_WARN_UNINITIALIZED=0.")


@pytest.mark.skipif(not FIVE, reason = "the transformers 4 check stays as it is")
@pytest.mark.parametrize("drop", ["layers.1.mlp.experts", "lm_head", "model.norm"])
def test_a_quantized_repo_stops(tmp_path, capsys, drop):
    _load(_quantized(_save(_moe(), tmp_path / "whole")))
    assert "Unsloth: Warning:" not in capsys.readouterr().out
    with pytest.raises(RuntimeError, match = "16-bit version") as error:
        _load(_quantized(_save(_moe(), tmp_path / "part", drop)))
    assert drop in str(error.value)


@pytest.mark.skipif(
    tuple(int(n) for n in transformers.__version__.split(".")[:2]) < (5, 5),
    reason = "transformers 5.2 leaves these biases uninitialised, so there the load stops",
)
def test_biases_the_checkpoint_was_made_without_only_warn(tmp_path, capsys):
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        attention_bias = True,
        tie_word_embeddings = False,
    )
    path = _save(transformers.LlamaForCausalLM(config), tmp_path, "bias")
    guard = RaiseUninitialized()
    try:
        transformers.LlamaForCausalLM.from_pretrained(path)
    finally:
        guard.remove()
    out = capsys.readouterr().out
    assert out.count("Unsloth: Warning:") == 1 and "bias" in out and "now zero" in out


@pytest.mark.skipif(not FIVE, reason = "the transformers 4 check stays as it is")
def test_a_retry_in_an_except_block_still_warns(tmp_path, capsys):
    path = _save(_moe(), tmp_path, "lm_head")
    try:
        raise ValueError
    except ValueError:
        _load(path)
    assert capsys.readouterr().out.count("Unsloth: Warning:") == 1


def test_a_failed_load_does_not_leave_the_check_on(tmp_path):
    path = _save(_moe(), tmp_path, "experts")
    with pytest.raises(Exception, match = "random values|not initialized"):
        _load(path)
    assert not mw._running()
    transformers.Qwen3MoeForCausalLM.from_pretrained(path)


@pytest.mark.skipif(not FIVE, reason = "the transformers 4 check stays as it is")
def test_a_repo_requantized_on_load_still_counts_as_quantized(tmp_path):
    path = _quantized(_save(_moe(), tmp_path))
    assert mw._repo_is_quantized(path, None)
    assert not mw._repo_is_quantized(_save(_moe(), tmp_path / "plain"), None)


@pytest.mark.skipif(not FIVE, reason = "the transformers 4 check stays as it is")
def test_a_first_load_that_quantizes_to_fp4_is_checked(tmp_path, monkeypatch):
    import inspect

    from unsloth.models import onthefly_quant as oq

    base = transformers.PreTrainedModel
    for name in ("_load_pretrained_model", "_finalize_model_loading"):
        monkeypatch.setattr(base, name, staticmethod(inspect.unwrap(getattr(base, name))))
    monkeypatch.setattr(oq, "_HOOKS_INSTALLED", [False])
    monkeypatch.setattr(oq, "_QUANT_DEVICES", ("cuda", "xpu", "cpu"))
    path = _save(_moe(), tmp_path, "self_attn.q_proj")
    with oq.onthefly_fp4_loading("nvfp4"), pytest.raises(RuntimeError, match = "random values"):
        _load(path)


def test_the_switch_silences_both(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("UNSLOTH_WARN_UNINITIALIZED", "0")
    _load(_save(_moe(), tmp_path / "all", "experts"))
    _load(_save(_moe(), tmp_path / "one", "layers.1.mlp.experts"))
    assert "Unsloth:" not in capsys.readouterr().out


def test_only_loads_by_unsloth_are_checked(tmp_path):
    path = _save(_moe(), tmp_path, "experts")
    transformers.Qwen3MoeForCausalLM.from_pretrained(path)


def test_complete_and_tied_models_load(tmp_path, capsys):
    _load(_save(_moe(), tmp_path / "moe"))
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        tie_word_embeddings = True,
    )
    path = _save(transformers.LlamaForCausalLM(config), tmp_path / "tied")
    assert "lm_head.weight" not in load_file(os.path.join(path, "model.safetensors"))
    _load(path, transformers.LlamaForCausalLM)
    assert "Unsloth: Warning:" not in capsys.readouterr().out


@pytest.mark.skipif(not FIVE, reason = "the transformers 4 check stays as it is")
def test_a_check_that_was_never_stopped_ends_with_the_load_that_started_it(tmp_path, capsys):
    path = _save(_moe(), tmp_path, "experts")

    def load_that_fails():
        checks = [RaiseUninitialized()]
        raise OSError(f"the download broke after {len(checks)} check started")

    with pytest.raises(OSError) as error:
        load_that_fails()
    # The traceback, which a notebook keeps, still holds the check: a later load of plain transformers is not its business.
    assert error.value.__traceback__ is not None
    transformers.Qwen3MoeForCausalLM.from_pretrained(path)
    assert "Unsloth:" not in capsys.readouterr().out
    # The next load through Unsloth is checked as usual, and leaves nothing behind.
    with pytest.raises(RuntimeError, match = "experts"):
        _load(path)
    transformers.Qwen3MoeForCausalLM.from_pretrained(path)
    assert not mw._active.checks


@pytest.mark.skipif(not FIVE, reason = "the transformers 4 check stays as it is")
def test_a_load_inside_a_load_keeps_the_outer_check(tmp_path):
    whole, part = _save(_moe(), tmp_path / "whole"), _save(_moe(), tmp_path / "part", "experts")

    def outer():
        guard = RaiseUninitialized()
        try:
            _load(whole)
            transformers.Qwen3MoeForCausalLM.from_pretrained(part)
        finally:
            guard.remove()

    with pytest.raises(RuntimeError, match = "experts"):
        outer()


def test_a_new_task_head_neither_stops_nor_warns(tmp_path, capsys):
    _load(_save(_moe(), tmp_path), transformers.Qwen3MoeForSequenceClassification, num_labels = 3)
    assert "Unsloth: Warning:" not in capsys.readouterr().out


@pytest.mark.skipif(not FIVE, reason = "the transformers 4 check reads its own message")
def test_a_vision_part_left_out_as_a_whole_loads_with_a_note_on_images(tmp_path, capsys):
    path = _save(_gemma3(), tmp_path / "text", "vision_tower")
    state = load_file(os.path.join(path, "model.safetensors"))
    state = {k: v for k, v in state.items() if "multi_modal" not in k}
    save_file(state, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})
    _load(path, transformers.Gemma3ForConditionalGeneration)
    out = capsys.readouterr().out
    assert out.count("Unsloth: Warning:") == 1
    assert "has no vision weights" in out and "Text works" in out


def test_the_message_names_a_repo_that_works(monkeypatch):
    import huggingface_hub

    asked = []

    def model_info(self, name, **kwargs):
        asked.append(name)
        if not name.endswith("-BF16"):
            raise OSError("no such repo")

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", model_info)
    assert mw._repo_that_works("org/Model-30B-NVFP4") == "org/Model-30B-BF16"
    assert mw._repo_that_works("org/Model-30B-FP8-Dynamic") == "org/Model-30B-BF16"
    assert asked == ["org/Model-30B", "org/Model-30B-BF16"] * 2
    assert mw._repo_that_works("org/Model-30B") is None
    assert mw._repo_that_works("/data/model-NVFP4") is None


def test_a_broken_gpt_oss_export_is_to_be_made_again():
    lost = ["model.layers.0.mlp.experts.gate_up_proj"]
    gpt_oss = type("GptOssForCausalLM", (), {})()
    assert "export the trained model again" in mw._message(gpt_oss, "out", lost, True, True)
    assert "again" not in mw._message(gpt_oss, "out", ["model.norm.weight"], True, True)
    assert "again" not in mw._message(object(), "out", lost, True, True)


@pytest.mark.skipif(not FIVE, reason = "the transformers 4 check stays as it is")
def test_a_tower_under_other_names_is_reported(tmp_path, capsys):
    kind = transformers.Gemma3ForConditionalGeneration
    _load(_save(_gemma3(), tmp_path / "whole"), kind)
    assert "Unsloth:" not in capsys.readouterr().out

    path = _save(_gemma3(), tmp_path / "renamed")
    file = os.path.join(path, "model.safetensors")
    state = {k.replace("vision_tower", "my_vision_part"): v for k, v in load_file(file).items()}
    save_file(state, file, metadata = {"format": "pt"})
    _load(path, kind)
    out = capsys.readouterr().out
    assert out.count("vision weights under names this model does not use") == 1
    assert "my_vision_part" in out


@pytest.mark.skipif(not FIVE, reason = "the transformers 4 check stays as it is")
def test_a_missing_projector_does_not_deny_the_vision_weights(tmp_path, capsys):
    path = _save(_gemma3(), tmp_path / "part", "multi_modal_projector")
    _load(path, transformers.Gemma3ForConditionalGeneration)
    out = capsys.readouterr().out
    assert out.count("Unsloth: Warning:") == 1
    assert "has no weights for `model.multi_modal_projector`" in out


@pytest.mark.parametrize("kind", ["LoraConfig", "LoHaConfig", "OFTConfig"])
@pytest.mark.parametrize("rename", [None, ("layers.0.", "blocks.0."), ("layers.", "blocks.")])
def test_an_adapter_that_fits_nothing_stops(tmp_path, rename, kind):
    peft = pytest.importorskip("peft")
    rank = dict(r = 0, oft_block_size = 16) if kind == "OFTConfig" else dict(r = 2)
    config = getattr(peft, kind)(target_modules = ["q_proj", "v_proj"], task_type = "CAUSAL_LM", **rank)
    peft.get_peft_model(_moe(), config).save_pretrained(tmp_path)
    if rename is not None:
        file = os.path.join(tmp_path, "adapter_model.safetensors")
        save_file({k.replace(*rename): v for k, v in load_file(file).items()}, file)
    original = peft.PeftModel.load_adapter
    if rename == ("layers.", "blocks."):
        with pytest.raises(RuntimeError, match = r"None of the \d+ tensors.*no adapter.*blocks"):
            with mw.adapter_must_fit("me/lora"):
                peft.PeftModel.from_pretrained(_moe(), str(tmp_path), torch_device = "cpu")
    else:  # A part that fits is not a reason to stop.
        with mw.adapter_must_fit("me/lora"):
            peft.PeftModel.from_pretrained(_moe(), str(tmp_path), torch_device = "cpu")
    assert peft.PeftModel.load_adapter is original


def test_two_loads_at_once_leave_no_adapter_check_behind(monkeypatch):
    import threading
    import types

    peft = pytest.importorskip("peft")
    stub = lambda self: None
    monkeypatch.setattr(peft.PeftModel, "load_adapter", stub)
    checked = []
    monkeypatch.setattr(mw, "_stop_if_unused", lambda model, result, name: checked.append(name))
    entered, first_is_done = threading.Event(), threading.Event()

    def second():
        with mw.adapter_must_fit("second"):
            entered.set()
            first_is_done.wait(30)
            peft.PeftModel.load_adapter(types.SimpleNamespace())

    thread = threading.Thread(target = second)
    with mw.adapter_must_fit("first"):
        thread.start()
        assert entered.wait(30)
        peft.PeftModel.load_adapter(types.SimpleNamespace())
    peft.PeftModel.load_adapter(types.SimpleNamespace())
    first_is_done.set()
    thread.join(30)
    assert checked == ["first", "second"]
    assert peft.PeftModel.load_adapter is stub


@pytest.mark.parametrize("load_in_4bit", [False, True])
def test_an_mlx_checkpoint_says_what_to_load(load_in_4bit, monkeypatch):
    import types

    import huggingface_hub
    from unsloth.models.loader_utils import check_and_disable_bitsandbytes_loading

    card = types.SimpleNamespace(card_data = types.SimpleNamespace(base_model = ["me/original"]))
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", lambda *args, **kwargs: card)
    config = transformers.LlamaConfig()
    config.quantization_config = {"group_size": 64, "bits": 4, "mode": "affine"}
    with pytest.raises(ValueError, match = 'quantized for MLX.*Load "me/original" instead'):
        check_and_disable_bitsandbytes_loading(
            config, load_in_4bit, False, model_name = "me/mlx-4bit"
        )


def test_the_name_of_the_fp8_source_record_is_the_one_that_is_written():
    from unsloth._fp8_adapter import FP8_SOURCE_FILE
    assert mw._FP8_SOURCE_FILE == FP8_SOURCE_FILE
