# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import re

import pytest
import torch


@pytest.fixture
def vision(monkeypatch):
    import unsloth  # noqa: F401
    import unsloth.models.vision as vision

    monkeypatch.setattr(vision, "clean_gpu_cache", lambda *a, **k: None)
    monkeypatch.setattr(
        vision.FastBaseModel, "post_patch_model", staticmethod(lambda model, **kwargs: model)
    )
    if not hasattr(torch.cpu, "empty_cache"):
        monkeypatch.setattr(torch.cpu, "empty_cache", lambda: None, raising = False)
    return vision


def _seq2seq(kind):
    import transformers

    torch.manual_seed(0)
    if kind == "t5":
        config = transformers.T5Config(
            vocab_size = 128, d_model = 64, d_ff = 128, num_layers = 2, num_heads = 4, d_kv = 16
        )
        return transformers.T5ForConditionalGeneration(config), {"q", "k", "v", "o", "wi", "wo"}
    config = transformers.BartConfig(
        vocab_size = 128,
        d_model = 64,
        encoder_layers = 2,
        decoder_layers = 2,
        encoder_attention_heads = 4,
        decoder_attention_heads = 4,
        encoder_ffn_dim = 128,
        decoder_ffn_dim = 128,
    )
    return transformers.BartForConditionalGeneration(config), {
        "q_proj",
        "k_proj",
        "v_proj",
        "out_proj",
        "fc1",
        "fc2",
    }


def _wrapped(model):
    return {
        name.rsplit(".lora_A", 1)[0] for name, _ in model.named_parameters() if ".lora_A." in name
    }


@pytest.mark.parametrize("kind", ["t5", "bart"])
def test_all_linear_wraps_every_seq2seq_linear(vision, kind):
    # all-linear must not set finetune_audio_layers before the seq2seq branch picks leaf names.
    model, leaves = _seq2seq(kind)
    model.max_seq_length = 64
    expected = {
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and name.rsplit(".", 1)[-1] in leaves
    }
    out = vision.FastBaseModel.get_peft_model(
        model, r = 4, target_modules = "all-linear", use_gradient_checkpointing = False
    )
    wrapped = {name.split("base_model.model.", 1)[-1] for name in _wrapped(out)}
    assert wrapped == expected, sorted(expected - wrapped)[:6]


@pytest.mark.parametrize("kind", ["t5", "bart"])
def test_seq2seq_lora_generates_and_reloads(vision, kind, tmp_path):
    from peft import PeftModel

    model, leaves = _seq2seq(kind)
    model.max_seq_length = 64
    ids = torch.randint(4, 128, (1, 6))
    ask = dict(input_ids = ids, max_new_tokens = 4, do_sample = False, decoder_start_token_id = 2)
    out = vision.FastBaseModel.get_peft_model(model, r = 4, use_gradient_checkpointing = False)
    for name, param in out.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param, std = 0.5)
    out.eval()
    tokens = out.generate(**ask)
    out.save_pretrained(tmp_path)
    again = PeftModel.from_pretrained(_seq2seq(kind)[0], tmp_path, torch_device = "cpu").eval()
    assert torch.equal(again.generate(**ask), tokens)


@pytest.mark.parametrize("kind", ["t5", "bart"])
def test_seq2seq_prefix_tuning_reaches_generate(vision, kind):
    import peft
    import transformers
    from packaging.version import Version
    from peft import PrefixTuningConfig, get_peft_model

    config = PrefixTuningConfig(task_type = "SEQ_2_SEQ_LM", num_virtual_tokens = 4, num_layers = 2)
    model = get_peft_model(_seq2seq(kind)[0], config).eval()
    ask = dict(input_ids = torch.randint(4, 128, (1, 6)), max_new_tokens = 2, do_sample = False)
    ask.update(decoder_start_token_id = 2, output_logits = True, return_dict_in_generate = True)
    if Version(peft.__version__) < Version("0.19") and Version(transformers.__version__).major >= 5:
        pytest.skip(
            "PEFT 0.18 ignores a prefix in generate on transformers 5, also without Unsloth"
        )
    plain = model.get_base_model().generate(**ask).logits[0]
    assert not torch.allclose(model.generate(**ask).logits[0], plain)


def _speech(kind):
    import transformers

    torch.manual_seed(0)
    small = dict(
        vocab_size = 128,
        d_model = 64,
        encoder_layers = 2,
        decoder_layers = 2,
        encoder_attention_heads = 4,
        decoder_attention_heads = 4,
        encoder_ffn_dim = 128,
        decoder_ffn_dim = 128,
        pad_token_id = 1,
        bos_token_id = 1,
        eos_token_id = 1,
        decoder_start_token_id = 1,
    )
    if kind == "whisper":
        config = transformers.WhisperConfig(
            num_mel_bins = 16, max_source_positions = 32, max_target_positions = 32, **small
        )
        return transformers.WhisperForConditionalGeneration(config)
    return transformers.Speech2TextForConditionalGeneration(
        transformers.Speech2TextConfig(input_feat_per_channel = 16, conv_channels = 64, **small)
    )


@pytest.mark.parametrize("kind", ["whisper", "speech2text"])
def test_all_linear_reaches_the_feed_forward_layers_of_speech_models(vision, kind):
    model = _speech(kind)
    model.max_seq_length = 64
    head = model.get_output_embeddings()
    linears = {
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and module is not head
    }
    assert sum(name.endswith((".fc1", ".fc2")) for name in linears) == 8
    out = vision.FastBaseModel.get_peft_model(
        model,
        r = 4,
        target_modules = "all-linear",
        task_type = None,
        use_gradient_checkpointing = False,
    )
    assert {name.split("base_model.model.", 1)[-1] for name in _wrapped(out)} == linears
    if kind == "whisper":
        labels = torch.randint(3, 128, (2, 6))
        out(input_features = torch.randn(2, 16, 64), labels = labels).loss.backward()
        grads = [p.grad for n, p in out.named_parameters() if ".fc" in n and ".lora_B." in n]
        assert len(grads) == 8 and all(g is not None and g.abs().sum() > 0 for g in grads)


def _other_speech(kind):
    import transformers

    torch.manual_seed(0)
    if kind == "moonshine":
        return transformers.MoonshineForConditionalGeneration(
            transformers.MoonshineConfig(
                vocab_size = 128,
                hidden_size = 64,
                intermediate_size = 128,
                encoder_num_hidden_layers = 2,
                decoder_num_hidden_layers = 2,
                encoder_num_attention_heads = 4,
                decoder_num_attention_heads = 4,
            )
        )
    ffn = dict(encoder_ffn_dim = 128, decoder_ffn_dim = 128, encoder_layers = 1, decoder_layers = 1)
    if kind == "speecht5":
        return transformers.SpeechT5ForSpeechToText(
            transformers.SpeechT5Config(vocab_size = 128, hidden_size = 96, **ffn)
        )
    return transformers.SeamlessM4Tv2ForSpeechToSpeech(
        transformers.SeamlessM4Tv2Config(
            vocab_size = 128,
            t2u_vocab_size = 128,
            hidden_size = 64,
            speech_encoder_layers = 1,
            speech_encoder_attention_heads = 4,
            speech_encoder_intermediate_size = 128,
            encoder_attention_heads = 4,
            decoder_attention_heads = 4,
            t2u_encoder_layers = 1,
            t2u_decoder_layers = 1,
            t2u_encoder_attention_heads = 4,
            t2u_decoder_attention_heads = 4,
            t2u_encoder_ffn_dim = 128,
            t2u_decoder_ffn_dim = 128,
            **ffn,
        )
    )


@pytest.mark.parametrize("kind", ["moonshine", "speecht5", "seamless_m4t_v2"])
def test_all_linear_keeps_the_layers_of_other_speech_models(vision, kind):
    # PEFT's own expansion would adapt Seamless' inner lm_head and its vocoder.
    model = _other_speech(kind)
    model.max_seq_length = 64
    assert vision._is_speech_forward(model) and model.get_output_embeddings() is not None
    regex = vision.get_peft_regex(model, finetune_audio_layers = True)
    expected = {
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and re.fullmatch(regex, name)
    }
    out = vision.FastBaseModel.get_peft_model(
        model,
        r = 4,
        target_modules = "all-linear",
        task_type = None,
        use_gradient_checkpointing = False,
    )
    assert expected
    assert {name.split("base_model.model.", 1)[-1] for name in _wrapped(out)} == expected


def test_an_explicit_list_still_narrows_whisper(vision):
    model = _speech("whisper")
    model.max_seq_length = 64
    out = vision.FastBaseModel.get_peft_model(
        model,
        r = 4,
        target_modules = ["q_proj", "v_proj"],
        task_type = None,
        use_gradient_checkpointing = False,
    )
    assert {name.rsplit(".", 1)[-1] for name in _wrapped(out)} == {"q_proj", "v_proj"}


@pytest.mark.parametrize(
    "flags, families",
    [
        (dict(finetune_mlp_modules = False), {"attention": True, "mlp": False}),
        (dict(finetune_attention_modules = False), {"attention": False, "mlp": True}),
        (dict(), {"attention": True, "mlp": True}),
    ],
)
def test_all_linear_keeps_family_flags_for_a_remap_without_vision(vision, flags, families):
    # A remap hook with no `vision` parameter gets the caller's families.
    import transformers

    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
    )
    model = transformers.LlamaForCausalLM(config)
    model.max_seq_length = 64
    seen = {}

    def unsloth_lora_target_modules(
        self,
        target_modules,
        attention = True,
        mlp = True,
    ):
        seen.update(attention = attention, mlp = mlp)
        return [
            name
            for name, module in self.named_modules()
            if isinstance(module, torch.nn.Linear)
            and ((attention and ".self_attn." in name) or (mlp and ".mlp." in name))
        ]

    class Remapped(type(model)):
        pass

    Remapped.unsloth_lora_target_modules = unsloth_lora_target_modules
    model.__class__ = Remapped
    out = vision.FastBaseModel.get_peft_model(
        model, r = 4, target_modules = "all-linear", use_gradient_checkpointing = False, **flags
    )
    assert seen == families
    wrapped = _wrapped(out)
    assert any(".self_attn." in name for name in wrapped) == families["attention"]
    assert any(".mlp." in name for name in wrapped) == families["mlp"]


def _vision_model(kind):
    import transformers

    torch.manual_seed(0)
    text = dict(
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
    )
    if kind == "qwen2_5_vl":
        config = transformers.Qwen2_5_VLConfig(
            text_config = {
                **text,
                "rope_scaling": {"rope_type": "default", "mrope_section": [2, 1, 1]},
            },
            vision_config = dict(
                depth = 2,
                hidden_size = 32,
                intermediate_size = 64,
                num_heads = 2,
                out_hidden_size = 32,
                fullatt_block_indexes = [1],
            ),
        )
        return transformers.Qwen2_5_VLForConditionalGeneration(config)
    config = transformers.Gemma3Config(
        text_config = {**text, "head_dim": 8},
        vision_config = dict(
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 2,
            num_attention_heads = 2,
            image_size = 56,
            patch_size = 14,
            vision_use_head = False,
        ),
        mm_tokens_per_image = 4,
    )
    return transformers.Gemma3ForConditionalGeneration(config)


@pytest.mark.parametrize("off", [None, "vision", "language", "attention", "mlp"])
@pytest.mark.parametrize("kind", ["qwen2_5_vl", "gemma3"])
def test_a_saved_image_adapter_holds_only_what_the_switches_left_on(vision, kind, off, tmp_path):
    # Studio sends no target list for image LoRA once one of its four switches is off.
    from safetensors.torch import load_file

    names = {
        "vision": "finetune_vision_layers",
        "language": "finetune_language_layers",
        "attention": "finetune_attention_modules",
        "mlp": "finetune_mlp_modules",
    }
    model = _vision_model(kind)
    model.max_seq_length = 64
    out = vision.FastBaseModel.get_peft_model(
        model,
        r = 4,
        target_modules = None,
        use_gradient_checkpointing = False,
        **{flag: key != off for key, flag in names.items()},
    )
    out.save_pretrained(tmp_path)
    saved = {name for name in load_file(tmp_path / "adapter_model.safetensors") if "lora_" in name}
    found = {
        (
            "vision" if ".visual." in name or ".vision_tower." in name else "language",
            "attention" if "attn." in name else "mlp",
        )
        for name in saved
    }
    layers = [key for key in ("vision", "language") if key != off]
    modules = [key for key in ("attention", "mlp") if key != off]
    assert found == {(layer, module) for layer in layers for module in modules}


def _audio_model(kind):
    import transformers

    torch.manual_seed(0)
    if not hasattr(transformers, f"{kind}ForConditionalGeneration"):
        pytest.skip(f"this Transformers has no {kind}")
    text = dict(
        vocab_size = 128,
        vocab_size_per_layer_input = 128,
        hidden_size = 32,
        hidden_size_per_layer_input = 8,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        layer_types = ["sliding_attention", "full_attention"],
    )
    if kind == "Gemma3n":
        pytest.importorskip("timm")
        config = transformers.Gemma3nConfig(
            text_config = {
                **text,
                "laurel_rank": 4,
                "num_kv_shared_layers": 0,
                "activation_sparsity_pattern": [0.0, 0.0],
                "altup_num_inputs": 2,
            },
            audio_config = dict(hidden_size = 32, conf_num_attention_heads = 2, conf_num_hidden_layers = 2),
        )
    else:
        config = transformers.Gemma4Config(
            text_config = text,
            vision_config = dict(
                hidden_size = 32,
                intermediate_size = 64,
                num_hidden_layers = 2,
                num_attention_heads = 2,
                num_key_value_heads = 2,
                head_dim = 16,
            ),
            audio_config = dict(
                hidden_size = 32,
                num_attention_heads = 2,
                num_hidden_layers = 2,
                output_proj_dims = 32,
            ),
        )
    return getattr(transformers, f"{kind}ForConditionalGeneration")(config)


def _audio_lora_kwargs():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "studio/backend/core/training/audio_lora.py"
    spec = importlib.util.spec_from_file_location("audio_lora", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.audio_lora_kwargs


@pytest.mark.parametrize("kind", ["Gemma3n", "Gemma4"])
def test_a_saved_audio_adapter_loses_only_the_part_that_is_off(vision, kind, tmp_path):
    # Studio's five layer switches on audio data.
    import copy

    from safetensors.torch import load_file

    base = _audio_model(kind)

    def saved(folder, **kwargs):
        model = copy.deepcopy(base)
        model.max_seq_length = 64
        kwargs = kwargs or _audio_lora_kwargs()(model, None, **switches)
        out = vision.FastBaseModel.get_peft_model(
            model, r = 4, use_gradient_checkpointing = False, **kwargs
        )
        out.save_pretrained(tmp_path / folder)
        names = load_file(tmp_path / folder / "adapter_model.safetensors")
        return {name for name in names if "lora_" in name}

    def part(name):
        return "audio" if "audio" in name else "vision" if "vision" in name else "language"

    switches = dict.fromkeys(("vision", "language", "audio", "attention", "mlp"), True)
    everything = saved("all-linear", target_modules = "all-linear")
    assert {part(name) for name in everything} == {"vision", "language", "audio"}
    assert saved("on") == everything
    for off in ("vision", "language", "audio"):
        switches[off] = False
        assert saved(off) == {name for name in everything if part(name) != off}, off
        switches[off] = True
    attention = re.compile(r"\b(?:self_attn|attention|attn)\b")
    switches["mlp"] = False
    left = saved("mlp")
    assert left < everything and all(attention.search(name) for name in left)
    assert {part(name) for name in left} >= {"language", "audio"}
