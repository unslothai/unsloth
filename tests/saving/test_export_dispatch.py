# SPDX-License-Identifier: AGPL-3.0-only
"""With save helpers stubbed, each save_method must reach its export path with the right arguments."""

from __future__ import annotations

import inspect
import json
import os
import shutil
import sys

import pytest

import unsloth.save as save_mod


class _FakeModel:
    """Minimal model stand-in; routing reads nothing meaningful off it before dispatch."""

    config = type(
        "cfg", (), {"_name_or_path": "fake/model", "architectures": ["LlamaForCausalLM"]}
    )()


class _FakeTokenizer:
    chat_template = None

    def __init__(self):
        self.saved_to = []

    def save_pretrained(self, path):
        self.saved_to.append(path)


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size = 32,
            hidden_size = 16,
            intermediate_size = 16,
            num_hidden_layers = 1,
            num_attention_heads = 2,
        )
    )


def test_merged_fp8_routes_to_compressed(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(save_mod, "_unsloth_save_compressed_tensors", lambda **kw: seen.update(kw))
    monkeypatch.setattr(save_mod, "unsloth_generic_save", lambda **kw: seen.update(generic = True))
    save_mod.unsloth_generic_save_pretrained_merged(
        _FakeModel(),
        str(tmp_path),
        tokenizer = object(),
        save_method = "fp8",
    )
    assert seen.get("scheme") == "FP8_DYNAMIC"
    assert seen.get("suffix") == "fp8"
    assert seen.get("needs_calibration") is False
    assert "generic" not in seen, "compressed save_method must not fall through to the plain merge"


def test_merged_nvfp4_marks_calibration(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(save_mod, "_unsloth_save_compressed_tensors", lambda **kw: seen.update(kw))
    monkeypatch.setattr(save_mod, "unsloth_generic_save", lambda **kw: None)
    save_mod.unsloth_generic_save_pretrained_merged(
        _FakeModel(),
        str(tmp_path),
        tokenizer = object(),
        save_method = "nvfp4",
    )
    assert seen.get("scheme") == "NVFP4"
    assert seen.get("needs_calibration") is True


def test_merged_16bit_does_not_route_compressed(monkeypatch, tmp_path):
    calls = {"compressed": 0, "generic": 0}
    monkeypatch.setattr(
        save_mod,
        "_unsloth_save_compressed_tensors",
        lambda **kw: calls.__setitem__("compressed", calls["compressed"] + 1),
    )
    monkeypatch.setattr(
        save_mod,
        "unsloth_generic_save",
        lambda **kw: calls.__setitem__("generic", calls["generic"] + 1),
    )
    save_mod.unsloth_generic_save_pretrained_merged(
        _FakeModel(),
        str(tmp_path),
        tokenizer = object(),
        save_method = "merged_16bit",
    )
    assert calls["compressed"] == 0, "merged_16bit must not hit the compressed export"
    assert calls["generic"] == 1, "merged_16bit must go through the normal merge path"


@pytest.mark.parametrize("unload", ["merge_and_unload", "unload"])
def test_merge_refuses_a_peft_wrapper_whose_adapter_was_unloaded(monkeypatch, tmp_path, unload):
    from peft import LoraConfig, get_peft_model
    from unsloth_zoo import saving_utils

    merges = []
    monkeypatch.setattr(
        saving_utils, "merge_and_overwrite_lora", lambda *_a, **kw: merges.append(kw)
    )
    model = get_peft_model(
        _tiny_llama(), LoraConfig(r = 2, target_modules = ["q_proj"], init_lora_weights = False)
    )

    def save(save_method):
        save_mod.unsloth_generic_save(
            model, None, str(tmp_path / save_method), save_method = save_method
        )

    save("merged_16bit")
    getattr(model, unload)()
    with pytest.raises(RuntimeError, match = "no adapter layers left"):
        save("merged_16bit")
    assert len(merges) == 1
    save("merged_4bit_forced")
    assert [m["save_method"] for m in merges] == ["merged_16bit", "merged_4bit"]


def test_merge_check_ignores_prompt_learning():
    from peft import PromptTuningConfig, get_peft_model
    model = get_peft_model(
        _tiny_llama(), PromptTuningConfig(task_type = "CAUSAL_LM", num_virtual_tokens = 4)
    )
    save_mod._assert_merge_has_adapter_layers(model)


def test_gguf_lora_passes_valid_outtype(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(
        save_mod,
        "_unsloth_save_lora_gguf",
        lambda *_a, **kw: seen.update(kw),
    )
    save_mod.unsloth_save_pretrained_gguf(
        _FakeModel(),
        str(tmp_path),
        tokenizer = object(),
        save_method = "lora",
        quantization_method = "q8_0",
    )
    assert seen.get("outtype") == "q8_0"


def test_gguf_lora_invalid_outtype_falls_back_to_f16(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(
        save_mod,
        "_unsloth_save_lora_gguf",
        lambda *_a, **kw: seen.update(kw),
    )
    save_mod.unsloth_save_pretrained_gguf(
        _FakeModel(),
        str(tmp_path),
        tokenizer = object(),
        save_method = "lora",
        quantization_method = "q4_k_m",
    )
    assert (
        seen.get("outtype") == "f16"
    ), "a GGUF model quant (q4_k_m) is not a valid LoRA outtype -> f16"


@pytest.mark.parametrize("token", [False, "caller-token", None])
def test_gguf_lora_forwards_the_caller_token(monkeypatch, tmp_path, token):
    """Dropping it here sends _unsloth_save_lora_gguf to get_token(), i.e. the host credential."""
    seen = {}
    monkeypatch.setattr(
        save_mod,
        "_unsloth_save_lora_gguf",
        lambda *_a, **kw: seen.update(kw),
    )
    save_mod.unsloth_save_pretrained_gguf(
        _FakeModel(),
        str(tmp_path),
        tokenizer = object(),
        save_method = "lora",
        quantization_method = "q8_0",
        token = token,
    )
    assert seen["token"] is token


def test_gguf_lora_push_to_hub_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        save_mod.unsloth_save_pretrained_gguf(
            _FakeModel(),
            "repo/id",
            tokenizer = object(),
            save_method = "lora",
            push_to_hub = True,
        )


@pytest.mark.parametrize("trailing_separator", [False, True])
def test_non_peft_gguf_uses_checkpoint_as_input_not_output(
    monkeypatch, tmp_path, trailing_separator
):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    requested = tmp_path / "export" / "model"
    requested.parent.mkdir()
    model = _FakeModel()
    model.config = type(
        "cfg",
        (),
        {
            "_name_or_path": str(checkpoint),
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
        },
    )()
    tokenizer = _FakeTokenizer()
    seen = {}

    monkeypatch.setattr(save_mod, "_is_vlm", lambda _model: False)
    monkeypatch.setattr(save_mod, "_is_gpt_oss", lambda _model: False)
    monkeypatch.setattr(save_mod, "fix_tokenizer_bos_token", lambda _tokenizer: (False, None))
    monkeypatch.setattr(save_mod, "_resolve_imatrix_file", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(save_mod, "dtype_from_config", lambda _config: save_mod.torch.float16)
    monkeypatch.setattr(save_mod, "create_ollama_modelfile", lambda *_args, **_kwargs: None)

    def _save_to_gguf(**kwargs):
        seen.update(kwargs)
        output = tmp_path / "export" / "model_gguf" / "model.Q8_0.gguf"
        output.parent.mkdir(exist_ok = True)
        output.write_bytes(b"GGUF")
        return [str(output)], True, False

    monkeypatch.setattr(save_mod, "save_to_gguf", _save_to_gguf)

    requested_arg = f"{requested}{os.sep}" if trailing_separator else str(requested)
    result = save_mod.unsloth_save_pretrained_gguf(
        model,
        requested_arg,
        tokenizer = tokenizer,
        quantization_method = "q8_0",
    )

    staged = seen["model_directory"]
    assert os.path.dirname(os.path.dirname(staged)) == f"{requested}_gguf"
    assert seen["gguf_directory"] == f"{requested}_gguf"
    assert result["gguf_directory"] == f"{requested}_gguf"
    assert tokenizer.saved_to == [staged]
    assert not os.path.exists(staged)


class GemmaFixedRotaryEmbedding:
    """Named as unsloth's Gemma rotary: `scaling_factor` is set only when it applied linear RoPE."""


@pytest.mark.parametrize("scaling_factor", [2.0, None], ids = ["scaled", "native"])
def test_reused_gemma_checkpoint_hands_the_live_rope_to_the_converter(
    monkeypatch, tmp_path, scaling_factor
):
    """A reused folder's config.json lacks the live rotary's scaling."""
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    base_config = '{"model_type": "gemma", "max_position_embeddings": 8192, "rope_scaling": null}'
    (checkpoint / "config.json").write_text(base_config)
    (checkpoint / "model.safetensors").write_bytes(b"WEIGHTS")
    model = _FakeModel()
    model.config = type(
        "cfg",
        (),
        {
            "_name_or_path": str(checkpoint),
            "architectures": ["GemmaForCausalLM"],
            "model_type": "gemma",
            "rope_scaling": {"type": "linear", "factor": 2.0},
            "max_position_embeddings": 16384,
        },
    )()
    rotary = GemmaFixedRotaryEmbedding()
    if scaling_factor is not None:
        rotary.scaling_factor = scaling_factor
    model.modules = lambda: iter([model, rotary])
    seen = {}

    monkeypatch.setattr(save_mod, "_is_vlm", lambda _model: False)
    monkeypatch.setattr(save_mod, "_is_gpt_oss", lambda _model: False)
    monkeypatch.setattr(save_mod, "fix_tokenizer_bos_token", lambda _tokenizer: (False, None))
    monkeypatch.setattr(save_mod, "_resolve_imatrix_file", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(save_mod, "dtype_from_config", lambda _config: save_mod.torch.float16)
    monkeypatch.setattr(save_mod, "create_ollama_modelfile", lambda *_args, **_kwargs: None)

    def _save_to_gguf(**kwargs):
        seen.update(kwargs)
        seen["staged_config"] = open(os.path.join(kwargs["model_directory"], "config.json")).read()
        output = tmp_path / "export" / "model_gguf" / "model.Q8_0.gguf"
        output.parent.mkdir(exist_ok = True)
        output.write_bytes(b"GGUF")
        return [str(output)], True, False

    monkeypatch.setattr(save_mod, "save_to_gguf", _save_to_gguf)
    (tmp_path / "export").mkdir()
    save_mod.unsloth_save_pretrained_gguf(
        model,
        str(tmp_path / "export" / "model"),
        tokenizer = _FakeTokenizer(),
        quantization_method = "q8_0",
    )

    assert seen["staged_config"] == base_config
    assert seen["gemma_linear_rope"] == (scaling_factor or 1.0)


@pytest.mark.parametrize("unload", ["merge_and_unload", "merge_adapter_then_unload"])
def test_gguf_converts_a_merged_model_not_its_source_checkpoint(monkeypatch, tmp_path, unload):
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from transformers import LlamaConfig, LlamaForCausalLM

    def q_proj(folder):
        return load_file(os.path.join(folder, "model.safetensors"))[
            "model.layers.0.self_attn.q_proj.weight"
        ]

    checkpoint = str(tmp_path / "checkpoint")
    config = LlamaConfig(
        vocab_size = 32,
        hidden_size = 16,
        intermediate_size = 16,
        num_hidden_layers = 1,
        num_attention_heads = 2,
    )
    LlamaForCausalLM(config).save_pretrained(checkpoint)
    base = LlamaForCausalLM.from_pretrained(checkpoint)
    base._unsloth_full_finetuning = False
    assert save_mod._gguf_reuses_loaded_checkpoint(base)

    peft_model = get_peft_model(
        base, LoraConfig(r = 2, target_modules = ["q_proj"], init_lora_weights = False)
    )
    if unload == "merge_and_unload":
        merged = peft_model.merge_and_unload()
    else:
        peft_model.merge_adapter()
        merged = peft_model.unload()
    trained = merged.state_dict()["model.layers.0.self_attn.q_proj.weight"].clone()
    assert not save_mod.torch.equal(trained, q_proj(checkpoint))

    monkeypatch.setattr(save_mod, "_is_vlm", lambda _model: False)
    monkeypatch.setattr(save_mod, "_is_gpt_oss", lambda _model: False)
    monkeypatch.setattr(save_mod, "fix_tokenizer_bos_token", lambda _tokenizer: (False, None))
    monkeypatch.setattr(save_mod, "_resolve_imatrix_file", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(save_mod, "dtype_from_config", lambda _config: save_mod.torch.float16)
    monkeypatch.setattr(save_mod, "create_ollama_modelfile", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        save_mod,
        "_preflight_gguf_disk",
        lambda **kwargs: (kwargs["save_directory"], True),
    )
    converted = []

    def _save_to_gguf(**kwargs):
        converted.append(q_proj(kwargs["model_directory"]))
        return [str(tmp_path / "model.F16.gguf")], True, False

    monkeypatch.setattr(save_mod, "save_to_gguf", _save_to_gguf)
    save_mod.unsloth_save_pretrained_gguf(
        merged,
        str(tmp_path / "export"),
        tokenizer = _FakeTokenizer(),
        quantization_method = "f16",
    )

    assert save_mod.torch.equal(converted[0], trained)


@pytest.mark.parametrize(
    "full_finetuning, state_dict",
    [
        (True, None),
        (True, {"lm_head.weight": "consolidated"}),
        (False, {"lm_head.weight": "consolidated"}),
    ],
)
def test_gguf_converts_trained_or_supplied_weights_not_source_checkpoint(
    monkeypatch, tmp_path, full_finetuning, state_dict
):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    requested = tmp_path / "export" / "model"
    requested.parent.mkdir()
    model = _FakeModel()
    model.config = type(
        "cfg",
        (),
        {
            "_name_or_path": str(checkpoint),
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
        },
    )()
    model._unsloth_full_finetuning = full_finetuning
    model.saved_to = []
    model.save_pretrained = lambda path, **kwargs: model.saved_to.append(
        (path, kwargs.get("state_dict"))
    )
    tokenizer = _FakeTokenizer()
    seen = {}

    monkeypatch.setattr(save_mod, "_is_vlm", lambda _model: False)
    monkeypatch.setattr(save_mod, "_is_gpt_oss", lambda _model: False)
    monkeypatch.setattr(save_mod, "fix_tokenizer_bos_token", lambda _tokenizer: (False, None))
    monkeypatch.setattr(save_mod, "_resolve_imatrix_file", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(save_mod, "dtype_from_config", lambda _config: save_mod.torch.float16)
    monkeypatch.setattr(save_mod, "create_ollama_modelfile", lambda *_args, **_kwargs: None)
    preflight = []
    monkeypatch.setattr(
        save_mod,
        "_preflight_gguf_disk",
        lambda **kwargs: preflight.append((kwargs["needs_merge"], kwargs["state_dict"]))
        or (kwargs["save_directory"], True),
    )

    def _save_to_gguf(**kwargs):
        seen.update(kwargs)
        output = tmp_path / "export" / "model_gguf" / "model.F16.gguf"
        output.parent.mkdir()
        output.write_bytes(b"GGUF")
        return [str(output)], True, False

    monkeypatch.setattr(save_mod, "save_to_gguf", _save_to_gguf)

    save_mod.unsloth_save_pretrained_gguf(
        model,
        str(requested),
        tokenizer = tokenizer,
        quantization_method = "f16",
        state_dict = state_dict,
    )

    assert seen["model_directory"] == str(requested)
    assert model.saved_to == [(str(requested), state_dict)]
    assert tokenizer.saved_to == [str(requested)]
    assert os.listdir(checkpoint) == []
    assert preflight == [(True, state_dict)]
    assert save_mod._gguf_model_input_directory(model, str(requested), state_dict) == str(requested)


# The rejection above points users here, and this path is only exercised in this test.


def test_push_to_hub_gguf_lora_dispatches(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        save_mod,
        "_unsloth_save_lora_gguf",
        lambda model, tok, sd, **kw: seen.update(kw),
    )
    save_mod.unsloth_push_to_hub_gguf(
        _FakeModel(),
        "repo/id",
        tokenizer = object(),
        save_method = "lora",
        quantization_method = "q8_0",
    )
    assert seen.get("outtype") == "q8_0"
    assert seen.get("push_to_hub") is True


def test_push_to_hub_gguf_lora_skips_non_main_process(monkeypatch):
    calls = []
    monkeypatch.setattr(
        save_mod,
        "_unsloth_save_lora_gguf",
        lambda *a, **kw: calls.append(kw),
    )
    result = save_mod.unsloth_push_to_hub_gguf(
        _FakeModel(),
        "repo/id",
        tokenizer = object(),
        save_method = "lora",
        is_main_process = False,
    )
    assert result is None
    assert calls == []


def test_push_to_hub_gguf_skips_non_main_process_before_merged_conversion(monkeypatch):
    calls = []
    monkeypatch.setattr(
        save_mod,
        "unsloth_save_pretrained_gguf",
        lambda **kw: calls.append(kw),
    )
    result = save_mod.unsloth_push_to_hub_gguf(
        _FakeModel(),
        "repo/id",
        tokenizer = object(),
        is_main_process = False,
    )
    assert result is None
    assert calls == []


def test_push_to_hub_gguf_preserves_positional_max_shard_size():
    bound = inspect.signature(save_mod.unsloth_push_to_hub_gguf).bind(
        _FakeModel(),
        "repo/id",
        object(),
        "q4_k_m",
        None,
        None,
        None,
        None,
        "token",
        "50GB",
    )
    assert bound.arguments["max_shard_size"] == "50GB"
    assert "is_main_process" not in bound.arguments


@pytest.fixture
def torchao_counts_as_installed(monkeypatch):
    from unsloth import import_fixes
    monkeypatch.setattr(import_fixes, "require_torchao", lambda feature: None)


def test_torchao_ptq_routes_to_given_config(monkeypatch, tmp_path, torchao_counts_as_installed):
    seen = {}
    monkeypatch.setattr(
        save_mod, "_unsloth_save_torchao_with_given_config", lambda **kw: seen.update(given = True)
    )
    monkeypatch.setattr(
        save_mod,
        "_unsloth_save_torchao_with_attached_config",
        lambda **kw: seen.update(attached = True),
    )
    save_mod.unsloth_save_pretrained_torchao(
        _FakeModel(),
        str(tmp_path),
        tokenizer = object(),
        torchao_config = object(),
    )
    assert seen.get("given") and not seen.get("attached")


def test_a_config_that_needs_no_change_is_saved_without_loading_torchao(monkeypatch):
    from unsloth.models import _fp8_int4_export

    monkeypatch.setitem(sys.modules, "torchao", None)
    monkeypatch.setitem(sys.modules, "torchao.quantization", None)
    monkeypatch.setattr(_fp8_int4_export, "_preshuffled_is_savable", lambda: False)
    config = object()
    assert _fp8_int4_export.savable_torchao_config(config) is config


def test_torchao_qat_routes_to_attached_config(monkeypatch, tmp_path, torchao_counts_as_installed):
    seen = {}
    monkeypatch.setattr(
        save_mod, "_unsloth_save_torchao_with_given_config", lambda **kw: seen.update(given = True)
    )
    monkeypatch.setattr(
        save_mod,
        "_unsloth_save_torchao_with_attached_config",
        lambda **kw: seen.update(attached = True),
    )
    model = _FakeModel()
    model._torchao_config = object()
    save_mod.unsloth_save_pretrained_torchao(
        model,
        str(tmp_path),
        tokenizer = object(),
        torchao_config = None,
    )
    assert seen.get("attached") and not seen.get("given")


def test_torchao_requires_config_or_qat(tmp_path, torchao_counts_as_installed):
    with pytest.raises(AssertionError):
        save_mod.unsloth_save_pretrained_torchao(
            _FakeModel(),
            str(tmp_path),
            tokenizer = object(),
            torchao_config = None,
        )


def _run_lora_gguf(
    monkeypatch,
    tmp_path,
    token,
    write_gguf = True,
    push_to_hub = False,
):
    """Drive _unsloth_save_lora_gguf to the converter call and return the env it would use."""
    captured = {}

    class _FakePeft:
        config = _FakeModel.config

        def named_modules(self):
            return []

    class _FakePopen:
        def __init__(self, _cmd, **kwargs):
            captured["env"] = kwargs["env"]
            self.stdout = []
            self.returncode = 0
            if write_gguf:
                with open(_cmd[_cmd.index("--outfile") + 1], "wb") as f:
                    f.write(b"GGUF")

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def wait(self):
            return 0

    llama_dir = tmp_path / "llama.cpp"
    llama_dir.mkdir()
    (llama_dir / "convert_lora_to_gguf.py").write_text("", encoding = "utf-8")

    monkeypatch.setattr(save_mod, "PeftModelForCausalLM", _FakePeft)
    monkeypatch.setattr(save_mod, "LLAMA_CPP_DEFAULT_DIR", str(llama_dir))
    monkeypatch.setattr(save_mod, "save_lora_to_custom_dir", lambda *_a: None)
    monkeypatch.setattr(save_mod, "install_llama_cpp", lambda **_kw: None)
    monkeypatch.setattr(save_mod, "_lora_base_model_id", lambda _m: "org/private-base")
    monkeypatch.setattr(save_mod, "_loaded_via_remote_code", lambda _m: False)
    monkeypatch.setattr(save_mod, "get_token", lambda: "host-ambient-token")
    monkeypatch.setattr(save_mod.subprocess, "Popen", _FakePopen)
    monkeypatch.setenv("HF_TOKEN", "host-ambient-token")
    monkeypatch.setenv("HUGGINGFACEHUB_API_TOKEN", "host-legacy-alias")
    monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

    save_mod._unsloth_save_lora_gguf(
        _FakePeft(),
        _FakeTokenizer(),
        str(tmp_path / "out"),
        outtype = "f16",
        token = token,
        push_to_hub = push_to_hub,
    )
    return captured["env"]


@pytest.mark.parametrize("push_to_hub", [False, True])
def test_lora_gguf_converter_rejects_missing_artifact(monkeypatch, tmp_path, push_to_hub):
    monkeypatch.setattr(
        "huggingface_hub.HfApi", lambda **kw: pytest.fail("must not upload a missing GGUF")
    )
    with pytest.raises(RuntimeError, match = "conversion reported success but wrote no .gguf"):
        _run_lora_gguf(
            monkeypatch, tmp_path, token = False, write_gguf = False, push_to_hub = push_to_hub
        )


def test_lora_gguf_converter_is_denied_the_host_token(monkeypatch, tmp_path):
    env = _run_lora_gguf(monkeypatch, tmp_path, token = False)
    for key in save_mod._HF_TOKEN_ENV_KEYS:
        assert key not in env, f"{key} survived into a forced-anonymous converter"
    assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1", "the cached token is still implicit"
    # Scrubbing env still leaves the operator's token FILE readable by get_token().
    assert env["HF_TOKEN_PATH"] == os.devnull


def test_lora_gguf_converter_gets_an_explicit_token(monkeypatch, tmp_path):
    env = _run_lora_gguf(monkeypatch, tmp_path, token = "caller-token")
    assert env["HF_TOKEN"] == "caller-token"
    assert env["HUGGING_FACE_HUB_TOKEN"] == "caller-token"
    assert "HUGGINGFACEHUB_API_TOKEN" not in env
    assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "0"


def test_lora_gguf_converter_keeps_the_ambient_token_when_none(monkeypatch, tmp_path):
    env = _run_lora_gguf(monkeypatch, tmp_path, token = None)
    assert env["HF_TOKEN"] == "host-ambient-token"


def test_lora_gguf_converter_does_not_overrule_the_operator_optout(monkeypatch, tmp_path):
    # get_token() ignores the flag, so only a caller-supplied token may be cleared.
    env = _run_lora_gguf(monkeypatch, tmp_path, token = None)
    assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert env["HUGGINGFACEHUB_API_TOKEN"] == "host-legacy-alias"


@pytest.mark.parametrize(
    "token,expected",
    [
        ("", None),
        ("   ", None),
        ("  hf_caller  ", "hf_caller"),
        (None, None),
        (False, False),
        (True, True),
    ],
)
def test_clean_save_token(token, expected):
    # Blank becomes a literal "Bearer " header, which hub 1.x rejects; False must not collapse to None.
    result = save_mod._clean_save_token(token)
    assert result is expected if expected in (None, False, True) else result == expected


@pytest.mark.parametrize("blank", ["", "   "])
def test_lora_gguf_converter_reads_a_blank_token_as_absent(monkeypatch, tmp_path, blank):
    env = _run_lora_gguf(monkeypatch, tmp_path, token = blank)
    assert env["HF_TOKEN"] == "host-ambient-token"
    assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert env["HUGGINGFACEHUB_API_TOKEN"] == "host-legacy-alias"


def test_lora_gguf_converter_denies_the_oidc_material(monkeypatch, tmp_path):
    # hub >= 1.19 exchanges these inside get_token() ahead of HF_TOKEN, so scrub them too.
    monkeypatch.setenv("HF_OIDC_RESOURCE", "https://huggingface.co")
    monkeypatch.setenv("HF_OIDC_ID_TOKEN", "operator-oidc-assertion")
    env = _run_lora_gguf(monkeypatch, tmp_path, token = False)
    assert "HF_OIDC_RESOURCE" not in env
    assert "HF_OIDC_ID_TOKEN" not in env


def test_lora_gguf_converter_honours_token_true(monkeypatch, tmp_path):
    # True means "use the cached token" and outranks an ambient flag.
    env = _run_lora_gguf(monkeypatch, tmp_path, token = True)
    assert env["HF_TOKEN"] == "host-ambient-token"
    assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "0"


@pytest.mark.parametrize(
    "token,explicit,expected",
    [
        (False, True, {"scrubbed": True, "granted": None, "implicit": "1"}),
        ("caller", True, {"scrubbed": True, "granted": "caller", "implicit": "0"}),
        ("ambient", False, {"scrubbed": False, "granted": "ambient", "implicit": None}),
        (None, False, {"scrubbed": False, "granted": None, "implicit": None}),
    ],
)
def test_apply_token_to_child_env(token, explicit, expected):
    env = {
        "HF_TOKEN": "operator",
        "HUGGINGFACEHUB_API_TOKEN": "operator-legacy",
        "HF_OIDC_RESOURCE": "https://huggingface.co",
        "PATH": "/usr/bin",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    }
    save_mod._apply_token_to_child_env(env, token, explicit = explicit)

    assert env["PATH"] == "/usr/bin", "an unrelated variable was disturbed"
    if expected["scrubbed"]:
        assert "HUGGINGFACEHUB_API_TOKEN" not in env
        assert "HF_OIDC_RESOURCE" not in env
    else:
        assert env["HUGGINGFACEHUB_API_TOKEN"] == "operator-legacy"
        assert env["HF_OIDC_RESOURCE"] == "https://huggingface.co"
    if expected["granted"] is None:
        assert env.get("HF_TOKEN") in (None, "operator")
    else:
        assert env["HF_TOKEN"] == expected["granted"]
        assert env["HUGGING_FACE_HUB_TOKEN"] == expected["granted"]
    # None leaves the inherited flag exactly as the operator set it.
    assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == (expected["implicit"] or "1")


def test_every_converter_child_env_goes_through_the_token_boundary():
    """Each converter child env in save.py must use the token boundary, else a new subprocess leaks."""
    import ast
    import pathlib

    def _is_environ_copy(node):
        # Exactly os.environ.copy(), not os.environ.get(...) next to some other .copy().
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "copy"
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "environ"
            and isinstance(node.func.value.value, ast.Name)
            and node.func.value.value.id == "os"
        )

    tree = ast.parse(pathlib.Path(save_mod.__file__).read_text(encoding = "utf-8"))
    builders, offenders = [], []
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not any(_is_environ_copy(node) for node in ast.walk(func)):
            continue
        builders.append(func.name)
        if "_apply_token_to_child_env" not in ast.dump(func):
            offenders.append(f"{func.name} (line {func.lineno})")

    assert builders, "the AST matcher found no child-env builders at all; it has drifted"
    assert not offenders, (
        "these build a child env without applying the token boundary: " + ", ".join(offenders)
    )


def test_non_peft_gguf_leaves_the_users_checkpoint_as_it_was(monkeypatch, tmp_path):
    """Converter-only tokenizer fixes must not change the user's checkpoint."""
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "tokenizer_config.json").write_text('{"chat_template": "{{ bos_token }}x"}')
    (checkpoint / "model.safetensors").write_bytes(b"WEIGHTS")
    before = {p.name: p.read_bytes() for p in checkpoint.iterdir()}
    model = _FakeModel()
    model.config = type(
        "cfg",
        (),
        {
            "_name_or_path": str(checkpoint),
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
        },
    )()

    class StrippingTokenizer(_FakeTokenizer):
        def save_pretrained(self, path):
            super().save_pretrained(path)
            with open(os.path.join(path, "tokenizer_config.json"), "w") as f:
                f.write('{"chat_template": "x"}')

    converter_saw = {}

    def _save_to_gguf(**kwargs):
        folder = kwargs["model_directory"]
        converter_saw.update(
            {name: open(os.path.join(folder, name), "rb").read() for name in os.listdir(folder)}
        )
        output = tmp_path / "export" / "model_gguf" / "model.Q8_0.gguf"
        output.parent.mkdir(exist_ok = True)
        output.write_bytes(b"GGUF")
        return [str(output)], True, False

    (tmp_path / "export").mkdir()
    monkeypatch.setattr(save_mod, "_is_vlm", lambda _model: False)
    monkeypatch.setattr(save_mod, "_is_gpt_oss", lambda _model: False)
    monkeypatch.setattr(save_mod, "fix_tokenizer_bos_token", lambda _tokenizer: (True, None))
    monkeypatch.setattr(save_mod, "_resolve_imatrix_file", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(save_mod, "dtype_from_config", lambda _config: save_mod.torch.float16)
    monkeypatch.setattr(save_mod, "create_ollama_modelfile", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(save_mod, "save_to_gguf", _save_to_gguf)

    save_mod.unsloth_save_pretrained_gguf(
        model,
        str(tmp_path / "export" / "model"),
        tokenizer = StrippingTokenizer(),
        quantization_method = "q8_0",
    )

    assert converter_saw["tokenizer_config.json"] == b'{"chat_template": "x"}'
    assert converter_saw["model.safetensors"] == b"WEIGHTS"
    assert {p.name: p.read_bytes() for p in checkpoint.iterdir()} == before


@pytest.mark.parametrize("fails_at", ["tokenizer_save", "quantization_method"])
def test_non_peft_gguf_removes_the_staged_copy_when_export_fails_before_converting(
    monkeypatch, tmp_path, fails_at
):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"WEIGHTS")
    model = _FakeModel()
    model.config = type(
        "cfg",
        (),
        {
            "_name_or_path": str(checkpoint),
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
        },
    )()

    class BrokenTokenizer(_FakeTokenizer):
        def save_pretrained(self, path):
            raise OSError("tokenizer save failed")

    monkeypatch.setattr(save_mod, "_is_vlm", lambda _model: False)
    monkeypatch.setattr(save_mod, "_is_gpt_oss", lambda _model: False)
    monkeypatch.setattr(save_mod, "fix_tokenizer_bos_token", lambda _tokenizer: (False, None))
    monkeypatch.setattr(save_mod, "_resolve_imatrix_file", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(save_mod, "dtype_from_config", lambda _config: save_mod.torch.float16)
    monkeypatch.setattr(save_mod, "save_to_gguf", lambda **kw: pytest.fail("converter reached"))

    requested = tmp_path / "export" / "model"
    (tmp_path / "export").mkdir()
    with pytest.raises((OSError, TypeError)):
        save_mod.unsloth_save_pretrained_gguf(
            model,
            str(requested),
            tokenizer = BrokenTokenizer() if fails_at == "tokenizer_save" else _FakeTokenizer(),
            quantization_method = "q8_0" if fails_at == "tokenizer_save" else 8,
        )

    gguf_directory = f"{requested}_gguf"
    leftovers = os.listdir(gguf_directory) if os.path.isdir(gguf_directory) else []
    assert not [name for name in leftovers if name.startswith(".unsloth_gguf_source_")]
    assert os.listdir(checkpoint) == ["model.safetensors"]


def test_staged_checkpoint_links_weights_and_big_files_but_copies_the_tokenizer(
    monkeypatch, tmp_path
):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"WEIGHTS")
    (checkpoint / "tf_model.h5").write_bytes(b"x" * 64)
    (checkpoint / "tokenizer_config.json").write_text("{}")
    (checkpoint / "tokenizer.bin").write_bytes(b"VOCAB")
    monkeypatch.setattr(save_mod, "_GGUF_LINK_MIN_BYTES", 32)

    staged = save_mod._stage_reused_checkpoint(str(checkpoint), str(tmp_path / "out_gguf"))
    try:
        for name in ("model.safetensors", "tf_model.h5"):
            assert os.path.samefile(os.path.join(staged, name), checkpoint / name)
        for name in ("tokenizer_config.json", "tokenizer.bin"):
            assert not os.path.samefile(os.path.join(staged, name), checkpoint / name)
        shutil.copyfile(checkpoint / "tokenizer.bin", os.path.join(staged, "tokenizer.bin"))
        with open(os.path.join(staged, "tokenizer_config.json"), "w") as f:
            f.write("rewritten")
        assert (checkpoint / "tokenizer_config.json").read_text() == "{}"
    finally:
        save_mod._drop_staged_checkpoint(staged)
    assert not os.path.exists(staged)


def test_staged_checkpoint_copies_tokenizer_subfolders_and_resolves_a_relative_source(
    monkeypatch, tmp_path
):
    checkpoint = tmp_path / "checkpoint"
    (checkpoint / "additional_chat_templates").mkdir(parents = True)
    (checkpoint / "additional_chat_templates" / "tool_use.jinja").write_text("{{ bos_token }}")
    (checkpoint / "model.safetensors").write_bytes(b"WEIGHTS")
    monkeypatch.chdir(tmp_path)

    def _cross_device(*_args):
        raise OSError("EXDEV")

    # The symlink fallback, as for a GGUF folder on another filesystem.
    monkeypatch.setattr(save_mod.os, "link", _cross_device)
    staged = save_mod._stage_reused_checkpoint("checkpoint", str(tmp_path / "out_gguf"))
    try:
        assert open(os.path.join(staged, "model.safetensors"), "rb").read() == b"WEIGHTS"
        with open(os.path.join(staged, "additional_chat_templates", "tool_use.jinja"), "w") as f:
            f.write("stripped")
        template = checkpoint / "additional_chat_templates" / "tool_use.jinja"
        assert template.read_text() == "{{ bos_token }}"
    finally:
        save_mod._drop_staged_checkpoint(staged)


@pytest.mark.skipif(os.name == "nt", reason = "symlinked Hub cache layout")
def test_staged_hub_snapshot_links_the_blob_not_its_relative_symlink(tmp_path):
    repo = tmp_path / "hub" / "models--org--m"
    (repo / "blobs").mkdir(parents = True)
    (repo / "blobs" / "abc").write_bytes(b"WEIGHTS")
    snapshot = repo / "snapshots" / "rev"
    snapshot.mkdir(parents = True)
    os.symlink("../../blobs/abc", snapshot / "model.safetensors")

    staged = save_mod._stage_reused_checkpoint(
        str(snapshot), str(tmp_path / "a" / "b" / "out_gguf")
    )
    try:
        assert open(os.path.join(staged, "model.safetensors"), "rb").read() == b"WEIGHTS"
    finally:
        save_mod._drop_staged_checkpoint(staged)


@pytest.mark.parametrize("links", ["hard", "symbolic", "none"])
def test_preflight_prices_a_staged_copy_only_when_nothing_can_link(monkeypatch, tmp_path, links):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"W" * 100)
    (checkpoint / "tokenizer.json").write_text("{}")
    model = _FakeModel()
    model.config = type("cfg", (), {"_name_or_path": str(checkpoint)})()
    monkeypatch.setattr(save_mod, "_gguf_reuses_loaded_checkpoint", lambda *_args: True)

    def _refused(*_args, **_kwargs):
        raise OSError("not supported here")

    if links != "hard":
        monkeypatch.setattr(save_mod.os, "link", _refused)
    if links == "none":
        monkeypatch.setattr(save_mod.os, "symlink", _refused)
    copied = save_mod._staged_checkpoint_copy_bytes(model, str(tmp_path / "out" / "model"))
    assert copied == (100 if links == "none" else 0)
    assert not list(tmp_path.rglob(".unsloth_gguf_link_probe_*"))


def test_a_failed_staging_restores_the_callers_chat_template(monkeypatch, tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"WEIGHTS")
    model = _FakeModel()
    model.config = type(
        "cfg",
        (),
        {
            "_name_or_path": str(checkpoint),
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
        },
    )()
    tokenizer = _FakeTokenizer()
    tokenizer.chat_template = "{{ bos_token }}x"

    def _strip(tok):
        tok.chat_template = "x"
        return True, None

    def _no_room(*_args, **_kwargs):
        raise OSError("cannot create the GGUF folder")

    monkeypatch.setattr(save_mod, "_is_vlm", lambda _model: False)
    monkeypatch.setattr(save_mod, "_is_gpt_oss", lambda _model: False)
    monkeypatch.setattr(save_mod, "fix_tokenizer_bos_token", _strip)
    monkeypatch.setattr(save_mod, "_resolve_imatrix_file", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(save_mod, "_stage_reused_checkpoint", _no_room)
    monkeypatch.setattr(save_mod, "save_to_gguf", lambda **kw: pytest.fail("converter reached"))
    (tmp_path / "export").mkdir()
    with pytest.raises(OSError):
        save_mod.unsloth_save_pretrained_gguf(
            model,
            str(tmp_path / "export" / "model"),
            tokenizer = tokenizer,
            quantization_method = "q8_0",
        )
    assert tokenizer.chat_template == "{{ bos_token }}x"


@pytest.mark.parametrize("override", [True, False])
def test_non_peft_gguf_converts_the_loaded_rope_settings_not_the_files(
    monkeypatch, tmp_path, override
):
    from transformers import LlamaConfig

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    release = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "rope_theta": 500000.0,
        "max_position_embeddings": 8192,
    }
    (checkpoint / "config.json").write_text(json.dumps(release))
    (checkpoint / "model.safetensors").write_bytes(b"WEIGHTS")
    before = {p.name: p.read_bytes() for p in checkpoint.iterdir()}
    config = LlamaConfig.from_dict(dict(release))
    if override:
        config.rope_scaling = {"rope_type": "linear", "factor": 2.0, "rope_theta": 500000.0}
        config.max_position_embeddings = 16384
    config._name_or_path = str(checkpoint)
    model = _FakeModel()
    model.config = config

    converter_saw = {}

    def _save_to_gguf(**kwargs):
        with open(os.path.join(kwargs["model_directory"], "config.json"), "rb") as f:
            converter_saw["config.json"] = f.read()
        output = tmp_path / "export" / "model_gguf" / "model.Q8_0.gguf"
        output.parent.mkdir(exist_ok = True)
        output.write_bytes(b"GGUF")
        return [str(output)], True, False

    (tmp_path / "export").mkdir()
    monkeypatch.setattr(save_mod, "_is_vlm", lambda _model: False)
    monkeypatch.setattr(save_mod, "_is_gpt_oss", lambda _model: False)
    monkeypatch.setattr(save_mod, "fix_tokenizer_bos_token", lambda _tokenizer: (False, None))
    monkeypatch.setattr(save_mod, "_resolve_imatrix_file", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(save_mod, "dtype_from_config", lambda _config: save_mod.torch.float16)
    monkeypatch.setattr(save_mod, "create_ollama_modelfile", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(save_mod, "save_to_gguf", _save_to_gguf)

    save_mod.unsloth_save_pretrained_gguf(
        model,
        str(tmp_path / "export" / "model"),
        tokenizer = _FakeTokenizer(),
        quantization_method = "q8_0",
    )

    seen = json.loads(converter_saw["config.json"])
    if override:
        rope = seen.get("rope_parameters") or seen.get("rope_scaling")
        assert rope["factor"] == 2.0 and rope["rope_type"] == "linear"
        assert seen["max_position_embeddings"] == 16384
    else:
        assert converter_saw["config.json"] == before["config.json"]
    assert {p.name: p.read_bytes() for p in checkpoint.iterdir()} == before
