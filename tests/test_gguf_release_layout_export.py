# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from unsloth.models import gguf_packed as gp


def _saved(folder):
    from safetensors.torch import load_file

    tensors = {}
    for file in folder.glob("*.safetensors"):
        tensors.update(load_file(str(file)))
    return tensors


def _tiny(model_type):
    from transformers import AutoConfig, AutoModelForCausalLM

    if model_type == "glm5_next_text":
        glm = pytest.importorskip("tests.test_gguf_packed_glm5_next")
        glm._skip_unless_supported()
        from unsloth.models.gguf_packed_archs import glm5_next_causal_lm

        return glm5_next_causal_lm()(glm._config())
    if model_type == "lfm2_moe":
        lfm = pytest.importorskip("tests.test_gguf_packed_lfm2moe")
        lfm._skip_unless_supported()
        return AutoModelForCausalLM.from_config(lfm._config())
    config = AutoConfig.for_model(
        model_type,
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        moe_intermediate_size = 48,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        num_experts_per_tok = 2,
        tie_word_embeddings = False,
        **{"num_local_experts" if model_type == "minimax_m2" else "num_experts": 3},
    )
    return AutoModelForCausalLM.from_config(config)


@pytest.mark.parametrize(
    "model_type", ["qwen2_moe", "qwen3_moe", "glm5_next_text", "lfm2_moe", "minimax_m2"]
)
def test_dense_base_has_the_tensors_transformers_releases(tmp_path, model_type):
    pytest.importorskip("transformers.conversion_mapping")
    if model_type == "minimax_m2":
        pytest.importorskip("transformers.models.minimax_m2")  # not in transformers 4
    torch.manual_seed(0)
    model = _tiny(model_type).to(torch.bfloat16)
    model.save_pretrained(tmp_path / "release")
    gp.write_gguf_dense_base(model, str(tmp_path / "base"), dtype = torch.bfloat16)
    want, got = _saved(tmp_path / "release"), _saved(tmp_path / "base")
    assert any(".experts.2." in name for name in want)
    assert got.keys() == want.keys()
    for name, value in want.items():
        assert torch.equal(got[name], value), name


@pytest.mark.parametrize("stack", ["gate_up_proj", "down_proj"])
def test_split_experts_share_the_stack(stack):
    value = torch.randn(4, 6, 5)
    pieces = gp._release_tensors(f"model.layers.0.mlp.experts.{stack}", value, "qwen3_moe")
    assert len(pieces) == (8 if stack == "gate_up_proj" else 4)
    base = value.untyped_storage().data_ptr()
    assert all(p.untyped_storage().data_ptr() == base and p.is_contiguous() for _, p in pieces)


@pytest.mark.parametrize("model_type", ["qwen3_5_moe_text", "qwen4_exp_text", "gpt_oss", None])
def test_models_released_with_stacked_experts_are_written_as_held(model_type):
    value = torch.randn(4, 6, 5)
    name = "model.layers.0.mlp.experts.gate_up_proj"
    pieces = gp._release_tensors(name, value, model_type)
    assert len(pieces) == 1 and pieces[0][0] == name and pieces[0][1] is value


def test_lfm2_moe_lora_merge_reloads(tmp_path, monkeypatch):
    peft = pytest.importorskip("peft")
    lfm = pytest.importorskip("tests.test_gguf_packed_lfm2moe")
    lfm._skip_unless_supported()
    from transformers import AutoModelForCausalLM

    from unsloth.save import unsloth_generic_save

    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "")
    (tmp_path / "src").mkdir()
    config, state, tensors = lfm._build()
    packed = lfm._gguf_load(lfm._write(tmp_path / "src" / "tiny.gguf", config, tensors))
    lora = peft.get_peft_model(
        packed,
        peft.LoraConfig(
            r = 4,
            lora_alpha = 16,
            target_modules = ["q_proj", "v_proj"],
            target_parameters = [
                "feed_forward.experts.gate_up_proj",
                "feed_forward.experts.down_proj",
            ],
        ),
    )
    torch.manual_seed(1)
    with torch.no_grad():
        for name, param in lora.named_parameters():
            if "lora_" in name:
                param.normal_(0, 0.05)
    dense = AutoModelForCausalLM.from_config(config).float()
    dense.load_state_dict(state, strict = False)
    oracle = peft.get_peft_model(dense, lora.peft_config["default"])
    peft.set_peft_model_state_dict(oracle, peft.get_peft_model_state_dict(lora))
    merged = oracle.merge_and_unload().state_dict()

    out = tmp_path / "out"
    unsloth_generic_save(lora, None, str(out), save_method = "merged_16bit", dtype = torch.float32)
    saved = _saved(out)
    # llama.cpp's LFM2-MoE converter collects these 3 weights of every expert.
    for expert in range(config.num_experts):
        for leaf in ("w1", "w2", "w3"):
            assert f"model.layers.1.feed_forward.experts.{expert}.{leaf}.weight" in saved
    assert not any(name.endswith(("gate_up_proj", ".down_proj")) for name in saved)
    reloaded, info = AutoModelForCausalLM.from_pretrained(
        out, dtype = torch.float32, output_loading_info = True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    got = reloaded.state_dict()
    for name, want in merged.items():
        torch.testing.assert_close(got[name], want, rtol = 1e-5, atol = 1e-5, msg = name)
    stack = "model.layers.1.feed_forward.experts.gate_up_proj"
    assert (merged[stack] - state[stack]).abs().max() > 1e-2


def test_the_converter_reads_glm5_next_under_its_released_name(tmp_path):
    from unsloth.save import _gguf_converter_text_only_config

    glm = pytest.importorskip("tests.test_gguf_packed_glm5_next")
    glm._skip_unless_supported()
    config = {**glm._config().to_dict(), "architectures": ["Glm5NextForCausalLM"]}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding = "utf-8")
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match = "converter"):
        with _gguf_converter_text_only_config(tmp_path):
            seen = json.loads(path.read_text(encoding = "utf-8"))
            assert seen["architectures"] == ["Glm5NextForConditionalGeneration"]
            assert seen["linear_attn_config"]["num_heads"] == config["linear_num_heads"]
            raise RuntimeError("converter")
    assert path.read_bytes() == before
    with _gguf_converter_text_only_config(tmp_path):
        path.unlink()
    assert not path.exists()
    path.write_text('{"model_type": "llama"}', encoding = "utf-8")
    with _gguf_converter_text_only_config(tmp_path):
        assert path.read_text(encoding = "utf-8") == '{"model_type": "llama"}'


def test_dense_moe_load_without_an_adapter_saves_the_release(tmp_path, monkeypatch):
    pytest.importorskip("gguf")
    qwen = pytest.importorskip("tests.test_gguf_packed_qwen3moe")
    qwen._skip_unless_supported()
    from transformers import AutoModelForCausalLM

    from unsloth.save import unsloth_generic_save

    # transformers' reader ignores the GGUF's expert width: use its Qwen3MoeConfig default.
    monkeypatch.setitem(qwen._C, "expert_ffn", 768)
    (tmp_path / "src").mkdir()
    qwen._write_gguf(qwen._hf_model(), tmp_path / "src" / "tiny.gguf")
    model = AutoModelForCausalLM.from_pretrained(
        tmp_path / "src", gguf_file = "tiny.gguf", dtype = torch.bfloat16
    )
    gp._remember_gguf_load(model, "tiny.gguf")
    assert gp.is_gguf_dense_load(model)
    held = {name: value.clone() for name, value in model.state_dict().items()}
    before = model._weight_conversions
    out = tmp_path / "out"
    unsloth_generic_save(model, None, str(out), save_method = "merged_16bit")
    assert model._weight_conversions == before and "quantization_config" in vars(model.config)
    saved = _saved(out)
    prefix = "model.layers.0.mlp.experts"
    stack = held[f"{prefix}.gate_up_proj"]
    for expert, want in enumerate(stack):
        gate, up = want.chunk(2)
        assert torch.equal(saved[f"{prefix}.{expert}.gate_proj.weight"], gate)
        assert torch.equal(saved[f"{prefix}.{expert}.up_proj.weight"], up)
    assert f"{prefix}.gate_up_proj" not in saved
    assert "quantization_config" not in json.loads((out / "config.json").read_text())


_RELOAD = """
import sys, torch
from unsloth import FastLanguageModel
model, _ = FastLanguageModel.from_pretrained(
    sys.argv[1], load_in_4bit = False, dtype = torch.float32, max_seq_length = 64
)
torch.save(model.eval()(torch.arange(3, 19)[None]).logits.detach(), sys.argv[2])
"""


def test_merged_glm5_next_and_its_adapter_reload_in_a_new_session(tmp_path):
    peft = pytest.importorskip("peft")
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    torch.manual_seed(0)
    model = _tiny("glm5_next_text").float().eval()
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    gp.write_gguf_dense_base(model, str(base), dtype = torch.float32)
    vocab = {f"t{i}": i for i in range(model.config.vocab_size)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(models.WordLevel(vocab, "t0")),
        pad_token = "t1",
        eos_token = "t2",
        unk_token = "t0",
    )
    ids = torch.arange(3, 19)[None]
    with torch.no_grad():
        want = {base: model(ids).logits}
        lora = peft.get_peft_model(model, peft.LoraConfig(r = 4, target_modules = ["q_proj"]))
        for name, param in lora.named_parameters():
            if "lora_B" in name:
                param.normal_(0, 0.05)
        want[adapter] = lora(ids).logits
    lora.peft_config["default"].base_model_name_or_path = str(base)
    lora.save_pretrained(adapter)
    repo = str(Path(__file__).resolve().parents[1])
    masks = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "UNSLOTH_DISABLE_CPU_FALLBACK")
    env = {
        **{k: v for k, v in os.environ.items() if k not in masks},
        "CUDA_VISIBLE_DEVICES": "",
        "UNSLOTH_FORCE_CPU": "1",
        "PYTHONPATH": os.pathsep.join([repo, os.environ.get("PYTHONPATH", "")]),
    }
    for folder, logits in want.items():
        tokenizer.save_pretrained(folder)
        out = tmp_path / "logits.pt"
        # A new process: building the model above registered its class in this one.
        run = subprocess.run(
            [sys.executable, "-c", _RELOAD, str(folder), str(out)],
            env = env,
            capture_output = True,
            text = True,
        )
        assert run.returncode == 0, run.stderr[-3000:]
        torch.testing.assert_close(torch.load(out), logits, rtol = 1e-4, atol = 1e-4)
