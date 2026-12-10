# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A bitsandbytes 4-bit checkpoint (an MoE-only NF4 upload such as Qwen4-35B-A3B-unsloth-bnb-4bit) loads in 4-bit
whatever load_in_4bit says, and an fp8 checkpoint chat loads with 4-bit off keeps its fp8 weights, so neither may be
sized as a 16-bit load."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from utils.hardware import hardware
from utils.hardware.vram_estimation import frozen_table_params

QWEN4_TEXT = dict(
    model_type = "qwen4_moe_text",
    hidden_size = 2048,
    num_hidden_layers = 40,
    num_attention_heads = 16,
    num_key_value_heads = 2,
    head_dim = 256,
    vocab_size = 248320,
    num_experts = 256,
    num_experts_per_tok = 8,
    moe_intermediate_size = 512,
    shared_expert_intermediate_size = 512,
    tie_word_embeddings = False,
    ngram_vocab_size_base = 10000000,
    ngram_size = 3,
    heads_per_ngram = 8,
    ple_embed_dim = 2048,
    make_ngram_vocab_size_divisible_by = 512,
    ple_layer_ids = [2],
    hc_count = 4,
)
# The quantization_config of danielhanchen/Qwen4-35B-A3B-unsloth-bnb-4bit: only the routed expert stacks are NF4.
BNB_MOE_ONLY = {
    "quant_method": "bitsandbytes",
    "_load_in_4bit": True,
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_compute_dtype": "bfloat16",
    "llm_int8_skip_modules": [
        "lm_head",
        "embed_tokens",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "shared_expert",
    ],
}
FP8_BLOCK = {"quant_method": "fp8", "weight_block_size": [128, 128]}
BF16_PARAMS = 56_823_261_843
FP8_BYTES = 60_200_000_000
BNB_BYTES = 24_500_000_000
BNB_REPO = "danielhanchen/Qwen4-35B-A3B-unsloth-bnb-4bit"
MAPPED_BNB_REPO = "unsloth/llama-3-8b-bnb-4bit"


def _ns(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in d.items()})
    return d


def _config(quant = None):
    cfg = {"model_type": "qwen4_moe", "text_config": QWEN4_TEXT}
    if quant is not None:
        cfg["quantization_config"] = quant
    return _ns(cfg)


@pytest.fixture
def estimate(monkeypatch):
    state = {
        "config": None,
        "fp8_cards": True,
        "stored": FP8_BYTES,
        "bnb_installed": True,
        "bnb_version": "0.49.2",
        "tables": ({MAPPED_BNB_REPO: "unsloth/llama-3-8b"}, {}, {}),
    }
    monkeypatch.delenv("UNSLOTH_FROZEN_TABLE", raising = False)
    # Studio's backend normally never imports Core, so the estimator probes bitsandbytes itself.
    monkeypatch.delitem(sys.modules, "unsloth.device_type", raising = False)
    real_find_spec = hardware.importlib.util.find_spec
    monkeypatch.setattr(
        hardware.importlib.util,
        "find_spec",
        lambda name, *a: (
            (object() if state["bnb_installed"] else None)
            if name == "bitsandbytes"
            else real_find_spec(name, *a)
        ),
    )
    monkeypatch.setattr(hardware, "IS_ROCM", False)
    monkeypatch.setattr(hardware, "pkg_version", lambda name: state["bnb_version"])
    monkeypatch.setattr(
        hardware, "estimate_fp16_model_size_bytes", lambda *a, **k: (BF16_PARAMS * 2, "safetensors")
    )
    monkeypatch.setattr(
        hardware, "_resolve_model_identifier_for_gpu_estimate", lambda name, **k: name
    )
    monkeypatch.setattr(
        hardware, "_determine_attention_impl_for_gpu_estimate", lambda *a, **k: "sdpa"
    )
    monkeypatch.setattr(hardware, "_get_local_weight_size_bytes", lambda *a, **k: None)
    monkeypatch.setattr(hardware, "_get_hf_safetensors_file_bytes", lambda *a, **k: state["stored"])
    monkeypatch.setattr(hardware, "_fp8_weights_stay_fp8", lambda: state["fp8_cards"])
    monkeypatch.setattr(hardware, "_load_config_for_gpu_estimate", lambda *a, **k: state["config"])
    import utils.models.unsloth_mirror as mirror

    monkeypatch.setattr(mirror, "_mapper_tables", lambda: state["tables"])

    def run(
        config,
        load_in_4bit,
        training_type = "LoRA/QLoRA",
        repo = BNB_REPO,
    ):
        state["config"] = config
        return hardware.estimate_required_model_memory_gb(
            repo,
            training_type = training_type,
            load_in_4bit = load_in_4bit,
            batch_size = 1,
            max_seq_length = 2048,
        )

    run.state = state
    return run


@pytest.mark.parametrize("training_type", ["LoRA/QLoRA", None])
def test_bnb_checkpoint_sizes_as_4bit_with_4bit_off(estimate, training_type):
    estimate.state["stored"] = BNB_BYTES
    config = _config(BNB_MOE_ONLY)
    four_bit, _ = estimate(config, load_in_4bit = True, training_type = training_type)
    sixteen_bit, meta = estimate(config, load_in_4bit = False, training_type = training_type)
    assert sixteen_bit == pytest.approx(four_bit)
    assert meta["prequantized_bnb_4bit"] is True
    dense, _ = estimate(_config(), load_in_4bit = False, training_type = training_type)
    assert sixteen_bit < 0.6 * dense


def test_bnb_chat_estimate_never_drops_below_the_stored_weights(estimate):
    # A checkpoint whose skip list keeps most weights 16-bit: the 4-bit factor alone would size it under its weights.
    # Its frozen n-gram table (16-bit, kept off the GPU) is not counted.
    table_bytes = frozen_table_params(_config()) * 2
    assert table_bytes > 0
    estimate.state["stored"] = table_bytes + 100_000_000_000
    stored_gb = 100_000_000_000 / 1024**3
    for load_in_4bit in (True, False):
        required, meta = estimate(
            _config(BNB_MOE_ONLY), load_in_4bit = load_in_4bit, training_type = None
        )
        assert meta["prequantized_bnb_4bit"] is True
        assert required == pytest.approx(stored_gb * 1.3, abs = 0.01)


@pytest.mark.parametrize("training_type", ["LoRA/QLoRA", None])
def test_mapped_unsloth_bnb_repo_with_4bit_off_keeps_16bit_sizing(estimate, training_type):
    # Core swaps a listed -bnb-4bit repo for its 16-bit original when 4-bit is off.
    sized, meta = estimate(
        _config(BNB_MOE_ONLY), load_in_4bit = False, training_type = training_type, repo = MAPPED_BNB_REPO
    )
    dense, _ = estimate(
        _config(), load_in_4bit = False, training_type = training_type, repo = MAPPED_BNB_REPO
    )
    assert sized == pytest.approx(dense)
    assert "prequantized_bnb_4bit" not in meta


def test_unreadable_mapper_keeps_16bit_sizing(estimate):
    estimate.state["tables"] = None
    sized, meta = estimate(_config(BNB_MOE_ONLY), load_in_4bit = False)
    dense, _ = estimate(_config(), load_in_4bit = False)
    assert sized == pytest.approx(dense)
    assert "prequantized_bnb_4bit" not in meta


def test_core_without_prequantized_support_keeps_16bit_sizing(estimate, monkeypatch):
    device_type = ModuleType("unsloth.device_type")
    device_type.ALLOW_PREQUANTIZED_MODELS = False
    monkeypatch.setitem(sys.modules, "unsloth.device_type", device_type)
    sized, _ = estimate(_config(BNB_MOE_ONLY), load_in_4bit = False)
    dense, _ = estimate(_config(), load_in_4bit = False)
    assert sized == pytest.approx(dense)


def test_bnb_config_nested_under_text_config_keeps_its_skip_list(estimate):
    # Skipping the routed experts leaves most weights 16-bit; the QLoRA sizing must still see that list.
    skip_experts = dict(
        BNB_MOE_ONLY, llm_int8_skip_modules = BNB_MOE_ONLY["llm_int8_skip_modules"] + ["experts"]
    )
    root, _ = estimate(_config(skip_experts), load_in_4bit = False)
    nested_cfg = _config()
    nested_cfg.text_config.quantization_config = _ns(skip_experts)
    nested, meta = estimate(nested_cfg, load_in_4bit = False)
    assert meta["prequantized_bnb_4bit"] is True
    assert nested == pytest.approx(root)


@pytest.mark.parametrize(
    "rocm, installed, version, four_bit",
    [
        (False, False, None, False),
        (True, True, "0.49.1", False),
        (True, True, "0.49.2", True),
        (False, True, "0.45.5", True),
    ],
)
def test_bnb_sizing_follows_the_core_capability_probe_without_core_imported(
    estimate, monkeypatch, rocm, installed, version, four_bit
):
    # Core runs in a spawned worker, so its ALLOW_PREQUANTIZED_MODELS is not in this process.
    monkeypatch.setattr(hardware, "IS_ROCM", rocm)
    estimate.state.update(bnb_installed = installed, bnb_version = version, stored = BNB_BYTES)
    sized, meta = estimate(_config(BNB_MOE_ONLY), load_in_4bit = False)
    dense, _ = estimate(_config(), load_in_4bit = False)
    assert ("prequantized_bnb_4bit" in meta) is four_bit
    assert (sized < 0.6 * dense) is four_bit


def test_fp8_checkpoint_chat_load_with_4bit_off_sizes_the_stored_weights(estimate):
    gb = 1024**3
    required, meta = estimate(_config(FP8_BLOCK), load_in_4bit = False, training_type = None)
    stored = FP8_BYTES / gb
    assert meta["prequantized_weight_gb"] == pytest.approx(stored, abs = 0.01)
    assert required == pytest.approx(stored * 1.3, abs = 0.01)
    dense, _ = estimate(_config(), load_in_4bit = False, training_type = None)
    assert required < 0.6 * dense


def test_fp8_checkpoint_chat_load_keeps_the_old_sizing_where_it_dequantizes_or_converts(estimate):
    dense, _ = estimate(_config(), load_in_4bit = False, training_type = None)
    four_bit, _ = estimate(_config(), load_in_4bit = True, training_type = None)
    # 4-bit on: block fp8 converts to NF4, sized as any 4-bit load.
    converted, meta = estimate(_config(FP8_BLOCK), load_in_4bit = True, training_type = None)
    assert converted == pytest.approx(four_bit)
    assert "prequantized_weight_gb" not in meta
    # Below sm_89 Core dequantizes fp8 to 16 bit.
    estimate.state["fp8_cards"] = False
    dequantized, meta = estimate(_config(FP8_BLOCK), load_in_4bit = False, training_type = None)
    assert dequantized == pytest.approx(dense)
    assert "prequantized_weight_gb" not in meta


def test_unreadable_config_keeps_the_chat_sizing(estimate):
    dense, _ = estimate(_config(), load_in_4bit = False, training_type = None)
    unread, _ = estimate(None, load_in_4bit = False, training_type = None)
    assert unread == pytest.approx(dense)
