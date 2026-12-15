# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LoRA on a block-fp8 or ModelOpt checkpoint keeps the weights as stored, so the training estimate sizes them
from the safetensors bytes (minus the frozen n-gram table kept off the GPU), not as 16-bit weights."""

from types import SimpleNamespace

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
# Hub safetensors bytes of the two Qwen4-35B-A3B checkpoints and the bf16 parameter count of the repo.
FP8_BYTES = 60_200_000_000
NVFP4_BYTES = 46_900_000_000
BF16_PARAMS = 56_823_261_843
GB = 1024**3

FP8_QUANT = {
    "quant_method": "fp8",
    "weight_block_size": [128, 128],
    "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
}
MODELOPT_QUANT = {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16}
MODELOPT_FP8_QUANT = {"quant_method": "modelopt", "quant_algo": "FP8"}
# Core rewrites only a ModelOpt NVFP4 or FP8 build; a MIXED_PRECISION one is not kept packed.
MODELOPT_MIXED_QUANT = {
    "quant_method": "modelopt",
    "quant_algo": "MIXED_PRECISION",
    "quantized_layers": {
        "model.language_model.layers.0.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": {"quant_algo": "FP8"},
    },
}


def _ns(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in d.items()})
    return d


def _config(quant = None, model_type = "qwen4_moe"):
    cfg = {"model_type": model_type, "text_config": QWEN4_TEXT}
    if quant is not None:
        cfg["quantization_config"] = quant
    return _ns(cfg)


@pytest.fixture
def estimate(monkeypatch):
    monkeypatch.delenv("UNSLOTH_FROZEN_TABLE", raising = False)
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
    monkeypatch.setattr(hardware, "_core_loads_other_repo", lambda name, four: state["mapped"])
    state = {"fp8_cards": True, "hub_bytes": None, "hub_calls": 0, "mapped": False}

    def hub_bytes(*a, **k):
        state["hub_calls"] += 1
        return state["hub_bytes"]

    monkeypatch.setattr(hardware, "_get_hf_safetensors_file_bytes", hub_bytes, raising = False)
    monkeypatch.setattr(
        hardware, "_fp8_weights_stay_fp8", lambda: state["fp8_cards"], raising = False
    )

    def run(
        config,
        stored,
        load_in_4bit,
        training_type = "LoRA/QLoRA",
    ):
        state["hub_bytes"] = stored
        monkeypatch.setattr(hardware, "_load_config_for_gpu_estimate", lambda *a, **k: config)
        required, meta = hardware.estimate_required_model_memory_gb(
            "org/Qwen4-35B-A3B-X",
            training_type = training_type,
            load_in_4bit = load_in_4bit,
            batch_size = 1,
            max_seq_length = 2048,
        )
        return required, meta["vram_breakdown"]["model_weights_gb"], meta

    run.state = state
    return run


def test_fp8_lora_sizes_the_stored_fp8_weights(estimate):
    config = _config(FP8_QUANT)
    _, weights_gb, meta = estimate(config, FP8_BYTES, load_in_4bit = False)
    table = frozen_table_params(config)  # stored as fp8: one byte per element
    assert weights_gb == pytest.approx((FP8_BYTES - table) / GB, abs = 0.01)
    assert meta["prequantized_weight_gb"] == pytest.approx(weights_gb, abs = 0.01)
    _, bf16_weights_gb, _ = estimate(_config(), None, load_in_4bit = False)
    assert weights_gb < 0.6 * bf16_weights_gb


def test_modelopt_sizes_the_stored_weights_whatever_the_4bit_toggle(estimate):
    # Core drops load_in_4bit for a ModelOpt checkpoint: it trains LoRA on the packed NVFP4 weights either way.
    config = _config(MODELOPT_QUANT)
    table = frozen_table_params(config)  # width unverified: subtract the fp8 size
    totals = set()
    for load_in_4bit in (False, True):
        required, weights_gb, _ = estimate(config, NVFP4_BYTES, load_in_4bit = load_in_4bit)
        assert weights_gb == pytest.approx((NVFP4_BYTES - table) / GB, abs = 0.01)
        totals.add(round(required, 6))
    assert len(totals) == 1  # same load, same gradient reserve whatever the toggle
    # NVFP4 stays packed on every card (dequantized per use), so no fp8 gate applies.
    estimate.state["fp8_cards"] = False
    _, weights_gb, _ = estimate(config, NVFP4_BYTES, load_in_4bit = False)
    assert weights_gb == pytest.approx((NVFP4_BYTES - table) / GB, abs = 0.01)


def test_modelopt_fp8_keeps_fp8_with_4bit_and_dequantizes_below_sm89(estimate):
    # Core loads it as per-tensor fp8, which the NF4 conversion does not take: 4-bit is dropped.
    config = _config(MODELOPT_FP8_QUANT)
    table = frozen_table_params(config)
    for load_in_4bit in (False, True):
        _, weights_gb, _ = estimate(config, FP8_BYTES, load_in_4bit = load_in_4bit)
        assert weights_gb == pytest.approx((FP8_BYTES - table) / GB, abs = 0.01)
    estimate.state["fp8_cards"] = False
    _, plain, _ = estimate(_config(), None, load_in_4bit = False)
    for load_in_4bit in (False, True):  # dequantized to 16 bit, not NF4
        _, quantized, meta = estimate(config, FP8_BYTES, load_in_4bit = load_in_4bit)
        assert quantized == plain and "prequantized_weight_gb" not in meta


@pytest.mark.parametrize(
    "config",
    [_config(MODELOPT_MIXED_QUANT), _config(MODELOPT_QUANT, model_type = "inkling2")],
    ids = ["mixed_precision", "inkling2"],
)
def test_modelopt_builds_core_does_not_keep_packed_stay_16bit(estimate, config):
    _, quantized, meta = estimate(config, NVFP4_BYTES, load_in_4bit = False)
    _, plain, _ = estimate(_config(), None, load_in_4bit = False)
    assert quantized == plain and "prequantized_weight_gb" not in meta


def test_dequantize_flag_and_nvfp4_kernels_off_stay_16bit(estimate, monkeypatch):
    _, plain, _ = estimate(_config(), None, load_in_4bit = False)
    _, quantized, meta = estimate(
        _config({**FP8_QUANT, "dequantize": True}), FP8_BYTES, load_in_4bit = False
    )
    assert quantized == plain and "prequantized_weight_gb" not in meta
    # Per-tensor fp8 with dequantize: 4-bit is dropped, so it is 16 bit with the toggle on too.
    _, quantized, _ = estimate(
        _config({"quant_method": "fp8", "dequantize": True}), FP8_BYTES, load_in_4bit = True
    )
    assert quantized == plain
    for env in ("UNSLOTH_COMPRESSED_TENSORS_NVFP4_KERNELS", "UNSLOTH_PACKED_EXPERTS"):
        monkeypatch.setenv(env, "0")
        _, quantized, meta = estimate(_config(MODELOPT_QUANT), NVFP4_BYTES, load_in_4bit = False)
        assert quantized == plain and "prequantized_weight_gb" not in meta
        monkeypatch.delenv(env)


def test_fp8_with_4bit_keeps_the_nf4_estimate(estimate):
    # load_in_4bit on a block-fp8 checkpoint converts it to NF4 while loading: the qlora sizing applies.
    _, quantized, meta = estimate(_config(FP8_QUANT), FP8_BYTES, load_in_4bit = True)
    _, plain, _ = estimate(_config(), None, load_in_4bit = True)
    assert quantized == plain and "prequantized_weight_gb" not in meta


def test_fp8_with_4bit_and_nf4_conversion_off_sizes_the_stored_fp8(estimate, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FP8_TO_NF4", "0")
    config = _config(FP8_QUANT)
    _, weights_gb, _ = estimate(config, FP8_BYTES, load_in_4bit = True)
    assert weights_gb == pytest.approx((FP8_BYTES - frozen_table_params(config)) / GB, abs = 0.01)


def test_fp8_repo_core_maps_to_16bit_stays_16bit(estimate):
    estimate.state["mapped"] = True
    _, quantized, meta = estimate(_config(FP8_QUANT), FP8_BYTES, load_in_4bit = False)
    _, plain, _ = estimate(_config(), None, load_in_4bit = False)
    assert quantized == plain and "prequantized_weight_gb" not in meta


def test_fp8_below_sm89_stays_16bit(estimate):
    # Core dequantizes an fp8 checkpoint to 16 bit on cards without fp8 support.
    estimate.state["fp8_cards"] = False
    _, quantized, meta = estimate(_config(FP8_QUANT), FP8_BYTES, load_in_4bit = False)
    _, plain, _ = estimate(_config(), None, load_in_4bit = False)
    assert quantized == plain and "prequantized_weight_gb" not in meta


def test_full_finetuning_and_unquantized_repos_are_unchanged(estimate):
    _, full_q, _ = estimate(_config(MODELOPT_QUANT), NVFP4_BYTES, False, "Full Finetuning")
    _, full_plain, _ = estimate(_config(), None, False, "Full Finetuning")
    assert full_q == full_plain
    estimate.state["hub_calls"] = 0
    _, _, meta = estimate(_config(), None, load_in_4bit = False)
    assert estimate.state["hub_calls"] == 0 and "prequantized_weight_gb" not in meta


def test_unknown_stored_size_falls_back_to_16bit(estimate):
    _, quantized, _ = estimate(_config(MODELOPT_QUANT), None, load_in_4bit = False)
    _, plain, _ = estimate(_config(), None, load_in_4bit = False)
    assert quantized == plain


def test_stored_bytes_below_the_table_fall_back(estimate):
    _, plain, _ = estimate(_config(), None, load_in_4bit = False)
    _, quantized, meta = estimate(_config(FP8_QUANT), 1_000_000, load_in_4bit = False)
    assert quantized == plain and "prequantized_weight_gb" not in meta


def test_table_left_on_the_gpu_is_charged(estimate, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "gpu")
    _, weights_gb, _ = estimate(_config(MODELOPT_QUANT), NVFP4_BYTES, load_in_4bit = False)
    assert weights_gb == pytest.approx(NVFP4_BYTES / GB, abs = 0.01)


def test_table_storage_width():
    assert hardware._frozen_table_stored_bytes_per_param(_config(FP8_QUANT)) == 1
    assert hardware._frozen_table_stored_bytes_per_param(_config(MODELOPT_QUANT)) == 1
    # fp8 checkpoint whose config omits modules_to_convert: the table is still fp8.
    assert hardware._frozen_table_stored_bytes_per_param(_config({"quant_method": "fp8"})) == 1
    ignored = {
        **MODELOPT_QUANT,
        "ignore": ["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"],
    }
    assert hardware._frozen_table_stored_bytes_per_param(_config(ignored)) == 2
    assert hardware._stored_weight_quant_method(_config({"quant_method": "bitsandbytes"})) is None
    assert hardware._stored_weight_quant_method(_config({"quant_method": "fp8"})) == "fp8"
    assert hardware._stored_weight_quant_method(_config(FP8_QUANT)) == "fp8_block"


def test_mapper_lookup_and_hub_bytes_skip_unloaded_archives(monkeypatch):
    from utils.models import unsloth_mirror

    tables = (
        {},
        {"unsloth/x-fp8": "unsloth/X-bnb-4bit"},
        {"unsloth/x-fp8": "unsloth/X", "qwen/y-fp8": "unsloth/Y-FP8"},
    )
    monkeypatch.setattr(unsloth_mirror, "_mapper_tables", lambda: tables)
    assert hardware._core_loads_other_repo("unsloth/X-FP8", False)
    assert hardware._core_loads_other_repo("unsloth/X-FP8", True)
    assert not hardware._core_loads_other_repo("Qwen/Y-FP8", False)  # fp8 mirror: still fp8
    assert not hardware._core_loads_other_repo("unsloth/Z-FP8", False)

    files = {
        "model-00001-of-00002.safetensors": 3,
        "model-00002-of-00002.safetensors": 4,
        "consolidated.safetensors": 7,
        "draft/model.safetensors": 1,
        "README.md": 9,
    }
    import utils.utils as uu
    from utils.models import model_config

    monkeypatch.setattr(uu, "hf_env_offline", lambda: False)

    def hub(sizes):
        info = SimpleNamespace(
            siblings = [SimpleNamespace(rfilename = n, size = b) for n, b in sizes.items()]
        )
        monkeypatch.setattr(model_config, "_hub_model_info", lambda *a, **k: info)
        return hardware._get_hf_safetensors_file_bytes("org/repo")

    assert hub(files) == 7
    assert hub({**files, "model-00002-of-00002.safetensors": None}) is None  # partial metadata


def test_quant_config_variants():
    nested = {**MODELOPT_QUANT, "quantization": {"exclude_modules": ["*ngram_embedding*"]}}
    assert hardware._frozen_table_stored_bytes_per_param(_config(nested)) == 2
    assert (
        hardware._frozen_table_stored_bytes_per_param(
            _config({**MODELOPT_QUANT, "ignore": "x.engram"})
        )
        == 2
    )
    wkv_only = {**MODELOPT_QUANT, "ignore": ["layers.*.engram.wkv"]}  # a projection, not the table
    assert hardware._frozen_table_stored_bytes_per_param(_config(wkv_only)) == 1
    text_only = _ns(
        {
            "model_type": "qwen4_moe",
            "text_config": {**QWEN4_TEXT, "quantization_config": MODELOPT_QUANT},
        }
    )
    assert hardware._stored_weight_quant_method(text_only) == "nvfp4"
    packed = {**FP8_QUANT, "expert_dtype": "mxfp4"}  # Core refuses NF4 for already-packed experts
    assert hardware._stored_weight_quant_method(_config(packed)) == "fp8"
    root = _config(FP8_QUANT)
    root.expert_dtype = (
        "fp4"  # DeepSeek-V4's config.json: next to quantization_config, not inside it
    )
    assert hardware._stored_weight_quant_method(root) == "fp8"


def test_partial_local_download_is_not_the_stored_size(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(hardware, "_fp8_weights_stay_fp8", lambda: True)
    monkeypatch.setattr(hardware, "_get_local_weight_size_bytes", lambda *a, **k: 123)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "m-1.safetensors", "b": "m-2.safetensors"}}),
        encoding = "utf-8",
    )
    (tmp_path / "m-1.safetensors").write_bytes(b"x")
    config = _config(FP8_QUANT)
    assert hardware._prequantized_weight_bytes(str(tmp_path), config) is None
    (tmp_path / "m-2.safetensors").write_bytes(b"x")
    assert hardware._prequantized_weight_bytes(str(tmp_path), config) == 123
