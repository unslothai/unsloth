# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""With the sm80 keep opt-in (request field fp8_experts_keep_sm80 or UNSLOTH_FP8_EXPERTS_KEEP_SM80), Core keeps
an experts-only block-FP8 checkpoint FP8 on sm80 / sm86, so the LoRA estimate sizes its stored bytes there."""

import importlib.util
import inspect
import json
from types import SimpleNamespace

import pytest

from utils.hardware import hardware, nvidia
from utils.hardware.vram_estimation import frozen_table_params

from .test_vram_estimation_prequantized import BF16_PARAMS, FP8_BYTES, FP8_QUANT, GB, _config

EXPERT_KEYS = [
    "model.language_model.layers.0.mlp.experts.gate_up_proj",
    "model.language_model.layers.0.mlp.experts.down_proj",
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale_inv",
    "model.language_model.layers.0.self_attn.q_proj.weight",
]


def _write_checkpoint(directory, extra_fp8 = ()):
    weight_map = {}
    for key in EXPERT_KEYS:
        weight_map[key] = "model-00001-of-00001.safetensors"
        if key.endswith(("gate_up_proj", "down_proj")):
            weight_map[key + "_scale_inv"] = "model-00001-of-00001.safetensors"
    for key in extra_fp8:
        weight_map[key + ".weight"] = "model-00001-of-00001.safetensors"
        weight_map[key + ".weight_scale_inv"] = "model-00001-of-00001.safetensors"
    directory.mkdir(parents = True, exist_ok = True)
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (directory / "model-00001-of-00001.safetensors").write_bytes(b"")
    return str(directory)


@pytest.fixture
def estimate(monkeypatch, tmp_path):
    for env in (
        "UNSLOTH_FROZEN_TABLE",
        "UNSLOTH_FP8_EXPERTS_KEEP_SM80",
        "UNSLOTH_MOE_FP8_FUSED",
        "UNSLOTH_MOE_FP8_FUSED_SM80",
        "UNSLOTH_FP8_TO_NF4",
    ):
        monkeypatch.delenv(env, raising = False)
    state = {"cap": (8, 0)}
    monkeypatch.setattr(
        hardware, "estimate_fp16_model_size_bytes", lambda *a, **k: (BF16_PARAMS * 2, "safetensors")
    )
    monkeypatch.setattr(
        hardware, "_resolve_model_identifier_for_gpu_estimate", lambda name, **k: name
    )
    monkeypatch.setattr(
        hardware, "_determine_attention_impl_for_gpu_estimate", lambda *a, **k: "sdpa"
    )
    monkeypatch.setattr(hardware, "_get_local_weight_size_bytes", lambda *a, **k: FP8_BYTES)
    monkeypatch.setattr(hardware, "_core_loads_other_repo", lambda *a, **k: False)
    monkeypatch.setattr(
        hardware, "_load_config_for_gpu_estimate", lambda *a, **k: _config(FP8_QUANT)
    )
    monkeypatch.setattr(hardware, "get_device", lambda: hardware.DeviceType.CUDA)
    monkeypatch.setattr(hardware, "IS_ROCM", False)
    monkeypatch.setattr(nvidia, "_min_compute_capability", lambda: state["cap"])
    zoo = tmp_path / "zoo" / "unsloth_zoo"
    (zoo / "temporary_patches").mkdir(parents = True)
    (zoo / "__init__.py").write_text("")
    (zoo / "temporary_patches" / "moe_fp8_grouped.py").write_text("")
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        hardware.importlib.util,
        "find_spec",
        lambda name, *a: SimpleNamespace(origin = str(zoo / "__init__.py"))
        if name == "unsloth_zoo"
        else real_find_spec(name, *a),
    )
    default_model = _write_checkpoint(tmp_path / "ckpt")

    def run(
        load_in_4bit = False,
        model = None,
        **kwargs,
    ):
        required, meta = hardware.estimate_required_model_memory_gb(
            model or default_model,
            training_type = "LoRA/QLoRA",
            load_in_4bit = load_in_4bit,
            batch_size = 1,
            max_seq_length = 2048,
            **kwargs,
        )
        return required, meta["vram_breakdown"]["model_weights_gb"], meta

    run.state = state
    run.tmp_path = tmp_path
    return run


def _stored_weights_gb():
    return (FP8_BYTES - frozen_table_params(_config(FP8_QUANT))) / GB


def test_sm80_opt_in_field_sizes_the_kept_fp8_experts(estimate):
    base_required, base_weights, base_meta = estimate()
    required, weights, meta = estimate(fp8_experts_keep_sm80 = True)
    assert "prequantized_weight_gb" not in base_meta  # without the opt-in: 16-bit sizing, as before
    assert weights == pytest.approx(_stored_weights_gb(), abs = 0.01)
    assert meta["fp8_experts_kept_sm80"] is True
    assert weights < 0.6 * base_weights and required < base_required


def test_sm80_opt_in_env_sizes_the_kept_fp8_experts(estimate, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FP8_EXPERTS_KEEP_SM80", "1")
    _, weights, _ = estimate()
    assert weights == pytest.approx(_stored_weights_gb(), abs = 0.01)


def test_sm89_is_unchanged_by_the_opt_in(estimate):
    estimate.state["cap"] = (8, 9)
    plain = estimate()
    opted = estimate(fp8_experts_keep_sm80 = True)
    assert plain[:2] == opted[:2]
    assert plain[1] == pytest.approx(_stored_weights_gb(), abs = 0.01)


@pytest.mark.parametrize("cap", [(7, 5), (8, 6)])
def test_only_sm80_to_sm86_keeps(estimate, cap):
    estimate.state["cap"] = cap
    kept = estimate(fp8_experts_keep_sm80 = True)[1] < 0.6 * estimate()[1]
    assert kept is (cap == (8, 6))


def test_core_refusals_keep_the_16bit_sizing(estimate, monkeypatch):
    base = estimate()[:2]
    # A dense FP8Linear needs FP8 matmul hardware: Core dequantizes the whole model.
    dense = _write_checkpoint(
        estimate.tmp_path / "dense", extra_fp8 = ["model.language_model.layers.0.self_attn.o_proj"]
    )
    assert estimate(model = dense, fp8_experts_keep_sm80 = True)[:2] == base
    # 4-bit converts block FP8 to NF4; the fused kernel switched off falls back to the dequantize.
    assert (
        estimate(load_in_4bit = True, fp8_experts_keep_sm80 = True)[:2]
        == estimate(load_in_4bit = True)[:2]
    )
    monkeypatch.setenv("UNSLOTH_MOE_FP8_FUSED_SM80", "0")
    assert estimate(fp8_experts_keep_sm80 = True)[:2] == base


def test_full_finetuning_ignores_the_opt_in(estimate):
    def full(**kwargs):
        return hardware.estimate_required_model_memory_gb(
            str(estimate.tmp_path / "ckpt"),
            training_type = "Full Finetuning",
            load_in_4bit = False,
            batch_size = 1,
            max_seq_length = 2048,
            **kwargs,
        )[0]

    assert full() == full(fp8_experts_keep_sm80 = True)


def test_gpu_selection_forwards_the_opt_in():
    for fn in (hardware.auto_select_gpu_ids, hardware.prepare_gpu_selection):
        assert inspect.signature(fn).parameters["fp8_experts_keep_sm80"].default is False
