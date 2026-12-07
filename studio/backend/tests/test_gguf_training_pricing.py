# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A GGUF run is priced from its own header at start (it has no safetensors / config.json to size), and a
single-GPU plan that cannot hold the run with offload_layers 0 says so before it starts."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from core.training import parallel_plan as pp
from core.training.training import TrainingBackend
from utils.hardware import DeviceType
from utils.hardware.hardware import auto_select_gpu_ids

GIB = 1024**3


def _host(free = 32.0, device = "cuda"):
    gpu = {"index": 0, "name": "RTX 5090", "total_gb": 32.0, "free_gb": free}
    return {
        "platform": "windows",
        "device": device,
        "distributed_backend": None,
        "multi_process_reason": "Windows has no NCCL.",
        "gpus": [gpu],
        "core": {},
        "torch": (2, 9),
        "sm": 12,
    }


def _model(need, mode = "lora"):
    return {"required_gb": need, "per_gpu_gb": {1: need}, "mode": mode, "trainer": "sft"}


def _gguf(monkeypatch, sizes, hidden, heads, head_dim):
    import utils.models.gguf_metadata as meta
    monkeypatch.setattr(pp, "gguf_packed_sizes", lambda path: sizes)
    monkeypatch.setattr(
        meta,
        "_parse_gguf_arch_uints",
        lambda path, wanted: {
            "embedding_length": hidden,
            "attention.head_count": heads,
            "attention.key_length": head_dim,
        },
    )


@pytest.fixture
def zoo_reserve():
    zoo = pp._zoo_training_reserve()
    if zoo is None:
        pytest.skip("unsloth_zoo with estimate_training_reserve_bytes is not installed")
    return zoo


@pytest.fixture
def sized_gguf(monkeypatch, zoo_reserve):
    sizes = {
        "held_bytes": 22 * GIB,
        "elements": 35 * 10**9,
        "is_moe": True,
        "vocab": 151936,
        "lora_in_out": 48 * 40000,
    }
    _gguf(monkeypatch, sizes, hidden = 2048, heads = 32, head_dim = 128)


_QWEN3_1_7B = {
    "held_bytes": int(1.43 * GIB),
    "elements": 2_031_739_904,
    "is_moe": False,
    "vocab": 151936,
    "lora_in_out": 28 * ((2048 + 2048) * 2 + (2048 + 1024) * 2 + (2048 + 6144) * 3),
}


def test_gguf_price_is_the_auto_planner_reserve(monkeypatch, zoo_reserve):
    from types import SimpleNamespace

    from utils.hardware.vram_estimation import CUDA_OVERHEAD_BYTES

    _gguf(monkeypatch, _QWEN3_1_7B, hidden = 2048, heads = 16, head_dim = 128)
    estimate, lora_bytes = zoo_reserve
    config = SimpleNamespace(
        hidden_size = 2048, vocab_size = 151936, num_attention_heads = 16, head_dim = 128
    )
    try:
        reserve = estimate(
            config,
            2048,
            4,
            extra_bytes = lora_bytes(16 * _QWEN3_1_7B["lora_in_out"]),
            flash_attention = True,
        )
    except TypeError:
        reserve = estimate(config, 2048, 4, extra_bytes = lora_bytes(16 * _QWEN3_1_7B["lora_in_out"]))
    expected = round((_QWEN3_1_7B["held_bytes"] + reserve + CUDA_OVERHEAD_BYTES) / GIB, 2)
    assert pp.gguf_required_gb("/m/q.gguf", 4, 2048) == expected


def test_gguf_required_gb_prices_the_packed_file(sized_gguf):
    need = pp.gguf_required_gb("/m/x.gguf", 4, 2048)
    assert need is not None and need > 22
    # Activations grow with batch size and sequence length.
    assert pp.gguf_required_gb("/m/x.gguf", 8, 4096) > need


def test_gguf_required_gb_is_none_for_an_unreadable_header(monkeypatch):
    monkeypatch.setattr(pp, "gguf_packed_sizes", lambda path: None)
    assert pp.gguf_required_gb("/m/x.gguf", 4, 2048) is None


def test_selection_reports_the_override_source():
    devices = {"devices": [{"index": 0, "vram_total_gb": 32.0, "vram_used_gb": 1.0}]}
    with (
        patch("utils.hardware.hardware.get_device", return_value = DeviceType.CUDA),
        patch("utils.hardware.hardware.get_visible_gpu_utilization", return_value = devices),
    ):
        _ids, meta = auto_select_gpu_ids(
            "unsloth/Big-GGUF", required_override_gb = 34.0, required_override_source = "gguf_file"
        )
        _ids, plain = auto_select_gpu_ids("unsloth/Big-GGUF", required_override_gb = 34.0)
    assert meta["model_size_source"] == "gguf_file" and meta["required_gb"] == 34.0
    assert plain["model_size_source"] == "override"


def _start_and_capture(**kwargs):
    seen = {}

    def _select(gpu_ids, **kw):
        seen.update(kw)
        return ([0], {})

    class _Proc:
        pid = 1

        def start(self):
            return None

    class _Thread:
        def start(self):
            return None

    with (
        patch("utils.hardware.hardware.DEVICE", DeviceType.CUDA),
        patch("core.training.training.prepare_gpu_selection", side_effect = _select),
        patch("core.training.training._CTX.Queue", side_effect = [object(), object()]),
        patch("core.training.training._CTX.Process", return_value = _Proc()),
        patch("core.training.training.threading.Thread", return_value = _Thread()),
    ):
        assert TrainingBackend().start_training(
            job_id = "gguf-pricing",
            model_name = "unsloth/Big-GGUF",
            training_type = "LoRA/QLoRA",
            **kwargs,
        )
    return seen


def test_start_prices_a_gguf_run_from_its_file(sized_gguf):
    seen = _start_and_capture(gguf_file = "/m/x.gguf", batch_size = 4, max_seq_length = 2048)
    assert seen["required_override_gb"] == pp.gguf_required_gb("/m/x.gguf", 4, 2048)
    assert seen["required_override_source"] == "gguf_file"


def test_start_leaves_an_unreadable_gguf_unpriced(monkeypatch):
    monkeypatch.setattr(pp, "gguf_packed_sizes", lambda path: None)
    seen = _start_and_capture(gguf_file = "/m/x.gguf")
    assert "required_override_gb" not in seen


def test_start_leaves_a_hub_model_to_the_estimator():
    seen = _start_and_capture()
    assert "required_override_gb" not in seen


def test_plan_warns_when_the_run_overflows_the_card_without_offload():
    plan = pp.plan({"offload_layers": 0}, _host(), _model(33.3))
    assert plan["mode"] == "single"
    assert len(plan["warnings"]) == 1
    assert "33.3 GB" in plan["warnings"][0] and "Offload layers to Auto" in plan["warnings"][0]


def test_plan_does_not_warn_with_offload_on_or_unset_or_when_it_fits():
    assert pp.plan({"offload_layers": "auto"}, _host(), _model(33.3))["warnings"] == []
    assert pp.plan({"offload_layers": 8}, _host(), _model(33.3))["warnings"] == []
    assert pp.plan({}, _host(), _model(33.3))["warnings"] == []
    assert pp.plan({"offload_layers": 0}, _host(), _model(20.0))["warnings"] == []


def test_plan_warning_for_a_full_finetune_does_not_offer_offload():
    plan = pp.plan({"offload_layers": 0}, _host(), _model(40.0, mode = "full"))
    assert len(plan["warnings"]) == 1 and "Offload layers" not in plan["warnings"][0]


def test_plan_does_not_warn_off_an_accelerator():
    assert pp.plan({"offload_layers": 0}, _host(device = "mps"), _model(99.0))["warnings"] == []


def test_plan_does_not_warn_when_unset_resolves_to_auto():
    assert pp.plan({"offload_layers": None}, _host(), _model(33.3))["warnings"] == []


@pytest.mark.parametrize(
    "request_, host, model",
    [
        ({}, _host(), _model(40.0, mode = "full")),
        ({"gradient_checkpointing": "false"}, _host(), _model(33.3)),
        ({"is_dataset_audio": True}, _host(), _model(33.3)),
        ({"is_embedding": True}, _host(), _model(33.3)),
        ({}, _host(device = "rocm"), _model(33.3)),
        ({}, _host(device = "xpu"), _model(33.3)),
    ],
)
def test_plan_warns_when_unset_resolves_to_off(request_, host, model):
    warnings = pp.plan(request_, host, model)["warnings"]
    assert len(warnings) == 1 and f"{model['required_gb']:.1f} GB" in warnings[0]


def test_plan_warning_with_checkpointing_off_says_to_turn_it_on():
    warnings = pp.plan({"gradient_checkpointing": "false"}, _host(), _model(33.3))["warnings"]
    assert "turn on gradient checkpointing" in warnings[0]


def test_plan_warns_for_an_empty_string_offload_as_the_worker_runs_it_off():
    assert len(pp.plan({"offload_layers": ""}, _host(), _model(33.3))["warnings"]) == 1


_QWEN3_8B = {
    "held_bytes": 5 * GIB,
    "elements": 8_190_735_360,
    "is_moe": False,
    "vocab": 151936,
    "lora_in_out": 36 * ((4096 + 4096) * 2 + (4096 + 1024) * 2 + (4096 + 12288) * 3),
}


def test_gguf_reserve_covers_a_measured_fitting_l4_step(monkeypatch, zoo_reserve):
    """Measured: Qwen3-8B 4-bit LoRA r16, batch 24 x 2048, offload off on a 22.03 GiB L4; step above load 12.77 GiB."""
    from utils.hardware.vram_estimation import CUDA_OVERHEAD_BYTES

    _gguf(monkeypatch, _QWEN3_8B, hidden = 4096, heads = 32, head_dim = 128)
    need = pp.gguf_required_gb("/m/q8.gguf", 24, 2048)
    reserve = need - (_QWEN3_8B["held_bytes"] + CUDA_OVERHEAD_BYTES) / GIB
    assert 12.77 <= reserve <= 12.77 * 1.25
    assert need <= 22.03


@pytest.mark.parametrize(
    "batch, measured_step_gib, measured_peak_gib",
    [(4, 0.94, 2.41), (8, 1.72, 3.20), (16, 3.25, 4.72)],
)
def test_gguf_price_covers_the_measured_t4_run(
    monkeypatch, zoo_reserve, batch, measured_step_gib, measured_peak_gib
):
    """Measured on a T4 with UNSLOTH_GC_KEEP_LAYERS=0 (no checkpoint skips: they only fill spare memory)."""
    from utils.hardware.vram_estimation import CUDA_OVERHEAD_BYTES

    _gguf(monkeypatch, _QWEN3_1_7B, hidden = 2048, heads = 16, head_dim = 128)
    need = pp.gguf_required_gb("/m/q.gguf", batch, 2048)
    reserve = need - (_QWEN3_1_7B["held_bytes"] + CUDA_OVERHEAD_BYTES) / GIB
    assert measured_step_gib <= reserve <= measured_step_gib * 2.0
    assert measured_peak_gib <= need


def test_gguf_price_without_a_usable_zoo_keeps_the_config_less_rule(monkeypatch):
    from utils.hardware.vram_estimation import CUDA_OVERHEAD_BYTES

    _gguf(monkeypatch, _QWEN3_1_7B, hidden = 2048, heads = 16, head_dim = 128)
    monkeypatch.setattr(pp, "_zoo_training_reserve", lambda: None)
    dense = _QWEN3_1_7B["elements"] * 2
    reserve = dense * 0.04 + dense * 0.15 * (16 / 4)
    expected = round((_QWEN3_1_7B["held_bytes"] + reserve + CUDA_OVERHEAD_BYTES) / GIB, 2)
    assert pp.gguf_required_gb("/m/q.gguf", 16, 2048) == expected


def test_gguf_price_counts_hyper_connection_streams(monkeypatch, zoo_reserve):
    import utils.models.gguf_metadata as meta

    _gguf(monkeypatch, _QWEN3_8B, hidden = 4096, heads = 32, head_dim = 128)
    one = pp.gguf_required_gb("/m/q.gguf", 4, 32768)
    parse = meta._parse_gguf_arch_uints
    monkeypatch.setattr(
        meta,
        "_parse_gguf_arch_uints",
        lambda path, wanted: {
            **parse(path, wanted),
            "hyper_connection.count": 4,
            "hyper_connection.sinkhorn_iterations": 20,
        },
    )
    assert pp.gguf_required_gb("/m/q.gguf", 4, 32768) > one


def test_gguf_lora_count_fuses_expert_gate_and_up(tmp_path):
    gguf = pytest.importorskip("gguf")
    import numpy as np

    hidden, inter, experts = 64, 32, 4
    path = tmp_path / "moe.gguf"
    writer = gguf.GGUFWriter(str(path), "qwen3moe")
    writer.add_embedding_length(hidden)
    for name, shape in (
        ("token_embd.weight", (100, hidden)),
        ("blk.0.ffn_gate_exps.weight", (experts, inter, hidden)),
        ("blk.0.ffn_up_exps.weight", (experts, inter, hidden)),
        ("blk.0.ffn_down_exps.weight", (experts, hidden, inter)),
        ("blk.0.ffn_gate_shexp.weight", (inter, hidden)),
        ("blk.0.ffn_up_shexp.weight", (inter, hidden)),
        ("blk.0.ffn_down_shexp.weight", (hidden, inter)),
    ):
        writer.add_tensor(name, np.zeros(shape, dtype = np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    sizes = pp.gguf_packed_sizes(str(path))
    assert sizes["vocab"] == 100
    assert sizes["lora_in_out"] == experts * ((hidden + 2 * inter) + (inter + hidden)) + 3 * (
        hidden + inter
    )


def test_gguf_price_follows_the_requested_lora_rank(sized_gguf):
    seen = _start_and_capture(gguf_file = "/m/x.gguf", batch_size = 4, max_seq_length = 2048, lora_r = 128)
    assert seen["required_override_gb"] == pp.gguf_required_gb("/m/x.gguf", 4, 2048, 128)
    assert seen["required_override_gb"] > pp.gguf_required_gb("/m/x.gguf", 4, 2048)


def test_gguf_lora_count_includes_deepseek41_attention_projections(tmp_path):
    """DeepSeek-V4.1's default LoRA targets map onto its split q / o, kv and compressor projections."""
    gguf = pytest.importorskip("gguf")
    import numpy as np

    hidden, rank_q, rank_o = 64, 16, 24
    path = tmp_path / "ds.gguf"
    writer = gguf.GGUFWriter(str(path), "deepseek41")
    shapes = {
        "token_embd.weight": (100, hidden),
        "blk.0.attn_q_a.weight": (rank_q, hidden),
        "blk.0.attn_q_b.weight": (hidden, rank_q),
        "blk.0.attn_kv.weight": (32, hidden),
        "blk.0.attn_output_a.weight": (rank_o, hidden),
        "blk.0.attn_output_b.weight": (hidden, rank_o),
        "blk.0.attn_compressor_kv.weight": (32, hidden),
        "blk.0.attn_compressor_gate.weight": (32, hidden),
        "blk.0.indexer.attn_q_b.weight": (hidden, rank_q),
    }
    for name, shape in shapes.items():
        writer.add_tensor(name, np.zeros(shape, dtype = np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    expected = sum(sum(shape) for name, shape in shapes.items() if name.startswith("blk.0.attn_"))
    assert pp.gguf_packed_sizes(str(path))["lora_in_out"] == expected


def test_gguf_lora_count_includes_hybrid_linear_attention(tmp_path):
    """Qwen3.5 linear attention: attn_qkv, attn_gate and ssm_out, and a fused attn_qkv_gate split in two."""
    gguf = pytest.importorskip("gguf")
    import numpy as np

    hidden, qkv, z = 64, 96, 32
    path = tmp_path / "q35.gguf"
    writer = gguf.GGUFWriter(str(path), "qwen35")
    for name, shape in (
        ("token_embd.weight", (100, hidden)),
        ("blk.0.attn_qkv.weight", (qkv, hidden)),
        ("blk.0.attn_gate.weight", (z, hidden)),
        ("blk.0.ssm_out.weight", (hidden, z)),
        ("blk.1.attn_qkv_gate.weight", (qkv + z, hidden)),
        ("blk.1.ssm_out.weight", (hidden, z)),
    ):
        writer.add_tensor(name, np.zeros(shape, dtype = np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    split = (hidden + qkv) + (hidden + z) + (z + hidden)
    assert pp.gguf_packed_sizes(str(path))["lora_in_out"] == 2 * split


def test_gguf_price_follows_the_optimizer_and_checkpointing(monkeypatch, zoo_reserve):
    import utils.models.gguf_metadata as meta

    _gguf(monkeypatch, _QWEN3_8B, hidden = 4096, heads = 32, head_dim = 128)
    parse = meta._parse_gguf_arch_uints
    monkeypatch.setattr(
        meta,
        "_parse_gguf_arch_uints",
        lambda path, wanted: {**parse(path, wanted), "block_count": 36},
    )
    base = pp.gguf_required_gb("/m/q.gguf", 4, 2048, 64)
    adamw32 = pp.gguf_required_gb("/m/q.gguf", 4, 2048, 64, "adamw_torch")
    no_gc = pp.gguf_required_gb("/m/q.gguf", 4, 2048, 64, "adamw_8bit", "false")
    assert adamw32 > base
    # 4 x 2048 tokens x 4096 x 34 B x 36 layers kept without checkpointing.
    assert no_gc - base >= 4 * 2048 * 4096 * 34 * 36 / GIB


def test_start_prices_a_gguf_run_with_its_optimizer_and_checkpointing(sized_gguf):
    seen = _start_and_capture(
        gguf_file = "/m/x.gguf",
        batch_size = 4,
        max_seq_length = 2048,
        optim = "adamw_torch",
        gradient_checkpointing = "false",
    )
    assert seen["required_override_gb"] == pp.gguf_required_gb(
        "/m/x.gguf", 4, 2048, 16, "adamw_torch", "false"
    )
    assert seen["required_override_gb"] > pp.gguf_required_gb("/m/x.gguf", 4, 2048)
