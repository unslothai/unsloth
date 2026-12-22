# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""gpt-oss trains with FlexAttention, so its estimate must not grow with the square of the context."""

import sys
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.training import parallel_plan as pp  # noqa: E402
from utils.hardware import hardware as hw  # noqa: E402

# unsloth/gpt-oss-20b
_CONFIG = dict(
    model_type = "gpt_oss",
    hidden_size = 2880,
    intermediate_size = 2880,
    num_hidden_layers = 24,
    num_attention_heads = 64,
    num_key_value_heads = 8,
    head_dim = 64,
    num_local_experts = 32,
    num_experts_per_tok = 4,
    vocab_size = 201088,
    tie_word_embeddings = False,
)


@pytest.fixture
def estimate(monkeypatch):
    pytest.importorskip("transformers.models.gpt_oss")
    pytest.importorskip("unsloth.models._utils")
    from transformers import AutoConfig

    config = {k: v for k, v in _CONFIG.items() if k != "model_type"}
    monkeypatch.delenv("UNSLOTH_ENABLE_FLEX_ATTENTION", raising = False)
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CUDA)
    monkeypatch.setattr(hw, "get_visible_gpu_count", lambda: 2)
    monkeypatch.setattr(
        hw, "_resolve_model_identifier_for_gpu_estimate", lambda name, **k: "unsloth/gpt-oss-20b"
    )
    monkeypatch.setattr(
        hw,
        "_load_config_for_gpu_estimate",
        lambda name, **k: AutoConfig.for_model("gpt_oss", **config),
    )
    monkeypatch.setattr(
        hw, "estimate_fp16_model_size_bytes", lambda *a, **k: (int(38.96 * 1024**3), "safetensors")
    )
    return lambda batch, length, **k: hw.estimate_required_model_memory_gb(
        "unsloth/gpt-oss-20b",
        training_type = "LoRA/QLoRA",
        load_in_4bit = True,
        batch_size = batch,
        max_seq_length = length,
        **k,
    )


def test_a_long_context_fits_a_24_gb_card(estimate):
    # Measured on an A100: 14.2 to 15.5 GB at 1 x 4096 (attention LoRA), 16.9 GB at 1 x 2048 on an L4.
    required, meta = estimate(1, 4096)
    assert meta["attention_implementation"] == "flex_attention"
    assert 15.5 < required < 21, required
    assert estimate(4, 2048)[0] < 21


def test_two_24_gb_cards_each_train_a_copy(estimate):
    gpus = [{"index": i, "name": "RTX 3090", "total_gb": 23.6, "free_gb": 23.2} for i in (0, 1)]
    host = {
        "platform": "linux",
        "device": "cuda",
        "distributed_backend": "nccl",
        "multi_process_reason": None,
        "gpus": gpus,
        "core": dict(ddp = True, fsdp2 = True, tp = True, pp = True, cp = True, ep = True),
        "torch": (2, 14),
        "sm": 8,
        "transformers": (5, 27),
        "host_available_gb": 26.0,
        "pins_gpu_ids": True,
    }
    facts = pp.model_facts(
        "unsloth/gpt-oss-20b", batch_size = 2, max_seq_length = 4096, load_in_4bit = True
    )
    plan = pp.plan({"parallel_mode": "auto", "offload_layers": "auto"}, host, facts)
    assert plan["mode"] == "ddp", plan


def test_stock_eager_attention_is_still_charged(estimate, monkeypatch):
    monkeypatch.setenv("UNSLOTH_ENABLE_FLEX_ATTENTION", "0")
    required, meta = estimate(1, 4096)
    assert meta["attention_implementation"] == "eager" and required > 35
