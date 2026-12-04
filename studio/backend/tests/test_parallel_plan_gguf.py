# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A GGUF run is planned from the GGUF it trains: its packed size read from the header, on the Train page's
POST /api/train/parallel/plan and on /start's plan step alike."""

from __future__ import annotations

import types

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

gguf = pytest.importorskip("gguf")

from auth.authentication import authenticated_via_api_key, get_current_subject  # noqa: E402
from core.training import parallel_plan  # noqa: E402
from hub.dependencies import get_hf_token  # noqa: E402
from routes import training as training_routes  # noqa: E402
from utils.hardware import hardware as hw  # noqa: E402

VOCAB, HIDDEN = 64, 32


Q8, Q4 = gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.Q4_0


def _write_gguf(path, extra = ()):
    writer = gguf.GGUFWriter(str(path), "llama")
    writer.add_block_count(1)
    writer.add_embedding_length(HIDDEN)
    rng = np.random.default_rng(0)
    tensors = (
        ("token_embd.weight", (VOCAB, HIDDEN), Q8),
        ("blk.0.attn_q.weight", (HIDDEN, HIDDEN), Q8),
        ("blk.0.attn_norm.weight", (HIDDEN,), None),
        ("output.weight", (VOCAB, HIDDEN), Q8),
        *extra,
    )
    for name, shape, qtype in tensors:
        data = rng.standard_normal(shape).astype(np.float32)
        if qtype is None:
            writer.add_tensor(name, data)
        else:
            writer.add_tensor(name, gguf.quants.quantize(data, qtype), raw_dtype = qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


@pytest.fixture
def gguf_dir(tmp_path):
    folder = tmp_path / "Tiny-GGUF"
    folder.mkdir()
    _write_gguf(folder / "tiny-Q8_0.gguf")
    return folder


def _host():
    t4 = {"name": "Tesla T4", "total_gb": 14.7, "free_gb": 14.5}
    return {
        "platform": "linux",
        "device": "cuda",
        "distributed_backend": "nccl",
        "multi_process_reason": None,
        "gpus": [{"index": 0, **t4}, {"index": 1, **t4}],
        "core": {"ddp": True, "fsdp2": True, "tp": True, "pp": True, "cp": True, "ep": False},
        "torch": (2, 9),
        "sm": 7,
    }


@pytest.fixture
def no_hf_size(monkeypatch):
    """The repo-id estimate a GGUF has no safetensors / config.json for: unknown, and never a Hub call."""
    monkeypatch.setattr(hw, "estimate_required_model_memory_gb", lambda *a, **k: (None, {}))

    def _no_config(*a, **k):
        raise OSError("no config.json")

    monkeypatch.setattr(hw, "_resolve_model_identifier_for_gpu_estimate", _no_config)


def test_gguf_packed_sizes_follow_the_packed_load(gguf_dir):
    """Quantized block tensors at their file bytes, F32 at its own size, embeddings / lm_head dequantized."""
    sizes = parallel_plan.gguf_packed_sizes(str(gguf_dir / "tiny-Q8_0.gguf"))
    q8_block = HIDDEN * HIDDEN // 32 * 34
    assert sizes["held_bytes"] == 2 * VOCAB * HIDDEN * 2 + q8_block + HIDDEN * 4
    assert sizes["elements"] == 2 * VOCAB * HIDDEN + HIDDEN * HIDDEN + HIDDEN
    assert sizes["is_moe"] is False


def test_gguf_packed_sizes_charge_what_the_load_makes_dense(tmp_path):
    """As Core's gguf_layer_bytes: mixed-type gate / up expert stacks and 2-D weights with an F32 .scale."""
    base = parallel_plan.gguf_packed_sizes(str(_write_gguf(tmp_path / "base.gguf")))
    experts = (
        ("blk.0.ffn_gate_exps.weight", (4, HIDDEN, HIDDEN), Q8),
        ("blk.0.ffn_up_exps.weight", (4, HIDDEN, HIDDEN), Q4),
    )
    mixed = parallel_plan.gguf_packed_sizes(str(_write_gguf(tmp_path / "mixed.gguf", experts)))
    assert mixed["held_bytes"] - base["held_bytes"] == 2 * 4 * HIDDEN * HIDDEN * 2
    assert mixed["is_moe"] is True
    same = ((experts[0][0], experts[0][1], Q4), experts[1])
    packed = parallel_plan.gguf_packed_sizes(str(_write_gguf(tmp_path / "same.gguf", same)))
    assert packed["held_bytes"] - base["held_bytes"] == 2 * 4 * HIDDEN * HIDDEN // 32 * 18
    scaled = (("blk.0.attn_q.scale", (1,), None),)
    folded = parallel_plan.gguf_packed_sizes(str(_write_gguf(tmp_path / "scaled.gguf", scaled)))
    q8_block = HIDDEN * HIDDEN // 32 * 34
    assert folded["held_bytes"] - base["held_bytes"] == HIDDEN * HIDDEN * 2 - q8_block + 4


def test_start_plan_input_carries_the_gguf_file():
    kwargs = {
        "model_name": "unsloth/Tiny-GGUF",
        "gguf_file": "/m/tiny-Q8_0.gguf",
        "load_in_4bit": False,
    }
    request = types.SimpleNamespace(parallel_mode = "auto", parallel_spec = None)
    assert training_routes._parallel_plan_input(kwargs, request)["gguf_file"] == "/m/tiny-Q8_0.gguf"


def test_a_gguf_that_fits_every_gpu_trains_ddp(gguf_dir, no_hf_size):
    request = {
        "model_name": str(gguf_dir),
        "gguf_file": str(gguf_dir / "tiny-Q8_0.gguf"),
        "load_in_4bit": True,  # the Train page's default; /start forces 16-bit for a GGUF
        "parallel_mode": "auto",
    }
    plan = parallel_plan.plan_for_request(request, host = _host())
    assert plan["mode"] == "ddp" and plan["world_size"] == 2, plan["reason"]
    assert plan["estimate"]["required_gb"] is not None


def test_a_gguf_larger_than_a_gpu_is_not_ddp(gguf_dir, no_hf_size, monkeypatch):
    huge = {"held_bytes": 20 * 1024**3, "elements": 16 * 1024**3, "is_moe": False}
    monkeypatch.setattr(parallel_plan, "gguf_packed_sizes", lambda path: huge)
    request = {"model_name": str(gguf_dir), "gguf_file": str(gguf_dir / "tiny-Q8_0.gguf")}
    plan = parallel_plan.plan_for_request(request, host = _host())
    assert plan["mode"] not in ("ddp", "single") and plan["estimate"]["required_gb"] > 20


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(parallel_plan, "detect_host", lambda max_age_s = 5.0: _host())
    app = FastAPI()
    app.include_router(training_routes.router, prefix = "/api/train")
    app.dependency_overrides[get_current_subject] = lambda: "owner"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    app.dependency_overrides[get_hf_token] = lambda: None
    with TestClient(app) as http:
        yield http


def test_train_page_plan_sizes_the_selected_gguf(client, gguf_dir, no_hf_size):
    body = client.post(
        "/api/train/parallel/plan",
        json = {"model_name": str(gguf_dir), "model_format": "gguf", "load_in_4bit": True},
    ).json()
    assert body["mode"] == "ddp" and body["error"] is None, body
    assert body["estimate"]["required_gb"] is not None


def test_train_page_plan_ignores_a_path_outside_the_repo_cache(client, gguf_dir, monkeypatch):
    seen = []
    monkeypatch.setattr(
        parallel_plan,
        "model_facts",
        lambda name, **kw: seen.append(kw.get("gguf_file")) or {"required_gb": None},
    )
    client.post(
        "/api/train/parallel/plan",
        json = {
            "model_name": "unsloth/Not-Cached-GGUF",
            "model_format": "gguf",
            "model_local_path": str(gguf_dir),
        },
    )
    assert seen == [None]
