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


def _write_table_gguf(path, architecture):
    writer = gguf.GGUFWriter(str(path), architecture)
    writer.add_block_count(1)
    rng = np.random.default_rng(0)
    for name, shape in (
        ("token_embd.weight", (VOCAB, HIDDEN)),
        ("blk.0.attn_q.weight", (HIDDEN, HIDDEN)),
        ("per_layer_token_embd.weight", (VOCAB * 8, HIDDEN)),
    ):
        data = rng.standard_normal(shape).astype(np.float32)
        writer.add_tensor(name, gguf.quants.quantize(data, Q8), raw_dtype = Q8)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


@pytest.mark.parametrize("architecture", ["qwen4exp", "deepseek41"])
def test_a_frozen_table_off_the_gpu_is_not_planned_as_gpu_memory(
    tmp_path, monkeypatch, architecture
):
    monkeypatch.setattr(parallel_plan, "_GGUF_SIZES", {})
    path = _write_table_gguf(tmp_path / f"{architecture}-Q8_0.gguf", architecture)
    q8_row = HIDDEN // 32 * 34
    table_bytes = VOCAB * 8 * q8_row
    rest = VOCAB * HIDDEN * 2 + HIDDEN * q8_row  # token_embd at 16 bit, the block packed

    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "disk")
    off = parallel_plan.gguf_packed_sizes(str(path))
    assert off["held_bytes"] == rest
    assert off["elements"] == VOCAB * HIDDEN + HIDDEN * HIDDEN

    # On the GPU the store holds the packed rows, never a 16-bit copy.
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "gpu")
    assert parallel_plan.gguf_packed_sizes(str(path))["held_bytes"] == rest + table_bytes

    # auto keeps a table up to 256 MiB on the GPU, and plans a larger one off it.
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "auto")
    assert parallel_plan.gguf_packed_sizes(str(path))["held_bytes"] == rest + table_bytes
    monkeypatch.setattr(parallel_plan, "_SMALL_TABLE_BYTES", table_bytes - 1)
    monkeypatch.setattr(parallel_plan, "_GGUF_SIZES", {})
    assert parallel_plan.gguf_packed_sizes(str(path))["held_bytes"] == rest


def test_another_architectures_per_layer_embedding_is_still_gpu_memory(tmp_path, monkeypatch):
    # Gemma 4 loads per_layer_token_embd as an ordinary embedding.
    monkeypatch.setattr(parallel_plan, "_GGUF_SIZES", {})
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "disk")
    path = _write_table_gguf(tmp_path / "gemma4-Q8_0.gguf", "gemma4")
    sizes = parallel_plan.gguf_packed_sizes(str(path))
    assert (
        sizes["held_bytes"]
        == VOCAB * HIDDEN * 2 + HIDDEN * (HIDDEN // 32 * 34) + VOCAB * 8 * HIDDEN * 2
    )


def test_the_frozen_table_list_matches_cores_gguf_load_hooks():
    import ast
    import os

    source = open(
        os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "unsloth", "models", "gguf_packed_archs.py"
        ),
        encoding = "utf-8",
    ).read()
    tree = ast.parse(source)
    constants = {
        node.targets[0].id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
    }
    hooks = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", None) == "GGUF_ARCH_LOAD_HOOKS"
    )
    core = {}
    for key, value in zip(hooks.keys, hooks.values):
        names = tuple(
            constants[e.id] if isinstance(e, ast.Name) else e.value for e in value.elts[0].elts
        )
        if any("token_embd" in n for n in names):
            core[key.value] = names
    assert core == parallel_plan._GGUF_FROZEN_TABLES


def test_auto_places_each_deepseek_engram_store_by_its_own_slice(tmp_path, monkeypatch):
    # Core binds one store per engram layer; auto sizes each slice, not the whole tensor.
    monkeypatch.setattr(parallel_plan, "_GGUF_SIZES", {})
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "auto")
    path = tmp_path / "deepseek41-Q8_0.gguf"
    writer = gguf.GGUFWriter(str(path), "deepseek41")
    writer.add_block_count(1)
    writer.add_array("deepseek41.ple.layers", [0, 1])
    writer.add_uint32("deepseek41.ple.ngram_size", 2)
    writer.add_uint32("deepseek41.ple.heads_per_ngram", 2)
    writer.add_array("deepseek41.ple.head_vocab_sizes", [VOCAB, VOCAB, 2 * VOCAB, 4 * VOCAB])
    rng = np.random.default_rng(0)
    for name, shape in (
        ("token_embd.weight", (VOCAB, HIDDEN)),
        ("blk.0.attn_q.weight", (HIDDEN, HIDDEN)),
        ("per_layer_token_embd.weight", (VOCAB * 8, HIDDEN)),
    ):
        data = rng.standard_normal(shape).astype(np.float32)
        writer.add_tensor(name, gguf.quants.quantize(data, Q8), raw_dtype = Q8)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    q8_row = HIDDEN // 32 * 34
    rest = VOCAB * HIDDEN * 2 + HIDDEN * q8_row
    layer0, layer1 = 2 * VOCAB * q8_row, 6 * VOCAB * q8_row

    # Both slices fit under the threshold while the whole tensor does not: both stores sit on the GPU.
    monkeypatch.setattr(parallel_plan, "_SMALL_TABLE_BYTES", layer1)
    assert parallel_plan.gguf_packed_sizes(str(path))["held_bytes"] == rest + layer0 + layer1
    # Only the smaller slice fits.
    monkeypatch.setattr(parallel_plan, "_SMALL_TABLE_BYTES", layer1 - 1)
    monkeypatch.setattr(parallel_plan, "_GGUF_SIZES", {})
    assert parallel_plan.gguf_packed_sizes(str(path))["held_bytes"] == rest + layer0


def _write_moe_gguf(
    path,
    architecture = "qwen35moe",
    experts = 8,
):
    writer = gguf.GGUFWriter(str(path), architecture)
    writer.add_block_count(2)
    writer.add_embedding_length(256)
    rng = np.random.default_rng(0)

    def add(name, *shape):
        data = rng.standard_normal(shape).astype(np.float32)
        writer.add_tensor(name, gguf.quants.quantize(data, Q8), raw_dtype = Q8)

    add("token_embd.weight", 512, 256)
    for i in range(2):
        add(f"blk.{i}.attn_q.weight", 256, 256)
        for name, shape in (("gate", (512, 256)), ("up", (512, 256)), ("down", (256, 512))):
            add(f"blk.{i}.ffn_{name}_exps.weight", experts, *shape)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


@pytest.mark.parametrize("architecture, family", [
    ("qwen3moe", "qwen3_moe"), ("qwen35moe", "qwen3_5_moe"), ("qwen4exp", "qwen4_exp"), ("gemma4", "gemma4"), ("dbrx", ""),
])  # fmt: skip
def test_a_packed_moe_gguf_may_train_expert_parallel(tmp_path, monkeypatch, architecture, family):
    path = _write_moe_gguf(tmp_path / "moe-Q8_0.gguf", architecture)
    sizes = parallel_plan.gguf_packed_sizes(str(path))
    # Two blocks x three stacks of 8 experts, Q8_0 at 34 bytes per 32 values.
    assert sizes["experts"] == 8 and sizes["expert_bytes"] == 2 * 3 * 8 * 512 * 256 * 34 // 32
    facts = parallel_plan.model_facts("me/moe", gguf_file = str(path))
    assert facts["family"] == family and bool(facts.get("gguf")) == bool(family), facts
    # The same file with the sizes of a real one: too big for a card, half of its experts fit.
    facts.update(required_gb = 26.5)
    if family:
        facts.update(expert_gb = 15.5)
    cards = [{"index": i, "name": "RTX 3090", "total_gb": 23.6, "free_gb": 23.2} for i in range(2)]
    host = {
        "platform": "linux", "device": "cuda", "distributed_backend": "nccl", "multi_process_reason": None,
        "gpus": cards, "core": dict.fromkeys(("ddp", "fsdp2", "tp", "pp", "cp", "ep"), True), "torch": (2, 14),
        "sm": 8, "transformers": (5, 27), "host_available_gb": 64.0,
    }  # fmt: skip
    plan = parallel_plan.plan({"parallel_mode": "auto", "gguf_file": str(path)}, host, facts)
    assert (plan["mode"] == "ep") == bool(family), plan
    # 18.75 GB per card with half of the experts: a card with less free keeps today's choice, on either card.
    for short in ((18.0, 18.0), (23.2, 18.0), (18.0, 23.2)):
        host["gpus"] = [dict(card, free_gb = free) for card, free in zip(cards, short)]
        plan = parallel_plan.plan({"parallel_mode": "auto", "gguf_file": str(path)}, host, facts)
        assert plan["mode"] != "ep", (short, plan)
