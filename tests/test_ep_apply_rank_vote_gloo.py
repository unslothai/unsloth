# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "_shared"))

REPO = "trl-internal-testing/tiny-Qwen3MoeForCausalLM"
EXPERTS = ".mlp.experts."


def _case(rank, world, tmp, stale_rank):
    from torch.distributed.device_mesh import init_device_mesh

    from test_tp_native_oracle import build
    from unsloth_models_loader import load_models_module

    epn = load_models_module("ep_native")
    lists = load_models_module("ep_expert_lists")
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    model = build(REPO, lora = False)
    shapes = {k: tuple(p.shape) for k, p in model.named_parameters() if EXPERTS in k}
    numel = sum(
        p.numel() for k, p in model.named_parameters() if EXPERTS in k and p.device.type != "meta"
    )
    out = {"ep_native": epn.__file__, "shapes": shapes, "numel": numel}
    if rank == stale_rank:
        # Fake remote layout on this rank only: check_remote_layout refuses it.
        name, p = next((k, p) for k, p in model.named_parameters() if EXPERTS in k)
        setattr(
            p,
            lists._REMOTE,
            (tuple(p.shape), ("stale", world, (rank + 1) % world, tuple(range(world)))),
        )
        out["stale"] = name
    try:
        epn.apply_expert_parallel(model, mesh)
        out["error"] = None
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["after"] = {k: tuple(p.shape) for k, p in model.named_parameters() if EXPERTS in k}
    out["numel_after"] = sum(
        p.numel() for k, p in model.named_parameters() if EXPERTS in k and p.device.type != "meta"
    )
    out["is_ep"] = epn.is_expert_parallel(model)
    if out["error"] is None:
        with torch.no_grad():
            model(input_ids = torch.arange(6).view(1, 6) + 3 * rank, use_cache = False)
        out["forward"] = True
    return out


def _tiny_moe(experts):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        moe_intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        num_experts = experts,
        num_experts_per_tok = 1,
    )
    config._attn_implementation = "eager"
    return Qwen3MoeForCausalLM(config)


def _scenario(rank, world, scenario):
    """Per-rank differences the plan vote must catch before any module changes, and mixed re-entry."""
    from torch.distributed.device_mesh import init_device_mesh

    from unsloth_models_loader import load_models_module

    epn = load_models_module("ep_native")
    tpn = load_models_module("tp_native")
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    os.environ["UNSLOTH_EP_ONE_EXPERT_SHARD"] = "1"
    if scenario == "per_rank":
        # Same model, same mesh; one rank keeps the legacy two local experts per rank.
        os.environ["UNSLOTH_EP_ONE_EXPERT_SHARD"] = "0" if rank == 1 else "1"
    model = _tiny_moe(2 if scenario == "per_rank" else 4)
    blocks = tpn.moe_blocks_with_experts(model)
    fused = blocks[0].experts.__dict__.get("num_experts") is not None
    if scenario in ("per_rank", "layers", "preload") and not fused:
        # transformers 4.x: per-expert lists split ceil(E / ep) per rank, whatever the environment.
        return {"skip": "fused expert stacks need transformers 5"}
    if scenario == "layers":
        # Same block class sharded on each rank, but a different layer kept whole.
        blocks[rank].experts._unsloth_qat_lora_merged_stacks = True
    if scenario == "preload":
        for index, block in enumerate(blocks):
            leaf = block.experts
            ranks = (1, 0) if rank == 1 and index == 1 else (0, 1)  # stale load-time rank order
            for name, p in list(leaf.named_parameters(recurse = False)):
                leaf._parameters[name] = tpn._preload_expert_plain(leaf, p, rank, world, ranks)
    apply = epn.apply_expert_parallel
    if scenario in ("reentry", "reentry_env", "reapply"):
        if scenario == "reentry_env":
            os.environ["UNSLOTH_EP_SIZE"] = str(world)
            apply = lambda m, _mesh: epn.ep_env_apply(m)  # noqa: E731
        apply(model, mesh)
        if rank == 1 and scenario != "reapply":
            model = _tiny_moe(4)  # this rank alone rebuilt its model
    before = {k: (p, tuple(p.shape)) for k, p in model.named_parameters()}
    was_ep = epn.is_expert_parallel(model)
    try:
        apply(model, mesh)
        error = None
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    changed = [
        k
        for k, p in model.named_parameters()
        if k not in before or before[k][0] is not p or before[k][1] != tuple(p.shape)
    ]
    return {
        "ep_native": epn.__file__,
        "error": error,
        "was_ep": was_ep,
        "is_ep": epn.is_expert_parallel(model),
        "changed": changed,
    }


def _worker(rank, world, tmp, kwargs):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = kwargs.pop("pg_timeout", 60)),
    )
    try:
        scenario = kwargs.pop("scenario", None)
        res = _scenario(rank, world, scenario) if scenario else _case(rank, world, tmp, **kwargs)
    except BaseException as exc:
        import traceback
        res = {"crash": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-4000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


def _spawn(
    world = 2,
    timeout = 240,
    **kwargs,
):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, world, tmp, kwargs)) for r in range(world)]
        for p in procs:
            p.start()
        deadline = time.monotonic() + timeout
        while any(p.is_alive() for p in procs) and time.monotonic() < deadline:
            time.sleep(0.2)
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join(30)
        out = []
        for r in range(world):
            path = os.path.join(tmp, f"result_{r}.pt")
            out.append(torch.load(path, weights_only = False) if os.path.exists(path) else None)
        return out


def test_ep_apply_one_rank_refusing_refuses_every_rank_unchanged():
    results = _spawn(stale_rank = 1)
    assert all(r is not None and "crash" not in r for r in results), results
    _assert_own_tree(results)
    zero, one = results
    assert one["error"] is not None and "same ep mesh" in one["error"], one["error"]
    assert zero["error"] is not None, "rank 0 sharded while rank 1 refused"
    assert "rank 1" in zero["error"] and "same ep mesh" in zero["error"], zero["error"]
    for r in results:
        assert not r["is_ep"] and r["after"] == r["shapes"], r


def test_ep_apply_all_ranks_valid_still_shards():
    results = _spawn(stale_rank = -1)
    assert all(r is not None and "crash" not in r for r in results), results
    for r in results:
        assert r["error"] is None and r["is_ep"] and r.get("forward"), r
        assert r["numel"] and r["numel_after"] * 2 == r["numel"], (r["numel"], r["numel_after"])


def _assert_own_tree(results):
    want = os.path.join(os.path.dirname(HERE), "unsloth", "models", "ep_native.py")
    for r in results:
        assert os.path.realpath(r["ep_native"]) == os.path.realpath(want), (r["ep_native"], want)


def _refused_unchanged(scenario, needle, **kwargs):
    results = _spawn(scenario = scenario, **kwargs)
    assert all(r is not None and "crash" not in r for r in results), results
    if any("skip" in r for r in results):
        import pytest
        pytest.skip(reason = f"the layout this case varies is fixed here: {results[0]['skip']}")
    _assert_own_tree(results)
    for rank, r in enumerate(results):
        assert r["error"] is not None and needle in r["error"], (rank, r)
        assert r["is_ep"] == r["was_ep"] and not r["changed"], (rank, r)
    return results


def test_ep_apply_refuses_different_experts_per_rank_on_every_rank():
    # UNSLOTH_EP_ONE_EXPERT_SHARD set on one rank only: 1 vs 2 experts per rank would leave expert 1 unowned.
    _refused_unchanged("per_rank", "different expert layout")


def test_ep_apply_refuses_different_layers_on_every_rank():
    _refused_unchanged("layers", "different expert layout")


def test_ep_apply_refuses_stale_preload_before_sharding_any_block():
    results = _refused_unchanged("preload", "expert_parallel_loading")
    assert "rank 1 failed" in results[0]["error"], results[0]


def test_ep_apply_mixed_reentry_refuses_every_rank_instead_of_hanging():
    results = _refused_unchanged(
        "reentry", "expert parallel model on rank(s) [0]", pg_timeout = 20, timeout = 120
    )
    assert results[0]["was_ep"] and not results[1]["was_ep"], results


def test_ep_env_apply_mixed_reentry_refuses_every_rank_instead_of_hanging():
    results = _refused_unchanged(
        "reentry_env", "expert parallel model on rank(s) [0]", pg_timeout = 20, timeout = 120
    )
    assert results[0]["was_ep"] and not results[1]["was_ep"], results


def test_ep_apply_again_on_every_rank_is_a_no_op():
    results = _spawn(scenario = "reapply")
    assert all(r is not None and "crash" not in r for r in results), results
    for r in results:
        assert r["error"] is None and r["was_ep"] and r["is_ep"] and not r["changed"], r
