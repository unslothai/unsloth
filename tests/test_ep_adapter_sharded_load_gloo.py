# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""from_pretrained(adapter directory) under UNSLOTH_EP_SIZE (gloo CPU, 2 ranks, tiny Qwen3-MoE, per-expert ModuleList
experts): the base loads per rank (each rank reads only its routed experts) as a base model load does, PEFT loads the
saved adapter onto it, and the reload applies expert parallel: its logits match the adapter loaded in one process."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    from real_accelerator import hide_accelerators
    hide_accelerators()  # spawned gloo ranks: CPU only, also on GPU / XPU hosts

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "_shared"))


def _epn():
    from unsloth_models_loader import load_models_module
    return load_models_module("ep_native")


def _case(rank, world, tmp):
    import json

    import torch.distributed as dist
    from peft import PeftModel
    from test_ep_list_sharded_load_gloo import _held, _load, _lora, _modules
    from test_ep_moe_families_gloo import FAMILIES

    from unsloth_models_loader import load_models_module

    build, tpn, epn = _modules()
    tpe = load_models_module("tp_env")
    base_dir, adapter_dir = os.path.join(tmp, "base"), os.path.join(tmp, "adapter")
    if rank == 0:
        source = build(FAMILIES["qwen3_moe"], lora = False)
        source.generation_config.pad_token_id = None
        source.save_pretrained(base_dir, safe_serialization = True)
        whole, lora = _load(base_dir), _lora
        if any(".experts.gate_up_proj" in k for k, _ in whole.named_parameters()):
            from test_ep_sharded_load_gloo import (
                _lora as lora,
            )  # transformers 5: 3-D stacked experts
        lora(whole).save_pretrained(adapter_dir)
        path = os.path.join(adapter_dir, "adapter_config.json")
        config = json.load(open(path))
        config["base_model_name_or_path"] = base_dir
        json.dump(config, open(path, "w"))
    dist.barrier()

    def from_pretrained(model_name, **kwargs):
        config = json.load(open(os.path.join(model_name, "adapter_config.json")))
        model = _load(config["base_model_name_or_path"])
        return PeftModel.from_pretrained(model, model_name, is_trainable = True, torch_device = "cpu")

    ids = torch.randint(0, 64, (2, 7), generator = torch.Generator().manual_seed(3))
    ref = from_pretrained(adapter_dir).eval()  # one process, whole model
    with torch.no_grad():
        want = ref(input_ids = ids, use_cache = False).logits
    os.environ["UNSLOTH_EP_SIZE"] = str(world)
    model = tpe.tensor_parallel_env_load(from_pretrained)(adapter_dir)
    out = {"file": epn.__file__, "tp_env": tpe.__file__}
    base = model.get_base_model()
    out["stats"] = dict(base.__dict__.get("_unsloth_tp_load_stats") or {})
    out["held"], out["full"] = _held(model), _held(ref)
    out["applied"] = epn.is_expert_parallel(model)
    model.eval()  # no get_peft_model / Trainer: the reload itself applied expert parallel
    with torch.no_grad():
        got = model(input_ids = ids, use_cache = False).logits
    out["max_diff"] = float((got - want).abs().max())
    out["expert_lora"] = sum(
        1 for k, _ in model.named_parameters() if ".experts." in k and "lora_" in k
    )
    out["left_meta"] = sum(1 for p in model.parameters() if p.is_meta)
    return out


def _worker(rank, world, tmp, case, kwargs):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = 60),
    )
    try:
        res = globals()[case](rank, world, tmp, **kwargs)
    except BaseException as exc:  # a rank must report, not vanish
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-3000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    try:
        dist.destroy_process_group()
    except Exception:
        pass


def _spawn(
    case,
    world = 2,
    **kwargs,
):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, tmp, case, kwargs)) for r in range(world)
        ]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 300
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


def _ok(results):
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:  # each arm imports its own tree
        assert r["file"].startswith(os.path.join(REPO, "unsloth")), (r["file"], REPO)
        assert r["tp_env"].startswith(os.path.join(REPO, "unsloth")), (r["tp_env"], REPO)


def test_adapter_reload_loads_only_this_ranks_experts_and_matches_one_process():
    results = _spawn("_case")
    _ok(results)
    for r in results:
        dense, experts = r["held"]
        full_dense, full_experts = r["full"]
        # main: every rank held every routed expert (sharded loading was off for an adapter)
        stats = r["stats"]
        assert (
            stats.get("remote_expert_tensors", 0) + stats.get("sharded_expert_stacks", 0) > 0
        ), stats
        assert r["expert_lora"] > 0, r
        assert dense == full_dense and experts * 2 == full_experts, (r["held"], r["full"])
        assert r["left_meta"] == 0, r
        assert r["applied"] and r["max_diff"] < 1e-5, r


def test_whole_adapter_reload_is_not_applied_at_load(tmp_path, monkeypatch):
    """Experts the load could not shard (4-bit blocks spanning experts): the reload stays whole and runs, as on
    main; apply_expert_parallel (and its refusal) waits for the Trainer."""
    from unsloth_models_loader import load_models_module

    tpe, epn = load_models_module("tp_env"), _epn()
    (tmp_path / "adapter_config.json").write_text("{}")
    model = torch.nn.Linear(2, 2)
    applied = []
    monkeypatch.setenv("UNSLOTH_EP_SIZE", "2")
    monkeypatch.setattr(epn, "ep_env_load", lambda fn, args, kwargs, sharded: fn(*args, **kwargs))
    monkeypatch.setattr(epn, "ep_env_apply", applied.append)
    loaded = tpe.tensor_parallel_env_load(lambda model_name, **kw: model)(str(tmp_path))
    assert loaded is model and applied == []
