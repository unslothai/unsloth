# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_ep_moe_families_gloo as T  # noqa: E402

REPO = T.FAMILIES["qwen3_moe"]
FAMILIES = ("qwen3_moe", "inkling2_mini", "inkling2_small")


def _modules(family):
    if family == "qwen3_moe":
        build, tpn, epn = T._modules()
        return (lambda: T._build(build, REPO)), tpn, epn
    import test_tp_inkling2_gloo as ink

    tpn = ink._load("tp_native")
    return (lambda: ink.build(family == "inkling2_mini")), tpn, ink._load("ep_native")


def _two_adapters(make):
    model = make()
    config = model.peft_config["default"]
    model.add_adapter("other", type(config)(**{**config.to_dict(), "peft_type": config.peft_type}))
    g = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".other." in name and "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator = g) * 0.02)
    model.set_adapter("default")
    return model


def _case_late_adapter(rank, world, tmp, family):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.nn.parallel import DistributedDataParallel

    make, tpn, epn = _modules(family)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    ref = _two_adapters(make)
    ref.set_adapter("other")
    vocab = (
        getattr(tpn._text_config(ref), "unpadded_vocab_size", None)
        or tpn._text_config(ref).vocab_size
    )
    rows = [T._rows(vocab, r) for r in range(world)]
    n = sum(int((lab[:, 1:] != -100).sum()) for _, lab in rows)
    for ids, lab in rows:
        (T._sum_loss(ref, ids, lab) / n).backward()
    want = {k: p.grad.detach().clone() for k, p in ref.named_parameters() if p.grad is not None}

    model = _two_adapters(make)
    epn.apply_expert_parallel(model, mesh)
    tagged = [
        k
        for k, p in model.named_parameters()
        if getattr(p, epn._EP, None) is not None and ".other." in k
    ]
    frozen_at_shard = all(not p.requires_grad for k, p in model.named_parameters() if k in tagged)
    model.set_adapter("other")
    group = epn._mesh(model).get_group()
    ddp = DistributedDataParallel(model)
    (T._sum_loss(ddp, *rows[rank]) * world / n).backward()
    epn.ep_sync_expert_grads(model)
    listed = epn._lists().LIST

    def full(p):
        layout = getattr(p, epn._EP, None)
        if (
            layout is None or layout[0] == listed
        ):  # per-expert lists: this rank's experts under global names
            return p.grad
        return epn._gather_expert(p, group, p.grad)

    got = {k: full(p).detach().clone() for k, p in model.named_parameters() if p.grad is not None}
    dist.barrier()
    return {"got": got, "want": want, "tagged": tagged, "frozen_at_shard": frozen_at_shard}


def _case_state_dict_save(rank, world, tmp, family):
    import torch.distributed as dist
    from safetensors.torch import load_file
    from torch.distributed.device_mesh import init_device_mesh

    make, tpn, epn = _modules(family)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    ref = make()
    ref_dir = os.path.join(tmp, f"ref_{rank}")
    ref.save_pretrained(ref_dir)
    want = load_file(os.path.join(ref_dir, "adapter_model.safetensors"))

    model = make()
    epn.apply_expert_parallel(model, mesh)
    out = {"listed": bool(epn._lists().list_blocks(model))}
    local_dir = os.path.join(tmp, f"local_{rank}")
    try:
        model.save_pretrained(local_dir, state_dict = model.state_dict())
        got = load_file(os.path.join(local_dir, "adapter_model.safetensors"))
        out["refused"] = None
        out["wrong"] = sorted(k for k in want if k not in got or got[k].shape != want[k].shape)
    except NotImplementedError as exc:
        out["refused"] = str(exc)
    state = epn.ep_full_adapter_state_dict(model, dst = 0)
    gathered_dir = os.path.join(tmp, "gathered")
    if rank == 0:
        model.save_pretrained(gathered_dir, state_dict = state)
        got = load_file(os.path.join(gathered_dir, "adapter_model.safetensors"))
        out["gathered_keys_match"] = sorted(got) == sorted(want)
        out["gathered_worst"] = max(float((got[k] - want[k]).abs().max()) for k in want if k in got)
    dist.barrier()
    return out


def _case_gathered_save(rank, world, tmp, variant):
    """The Trainer's save must not be refused when gathered shapes equal local ones or experts are frozen."""
    import torch.distributed as dist
    from safetensors.torch import load_file
    from torch.distributed.device_mesh import init_device_mesh

    build, tpn, epn = T._modules()
    if variant == "attention_lora":
        make = lambda: build(REPO, target_modules = ["q_proj", "v_proj"]).train()
    else:
        os.environ["UNSLOTH_EP_ONE_EXPERT_SHARD"] = "0"
        make = lambda: T._build(build, REPO, overrides = {"num_experts": 2, "num_experts_per_tok": 2})
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    ref_dir = os.path.join(tmp, f"ref_{rank}")
    make().save_pretrained(ref_dir)
    want = load_file(os.path.join(ref_dir, "adapter_model.safetensors"))
    model = make()
    epn.apply_expert_parallel(model, mesh)
    state = epn.ep_full_adapter_state_dict(model, dst = 0)
    out = {}
    if rank == 0:
        model.save_pretrained(os.path.join(tmp, "gathered"), state_dict = state)
        got = load_file(os.path.join(tmp, "gathered", "adapter_model.safetensors"))
        out["keys_match"] = sorted(got) == sorted(want)
        out["worst"] = max(float((got[k] - want[k]).abs().max()) for k in want if k in got)
    dist.barrier()
    return out


def _worker(rank, world, tmp, case, family):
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
        timeout = datetime.timedelta(seconds = 300),
    )
    try:
        res = globals()[case](rank, world, tmp, family)
    except BaseException as exc:
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-4000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


def _spawn(
    case,
    family,
    world = 2,
):
    if family.startswith("inkling2"):
        pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, tmp, case, family)) for r in range(world)
        ]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 600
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
        assert all(r is not None and "error" not in r for r in out), out
        return out


@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_activated_after_sharding_gets_one_process_expert_grads(family):
    if family == "qwen3_moe":  # the Inkling families use one parameter per expert module
        from packaging.version import Version
        if Version(pytest.importorskip("peft").__version__) < Version("0.19"):
            pytest.skip("this PEFT allows one adapter with target_parameters")
    results = _spawn("_case_late_adapter", family)
    want = results[0]["want"]
    assert set().union(*(set(r["got"]) for r in results)) == set(want)
    for r in results:
        assert r["tagged"] and r["frozen_at_shard"], r["tagged"]
        got = r["got"]
        assert set(got) <= set(want), sorted(set(got) - set(want))[:6]
        assert any(k in r["tagged"] for k in got)
        for k in got:
            torch.testing.assert_close(got[k], want[k], rtol = 1e-5, atol = 1e-6, msg = k)


@pytest.mark.parametrize("family", FAMILIES)
def test_rank_local_state_dict_save_is_refused_and_gathered_one_saves(family):
    results = _spawn("_case_state_dict_save", family)
    for r in results:
        assert r["refused"] is not None and "expert parallel" in r["refused"], r
    assert results[0]["gathered_keys_match"] and results[0]["gathered_worst"] == 0, results[0]


@pytest.mark.parametrize("variant", ("attention_lora", "two_expert_slots"))
def test_gathered_state_dict_save_is_not_refused(variant):
    results = _spawn("_case_gathered_save", variant)
    assert results[0]["keys_match"] and results[0]["worst"] == 0, results[0]
