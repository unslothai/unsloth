# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tensor parallel training over a tensor parallel vLLM engine's shards (models/tp_vllm.py), gloo CPU world of 2.

Each rank holds its attention / MLP weights the way vLLM does at tensor_parallel_size = 2: one fused qkv_proj and
gate_up_proj buffer of this rank's rows, o_proj / down_proj column shards. The projections' weights are views into
those buffers, tagged as unsloth_zoo's _get_vllm_state_dict tags them. apply_tensor_parallel must wrap the views
as they are (the DTensor locals share the buffers' storage, a write to a buffer is seen by training) and train
exactly like one process on the whole model."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_gloo import _check_parity, _free_port, _train  # noqa: E402
from test_tp_native_oracle import ARCHS, _batch, build, tpn  # noqa: E402

_ATTN = ("q_proj", "k_proj", "v_proj")
_MLP = ("gate_proj", "up_proj")


def _tag(t, dim, full, tp, ranks):
    t._unsloth_vllm_tp = (
        dim,
        tuple(full),
        tp,
        list(ranks),
    )  # unsloth_zoo.vllm_utils._tag_vllm_tp_view
    return t


def _as_vllm_views(
    model,
    rank,
    tp,
    wrong_dim = False,
):
    """Replace the decoder projections' weights (and column biases) by views of vLLM-layout per-rank buffers."""
    nn = torch.nn
    buffers = []
    for layer in tpn._decoder_layers(model)[1]:
        for owner, names, fused in (
            (layer.self_attn, _ATTN, "o_proj"),
            (layer.mlp, _MLP, "down_proj"),
        ):
            linears = [getattr(owner, n) for n in names]
            for what in ("weight", "bias"):
                if getattr(linears[0], what, None) is None:
                    continue
                full = [getattr(m, what).detach() for m in linears]
                buffer = torch.cat([w.chunk(tp, 0)[rank] for w in full], 0).contiguous()
                buffers.append(buffer)
                start = 0
                for m, w in zip(linears, full):
                    rows = w.shape[0] // tp
                    view = nn.Parameter(buffer[start : start + rows], requires_grad = False)
                    setattr(m, what, _tag(view, 0, w.shape, tp, range(tp)))
                    start += rows
            row = getattr(owner, fused)
            full = row.weight.detach()
            local = full.chunk(tp, 1)[rank].contiguous()
            buffers.append(local)
            row.weight = nn.Parameter(local, requires_grad = False)
            _tag(row.weight, 0 if wrong_dim else 1, full.shape, tp, range(tp))
    return buffers


def _peft(model, seed = 0):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed + 1)  # build()'s LoRA init
    config = LoraConfig(r = 4, lora_alpha = 8, target_modules = "all-linear", init_lora_weights = False)
    return get_peft_model(model, config).eval()


def _case_alias(rank, world, tmp, arch):
    from torch.distributed.device_mesh import init_device_mesh

    repo, overrides = ARCHS[arch]
    ref = build(repo, overrides)
    model = build(repo, overrides, lora = False)
    buffers = _as_vllm_views(model, rank, world)
    ptrs = {b.untyped_storage().data_ptr() for b in buffers}
    tagged = sum(1 for p in model.parameters() if getattr(p, "_unsloth_vllm_tp", None) is not None)
    model = _peft(model)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"])
    aliased, total, shapes = 0, 0, set()
    for region in model._unsloth_tp_plan.regions:
        for proj in region.projs:
            weight, base = tpn._weight(proj.module)
            for t in (weight, base.bias):
                if t is None or not tpn._is_dtensor(t):
                    continue
                total += 1
                local = t.to_local()
                aliased += local.untyped_storage().data_ptr() in ptrs
                if t.placements[0].is_shard():
                    shapes.add((tuple(t.shape), t.placements[0].dim, tuple(local.shape)))
    # A write to vLLM's buffer is what training reads next (no reload).
    q = tpn._weight(model._unsloth_tp_plan.regions[0].projs[0].module)[0]
    before = q.to_local().clone()
    buffers[0].mul_(2)
    write_through = bool(torch.equal(q.to_local(), before * 2))
    buffers[0].div_(2)
    ids = _batch(ref)
    ref_out = _train(ref, ids, 3, torch.nn.utils.clip_grad_norm_)
    tp_out = _train(model, ids, 3, tpn.tp_clip_grad_norm_)
    ref.save_pretrained(os.path.join(tmp, f"ref{rank}"))
    tpn.save_tp_adapter(model, os.path.join(tmp, "tp"))
    from safetensors.torch import load_file

    return {
        "ref": ref_out,
        "tp": tp_out,
        "aliased": aliased,
        "tagged": tagged,
        "total": total,
        "write_through": write_through,
        "shapes": shapes,
        "saved_ref": load_file(os.path.join(tmp, f"ref{rank}", "adapter_model.safetensors")),
        "saved_tp": load_file(os.path.join(tmp, "tp", "adapter_model.safetensors"))
        if rank == 0
        else None,
        "local_q": (tuple(q.to_local().shape), tuple(q.shape), q.placements[0].dim),
        "fsdp2_refused": "does not compose with Unsloth tensor parallelism",
    }


def _case_refusals(rank, world, tmp):
    from torch.distributed.device_mesh import init_device_mesh

    repo, overrides = ARCHS["llama"]
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    out = {}
    model = build(repo, overrides, lora = False)
    _as_vllm_views(model, rank, world, wrong_dim = True)  # o_proj / down_proj tagged as row shards
    try:
        tpn.apply_tensor_parallel(_peft(model), mesh["tp"])
    except ValueError as e:
        out["wrong_dim"] = str(e)
    model = build(repo, overrides, lora = False)
    _as_vllm_views(model, rank, world)
    for p in model.parameters():
        if getattr(p, "_unsloth_vllm_tp", None) is not None:
            dim, full, tp, ranks = p._unsloth_vllm_tp
            p._unsloth_vllm_tp = (dim, full, tp, [1, 0])
    try:
        tpn.apply_tensor_parallel(_peft(model), mesh["tp"])
    except ValueError as e:
        out["ranks"] = str(e)
    return out


CASES = {"alias": _case_alias, "refusals": _case_refusals}


def _worker(rank, world, port, case, tmp, kwargs):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    try:
        res = CASES[case](rank, world, tmp, **kwargs)
        torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    finally:
        dist.destroy_process_group()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _spawn(
    case,
    world = 2,
    **kwargs,
):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, case, tmp, kwargs))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        codes = [p.exitcode for p in procs]
        for p in procs:
            if p.is_alive():
                p.kill()
        assert codes == [0] * world, f"rank exit codes {codes}"
        return [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(world)
        ]


@pytest.mark.parametrize("arch", ["llama", "llama_bias", "qwen3"])
def test_tp2_trains_on_vllm_shard_views_without_a_copy(arch):
    results = _spawn("alias", 2, arch = arch)
    _check_parity(results, 2)
    for res in results:
        # Every sharded weight / column bias is vLLM's storage (7 projections per layer, plus the q / k / v and
        # gate / up biases when present); only the replicated row biases are not.
        assert res["tagged"] >= 7 and res["aliased"] == res["tagged"], (
            res["aliased"],
            res["tagged"],
        )
        assert res["write_through"]
        for full, dim, local in res["shapes"]:
            assert local[dim] * 2 == full[dim]


def test_tp2_refuses_views_the_plan_cannot_alias():
    for res in _spawn("refusals", 2):
        assert (
            "o_proj.base_layer.weight' holds (16, 8), not 1 / 2 of (16, 16)" in res["wrong_dim"]
        ), res
        assert "must be the training tp mesh" in res["ranks"], res


def test_adopt_refuses_a_view_split_on_the_other_dim():
    import importlib
    import types

    tp_vllm = importlib.import_module("unsloth.models.tp_vllm")
    linear = torch.nn.Linear(4, 4, bias = False)
    _tag(linear.weight, 0, (8, 4), 2, [0, 1])
    proj = types.SimpleNamespace(module = linear, style = tpn.ROWWISE, parts = (4,), name = "o_proj")
    plan = types.SimpleNamespace(
        regions = [types.SimpleNamespace(path = "layers.0.self_attn", projs = [proj])]
    )
    mesh = types.SimpleNamespace(size = lambda: 2)
    with pytest.raises(ValueError, match = "cannot alias vLLM's shard"):
        tp_vllm.adopt_vllm_tp_views(linear, plan, mesh)
    # A tagged view no projection of the plan takes is refused too.
    stray = types.SimpleNamespace(regions = [])
    with pytest.raises(ValueError, match = "does not shard"):
        tp_vllm.adopt_vllm_tp_views(linear, stray, mesh)
