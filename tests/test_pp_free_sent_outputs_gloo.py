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
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pp_native_gloo import (  # noqa: E402
    LLAMA,
    QWEN3,
    _enable_reentrant_gc,
    _free_port,
    _torch_pipelining_error,
    batch,
    build,
    ppn,
)

ARCHS = {"llama": LLAMA, "qwen3": QWEN3}


def _instrument():
    from torch.distributed.pipelining import PipelineStage

    state = {"tracked": {}, "held": 0, "kept_bytes": 0}
    send, backward = PipelineStage.get_fwd_send_ops, PipelineStage.backward_one_chunk

    def pending(self):
        # Chunks whose backward has not run: fwd_cache (torch 2.10 - 2.14) or _forward_chunk_states (2.15).
        cache = self.__dict__.get("fwd_cache")
        return self.__dict__.get("_forward_chunk_states", {}) if cache is None else cache

    def get_fwd_send_ops(self, fwd_chunk_id):
        entry = pending(self)[fwd_chunk_id]
        outputs = entry[0] if isinstance(entry, tuple) else entry.live_outputs
        state["tracked"][(self.stage_index, fwd_chunk_id)] = [
            t.untyped_storage() for t in outputs if isinstance(t, torch.Tensor) and t.dim() > 0
        ]
        return send(self, fwd_chunk_id)

    def backward_one_chunk(self, bwd_chunk_id, *args, **kwargs):
        live = 0
        for (k, chunk), storages in state["tracked"].items():
            if chunk in pending(self) and k == self.stage_index:
                for s in storages:
                    # One reference is ours: more means a tensor still holds the data.
                    if torch._C._storage_Use_Count(s._cdata) > 1:
                        live += s.nbytes()
                    state["kept_bytes"] = max(state["kept_bytes"], s.nbytes())
        state["held"] = max(state["held"], live)
        return backward(self, bwd_chunk_id, *args, **kwargs)

    PipelineStage.get_fwd_send_ops = get_fwd_send_ops
    PipelineStage.backward_one_chunk = backward_one_chunk

    def restore():
        PipelineStage.get_fwd_send_ops, PipelineStage.backward_one_chunk = send, backward

    return state, restore


def _arm(
    world,
    arch,
    schedule,
    n_mb,
    gc,
    free,
    steps = 2,
):
    from torch.distributed.device_mesh import init_device_mesh

    os.environ["UNSLOTH_PP_FREE_SENT_OUTPUTS"] = "1" if free else "0"
    model = build(ARCHS[arch])
    ids, labels = batch(model, bsz = 8, seq = 16)
    if gc:
        _enable_reentrant_gc(model)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("pp",))
    pp = ppn.apply_pipeline_parallel(model, mesh["pp"], n_microbatches = n_mb, schedule = schedule)
    state, restore = _instrument()
    before = dict(ppn.PP_FREE_SENT_STATS)
    params = pp.parameters()
    opt = torch.optim.AdamW(params, lr = 1e-2, foreach = False)
    losses, grads = [], []
    try:
        for _ in range(steps):
            losses.append(float(pp.step(ids, labels)))
            grads.append(
                {
                    n: p.grad.detach().clone()
                    for n, p in model.named_parameters()
                    if p.grad is not None
                }
            )
            opt.step()
            opt.zero_grad(set_to_none = True)
    finally:
        restore()
    stage_classes = sorted(
        {
            type(s).__name__
            for sched in pp._shapes.values()
            for s in getattr(sched, "_stages", None) or [sched._stage]
        }
    )
    return {
        "losses": losses,
        "grads": grads,
        "held": state["held"],
        "output_bytes": state["kept_bytes"],
        "freed": ppn.PP_FREE_SENT_STATS["freed"] - before["freed"],
        "freed_bytes": ppn.PP_FREE_SENT_STATS["bytes"] - before["bytes"],
        "is_last": pp.is_last,
        "stage_classes": stage_classes,
    }


def _recv_buffer_bytes(pp):
    seen, total = set(), 0
    for schedule in pp._shapes.values():
        for stage in getattr(schedule, "_stages", None) or [getattr(schedule, "_stage", None)]:
            if stage is None:
                continue
            for infos in (
                *stage.args_recv_info.values(),
                *getattr(stage, "grad_recv_info", {}).values(),
            ):
                for info in infos:
                    # torch 2.10 first-stage inputs are _RootArgPlaceholder (no buffer).
                    buf = getattr(info, "buffer", None)
                    if buf is not None and buf.untyped_storage().data_ptr() not in seen:
                        seen.add(buf.untyped_storage().data_ptr())
                        total += buf.untyped_storage().nbytes()
    return total


def _shapes_arm(world, cap):
    from torch.distributed.device_mesh import init_device_mesh

    model = build(LLAMA)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("pp",))
    pp = ppn.apply_pipeline_parallel(model, mesh["pp"], n_microbatches = 4, schedule = "1f1b")
    pp.config.max_cached_shapes = cap
    rows = []
    for seq in (16, 24, 32, 16, 24, 32):
        ids, labels = batch(model, bsz = 8, seq = seq)
        loss = float(pp.step(ids, labels))
        grads = {
            n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
        }
        for p in model.parameters():
            p.grad = None
        built = [k for k, v in pp._shapes.items() if not isinstance(v, ppn._DroppedSchedule)]
        rows.append(
            dict(
                seq = seq,
                loss = loss,
                grads = grads,
                held = _recv_buffer_bytes(pp),
                built = len(built),
                keys = len(pp._shapes),
            )
        )
    return rows


def _worker(rank, world, port, tmp, kwargs):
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
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 180)
    )
    try:
        if kwargs.pop("case", None) == "shapes":
            res = {cap: _shapes_arm(world, cap) for cap in (4, 1)}
        else:
            res = {free: _arm(world, free = free, **kwargs) for free in (False, True)}
        torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    finally:
        dist.destroy_process_group()


def _spawn(world = 2, **kwargs):
    if _torch_pipelining_error():
        pytest.skip(_torch_pipelining_error())
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, tmp, kwargs)) for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        codes = [p.exitcode for p in procs]
        assert codes == [0] * world, f"rank exit codes {codes}"
        return [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(world)
        ]


@pytest.mark.parametrize(
    "arch, schedule, gc",
    [
        ("llama", "gpipe", False),
        ("llama", "1f1b", False),
        ("qwen3", "1f1b", True),
        ("qwen3", "interleaved1f1b", False),
    ],
)
def test_pp2_freed_sent_outputs_bit_identical(arch, schedule, gc):
    n_mb = 4
    results = _spawn(arch = arch, schedule = schedule, n_mb = n_mb, gc = gc)
    for rank, res in enumerate(results):
        kept, freed = res[False], res[True]
        assert kept["losses"] == freed["losses"], (rank, kept["losses"], freed["losses"])
        for step, (a, b) in enumerate(zip(kept["grads"], freed["grads"])):
            assert a.keys() == b.keys() and a, (rank, step)
            for name in a:
                assert torch.equal(a[name], b[name]), (rank, step, name)
        assert kept["freed"] == 0 and "_FreeingStage" not in kept["stage_classes"], kept
    first = results[0]
    kept, freed = first[False], first[True]
    print(
        f"{arch} {schedule} gc={gc}: rank 0 sent outputs live at a backward: kept {kept['held']} B, "
        f"freed {freed['held']} B; outputs freed {freed['freed']} ({freed['freed_bytes']} B)"
    )
    if schedule == "interleaved1f1b" or not ppn._torch_keeps_sent_outputs():
        # Multi-stage schedules, and torch >= 2.15 (frees sent outputs itself): torch's own stage.
        assert freed["freed"] == 0 and "_FreeingStage" not in freed["stage_classes"], freed
        if schedule != "interleaved1f1b":
            assert kept["output_bytes"] > 0 and kept["held"] == freed["held"] == 0, (kept, freed)
        return
    assert "_FreeingStage" in freed["stage_classes"], freed["stage_classes"]
    assert freed["freed"] == 2 * n_mb, freed["freed"]
    assert freed["freed_bytes"] == 2 * n_mb * kept["output_bytes"], (
        freed["freed_bytes"],
        kept["output_bytes"],
    )
    assert kept["held"] >= kept["output_bytes"] > 0
    assert freed["held"] == 0, freed["held"]


def test_pp2_variable_length_keeps_one_built_schedule():
    results = _spawn(case = "shapes")
    for rank, res in enumerate(results):
        four, one = res[4], res[1]
        for a, b in zip(four, one):
            assert a["loss"] == b["loss"] and a["grads"].keys() == b["grads"].keys(), (
                rank,
                a["seq"],
            )
            for name in a["grads"]:
                assert torch.equal(a["grads"][name], b["grads"][name]), (rank, a["seq"], name)
        assert [r["built"] for r in one] == [1] * 6 and one[-1]["keys"] == 3, one
        assert [r["built"] for r in four] == [1, 2, 3, 3, 3, 3], four
        print(
            f"rank {rank}: recv buffers held cap 4 {[r['held'] for r in four]} B, cap 1 {[r['held'] for r in one]} B"
        )
        if max(r["held"] for r in four) == 0:
            continue  # torch >= 2.15 allocates receive buffers just in time: none held between steps
        assert max(r["held"] for r in one) < max(r["held"] for r in four)
        for r in one:
            assert r["held"] * 32 == one[2]["held"] * r["seq"], one


def _fake_layout(monkeypatch, native_release):
    """A PipelineStage without fwd_cache (torch 2.15 layout), optionally with release_fwd_send_outputs."""
    from torch.distributed.pipelining import PipelineStage

    ppn._torch_keeps_sent_outputs.cache_clear()
    if native_release:
        monkeypatch.setattr(
            PipelineStage, "release_fwd_send_outputs", lambda self, i: None, raising = False
        )
    else:
        for cls in PipelineStage.__mro__:
            if "release_fwd_send_outputs" in cls.__dict__:
                monkeypatch.delattr(cls, "release_fwd_send_outputs")
        # __init__s that no longer create fwd_cache.
        for cls in PipelineStage.__mro__:
            code = getattr(cls.__dict__.get("__init__"), "__code__", None)
            if code is not None and "fwd_cache" in code.co_names:
                monkeypatch.setattr(cls, "__init__", lambda self, *a, **k: None)


@pytest.mark.parametrize("native_release", [True, False])
def test_stage_without_fwd_cache_keeps_torch_stage(monkeypatch, native_release):
    """torch 2.15 removed PipelineStage.fwd_cache (and frees sent outputs itself): GPipe / 1F1B training stages
    fall back to torch's own PipelineStage instead of _FreeingStage."""
    from torch.distributed.pipelining import PipelineStage, Schedule1F1B, ScheduleGPipe

    _fake_layout(monkeypatch, native_release)
    try:
        for cls in (ScheduleGPipe, Schedule1F1B):
            assert ppn._stage_class(False, True, cls) is PipelineStage
    finally:
        monkeypatch.undo()
        ppn._torch_keeps_sent_outputs.cache_clear()
    if ppn._torch_keeps_sent_outputs():  # this torch's own layout (2.10 - 2.14) still frees
        assert ppn._stage_class(False, True, Schedule1F1B).__name__ == "_FreeingStage"


def test_freeing_stage_without_fwd_cache_sends_unchanged(monkeypatch):
    """A _FreeingStage on a stage with no fwd_cache returns torch's send ops untouched (no AttributeError)."""
    from torch.distributed.pipelining import PipelineStage

    ops = [types.SimpleNamespace(tensor = torch.ones(2, 3))]
    monkeypatch.setattr(PipelineStage, "get_fwd_send_ops", lambda self, i: ops)
    stage = object.__new__(ppn._freeing_stage_class())
    stage._has_backward = True
    assert stage.get_fwd_send_ops(0) is ops
    assert torch.equal(ops[0].tensor, torch.ones(2, 3))
