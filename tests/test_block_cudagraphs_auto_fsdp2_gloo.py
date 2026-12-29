# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import gc
import multiprocessing
import os
import sys
import weakref

import pytest

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.util  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not dist.is_available() or not dist.is_gloo_available(),
    reason = "two gloo ranks over TCP localhost",
)

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DIR = os.path.join(_REPO, "unsloth", "models")
_STEPS = 8
_ALL_REDUCE = dist.all_reduce


def _fully_shard():
    try:
        from torch.distributed.fsdp import fully_shard
    except Exception:
        from torch.distributed._composable.fsdp import fully_shard
    return fully_shard


def _load(name = "_ublock_compile_cg_auto_fsdp2"):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_DIR, "_block_compile.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _free_port():
    sys.path.insert(0, _REPO)
    from tests._rendezvous_port import free_port
    return free_port()


class _LooksCuda:
    is_cuda = True


def _stub(bc):
    bc._CUDAGRAPH_MODE = "auto"
    bc._auto_platform_reason = lambda: None
    bc._auto_is_cuda = lambda hs: True
    static = bc._auto_static_reason
    bc._auto_static_reason = lambda layer, hs: static(layer, _LooksCuda())
    bc._AUTO_DDP_RECHECK = 1
    return bc


class _Stack(torch.nn.Module):
    def __init__(self, layer_cls):
        super().__init__()
        torch.manual_seed(0)
        self.layers = torch.nn.ModuleList([layer_cls(), layer_cls()])

    def forward(self, h):
        kwargs = self.__dict__.get("block_kwargs") or {}
        for layer in self.layers:
            h = layer(h, **kwargs)
        return h


def _scenario(
    bc,
    rank,
    name,
    steps = _STEPS,
    host = 3e-3,
    gpu = 1e-3,
    lengths = None,
    sync_every = 1,
    before = None,
    why = None,
    enroll = True,
    group = "mesh",
    prelude = None,
):
    bc._CUDAGRAPH_STATE = bc._new_cudagraph_state()
    calls, releases, keeps = [], [], []
    votes = [0]

    def release_spy():
        releases.append(True)
        bc._CUDAGRAPH_STATE["release"] = "done"

    bc._release_graph_pool = release_spy

    def all_reduce_spy(*args, **kwargs):
        if sys._getframe(1).f_globals.get("__name__") == bc.__name__:
            votes[0] += 1
        return _ALL_REDUCE(*args, **kwargs)

    dist.all_reduce = all_reduce_spy

    def fake_compile(fn, **kwargs):
        tag = "graphs" if kwargs.get("options", {}).get("triton.cudagraphs") else "plain"

        def run(*args, **kw):
            calls.append(tag)
            return fn(*args, **kw)

        return run

    torch.compile = fake_compile
    bc._auto_time = lambda call, device: (call(), host, gpu)
    torch.cuda.mem_get_info = lambda device = None: (40 * 2**30, 80 * 2**30)

    class AutoDecoderLayer(torch.nn.Module):
        """A frozen weight plus a rank-1 adapter: LoRA, so no "full finetuning" rule."""

        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8).requires_grad_(False)
            self.lora_A = torch.nn.Linear(8, 1, bias = False)
            self.lora_B = torch.nn.Linear(1, 8, bias = False)

        def forward(self, hidden_states, **kwargs):
            return self.proj(hidden_states) + self.lora_B(self.lora_A(hidden_states))

    AutoDecoderLayer.__name__ = f"{name}_AutoDecoderLayer"  # block discovery reads the suffix
    bc._wrap(AutoDecoderLayer, dict(bc._COMPILE_OPTIONS))
    stack = _Stack(AutoDecoderLayer).train()
    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh("cpu", (dist.get_world_size(),))
    fully_shard = _fully_shard()
    for layer in stack.layers:
        fully_shard(layer, mesh = mesh)
    fully_shard(stack, mesh = mesh)
    if enroll:
        bc._auto_fsdp2_enroll(
            stack,
            mesh.get_group() if group == "mesh" else None,
            why = why,
            keep = keeps.append,
        )
    votes[0] = 0
    if prelude is not None:
        prelude(stack)
    tags, schedules = [], []
    try:
        for i in range(steps):
            if before is not None:
                before(i, stack, AutoDecoderLayer)
            calls.clear()
            length = lengths[i] if lengths else 16
            synced = sync_every <= 1 or i % sync_every == sync_every - 1
            stack.set_requires_gradient_sync(synced)
            stack(torch.randn(2, length, 8, requires_grad = True)).sum().backward()
            tags.append(list(calls))
            session = bc._CUDAGRAPH_STATE["auto"]["ddp"]
            schedules.append(None if not session else (session["count"], session["done"]))
    finally:
        dist.all_reduce = _ALL_REDUCE
    auto = bc._CUDAGRAPH_STATE["auto"]
    session = auto["ddp"]
    return {
        "steps": tags,
        "schedules": schedules,
        "phase": auto["phase"],
        "why": auto["why"],
        "off": bc._CUDAGRAPH_STATE["off"],
        "votes": votes[0],
        "releases": len(releases),
        "keeps": keeps,
        "hooks": sum(
            h in (bc._auto_fsdp2_pre_forward, bc._auto_fsdp2_post_forward)
            for h in [*stack._forward_pre_hooks.values(), *stack._forward_hooks.values()]
        ),
        "active": None if not session else session["active"],
        "kind": None if not session else session.get("kind"),
    }


def _graphs_from(s):
    return next((i for i, step in enumerate(s["steps"]) if "graphs" in step), None)


def _all_plain(s):
    return all("graphs" not in step for step in s["steps"])


class _Keep:
    """Like fsdp2_native._BlockWeightKeep: lives in the model and knows its blocks."""

    def __init__(self, model):
        self.blocks, self.calls = list(model.modules()), []
        model.__dict__["_unsloth_block_graph_keep"] = self

    def arm(self, on):
        self.calls.append(on)


def _run_deleted(rank, res, bc):
    """Three models of one process, one after the other, as after `del model` in a notebook or an RL script."""
    from torch.distributed.device_mesh import init_device_mesh

    mesh, fully_shard = init_device_mesh("cpu", (dist.get_world_size(),)), _fully_shard()
    models = []
    for _ in range(3):
        bc._CUDAGRAPH_STATE = bc._new_cudagraph_state()
        # The root holds parameters of its own, as a model with embeddings and a head does.
        model = torch.nn.Sequential(torch.nn.Embedding(16, 8), torch.nn.Linear(8, 16))
        fully_shard(model[1], mesh = mesh)
        fully_shard(model, mesh = mesh)
        keep = _Keep(model)
        bc._auto_fsdp2_enroll(model, mesh.get_group(), keep = keep.arm)
        session = bc._AUTO_DDP_SESSIONS[model]
        bc._keep_gathered(session, True)
        synced = [bc._fsdp2_grad_sync(session)]
        model.set_requires_gradient_sync(False)
        synced.append(bc._fsdp2_grad_sync(session))
        res["deleted_live"] = (keep.calls, synced)
        models.append(weakref.ref(model))
        del model, keep, session
    gc.collect()
    res["deleted"] = [model() is None for model in models]


def _run_opt_out(rank, res):
    os.environ["UNSLOTH_BLOCK_CUDAGRAPHS_FSDP2"] = "0"
    bc = _stub(_load("_ublock_compile_cg_auto_fsdp2_off"))
    os.environ.pop("UNSLOTH_BLOCK_CUDAGRAPHS_FSDP2")
    res["opt_out"] = _scenario(bc, rank, "opt_out")


def _run_main(rank, res, bc):
    res["not_enrolled"] = _scenario(bc, rank, "not_enrolled", enroll = False)
    res["agree_on"] = _scenario(bc, rank, "agree_on")
    res["one_gpu_bound"] = _scenario(
        bc,
        rank,
        "one_gpu_bound",
        host = 3e-3 if rank == 0 else 1e-3,
        gpu = 1e-3 if rank == 0 else 2e-3,
    )
    res["one_shape_change"] = _scenario(
        bc,
        rank,
        "one_shape_change",
        lengths = [16] * _STEPS if rank == 0 else [16, 16, 24] + [16] * 5,
    )
    res["bucketed_switch"] = _scenario(
        bc, rank, "bucketed_switch", steps = 12, lengths = [64] * 4 + [80, 64] * 4
    )
    res["local_reason"] = _scenario(
        bc, rank, "local_reason", why = "FSDP2 CPU offload" if rank == 1 else None
    )
    res["two_d_mesh"] = _scenario(
        bc, rank, "two_d_mesh", group = None, why = "FSDP2 over a multi-dimensional mesh"
    )

    def lag(i, stack, layer_cls):
        if rank == 1:
            time.sleep(0.05)

    warmup = bc._AUTO_WARMUP_PASSES
    bc._AUTO_WARMUP_PASSES = warmup if rank == 0 else warmup + 2
    res["ga_skewed"] = _scenario(bc, rank, "ga_skewed", steps = 12, sync_every = 4, before = lag)
    bc._AUTO_WARMUP_PASSES = warmup

    def prelude(stack):
        stack.eval()
        with torch.no_grad():
            stack(torch.randn(2, 16, 8))
        stack.train()
        with torch.no_grad():
            stack(torch.randn(2, 16, 8))

    res["no_grad_first"] = _scenario(bc, rank, "no_grad_first", prelude = prelude)

    cap = bc._CUDAGRAPH_MAX_SHAPES
    bc._CUDAGRAPH_MAX_SHAPES = 1
    res["late_veto"] = _scenario(
        bc, rank, "late_veto", steps = 12, lengths = [16] * 12 if rank == 0 else [16] * 6 + [24] * 6
    )
    bc._CUDAGRAPH_MAX_SHAPES = cap

    def cp(i, stack, layer_cls):
        if rank == 1 and i == 6:
            sys.modules["unsloth.context_parallel"] = types.SimpleNamespace(
                get_cp_manager = lambda: object()
            )

    res["late_context_parallel"] = _scenario(bc, rank, "late_context_parallel", steps = 12, before = cp)
    sys.modules.pop("unsloth.context_parallel", None)

    def packed(i, stack, layer_cls):
        if rank == 1 and i == 6:
            stack.__dict__["block_kwargs"] = {"packed_seq_lengths": torch.tensor([8, 8])}

    res["late_packed"] = _scenario(bc, rank, "late_packed", steps = 12, before = packed)

    def again(where):
        def patch(i, stack, layer_cls):
            if i != 6 or rank not in where:
                return
            assert len(bc._layers(stack)) == 2
            looks, supported = torch.cuda.is_available, bc._torch_supported
            torch.cuda.is_available = bc._torch_supported = lambda: True
            try:
                bc.patch_block_compile(stack)
            finally:
                torch.cuda.is_available, bc._torch_supported = looks, supported

        return patch

    for name, where in (("again_everywhere", (0, 1)), ("again_on_rank0", (0,))):
        res[name] = _scenario(bc, rank, name, steps = 14, before = again(where))


def _run_packed(rank, res, bc):
    """Packed rows padded to a bucket: every rank has its own row lengths and document counts, also after the switch."""
    world = dist.get_world_size()
    dispatch = sys.modules.get(bc._DISPATCH_MODULE)
    sys.modules[bc._DISPATCH_MODULE] = types.SimpleNamespace(
        packed_row_static = lambda cu: cu.numel() > 2
    )
    # 12 steps of two shapes, then lengths this rank alone sees (they start in the first graphed steps of its peers).
    lengths = [[64, 80], [96, 64], [80, 112], [112, 96]][rank] * 6 + [128 + 32 * rank, 64] * 4

    def row(
        i,
        stack,
        docs = None,
    ):
        docs = docs or (4 if (i + rank) % 2 else 8)
        cu = torch.linspace(0, lengths[i], docs + 1).to(torch.int32)
        stack.__dict__["block_kwargs"] = {bc._PACKED_BLOCK_KWARG: (cu, torch.empty(lengths[i]))}

    def static(i, stack, layer_cls):
        row(i, stack)

    def one_rank_loses_the_layout(i, stack, layer_cls):
        row(i, stack, docs = 1 if rank == world - 1 and i >= 16 else None)

    def run(name, before = static):
        res[name] = _scenario(bc, rank, name, steps = 20, lengths = lengths, before = before)

    class UnslothSFTTrainer:
        pass

    class UnslothDPOTrainer:
        pass

    sft, dpo = UnslothSFTTrainer(), UnslothDPOTrainer()
    left, watched = bc._forwards_left, bc._SHORT_RUN_PASSES
    try:
        bc._TRAINER[0] = weakref.ref(dpo)
        run("packed_by_dpo")
        bc._TRAINER[0] = weakref.ref(sft)
        run("static")
        run("late_unstatic", one_rank_loses_the_layout)
        bc._SHORT_RUN_PASSES = 8
        if rank == world - 1:
            bc._forwards_left = lambda: 3
        run("one_rank_too_short")
        bc._forwards_left = left
        bc._AUTO_DIST_PACKED = False
        run("opt_out")
    finally:
        bc._forwards_left, bc._SHORT_RUN_PASSES, bc._AUTO_DIST_PACKED = left, watched, True
        bc._TRAINER[0] = None
        sys.modules.pop(bc._DISPATCH_MODULE)
        if dispatch is not None:
            sys.modules[bc._DISPATCH_MODULE] = dispatch


def _worker(rank, world, port, out, packed):
    for key in [k for k in os.environ if k.startswith("UNSLOTH_")]:
        os.environ.pop(key)
    os.environ["UNSLOTH_BLOCK_CUDAGRAPHS"] = "auto"
    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
    import datetime

    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 30)
    )
    try:
        res = {}
        if packed:
            _run_packed(rank, res, _stub(_load()))
        else:
            _run_opt_out(rank, res)
            bc = _stub(_load())
            res["default_fsdp2"] = bool(bc._AUTO_FSDP2)
            _run_main(rank, res, bc)
            _run_deleted(rank, res, bc)
        dist.barrier()
        out.put({"rank": rank, **res})
    except Exception as e:  # pragma: no cover
        import traceback
        out.put({"rank": rank, "error": f"{e!r}\n{traceback.format_exc()}"})
    finally:
        dist.destroy_process_group()


_RESULTS = {}


def _results(packed = False, world = 2):
    key = (packed, world)
    if key not in _RESULTS:
        import torch.multiprocessing as mp

        ctx = mp.get_context("spawn")
        out = ctx.Queue()
        mp.start_processes(
            _worker,
            args = (world, _free_port(), out, packed),
            nprocs = world,
            join = True,
            start_method = "spawn",
        )
        _RESULTS[key] = {r["rank"]: r for r in (out.get(timeout = 60) for _ in range(world))}
    results = _RESULTS[key]
    errors = {rank: r["error"] for rank, r in results.items() if "error" in r}
    assert not errors, errors
    assert sorted(results) == list(range(world))
    return results


def test_fsdp2_agreement_is_on_by_default():
    for r in _results().values():
        assert r["default_fsdp2"] is True, r


def test_opt_out_fsdp2_keeps_graphs_off_without_any_collective():
    for r in _results().values():
        s = r["opt_out"]
        assert s["phase"] == "off" and s["why"] == "distributed, not DDP", s
        assert _all_plain(s) and s["votes"] == 0 and s["hooks"] == 0 and s["keeps"] == [], s


def test_fsdp2_without_enrollment_keeps_graphs_off():
    for r in _results().values():
        s = r["not_enrolled"]
        assert s["phase"] == "off" and s["why"] == "distributed, not DDP", s
        assert _all_plain(s) and s["votes"] == 0, s


def test_fsdp2_ranks_turn_graphs_on_together_and_hold_gathered_weights_from_then():
    r = _results()
    s0, s1 = r[0]["agree_on"], r[1]["agree_on"]
    for s in (s0, s1):
        assert s["kind"] == "FSDP2" and s["hooks"] == 2, s
        assert s["phase"] == "on" and s["why"] is None and s["off"] is None, s
        first = _graphs_from(s)
        assert first is not None and first > 0, s
        assert all(step == ["graphs", "graphs"] for step in s["steps"][first:]), s
        assert all(step == ["plain", "plain"] for step in s["steps"][:first]), s
        assert s["keeps"] == [True], s
        assert s["votes"] > 0 and s["active"] == 0, s
    assert s0["steps"] == s1["steps"], (s0, s1)


def test_one_gpu_bound_rank_keeps_graphs_off_everywhere_under_fsdp2():
    r = _results()
    s0, s1 = r[0]["one_gpu_bound"], r[1]["one_gpu_bound"]
    assert s1["phase"] == "off" and s1["why"].startswith("GPU-bound"), s1
    assert s0["phase"] == "off" and s0["why"].startswith("rank 1"), s0
    for s in (s0, s1):
        assert _all_plain(s) and s["keeps"] == [], s


def test_shape_change_on_one_rank_keeps_graphs_off_everywhere_under_fsdp2():
    r = _results()
    s0, s1 = r[0]["one_shape_change"], r[1]["one_shape_change"]
    assert s1["phase"] == "off" and s1["why"] == "batch shape changed", s1
    assert s0["phase"] == "off" and s0["why"].startswith("rank 1"), s0
    for s in (s0, s1):
        assert _all_plain(s), s


def test_bucketed_lengths_at_the_fsdp2_switch_keep_graphs_on():
    r = _results()
    s0, s1 = r[0]["bucketed_switch"], r[1]["bucketed_switch"]
    for s in (s0, s1):
        assert s["phase"] == "on" and s["off"] is None and _graphs_from(s) is not None, s
    assert s0["steps"] == s1["steps"], (s0["steps"], s1["steps"])


def test_layout_reason_on_one_rank_keeps_graphs_off_everywhere():
    r = _results()
    s0, s1 = r[0]["local_reason"], r[1]["local_reason"]
    assert s1["why"] == "FSDP2 CPU offload", s1
    assert s0["why"].startswith("rank 1"), s0
    for s in (s0, s1):
        assert s["phase"] == "off" and _all_plain(s) and s["keeps"] == [], s
        assert s["votes"] == 1, s


def test_multi_dimensional_mesh_keeps_graphs_off_with_no_hook():
    for r in _results().values():
        s = r["two_d_mesh"]
        assert s["phase"] == "off" and s["why"] == "FSDP2 over a multi-dimensional mesh", s
        assert _all_plain(s) and s["votes"] == 0 and s["hooks"] == 0, s


def test_gradient_accumulation_votes_only_on_synced_micro_batches():
    r = _results()
    s0, s1 = r[0]["ga_skewed"], r[1]["ga_skewed"]
    first = _graphs_from(s0)
    assert first is not None and first % 4 == 3, s0
    assert s0["steps"] == s1["steps"], (s0["steps"], s1["steps"])
    assert s0["schedules"] == s1["schedules"], (s0, s1)
    assert [c for c, _ in s0["schedules"]] == [(i + 1) // 4 for i in range(12)], s0


def test_eval_and_no_grad_forwards_do_not_vote():
    r = _results()
    s0, s1 = r[0]["no_grad_first"], r[1]["no_grad_first"]
    for s in (s0, s1):
        assert s["phase"] == "on" and s["off"] is None and _graphs_from(s) is not None, s
        assert s["schedules"][0][0] == 1, s
        assert s["active"] == 0, s
    assert s0["steps"] == s1["steps"], (s0, s1)
    assert s0["schedules"] == s1["schedules"] and s0["votes"] == s1["votes"] > 0, (s0, s1)


@pytest.mark.parametrize("name", ["late_veto", "late_context_parallel", "late_packed"])
def test_late_veto_on_one_rank_turns_fsdp2_graphs_off_and_frees_held_weights(name):
    r = _results()
    s0, s1 = r[0][name], r[1][name]
    for s in (s0, s1):
        first = _graphs_from(s)
        assert first is not None and first < 6, s
        assert s["off"] is not None, s
        assert all("graphs" not in step for step in s["steps"][-3:]), s
        assert s["releases"] >= 1, s
        assert s["keeps"] == [True, False], s


@pytest.mark.parametrize(
    "release, pending, freed",
    [("done", True, True), ("kept", True, False), ("kept", False, True), (None, False, False)],
)
def test_held_weights_stay_while_a_graphed_backward_is_pending(
    release, pending, freed, monkeypatch
):
    # A foreign region in the tree leaves release "kept" without checking pending backwards.
    bc = _load("_ublock_compile_cg_auto_fsdp2_pending")
    calls = []
    session = {"kept": True, "keep": calls.append}
    bc._CUDAGRAPH_STATE["auto"]["ddp"] = session
    bc._CUDAGRAPH_STATE["off"] = "ddp"
    bc._CUDAGRAPH_STATE["release"] = release
    monkeypatch.setattr(bc, "_release_graph_pool", lambda: None)
    monkeypatch.setattr(bc, "_graphed_backward_pending", lambda: pending, raising = False)
    bc._after_graphs_off(torch.nn.Linear(1, 1))
    assert calls == ([False] if freed else []), calls
    assert session["kept"] is (not freed)


@pytest.mark.parametrize("world", [2, 4])
def test_packed_rows_of_any_length_get_graphs_on_every_rank_together(world):
    r = _results(True, world)
    runs = [r[rank]["static"] for rank in range(world)]
    for s in runs:
        assert s["phase"] == "on" and s["why"] is None and s["off"] is None, s
        first = _graphs_from(s)
        assert 0 < first < 12, s  # every rank still has two new shapes to record
        assert all(step == ["graphs", "graphs"] for step in s["steps"][first:]), s
        assert s["steps"] == runs[0]["steps"] and s["votes"] == runs[0]["votes"] > 0, runs


@pytest.mark.parametrize("world", [2, 4])
def test_one_rank_without_a_static_packed_row_ends_graphs_everywhere(world):
    r = _results(True, world)
    runs = [r[rank]["late_unstatic"] for rank in range(world)]
    assert runs[-1]["why"] == "packed / padding-free rows under FSDP2", runs[-1]
    for s in runs:
        assert "graphs" in s["steps"][15] and s["off"] == "ddp", s
        assert all("graphs" not in step for step in s["steps"][17:]), s


@pytest.mark.parametrize("world", [2, 4])
def test_one_rank_that_cannot_pay_for_packed_graphs_keeps_them_off_everywhere(world):
    r = _results(True, world)
    runs = [r[rank]["one_rank_too_short"] for rank in range(world)]
    for s in runs:
        assert s["phase"] == "off" and _all_plain(s) and len(s["steps"]) == 20, s
    assert [s["why"] for s in runs[:-1]] == [f"rank {world - 1}: graphs off there"] * (
        world - 1
    ), runs


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("name", ["opt_out", "packed_by_dpo"])
def test_packed_rows_stay_plain_when_opted_out_or_packed_by_dpo(world, name):
    r = _results(True, world)
    for rank in range(world):
        s = r[rank][name]
        assert s["phase"] == "off" and _all_plain(s), s
        assert (
            s["why"] == "packed / padding-free rows under FSDP2" or "graphs off there" in s["why"]
        ), s


def test_a_deleted_model_is_freed():
    for rank in (0, 1):
        r = _results()[rank]
        assert r["deleted"] == [True, True, True], r["deleted"]
        assert r["deleted_live"] == ([True], [True, False]), r["deleted_live"]


@pytest.mark.parametrize("name", ["again_everywhere", "again_on_rank0"])
def test_blocks_compiled_again_mid_run_keep_their_graphs(name):
    ranks = [_results()[rank][name] for rank in (0, 1)]
    for s in ranks:
        assert s["phase"] == "on" and s["why"] is None and s["off"] is None, s
        first = _graphs_from(s)
        assert first is not None and first < 6, s
        assert all(step == ["graphs", "graphs"] for step in s["steps"][first:]), s
    assert ranks[0]["votes"] == ranks[1]["votes"] > 0, ranks
