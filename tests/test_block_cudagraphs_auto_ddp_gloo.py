# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Block CUDA graphs auto mode under DDP (gloo, world 2, CPU). By default every rank probes alone, then the
ranks agree with one all_reduce in a grad-synced DDP forward (the hook is attached when the DDP wrapper
is built, so a rank-local first forward cannot shift it), so graphs go on in the same forward on every
rank or on none. A veto on one rank (GPU-bound, a shape change, a block outside the DDP module,
context parallel, a runtime fallback after graphs went on) turns graphs off everywhere; DDP.join() (no vote and no count
inside the window, so uneven inputs leave the schedule aligned), a rank that never finishes probing and
a probe started before the process group keep them off. Outside a
DDP forward a process group still keeps graphs off. Compile, timing and the CUDA checks are stubbed as
in test_block_cudagraphs_auto.py."""

import multiprocessing
import os
import sys
import weakref

import pytest

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import contextlib  # noqa: E402
import importlib.util  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not dist.is_available() or not dist.is_gloo_available(),
    reason = "two gloo ranks over TCP localhost",
)

_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "models"
)
_STEPS = 8


def _load(name = "_ublock_compile_cg_auto_ddp"):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_DIR, "_block_compile.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _free_port():
    from tests._rendezvous_port import free_port
    return free_port()


class _LooksCuda:
    is_cuda = True


class _Stack(torch.nn.Module):
    def __init__(self, layer_cls):
        super().__init__()
        torch.manual_seed(0)
        self.layers = torch.nn.ModuleList([layer_cls(), layer_cls()])
        self.__dict__["extra"] = None  # a block outside the module tree, not a submodule

    def forward(self, h):
        kwargs = self.__dict__.get("block_kwargs") or {}
        for layer in self.layers:
            h = layer(h, **kwargs)
        if self.__dict__["extra"] is not None:
            h = self.__dict__["extra"](h)
        return h


def _scenario(
    bc,
    rank,
    name,
    steps = _STEPS,
    host = 3e-3,
    gpu = 1e-3,
    lengths = None,
    ddp = True,
    sync_every = 1,
    before = None,
    join = False,
    single_steps = 0,
    prelude = None,
    windows = None,
):
    """Returns per-step block call tags and the final auto phase/why; prelude runs after the DDP
    wrap; windows swaps the loop for (context factory, steps) pairs recording votes/schedule."""
    bc._CUDAGRAPH_STATE = bc._new_cudagraph_state()
    calls = []
    releases = []
    votes = [0]
    reduces = [0]

    def release_spy():
        releases.append(True)
        bc._CUDAGRAPH_STATE["release"] = "done"

    bc._release_graph_pool = release_spy

    def all_reduce_spy(*args, **kwargs):
        # Every all_reduce (DDP.join() issues its own); votes = the ones Unsloth's module issues.
        reduces[0] += 1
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

    def fake_time(call, device):
        return call(), host, gpu

    bc._auto_time = fake_time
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
    single = []
    if single_steps:
        # The same model trained in one process before the process group is visible.
        real = dist.is_initialized
        dist.is_initialized = lambda: False
        try:
            for _ in range(single_steps):
                calls.clear()
                stack(torch.randn(2, 16, 8, requires_grad = True)).sum().backward()
                single.append(list(calls))
        finally:
            dist.is_initialized = real
    model = torch.nn.parallel.DistributedDataParallel(stack) if ddp else stack
    votes[0] = reduces[0] = 0
    if prelude is not None:
        prelude(model, stack)
    tags = []

    def step(i):
        if before is not None:
            before(i, stack, AutoDecoderLayer)
        calls.clear()
        length = lengths[i] if lengths else 16
        x = torch.randn(2, length, 8, requires_grad = True)
        accumulate = ddp and sync_every > 1 and i % sync_every != sync_every - 1
        with model.no_sync() if accumulate else contextlib.nullcontext():
            model(x).sum().backward()
        tags.append(list(calls))

    marks = []

    def mark():
        session = bc._CUDAGRAPH_STATE["auto"]["ddp"]
        schedule = (session["count"], session["next"], session["done"]) if session else None
        marks.append({"votes": votes[0], "schedule": schedule, "steps": len(tags)})

    if windows is None:
        with model.join() if join else contextlib.nullcontext():
            for i in range(steps):
                step(i)
    else:
        i = 0
        for context, n in windows:
            mark()
            with context(model):
                for _ in range(n):
                    step(i)
                    i += 1
        mark()
    auto = bc._CUDAGRAPH_STATE["auto"]
    return {
        "single": single,
        "steps": tags,
        "phase": auto["phase"],
        "why": auto["why"],
        "off": bc._CUDAGRAPH_STATE["off"],
        "votes": votes[0],
        "all_reduces": reduces[0],
        "releases": len(releases),
        "marks": marks,
        "hooks": len(stack._forward_pre_hooks)
        + (len(model._forward_pre_hooks) if model is not stack else 0),
    }


def _graphs_from(s):
    return next((i for i, step in enumerate(s["steps"]) if "graphs" in step), None)


_ALL_REDUCE = dist.all_reduce


def _stub(bc):
    bc._CUDAGRAPH_MODE = "auto"
    # CPU tensors: every static rule runs except "not a CUDA tensor" and the platform gate (torch < 2.13
    # or a ROCm build would turn graphs off before the DDP agreement this test is about).
    bc._auto_platform_reason = lambda: None
    bc._auto_is_cuda = lambda hs: True
    static = bc._auto_static_reason
    bc._auto_static_reason = lambda layer, hs: static(layer, _LooksCuda())
    bc._AUTO_DDP_RECHECK = 1
    return bc


def _run_default_off(rank, res):
    os.environ["UNSLOTH_BLOCK_CUDAGRAPHS_DDP"] = "0"
    bc = _stub(_load("_ublock_compile_cg_auto_ddp_default"))
    os.environ.pop("UNSLOTH_BLOCK_CUDAGRAPHS_DDP")
    res["default_off"] = _scenario(bc, rank, "default_off")
    res["default_off"]["init_patched"] = bool(
        getattr(
            torch.nn.parallel.DistributedDataParallel.__init__, "_unsloth_block_ddp_enroll", False
        )
    )


def _run_eval_first(rank, res, bc):
    # Rank 0 alone runs an eval forward through the DDP wrapper before training (no buffers, so DDP
    # itself issues no collective there); its first wrapped block call comes a forward early.
    def prelude(model, stack):
        if rank == 0:
            model.eval()
            with torch.no_grad():
                model(torch.randn(2, 16, 8))
            model.train()

    res["eval_first"] = _scenario(bc, rank, "eval_first", prelude = prelude)


def _run_nosync_first(rank, res, bc):
    def prelude(model, stack):
        if rank == 0:
            with model.no_sync():
                model(torch.randn(2, 16, 8, requires_grad = True)).sum().backward()

    res["nosync_first"] = _scenario(bc, rank, "nosync_first", prelude = prelude)


def _run_join_active(rank, res, bc):
    # Graphs on, uneven DDP.join() (rank 0: 3 inputs, rank 1: none), then synced, join off.
    bc._AUTO_DDP_RECHECK = 64
    res["join_active"] = _scenario(
        bc,
        rank,
        "join_active",
        steps = 12,
        windows = [
            (lambda model: contextlib.nullcontext(), 6),
            (lambda model: model.join(), 3 if rank == 0 else 0),
            (lambda model: model.join(enable = False), 6),
        ],
    )
    bc._AUTO_DDP_RECHECK = 1


class _UserLinear(torch.nn.Linear):
    """torch 2.13.0 compiles no frame for .compile(fullgraph = True) on a torch.nn module itself and raises;
    a module with its own forward compiles on every version."""

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight, self.bias)


def _run_compiled(rank, res, bc):
    # A user torch.compile of the wrapped module (no Unsloth blocks inside, so its session refuses
    # graphs): compiled after an eager step, before any step, fullgraph off, and a compiled function
    # calling ddp.module directly. The agreement hook on the DDP wrapper stays eager (no graph
    # break, no collective in a graph) and every rank must keep the same vote schedule.
    _real_compile = torch.compile
    votes = [0]

    def all_reduce_spy(*args, **kwargs):
        if sys._getframe(1).f_globals.get("__name__") == bc.__name__:
            votes[0] += 1
        return _ALL_REDUCE(*args, **kwargs)

    dist.all_reduce = all_reduce_spy
    from torch._dynamo.utils import counters

    def train(model, call = None):
        x = torch.randn(4, 8, requires_grad = True)
        ((call or model)(x)).sum().backward()

    for name, eager_first, fullgraph, direct in (
        ("after_eager", True, True, False),
        ("before_any", False, True, False),
        ("graph_break_free", False, False, False),
        ("direct_module", True, True, True),
    ):
        torch._dynamo.reset()
        counters.clear()
        torch.manual_seed(0)
        model = torch.nn.parallel.DistributedDataParallel(_UserLinear(8, 8))
        session = bc._AUTO_DDP_SESSIONS.get(model)
        if eager_first:
            train(model)
        votes[0] = 0
        error = None
        try:
            if direct:
                fn = _real_compile(lambda x: model.module(x), backend = "eager", fullgraph = True)
                train(model, fn)
            model.module.compile(backend = "eager", fullgraph = fullgraph, dynamic = True)
            for _ in range(3):
                train(model)
        except Exception as e:
            error = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
        res[name] = {
            "error": error,
            "votes": votes[0],
            "graph_breaks": sum(counters["graph_break"].values()),
            "schedule": (session["count"], session["next"], session["done"]) if session else None,
        }
    dist.all_reduce = _ALL_REDUCE


def _run_rank_local(rank, res, bc):
    # Rank 1 compiles ddp.module; rank 0 cannot allocate while voting; collectives must match.
    votes = [0]

    def all_reduce_spy(*args, **kwargs):
        if sys._getframe(1).f_globals.get("__name__") == bc.__name__:
            votes[0] += 1
        return _ALL_REDUCE(*args, **kwargs)

    def failing(real):
        def alloc(*args, **kwargs):
            if sys._getframe(1).f_code.co_name == "_auto_ddp_agree":
                raise torch.OutOfMemoryError("vote allocation failed on this rank only")
            return real(*args, **kwargs)

        return alloc

    names = ("tensor", "zeros", "empty", "full", "ones")
    real = {n: getattr(torch, n) for n in names}
    dist.all_reduce = all_reduce_spy
    try:
        for name in ("one_rank_compiled", "one_rank_vote_alloc_fails"):
            torch._dynamo.reset()
            votes[0] = 0
            model = torch.nn.parallel.DistributedDataParallel(_UserLinear(8, 8, bias = False))
            session = bc._AUTO_DDP_SESSIONS.get(model)
            if name == "one_rank_compiled" and rank == 1:
                model.module.compile(backend = "eager", fullgraph = True)
            if name == "one_rank_vote_alloc_fails" and rank == 0:
                for n in names:
                    setattr(torch, n, failing(real[n]))
            grads, error = [], None
            try:
                for step in range(3):
                    model.module.weight.grad = None
                    model(torch.full((4, 8), rank + 1.0)).sum().backward()
                    grads.append(model.module.weight.grad.sum().item())
            except Exception as e:
                error = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
            finally:
                for n in names:
                    setattr(torch, n, real[n])
            res[name] = {
                "error": error,
                "grads": grads,
                "votes": votes[0],
                "schedule": (session["count"], session["next"], session["done"])
                if session
                else None,
            }
    finally:
        dist.all_reduce = _ALL_REDUCE


def _worker(
    rank,
    world,
    port,
    out,
    group = "main",
):
    # CI may set UNSLOTH_COMPILE_DISABLE=1 or graphs on; UNSLOTH_ vars cleared before import.
    for key in [k for k in os.environ if k.startswith("UNSLOTH_")]:
        os.environ.pop(key)
    os.environ["UNSLOTH_BLOCK_CUDAGRAPHS"] = "auto"
    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
    import datetime

    # A desynchronised collective fails at this timeout instead of hanging the test.
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 20)
    )
    try:
        res = {}
        if group == "main":
            _run_default_off(rank, res)
        assert "UNSLOTH_BLOCK_CUDAGRAPHS_DDP" not in os.environ
        bc = _stub(_load())
        res["default_ddp"] = bool(bc._AUTO_DDP)
        if group == "eval_first":
            _run_eval_first(rank, res, bc)
        elif group == "nosync_first":
            _run_nosync_first(rank, res, bc)
        elif group == "join_active":
            _run_join_active(rank, res, bc)
        elif group == "compiled":
            _run_compiled(rank, res, bc)
        elif group == "rank_local":
            _run_rank_local(rank, res, bc)
        elif group == "packed":
            _run_packed(rank, res, bc)
        else:
            _run_main(rank, res, bc)
        dist.barrier()
        out.put({"rank": rank, **res})
    except Exception as e:  # pragma: no cover - reported to the parent
        import traceback
        out.put({"rank": rank, "error": f"{e!r}\n{traceback.format_exc()}"})
    finally:
        dist.destroy_process_group()


def _run_main(rank, res, bc):
    res["no_ddp"] = _scenario(bc, rank, "no_ddp", ddp = False)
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

    # Rank 1 is ready two forward passes later and runs behind inside each no_sync() window.
    def lag(i, stack, layer_cls):
        if rank == 1:
            time.sleep(0.15)

    warmup = bc._AUTO_WARMUP_PASSES
    bc._AUTO_WARMUP_PASSES = warmup if rank == 0 else warmup + 2
    res["skewed_ready"] = _scenario(bc, rank, "skewed_ready", steps = 12, sync_every = 4, before = lag)
    bc._AUTO_WARMUP_PASSES = warmup

    # After graphs are on, rank 1 alone falls back (a new batch shape over the cap).
    cap = bc._CUDAGRAPH_MAX_SHAPES
    bc._CUDAGRAPH_MAX_SHAPES = 1
    res["late_veto"] = _scenario(
        bc,
        rank,
        "late_veto",
        steps = 12,
        lengths = [16] * 12 if rank == 0 else [16] * 6 + [24] * 6,
    )
    bc._CUDAGRAPH_MAX_SHAPES = cap

    def packed(i, stack, layer_cls):
        if rank == 1 and i == 6:
            stack.__dict__["block_kwargs"] = {"packed_seq_lengths": torch.tensor([8, 8])}

    res["late_packed"] = _scenario(bc, rank, "late_packed", steps = 12, before = packed)

    # After graphs are on, rank 1's forward also calls a block outside the DDP module.
    def outside(i, stack, layer_cls):
        if rank == 1 and i == 6:
            stack.__dict__["extra"] = layer_cls().train()

    res["late_outside_block"] = _scenario(bc, rank, "late_outside_block", steps = 12, before = outside)

    # After graphs are on, rank 1 enters context parallel.
    def cp(i, stack, layer_cls):
        if rank == 1 and i == 6:
            sys.modules["unsloth.context_parallel"] = types.SimpleNamespace(
                get_cp_manager = lambda: object()
            )

    res["late_context_parallel"] = _scenario(bc, rank, "late_context_parallel", steps = 12, before = cp)
    sys.modules.pop("unsloth.context_parallel", None)

    # Rank 0 probed and turned graphs on in one process before the process group was visible.
    res["pg_after_probe"] = _scenario(
        bc, rank, "pg_after_probe", single_steps = 6 if rank == 0 else 0
    )

    # Uneven inputs under DDP.join(): no vote can be taken, so graphs stay off and nothing hangs.
    res["join"] = _scenario(bc, rank, "join", steps = 8 if rank == 0 else 6, join = True)

    # Rank 1 never finishes probing: the bounded probe turns graphs off on both.
    probes = bc._AUTO_DDP_MAX_PROBES if hasattr(bc, "_AUTO_DDP_MAX_PROBES") else None
    bc._AUTO_DDP_MAX_PROBES = 5
    bc._AUTO_WARMUP_PASSES = warmup if rank == 0 else 10**6
    res["never_ready"] = _scenario(bc, rank, "never_ready")
    bc._AUTO_WARMUP_PASSES = warmup
    if probes is not None:
        bc._AUTO_DDP_MAX_PROBES = probes

    # The int8 / FP8 LoRA base came back after a generate() and compiled the blocks again, on every rank or on one.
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


def _spawn(group, world):
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    mp.start_processes(
        _worker,
        args = (world, _free_port(), out, group),
        nprocs = world,
        join = True,
        start_method = "spawn",
    )
    results = {}
    for _ in range(world):
        r = out.get(timeout = 30)
        results[r["rank"]] = r
    return results


_RESULTS = {}


def _results(group = "main", world = 2):
    key = (group, world)
    if key not in _RESULTS:
        _RESULTS[key] = _spawn(group, world)
    results = _RESULTS[key]
    errors = {rank: r["error"] for rank, r in results.items() if "error" in r}
    assert not errors, errors
    assert sorted(results) == list(range(world))
    return results


def _all_plain(s):
    return all("graphs" not in step for step in s["steps"])


def test_ddp_agreement_is_on_by_default():
    for r in _results().values():
        assert r["default_ddp"] is True, r


def test_opt_out_ddp_keeps_graphs_off_without_any_collective():
    for r in _results().values():
        s = r["default_off"]
        assert s["phase"] == "off" and s["why"] == "distributed", s
        assert all(step == ["plain", "plain"] for step in s["steps"]), s
        assert s["all_reduces"] == 0 and s["hooks"] == 0 and not s["init_patched"], s


@pytest.mark.parametrize("group", ["eval_first", "nosync_first"])
def test_rank_local_first_forward_does_not_shift_enrollment(group):
    r = _results(group)
    s0, s1 = r[0][group], r[1][group]
    for s in (s0, s1):
        assert s["phase"] == "on" and s["off"] is None, s
        assert _graphs_from(s) is not None, s
    assert s0["steps"] == s1["steps"], (s0["steps"], s1["steps"])
    assert s0["votes"] == s1["votes"] > 0, (s0, s1)


def test_uneven_join_window_keeps_the_vote_schedule_aligned():
    r = _results("join_active")
    s0, s1 = r[0]["join_active"], r[1]["join_active"]
    for s in (s0, s1):
        _, before, inside, after = s["marks"]  # start, join entered, join left, end
        assert _graphs_from(s) is not None and _graphs_from(s) < 6, s  # on before the window
        assert before["schedule"] is not None and not before["schedule"][2], s
        assert inside["schedule"] == before["schedule"], s
        assert inside["votes"] == before["votes"], s
        assert after["votes"] > inside["votes"], s
        assert s["off"] is not None, s
        assert all("graphs" not in step for step in s["steps"][-3:]), s
    assert all("graphs" not in step for step in s0["steps"][6:9]), s0
    assert s0["marks"][2]["schedule"] == s1["marks"][2]["schedule"], (s0, s1)
    assert s0["marks"][3]["schedule"] == s1["marks"][3]["schedule"], (s0, s1)
    # Rank 1 had no input in the window: rank 0's join veto reaches it at the first vote after it.
    assert s0["why"] == "DDP join (uneven inputs)", s0
    assert s1["why"] == "rank 0: graphs off there", s1


def test_process_group_without_ddp_forward_keeps_graphs_off():
    for r in _results().values():
        s = r["no_ddp"]
        assert s["phase"] == "off" and s["why"] == "distributed, not DDP", s
        assert all(step == ["plain", "plain"] for step in s["steps"]), s


def test_ddp_ranks_turn_graphs_on_together():
    r = _results()
    s0, s1 = r[0]["agree_on"], r[1]["agree_on"]
    for s in (s0, s1):
        assert s["phase"] == "on" and s["why"] is None and s["off"] is None, s
        first = _graphs_from(s)
        assert first is not None, s
        assert all(step == ["graphs", "graphs"] for step in s["steps"][first:]), s
    assert s0["steps"] == s1["steps"], (s0, s1)


def test_ranks_ready_at_different_passes_switch_in_the_same_forward():
    r = _results()
    s0, s1 = r[0]["skewed_ready"], r[1]["skewed_ready"]
    assert _graphs_from(s0) is not None, s0
    # Same tags on every step: no forward where one rank replays graphs and the other runs plain.
    assert s0["steps"] == s1["steps"], (s0["steps"], s1["steps"])
    # The switch happens on a synced forward (every 4th), the only place the ranks vote.
    assert _graphs_from(s0) % 4 == 3, s0


def test_one_gpu_bound_rank_keeps_graphs_off_everywhere():
    r = _results()
    s0, s1 = r[0]["one_gpu_bound"], r[1]["one_gpu_bound"]
    assert s1["phase"] == "off" and s1["why"].startswith("GPU-bound"), s1
    assert s0["phase"] == "off" and s0["why"].startswith("rank 1"), s0
    for s in (s0, s1):
        assert _all_plain(s), s


def test_shape_change_on_one_rank_keeps_graphs_off_everywhere():
    r = _results()
    s0, s1 = r[0]["one_shape_change"], r[1]["one_shape_change"]
    assert s1["phase"] == "off" and s1["why"] == "batch shape changed", s1
    assert s0["phase"] == "off" and s0["why"].startswith("rank 1"), s0
    for s in (s0, s1):
        assert _all_plain(s), s


def test_bucketed_lengths_at_the_ddp_switch_keep_graphs_on():
    r = _results()
    s0, s1 = r[0]["bucketed_switch"], r[1]["bucketed_switch"]
    for s in (s0, s1):
        assert s["phase"] == "on" and s["why"] is None and s["off"] is None, s
        assert _graphs_from(s) is not None, s
    assert s0["steps"] == s1["steps"], (s0["steps"], s1["steps"])


@pytest.mark.parametrize(
    "name", ["late_veto", "late_outside_block", "late_context_parallel", "late_packed"]
)
def test_late_veto_on_one_rank_turns_graphs_off_everywhere(name):
    r = _results()
    s0, s1 = r[0][name], r[1][name]
    for s in (s0, s1):
        first = _graphs_from(s)
        assert first is not None and first < 6, s  # graphs were on before rank 1's veto
        assert s["off"] is not None, s
        assert all("graphs" not in step for step in s["steps"][-3:]), s
        assert s["releases"] >= 1, s  # the graph pool is released on the vetoing rank too


def test_probe_before_the_process_group_does_not_turn_graphs_on_under_ddp():
    r = _results()
    assert any("graphs" in step for step in r[0]["pg_after_probe"]["single"]), r[0][
        "pg_after_probe"
    ]
    for rank in (0, 1):
        s = r[rank]["pg_after_probe"]
        assert _all_plain(s), (rank, s)


def test_ddp_join_keeps_graphs_off_without_hanging():
    for r in _results().values():
        s = r["join"]
        assert s["why"] == "DDP join (uneven inputs)", s
        assert _all_plain(s), s


def test_rank_that_never_finishes_probing_keeps_graphs_off_everywhere():
    for r in _results().values():
        s = r["never_ready"]
        assert s["phase"] == "off", s
        assert "still probing" in (s["why"] or ""), s
        assert _all_plain(s), s


@pytest.mark.parametrize("name", ["after_eager", "before_any", "graph_break_free", "direct_module"])
def test_user_compile_of_the_ddp_module_keeps_one_vote_schedule(name):
    r = _results("compiled")
    s0, s1 = r[0][name], r[1][name]
    for s in (s0, s1):
        assert s["error"] is None, s
        assert s["graph_breaks"] == 0, s
        # The wrapper's hook runs eagerly around a compiled ddp.module: at most one vote, a veto
        # (no Unsloth blocks here, or a compiled module), then none; never a collective in a graph.
        assert s["votes"] <= 1, s
        assert s["schedule"] is not None and s["schedule"][2], s
    assert s0["votes"] == s1["votes"], (s0, s1)
    assert s0["schedule"] == s1["schedule"], (s0, s1)


@pytest.mark.parametrize("name", ["one_rank_compiled", "one_rank_vote_alloc_fails"])
def test_rank_local_compile_or_vote_failure_keeps_the_collectives_aligned(name):
    r = _results("rank_local")
    s0, s1 = r[0][name], r[1][name]
    for s in (s0, s1):
        assert s["error"] is None, (s0, s1)
        # 64 weights, each 4 rows of (1 + 2) / 2 ranks: DDP's gradient all_reduce ran in step.
        assert s["grads"] == [384.0] * 3, (s0, s1)
    assert s0["votes"] == s1["votes"] > 0, (s0, s1)
    assert s0["schedule"] == s1["schedule"], (s0, s1)


def test_late_packed_rows_are_vetoed_as_packed():
    r = _results()
    s = r[1]["late_packed"]
    assert s["why"] == "packed / padding-free rows under DDP", s["why"]


@pytest.mark.parametrize("world", [2, 4])
def test_packed_rows_of_any_length_get_graphs_on_every_rank_together(world):
    r = _results("packed", world)
    runs = [r[rank]["static"] for rank in range(world)]
    for s in runs:
        assert s["phase"] == "on" and s["why"] is None and s["off"] is None, s
        first = _graphs_from(s)
        assert 0 < first < 12, s  # every rank still has two new shapes to record
        assert all(step == ["graphs", "graphs"] for step in s["steps"][first:]), s
        assert s["steps"] == runs[0]["steps"] and s["votes"] == runs[0]["votes"] > 0, runs


@pytest.mark.parametrize("world", [2, 4])
def test_one_rank_without_a_static_packed_row_ends_graphs_everywhere(world):
    r = _results("packed", world)
    runs = [r[rank]["late_unstatic"] for rank in range(world)]
    assert runs[-1]["why"] == "packed / padding-free rows under DDP", runs[-1]
    for s in runs:
        assert "graphs" in s["steps"][15] and s["off"] == "ddp", s
        assert all("graphs" not in step for step in s["steps"][17:]), s


@pytest.mark.parametrize("world", [2, 4])
def test_one_rank_that_cannot_pay_for_packed_graphs_keeps_them_off_everywhere(world):
    r = _results("packed", world)
    runs = [r[rank]["one_rank_too_short"] for rank in range(world)]
    for s in runs:
        assert s["phase"] == "off" and _all_plain(s) and len(s["steps"]) == 20, s
    assert [s["why"] for s in runs[:-1]] == [f"rank {world - 1}: graphs off there"] * (
        world - 1
    ), runs


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("name", ["opt_out", "packed_by_dpo"])
def test_packed_rows_stay_plain_when_opted_out_or_packed_by_dpo(world, name):
    r = _results("packed", world)
    for rank in range(world):
        s = r[rank][name]
        assert s["phase"] == "off" and _all_plain(s), s
        assert (
            s["why"] == "packed / padding-free rows under DDP" or "graphs off there" in s["why"]
        ), s


@pytest.mark.parametrize("name", ["again_everywhere", "again_on_rank0"])
def test_blocks_compiled_again_mid_run_keep_their_graphs(name):
    ranks = [_results()[rank][name] for rank in (0, 1)]
    for s in ranks:
        assert s["phase"] == "on" and s["why"] is None and s["off"] is None, s
        first = _graphs_from(s)
        assert first is not None and first < 6, s
        assert all(step == ["graphs", "graphs"] for step in s["steps"][first:]), s
    assert ranks[0]["votes"] == ranks[1]["votes"] > 0, ranks
