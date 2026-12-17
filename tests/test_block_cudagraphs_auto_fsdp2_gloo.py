# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Block CUDA graphs auto mode under Unsloth's native FSDP2 (gloo, world 2, CPU). FSDP2 has no DDP wrapper,
so shard_model enrolls the FSDP2 root: a hook on the root votes with one all_reduce(MIN) on gradient-synced
training forwards (set_requires_gradient_sync), graphs go on in the same forward on every rank, and a veto on
one rank (GPU-bound, a shape change, a late fallback, a layout reason) turns them off everywhere. The gathered
block weights are held (one address for the graphs) only from the forward where graphs went on, and freed
again once graphs are off and the pool is released. UNSLOTH_BLOCK_CUDAGRAPHS_FSDP2=0 keeps graphs off with no
hook and no collective. Compile, timing and the CUDA checks are stubbed as in
test_block_cudagraphs_auto_ddp_gloo.py; the FSDP2 sharding, hooks and collectives are real."""

import multiprocessing
import os
import sys

import pytest

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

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
    """Per-step block call tags, the final auto phase/why, the votes Unsloth issued and the keep calls."""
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

    AutoDecoderLayer.__name__ = f"AutoDecoderLayer_{name}"
    bc._wrap(AutoDecoderLayer, dict(bc._COMPILE_OPTIONS))
    stack = _Stack(AutoDecoderLayer).train()
    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh("cpu", (2,))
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
        # Unsloth's hooks only (FSDP2 has its own pre-forward hook on the root).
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
    # A layout reason on one rank only (CPU offload, half gather, keep budget): a vote of 0 there.
    res["local_reason"] = _scenario(
        bc, rank, "local_reason", why = "FSDP2 CPU offload" if rank == 1 else None
    )
    # A mesh that is not one dimension over every rank (HSDP / tensor parallel): no hook, no vote.
    res["two_d_mesh"] = _scenario(
        bc, rank, "two_d_mesh", group = None, why = "FSDP2 over a multi-dimensional mesh"
    )

    # Gradient accumulation: votes only on the synced micro batch; rank 1 is ready two passes later.
    def lag(i, stack, layer_cls):
        if rank == 1:
            time.sleep(0.05)

    warmup = bc._AUTO_WARMUP_PASSES
    bc._AUTO_WARMUP_PASSES = warmup if rank == 0 else warmup + 2
    res["ga_skewed"] = _scenario(bc, rank, "ga_skewed", steps = 12, sync_every = 4, before = lag)
    bc._AUTO_WARMUP_PASSES = warmup

    # An eval forward and a no-grad scoring forward before training (each a collective FSDP2 forward on
    # every rank) are not training forwards: no vote, no count.
    def prelude(stack):
        stack.eval()
        with torch.no_grad():
            stack(torch.randn(2, 16, 8))
        stack.train()
        with torch.no_grad():
            stack(torch.randn(2, 16, 8))

    res["no_grad_first"] = _scenario(bc, rank, "no_grad_first", prelude = prelude)

    # After graphs are on, rank 1 alone falls back (a new batch shape over the cap).
    cap = bc._CUDAGRAPH_MAX_SHAPES
    bc._CUDAGRAPH_MAX_SHAPES = 1
    res["late_veto"] = _scenario(
        bc, rank, "late_veto", steps = 12, lengths = [16] * 12 if rank == 0 else [16] * 6 + [24] * 6
    )
    bc._CUDAGRAPH_MAX_SHAPES = cap

    # After graphs are on, rank 1 enters context parallel.
    def cp(i, stack, layer_cls):
        if rank == 1 and i == 6:
            sys.modules["unsloth.context_parallel"] = types.SimpleNamespace(
                get_cp_manager = lambda: object()
            )

    res["late_context_parallel"] = _scenario(bc, rank, "late_context_parallel", steps = 12, before = cp)
    sys.modules.pop("unsloth.context_parallel", None)

    # After graphs are on, rank 1 alone feeds packed rows.
    def packed(i, stack, layer_cls):
        if rank == 1 and i == 6:
            stack.__dict__["block_kwargs"] = {"packed_seq_lengths": torch.tensor([8, 8])}

    res["late_packed"] = _scenario(bc, rank, "late_packed", steps = 12, before = packed)


def _worker(rank, world, port, out):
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
        _run_opt_out(rank, res)
        bc = _stub(_load())
        res["default_fsdp2"] = bool(bc._AUTO_FSDP2)
        _run_main(rank, res, bc)
        dist.barrier()
        out.put({"rank": rank, **res})
    except Exception as e:  # pragma: no cover - reported to the parent
        import traceback
        out.put({"rank": rank, "error": f"{e!r}\n{traceback.format_exc()}"})
    finally:
        dist.destroy_process_group()


_RESULTS = {}


def _results():
    if not _RESULTS:
        import torch.multiprocessing as mp

        ctx = mp.get_context("spawn")
        out = ctx.Queue()
        mp.start_processes(
            _worker, args = (2, _free_port(), out), nprocs = 2, join = True, start_method = "spawn"
        )
        for _ in range(2):
            r = out.get(timeout = 60)
            _RESULTS[r["rank"]] = r
    errors = {rank: r["error"] for rank, r in _RESULTS.items() if "error" in r}
    assert not errors, errors
    assert sorted(_RESULTS) == [0, 1]
    return _RESULTS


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
        # Held only once graphs are on (at the switch), never freed while they stay on.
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
        assert s["votes"] == 1, s  # one vote, then the session is done: no further collective


def test_multi_dimensional_mesh_keeps_graphs_off_with_no_hook():
    for r in _results().values():
        s = r["two_d_mesh"]
        assert s["phase"] == "off" and s["why"] == "FSDP2 over a multi-dimensional mesh", s
        assert _all_plain(s) and s["votes"] == 0 and s["hooks"] == 0, s


def test_gradient_accumulation_votes_only_on_synced_micro_batches():
    r = _results()
    s0, s1 = r[0]["ga_skewed"], r[1]["ga_skewed"]
    first = _graphs_from(s0)
    assert first is not None and first % 4 == 3, s0  # the switch is a synced forward
    assert s0["steps"] == s1["steps"], (s0["steps"], s1["steps"])
    assert s0["schedules"] == s1["schedules"], (s0, s1)
    # The vote counter moves once per 4 micro batches.
    assert [c for c, _ in s0["schedules"]] == [(i + 1) // 4 for i in range(12)], s0


def test_eval_and_no_grad_forwards_do_not_vote():
    r = _results()
    s0, s1 = r[0]["no_grad_first"], r[1]["no_grad_first"]
    for s in (s0, s1):
        assert s["phase"] == "on" and s["off"] is None and _graphs_from(s) is not None, s
        assert s["schedules"][0][0] == 1, s  # the first training forward is the first count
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
        # Held at the switch, freed again once the pool is released.
        assert s["keeps"] == [True, False], s
