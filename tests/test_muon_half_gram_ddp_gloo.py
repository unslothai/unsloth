# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DDP replicas step Muon identically with the half-Gram dispatch: a rank-local fallback (out of memory) or other
kernel numerics on one rank must not make replicas drift apart; the stand-in kernel differs numerically to expose it."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import datetime  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
import weakref  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

ROOT = str(Path(__file__).resolve().parents[1])
STEPS = 3


def _load(name, filename):
    path = os.path.join(ROOT, "unsloth", "optimizers", filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _split_gram(
    X,
    Y = None,
    alpha = 1.0,
    beta = 0.0,
):
    half = X.size(-1) // 2
    G = (
        torch.bmm(X[..., :half], X[..., :half].mT) + torch.bmm(X[..., half:], X[..., half:].mT)
    ).to(X.dtype)
    return G if Y is None else (alpha * G.float() + beta * Y.float()).to(X.dtype)


def _worker(rank, world, port, out, mode):
    try:
        torch.set_num_threads(2)
        os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
        os.environ.pop("UNSLOTH_MUON_HALF_GRAM", None)
        os.environ.pop("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_RESIDENT", None)
        if mode == "offload_auto":
            os.environ["UNSLOTH_OFFLOAD_OPTIMIZER_STATE_RESIDENT"] = "auto"
        import torch.distributed as dist

        dist.init_process_group(
            "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 60)
        )
        M = _load("_muon_hg_ddp", "muon.py")
        kernel = _load("_muon_hg_ddp_kernel", "muon_half_gram.py")
        # CPU tensors stand in for CUDA ones on a measured card; small matrices qualify.
        M._on_cuda = lambda Y: True
        M._capturing = lambda device: False
        if mode == "fp32_big":
            M._graph_device = lambda device: True
            M._capturing_on = lambda device: False
            M._GRAPH_MAX_TOTAL_BYTES = 1024
        if mode == "mixed_cards" and rank == 1:
            # A smaller card's stack cap: one matrix per stack where rank 0 batches same-shaped weights.
            M._stack_bytes = lambda device: 1
        M._half_gram_kernel = lambda: None if M._HALF_GRAM_BROKEN else kernel
        M._HALF_GRAM_MIN_ROWS = (("A100", 8),)
        M._HALF_GRAM_ROWS_BY_DEVICE.clear()
        torch.cuda.get_device_name = lambda index = None: "NVIDIA A100-SXM4-40GB"
        torch.cuda.current_device = lambda: 0
        torch.version.hip = None
        calls = [0]
        failing = {"oom_once": 1, "oom_probe": 2}.get(mode, 0)

        def gram(
            X,
            Y = None,
            **kwargs,
        ):
            calls[0] += 1
            if rank == 1 and calls[0] <= failing:
                raise torch.cuda.OutOfMemoryError("injected: this rank only")
            if mode in ("broken_later", "two_optimizers") and rank == 1 and calls[0] == 3:
                raise RuntimeError("injected: compile failure on the second stack, this rank only")
            return _split_gram(X, Y, **kwargs)

        kernel.sym_gram = gram
        pinned = []
        # No autotuner: "tiles" pins config = rank, "tiles_unknown" gives -rank (unknown on rank 1), else 0.
        tiles = {"tiles": rank, "tiles_locked": rank, "tiles_unknown": -rank}.get(mode, 0)
        if mode == "tiles_locked" and rank == 1:
            # Another (overlapping) group already relies on rank 1's tiles for this stack: no re-pin, cuBLAS here.
            M._HALF_GRAM_LOCKED.add(
                (16, 16, 1, True)
            )  # another stack with 16 rows shares the epilogue entry
        M._half_gram_config = lambda kernel, key: tiles
        M._pin_half_gram_config = lambda kernel, key, index: pinned.append(index) or True
        torch.manual_seed(0)
        layer = torch.nn.Linear(48, 16, bias = False)
        if mode in ("offload_auto", "offload_even"):
            same = torch.nn.Linear(16, 16, bias = False)
            layer = torch.nn.Sequential(
                layer,
                same,
                torch.nn.Linear(16, 16, bias = False),
                torch.nn.Linear(16, 16, bias = False),
            )
        if mode in ("broken_later", "two_optimizers", "late_grad"):
            layer = torch.nn.Sequential(layer, torch.nn.Linear(16, 16, bias = False))
        if mode == "mixed_cards":
            layer = torch.nn.Sequential(
                layer, torch.nn.Linear(16, 16, bias = False), torch.nn.Linear(16, 16, bias = False)
            )
        if mode == "layouts":
            layer = torch.nn.Sequential(layer, *([torch.nn.Linear(16, 16, bias = False)] * rank))
        if mode == "dormant":
            # Same first-step stacks, but rank 0 alone holds a weight that is stepped later.
            layer = torch.nn.Sequential(
                layer, *([torch.nn.Linear(16, 24, bias = False)] * (1 - rank))
            )
        if mode == "layouts_late":
            # Layouts already differ on the first step; rank 0 then steps a new shape alone.
            extra = torch.nn.Linear(16, 16 if rank else 24, bias = False)
            layer = torch.nn.Sequential(layer, extra)
        model = (
            layer
            if mode in ("layouts", "layouts_late", "dormant", "no_ddp")
            else torch.nn.parallel.DistributedDataParallel(layer)
        )
        params = list(model.parameters())
        opts = []
        if mode == "two_optimizers":
            # The second optimizer's probe breaks rank 1's kernel after the first agreed: the first keeps it everywhere.
            opts.append(
                M.UnslothMuon(
                    [{"params": params[1:], "use_muon": True}], lr = 0.05, ns_dtype = torch.bfloat16
                )
            )
            params = params[:1]
        opt = M.UnslothMuon(
            [{"params": params, "use_muon": True}],
            lr = 0.05,
            ns_dtype = torch.bfloat16,
            distributed_ns = mode == "owned",
            process_group = dist.group.WORLD
            if mode in ("layouts", "layouts_late", "dormant")
            else None,
        )
        g = torch.Generator().manual_seed(
            100 + rank
        )  # different data per rank, DDP averages the gradients
        reduces = [0]
        if mode in ("offload_auto", "offload_even"):
            # UNSLOTH_OFFLOAD_OPTIMIZER_STATE: the real offloader steps each chunk on its own (CPU state stays put).
            S = _load("_muon_hg_ddp_offload", "state_offload.py")
            S._CHUNK_SAFE_MODULES = S._CHUNK_SAFE_MODULES + ("_muon_hg_ddp",)
            offloader = S._StateOffloader(opt, pin_memory = False, chunk_bytes = 1 << 30)
            opt.register_step_pre_hook(offloader._pre_step)
            opt.register_step_post_hook(offloader._post_step)
            opt._unsloth_state_offloader = offloader
            all_reduce = dist.all_reduce

            def counted(*args, **kwargs):
                reduces[0] += 1
                return all_reduce(*args, **kwargs)

            dist.all_reduce = counted
        if mode == "dead_proxy":

            class _Gone:
                pass

            gone = _Gone()
            _DEAD.append(weakref.proxy(gone))
            del gone
        for step in range(STEPS):
            opt.zero_grad()
            model(torch.randn(8, 48, generator = g)).square().mean().backward()
            if mode == "late_grad" and step == 0:
                params[1].grad = None
            if mode == "mixed_cards" and step == 0:
                params[2].grad = None
            if mode in ("layouts_late", "dormant") and step == 0 and rank == 0:
                params[1].grad = None
            opt.step()
            if mode == "offload_auto" and step == 0 and rank == 1:
                # The resident set this rank sized to its own free memory: one weight per chunk from now on.
                offloader.chunk_bytes = 1
            for other in opts:
                other.step()
        weight = next(model.parameters()).detach().clone()
        every = [torch.empty_like(weight) for _ in range(world)]
        dist.all_gather(every, weight)
        out.put(
            dict(
                rank = rank,
                same = all(torch.equal(w, every[0]) for w in every),
                calls = calls[0],
                reduces = reduces[0],
                triton = M._HALF_GRAM_CALLS["triton"],
                pinned = pinned,
                plans = [
                    (plan.failed, plan.static)
                    for plan in opt.__dict__.get("_muon_graphs", {}).values()
                ],
            )
        )
        dist.destroy_process_group()
    except Exception:
        out.put(dict(rank = rank, error = traceback.format_exc()))
        raise


_DEAD = []


def _spawn(world, mode):
    import torch.multiprocessing as mp

    sys.path.insert(0, ROOT)
    from tests._rendezvous_port import free_port

    out = mp.get_context("spawn").Queue()
    try:
        mp.start_processes(
            _worker,
            args = (world, free_port(), out, mode),
            nprocs = world,
            join = True,
            start_method = "spawn",
        )
    finally:
        rows = []
        while not out.empty():
            rows.append(out.get(timeout = 5))
        errors = [r["error"] for r in rows if "error" in r]
        assert not errors, errors
    assert len(rows) == world
    return sorted(rows, key = lambda r: r["rank"])


@pytest.fixture(autouse = True)
def _needs_triton(monkeypatch):
    pytest.importorskip("triton")
    # Owned stacks (distributed_ns) would take the Gram-space path; these tests pin the direct half-Gram.
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "0")
    if not torch.distributed.is_available():
        pytest.skip("torch.distributed unavailable")


def test_replicas_agree_and_keep_the_half_gram():
    """First step is cuBLAS (verdicts come at its end); later steps take the kernel on every rank."""
    rows = _spawn(2, "replicated")
    assert all(r["same"] for r in rows), rows
    assert all(r["triton"] == STEPS - 1 for r in rows), rows


def test_a_transient_probe_out_of_memory_retries_and_keeps_the_half_gram():
    rows = _spawn(2, "oom_once")
    assert all(r["same"] for r in rows), rows
    assert all(r["triton"] == STEPS - 1 for r in rows), rows


def test_one_rank_out_of_memory_turns_the_half_gram_down_on_every_rank():
    rows = _spawn(2, "oom_probe")
    assert all(r["same"] for r in rows), rows
    assert all(r["triton"] == 0 for r in rows), rows
    assert rows[0]["calls"] == 2 and rows[1]["calls"] == 2, rows


@pytest.mark.parametrize("mode", ["tiles", "tiles_unknown", "tiles_locked"])
def test_ranks_with_different_tiles_pin_one_or_take_cublas(mode):
    rows = _spawn(2, mode)
    assert all(r["same"] for r in rows), rows
    if mode == "tiles":
        assert all(r["triton"] == STEPS - 1 and r["pinned"] == [0, 0] for r in rows), rows
    else:
        assert all(r["triton"] == 0 and r["pinned"] == [] for r in rows), rows


@pytest.mark.parametrize("mode", ["layouts", "layouts_late", "no_ddp"])
def test_non_replicas_take_cublas_without_hanging(mode):
    rows = _spawn(2, mode)
    assert all(r["triton"] == 0 for r in rows), rows


def test_owned_newton_schulz_keeps_the_half_gram():
    """distributed_ns: one rank computes each stack and shares it, so the half-Gram stays on there."""
    rows = _spawn(2, "owned")
    assert all(r["same"] for r in rows), rows
    assert sum(r["triton"] for r in rows) >= 1, rows


def test_a_later_probe_breaking_the_kernel_on_one_rank_turns_every_stack_down():
    """Rank 1's kernel breaks on the second stack's probe, after the first stack probed fine: no rank keeps either."""
    rows = _spawn(2, "broken_later")
    assert all(r["same"] for r in rows), rows
    assert all(r["triton"] == 0 for r in rows), rows


def test_a_kernel_lost_in_another_optimizers_probe_keeps_earlier_agreements_on_every_rank():
    rows = _spawn(2, "two_optimizers")
    assert all(r["same"] for r in rows), rows
    assert rows[0]["triton"] == rows[1]["triton"] == STEPS - 1, rows


def test_a_dead_weakref_proxy_in_the_heap_does_not_break_the_ddp_lookup():
    rows = _spawn(2, "dead_proxy")
    assert all(r["same"] for r in rows), rows
    assert all(r["triton"] == STEPS - 1 for r in rows), rows


def test_float32_weights_over_the_graph_cap_keep_the_half_gram():
    rows = _spawn(2, "fp32_big")
    assert all(r["same"] for r in rows), rows
    assert all(r["plans"] == [(True, True)] for r in rows), rows
    assert all(r["triton"] == STEPS - 1 for r in rows), rows


def test_a_weight_first_stepped_later_joins_the_agreement():
    """The 16x16 weight has no grad on the first step: agreed at the second step's end, kernel on the third."""
    rows = _spawn(2, "late_grad")
    assert all(r["same"] for r in rows), rows
    assert all(r["triton"] == (STEPS - 1) + (STEPS - 2) for r in rows), rows


def test_replicas_with_other_stack_layouts_agree_on_a_later_weight_together():
    """Rank 0 batches the late weight into a new stack, rank 1 reuses an agreed single stack: both agree, no hang."""
    rows = _spawn(2, "mixed_cards")
    assert rows[0]["triton"] == STEPS - 1, rows
    assert rows[1]["triton"] == 3 * (STEPS - 1), rows


def test_an_explicit_group_never_agrees_again_on_one_ranks_dormant_weight():
    rows = _spawn(2, "dormant")
    assert all(r["triton"] == STEPS - 1 for r in rows), rows


def test_state_offload_with_per_rank_chunks_takes_cublas_without_hanging():
    """UNSLOTH_OFFLOAD_OPTIMIZER_STATE_RESIDENT=auto: after the first steps each rank chunks the step by its own free
    memory, so rank 1 steps the three 16x16 weights one at a time while rank 0 stacks them. Agreeing per chunk paired
    different collectives (a hang); the replicas stay on cuBLAS instead and stay equal."""
    rows = _spawn(2, "offload_auto")
    assert all(r["same"] for r in rows), rows
    assert all(r["triton"] == 0 and r["reduces"] == 0 for r in rows), rows


def test_state_offload_with_even_chunks_keeps_the_half_gram():
    """Default resident setting: every rank chunks alike, the agreement and the half-Gram stay as without offload."""
    rows = _spawn(2, "offload_even")
    assert all(r["same"] for r in rows), rows
    assert all(r["triton"] > 0 for r in rows), rows
    assert rows[0]["reduces"] == rows[1]["reduces"] == 1, rows
