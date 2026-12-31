# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.


import datetime
import math
import multiprocessing
import os
import sys
import types

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
GIB = 1 << 30


def _free_port():
    from tests._rendezvous_port import free_port
    return free_port()


def _load(
    distributed = None,
    tensor_parallel = False,
    pipeline_parallel = False,
    context_parallel = 1,
    expert_parallel = False,
):
    sys.path.insert(0, HERE)
    import test_gc_skip_auto as T

    ns, _ = T._load()
    ns["__package__"] = "unsloth_s9stub.models"
    package = types.ModuleType("unsloth_s9stub")
    package.__path__ = []
    models = types.ModuleType("unsloth_s9stub.models")
    models.__path__ = []
    loader = types.ModuleType("unsloth_s9stub.models.loader_utils")
    if distributed is None:
        loader.is_distributed = lambda: int(os.environ.get("WORLD_SIZE", "1")) > 1
    else:
        loader.is_distributed = lambda: distributed
    tp = types.ModuleType("unsloth_s9stub.models.tp_native")
    tp.is_tensor_parallel = lambda model: tensor_parallel
    pp = types.ModuleType("unsloth_s9stub.models.pp_native")
    pp.is_pipeline_parallel = lambda model: pipeline_parallel
    import torch.distributed as dist

    peers = types.SimpleNamespace(get_group = lambda: dist.group.WORLD)

    def stage_of(model):
        if not pipeline_parallel:
            return None
        if isinstance(pipeline_parallel, str):
            return types.SimpleNamespace(
                schedule = "1f1b",
                n_microbatches = 4,
                num_stages = 1,
                stage_index = 0,
                stages_per_rank = 1,
                composed = True,
                tp_mesh = peers if pipeline_parallel == "tp" else None,
                cp = types.SimpleNamespace(mesh = peers) if pipeline_parallel == "cp" else None,
                dp_mesh = None,
                ddp_mesh = peers if pipeline_parallel == "ep" else None,
            )
        return types.SimpleNamespace(
            schedule = "1f1b",
            n_microbatches = 4,
            num_stages = int(os.environ.get("WORLD_SIZE", "1")),
            stage_index = int(os.environ.get("RANK", "0")),
            stages_per_rank = 1,
        )

    pp.pipeline_stage_of = stage_of
    env = types.ModuleType("unsloth_s9stub.parallel_env")
    env.layout_signature = lambda: {
        "cp": context_parallel,
        "ep": 2 if expert_parallel else 1,
        "pp": 2 if pipeline_parallel else 1,
        "tp": 2 if tensor_parallel else 1,
    }
    ep = types.ModuleType("unsloth_s9stub.models.ep_native")
    ep.is_expert_parallel = lambda model: expert_parallel
    ep._mesh = lambda model: peers
    for module in (package, models, loader, tp, pp, ep, env):
        sys.modules[module.__name__] = module
    if context_parallel > 1:
        cp = types.ModuleType("unsloth.context_parallel")
        cp.get_cp_manager = lambda: types.SimpleNamespace(size = context_parallel)
        sys.modules[cp.__name__] = cp
    return T, ns


def _spoof_cuda(ns, usable, memory):
    torch.cuda.is_available = lambda: True
    torch.Tensor.is_cuda = property(lambda self: True)
    torch.cuda.reset_peak_memory_stats = lambda device = None: None
    torch.cuda.memory_allocated = lambda device = None: memory["allocated"]
    torch.cuda.max_memory_allocated = lambda device = None: memory["allocated"]
    ns["usable_cuda_bytes"] = lambda device: usable


def _count_collectives():
    import torch.distributed as dist

    calls = {"all_reduce": 0}
    real = dist.all_reduce

    def counted(*args, **kwargs):
        calls["all_reduce"] += 1
        return real(*args, **kwargs)

    dist.all_reduce = counted
    return calls


def _fake_scenario(rank, scenario, usable):
    default = scenario.endswith("_default")
    kind = scenario[: -len("_default")] if default else scenario
    offloads = kind.endswith("_offload")
    kind = kind.removesuffix("_offload")
    T, ns = _load(
        tensor_parallel = kind in ("tp", "tp_long", "tp_ep"),
        pipeline_parallel = kind[3:] if kind.startswith("pp_") else kind == "pp",
        context_parallel = 2 if "cp" in kind else 1,
        expert_parallel = kind.endswith("_ep"),
    )
    memory = {"allocated": 0}
    _spoof_cuda(ns, usable, memory)
    calls = _count_collectives()
    model = T._FakeModel([GIB // 16] * 8, memory)
    if default:
        os.environ.pop("UNSLOTH_GC_KEEP_LAYERS", None)
    ns["skip_checkpointing"](model, 0 if default else "auto")
    planner = model._unsloth_auto_skip
    if offloads and rank == 1:
        model._unsloth_block_swap = types.SimpleNamespace(indices = [0])
    if kind == "cp_long":
        model.max_seq_length = 64  # 32 tokens on each rank, twice the first batch
    elif kind == "tp_long":
        model.max_seq_length = 32
    elif kind == "cp_packed":
        planner.target_batch = 4  # 4 rows of 8 tokens, 4 on each rank: the 16 measured
        model.max_seq_length = 8
    if scenario == "rank0_pretrain_forward" and rank == 0:
        model(torch.zeros(1, 16, 4))
    planner._stop_resizing = lambda count: None  # the model below has no backward pass to see
    T._fake_step(model, rows = 16)
    waited = None
    if kind.startswith("pp"):
        # Pipeline stages plan only after the first optimizer step.
        model(torch.zeros(1, 16, 4))
        waited = planner.kept
        planner.stepped = True
    if scenario == "rank0_eval_and_generate" and rank == 0:
        model.eval()
        model(torch.zeros(1, 16, 4))
        model.train()
        with torch.no_grad():
            model(torch.zeros(1, 16, 4))
        with torch.inference_mode():
            model(torch.zeros(1, 16, 4))
    model(torch.zeros(1, 16, 4))
    T._fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    return {
        "kept": list(planner.kept),
        "all_reduce": calls["all_reduce"],
        "waited": waited,
        "sized": planner.sizing and [planner.count_for(1, n) for n in (16, 32)],
    }


def _ddp_scenario(rank, scenario, usable):
    from torch.nn.parallel import DistributedDataParallel as DDP

    static_graph, find_unused, accumulation, auto = scenario
    if static_graph == "fsdp2":
        from torch.distributed.device_mesh import init_device_mesh

        # A CPU mesh built before the CUDA stand-ins, which would make it pick cuda / NCCL.
        mesh = init_device_mesh("cpu", (torch.distributed.get_world_size(),))
    T, ns = _load()
    memory = {"allocated": 0}
    model = T._model(layers = 4)
    if auto:
        _spoof_cuda(ns, usable, memory)

        for layer in model.model.layers:
            layer.register_forward_hook(
                lambda m, a, o: memory.__setitem__(
                    "allocated", memory["allocated"] + (GIB // 16 if torch.is_grad_enabled() else 0)
                )
            )
        ns["skip_checkpointing"](model, "auto")
    planner = getattr(model, "_unsloth_auto_skip", None)
    calls = _count_collectives()
    if static_graph == "fsdp2":
        try:
            from torch.distributed.fsdp import fully_shard
        except ImportError:
            from torch.distributed._composable.fsdp import fully_shard
        for layer in model.model.layers:
            fully_shard(layer, mesh = mesh)
        fully_shard(model, mesh = mesh)
        ddp = model
        ddp.no_sync = _null
    else:
        ddp = DDP(model, static_graph = static_graph, find_unused_parameters = find_unused)
    optimizer = torch.optim.SGD(model.parameters(), lr = 0.1)
    generator = torch.Generator().manual_seed(100 + rank)
    losses, counts = [], []
    for step in range(4):
        for micro in range(accumulation):
            ids = torch.randint(0, 128, (2, 32), generator = generator)
            context = ddp.no_sync() if micro < accumulation - 1 else _null()
            with context:
                loss = ddp(input_ids = ids, labels = ids).loss / accumulation
                counts.append(getattr(planner, "forward_count", None))
                loss.backward()
            losses.append(float(loss.detach()))
        optimizer.step()
        optimizer.zero_grad(set_to_none = True)
    digest = float(
        sum(
            (p.full_tensor() if hasattr(p, "full_tensor") else p).detach().double().sum()
            for p in model.parameters()
        )
    )
    return {
        "kept": None if planner is None else (None if planner.kept is None else list(planner.kept)),
        "checkpointed": [bool(layer.gradient_checkpointing) for layer in model.model.layers],
        "losses": losses,
        "counts": counts,
        "digest": digest,
        "all_reduce": calls["all_reduce"],
    }


def _fsdp2_grad_bytes_scenario(rank, scenario, usable):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    root_only, mode = scenario
    mesh = init_device_mesh("cpu", (torch.distributed.get_world_size(),))
    T, ns = _load()
    model = T._model(layers = 2)
    global_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    memory = {"allocated": 0}
    _spoof_cuda(ns, usable, memory)
    for layer in model.model.layers:
        layer.register_forward_hook(
            lambda m, a, o: memory.__setitem__(
                "allocated", memory["allocated"] + (GIB // 16 if torch.is_grad_enabled() else 0)
            )
        )
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    if not root_only:
        for layer in model.model.layers:
            fully_shard(layer, mesh = mesh)
    fully_shard(model, mesh = mesh)
    optimizer = torch.optim.AdamW(model.parameters(), lr = 0.001)
    # Only the planner's CUDA predicates are spoofed; AdamW still runs on CPU.
    optimizer._accelerator_graph_capture_health_check = lambda: None
    parameters = list(model.parameters())
    local_numel = sum(p.to_local().numel() for p in parameters)
    if mode != "sync":
        model.set_requires_gradient_sync(False)
        model.set_reshard_after_backward(mode != "defer")
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(rank))
    model(input_ids = ids, labels = ids).loss.backward()
    expected_grad = (
        sum(p.grad.to_local().numel() * p.grad.element_size() for p in parameters)
        if mode == "sync"
        else global_bytes
    )
    measured_grad = planner._fresh_grad_bytes(torch.device("cpu"))
    memory["allocated"] += expected_grad
    if mode == "sync":
        optimizer.step()
        optimizer.zero_grad(set_to_none = True)
        memory["allocated"] -= expected_grad
    model.set_requires_gradient_sync(True)
    model.set_reshard_after_backward(True)
    activation = 2 * (GIB // 16) * 4 + (expected_grad if mode == "sync" else 0)
    optimizer_bytes = local_numel * (4 if mode == "sync" else 12)
    available = math.ceil(activation + optimizer_bytes + (GIB + GIB // 4) / 0.75) + 128
    ns["usable_cuda_bytes"] = lambda device: available
    model(input_ids = ids, labels = ids).loss.backward()
    optimizer.step()
    return {
        "utils": T.UTILS,
        "planner": measured_grad,
        "expected": expected_grad,
        "kept": planner.kept,
    }


def _join_scenario(rank, scenario, usable):
    from torch.nn.parallel import DistributedDataParallel as DDP

    T, ns = _load()
    memory = {"allocated": 0}
    model = T._model(layers = 4)
    if scenario:
        _spoof_cuda(ns, usable, memory)
        for layer in model.model.layers:
            layer.register_forward_hook(
                lambda m, a, o: memory.__setitem__(
                    "allocated", memory["allocated"] + (GIB // 16 if torch.is_grad_enabled() else 0)
                )
            )
        ns["skip_checkpointing"](model, "auto")
    planner = getattr(model, "_unsloth_auto_skip", None)
    ddp = DDP(model)
    optimizer = torch.optim.SGD(model.parameters(), lr = 0.1)
    generator = torch.Generator().manual_seed(100)
    batches = [torch.randint(0, 128, (2, 32), generator = generator) for _ in range(3)]
    losses = []
    with ddp.join():
        for ids in batches[: 1 if rank == 0 else 3]:
            loss = ddp(input_ids = ids, labels = ids).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none = True)
            losses.append(float(loss.detach()))
    digest = float(sum(p.detach().double().sum() for p in model.parameters()))
    return {
        "kept": None if planner is None else list(planner.kept or []),
        "losses": losses,
        "digest": digest,
    }


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _worker(rank, world, port, kind, scenario, usable, queue):
    import torch.distributed as dist

    os.environ["WORLD_SIZE"] = str(world)
    os.environ["RANK"] = str(rank)
    try:
        dist.init_process_group(
            "gloo",
            init_method = f"tcp://127.0.0.1:{port}",
            rank = rank,
            world_size = world,
            timeout = datetime.timedelta(seconds = 30),
        )
        run = {
            "fake": _fake_scenario,
            "join": _join_scenario,
            "fsdp2_grad_bytes": _fsdp2_grad_bytes_scenario,
        }.get(kind, _ddp_scenario)
        queue.put((rank, run(rank, scenario, usable[rank]), None))
    except Exception:
        import traceback
        queue.put((rank, None, traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _launch(kind, scenario, usable):
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(target = _worker, args = (r, len(usable), port, kind, scenario, usable, queue))
        for r in range(len(usable))
    ]
    for p in procs:
        p.start()
    results = dict()
    try:
        for _ in procs:
            rank, result, error = queue.get(timeout = 240)
            assert error is None, error
            results[rank] = result
    finally:
        for p in procs:
            p.join(timeout = 60)
            if p.is_alive():
                p.kill()
    return results


@pytest.mark.parametrize("scenario", ["rank0_pretrain_forward", "rank0_eval_and_generate"])
def test_rank_local_forwards_do_not_desync_the_collective(scenario):
    results = _launch("fake", scenario, [4 * GIB, 2 * GIB])
    assert results[0]["kept"] == results[1]["kept"] == [3, 7]
    assert results[0]["all_reduce"] == results[1]["all_reduce"] == 1


def test_tensor_parallel_ranks_keep_the_smallest_count_together():
    results = _launch("fake", "tp", [4 * GIB, 2 * GIB])
    assert results[0]["kept"] == results[1]["kept"] == [3, 7]
    assert results[0]["all_reduce"] == results[1]["all_reduce"] == 2


@pytest.mark.parametrize("scenario", ["tp_long", "cp_long"])
def test_ranks_of_a_split_model_keep_more_of_a_short_batch_together(scenario):
    """They hold the same rows and recompute together, so they size each batch by the numbers of the fullest GPU."""
    results = _launch("fake", scenario, [4 * GIB, 3 * GIB])
    short, long = results[0]["sized"]
    assert results[0]["sized"] == results[1]["sized"] and 0 < long < short, results


@pytest.mark.parametrize("scenario", ["cp", "cp_default"])
def test_context_parallel_ranks_keep_the_smallest_count_together(scenario):
    results = _launch("fake", scenario, [4 * GIB, 2 * GIB])
    assert results[0]["kept"] == results[1]["kept"] == [3, 7]
    assert results[0]["all_reduce"] == results[1]["all_reduce"] == 2


@pytest.mark.parametrize("scenario, kept", [("cp_long", 4), ("cp_packed", 8)])
def test_context_parallel_counts_the_share_of_a_rank(scenario, kept):
    """32 tokens double the step and layer cost, so 3 GiB keep 4; packed full-batch rows keep 8."""
    results = _launch("fake", scenario, [3 * GIB, 3 * GIB])
    assert len(results[0]["kept"]) == len(results[1]["kept"]) == kept


@pytest.mark.parametrize("kind", ["tp", "cp", "pp_tp", "pp_cp", "pp_ep"])
def test_a_rank_that_alone_offloads_layers_does_not_leave_its_peers_waiting(kind):
    results = _launch("fake", f"{kind}_offload_default", [4 * GIB, 4 * GIB])
    assert results[0]["kept"] == results[1]["kept"] == []
    votes = 2 if kind in ("tp", "cp") else 1  # these also agree on the numbers they size a batch by
    assert results[0]["all_reduce"] == results[1]["all_reduce"] == votes


def test_pipeline_stages_plan_their_own_layers_without_a_collective():
    results = _launch("fake", "pp", [2 * GIB, 2 * GIB])
    assert results[0]["waited"] is None and results[1]["waited"] is None
    assert results[0]["kept"] == [7]
    assert results[1]["kept"] == [3, 7]
    assert results[0]["all_reduce"] == results[1]["all_reduce"] == 0


@pytest.mark.parametrize("scenario", ["tp_default", "pp_default"])
def test_unset_default_plans_tensor_and_pipeline_parallel(scenario):
    results = _launch("fake", scenario, [4 * GIB, 2 * GIB])
    if scenario == "tp_default":
        assert results[0]["kept"] == results[1]["kept"] == [3, 7]
        assert results[0]["all_reduce"] == results[1]["all_reduce"] == 2
    else:
        # Stage 0 (2 in flight) has 1.625 GiB for all 8; stage 1 has 0.125 GiB for 2.
        assert len(results[0]["kept"]) == 8 and results[1]["kept"] == [3, 7]
        assert results[0]["all_reduce"] == results[1]["all_reduce"] == 0


@pytest.mark.parametrize("scenario", ["pp_tp", "pp_cp", "pp_ep", "cp_ep", "tp_ep"])
def test_ranks_that_share_a_layer_agree_under_two_layouts(scenario):
    results = _launch("fake", scenario, [4 * GIB, 2 * GIB])
    assert results[0]["kept"] == results[1]["kept"] == [3, 7]
    assert results[0]["all_reduce"] == results[1]["all_reduce"] == 1


def test_process_group_missing_under_torchrun_keeps_every_layer(monkeypatch, capsys):
    monkeypatch.setenv("WORLD_SIZE", "2")
    T, ns = _load(distributed = True)
    memory = T._fake_cuda(monkeypatch, ns, usable = 4 * GIB)
    import torch.distributed as dist

    assert not dist.is_initialized()
    monkeypatch.setattr(
        dist, "all_reduce", lambda *a, **k: pytest.fail("collective without a group")
    )
    model = T._FakeModel([GIB // 16] * 8, memory)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    T._fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))
    assert planner.kept == []
    assert "needs the process group before the second step" in capsys.readouterr().out
    monkeypatch.undo()


@pytest.mark.parametrize("world_size_env", [None, "1"])
def test_single_process_plans_alone_without_a_collective(monkeypatch, world_size_env):
    if world_size_env is None:
        monkeypatch.delenv("WORLD_SIZE", raising = False)
    else:
        monkeypatch.setenv("WORLD_SIZE", world_size_env)
    T, ns = _load()
    memory = T._fake_cuda(monkeypatch, ns, usable = 4 * GIB)
    import torch.distributed as dist

    monkeypatch.setattr(
        dist, "all_reduce", lambda *a, **k: pytest.fail("collective on one process")
    )
    model = T._FakeModel([GIB // 16] * 8, memory)
    ns["skip_checkpointing"](model, "auto")
    planner = model._unsloth_auto_skip
    T._fake_step(model, rows = 16)
    model(torch.zeros(1, 16, 4))

    assert planner.kept == list(range(8))
    monkeypatch.undo()


def test_world_size_one_process_group_plans_alone():
    results = _launch("fake", "agree", [4 * GIB])
    assert results[0]["kept"] == list(range(8))
    assert results[0]["all_reduce"] == 0


def _assert_same_training(auto, reference):
    # Skipping the recompute may change fp32 rounding by an ulp on some torch versions (2.13 CPU).
    torch.testing.assert_close(auto["losses"], reference["losses"], rtol = 1e-6, atol = 1e-6)
    torch.testing.assert_close(auto["digest"], reference["digest"], rtol = 1e-6, atol = 1e-6)


@pytest.mark.parametrize(
    "static_graph, find_unused, accumulation",
    # static_graph + no_sync and find_unused_parameters fail with reentrant checkpointing (DDP limits).
    [(False, False, 1), (False, False, 2), (True, False, 1)],
)
def test_ddp_training_unchanged_and_ranks_agree(static_graph, find_unused, accumulation):
    usable = [8 * GIB, 2 * GIB + GIB // 4]
    auto = _launch("ddp", (static_graph, find_unused, accumulation, True), usable)
    reference = _launch("ddp", (static_graph, find_unused, accumulation, False), usable)
    # Planned together for the longest batch, then each rank sizes its own shorter ones without a collective.
    assert auto[0]["kept"] == auto[1]["kept"] and 0 < len(auto[1]["kept"]) < 4
    assert auto[0]["counts"][-1] == auto[1]["counts"][-1] == 4, auto
    assert auto[0]["all_reduce"] == auto[1]["all_reduce"]
    for rank in (0, 1):
        assert reference[rank]["checkpointed"] == [True] * 4
        _assert_same_training(auto[rank], reference[rank])


def _fsdp2_runs_on_cpu():
    # torch 2.6's FSDP2 all-gather needs record_event, which its CPU stream lacks.
    return hasattr(torch.cpu.current_stream(), "record_event")


@pytest.mark.skipif(not _fsdp2_runs_on_cpu(), reason = "this torch has no CPU FSDP2 path")
@pytest.mark.parametrize("accumulation", [1, 2])
def test_fsdp2_training_unchanged_and_ranks_agree(accumulation):
    usable = [8 * GIB, 2 * GIB + GIB // 4]
    auto = _launch("ddp", ("fsdp2", False, accumulation, True), usable)
    reference = _launch("ddp", ("fsdp2", False, accumulation, False), usable)
    assert auto[0]["kept"] == auto[1]["kept"]
    assert 0 < len(auto[1]["kept"]) < 4
    for rank in (0, 1):
        assert reference[rank]["checkpointed"] == [True] * 4
        _assert_same_training(auto[rank], reference[rank])


@pytest.mark.skipif(not _fsdp2_runs_on_cpu(), reason = "this torch has no CPU FSDP2 path")
@pytest.mark.parametrize("root_only", [False, True])
@pytest.mark.parametrize("mode", ["sync", "skip", "defer"])
def test_fsdp2_gradient_bytes_are_rank_local(root_only, mode):
    results = _launch("fsdp2_grad_bytes", (root_only, mode), [8 * GIB, 8 * GIB])
    for rank, r in results.items():
        print("FSDP2_GRAD_BYTES", rank, r)
        assert r["planner"] == r["expected"] > 0, r
        assert r["kept"] == [1], r


def test_ddp_join_with_uneven_inputs_keeps_every_layer_checkpointed():
    # A joined rank only shadows DDP's collectives, so a planning all_reduce would mispair.
    usable = [8 * GIB, 8 * GIB]
    auto = _launch("join", True, usable)
    reference = _launch("join", False, usable)
    for rank in (0, 1):
        assert auto[rank]["kept"] == []
        _assert_same_training(auto[rank], reference[rank])
