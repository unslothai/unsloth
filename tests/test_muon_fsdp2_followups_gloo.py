# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UnslothMuon on FSDP2 / HSDP row shards, beyond the plain float32 step (tests/test_muon_fsdp2_owner_gloo.py):
bfloat16 stochastic rounding, stable local tensors for the CUDA graph cache, the HSDP half-Gram replica rule,
optimizer state offload chunks, and the UNSLOTH_MUON_FSDP2_OWNER=0 kill switch on expert stacks."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import datetime  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pp_native_gloo import _free_port  # noqa: E402

SHAPES = [(64, 48), (48, 64), (3, 16, 24), (96, 16), (48,)]
MUON = 3  # the first three train with Muon, the rest with AdamW


def _load(filename, name):
    path = os.path.join(ROOT, "unsloth", "optimizers", filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _weights(dtype, shapes = SHAPES):
    g = torch.Generator().manual_seed(0)
    return [(torch.randn(s, generator = g) * 0.05).to(torch.bfloat16).to(dtype) for s in shapes]


def _grads(step, shapes = SHAPES):
    g = torch.Generator().manual_seed(100 + step)
    return [torch.randn(s, generator = g) * 1e-3 for s in shapes]


def _groups(params, muon = MUON):
    return [
        {"params": params[:muon], "use_muon": True},
        {"params": params[muon:], "use_muon": False},
    ]


def _kept(delta, ref):
    ref = ref.double()
    return float((delta.double() * ref).sum() / (ref * ref).sum())


def _worker(rank, world, port, out, case):
    try:
        os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
        for key, value in case.get("env", {}).items():
            os.environ[key] = value
        torch.set_num_threads(1)
        import torch.distributed as dist
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Replicate, Shard, distribute_tensor

        dist.init_process_group(
            "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 90)
        )
        M = _load("muon.py", "_muon_followups")
        if case.get("hsdp"):
            mesh = init_device_mesh("cpu", (2, world // 2))
            placements = [Replicate(), Shard(0)]
        else:
            mesh = init_device_mesh("cpu", (world,))
            placements = [Shard(0)]
        result = {}
        name = case["name"]

        def shard(tensors):
            return [
                torch.nn.Parameter(distribute_tensor(t.detach().clone(), mesh, placements))
                for t in tensors
            ]

        if name == "sr":
            SR = _load("bf16_stochastic_rounding.py", "_sr_followups")
            steps, lr = case["steps"], 5e-5
            reference = [torch.nn.Parameter(w) for w in _weights(torch.float32)]
            ref_opt = M.UnslothMuon(_groups(reference), lr = lr, weight_decay = 0.0)
            params = shard(_weights(torch.bfloat16))
            opt = M.UnslothMuon(_groups(params), lr = lr, weight_decay = 0.0)
            result["covered"] = SR.enable_bf16_stochastic_rounding(opt, verbose = False)
            stacks, replicas = [], []
            if case.get("stack_bytes"):
                M._MAX_STACK_BYTES = case["stack_bytes"]
            original = M.zeropower_via_newtonschulz

            def recording(G, *args, **kwargs):
                if G.ndim == 3:
                    stacks.append(G.size(0))
                    replicas.append(M._replica_ranks())
                return original(G, *args, **kwargs)

            M.zeropower_via_newtonschulz = recording
            start = [w.float() for w in _weights(torch.bfloat16)]
            for step in range(steps):
                grads = _grads(step)
                for p, g in zip(reference, grads):
                    p.grad = g.clone()
                for p, g in zip(params, grads):
                    p.grad = distribute_tensor(g.to(torch.bfloat16), mesh, placements)
                ref_opt.step()
                opt.step()
            full = [p.detach().full_tensor().float() for p in params]
            ref_start = [w for w in _weights(torch.float32)]
            result["kept"] = [
                _kept(f - s, r.detach() - r0)
                for f, s, r, r0 in zip(full, start, reference, ref_start)
            ]
            result["full"] = full
            result["stacks"] = stacks
            result["replicas"] = replicas
        elif name == "graph_ids":
            params = shard(_weights(torch.float32))
            opt = M.UnslothMuon(_groups(params), lr = 0.02)
            seen = []
            original = M.UnslothMuon._graph_step

            def recording(self, group, ps, gs, bs, lr):
                seen.append((tuple(map(id, ps)), tuple(map(id, bs))))
                return original(self, group, ps, gs, bs, lr)

            M.UnslothMuon._graph_step = recording
            for step in range(3):
                for p, g in zip(params, _grads(step)):
                    p.grad = distribute_tensor(g, mesh, placements)
                opt.step()
            result["seen"] = seen
        elif name == "replicas":
            # 2-D weights only: expert stacks step locally under the replica rule in either layout.
            shapes = [(64, 48), (48, 64), (96, 16), (48,)]
            params = shard(_weights(torch.float32, shapes))
            opt = M.UnslothMuon(_groups(params, muon = 2), lr = 0.02)
            inside = []
            original = M._orthogonalize_owned

            def recording(holder, *args, **kwargs):
                inside.append(M._replica_ranks())
                return original(holder, *args, **kwargs)

            M._orthogonalize_owned = recording
            for p, g in zip(params, _grads(0, shapes)):
                p.grad = distribute_tensor(g, mesh, placements)
            opt.step()
            result["inside"] = inside
            result["full"] = [p.detach().full_tensor() for p in params]
        elif name == "offload":
            SO = _load("state_offload.py", "_offload_followups")
            # Loaded from its file: give the class the module name the package import has, which is what marks
            # Unsloth's optimizers chunk safe.
            M.UnslothMuon.__module__ = "unsloth.optimizers.muon"
            # Uneven rows: each rank's local state bytes differ, so per-rank chunks would differ too.
            shapes = [(13, 64)] * 3
            params = shard(_weights(torch.float32, shapes))
            opt = M.UnslothMuon(_groups(params, muon = 3), lr = 0.02)
            offloader = SO._StateOffloader(opt, pin_memory = False, chunk_bytes = 3400)
            opt.register_step_pre_hook(offloader._pre_step)
            opt.register_step_post_hook(offloader._post_step)
            opt._unsloth_state_offloader = offloader
            result["chunk_safe"] = SO._chunk_safe(opt)
            reference = [torch.nn.Parameter(w) for w in _weights(torch.float32, shapes)]
            ref_opt = M.UnslothMuon(_groups(reference, muon = 3), lr = 0.02)
            for step in range(2):
                grads = _grads(step, shapes)
                for p, g in zip(params, grads):
                    p.grad = distribute_tensor(g.clone(), mesh, placements)
                for p, g in zip(reference, grads):
                    p.grad = g.clone()
                opt.step()
                ref_opt.step()
            result["error"] = max(
                float((p.detach().full_tensor() - r.detach()).abs().max())
                for p, r in zip(params, reference)
            )
        elif name == "kill_switch":
            params = shard(_weights(torch.float32))
            opt = M.UnslothMuon(_groups(params), lr = 0.02)
            for p, g in zip(params, _grads(0)):
                p.grad = distribute_tensor(g, mesh, placements)
            opt.step()
            result["full"] = [p.detach().full_tensor() for p in params]
        torch.save(result, os.path.join(out, f"r{rank}.pt"))
        dist.destroy_process_group()
    except BaseException:
        Path(os.path.join(out, f"r{rank}.err")).write_text(traceback.format_exc())
        raise


def _launch(world, case):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, tmp, case)) for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(240)
            if p.is_alive():
                p.kill()
        errors = [Path(tmp, f"r{r}.err") for r in range(world)]
        assert not any(e.exists() for e in errors), "\n".join(
            e.read_text() for e in errors if e.exists()
        )
        assert [p.exitcode for p in procs] == [0] * world
        return [torch.load(os.path.join(tmp, f"r{r}.pt")) for r in range(world)]


@pytest.mark.parametrize("hsdp", [False, True])
def test_bf16_stochastic_rounding_covers_sharded_weights(hsdp):
    """bfloat16 weights on FSDP2 shards keep Unsloth's stochastic rounding: tiny updates are kept on average, as on
    one process, instead of being rounded away. HSDP replicas round identically."""
    world = 4 if hsdp else 2
    results = _launch(world, dict(name = "sr", steps = 50, hsdp = hsdp))
    first = results[0]
    assert first["covered"] == len(SHAPES)
    for kept, shape in zip(first["kept"], SHAPES):
        assert kept > 0.7, (shape, first["kept"])
    for r in results[1:]:
        for a, b in zip(first["full"], r["full"]):
            assert torch.equal(a, b)


def test_rounded_expert_stacks_keep_the_stack_byte_cap():
    """Stochastically rounded expert stacks split Newton-Schulz by the stack byte cap, as unrounded stacks do."""
    results = _launch(2, dict(name = "sr", steps = 50, stack_bytes = 16 * 24 * 4))
    assert results[0]["stacks"] and set(results[0]["stacks"]) == {1}, results[0]["stacks"]
    assert len(results[0]["stacks"]) == 2 * 50
    for kept, shape in zip(results[0]["kept"], SHAPES):
        assert kept > 0.7, (shape, results[0]["kept"])


def test_rounded_expert_stacks_follow_the_owner_rule():
    """Rounded expert stacks on one shard group have one owner per expert, as 2-D owner weights do: the half-Gram
    needs no replica agreement there (none exists without DDP). HSDP replicas still follow the replica rule."""
    fsdp2 = _launch(2, dict(name = "sr", steps = 2))
    hsdp = _launch(4, dict(name = "sr", steps = 2, hsdp = True))
    assert fsdp2[0]["replicas"] and not any(fsdp2[0]["replicas"]), fsdp2[0]["replicas"]
    assert hsdp[0]["replicas"] and all(hsdp[0]["replicas"]), hsdp[0]["replicas"]


def test_expert_stacks_keep_stable_local_tensors():
    """The CUDA graph cache is keyed by object identity: expert stacks must reach it as the same local tensors
    every step (DTensor.to_local() makes a new wrapper on each call)."""
    results = _launch(2, dict(name = "graph_ids"))
    seen = results[0]["seen"]
    assert len(seen) == 3 and seen[0] == seen[1] == seen[2], seen


def test_hsdp_owner_newton_schulz_follows_the_replica_rule():
    """FSDP2 (one shard group): one owner per weight, the half-Gram needs no agreement. HSDP: every replica group
    runs the same owner Newton-Schulz, so only replica-agreed stacks may take the half-Gram."""
    fsdp2 = _launch(2, dict(name = "replicas"))
    hsdp = _launch(4, dict(name = "replicas", hsdp = True))
    assert any(fsdp2[0]["inside"]) is False and fsdp2[0]["inside"]
    assert hsdp[0]["inside"] and all(hsdp[0]["inside"])
    for a, b in zip(hsdp[0]["full"], hsdp[2]["full"]):
        assert torch.equal(a, b)


def test_state_offload_steps_sharded_muon_in_one_call():
    """Optimizer state offload chunks by each rank's local bytes: chunked Muon steps on uneven shards would pair
    different all_to_alls across ranks. The step runs unchunked and matches one process."""
    results = _launch(2, dict(name = "offload"))
    assert results[0]["chunk_safe"] is False
    assert results[0]["error"] < 1e-5, results[0]["error"]


def test_kill_switch_keeps_expert_stacks_local():
    """UNSLOTH_MUON_FSDP2_OWNER=0 turns off the 2-D owner gather only; expert stacks still step locally (a DTensor
    Newton-Schulz cannot unbind them along the sharded dim)."""
    off = _launch(2, dict(name = "kill_switch", env = {"UNSLOTH_MUON_FSDP2_OWNER": "0"}))
    on = _launch(2, dict(name = "kill_switch"))
    for a, b in zip(on[0]["full"], off[0]["full"]):
        assert (a - b).norm() <= 1e-5 * a.norm()
