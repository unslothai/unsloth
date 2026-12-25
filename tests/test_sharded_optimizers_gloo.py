# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Muon and transformers' Adafactor on weights cut over ranks make the update one process makes: rows, columns, both at
once (data x tensor parallel) and expert slices with padding, with a rank whose experts got no gradient. CPU, gloo."""

import functools
import importlib.util
import os
import subprocess
import sys
import tempfile
import types

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS = 4
WORLDS = {
    "rows": 2,
    "columns": 2,
    "uneven_rows": 3,
    "both": 4,
    "experts": 2,
    "experts_padded": 2,
    "experts_replicas": 4,
}
ADAFACTOR = {
    "trainer": dict(lr = 1e-2, scale_parameter = False, relative_step = False),
    "relative": dict(lr = None, scale_parameter = True, relative_step = True, warmup_init = True),
    "momentum": dict(
        lr = 1e-2, scale_parameter = True, relative_step = False, beta1 = 0.9, weight_decay = 0.1
    ),
}


def _package():
    root = types.ModuleType("_so")
    root.__path__ = []
    sys.modules["_so"] = root
    out = []
    for name in ("models.shard_axes", "models.adafactor_sharded", "optimizers.muon"):
        folder, module_name = name.split(".")
        if f"_so.{folder}" not in sys.modules:
            pkg = types.ModuleType(f"_so.{folder}")
            pkg.__path__ = [os.path.join(ROOT, "unsloth", folder)]
            sys.modules[f"_so.{folder}"] = pkg
        path = os.path.join(ROOT, "unsloth", folder, f"{module_name}.py")
        spec = importlib.util.spec_from_file_location(f"_so.{name}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        setattr(sys.modules[f"_so.{folder}"], module_name, module)
        spec.loader.exec_module(module)
        out.append(module)
    return out


def _weights(case):
    """[(whole weight, gradients per step)], float64 so that only a wrong formula shows."""
    gen = torch.Generator().manual_seed(3)
    experts = case.startswith("experts")
    shapes = [(15, 8), (6, 15)] if case == "experts_padded" else [(12, 8), (8, 24), (24, 4)]
    if not experts:
        shapes += [(5,)] if case != "both" else []
    out = []
    for shape in shapes:
        grads = [torch.randn(shape, generator = gen, dtype = torch.float64) for _ in range(STEPS)]
        out.append((torch.randn(shape, generator = gen, dtype = torch.float64), grads))
    if experts:  # step 1: only the first rank's experts were routed
        for w, grads in out:
            dim = _expert_dim(w)
            grads[1].narrow(dim, w.shape[dim] // 3 * 2 if w.shape[dim] % 2 else w.shape[dim] // 2,
                            w.shape[dim] // 3 if w.shape[dim] % 2 else w.shape[dim] // 2).zero_()  # fmt: skip
    return out


def _expert_dim(w):
    return 0 if w.shape[0] > w.shape[1] else 1


def _optimizer(which, kind, params, M):
    from transformers.optimization import Adafactor

    if which == "adafactor":
        return Adafactor(params, **ADAFACTOR[kind])
    two = [p for p in params if p.ndim == 2]
    groups = [dict(params = two, use_muon = True, lr = 1e-2, weight_decay = 0.1)]
    rest = [p for p in params if p.ndim != 2]
    if rest:
        groups.append(dict(params = rest, use_muon = False, lr = 1e-2))
    return M.UnslothMuon(groups, ns_dtype = torch.float64)


def _reference(which, kind, case, M):
    data = _weights(case)
    params = [torch.nn.Parameter(w.clone()) for w, _ in data]
    opt = _optimizer(which, kind, params, M)
    for s in range(STEPS):
        for p, (_, grads) in zip(params, data):
            p.grad = grads[s].clone()
        opt.step()
    return [p.detach() for p in params]


RUNS = [("adafactor", kind) for kind in ADAFACTOR] + [("muon", "-")]


def _worker(case, path):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    axes, A, M = _package()
    A.install_sharded_adafactor()
    data = _weights(case)
    if case.startswith("experts"):
        ep, experts = 2, 3 if case == "experts_padded" else 4
        mesh = (
            init_device_mesh("cpu", (world // ep, ep), mesh_dim_names = ("ep_rep", "ep"))
            if world > ep
            else init_device_mesh("cpu", (ep,), mesh_dim_names = ("ep",))
        )
        axes.EXPERT_MESH = mesh
        me, padded = rank % ep, -(-experts // ep) * ep

        def cut(t):
            dim = _expert_dim(t)
            per = t.shape[dim] // experts
            wide = list(t.shape)
            wide[dim] = padded * per
            full = t.new_zeros(wide)
            full.narrow(dim, 0, t.shape[dim]).copy_(t)
            return full.chunk(ep, dim)[me].contiguous().clone(), (dim, 1, per, experts, padded, ep)

        def param(w):
            local, tag = cut(w)
            p = torch.nn.Parameter(local)
            p._unsloth_ep = tag
            return p

        def grad(p, g, s):
            return None if s == 1 and me == 1 else cut(g)[0]  # no expert of this rank was routed

        def whole(p):
            tag = p._unsloth_ep
            parts = [torch.empty_like(p) for _ in range(ep)]
            dist.all_gather(parts, p.detach(), group = mesh.get_group(mesh.ndim - 1))
            return torch.cat(parts, tag[0]).narrow(tag[0], 0, tag[2] * tag[3])
    else:
        if case == "both":
            mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names = ("dp", "tp"))

            def layout(w):
                return [Shard(0), Shard(1)]
        else:
            mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))

            def layout(w):
                return [Shard(1 if case == "columns" and w.ndim == 2 else 0)]

        def param(w):
            return torch.nn.Parameter(distribute_tensor(w.clone(), mesh, layout(w)))

        def grad(p, g, s):
            return distribute_tensor(g.clone(), mesh, layout(g))

        def whole(p):
            return p.detach().full_tensor()

    results = {}
    for which, kind in RUNS:
        hooks, before = [], M._SHARDED_CALLS["owner_matrices"]
        params = [param(w) for w, _ in data]
        opt = _optimizer(which, kind, params, M)
        opt.register_step_pre_hook(lambda *a, hooks = hooks: hooks.append(1))
        for s in range(STEPS):
            for p, (_, grads) in zip(params, data):
                p.grad = grad(p, grads[s], s)
            opt.step()
        got = [whole(p) for p in params]
        states = sum(isinstance(v, DTensor) for st in opt.state.values() for v in st.values())
        owned = torch.tensor(M._SHARDED_CALLS["owner_matrices"] - before)
        dist.all_reduce(owned)
        results[which, kind] = dict(
            got = got, hooks = len(hooks), dtensor_states = states, owned = int(owned)
        )
    if rank == 0:
        torch.save(results, path)
    dist.barrier()
    dist.destroy_process_group()
    sys.stdout.flush()
    os._exit(0)  # gloo's threads can abort the interpreter's own shutdown


@functools.lru_cache(maxsize = None)
def _run(case):
    from spawned_exit import rank_command
    from tests._rendezvous_port import free_port

    world = WORLDS[case]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "out.pt")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", WORLD_SIZE = str(world), MASTER_ADDR = "127.0.0.1",
                   MASTER_PORT = str(free_port()), OMP_NUM_THREADS = "1")  # fmt: skip
        procs = [
            subprocess.Popen(
                rank_command(os.path.abspath(__file__), case, path),
                env = dict(env, RANK = str(r), LOCAL_RANK = str(r)),
                stdout = subprocess.PIPE,
                stderr = subprocess.STDOUT,
                text = True,
            )
            for r in range(world)
        ]
        try:
            logs = [p.communicate(timeout = 240)[0] for p in procs]
        finally:
            for p in procs:
                p.kill()
        assert all(p.returncode == 0 for p in procs), "\n".join(log[-3000:] for log in logs)
        return torch.load(path, weights_only = False)


def _check(which, kind, case):
    out = _run(case)[which, kind]
    _, _, M = _package()
    want = _reference(which, kind, case, M)
    for got, ref in zip(out["got"], want):
        assert got.shape == ref.shape
        torch.testing.assert_close(got, ref, rtol = 1e-7, atol = 1e-9)
    assert out["hooks"] == STEPS  # the step hooks tensor parallel averages gradients in still run
    return out


@pytest.mark.parametrize("kind", list(ADAFACTOR))
@pytest.mark.parametrize("case", list(WORLDS))
def test_adafactor_on_cut_weights_is_the_one_process_update(case, kind):
    out = _check("adafactor", kind, case)
    # Checkpoints gather DTensor states by themselves; expert slices keep plain ones, saved per rank.
    assert (out["dtensor_states"] == 0) == case.startswith("experts")


@pytest.mark.parametrize("case", list(WORLDS))
def test_muon_on_cut_weights_is_the_one_process_update(case):
    out = _check("muon", "-", case)
    cut = sum(w.ndim == 2 for w, _ in _weights(case))
    replicas = 2 if case == "experts_replicas" else 1
    # Each matrix is orthogonalized once, on its owner; one cut both ways steps through DTensor operators instead.
    assert out["owned"] == (0 if case == "both" else cut * STEPS * replicas)


if __name__ == "__main__":
    _worker(*sys.argv[1:3])
