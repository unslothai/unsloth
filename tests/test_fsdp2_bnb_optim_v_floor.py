# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""8-bit embedding state (own_8bit.embedding_state_8bit) floors the second moment of the weight it marks. The
local-shard bitsandbytes optimizer (FSDP2 / TP) steps a plain alias of the shard, which must carry the floor, also on
the first step after a resume; and importing a float32 exp_avg_sq (FSDP2 load_state_dict, portable resume into
AdamW8bit) must keep positive second moments off the zero code. CPU, one Gloo rank."""

import importlib.util
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OWN = os.path.join(REPO, "unsloth", "optimizers", "own_8bit.py")
ADAM_TORCH = os.path.join(REPO, "unsloth", "bnb_shim", "bitsandbytes", "optim", "_adam_torch.py")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def own(monkeypatch):
    own = _load(OWN, "_own_8bit_fsdp2_v_floor")
    monkeypatch.setitem(sys.modules, "unsloth.optimizers.own_8bit", own)
    return own


def _mark_on_config(monkeypatch, cls, own, marked):
    # as own_8bit.embedding_state_8bit: get_config marks the Trainer's embedding weight
    original = cls.get_config

    def get_config(self, gindex, pindex, group):
        p = self.param_groups[gindex]["params"][pindex]
        if any(p is w for w in marked):
            own._mark_v_floor(p)
        return original(self, gindex, pindex, group)

    monkeypatch.setattr(cls, "get_config", get_config)


@pytest.fixture
def one_rank(tmp_path):
    import torch.distributed as dist

    if dist.is_initialized():
        pytest.skip("a process group is already up")
    store = dist.FileStore(str(tmp_path / "store"), 1)
    dist.init_process_group("gloo", store = store, rank = 0, world_size = 1)
    try:
        yield
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("resumed", [False, True])
def test_local_shard_alias_carries_the_floor(one_rank, own, monkeypatch, resumed):
    bnb = pytest.importorskip("bitsandbytes")
    _load_native()
    from torch.distributed.device_mesh import init_device_mesh

    try:
        from torch.distributed.tensor import Shard, distribute_tensor
    except ImportError:
        pytest.skip(reason = "torch < 2.5 has no public torch.distributed.tensor")
    from unsloth.models.fsdp2_bnb_optim import bnb_steps_cpu_tensors, localize_bnb_optimizer

    if not bnb_steps_cpu_tensors():
        pytest.skip("this bitsandbytes cannot step CPU tensors")
    mesh = init_device_mesh("cpu", (1,))
    g = torch.Generator().manual_seed(0)
    full = [torch.randn(64, 32, generator = g), torch.randn(96, 8, generator = g)]
    params = [torch.nn.Parameter(distribute_tensor(t, mesh, [Shard(0)])) for t in full]
    opt = bnb.optim.AdamW8bit(params, lr = 1e-2, min_8bit_size = 0)
    assert localize_bnb_optimizer(opt)
    _mark_on_config(monkeypatch, type(opt), own, params[:1])
    seen = []
    base_update = bnb.optim.optimizer.Optimizer2State.update_step

    def update_step(self, group, p, gindex, pindex):
        if self is opt:
            seen.append((p is not params[pindex], own.v_floor(p)))
        return base_update(self, group, p, gindex, pindex)

    monkeypatch.setattr(bnb.optim.optimizer.Optimizer2State, "update_step", update_step)
    for step in range(2):
        if step == 1 and resumed:
            own._V_FLOOR.clear()  # a resumed process: state loaded, nothing called get_config yet
        for p, t in zip(params, full):
            p.grad = distribute_tensor(torch.randn(t.shape, generator = g) * 1e-2, mesh, [Shard(0)])
        opt.step()
    # the embedding's alias is floored on every step, the other weight's never
    assert seen == [(True, True), (True, False)] * 2, seen


def test_imported_second_moment_keeps_positive_values_off_zero(own, monkeypatch):
    bnb = pytest.importorskip("bitsandbytes")
    _load_native()
    from unsloth.models.fsdp2_bnb_optim import _LocalShardMixin

    ref = _load(ADAM_TORCH, "_adam_torch_fsdp2_v_floor")
    n = 2 * 256 + 37  # a ragged tail block too
    emb = torch.nn.Parameter(torch.zeros(n))
    lin = torch.nn.Parameter(torch.zeros(n))
    opt = bnb.optim.AdamW8bit([emb, lin], lr = 1e-3, min_8bit_size = 0, weight_decay = 0.0)
    _mark_on_config(monkeypatch, type(opt), own, [emb])
    kind = torch.arange(n) % 8
    exp_avg = torch.where(kind == 0, 1e-2, torch.where(kind < 5, 1e-6, 0.0))
    exp_avg_sq = torch.where(kind == 0, 1e-4, torch.where(kind < 5, 1e-12, 0.0))
    if not getattr(opt, "initialized", True):
        opt.check_overrides()
    group = opt.param_groups[0]
    for pindex, p in enumerate((emb, lin)):
        saved = {"step": 10, "exp_avg": exp_avg.clone(), "exp_avg_sq": exp_avg_sq.clone()}
        _LocalShardMixin._import_state(opt, group, p, 0, pindex, saved)
    rare, unseen = (kind > 0) & (kind < 5), kind >= 5
    s_emb, s_lin = opt.state[emb], opt.state[lin]
    assert s_emb["state2"].dtype == torch.uint8
    assert int((s_emb["state2"][rare] == 0).sum()) == 0
    assert int((s_emb["state2"][unseen] != 0).sum()) == 0
    # a weight without 8-bit embedding state imports as before: bitsandbytes' nearest code
    assert int((s_lin["state2"][rare] == 0).sum()) == int(rare.sum())
    # the first resumed step of a rare row stays an Adam-sized step (m / sqrt(v) ~ 1), not m / eps
    p = torch.zeros(n)
    st = {k: s_emb[k].clone() for k in ("state1", "state2", "absmax1", "absmax2")}
    ref.adam_8bit_blockwise_torch(
        p, torch.zeros(n), st["state1"], st["state2"], s_emb["qmap1"].cpu(), s_emb["qmap2"].cpu(),
        st["absmax1"], st["absmax2"], 11, 1e-3, 0.9, 0.999, 1e-8, 0.0, v_floor = True,
    )  # fmt: skip
    assert float(p[rare].abs().max()) < 1e-2, float(p[rare].abs().max())
