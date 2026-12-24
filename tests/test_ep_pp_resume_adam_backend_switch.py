# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import copy
import types
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))
from unsloth_models_loader import load_models_module  # noqa: E402

bnb = pytest.importorskip("bitsandbytes")


def _bnb_cpu_optim():
    try:
        w = torch.nn.Parameter(torch.zeros(8))
        w.grad = torch.ones(8)
        bnb.optim.AdamW([w], lr = 1e-3, optim_bits = 8).step()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _bnb_cpu_optim(), reason = "bitsandbytes without CPU optimizers (needs >= 0.50)"
)

N = 256 * 20 + 17  # above bnb's 4096-element 8-bit threshold; the +17 leaves a partial block


def _model():
    torch.manual_seed(0)
    model = torch.nn.Module()
    model.w = torch.nn.Parameter(torch.randn(N))
    model.b = torch.nn.Parameter(torch.randn(64))
    return model


def _make(params, use_bnb):
    if use_bnb:
        return bnb.optim.AdamW(params, lr = 1e-2, weight_decay = 0.01, optim_bits = 8)
    return torch.optim.AdamW(params, lr = 1e-2, weight_decay = 0.01)


def _moments(entry):
    from unsloth.models.fsdp2_bnb_optim import _dequantize

    wrapped = entry.get("__bnb_optimizer_quant_state__")
    if isinstance(wrapped, dict):
        entry = {**entry, **wrapped}
    if "exp_avg" in entry:
        return entry["exp_avg"].float(), entry["exp_avg_sq"].float()
    return tuple(_dequantize(entry, k, torch.device("cpu")).float() for k in ("state1", "state2"))


def _trained(use_bnb):
    bnb.optim.GlobalOptimManager.get_instance().initialize()
    model = _model()
    opt = _make(model.parameters(), use_bnb)
    for _ in range(2):
        for p in model.parameters():
            p.grad = torch.randn_like(p)
        opt.step()
    return model, opt


def _ep_load(model, opt, saved):
    ep = load_models_module("ep_native")
    ep._load_rank_optimizer(model, opt, ".", payload = {"optimizer": saved})


def _pp_load(model, opt, saved):
    tp = load_models_module("tp_native")
    tp._load_optimizer_local_state(opt, dict(saved, dtensor = []))


@pytest.mark.parametrize("loader", [_ep_load, _pp_load], ids = ["ep", "pp"])
@pytest.mark.parametrize(
    "source_bnb,dest_bnb", [(False, True), (True, False), (False, False), (True, True)]
)
def test_rank_resume_across_adam_backends(loader, source_bnb, dest_bnb):
    src_model, src = _trained(source_bnb)
    if loader is _pp_load:
        tp = load_models_module("tp_native")
        saved = tp._optimizer_local_state(src)
        saved.pop("dtensor")
    else:
        saved = src.state_dict()
    saved = copy.deepcopy(saved)
    want = {name: _moments(src.state[p]) for name, p in src_model.named_parameters()}

    model = _model()
    with torch.no_grad():
        for p, q in zip(model.parameters(), src_model.parameters()):
            p.copy_(q)
    dst = _make(model.parameters(), dest_bnb)
    loader(model, dst, saved)

    for name, p in model.named_parameters():
        entry = dst.state[p]
        assert float(entry["step"]) == 2.0
        got = _moments(entry)
        newly_quantized = dest_bnb and not source_bnb and p is model.w
        for a, b in zip(got, want[name]):
            if newly_quantized:
                assert float((a - b).norm() / b.norm()) < 0.03, name
            else:
                assert torch.equal(a, b), name
    if dest_bnb:
        assert dst.state[model.w]["state1"].dtype == torch.uint8
        assert dst.state[model.b]["state1"].dtype == torch.float32

    for p in model.parameters():
        p.grad = torch.randn_like(p)
    before = [p.detach().clone() for p in model.parameters()]
    dst.step()  # without the conversion: KeyError 'state1' (torch -> bnb) / 'exp_avg' (bnb -> torch)
    for p, old in zip(model.parameters(), before):
        assert float(dst.state[p]["step"]) == 3.0
        assert torch.isfinite(p).all() and not torch.equal(p.detach(), old)


@pytest.mark.parametrize("loader", [_ep_load, _pp_load], ids = ["ep", "pp"])
def test_torch_to_bnb_goes_through_the_state_offloader(loader):
    # UNSLOTH_OFFLOAD_OPTIMIZER_STATE installs load_on_host: the import must run inside it to stay on the host.
    src_model, src = _trained(False)
    saved = copy.deepcopy(src.state_dict())
    model = _model()
    dst = _make(model.parameters(), True)
    seen = []

    def on_host(load, state):
        seen.append(sorted(state["state"]))
        return load(state)

    dst._unsloth_state_offloader = types.SimpleNamespace(load_on_host = on_host)
    loader(model, dst, saved)
    assert seen == [[0, 1]]
    assert dst.state[model.w]["state1"].dtype == torch.uint8


@pytest.mark.parametrize("loader", [_ep_load, _pp_load], ids = ["ep", "pp"])
def test_torch_ids_are_mapped_by_group_order(loader):
    # Saved ids are labels, matched to parameters by group order (not used as offsets).
    src_model, src = _trained(False)
    saved = copy.deepcopy(src.state_dict())
    want = {name: _moments(src.state[p]) for name, p in src_model.named_parameters()}
    relabel = {0: 7, 1: 3}
    saved["state"] = {relabel[k]: v for k, v in saved["state"].items()}
    for group in saved["param_groups"]:
        group["params"] = [relabel[i] for i in group["params"]]
    model = _model()
    dst = _make(model.parameters(), True)
    loader(model, dst, saved)
    assert torch.equal(_moments(dst.state[model.b])[0], want["b"][0])


def test_capturable_step_counter_stays_a_tensor():
    # Unsloth's bitsandbytes stand-in keeps a device step tensor under capturable=True; the import fills it.
    fsdp2_bnb_optim = load_models_module("fsdp2_bnb_optim")
    model = _model()
    opt = _make(model.parameters(), True)
    group = opt.param_groups[0]
    real_init = opt.init_state

    def init_state(group, p, gindex, pindex):
        real_init(group, p, gindex, pindex)
        opt.state[p]["step"] = torch.zeros((), dtype = torch.float32)

    opt.init_state = init_state
    saved = {
        "step": torch.tensor(5.0),
        "exp_avg": torch.zeros(64),
        "exp_avg_sq": torch.zeros(64),
    }
    fsdp2_bnb_optim._LocalShardMixin._import_state(opt, group, model.b, 0, 1, saved)
    got = opt.state[model.b]["step"]
    assert torch.is_tensor(got) and float(got) == 5.0
