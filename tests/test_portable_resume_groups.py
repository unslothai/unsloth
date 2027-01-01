# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

import pytest
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _portable():
    sys.path.insert(0, os.path.join(_ROOT, "tests", "_shared"))
    from unsloth_models_loader import load_models_module

    module = load_models_module("portable_resume")
    assert module.__file__.startswith(os.path.join(_ROOT, "unsloth")), module.__file__
    return module


def _model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(4, 4, bias = False), torch.nn.Linear(4, 4, bias = False))


def _named(groups):
    m = _model()
    params = list(m.parameters())
    src = torch.optim.AdamW(
        [{"params": [p], "lr": lr, "weight_decay": wd} for p, (lr, wd) in zip(params, groups)]
    )
    for p in params:
        p.grad = torch.ones_like(p)
    src.step()
    sd = src.state_dict()
    names = ["0.weight", "1.weight"]
    return m, {
        "state": {n: sd["state"][i] for i, n in enumerate(names)},
        "param_groups": [
            {**{k: v for k, v in g.items() if k != "params"}, "params": [n]}
            for g, n in zip(sd["param_groups"], names)
        ],
    }


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_merged_groups_with_different_hyperparameters_are_refused(order):
    pr = _portable()
    m, named = _named([(1e-3, 0.1), (1e-5, 0.0)])
    params = list(m.parameters())
    dst = torch.optim.AdamW(
        [{"params": [params[i] for i in order], "lr": 5e-4, "weight_decay": 0.05}]
    )
    with pytest.raises(RuntimeError, match = "different hyperparameters"):
        pr._load_named(m, dst, named, None)


def test_merged_groups_with_equal_hyperparameters_load():
    pr = _portable()
    m, named = _named([(1e-3, 0.1), (1e-3, 0.1)])
    dst = torch.optim.AdamW([{"params": list(m.parameters()), "lr": 5e-4, "weight_decay": 0.05}])
    pr._load_named(m, dst, named, None)
    g = dst.param_groups[0]
    assert g["lr"] == 1e-3 and g["weight_decay"] == 0.1
    assert len(dst.state) == 2


def test_both_loaders_take_their_arguments_by_name():
    pr = _portable()
    for load, names in (
        (pr.portable_load_optimizer, ("optimizer", "state_dict")),
        (pr._load_named, ("inner", "named")),
    ):
        m, named = _named([(1e-3, 0.1), (1e-3, 0.1)])
        for given in ({"model": m}, {}):
            opt = torch.optim.AdamW(m.parameters(), lr = 5e-4)
            if given:
                load(**given, **dict(zip(names, (opt, named))))
            else:
                load(m, opt, **{names[1]: named})
            assert opt.param_groups[0]["lr"] == 1e-3
            for name, p in m.named_parameters():
                assert torch.equal(opt.state[p]["exp_avg"], named["state"][name]["exp_avg"])


def _split_optimizer(a, b, c):
    opt = torch.optim.SGD(
        [{"params": [a], "lr": 1.0}, {"params": [c], "lr": 1.0}, {"params": [b], "lr": 0.01}]
    )
    opt.__dict__["_unsloth_portable_groups"] = (
        [0, 0, 1],
        2,
    )
    return opt


def _seq(opt, n):
    lr = torch.optim.lr_scheduler
    children = [
        lr.ConstantLR(opt, factor = 0.5, total_iters = 1),
        lr.LinearLR(opt, 1.0, 0.5, total_iters = 4),
        lr.ExponentialLR(opt, gamma = 0.5),
        lr.ConstantLR(opt, factor = 0.25, total_iters = 100),
    ][:n]
    return lr.SequentialLR(opt, children, milestones = [1, 3, 6][: n - 1])


@pytest.mark.parametrize("children", [2, 3, 4])
def test_sequential_scheduler_remap_after_split(children):
    pr = _portable()
    m = _model()
    a, b = m[0].weight, m[1].weight
    c = torch.nn.Parameter(torch.zeros(4, 4))
    src = torch.optim.SGD([{"params": [a], "lr": 1.0}, {"params": [b], "lr": 0.01}])
    ss = _seq(src, children)
    for _ in range(2):
        src.step()
        ss.step()
    state = ss.state_dict()
    dst = _split_optimizer(a, b, c)
    ds = _seq(dst, children)
    new = pr.remap_scheduler_state(dst, state)
    assert len(new["_schedulers"]) == children
    assert new["_milestones"] == state["_milestones"]
    ds.load_state_dict(new)
    for child in new["_schedulers"]:
        assert len(child["base_lrs"]) == 3
    for g, o in zip(dst.param_groups, [0, 0, 1]):
        g["lr"] = src.param_groups[o]["lr"]
    for _ in range(3):
        dst.step()
        ds.step()
        src.step()
        ss.step()
    lrs = [g["lr"] for g in dst.param_groups]
    ref = [g["lr"] for g in src.param_groups]
    assert lrs == pytest.approx([ref[0], ref[0], ref[1]])


def test_lambda_scheduler_remap_after_split():
    pr = _portable()
    m = _model()
    a, b = m[0].weight, m[1].weight
    c = torch.nn.Parameter(torch.zeros(4, 4))
    src = torch.optim.SGD([{"params": [a], "lr": 1.0}, {"params": [b], "lr": 0.01}])
    ls = torch.optim.lr_scheduler.LambdaLR(src, lambda s: 1.0 / (s + 1))
    src.step()
    ls.step()
    dst = _split_optimizer(a, b, c)
    dl = torch.optim.lr_scheduler.LambdaLR(dst, lambda s: 1.0 / (s + 1))
    dl.load_state_dict(pr.remap_scheduler_state(dst, ls.state_dict()))
    dst.step()
    dl.step()
    assert dl.base_lrs == [1.0, 1.0, 0.01]
    assert [g["lr"] for g in dst.param_groups] == pytest.approx([1 / 3, 1 / 3, 0.01 / 3])


def test_cyclic_scheduler_remap_after_split():
    pr = _portable()
    m = _model()
    a, b = m[0].weight, m[1].weight
    c = torch.nn.Parameter(torch.zeros(4, 4))
    src = torch.optim.SGD([{"params": [a], "lr": 1.0}, {"params": [b], "lr": 0.01}], momentum = 0.9)
    sch = torch.optim.lr_scheduler.CyclicLR(src, [0.1, 0.001], [1.0, 0.01], step_size_up = 2)
    for _ in range(3):
        src.step()
        sch.step()
    dst = _split_optimizer(a, b, c)
    for g in dst.param_groups:
        g["momentum"] = 0.9
    dl = torch.optim.lr_scheduler.CyclicLR(dst, [0.1, 0.1, 0.001], [1.0, 1.0, 0.01], step_size_up = 2)
    dl.load_state_dict(pr.remap_scheduler_state(dst, sch.state_dict()))
    for _ in range(3):
        src.step()
        sch.step()
        dst.step()
        dl.step()
    want = [g["lr"] for g in src.param_groups]
    assert [g["lr"] for g in dst.param_groups] == pytest.approx([want[0], want[0], want[1]])
    assert len(dl.base_momentums) == len(dl.max_momentums) == 3


@pytest.mark.parametrize(
    "case", ["resume", "midswap", "disabled", "short", "scheduler", "packed", "full"]
)
def test_plain_trainer_sharded_adam_resume(case, tmp_path, monkeypatch):
    import torch.distributed.checkpoint as dcp
    from types import SimpleNamespace

    pr = _portable()
    model, named = _named([(1e-3, 0.1), (1e-5, 0.0)])
    named["state"]["0.weight"]["exp_avg"].fill_(0.25)
    if case == "packed":
        named["state"]["0.weight"]["exp_avg"] = torch.zeros(4, 4, dtype = torch.uint8)
    directory = tmp_path / "optimizer_dcp"
    dcp.save(named, checkpoint_id = directory)
    opt = torch.optim.AdamW([{"params": [p]} for p in reversed(list(model.parameters()))])
    lr = torch.optim.lr_scheduler.StepLR(opt, step_size = 3)
    if case != "scheduler":
        state = dict(lr.state_dict(), last_epoch = 7, base_lrs = [1e-3, 1e-5])
        torch.save(state, tmp_path / "scheduler.pt")
    trainer = SimpleNamespace(
        model = model,
        optimizer = opt,
        lr_scheduler = lr,
        _load_optimizer_and_scheduler = lambda path: "ordinary",
    )
    assert pr.install_portable_resume(trainer)
    monkeypatch.setenv("UNSLOTH_FSDP2_DCP_TO_FULL", "1")
    if case == "disabled":
        monkeypatch.delenv("UNSLOTH_FSDP2_DCP_TO_FULL")
        monkeypatch.setattr(
            dcp.FileSystemReader, "read_metadata", lambda self: pytest.fail("read DCP")
        )
    elif case == "short":
        next(directory.glob("*.distcp")).write_bytes(b"")
    elif case == "midswap":
        directory.rename(tmp_path / "optimizer_dcp.tmp-2")
    elif case == "full":
        (tmp_path / "optimizer.pt").touch()
        assert trainer._load_optimizer_and_scheduler(tmp_path) == "ordinary"
        return
    if case not in ("resume", "midswap"):
        why = {
            "disabled": "UNSLOTH_FSDP2_DCP_TO_FULL",
            "short": "incomplete optimizer checkpoint",
            "scheduler": "scheduler.pt",
            "packed": "dense Adam moments",
        }
        with pytest.raises(RuntimeError, match = why[case]):
            trainer._load_optimizer_and_scheduler(tmp_path)
        assert not opt.state
        return
    trainer._load_optimizer_and_scheduler(tmp_path)
    assert lr.last_epoch == 7 and lr.base_lrs == [1e-5, 1e-3]
    assert [g["lr"] for g in opt.param_groups] == lr.base_lrs
    for name, p in model.named_parameters():
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(opt.state[p][key], named["state"][name][key])
