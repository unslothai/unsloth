# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Pinned optimizer state admission keeps a running total: no re-sum of every charge per buffer. CPU only."""

import builtins
import importlib.util
import os

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.path.join(_ROOT, "unsloth", "optimizers", "state_offload.py")


def _module():
    spec = importlib.util.spec_from_file_location("_unsloth_state_offload_charges", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakePin:
    def __init__(self):
        self.real = torch.empty
        self.pinned = []

    def __call__(
        self,
        *args,
        pin_memory = False,
        **kwargs,
    ):
        out = self.real(*args, **kwargs)
        if pin_memory:
            self.pinned.append(out)
        return out

    def is_pinned(self, t):
        return any(t is x for x in self.pinned)


def _owners(module, n, budget):
    params = [torch.nn.Parameter(torch.zeros(4)) for _ in range(n)]
    owners = [
        module._StateOffloader(torch.optim.SGD([p], lr = 0.1), pin_budget = budget) for p in params
    ]
    return owners, params


def test_admission_does_not_resum_every_charge(monkeypatch):
    module = _module()
    monkeypatch.setattr(module, "_pin_budget_bytes", lambda: 1 << 40)
    seen = [0]

    def counting_sum(values, *args):
        values = list(values)
        seen[0] += len(values)
        return builtins.sum(values, *args)

    # Module globals shadow the builtin: every sum() inside state_offload is counted.
    module.sum = counting_sum
    budget = module._PinBudget()
    n = 2000
    owners, params = _owners(module, n, budget)
    for owner, p in zip(owners, params):
        for key in ("exp_avg", "exp_avg_sq"):
            assert owner._pin_allowed((p, key), 4096)
            owner.pinned[(p, key)] = 4096
    # Linear: at most one visit per charge over the whole admission, not n * (n - 1).
    assert seen[0] <= 2 * n, seen[0]
    assert builtins.sum(budget.pinned.values()) == 2 * n * 4096


def test_running_total_tracks_every_update(monkeypatch):
    module = _module()
    budget = module._PinBudget()
    pinned = budget.pinned
    total = lambda: builtins.sum(dict.values(pinned))
    pinned["a"] = 10
    pinned["b"] = 7
    pinned["a"] = 4  # replacement adds the difference
    pinned.setdefault("c", 3)
    pinned.setdefault("c", 99)
    pinned.update({"d": 5}, e = 6)
    assert pinned.pop("b") == 7 and pinned.pop("missing", None) is None
    del pinned["d"]
    for entry in [e for e in pinned if e == "e"]:
        del pinned[entry]
    assert dict(pinned) == {"a": 4, "c": 3}
    assert pinned.total == total() == 7
    pinned.popitem()
    assert pinned.total == total()
    pinned.clear()
    assert pinned.total == 0 and pinned == {}


def test_shared_budget_decisions_and_release(monkeypatch):
    module = _module()
    fake = _FakePin()
    monkeypatch.setattr(torch, "empty", fake)
    per = 256 * 4
    monkeypatch.setattr(module, "_pin_budget_bytes", lambda: 3 * per)
    budget = module._PinBudget()
    owners, _ = _owners(module, 4, budget)
    params = [torch.nn.Parameter(torch.zeros(256)) for _ in range(4)]
    host = torch.device("cpu")
    for i, (owner, p) in enumerate(zip(owners, params)):
        owner.params = [p]
        owner.optimizer.state[p]["exp_avg"] = torch.full((256,), float(i))
        owner.offload(device_of = lambda param, key, local: host)
    buffers = [o.buffers[(p, "exp_avg")] for o, p in zip(owners, params)]
    assert [fake.is_pinned(b) for b in buffers] == [True, True, True, False]
    assert builtins.sum(budget.pinned.values()) == 3 * per
    # Same-size replacement of an admitted entry fits; one byte more than the cap does not.
    assert owners[0]._pin_allowed((params[0], "exp_avg"), per)
    assert not owners[3]._pin_allowed((params[3], "other"), 1)
    released = owners[1].release_pinned()
    assert released == per
    assert (params[1], "exp_avg") not in budget.pinned
    assert {e[0] for e in budget.pinned} == {params[0], params[2]}
    assert builtins.sum(budget.pinned.values()) == 2 * per
    assert torch.equal(owners[1].optimizer.state[params[1]]["exp_avg"], torch.full((256,), 1.0))
