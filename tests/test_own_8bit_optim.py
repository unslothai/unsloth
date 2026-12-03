# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Which bitsandbytes optimizer calls reach Unsloth's kernels, on CPU, with own_8bit.py loaded by path."""

import importlib.util
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(REPO, "unsloth", "optimizers", "own_8bit.py")


class _Kernels:
    def __init__(self, fail = None):
        self.calls = []
        self.fail = fail

    def adam_8bit_blockwise_step(self, *args):
        if self.fail is not None:
            raise self.fail
        self.calls.append(("8bit", args))

    def adam_32bit_step(self, *args):
        if self.fail is not None:
            raise self.fail
        self.calls.append(("32bit", args))


class Adam8bitUnsupported(ValueError):
    pass


def _fake_bnb():
    calls = []

    def optimizer_update_8bit_blockwise(
        optimizer_name, g, p, state1, state2, beta1, beta2, beta3, alpha, eps, step, lr, qmap1, qmap2,
        absmax1, absmax2, weight_decay = 0.0, gnorm_scale = 1.0, skip_zeros = False,
    ):  # fmt: skip
        calls.append(("bnb8", optimizer_name))

    def optimizer_update_32bit(
        optimizer_name, g, p, state1, beta1, eps, step, lr, state2 = None, beta2 = 0.0, beta3 = 0.0,
        alpha = 0.0, weight_decay = 0.0, gnorm_scale = 1.0, unorm_vec = None, max_unorm = 0.0,
        skip_zeros = False,
    ):  # fmt: skip
        calls.append(("bnb32", optimizer_name))

    F = types.ModuleType("bitsandbytes.functional")
    F.optimizer_update_8bit_blockwise = optimizer_update_8bit_blockwise
    F.optimizer_update_32bit = optimizer_update_32bit

    class Optimizer8bit(torch.optim.Optimizer):
        def step(self, closure = None):
            calls.append(("bnb_step", type(self).__name__))

    class Optimizer2State(Optimizer8bit):
        pass

    class Optimizer1State(Optimizer8bit):
        pass

    opt = types.ModuleType("bitsandbytes.optim.optimizer")
    opt.Optimizer8bit, opt.Optimizer2State, opt.Optimizer1State = (
        Optimizer8bit,
        Optimizer2State,
        Optimizer1State,
    )
    root = types.ModuleType("bitsandbytes")
    root.functional = F
    root.optim = types.ModuleType("bitsandbytes.optim")
    root.optim.optimizer = opt
    return root, F, opt, calls


@pytest.fixture
def env(monkeypatch):
    spec = importlib.util.spec_from_file_location("_unsloth_own_8bit_under_test", PATH)
    own = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(own)
    root, F, opt, calls = _fake_bnb()
    for name, module in (
        ("bitsandbytes", root),
        ("bitsandbytes.functional", F),
        ("bitsandbytes.optim", root.optim),
        ("bitsandbytes.optim.optimizer", opt),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    kernels = _Kernels()
    multi = []

    stand_in = types.SimpleNamespace(
        _multi_tensor_step = lambda o, base2, base8: multi.append((type(o).__name__, base2, base8))
        or True,
        _triton_failed = lambda error: True,
        _is_rocm_torch = lambda torch: False,
    )
    monkeypatch.setattr(own, "_stand_in", lambda: stand_in)
    monkeypatch.setattr(
        own, "_kernels_for", lambda p, g, tensors: kernels if own.own_8bit_enabled() else None
    )
    monkeypatch.delenv("UNSLOTH_OWN_8BIT_OPTIM", raising = False)
    assert own.patch_bitsandbytes_optimizers() is True
    assert own.patch_bitsandbytes_optimizers() is False
    return types.SimpleNamespace(own = own, F = F, opt = opt, calls = calls, kernels = kernels, multi = multi)


def _operands(n = 300, eight = True):
    p = torch.zeros(n)
    g = torch.ones(n)
    if eight:
        blocks = (n + 255) // 256
        return p, g, (
            torch.zeros(n, dtype = torch.uint8), torch.zeros(n, dtype = torch.uint8), torch.zeros(256),
            torch.zeros(256), torch.zeros(blocks), torch.zeros(blocks),
        )  # fmt: skip
    return p, g, (torch.zeros(n), torch.zeros(n))


def test_adam_8bit_blockwise_routed_with_bnb_argument_order(env):
    p, g, (s1, s2, q1, q2, a1, a2) = _operands()
    env.F.optimizer_update_8bit_blockwise(
        "adam", g, p, s1, s2, 0.9, 0.995, 0.0, 0.0, 1e-7, 3, torch.tensor(2e-4), q1, q2, a1, a2,
        0.01, gnorm_scale = 0.5,
    )  # fmt: skip
    assert env.calls == []
    ((kind, args),) = env.kernels.calls
    assert kind == "8bit"
    assert args[0] is p and args[1] is g and args[2] is s1 and args[3] is s2
    assert args[4] is q1 and args[5] is q2 and args[6] is a1 and args[7] is a2
    assert args[8:] == (3, pytest.approx(2e-4), 0.9, 0.995, 1e-7, 0.01, 0.5)
    assert env.own.ROUTED["8bit"] == 1


def test_adam_32bit_routed_and_unorm_kept_on_bnb(env):
    p, g, (s1, s2) = _operands(eight = False)
    env.F.optimizer_update_32bit(
        "adam", g, p, s1, 0.9, 1e-8, 1, 1e-3, s2, 0.999, 0.0, 0.0, 0.0, 1.0, None, 0.0
    )
    assert env.kernels.calls[-1][0] == "32bit"
    assert env.kernels.calls[-1][1][4:] == (1, 1e-3, 0.9, 0.999, 1e-8, 0.0, 1.0)
    env.F.optimizer_update_32bit(
        "adam",
        g,
        p,
        s1,
        0.9,
        1e-8,
        1,
        1e-3,
        s2,
        0.999,
        0.0,
        0.0,
        0.0,
        1.0,
        torch.zeros(1),
        max_unorm = 1.0,
    )
    assert env.calls == [("bnb32", "adam")]


@pytest.mark.parametrize(
    "name, kwargs",
    [("lion", {}), ("ademamix", {}), ("adam", {"skip_zeros": True})],
)
def test_other_optimizers_and_options_stay_on_bnb(env, name, kwargs):
    p, g, (s1, s2, q1, q2, a1, a2) = _operands()
    env.F.optimizer_update_8bit_blockwise(
        name, g, p, s1, s2, 0.9, 0.99, 0.0, 0.0, 1e-8, 1, 1e-3, q1, q2, a1, a2, **kwargs
    )
    assert env.calls == [("bnb8", name)] and env.kernels.calls == []


def test_kill_switch_read_per_call(env, monkeypatch):
    p, g, (s1, s2, q1, q2, a1, a2) = _operands()
    args = ("adam", g, p, s1, s2, 0.9, 0.99, 0.0, 0.0, 1e-8, 1, 1e-3, q1, q2, a1, a2)
    monkeypatch.setenv("UNSLOTH_OWN_8BIT_OPTIM", "0")
    env.F.optimizer_update_8bit_blockwise(*args)
    assert env.calls == [("bnb8", "adam")] and env.kernels.calls == []
    monkeypatch.setenv("UNSLOTH_OWN_8BIT_OPTIM", "1")
    env.F.optimizer_update_8bit_blockwise(*args)
    assert len(env.kernels.calls) == 1


def test_unsupported_kernel_input_falls_back_to_bnb(env):
    env.kernels.fail = Adam8bitUnsupported("odd layout")
    p, g, (s1, s2, q1, q2, a1, a2) = _operands()
    env.F.optimizer_update_8bit_blockwise(
        "adam", g, p, s1, s2, 0.9, 0.99, 0.0, 0.0, 1e-8, 1, 1e-3, q1, q2, a1, a2
    )
    assert env.calls == [("bnb8", "adam")]


def test_step_multi_tensor_for_adam_only_and_never_paged(env, monkeypatch):
    w = torch.nn.Parameter(torch.zeros(4))
    two = env.opt.Optimizer2State([w], {"lr": 1e-3})
    two.initialized = True
    two.optimizer_name = "adam"
    two.is_paged = False
    two.step()
    assert env.multi == [("Optimizer2State", env.opt.Optimizer2State, env.opt.Optimizer8bit)]
    assert env.own.ROUTED["multi_tensor"] == 1
    two.is_paged = True
    two.step()
    one = env.opt.Optimizer1State([w], {"lr": 1e-3})
    one.step()
    assert env.calls == [("bnb_step", "Optimizer2State"), ("bnb_step", "Optimizer1State")]
    monkeypatch.setenv("UNSLOTH_OWN_8BIT_OPTIM", "0")
    two.is_paged = False
    two.step()
    assert len(env.multi) == 1 and env.calls[-1] == ("bnb_step", "Optimizer2State")


def test_step_stays_on_bnb_under_rocm(env, monkeypatch):
    w = torch.nn.Parameter(torch.zeros(4))
    two = env.opt.Optimizer2State([w], {"lr": 1e-3})
    two.initialized = True
    two.optimizer_name = "adam"
    two.is_paged = False
    monkeypatch.setattr(env.own._stand_in(), "_is_rocm_torch", lambda torch: True)
    two.step()
    assert env.multi == [] and env.own.ROUTED["multi_tensor"] == 0
    assert env.calls == [("bnb_step", "Optimizer2State")]


def test_stand_in_is_never_patched(monkeypatch):
    spec = importlib.util.spec_from_file_location("_unsloth_own_8bit_shim", PATH)
    own = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(own)
    root, F, opt, calls = _fake_bnb()
    root.__unsloth_shim__ = True
    monkeypatch.setitem(sys.modules, "bitsandbytes", root)
    assert own.patch_bitsandbytes_optimizers() is False
    assert not getattr(F.optimizer_update_8bit_blockwise, "_unsloth_own_8bit", False)


def test_kernel_gate_declines_cpu_and_paged(monkeypatch):
    spec = importlib.util.spec_from_file_location("_unsloth_own_8bit_gate", PATH)
    own = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(own)
    monkeypatch.setattr(
        own, "_stand_in", lambda: pytest.fail("CPU operands must be declined first")
    )
    p, g, operands = _operands()
    assert own._kernels_for(p, g, operands) is None
    monkeypatch.setenv("UNSLOTH_OWN_8BIT_OPTIM", "0")
    assert own._kernels_for(p, g, operands) is None


def test_step_routing_survives_a_later_optimizer8bit_step_replacement(env):
    replaced = []
    env.opt.Optimizer8bit.step = lambda self, closure = None: replaced.append(type(self).__name__)
    w = torch.nn.Parameter(torch.zeros(4))
    two = env.opt.Optimizer2State([w], {"lr": 1e-3})
    two.initialized, two.optimizer_name, two.is_paged = True, "adam", False
    two.step()
    assert len(env.multi) == 1 and replaced == []
    two.is_paged = True
    two.step()
    assert replaced == ["Optimizer2State"]
