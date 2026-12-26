# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(REPO, "unsloth", "optimizers", "own_8bit.py")


@pytest.fixture(scope = "module", autouse = True)
def _only_marked_weights():
    # The floor for marked weights alone, as with UNSLOTH_8BIT_SECOND_MOMENT_FLOOR=0 (own_8bit.floors_second_moment).
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR", "0")
        yield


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

    def __getattr__(self, name):
        # lion_8bit_blockwise_step, lion_32bit_step, ademamix_8bit_blockwise_step, ademamix_32bit_step
        if not name.endswith("_step") or name.startswith("_"):
            raise AttributeError(name)

        def step(*args):
            if self.fail is not None:
                raise self.fail
            self.calls.append((name[: -len("_step")], args))

        return step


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
    monkeypatch.setitem(
        sys.modules, spec.name, own
    )  # Dynamo looks traced functions' modules up by name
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
    families = []

    def kernels_for(
        p,
        g,
        tensors,
        family = "adam",
    ):
        families.append(family)
        on = own.own_8bit_enabled() if family == "adam" else own.own_8bit_enabled(family)
        return kernels if on else None

    monkeypatch.setattr(own, "_kernels_for", kernels_for)
    lion_decay = {"decoupled": True}
    monkeypatch.setattr(
        own, "_lion_decoupled", lambda device: lion_decay["decoupled"], raising = False
    )
    monkeypatch.delenv("UNSLOTH_OWN_8BIT_OPTIM", raising = False)
    monkeypatch.setattr(
        own, "MIN_PER_WEIGHT_NUMEL", 0
    )  # route every size; test_small_* checks the default
    assert own.patch_bitsandbytes_optimizers() is True
    assert own.patch_bitsandbytes_optimizers() is False
    return types.SimpleNamespace(
        own = own,
        F = F,
        opt = opt,
        calls = calls,
        kernels = kernels,
        multi = multi,
        families = families,
        lion_decay = lion_decay,
    )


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
    [("momentum", {}), ("rmsprop", {}), ("adagrad", {}), ("lamb", {}), ("lars", {}), ("adam", {"skip_zeros": True}),
     ("lion", {"skip_zeros": True}), ("ademamix", {"skip_zeros": True})],
)  # fmt: skip
def test_other_optimizers_and_options_stay_on_bnb(env, name, kwargs):
    p, g, (s1, s2, q1, q2, a1, a2) = _operands()
    env.F.optimizer_update_8bit_blockwise(
        name, g, p, s1, s2, 0.9, 0.99, 0.0, 0.0, 1e-8, 1, 1e-3, q1, q2, a1, a2, **kwargs
    )
    assert env.calls == [("bnb8", name)] and env.kernels.calls == []
    p, g, (s1, s2) = _operands(eight = False)
    env.F.optimizer_update_32bit(name, g, p, s1, 0.9, 1e-8, 1, 1e-3, s2, 0.99, **kwargs)
    assert env.calls[-1] == ("bnb32", name) and env.kernels.calls == []


def test_lion_routed_with_bnb_argument_order(env):
    # bitsandbytes' Optimizer1State.update_step: state2 / qmap2 / absmax2 None, beta3 / alpha 0
    p, g, (s1, _, q1, _, a1, _) = _operands()
    env.F.optimizer_update_8bit_blockwise(
        "lion", g, p, s1, None, 0.9, 0.99, 0.0, 0.0, 1e-8, 4, torch.tensor(1e-4), q1, None, a1, None, 0.1,
        gnorm_scale = 1.0,
    )  # fmt: skip
    p32, g32, (s32, _) = _operands(eight = False)
    env.F.optimizer_update_32bit(
        "lion",
        g32,
        p32,
        s32,
        0.9,
        1e-8,
        4,
        1e-4,
        None,
        0.99,
        0.0,
        0.0,
        0.1,
        1.0,
        None,
        max_unorm = 0.0,
    )
    assert env.calls == []
    (k8, args8), (k32, args32) = env.kernels.calls
    assert k8 == "lion_8bit_blockwise" and k32 == "lion_32bit"
    assert args8[0] is p and args8[1] is g and args8[2] is s1 and args8[3] is q1 and args8[4] is a1
    assert args8[5:] == (4, pytest.approx(1e-4), 0.9, 0.99, 0.1, 1.0)
    assert args32[0] is p32 and args32[2] is s32 and args32[3:] == (4, 1e-4, 0.9, 0.99, 0.1, 1.0)
    assert env.own.ROUTED["lion_8bit"] == 1 and env.own.ROUTED["lion_32bit"] == 1
    assert env.own.ROUTED["8bit"] == 0 and set(env.families) == {"lion"}


def test_lion_32bit_l2_decay_stays_on_bnb(env):
    # bitsandbytes <= 0.49 adds wd * p to the gradient in its 32-bit Lion: with weight decay its own kernel runs
    env.lion_decay["decoupled"] = False
    p, g, (s1, _) = _operands(eight = False)
    env.F.optimizer_update_32bit(
        "lion", g, p, s1, 0.9, 1e-8, 4, 1e-4, None, 0.99, 0.0, 0.0, 0.1, 1.0
    )
    assert env.calls == [("bnb32", "lion")] and env.kernels.calls == []
    env.F.optimizer_update_32bit(
        "lion", g, p, s1, 0.9, 1e-8, 4, 1e-4, None, 0.99, 0.0, 0.0, 0.0, 1.0
    )
    assert env.kernels.calls[-1][0] == "lion_32bit"


def test_ademamix_routed_with_bnb_argument_order(env):
    n = 512
    p, g = torch.zeros(n), torch.ones(n)
    s1, s2 = torch.zeros(2, n, dtype = torch.uint8), torch.zeros(n, dtype = torch.uint8)
    q1, q2, a1, a2 = torch.zeros(256), torch.zeros(256), torch.zeros(2, 2), torch.zeros(2)
    env.F.optimizer_update_8bit_blockwise(
        "ademamix", g, p, s1, s2, 0.9, 0.999, 0.9999, 5.0, 1e-8, 3, 1e-3, q1, q2, a1, a2, 0.01,
        gnorm_scale = 1.0,
    )  # fmt: skip
    t1, t2 = torch.zeros(2, n), torch.zeros(n)
    env.F.optimizer_update_32bit(
        "ademamix", g, p, t1, 0.9, 1e-8, 3, 1e-3, t2, 0.999, 0.9999, 5.0, 0.01, gnorm_scale = 1.0
    )
    assert env.calls == []
    (k8, args8), (k32, args32) = env.kernels.calls
    assert k8 == "ademamix_8bit_blockwise" and k32 == "ademamix_32bit"
    assert all(x is y for x, y in zip(args8[:8], (p, g, s1, s2, q1, q2, a1, a2)))
    assert args8[8:] == (3, 1e-3, 0.9, 0.999, 0.9999, 5.0, 1e-8, 0.01, 1.0)
    assert args32[2] is t1 and args32[3] is t2
    assert args32[4:] == (3, 1e-3, 0.9, 0.999, 0.9999, 5.0, 1e-8, 0.01, 1.0)
    assert env.own.ROUTED["ademamix_8bit"] == 1 and env.own.ROUTED["ademamix_32bit"] == 1


def test_ademamix_8bit_block_tail_stays_on_bnb(env):
    # n % 256 != 0: bitsandbytes' slow-EMA absmax slots differ from Unsloth's, so the weight keeps one layout
    n = 300
    p, g = torch.zeros(n), torch.ones(n)
    s1, s2 = torch.zeros(2, n, dtype = torch.uint8), torch.zeros(n, dtype = torch.uint8)
    q1, q2, a1, a2 = torch.zeros(256), torch.zeros(256), torch.zeros(2, 2), torch.zeros(2)
    env.F.optimizer_update_8bit_blockwise(
        "ademamix", g, p, s1, s2, 0.9, 0.999, 0.9999, 5.0, 1e-8, 3, 1e-3, q1, q2, a1, a2, 0.01
    )
    assert env.calls == [("bnb8", "ademamix")] and env.kernels.calls == []
    # 32-bit state has no absmax: any size is routed
    env.F.optimizer_update_32bit(
        "ademamix", g, p, torch.zeros(2, n), 0.9, 1e-8, 3, 1e-3, torch.zeros(n), 0.999, 0.9999, 5.0
    )
    assert env.kernels.calls[-1][0] == "ademamix_32bit"


@pytest.mark.parametrize(
    "value, routed",
    [("0", set()), ("1", {"adam", "lion", "ademamix"}), ("adam", {"adam"}),
     ("lion, ademamix", {"lion", "ademamix"}), ("off", set()), ("Lion", {"lion"})],
)  # fmt: skip
def test_per_family_switch(env, monkeypatch, value, routed):
    monkeypatch.setenv("UNSLOTH_OWN_8BIT_OPTIM", value)
    p, g, (s1, s2, q1, q2, a1, a2) = _operands(n = 512)
    env.F.optimizer_update_8bit_blockwise(
        "adam", g, p, s1, s2, 0.9, 0.99, 0.0, 0.0, 1e-8, 1, 1e-3, q1, q2, a1, a2
    )
    env.F.optimizer_update_8bit_blockwise(
        "lion", g, p, s1, None, 0.9, 0.99, 0.0, 0.0, 1e-8, 1, 1e-3, q1, None, a1, None
    )
    env.F.optimizer_update_32bit(
        "ademamix",
        g,
        p,
        torch.zeros(2, 512),
        0.9,
        1e-8,
        1,
        1e-3,
        torch.zeros(512),
        0.99,
        0.999,
        5.0,
    )
    names = {"adam" if k in ("8bit", "32bit") else k.split("_")[0] for k, _ in env.kernels.calls}
    assert names == routed
    assert {name for _, name in env.calls} == {"adam", "lion", "ademamix"} - routed
    assert env.own.own_8bit_enabled("adam") == ("adam" in routed)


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


def test_step_multi_tensor_for_adam_paged_or_not(env, monkeypatch):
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
    assert len(env.multi) == 2 and env.own.ROUTED["multi_tensor"] == 2
    one = env.opt.Optimizer1State([w], {"lr": 1e-3})
    one.step()
    assert env.calls == [("bnb_step", "Optimizer1State")]
    monkeypatch.setenv("UNSLOTH_OWN_8BIT_OPTIM", "0")
    two.step()
    two.is_paged = False
    two.step()
    assert len(env.multi) == 2 and env.calls[-2:] == [("bnb_step", "Optimizer2State")] * 2


def test_paged_step_fences_the_device_it_launched_on(env, monkeypatch):
    """The end-of-step synchronize goes to the device the launch ran on (weights with gradients), not the first
    weight's: an inactive first weight on cuda:0 and an active one on cuda:1 fence cuda:1."""
    launched = torch.device("cuda", 1)

    def multi(o, base2, base8):
        env.multi.append(type(o).__name__)
        o.__dict__["_unsloth_multi_tensor_device"] = launched
        return True

    monkeypatch.setattr(env.own._stand_in(), "_multi_tensor_step", multi)
    synced = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device = None: synced.append(device))
    idle, active = torch.nn.Parameter(torch.zeros(4)), torch.nn.Parameter(torch.zeros(4))
    active.grad = torch.ones(4)
    two = env.opt.Optimizer2State([idle, active], {"lr": 1e-3})
    two.initialized, two.optimizer_name, two.is_paged = True, "adam", True
    two.step()
    assert env.multi == ["Optimizer2State"] and synced == [launched]
    two.is_paged = False  # not paged: no fence, as before
    two.step()
    assert synced == [launched]


class _GradProbe:
    """A CUDA weight stand-in that records every read of its gradient."""

    is_cuda = True

    def __init__(
        self,
        index,
        reads,
        grad = None,
    ):
        self.device, self._reads, self._grad = torch.device("cuda", index), reads, grad

    @property
    def grad(self):
        self._reads.append(self.device.index)
        return self._grad


def test_declined_paged_step_fences_the_weights_device(env, monkeypatch):
    """bitsandbytes' own paged step (the launch declined, e.g. by the fit gate) fences the current device only: the
    wrapper also fences the device its weights stepped on when another one is current, and adds nothing otherwise."""
    monkeypatch.setattr(env.own._stand_in(), "_multi_tensor_step", lambda o, base2, base8: False)
    monkeypatch.setattr(env.own, "match_installed_decay_order", lambda device: True)
    synced = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device = None: synced.append(device))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    current = {"index": 0}
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current["index"])
    two = env.opt.Optimizer2State([torch.nn.Parameter(torch.zeros(4))], {"lr": 1e-3})
    two.initialized, two.optimizer_name, two.is_paged = True, "adam", True
    reads = []
    two.param_groups[0]["params"] = [_GradProbe(0, reads), _GradProbe(1, reads, grad = object())]
    two.step()
    assert env.calls[-1] == ("bnb_step", "Optimizer2State") and synced == [torch.device("cuda", 1)]
    current["index"] = 1  # bitsandbytes' own fence covers it
    two.step()
    assert synced == [torch.device("cuda", 1)]
    two.is_paged = False  # not paged: no fence, as before
    current["index"] = 0
    two.step()
    assert synced == [torch.device("cuda", 1)]


def test_unpaged_step_does_not_read_gradients_for_the_device(env, monkeypatch):
    """Unpaged optimizers take the first CUDA weight's device without reading gradients (a compiled caller would
    guard on gradient presence and recompile); paged ones take the device of the weights with gradients."""
    probed = []
    monkeypatch.setattr(
        env.own, "match_installed_decay_order", lambda device: probed.append(device.index) or True
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device = None: None)
    two = env.opt.Optimizer2State([torch.nn.Parameter(torch.zeros(4))], {"lr": 1e-3})
    two.initialized, two.optimizer_name, two.is_paged = True, "adam", False
    reads = []
    two.param_groups[0]["params"] = [_GradProbe(0, reads), _GradProbe(1, reads, grad = object())]
    two.step()
    assert reads == [] and probed == [0]
    two.is_paged = True
    two.step()
    assert reads[:2] == [0, 1] and probed == [0, 1]


def test_paged_step_under_compile_goes_straight_to_bnb(env, monkeypatch):
    """While compiling, a paged optimizer delegates before any device lookup (no new graph break); unpaged ones keep
    their routing."""
    w = torch.nn.Parameter(torch.zeros(4))
    two = env.opt.Optimizer2State([w], {"lr": 1e-3})
    two.initialized, two.optimizer_name, two.is_paged = True, "adam", True
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    two.step()
    assert env.multi == [] and env.calls == [("bnb_step", "Optimizer2State")]
    two.is_paged = False
    two.step()
    assert len(env.multi) == 1


def test_rocm_routes_the_adam_step(env, monkeypatch):
    # bitsandbytes' ROCm 8-bit Adam is one slow launch per weight: ROCm takes the multi-tensor launch, paged or not
    w = torch.nn.Parameter(torch.zeros(4))
    two = env.opt.Optimizer2State([w], {"lr": 1e-3})
    two.initialized = True
    two.optimizer_name = "adam"
    monkeypatch.setattr(env.own._stand_in(), "_is_rocm_torch", lambda torch: True)
    for paged in (False, True):
        two.is_paged = paged
        two.step()
    assert len(env.multi) == 2 and env.own.ROUTED["multi_tensor"] == 2
    assert env.calls == []


@pytest.mark.parametrize(
    "arch, routed",
    [("gfx1100", True), ("gfx1151", True), ("gfx1201", True), ("gfx942:sramecc+:xnack-", True),
     ("gfx90a:sramecc+:xnack-", True), ("gfx1030", False), ("gfx906:sramecc-:xnack-", False)],
)  # fmt: skip
def test_rocm_route_arch_gate(monkeypatch, arch, routed):
    # gfx1030's Triton backend fails on the Adam kernels: those GPUs keep bitsandbytes' step without trying
    spec = importlib.util.spec_from_file_location("_unsloth_own_8bit_arch", PATH)
    own = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(own)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda index: types.SimpleNamespace(gcnArchName = arch)
    )
    assert own._rocm_arch_ok(torch.device("cuda", 3)) is routed
    assert own._ROCM_ARCH_OK == {3: routed}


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
    env.own._stand_in()._multi_tensor_step = lambda o, base2, base8: False
    two.step()
    assert replaced == ["Optimizer2State"]


def test_lion_decay_probe_waits_while_tracing(monkeypatch):
    spec = importlib.util.spec_from_file_location("_unsloth_own_8bit_lion_probe", PATH)
    own = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(own)
    monkeypatch.setattr(
        own, "_native_32bit", lambda: lambda *a, **k: pytest.fail("probe ran while tracing")
    )
    monkeypatch.setattr(own, "_tracing", lambda: True)
    assert own._installed_lion_decay("cuda") == "retry"
    assert own._lion_decoupled("cuda") is False and own._LION_DECAY == []


def test_small_lion_ademamix_weights_keep_bitsandbytes(env, monkeypatch):
    """Lion / AdEMAMix launch once per weight: below MIN_PER_WEIGHT_NUMEL (LoRA adapters, norms) the step is launch
    bound and bitsandbytes' own launch is as cheap, so those weights keep it; larger ones route."""
    monkeypatch.setattr(env.own, "MIN_PER_WEIGHT_NUMEL", 1 << 16)
    for n, routed in ((4096, False), (1 << 16, True)):
        before = (len(env.calls), len(env.kernels.calls))
        p, g = torch.zeros(n), torch.ones(n)
        s1 = torch.zeros(n)
        env.F.optimizer_update_32bit(
            "lion", g, p, s1, 0.9, 1e-8, 4, 1e-4, None, 0.99, 0.0, 0.0, 0.0, 1.0
        )
        s1, s2 = torch.zeros(2 * n), torch.zeros(n)
        env.F.optimizer_update_32bit(
            "ademamix", g, p, s1, 0.9, 1e-8, 3, 1e-3, s2, 0.999, 0.9999, 5.0, 0.0, gnorm_scale = 1.0
        )
        bnb_calls = len(env.calls) - before[0]
        own_calls = len(env.kernels.calls) - before[1]
        assert (own_calls, bnb_calls) == ((2, 0) if routed else (0, 2)), (n, own_calls, bnb_calls)
    # Adam's per-weight route is not size gated
    assert env.own.MIN_PER_WEIGHT_NUMEL == 1 << 16


class _Paged(torch.Tensor):
    """Stands in for bitsandbytes' paged state: a tensor flagged is_paged."""


def _paged(t):
    t = t.as_subclass(_Paged)
    t.is_paged = True
    return t


def test_paged_state_reaches_the_kernel_through_a_device_alias(env, monkeypatch):
    # A weight bitsandbytes steps alone (an FSDP2 / tensor parallel local shard, or a declined one-launch step)
    # with paged state: the per-weight route hands Unsloth's kernel a device alias of the same managed memory.
    own = env.own
    aliases = {}

    def alias(t, device):
        aliases[id(t)] = t.as_subclass(torch.Tensor)  # same storage, no is_paged flag
        return aliases[id(t)]

    stand_in = own._stand_in()
    stand_in._paged_on = lambda t, device: True
    stand_in._concurrent_managed_access = lambda device: True
    monkeypatch.setattr(own, "_paged_alias", alias)
    p, g, ops = _operands()
    state1, state2 = _paged(ops[0]), _paged(ops[1])
    cuda = types.SimpleNamespace(type = "cuda", index = 0)
    # the gate reads only the weight's type and device: a stand-in CUDA weight
    monkeypatch.setattr(own, "_PLAIN", own._PLAIN + (types.SimpleNamespace,))
    a = {
        "optimizer_name": "adam",
        "p": types.SimpleNamespace(device = cuda),
        "state1": state1,
        "state2": state2,
    }
    out = own._paged_on_device(a)
    assert out is not a
    assert out["state1"] is aliases[id(state1)] and out["state2"] is aliases[id(state2)]
    assert not getattr(out["state1"], "is_paged", False)
    # unpaged state is passed through untouched; no device alias without concurrent managed access
    plain = {"p": a["p"], "state1": ops[0], "state2": ops[1]}
    assert own._paged_on_device(plain) is plain
    stand_in._concurrent_managed_access = lambda device: False
    assert own._paged_on_device(a) is a
    stand_in._concurrent_managed_access = lambda device: True
    stand_in._paged_on = lambda t, device: False  # managed memory of another device
    assert own._paged_on_device(a) is a
    # a CPU weight never gets an alias
    a_cpu = {"optimizer_name": "adam", "p": p, "state1": state1, "state2": state2}
    stand_in._paged_on = lambda t, device: True
    assert own._paged_on_device(a_cpu) is a_cpu


def test_route_wrapper_maps_paged_state_before_the_route(env, monkeypatch):
    own = env.own
    got = []
    monkeypatch.setitem(own._ROUTES_8BIT, "adam", (lambda a: got.append(a) or True, "8bit"))
    marker = {"mapped": True}
    monkeypatch.setattr(own, "_paged_on_device", lambda a: {**a, **marker})
    p, g, ops = _operands()
    env.F.optimizer_update_8bit_blockwise("adam", g, p, ops[0], ops[1], 0.9, 0.999, 0.0, 0.0, 1e-8, 1, 1e-3,
                                          ops[2], ops[3], ops[4], ops[5])  # fmt: skip
    assert got and got[0]["mapped"] is True


def _paged_gates(own, monkeypatch):
    stand_in = own._stand_in()
    stand_in._paged_on = lambda t, device: True
    stand_in._concurrent_managed_access = lambda device: True
    monkeypatch.setattr(own, "_PLAIN", own._PLAIN + (types.SimpleNamespace,))
    return types.SimpleNamespace(device = types.SimpleNamespace(type = "cuda", index = 0))


def test_paged_alias_not_built_when_the_family_is_switched_off(env, monkeypatch):
    own = env.own
    tried = []
    monkeypatch.setattr(
        own, "_paged_alias", lambda t, device: tried.append(t) or t.as_subclass(torch.Tensor)
    )
    p = _paged_gates(own, monkeypatch)
    _, _, ops = _operands()
    a = {"optimizer_name": "adam", "p": p, "state1": _paged(ops[0]), "state2": _paged(ops[1])}
    for value in ("0", "lion"):
        monkeypatch.setenv("UNSLOTH_OWN_8BIT_OPTIM", value)
        assert own._paged_on_device(a) is a
    assert tried == []
    monkeypatch.setenv("UNSLOTH_OWN_8BIT_OPTIM", "adam")
    assert own._paged_on_device(a) is not a and len(tried) == 2


def _alias_importer(monkeypatch, own, behaviour):
    import contextlib
    import ctypes

    import numpy as np

    class Producer(np.ndarray):
        pass

    calls = []
    real = torch.as_tensor

    def as_tensor(obj, **kwargs):
        if not hasattr(obj, "__cuda_array_interface__"):
            return real(obj, **kwargs)
        calls.append(kwargs)
        cai = obj.__cuda_array_interface__
        n, ptr = cai["shape"][0], cai["data"][0]
        array = np.ctypeslib.as_array((ctypes.c_uint8 * n).from_address(ptr)).view(Producer)
        array.owner = obj
        out = real(array)
        return out.clone() if behaviour(kwargs) == "copy" else out

    monkeypatch.setattr(torch, "as_tensor", as_tensor)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    return calls


def test_paged_alias_cache_lets_the_state_go(env, monkeypatch):
    import gc
    import weakref

    own = env.own
    _alias_importer(monkeypatch, own, lambda kwargs: "alias")
    t = torch.arange(64, dtype = torch.float32)
    alias = own._paged_alias(t, t.device)
    assert alias is not None and alias.data_ptr() == t.data_ptr()
    assert own._paged_alias(t, t.device) is alias
    ref = weakref.ref(t)
    del t
    gc.collect()
    assert ref() is None and own._PAGED_ALIASES == {}
    assert torch.equal(alias, torch.arange(64, dtype = torch.float32))
    alias.add_(1)
    assert alias[0].item() == 1.0


def test_paged_alias_never_copies_and_tries_once(env, monkeypatch):
    # torch < 2.9 imports managed memory on the device it was allocated under, then copies it to the requested one:
    # only memory of the weight's device is imported, always with that device explicit (never a default device)
    own = env.own
    monkeypatch.setattr(own, "_CAI_ON_REQUESTED_DEVICE", False, raising = False)
    calls = _alias_importer(monkeypatch, own, lambda kwargs: "alias")
    allocated_on = {}
    monkeypatch.setattr(own, "_pointer_device", lambda ptr: allocated_on.get(ptr), raising = False)
    t = torch.arange(64, dtype = torch.float32)
    allocated_on[t.data_ptr()] = 1
    weight_device = torch.device("cuda", 0)
    for _ in range(3):
        assert own._paged_alias(t, weight_device) is None
    assert calls == []  # never imported, so never copied
    u = torch.arange(64, dtype = torch.float32)
    allocated_on[u.data_ptr()] = None  # cannot be queried: left to bitsandbytes
    assert own._paged_alias(u, weight_device) is None and calls == []
    v = torch.arange(64, dtype = torch.float32)
    allocated_on[v.data_ptr()] = v.device.index
    alias = own._paged_alias(v, v.device)
    assert calls == [{"device": v.device}]
    assert alias is not None and alias.data_ptr() == v.data_ptr()


def test_paged_alias_out_of_memory_propagates(env, monkeypatch):
    import contextlib

    own = env.own

    def oom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("injected")

    monkeypatch.setattr(torch, "as_tensor", oom)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    with pytest.raises(torch.cuda.OutOfMemoryError):
        own._paged_alias(torch.ones(8), torch.device("cpu"))


def _bnb_update_8bit_blockwise(
    optimizer_name, g, p, state1, state2, beta1, beta2, beta3, alpha, eps, step, lr, qmap1, qmap2, absmax1, absmax2,
    weight_decay = 0.0, gnorm_scale = 1.0, skip_zeros = False,
):  # fmt: skip
    return p + g + state1


def test_paged_check_adds_no_compile_guard(env, monkeypatch):
    own = env.own
    monkeypatch.setitem(own._ROUTES_8BIT, "adam", (lambda a: False, "8bit"))
    wrapped = own._route_8bit_blockwise(_bnb_update_8bit_blockwise)
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    def loss(p, g, s1, s2):
        return wrapped(
            "adam", g, p, s1, s2, 0.9, 0.99, 0.0, 0.0, 1e-8, 1, 1e-3, None, None, None, None
        )

    torch._dynamo.reset()
    compiled = torch.compile(loss, backend = backend)
    for paged in (False, True):
        s1, s2 = torch.ones(8), torch.ones(8)
        if paged:
            s1.is_paged = s2.is_paged = True
        assert torch.equal(compiled(torch.zeros(8), torch.ones(8), s1, s2), torch.full((8,), 2.0))
    torch._dynamo.reset()
    assert len(graphs) == 1
