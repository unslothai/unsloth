# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib
import importlib.util
import inspect
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LR = 1e-3


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, rel))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


own = _load("_unsloth_own_8bit_floor", "unsloth/optimizers/own_8bit.py")


def _maps():
    functional = pytest.importorskip("bitsandbytes.functional")
    return [functional.create_dynamic_map(signed = signed).float() for signed in (True, False)]


def _grad(step, dtype = torch.float32):
    first = torch.randn(16, 256, generator = torch.Generator().manual_seed(0)) * 1e-2
    return (first if step == 1 else torch.zeros_like(first)).to(dtype)


def _shim_steps(
    name,
    steps,
    floor,
    state = None,
    lift = False,
    weights = None,
):
    q1, q2 = _maps()
    p = torch.zeros(16, 256)
    if state is None:
        many = 2 if name == "ademamix" else 1
        state = [
            torch.full((many, 16, 256) if many == 2 else (16, 256), 127, dtype = torch.uint8),
            torch.zeros(16, 256, dtype = torch.uint8),
            torch.zeros((2, 16) if many == 2 else 16),
            torch.zeros(16),
        ]
        zero = int((q1 == 0).nonzero()[0])
        # bitsandbytes starts at code 0, which reads as -0.0 while absmax is 0.
        state[0].fill_(zero if weights is None else 0)
    s1, s2, a1, a2 = state
    if lift:
        own.lift_zero_second_moment(s1, s2, q1)
    largest = 0.0
    if name == "adam":
        module = _load("_shim_adam", "unsloth/bnb_shim/bitsandbytes/optim/_adam_torch.py")
        step_fn, extra = module.adam_8bit_blockwise_torch, ()
    else:
        package = os.path.join(REPO, "unsloth/bnb_shim/bitsandbytes/optim")
        if "_shim_optim" not in sys.modules:
            import types
            sys.modules["_shim_optim"] = types.ModuleType("_shim_optim")
            sys.modules["_shim_optim"].__path__ = [package]
        import importlib

        module = importlib.import_module("_shim_optim._lion_ademamix_torch")
        step_fn, extra = module.ademamix_8bit_blockwise_torch, (0.9999, 5.0)
    for step in steps:
        before = p.clone()
        step_fn(
            p, _grad(step), s1, s2, q1, q2, a1, a2, step, LR, 0.9, 0.999, *extra, 1e-8, 0.0,
            v_floor = floor,
        )  # fmt: skip
        largest = max(largest, (p - before).abs().max().item())
    if weights is not None:
        weights.append(p)
    return largest, state


@pytest.mark.parametrize("name", ["adam", "ademamix"])
def test_a_weight_whose_gradient_stops_does_not_jump(name):
    limit = (1.1 if name == "adam" else 7) * LR  # AdEMAMix adds alpha = 5 times the slow average
    assert _shim_steps(name, range(1, 6), False)[0] > 0.1
    assert _shim_steps(name, range(1, 6), True)[0] < limit
    # A checkpoint from before the floor holds the zeros: they are lifted once.
    _, saved = _shim_steps(name, [1], False)
    assert _shim_steps(name, range(2, 6), True, [t.clone() for t in saved])[0] > 0.1
    assert _shim_steps(name, range(2, 6), True, saved, lift = True)[0] < limit


@pytest.mark.parametrize("name", ["adam", "ademamix"])
def test_a_weight_that_never_had_a_gradient_stays(name, monkeypatch):
    # -0.0 too: bitsandbytes stores it as a small negative first moment, which moves the weight.
    busy = torch.rand(16, 256, generator = torch.Generator().manual_seed(1)) < 0.5
    signs = torch.where(
        torch.rand(16, 256, generator = torch.Generator().manual_seed(2)) < 0.5, 0.0, -0.0
    )
    noise = torch.randn(16, 256, generator = torch.Generator().manual_seed(3))
    monkeypatch.setitem(globals(), "_grad", lambda step: torch.where(busy, noise * step, signs))
    moved = {}
    for floor in (False, True):
        weights = []
        _shim_steps(name, range(1, 21), floor, weights = weights)
        moved[floor] = int((weights[0][~busy] != 0).sum())
        assert (weights[0][busy] != 0).all()
    assert moved[True] == 0 < moved[False]


def test_lion_starts_at_the_code_of_zero(monkeypatch):
    # A start at code 0 reads as -0.0: with a gradient of -0.0 the weight then moves by lr in every step.
    bnb = pytest.importorskip("bitsandbytes")
    base = bnb.optim.Lion8bit
    paged = []
    original = inspect.unwrap(base.init_state)  # Unsloth may already be imported
    monkeypatch.setattr(
        base, "init_state", own._lion_init_state(original, lambda *a: paged.append(a))
    )
    noise = torch.randn(16, 256, generator = torch.Generator().manual_seed(3))
    busy = torch.rand(16, 256, generator = torch.Generator().manual_seed(1)) < 0.5
    package = os.path.join(REPO, "unsloth/bnb_shim/bitsandbytes/optim")
    spec = importlib.util.spec_from_loader("_lion_start", loader = None, is_package = True)
    monkeypatch.setitem(sys.modules, "_lion_start", importlib.util.module_from_spec(spec))
    sys.modules["_lion_start"].__path__ = [package]
    step_fn = importlib.import_module("_lion_start._lion_ademamix_torch").lion_8bit_blockwise_torch
    moved, weights = {}, {}
    for switch in ("1", "0"):
        monkeypatch.setenv("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR", switch)
        p = torch.nn.Parameter(torch.zeros(16, 256))
        opt = base([p], lr = LR)
        opt.init_state(opt.param_groups[0], p, 0, 0)
        st = opt.state[p]
        assert (st["qmap1"][st["state1"].long()] == 0).all() == (switch == "1")
        for step in range(1, 21):
            grad = torch.where(busy, noise * (-1) ** (step // 3), -0.0)
            grad = -0.0 * grad.abs() if step < 4 else grad  # blocks without any gradient, too
            step_fn(
                p.data, grad, st["state1"], st["qmap1"], st["absmax1"], step, LR, 0.9, 0.99, 0.0
            )
        moved[switch], weights[switch] = int((p[~busy] != 0).sum()), p.detach()[busy]
    assert moved["1"] == 0 < moved["0"] and torch.equal(weights["1"], weights["0"])

    class Paged(base):
        def get_state_buffer(
            self,
            p,
            dtype = torch.float32,
        ):
            buffer = torch.zeros_like(p, dtype = dtype)
            buffer.is_paged = True
            return buffer

    monkeypatch.setenv("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR", "1")
    opt = Paged([p], lr = LR)
    opt.init_state(opt.param_groups[0], p, 0, 0)
    assert [a[1] for a in paged] == [127] and paged[0][0] is opt.state[p]["state1"]


def test_every_weight_is_floored_unless_switched_off(monkeypatch):
    p = torch.nn.Parameter(torch.zeros(4))
    monkeypatch.delenv("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR", raising = False)
    assert own.v_floor(p)
    monkeypatch.setenv("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR", "0")
    assert not own.v_floor(p)
    q1 = _maps()[0]
    s1, s2 = torch.full((4,), 255, dtype = torch.uint8), torch.zeros(4, dtype = torch.uint8)
    own.lift_zero_second_moment(s1, s2, q1)
    assert not s2.any()
    own._mark_v_floor(p)
    assert own.v_floor(p)


def test_zeros_from_a_checkpoint_are_lifted_before_the_first_step():
    bnb = pytest.importorskip("bitsandbytes")
    p = torch.nn.Parameter(torch.zeros(16, 256))
    opt = bnb.optim.AdamW8bit([p], lr = LR, weight_decay = 0.0)
    q1, q2 = _maps()
    zero = int((q1 == 0).nonzero()[0])
    codes = torch.full((16, 256), zero, dtype = torch.uint8)
    codes[0] = 200
    opt.state[p] = dict(
        step = 1, state1 = codes, state2 = torch.zeros(16, 256, dtype = torch.uint8), qmap1 = q1, qmap2 = q2,
        absmax1 = torch.ones(16), absmax2 = torch.ones(16),
    )  # fmt: skip
    assert own.lift_loaded_zeros(opt) and own.lift_loaded_zeros(opt)
    assert not own.lift_loaded_zeros(bnb.optim.Lion8bit([p], lr = LR))
    seen = []
    opt.register_step_pre_hook(lambda *a: seen.append(opt.state[p]["state2"].clone()))
    p.grad = None
    opt.step()
    assert len(seen) == 1 and (seen[0][0] == 1).all() and not seen[0][1:].any()


def test_a_step_on_another_kernel_reads_no_zero_second_moment(monkeypatch):
    seen = []

    def update(optimizer_name, g, p, state1, state2, beta1, beta2, beta3, alpha, eps, step, lr, qmap1, qmap2,
               absmax1, absmax2, weight_decay = 0.0, gnorm_scale = 1.0, skip_zeros = False):  # fmt: skip
        seen.append(float(qmap2[0]))

    def step(name, q2):
        q1, codes = _maps()[0], (torch.zeros(512, dtype = torch.uint8) for _ in range(2))
        routed(name, torch.zeros(512), torch.zeros(512), *codes, 0.9, 0.999, 0.0, 0.0, 1e-8, 1, LR, q1, q2,
               torch.zeros(2), torch.zeros(2), skip_zeros = True)  # fmt: skip

    routed = own._route_8bit_blockwise(update)
    q2 = _maps()[1]
    smallest = float(q2[1])
    assert float(q2[0]) == 0 < smallest
    monkeypatch.setenv("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR", "0")
    step("adam", q2)
    monkeypatch.delenv("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR")
    step("lamb", q2)
    step("adam", q2)
    step("ademamix", q2)  # the same table: written once
    assert seen == [0.0, 0.0, smallest, smallest]
    assert torch.equal(q2[1:], _maps()[1][1:]) and (q2.diff() >= 0).all()


@pytest.mark.parametrize("name", ["adam", "ademamix"])
def test_a_table_without_a_zero_stops_the_jump(name, monkeypatch):
    maps = _maps()
    own._no_zero_second_moment(maps[1])
    monkeypatch.setitem(globals(), "_maps", lambda: maps)
    limit = (1.1 if name == "adam" else 7) * LR
    assert _shim_steps(name, range(1, 6), False)[0] < limit


def test_the_hook_goes_after_its_one_use():
    bnb = pytest.importorskip("bitsandbytes")
    p = torch.nn.Parameter(torch.zeros(4))
    opt = bnb.optim.AdamW8bit([p], lr = LR)
    assert own.lift_loaded_zeros(opt)
    opt.step()
    assert not opt._optimizer_step_pre_hooks
    opt.step()


INTERPRET = r"""
import contextlib, importlib, os, sys, types
import torch

torch.cuda.device = lambda device: contextlib.nullcontext()  # the interpreter runs CPU tensors
torch.cuda.current_device = lambda: 0
root = os.path.join(sys.argv[1], "unsloth")
for name in ("unsloth", "unsloth.kernels", "unsloth.optimizers", "unsloth.bnb_shim"):
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__path__ = [os.path.join(root, *name.split(".")[1:])]
sys.modules["_shim_optim"] = types.ModuleType("_shim_optim")
sys.modules["_shim_optim"].__path__ = [os.path.join(root, "bnb_shim", "bitsandbytes", "optim")]
kernel = importlib.import_module("unsloth.kernels.lion_ademamix_8bit").ademamix_8bit_blockwise_step
ref = importlib.import_module("_shim_optim._lion_ademamix_torch").ademamix_8bit_blockwise_torch
q1 = torch.cat([torch.linspace(-1, 1, 255), torch.ones(1)])  # code 127 is 0.0
q2 = torch.linspace(0, 1, 256) ** 3
n = 4 * 256
first = torch.randn(n, generator = torch.Generator().manual_seed(0)) * 1e-2
first[::3] *= 1e-6
first[1::4] = -0.0


def run(step_fn, **kw):
    p = torch.zeros(n)
    s1, s2 = torch.zeros((2, n), dtype = torch.uint8), torch.zeros(n, dtype = torch.uint8)
    a1, a2 = torch.zeros(2, 4), torch.zeros(4)
    step_fn(p, first.clone(), s1, s2, q1, q2, a1, a2, 1, 1e-3, 0.9, 0.999, 0.9999, 5.0, 1e-8, 0.0, **kw)
    return s2, int((s1[:, first == 0] != 127).sum())


for switch in ("1", "0"):
    os.environ["UNSLOTH_8BIT_SECOND_MOMENT_FLOOR"] = switch
    (ours, moving), (want, ref_moving) = run(kernel), run(ref, v_floor = switch == "1")
    print("ZEROS", switch, int((ours == 0).sum()), bool(torch.equal(ours, want)), moving, ref_moving)
"""


def test_the_ademamix_kernel_floors_like_the_torch_step_interpreted(tmp_path):
    pytest.importorskip("triton")
    script = tmp_path / "check.py"
    script.write_text(INTERPRET, encoding = "utf-8")
    out = subprocess.run(
        [sys.executable, str(script), REPO],
        env = dict(os.environ, TRITON_INTERPRET = "1", CUDA_VISIBLE_DEVICES = ""),
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]
    rows = [line.split()[1:] for line in out.stdout.splitlines() if line.startswith("ZEROS")]
    assert rows[0] == ["1", "256", "True", "0", "0"], rows  # only the weights without a gradient
    assert (
        rows[1][0] == "0" and int(rows[1][1]) > 256 and rows[1][2:] == ["True", "512", "512"]
    ), rows
