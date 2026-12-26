# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""8-bit embedding state (own_8bit.embedding_state_8bit) keeps a positive second moment off the zero code. The
bfloat16 stochastic rounding routes for 8-bit AdamW must keep that floor: the one-pass kernel (checked against the
torch reference under the Triton interpreter) and the float32-copy route (the copy it hands bitsandbytes is floored,
also on the first step after a resume, before anything called get_config). CPU only."""

import importlib.util
import os
import subprocess
import sys
import textwrap

import pytest
from real_accelerator import has_real_cuda

torch = pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = os.path.join(REPO, "unsloth", "optimizers", "bf16_stochastic_rounding.py")
OWN = os.path.join(REPO, "unsloth", "optimizers", "own_8bit.py")
ADAM_TORCH = os.path.join(REPO, "unsloth", "bnb_shim", "bitsandbytes", "optim", "_adam_torch.py")


@pytest.fixture(scope = "module", autouse = True)
def _only_marked_weights():
    # The floor for marked weights alone, as with UNSLOTH_8BIT_SECOND_MOMENT_FLOOR=0 (own_8bit.floors_second_moment).
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR", "0")
        yield


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Two 256-element blocks plus a ragged tail. Each block holds frequent rows (large gradients) and rare rows (tiny
# ones, whose second moment falls below the block's smallest nonzero code), unseen rows (zero gradient) and -0.0.
INTERPRET = textwrap.dedent(
    """
    import contextlib, importlib.util, json, sys, torch

    device = sys.argv[4]
    if device == "cpu":
        torch.cuda.device = lambda device: contextlib.nullcontext()  # the interpreter runs CPU tensors

    def load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    sr = load(sys.argv[1], "_sr_v_floor")
    ref = load(sys.argv[2], "_adam_torch_v_floor")
    floor = sys.argv[3] == "1"
    n = 2 * 256 + 37
    blocks = (n + 255) // 256
    gen = torch.Generator().manual_seed(0)
    p = (torch.randn(n, generator = gen) * 0.05).to(device, torch.bfloat16)
    code1 = torch.cat([torch.linspace(-1, 1, 255), torch.ones(1)]).to(device)  # code 127 is 0.0
    code2 = (torch.linspace(0, 1, 256) ** 3).to(device)
    state = dict(
        state1 = torch.full((n,), 127, dtype = torch.uint8), state2 = torch.zeros(n, dtype = torch.uint8),
        qmap1 = code1, qmap2 = code2, absmax1 = torch.zeros(blocks), absmax2 = torch.zeros(blocks),
    )
    state = {k: v.to(device) for k, v in state.items()}
    config = dict(betas = (0.9, 0.999), lr = 1e-3, eps = 1e-8, weight_decay = 0.0)
    kind = (torch.arange(n) % 8).to(device)
    worst, codes_equal, rare_zero, weight_ok = 0.0, True, 0, True
    for step in range(1, 4):
        g = torch.randn(n, generator = gen).to(device)
        g = torch.where(kind == 0, g, torch.where(kind < 5, g * 1e-6, torch.zeros_like(g)))
        g = torch.where(kind == 7, torch.full_like(g, -0.0), g).to(torch.bfloat16)
        # the reference: bitsandbytes' update with the floor on a float32 copy of the same weight and state
        expect = {k: v.clone() for k, v in state.items()}
        q = p.float()
        ref.adam_8bit_blockwise_torch(
            q, g.float(), expect["state1"], expect["state2"], code1, code2, expect["absmax1"], expect["absmax2"],
            step, 1e-3, 0.9, 0.999, 1e-8, 0.0, v_floor = True,
        )
        kw = dict(v_floor = True) if floor else {}
        sr._bnb_launch(p, g, state, step, config, (1 << 40) + step, **kw)
        # codes bit for bit; absmax to rounding (1 - beta2 formed in float32 by the kernel: 4.7e-5 relative)
        codes_equal &= all(torch.equal(state[k], expect[k]) for k in ("state1", "state2"))
        codes_equal &= all(torch.allclose(state[k], expect[k], rtol = 1e-4, atol = 0) for k in ("absmax1", "absmax2"))
        rare = (kind > 0) & (kind < 5)
        rare_zero += int((state["state2"][rare] == 0).sum())
        # stochastic rounding: the bfloat16 weight is within one bfloat16 spacing of the float32 step
        ulp = torch.ldexp(torch.ones_like(q), torch.frexp(q).exponent - 8)
        err = (p.float() - q).abs() / ulp
        weight_ok &= bool((err <= 1.001).all())
        worst = max(worst, float(err.max()))
        # carry the reference state forward so a later difference is the kernel's own
        for k in state:
            state[k].copy_(expect[k])
    print(json.dumps(dict(codes_equal = codes_equal, rare_zero = rare_zero, weight_ok = weight_ok, worst_ulps = worst)))
    """
)


def _interpret(
    tmp_path,
    floor,
    device = "cpu",
):
    pytest.importorskip("triton")
    script = tmp_path / "check.py"
    script.write_text(INTERPRET, encoding = "utf-8")
    if device == "cpu":
        env = dict(os.environ, TRITON_INTERPRET = "1", CUDA_VISIBLE_DEVICES = "")
    else:
        env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    out = subprocess.run(
        [sys.executable, str(script), SR, ADAM_TORCH, "1" if floor else "0", device],
        env = env,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]
    import json

    return json.loads(out.stdout.strip().splitlines()[-1])


def test_one_pass_kernel_floors_like_the_reference_interpreted(tmp_path):
    result = _interpret(tmp_path, floor = True)
    assert result["codes_equal"], result
    assert result["rare_zero"] == 0, result
    assert result["weight_ok"], result


def test_one_pass_kernel_unfloored_is_unchanged_interpreted(tmp_path):
    """Without the floor the kernel is the bitsandbytes update it was: rare rows encode to zero, the codes then
    differ from the floored reference (the check above can fail)."""
    result = _interpret(tmp_path, floor = False)
    assert result["rare_zero"] > 0 and not result["codes_equal"], result


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "requires CUDA")
def test_one_pass_kernel_floors_like_the_reference_cuda(tmp_path):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("bfloat16 Triton kernels need sm80+")
    result = _interpret(tmp_path, floor = True, device = "cuda")
    print("CUDA_PARITY", result)
    assert result["rare_zero"] == 0 and result["weight_ok"], result


class _Opt:
    optimizer_name = "adam"

    def __init__(self, p, own, mark_on_config):
        self.param_groups = [{"params": [p], "lr": 1e-3}]
        self.state = {p: {"step": 3, "state1": torch.zeros(p.numel(), dtype = torch.uint8)}}
        self._unsloth_sr_index = {id(p): 0}
        self.own, self.mark_on_config, self.configs = own, mark_on_config, 0

    def get_config(self, gindex, pindex, group):
        # as own_8bit.embedding_state_8bit: get_config marks the Trainer's embedding weight
        self.configs += 1
        if self.mark_on_config:
            self.own._mark_v_floor(self.param_groups[gindex]["params"][pindex])
        return {"betas": (0.9, 0.999), "lr": 1e-3, "eps": 1e-8, "weight_decay": 0.0}


@pytest.mark.parametrize("resumed", [False, True])
def test_float32_copy_route_hands_bitsandbytes_a_floored_copy(monkeypatch, resumed):
    """UNSLOTH_BF16_SR_FUSED_BNB=0, clipping, CPU weights: bitsandbytes steps a float32 copy, which must carry
    the floor. resumed: the state came from a checkpoint and nothing has called get_config yet."""
    sr = _load(SR, "_sr_v_floor_copy")
    own = _load(OWN, "_own_8bit_v_floor_copy")
    monkeypatch.setitem(sys.modules, "unsloth.optimizers.own_8bit", own)
    p = torch.nn.Parameter(torch.zeros(512, dtype = torch.bfloat16))
    p.grad = torch.full_like(p, 1e-3)
    other = torch.nn.Parameter(torch.zeros(512, dtype = torch.bfloat16))
    if not resumed:
        own._mark_v_floor(p)
    opt = _Opt(p, own, mark_on_config = True)
    seen = []

    def plain(group, q, gindex, pindex):
        seen.append((q is not p, q.dtype, own.v_floor(q)))

    sr._bnb_rounded_step(opt, 3407, p, plain, opt.param_groups[0], p, 0, 0)
    assert seen == [(True, torch.float32, True)]
    # a weight without 8-bit embedding state stays unfloored
    other.grad = torch.full_like(other, 1e-3)
    opt2 = _Opt(other, own, mark_on_config = False)
    seen.clear()
    sr._bnb_rounded_step(opt2, 3407, other, plain, opt2.param_groups[0], other, 0, 0)
    assert seen == [(True, torch.float32, False)]
