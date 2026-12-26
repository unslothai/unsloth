# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Under 8-bit Adam / AdamW the Trainer registers a GlobalOptimManager {"optim_bits": 32} override on every
nn.Embedding. When Unsloth's own 8-bit kernel steps the weight, that embedding (and a lm_head tied to it) gets 8-bit
blockwise state instead; UNSLOTH_OWN_8BIT_EMBEDDING_STATE=0 or UNSLOTH_OWN_8BIT_OPTIM=0 restores 32-bit state, and
StableEmbedding / per-parameter override_config / paged optimizers keep theirs. CPU: the CUDA check is stubbed, the
bitsandbytes stand-in runs in a fresh interpreter."""

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import types

import pytest

torch = pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OWN = os.path.join(REPO, "unsloth", "optimizers", "own_8bit.py")
SHIM_INIT = os.path.join(REPO, "unsloth", "bnb_shim", "__init__.py")


@pytest.fixture(scope = "module", autouse = True)
def _only_marked_weights():
    # The floor for marked weights alone, as with UNSLOTH_8BIT_SECOND_MOMENT_FLOOR=0 (own_8bit.floors_second_moment).
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR", "0")
        yield


def _load_own():
    spec = importlib.util.spec_from_file_location("_unsloth_own_8bit_embedding_test", OWN)
    own = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(own)
    return own


class _Mng:
    def __init__(self):
        self.pid2config, self.index2config, self.module_weight_config_triple = {}, {}, []

    def register_module_override(self, module, attr, config):
        self.module_weight_config_triple.append((module, attr, config))

    def check(self, optimizer):
        for module, attr, config in self.module_weight_config_triple:
            w = getattr(module, attr)
            for gi, group in enumerate(optimizer.param_groups):
                for pi, p in enumerate(group["params"]):
                    if p is w:
                        self.pid2config[id(p)] = config
                        self.index2config[(gi, pi)] = config


class _Opt:
    def __init__(
        self,
        params,
        bits = 8,
        name = "adam",
        paged = False,
        skip_zeros = False,
    ):
        self.param_groups = [{"params": list(params)}]
        self.args = types.SimpleNamespace(optim_bits = bits, skip_zeros = skip_zeros)
        self.optimizer_name = name
        self.is_paged = paged
        self.mng = _Mng()

    def config(self, own, gindex, pindex):
        merged = {"optim_bits": self.args.optim_bits, "skip_zeros": self.args.skip_zeros}
        p = self.param_groups[gindex]["params"][pindex]
        merged.update(self.mng.index2config.get((gindex, pindex), {}))
        merged.update(self.mng.pid2config.get(id(p), {}))
        return own.embedding_state_8bit(self, gindex, pindex, merged)["optim_bits"]


class _Tiny(torch.nn.Module):
    def __init__(self, tied = True):
        super().__init__()
        self.embed = torch.nn.Embedding(64, 32)
        self.proj = torch.nn.Linear(32, 32)
        self.lm_head = torch.nn.Linear(32, 64, bias = False)
        if tied:
            self.lm_head.weight = self.embed.weight


def _setup(
    monkeypatch,
    own,
    cuda = True,
    tied = True,
    **kw,
):
    monkeypatch.setattr(own, "_param_on_own_kernel_device", lambda p: cuda)
    model = _Tiny(tied = tied)
    opt = _Opt(model.parameters(), **kw)
    for module in model.modules():
        if isinstance(module, torch.nn.Embedding):
            opt.mng.register_module_override(module, "weight", {"optim_bits": 32})
    opt.mng.check(opt)
    return model, opt


@pytest.fixture
def own(monkeypatch):
    monkeypatch.delenv("UNSLOTH_OWN_8BIT_OPTIM", raising = False)
    monkeypatch.delenv("UNSLOTH_OWN_8BIT_EMBEDDING_STATE", raising = False)
    return _load_own()


def _bits(own, opt):
    return [opt.config(own, 0, i) for i in range(len(opt.param_groups[0]["params"]))]


def test_trainer_embedding_override_becomes_8bit(own, monkeypatch):
    _, opt = _setup(monkeypatch, own)
    # params: tied embed/lm_head weight, proj.weight, proj.bias
    assert _bits(own, opt) == [8, 8, 8]


@pytest.mark.parametrize(
    "env",
    [
        ("UNSLOTH_OWN_8BIT_EMBEDDING_STATE", "0"),
        ("UNSLOTH_OWN_8BIT_OPTIM", "0"),
        ("UNSLOTH_OWN_8BIT_OPTIM", "lion"),
    ],
)
def test_kill_switches_restore_32bit(own, monkeypatch, env):
    monkeypatch.setenv(*env)
    _, opt = _setup(monkeypatch, own)
    assert _bits(own, opt)[0] == 32


@pytest.mark.parametrize(
    "kw",
    [
        dict(cuda = False),
        dict(paged = True),
        dict(name = "lion"),
        dict(bits = 32),
        dict(skip_zeros = True),
    ],
)
def test_not_on_own_kernel_keeps_32bit(own, monkeypatch, kw):
    _, opt = _setup(monkeypatch, own, **kw)
    assert _bits(own, opt)[0] == 32


def test_stable_embedding_and_override_config_keep_32bit(own, monkeypatch):
    monkeypatch.setattr(own, "_param_on_own_kernel_device", lambda p: True)

    class StableEmbedding(torch.nn.Embedding):
        pass

    stable = StableEmbedding(64, 32)
    plain = torch.nn.Embedding(64, 32)
    other = torch.nn.Embedding(64, 32)
    opt = _Opt([stable.weight, plain.weight, other.weight])
    opt.mng.register_module_override(stable, "weight", {"optim_bits": 32})
    opt.mng.register_module_override(plain, "weight", {"optim_bits": 32})
    opt.mng.check(opt)
    opt.mng.pid2config[id(other.weight)] = {
        "optim_bits": 32
    }  # override_config(p, "optim_bits", 32)
    assert _bits(own, opt) == [32, 8, 32]


def test_patch_wraps_get_config_once(own, monkeypatch):
    calls = []

    class Optimizer8bit(torch.optim.Optimizer):
        def step(self, closure = None):
            pass

        def get_config(self, gindex, pindex, group):
            calls.append((gindex, pindex))
            return {"optim_bits": 32}

    class Optimizer2State(Optimizer8bit):
        pass

    F = types.ModuleType("bitsandbytes.functional")
    opt_mod = types.ModuleType("bitsandbytes.optim.optimizer")
    opt_mod.Optimizer8bit, opt_mod.Optimizer2State = Optimizer8bit, Optimizer2State
    root = types.ModuleType("bitsandbytes")
    root.functional, root.optim = F, types.ModuleType("bitsandbytes.optim")
    root.optim.optimizer = opt_mod
    for name, module in (
        ("bitsandbytes", root),
        ("bitsandbytes.functional", F),
        ("bitsandbytes.optim", root.optim),
        ("bitsandbytes.optim.optimizer", opt_mod),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    assert own.patch_bitsandbytes_optimizers() is True
    wrapped = Optimizer8bit.get_config
    assert own.patch_bitsandbytes_optimizers() is False
    assert Optimizer8bit.get_config is wrapped and Optimizer2State.get_config is wrapped

    model, ref = _setup(monkeypatch, own)
    inst = Optimizer2State.__new__(Optimizer2State)
    inst.param_groups, inst.args, inst.optimizer_name = ref.param_groups, ref.args, "adam"
    inst.is_paged, inst.mng = False, ref.mng
    assert inst.get_config(0, 0, inst.param_groups[0])["optim_bits"] == 8
    monkeypatch.setenv("UNSLOTH_OWN_8BIT_EMBEDDING_STATE", "0")
    assert inst.get_config(0, 0, inst.param_groups[0])["optim_bits"] == 32
    assert calls == [(0, 0), (0, 0)]


SHIM_BODY = f"""
import importlib.util, json, sys, types
spec = importlib.util.spec_from_file_location("_unsloth_bnb_shim", {SHIM_INIT!r})
shim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shim)
assert shim.install()
# The stand-in imports unsloth.optimizers.own_8bit lazily: load it by path, no unsloth package import.
for name in ("unsloth", "unsloth.optimizers"):
    sys.modules[name] = types.ModuleType(name)
spec = importlib.util.spec_from_file_location("unsloth.optimizers.own_8bit", {OWN!r})
own = importlib.util.module_from_spec(spec)
sys.modules["unsloth.optimizers.own_8bit"] = own
spec.loader.exec_module(own)
own._param_on_own_kernel_device = lambda p: True  # CPU stands in for CUDA
import torch
import bitsandbytes as bnb
assert getattr(bnb, "__unsloth_shim__", False)
torch.manual_seed(0)
emb, lin = torch.nn.Embedding(128, 64), torch.nn.Linear(64, 64)
mng = bnb.optim.GlobalOptimManager.get_instance()
mng.initialize()
mng.register_module_override(emb, "weight", {{"optim_bits": 32}})
opt = bnb.optim.AdamW8bit([emb.weight, lin.weight], lr=1e-3)
opt.check_overrides()
opt.initialized = True
out = {{}}
for gi, group in enumerate(opt.param_groups):
    for pi, p in enumerate(group["params"]):
        opt.init_state(group, p, gi, pi)
        out[pi] = str(opt.state[p]["state1"].dtype)
from bitsandbytes.optim import optimizer as stand_in
out["floor"] = [stand_in._v_floor_of(p) for p in (emb.weight, lin.weight)]
print(json.dumps(out))
"""


@pytest.mark.parametrize("env, expect", [("1", "torch.uint8"), ("0", "torch.float32")])
def test_stand_in_embedding_state_dtype(env, expect):
    run_env = dict(
        os.environ,
        UNSLOTH_OWN_8BIT_EMBEDDING_STATE = env,
        UNSLOTH_BNB_SHIM = "1",
        UNSLOTH_BNB_SHIM_QUIET = "1",
        CUDA_VISIBLE_DEVICES = "",
    )
    run_env.pop("UNSLOTH_OWN_8BIT_OPTIM", None)
    run_env.pop("PYTHONPATH", None)
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(SHIM_BODY)],
        capture_output = True,
        text = True,
        env = run_env,
        timeout = 300,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    states = json.loads(out.stdout.strip().splitlines()[-1])
    # the stand-in's launches floor the second moment of the 8-bit embedding state only
    floor = [expect == "torch.uint8", False]
    assert states == {"0": expect, "1": "torch.uint8", "floor": floor}


def test_8bit_embedding_state_marks_v_floor(own, monkeypatch):
    import gc

    model, opt = _setup(monkeypatch, own, tied = False)
    assert _bits(own, opt)[:2] == [8, 8]
    assert own.v_floor(model.embed.weight)
    assert not own.v_floor(model.proj.weight) and not own.v_floor(model.lm_head.weight)
    assert (
        _bits(own, opt)[0] == 8 and len(own._V_FLOOR) == 1
    )  # marked once, however often get_config runs
    weight = model.embed.weight
    key = id(weight)
    del model, opt, weight
    gc.collect()
    assert key not in own._V_FLOOR  # dropped with the weight


def test_32bit_embedding_state_is_not_floored(own, monkeypatch):
    monkeypatch.setenv("UNSLOTH_OWN_8BIT_EMBEDDING_STATE", "0")
    model, opt = _setup(monkeypatch, own)
    assert _bits(own, opt)[0] == 32
    assert not own.v_floor(model.embed.weight)


def test_per_tensor_route_passes_v_floor(own, monkeypatch):
    model, opt = _setup(monkeypatch, own, tied = False)
    _bits(own, opt)
    seen = []

    class Kernels:
        @staticmethod
        def adam_8bit_blockwise_step(*args):
            # 15 bitsandbytes-order arguments, then (s2_product_fma None, v_floor True) for the embedding only
            seen.append(args[15:])

    monkeypatch.setattr(own, "_kernels_for", lambda p, g, tensors, family = "adam": Kernels)
    for p in (model.embed.weight, model.proj.weight):
        n = p.numel()
        u8 = lambda: torch.zeros(n, dtype = torch.uint8)
        a = dict(p = p, g = torch.zeros_like(p), state1 = u8(), state2 = u8(), qmap1 = torch.zeros(256),
                 qmap2 = torch.zeros(256), absmax1 = torch.zeros(1), absmax2 = torch.zeros(1), step = 1, lr = 1e-3,
                 beta1 = 0.9, beta2 = 0.999, eps = 1e-8)  # fmt: skip
        assert own._adam_8bit(a)
    assert seen == [(None, True), ()]


def test_needs_triton_kernels_for_the_weight(own, monkeypatch):
    """No floored kernel (UNSLOTH_BNB_SHIM_TRITON=0, Triton missing, bfloat16 below sm80): keep 32-bit state."""
    kernels = {"k": object()}
    bf16_ok = {"ok": True}
    stand_in = types.SimpleNamespace(
        _is_rocm_torch = lambda torch: False,
        _triton_kernels = lambda device: kernels["k"],
        _bf16_triton_ok = lambda device: bf16_ok["ok"],
    )
    monkeypatch.setattr(own, "_stand_in", lambda: stand_in)
    p = lambda dtype: types.SimpleNamespace(is_cuda = True, device = "cuda:0", dtype = dtype)
    assert own._param_on_own_kernel_device(p(torch.float16))
    assert not own._param_on_own_kernel_device(types.SimpleNamespace(is_cuda = False))
    bf16_ok["ok"] = False
    assert own._param_on_own_kernel_device(p(torch.float16))
    assert not own._param_on_own_kernel_device(p(torch.bfloat16))
    kernels["k"] = None
    assert not own._param_on_own_kernel_device(p(torch.float16))


def test_torch_fallback_floors_second_moment():
    """The torch route (no Triton, a failed launch) floors v like the kernels: a rare row sharing a block with a
    frequent one keeps a nonzero code."""
    path = os.path.join(REPO, "unsloth", "bnb_shim", "bitsandbytes", "optim", "_adam_torch.py")
    spec = importlib.util.spec_from_file_location("_unsloth_adam_torch_floor_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    qmap1 = torch.linspace(-1.0, 1.0, 256)
    qmap2 = torch.linspace(0.0, 1.0, 256)
    g = torch.cat([torch.full((128,), 1.0), torch.full((128,), 1e-3)])
    codes = {}
    for floor in (False, True):
        p = torch.zeros(256)
        s1 = torch.full((256,), 128, dtype = torch.uint8)
        s2 = torch.zeros(256, dtype = torch.uint8)
        a1, a2 = torch.zeros(1), torch.zeros(1)
        mod.adam_8bit_blockwise_torch(
            p, g, s1, s2, qmap1, qmap2, a1, a2, 1, 1e-3, 0.9, 0.999, 1e-8, 0.0, v_floor = floor
        )
        codes[floor] = s2
    assert (codes[False][128:] == 0).all()
    assert (codes[True][128:] > 0).all()
    assert torch.equal(codes[False][:128], codes[True][:128])
