# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Same-width manual cast (bf16 stored, fp16 compute): a device-resident copy converts to fp16 once at placement, so
the forward skips its per-call cast. Host copies, wider casts, hooked components and LoRA behaviour are unchanged."""

from __future__ import annotations

import copy
import pathlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_manual_cast as mc  # noqa: E402
from core.inference import diffusion_memory as dm  # noqa: E402

BF16, FP16, FP32 = torch.bfloat16, torch.float16, torch.float32
ENV = "UNSLOTH_STUDIO_MANUAL_CAST_RESIDENT"


def test_imports_this_tree():
    here = pathlib.Path(__file__).resolve().parents[1]
    assert pathlib.Path(mc.__file__).resolve().is_relative_to(here)
    assert pathlib.Path(dm.__file__).resolve().is_relative_to(here)


class _Block(torch.nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.proj_in = torch.nn.Linear(dim, dim)
        self.proj_out = torch.nn.Linear(dim, dim, bias = False)

    def forward(self, x):
        return self.proj_out(torch.relu(self.proj_in(x)))


class _Model(torch.nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.norm0 = torch.nn.LayerNorm(dim)
        self.embed = torch.nn.Embedding(32, dim)
        self.blocks = torch.nn.ModuleList([_Block(dim), _Block(dim)])

    def forward(self, ids):
        h = self.norm0(self.embed(ids))
        for blk in self.blocks:
            h = blk(h)
        return h


def _manual_cast_model(compute = FP16, big: bool = False):
    torch.manual_seed(0)
    m = _Model().to(BF16)
    if big:
        with torch.no_grad():
            # beyond fp16's range: the per-call cast and the one-time cast both give inf
            m.blocks[0].proj_out.weight[0, 0] = 1.0e5
            m.blocks[0].proj_out.weight[0, 1] = -3.0e38
            m.blocks[1].proj_in.weight[1, 1] = 1.0e-9  # below fp16's smallest subnormal
    mc.apply_manual_cast_(m, compute)
    return m


@pytest.fixture
def on_device(monkeypatch):
    """CPU tensors play the device-resident copy (the CPU runner has no accelerator)."""
    monkeypatch.delenv(ENV, raising = False)
    monkeypatch.setattr(mc, "_on_device", lambda t: getattr(t, "device", None) is not None)


def _weights(m):
    return [s for s in m.modules() if type(s) in mc._classes()]


def test_cpu_weights_never_convert(monkeypatch):
    monkeypatch.delenv(ENV, raising = False)
    m = _manual_cast_model()
    assert mc.convert_resident_(m) == 0
    assert all(s.weight.dtype == BF16 for s in _weights(m))


@pytest.mark.parametrize("big", [False, True])
def test_converts_once_bit_identical_no_per_call_cast(on_device, monkeypatch, big):
    m = _manual_cast_model(big = big)
    ref = copy.deepcopy(m)
    ids = torch.randint(0, 32, (2, 5))
    ids[0, 0] = 3
    with torch.no_grad():
        want = ref(ids)
    linear_cls, emb_cls = mc._classes()
    n = mc.convert_resident_(m)
    linears = [s for s in m.modules() if type(s) is linear_cls]
    assert n == sum(
        s.weight.numel() * 2 + (s.bias.numel() * 2 if getattr(s, "bias", None) is not None else 0)
        for s in _weights(ref)
    )
    assert m.embed.weight.dtype == FP16
    # class and manual-cast record stay: a later host copy still casts per call, fuse_qkv still skips
    assert all(s.weight.dtype == FP16 for s in linears)
    assert mc.manual_cast_info(m) is not None
    for a, b in zip(linears, [s for s in ref.modules() if type(s) is linear_cls]):
        assert torch.equal(
            a.weight, b.weight.to(FP16)
        )  # inf where bf16 exceeds fp16, as the per-call cast
    if big:
        assert torch.isinf(m.blocks[0].proj_out.weight).sum() == 2
    seen = []
    real_to = torch.Tensor.to
    ptrs = {s.weight.data_ptr() for s in linears}

    def spy(self, *args, **kwargs):
        if self.data_ptr() in ptrs:
            seen.append(tuple(self.shape))
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", spy)
    with torch.no_grad():
        got = m(ids)
    monkeypatch.setattr(torch.Tensor, "to", real_to)
    assert not seen
    torch.testing.assert_close(got, want, rtol = 0, atol = 0, equal_nan = True)
    # converted again: no-op
    assert mc.convert_resident_(m) == 0


def test_kill_switch_keeps_per_call_cast(on_device, monkeypatch):
    m = _manual_cast_model()
    monkeypatch.setenv(ENV, "0")
    assert mc.convert_resident_(m) == 0
    assert mc.convert_resident_pipe_(SimpleNamespace(components = {"transformer": m})) == 0
    assert all(s.weight.dtype == BF16 for s in _weights(m))


def test_wider_compute_dtype_never_converts(on_device):
    m = _manual_cast_model(FP32)
    assert mc.resident_cast_targets(m) == {}
    assert mc.convert_resident_(m) == 0
    assert all(s.weight.dtype == BF16 for s in _weights(m))


def test_lora_still_sees_manual_cast_after_conversion(on_device):
    m = _manual_cast_model()
    lin = m.blocks[0].proj_in
    assert mc.lora_compute_dtype(lin) is FP16
    mc.convert_resident_(m)
    assert lin.weight.dtype == FP16
    # PEFT places adapters at fp16 and lora fuse stays off, as before the conversion
    assert mc.lora_compute_dtype(lin) is FP16


def test_pipe_skips_hooked_components(on_device):
    dit = _manual_cast_model()
    te = _manual_cast_model()
    te.blocks[0]._hf_hook = object()
    plain = torch.nn.Linear(4, 4).to(BF16)
    pipe = SimpleNamespace(
        components = {"transformer": dit, "text_encoder": te, "vae": plain, "x": None}
    )
    assert mc.convert_resident_pipe_(pipe) > 0
    assert all(s.weight.dtype == FP16 for s in _weights(dit))
    assert all(s.weight.dtype == BF16 for s in _weights(te))
    assert plain.weight.dtype == BF16


def test_apply_memory_plan_offload_none_converts(on_device):
    dit = _manual_cast_model()

    class _Pipe:
        def __init__(self):
            self.transformer = dit
            self.components = {"transformer": dit}

        def to(self, *a, **k):
            return self

    plan = dm.MemoryPlan(
        requested_mode = "auto",
        offload_policy = dm.OFFLOAD_NONE,
        vae_tiling = False,
        vae_slicing = False,
        device_memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", 15000, 15360),
        estimates = {},
    )
    policy, _ = dm.apply_memory_plan(_Pipe(), plan, device = "cuda", placement_device = "cuda:0")
    assert policy == dm.OFFLOAD_NONE
    assert all(s.weight.dtype == FP16 for s in _weights(dit))


@pytest.mark.parametrize("kill", [False, True])
def test_keep_groups_resident_converts_device_copy_keeps_host_dtype(monkeypatch, kill):
    pytest.importorskip("diffusers.hooks.group_offloading")
    from diffusers.hooks import apply_group_offloading

    if kill:
        monkeypatch.setenv(ENV, "0")
    else:
        monkeypatch.delenv(ENV, raising = False)
    m = _manual_cast_model()
    apply_group_offloading(
        m,
        onload_device = torch.device("cpu"),
        offload_device = torch.device("cpu"),
        offload_type = "block_level",
        num_blocks_per_group = 1,
    )
    groups = dm._offload_groups(m)
    assert len(groups) >= 2
    for g in groups:
        g.cpu_param_dict = {t: t.detach().clone() for t in dm._resident_tensors(g)}
    # a CUDA onload on the CPU runner: the "device copy" is a host clone, tagged so the test can tell it apart
    from core.inference import diffusion_cuda_graph as cg

    copies = []

    def _copy(src, onload):
        out = src.detach().clone()
        copies.append(out)
        return out

    monkeypatch.setattr(dm, "_resident_device_copy", _copy)
    real_cast_copy = dm._resident_cast_copy
    bufs = []

    def _cast_copy(src, onload, want, staging, targets, module):
        out = real_cast_copy(src, "cpu", want, staging, targets, module)
        bufs.append(staging[0])
        copies.append(out)
        return out

    monkeypatch.setattr(dm, "_resident_cast_copy", _cast_copy)
    monkeypatch.setattr(dm, "_placed_on", lambda t, dev_type, is_t: False)
    monkeypatch.setattr(cg, "synchronize_outside_capture", lambda *a, **k: None)
    kept = dm._keep_groups_resident(m, room_mib = 1024, device = "cuda")
    assert kept >= 0 and copies
    assert all(getattr(g, "_unsloth_resident", False) for g in groups)
    w = m.blocks[0].proj_in.weight
    assert w.dtype == (BF16 if kill else FP16)
    # every cast copy went through one staging buffer, sized for the largest same-width weight
    assert len({id(b) for b in bufs}) == (0 if kill else 1)
    if not kill:
        assert bufs[0].numel() == max(s.weight.numel() for s in _weights(m))
        host_w = next(g.cpu_param_dict[w] for g in groups if w in (g.cpu_param_dict or {}))
        assert torch.equal(w, host_w.to(FP16))
    assert type(m.blocks[0].proj_in) is mc._classes()[0]
    hosts = [g.cpu_param_dict[w] for g in groups if w in (g.cpu_param_dict or {})]
    assert hosts and all(h.dtype == BF16 for h in hosts)
    assert all(w.data_ptr() != h.data_ptr() for h in hosts)
    # a plain module (LayerNorm, converted at load) moves as it is
    assert m.norm0.weight.dtype == FP16
