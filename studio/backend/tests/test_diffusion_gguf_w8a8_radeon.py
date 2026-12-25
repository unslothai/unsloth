# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The INT8 multiply of GGUF denoisers on gfx1200, gfx1201 and gfx1151 Radeon GPUs. The CPU stands in for the card:
the RDNA kernels are replaced by their own reference maths."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gguf")
pytest.importorskip("diffusers.quantizers.gguf.utils")

from .test_diffusion_gguf_w8a8 import (  # noqa: F401
    T,
    _dit,
    _packed,
    _x,
    gguf,
    gguf_utils,
    pytestmark,
    w8,
)
from .test_video_batch_ltx25 import _SHAPE, _clip, _solo, saved  # noqa: F401
from . import test_video_batch_ltx25 as ltx

from core.inference import diffusion_gguf_rotq_triton as rotq
from core.inference import diffusion_native_w8a8_cuda as cuda_rotq
from core.inference import diffusion_native_w8a8_rdna as rdna
from core.inference import rocm_bf16

LTX = types.SimpleNamespace(name = "ltx-2.5")
LTX23 = types.SimpleNamespace(name = "ltx-2")


@pytest.fixture
def radeon(w8, monkeypatch):  # noqa: F811
    from core.inference import diffusion_gguf_w8a8 as mod

    card = types.SimpleNamespace(arch = "gfx1201", ready = True, probed = [], mib = 16304)
    monkeypatch.undo()  # the real _card_ready
    monkeypatch.delenv(mod.GGUF_W8A8_ENV, raising = False)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda t: True)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda t, i: card.arch)
    monkeypatch.setattr(rdna, "prepare", lambda d: card.probed.append(d.index) or card.ready)
    state = dict(
        rdna._STATE,
        on = {None: True},
        rotq = rdna.reference_rotq,
        mm = rdna.reference_mm_stock,
        broken = None,
    )
    monkeypatch.setattr(rdna, "_STATE", state)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (12, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index = None: types.SimpleNamespace(total_memory = card.mib << 20),
    )

    def nvidia(*_a, **_k):
        raise AssertionError("an NVIDIA kernel was asked for")

    for name in ("_launch", "_gemm_launch", "eager_route_ready", "eager_gemm_tile", "eager_ready"):
        monkeypatch.setattr(cuda_rotq, name, nvidia)
    for name in (
        "start_builds",
        "prepare",
        "_launch",
    ):  # its converter is slower than unpacking there
        monkeypatch.setattr(rotq, name, nvidia)
    card.target = types.SimpleNamespace(
        device = "cuda", backend = "rocm", dtype = torch.bfloat16, torch_device = "cuda:0"
    )
    return card


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201", "gfx1151"])
def test_the_measured_chips_take_the_int8_multiply(w8, radeon, arch):  # noqa: F811
    radeon.arch = arch
    dit = _dit()
    assert w8.install(dit, LTX, radeon.target) == 2
    assert radeon.probed == [0] and len(w8._marked(dit)) == 2


@pytest.mark.parametrize(
    "case",
    [
        dict(arch = "gfx1101"),
        dict(arch = "gfx1150"),
        dict(arch = "gfx1100"),
        dict(arch = ""),
        dict(ready = False),
        dict(broken = "a launch failed in an earlier model"),
        dict(requested = "off"),
        dict(env = "0"),
    ],
)
def test_other_radeon_loads_keep_the_bf16_multiply(w8, radeon, monkeypatch, case):  # noqa: F811
    vars(radeon).update({k: v for k, v in case.items() if k in ("arch", "ready")})
    rdna._STATE["broken"] = case.get("broken")
    if "env" in case:
        monkeypatch.setenv(w8.GGUF_W8A8_ENV, case["env"])
    dit = _dit()
    assert w8.install(dit, LTX, radeon.target, requested = case.get("requested")) == 0
    assert w8._marked(dit) == []


@pytest.mark.parametrize(
    "arch, family, mib, taken",
    [
        ("gfx1200", LTX, 16304, True),
        ("gfx1200", LTX, 8176, False),  # the RX 9060 XT with 8 GB
        ("gfx1200", LTX23, 16304, False),
        ("gfx1201", LTX23, 16304, True),
        ("gfx1151", LTX23, 16304, True),
    ],
)
def test_the_rx_9060_xt_takes_it_only_where_clips_were_rendered(
    w8,
    radeon,
    monkeypatch,
    arch,
    family,
    mib,
    taken,  # noqa: F811
):
    radeon.arch, radeon.mib = arch, mib
    assert (w8.early_build_spec(family, radeon.target) is not None) is taken
    assert w8.install(_dit(), family, radeon.target) == (2 if taken else 0)
    monkeypatch.setenv(w8.GGUF_W8A8_ENV, "1")
    assert w8.install(_dit(), family, radeon.target) == 2


@pytest.mark.parametrize("arch", ["gfx1101", "gfx1100"])
def test_the_switch_tries_the_other_chips(w8, radeon, monkeypatch, arch):  # noqa: F811
    radeon.arch = arch
    monkeypatch.setenv(w8.GGUF_W8A8_ENV, "1")
    assert w8.install(_dit(), LTX, radeon.target) == 2


@pytest.mark.parametrize("bias", [True, False])
def test_the_forward_equals_the_radeon_int8_linear_of_the_unpacked_weight(w8, radeon, bias):  # noqa: F811
    lin, dense = _packed(1024, 512, bias)
    x = _x(1100, 512, batch = 2)
    with torch.no_grad():
        stock = lin(x)
        setattr(lin, w8._MARK, w8.MIN_ROWS)
        out = lin(x)
        assert w8.call_count() == 1
        wq, ws = rdna.reference_rotq(dense, 256)
        xq, xs = rdna.reference_rotq(x.reshape(-1, 512), 256)
        b = lin.bias.to(torch.bfloat16) if bias else None
        want = rdna.reference_mm_stock(xq, xs, wq, ws, b, torch.bfloat16)
        assert out.dtype == torch.bfloat16 and torch.equal(out.reshape(-1, 1024), want)
        assert 0 < float((out.float() - stock.float()).norm() / stock.float().norm()) < 0.02
        rdna._STATE["broken"] = "a launch failed"  # the slow stock INT8 maths is never used here
        assert torch.equal(lin(x), stock) and w8.call_count() == 1


def test_the_gelu_runs_after_the_multiply(w8, radeon):  # noqa: F811
    from diffusers.models.activations import GELU

    act, x = GELU(8, 8, approximate = "tanh"), _x(1100, 512)
    act.proj = _packed(1024, 512)[0]
    setattr(act.proj, w8._MARK, w8.MIN_ROWS)
    with torch.no_grad():
        want = act(x)
        w8._fold_gelu(act)
        assert type(act) is not GELU and torch.equal(act(x), want)
    assert w8._STATE["gelu"] == 0


def test_a_full_card_is_not_a_broken_kernel(w8, radeon, monkeypatch):  # noqa: F811
    lin, _ = _packed(1024, 512)
    setattr(lin, w8._MARK, w8.MIN_ROWS)

    def full(*_a):
        raise RuntimeError("HIP error: hipErrorOutOfMemory")

    monkeypatch.setitem(rdna._STATE, "mm", rdna._mm_launch)
    monkeypatch.setattr(rdna, "_launch_mm", full)
    with torch.no_grad(), pytest.raises(torch.cuda.OutOfMemoryError):
        lin(_x(300, 512))
    assert rdna._STATE["broken"] is None


def test_a_small_ltx25_clip_rendered_by_the_backend_multiplies_in_int8(
    w8,  # noqa: F811
    radeon,
    monkeypatch,
    saved,  # noqa: F811
):
    import numpy as np
    from core.inference import video_ltx25

    monkeypatch.setenv(video_ltx25.TWO_STAGE_ENV, "1")
    real = ltx._ltx2_modules()
    wide = dict(attention_head_dim = 256, cross_attention_dim = 512)

    def modules():
        got = types.SimpleNamespace(**vars(real))
        got.transformer = lambda **k: real.transformer(**{**k, **wide})
        return got

    monkeypatch.setattr(ltx, "_ltx2_modules", modules)
    backend = ltx._backend(monkeypatch, [])
    pipe = backend._state.pipe
    dit = pipe.transformer.to(torch.bfloat16)
    # the tiny pipe around it stays float32
    half = lambda k, v: v.to(torch.bfloat16) if k.endswith("hidden_states") else v  # noqa: E731
    dit.register_forward_pre_hook(
        lambda _m, args, kwargs: (args, {k: half(k, v) for k, v in kwargs.items()}),
        with_kwargs = True,
    )
    for name, lin in list(dit.transformer_blocks.named_modules()):
        if type(lin) is not torch.nn.Linear or lin.in_features % 32:
            continue
        raw = gguf.quants.quantize(lin.weight.detach().float().numpy(), T.Q8_0)
        packed = gguf_utils.GGUFLinear(
            lin.in_features,
            lin.out_features,
            bias = lin.bias is not None,
            compute_dtype = torch.bfloat16,
        )
        packed.weight = gguf_utils.GGUFParameter(torch.from_numpy(raw.copy()), quant_type = T.Q8_0)
        packed.bias = lin.bias
        parent, _, leaf = name.rpartition(".")
        setattr(dit.transformer_blocks.get_submodule(parent), leaf, packed)
    _solo(backend, "a cat on a sofa", 11, "stored")
    assert w8.call_count() == 0
    assert w8.install(dit, LTX, radeon.target, min_rows = 1) == 20
    _solo(backend, "a cat on a sofa", 11, "int8")
    assert w8.call_count() == 20 * 11  # 8 steps, then 3 at the full size
    (before, _), (after, _) = _clip(saved, "stored"), _clip(saved, "int8")
    apart = np.abs(before.astype(np.int16) - after.astype(np.int16))
    assert before.shape == after.shape and apart.max() > 0 and apart.mean() < 3
