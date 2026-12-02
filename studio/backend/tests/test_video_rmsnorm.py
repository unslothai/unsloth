# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Video DiT RMSNorm: LTX-2.x weightless norms take ``F.rms_norm`` on the video backend (eager only), and a video
load never runs the image backend's process-wide RMSNorm class patch, whatever the load order."""

from __future__ import annotations

import types

import pytest
import torch

pytest.importorskip("diffusers")
from diffusers.models.normalization import RMSNorm  # noqa: E402

from core.inference import diffusion_autoopt as autoopt  # noqa: E402
from core.inference import diffusion_eager_patches as E  # noqa: E402
from core.inference import diffusion_patch_backend  # noqa: E402
from core.inference.diffusion_autoopt import patches as P  # noqa: E402

STOCK = RMSNorm.forward


class LTX2VideoTransformer3DModel(torch.nn.Module):  # name-matched stand-in for the DiT
    def __init__(self):
        super().__init__()
        self.norm1 = RMSNorm(64, eps = 1e-6, elementwise_affine = False)
        self.norm2 = RMSNorm(64, eps = 1e-6, elementwise_affine = False)
        self.affine = RMSNorm(64, eps = 1e-6, elementwise_affine = True)

    def forward(self, x):
        return self.affine(self.norm2(self.norm1(x) * 3.0))


class WanTransformer3DModel(LTX2VideoTransformer3DModel):
    pass


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    # Deterministic stand-in for unsloth_zoo's patch_function / restore_original (the image class patch).
    stash: dict = {}

    def _patch(
        target,
        attr,
        new_fn,
        match_level = "relaxed",
        force = False,
    ):
        stash.setdefault((target, attr), getattr(target, attr))
        setattr(target, attr, new_fn)
        return True

    def _restore(target, attr):
        if (target, attr) not in stash:
            return False
        setattr(target, attr, stash.pop((target, attr)))
        return True

    monkeypatch.setattr(diffusion_patch_backend, "_HELPERS", {"patch": _patch, "restore": _restore})
    for env in (
        "UNSLOTH_DIFFUSION_EAGER_PATCHES",
        "UNSLOTH_DIFFUSION_VIDEO_RMSNORM",
        "UNSLOTH_DIFFUSION_PATCH_VIDEO_RMSNORM",
    ):
        monkeypatch.delenv(env, raising = False)
    E.uninstall_patches()
    P.uninstall_group(P.GROUP_VIDEO_FUSED)
    yield
    E.uninstall_patches()
    P.uninstall_group(P.GROUP_VIDEO_FUSED)
    assert RMSNorm.forward is STOCK


@pytest.fixture
def spy(monkeypatch):
    calls = {"n": 0}
    real = torch.nn.functional.rms_norm

    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(torch.nn.functional, "rms_norm", counting)
    return calls


def _video_load(dit, speed = "default"):
    pipe = types.SimpleNamespace(transformer = dit)
    audit = autoopt.new_audit(backend = "video", family = None)
    res = autoopt.install_patches(
        autoopt.STAGE_LOAD,
        pipe = pipe,
        speed_mode = speed,
        backend = "video",
        audit = audit,
        dtype = torch.bfloat16,
        device = "cpu",
    )
    return res, audit


def _x():
    g = torch.Generator().manual_seed(0)
    return (torch.randn(2, 33, 64, generator = g) * 3).to(torch.bfloat16)


def _stock_out(dit, x):
    with torch.no_grad():
        return STOCK(dit.affine, STOCK(dit.norm2, STOCK(dit.norm1, x) * 3.0))


def test_ltx_weightless_norms_take_rms_norm_on_video(spy):
    dit = LTX2VideoTransformer3DModel()
    x = _x()
    ref = _stock_out(dit, x)
    _, audit = _video_load(dit)
    assert audit.status("patch:video_rmsnorm") == "engaged"
    with torch.no_grad():
        out = dit(x)
    assert spy["n"] == 2  # the two weightless norms; the affine one keeps diffusers' forward
    assert out.dtype == ref.dtype
    # one rounding instead of the stock chain's: at most one bf16 step apart
    assert torch.allclose(out.float(), ref.float(), rtol = 2**-7, atol = 0)


def test_speed_off_and_kill_switch_keep_the_stock_math(spy, monkeypatch):
    for speed, env in (("off", None), ("default", "UNSLOTH_DIFFUSION_VIDEO_RMSNORM")):
        if env:
            monkeypatch.setenv(env, "0")
        dit = LTX2VideoTransformer3DModel()
        x = _x()
        _video_load(dit, speed)
        with torch.no_grad():
            out = dit(x)
        assert spy["n"] == 0
        assert torch.equal(out, _stock_out(dit, x))


def test_other_video_families_keep_the_stock_math(spy):
    dit = WanTransformer3DModel()
    _video_load(dit)
    with torch.no_grad():
        dit(_x())
    assert spy["n"] == 0


def test_image_class_patch_does_not_reach_a_video_load(spy):
    # an image load on a speed tier patches diffusers' RMSNorm class for the whole process
    assert E.install_compile_safe_patches() > 0
    assert RMSNorm.forward is not STOCK
    for speed in ("off", "default"):
        spy["n"] = 0
        dit = WanTransformer3DModel()
        x = _x()
        _video_load(dit, speed)
        with torch.no_grad():
            out = dit(x)
        assert spy["n"] == 0, speed
        assert torch.equal(out, _stock_out(dit, x))


def test_load_order_either_way(spy):
    # video first, then the image backend installs and later restores its class patch: the video DiT keeps its forwards
    dit = LTX2VideoTransformer3DModel()
    x = _x()
    _video_load(dit)
    with torch.no_grad():
        first = dit(x)
    E.install_compile_safe_patches()
    E.uninstall_patches()
    spy["n"] = 0
    with torch.no_grad():
        again = dit(x)
    assert spy["n"] == 2 and torch.equal(first, again)
    # video unload restores its own forwards only: the image class patch stays
    E.install_compile_safe_patches()
    patched = RMSNorm.forward
    P.uninstall_group(P.GROUP_VIDEO_FUSED)
    assert RMSNorm.forward is patched
    assert "forward" not in dit.norm1.__dict__ and "forward" not in dit.affine.__dict__


def test_compiled_graph_keeps_the_stock_ops(spy):
    dit = LTX2VideoTransformer3DModel()
    x = _x()
    ref = _stock_out(dit, x)
    _video_load(dit)
    torch._dynamo.reset()
    compiled = torch.compile(dit, backend = "aot_eager", fullgraph = True)
    with torch.no_grad():
        out = compiled(x)
    torch._dynamo.reset()
    assert spy["n"] == 0
    assert torch.equal(out, ref)


def test_existing_instance_forward_is_left_alone():
    dit = LTX2VideoTransformer3DModel()
    hook = lambda h: h  # noqa: E731 -- an offload hook already owns this module's forward
    dit.norm1.forward = hook
    _video_load(dit)
    assert dit.norm1.forward is hook
    P.uninstall_group(P.GROUP_VIDEO_FUSED)
    assert dit.norm1.forward is hook
