# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Where the Wan VAE Winograd conv engages: one-latent-frame decoder calls on paired-frame cards (tiled, 2-GPU split,
a pair that does not fit, a trailing odd frame) get their own raced verdict, and a VAE parked on the host by model /
group offload races on the pipeline's execution card instead of unbinding every conv for the session. CPU only."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

torch = pytest.importorskip("torch")

_DEV = torch.device("cuda", 0)


@pytest.fixture
def wino(monkeypatch):
    from core.inference import diffusion_vae_winograd as w

    monkeypatch.delenv(w.ENV, raising = False)
    monkeypatch.delenv(w.WORKSPACE_ENV, raising = False)
    w.reset()
    yield w
    w.reset()


def _tiny_wan(dtype = torch.bfloat16):
    pytest.importorskip("diffusers")
    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan(
        base_dim = 8, decoder_base_dim = 8, z_dim = 4, dim_mult = [1, 2, 2, 2], num_res_blocks = 1,
        temperal_downsample = [False, True, True], is_residual = True, in_channels = 12, out_channels = 12,
        patch_size = 2, scale_factor_spatial = 16,
    ).to(dtype)  # fmt: skip
    vae.requires_grad_(False)  # a loaded VAE serves under inference: no autograd on the weights
    vae._unsloth_vae_fused_installed = 1
    return vae


class _Store:
    def __init__(self):
        self.table = {}

    def get(self, card, key):
        return self.table.get(key)

    def put(self, card, key, value):
        self.table[key] = value
        return True


def _cuda_host(
    monkeypatch,
    wino,
    frames_per_call = 2,
):
    """A CPU host that plans like an sm80+ CUDA card (paired frames) without touching a GPU."""
    monkeypatch.setattr(wino._torch().cuda, "is_available", lambda: True)
    monkeypatch.setattr(wino, "kernels", lambda: object())
    monkeypatch.setattr(wino, "_index", lambda device: 0)
    monkeypatch.setattr(wino, "_frames_per_call", lambda device: frames_per_call)
    monkeypatch.setattr(
        wino, "is_rocm_torch", lambda torch: False
    )  # an NVIDIA card even on a ROCm torch build
    store = _Store()
    monkeypatch.setattr(wino, "_store", lambda: store)
    return store


def _route_probe(monkeypatch, wino):
    """maybe_conv on shape-only inputs: device checks pass, the conv itself records the call."""
    monkeypatch.setattr(wino, "eligible", lambda x, w: True)
    monkeypatch.setattr(wino, "_compiling_or_capturing", lambda torch: False)
    monkeypatch.setattr(wino, "conv3d", lambda x, w, s, b = None, budget = None: "wino-out")
    wino._WARM.add((0, "bfloat16"))


class _X:
    def __init__(self, shape):
        self.shape = shape
        self.device = types.SimpleNamespace(type = "cuda", index = 0)
        self.dtype = torch.bfloat16
        self.requires_grad = False


def _stage3(wino, vae):
    """(conv, its C, its H, W) of the last decoder stage's residual convs (the 352x640 stage at 1280x704)."""
    shapes = wino.stage_shapes(vae, 1280, 704, 1)
    convs = dict((id(c), c) for c, _ in wino.resblock_convs(vae))
    cid, (c, d, h, w, k) = max(shapes.items(), key = lambda kv: kv[1][2] * kv[1][3])
    return convs[cid], c, h, w


# ---------------------------------------------------------------- one latent frame per call on a paired card


def test_paired_card_races_one_frame_depths_too(monkeypatch, wino):
    vae = _tiny_wan()
    _cuda_host(monkeypatch, wino)
    monkeypatch.setattr(wino, "_race_device", lambda v, pipe = None: (_DEV, torch.bfloat16))
    out: dict = {}
    _, _, _, plan = wino._plan_race(vae, out)
    depths = {entry[0][1] for entry in plan.values()}
    # paired calls: 4 / 6 / 10 frames per stage; one-frame calls: 3 / 4 / 6
    assert {3, 4, 6, 10} <= depths, depths


def test_one_frame_call_routes_on_its_own_verdict(monkeypatch, wino):
    vae = _tiny_wan()
    store = _cuda_host(monkeypatch, wino)
    monkeypatch.setattr(wino, "_race_device", lambda v, pipe = None: (_DEV, torch.bfloat16))
    out: dict = {}
    _, _, card, plan = wino._plan_race(vae, out)
    for skey in plan:
        store.table[skey] = {"winograd": True}
    wino.bind_at_load(vae, start = False)
    _route_probe(monkeypatch, wino)
    conv, c, h, w = _stage3(wino, vae)
    # last stage: a paired call is 10 frames deep, a one-frame call 6 (tiled / split / unpaired / odd tail)
    assert wino.maybe_conv(conv, _X((1, c, 10, h, w))) == "wino-out"
    assert wino.maybe_conv(conv, _X((1, c, 6, h, w))) == "wino-out"
    assert (
        wino.maybe_conv(conv, _X((1, c, 3, h, w))) is None
    )  # the 1-frame first chunk: never raced at d=3 here


def test_a_paired_verdict_never_reaches_a_one_frame_call(monkeypatch, wino):
    vae = _tiny_wan()
    store = _cuda_host(monkeypatch, wino)
    monkeypatch.setattr(wino, "_race_device", lambda v, pipe = None: (_DEV, torch.bfloat16))
    _, _, _, plan = wino._plan_race(vae, {})
    conv, c, h, w = _stage3(wino, vae)
    # paired depth won, one-frame depth lost at the last stage: one-frame calls stay on cuDNN
    for skey, entry in plan.items():
        store.table[skey] = {"winograd": entry[0][1] != 6}
    wino.bind_at_load(vae, start = False)
    _route_probe(monkeypatch, wino)
    assert wino.maybe_conv(conv, _X((1, c, 10, h, w))) == "wino-out"
    assert wino.maybe_conv(conv, _X((1, c, 6, h, w))) is None
    # and the reverse: a one-frame win never extends up to a paired call that lost
    for skey, entry in plan.items():
        store.table[skey] = {"winograd": entry[0][1] != 10}
    wino.bind_at_load(vae, start = False)
    assert wino.maybe_conv(conv, _X((1, c, 10, h, w))) is None
    assert wino.maybe_conv(conv, _X((1, c, 6, h, w))) == "wino-out"


@pytest.mark.parametrize(
    "exc",
    [
        torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 270.00 MiB"),
        RuntimeError("Triton Error [CUDA]: out of memory"),
        RuntimeError("CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate"),
    ],
)
def test_one_frame_oom_falls_back_to_cudnn(monkeypatch, wino, exc):
    """One-frame calls run when the pair did not fit, so memory is tight: an OOM there is a cuDNN fallback for that
    call, never a failed render, and does not switch Winograd off for later calls."""
    from core.inference import diffusion_vae_fused as fused

    vae = _tiny_wan()
    store = _cuda_host(monkeypatch, wino)
    monkeypatch.setattr(wino, "_race_device", lambda v, pipe = None: (_DEV, torch.bfloat16))
    _, _, _, plan = wino._plan_race(vae, {})
    for skey in plan:
        store.table[skey] = {"winograd": True}
    wino.bind_at_load(vae, start = False)
    _route_probe(monkeypatch, wino)
    conv, c, h, w = _stage3(wino, vae)

    def oom(*a, **k):
        raise exc

    monkeypatch.setattr(wino, "conv3d", oom)
    assert wino.maybe_conv(conv, _X((1, c, 6, h, w))) is None
    assert (
        fused._winograd_conv(conv, _X((1, c, 6, h, w)), None) is None
    )  # the caller then runs F.conv3d
    assert wino.COUNTS["fallback_memory"] == 2 and wino._STATE["failed"] is None
    monkeypatch.setattr(wino, "conv3d", lambda *a, **k: "wino-out")
    assert wino.maybe_conv(conv, _X((1, c, 6, h, w))) == "wino-out"
    assert wino.maybe_conv(conv, _X((1, c, 10, h, w))) == "wino-out"


def test_one_frame_regime_waits_for_its_own_race(monkeypatch, wino):
    """Mid-race: the paired verdict binds as soon as its sizes land; the one-frame depth stays on cuDNN until raced."""
    vae = _tiny_wan()
    store = _cuda_host(monkeypatch, wino)
    monkeypatch.setattr(wino, "_race_device", lambda v, pipe = None: (_DEV, torch.bfloat16))
    _, _, _, plan = wino._plan_race(vae, {})
    one_frame = set(wino.stage_shapes(vae, 1280, 704, 1).values()) | set(
        wino.stage_shapes(vae, 832, 480, 1).values()
    )
    paired = set(wino.stage_shapes(vae, 1280, 704, 2).values()) | set(
        wino.stage_shapes(vae, 832, 480, 2).values()
    )
    for skey, entry in plan.items():
        if entry[0] in paired:
            store.table[skey] = {"winograd": True}
    wino.bind_at_load(vae, start = False)
    _route_probe(monkeypatch, wino)
    conv, c, h, w = _stage3(wino, vae)
    assert wino.maybe_conv(conv, _X((1, c, 10, h, w))) == "wino-out"
    assert wino.maybe_conv(conv, _X((1, c, 6, h, w))) is None
    assert one_frame - paired  # the one-frame regime has shapes of its own


def test_unpaired_card_plan_is_unchanged(monkeypatch, wino):
    vae = _tiny_wan()
    _cuda_host(monkeypatch, wino, frames_per_call = 1)
    monkeypatch.setattr(wino, "_race_device", lambda v, pipe = None: (_DEV, torch.bfloat16))
    _, _, _, plan = wino._plan_race(vae, {})
    want = set()
    for width, height in wino.RACE_SIZES:
        want |= set(wino.stage_shapes(vae, width, height, 1).values())
    assert {entry[0] for entry in plan.values()} == want


def test_idle_job_races_every_planned_depth(monkeypatch, wino):
    vae = _tiny_wan()
    store = _cuda_host(monkeypatch, wino)
    monkeypatch.setattr(wino, "_race_device", lambda v, pipe = None: (_DEV, torch.bfloat16))
    wino.bind_at_load(vae, start = False)
    raced = []
    monkeypatch.setattr(
        wino, "race_one",
        lambda conv, norm, shape, d, t, abort = None: raced.append(shape) or {"winograd": True, "ms": {}},
    )  # fmt: skip
    monkeypatch.setattr(wino, "_wait_idle", lambda job: True)
    monkeypatch.setattr(wino, "warm", lambda d, t: wino._WARM.add((0, "bfloat16")))
    monkeypatch.setattr(wino, "_empty_cache_outside_capture", lambda: None)
    import core.inference.diffusion_cuda_graph as cg
    import contextlib

    monkeypatch.setattr(cg, "hold_device_off_capture", lambda i: contextlib.nullcontext(True))
    monkeypatch.setattr(wino, "_device_scope", lambda d: contextlib.nullcontext())
    job = wino._JOB[0]
    wino.run_idle_job(job)
    assert all("error" not in r for r in job.done.values()), job.done
    assert {s[1] for s in raced} >= {3, 4, 6, 10} and len(store.table) == len(raced)
    _route_probe(monkeypatch, wino)
    conv, c, h, w = _stage3(wino, vae)
    assert wino.maybe_conv(conv, _X((1, c, 6, h, w))) == "wino-out"


# ---------------------------------------------------------------- VAE parked on the host by offload


def test_race_device_falls_back_to_the_execution_card(wino):
    vae = _tiny_wan()
    pipe = types.SimpleNamespace(vae = vae, _execution_device = _DEV)
    assert wino._race_device(vae, pipe) == (_DEV, torch.bfloat16)
    assert wino._race_device(vae) == (None, None)
    assert wino._race_device(vae, types.SimpleNamespace(_execution_device = "cpu")) == (None, None)


def test_race_device_rejects_meta_weights(wino):
    vae = _tiny_wan()
    vae.decoder.to("meta")
    assert wino._race_device(vae, types.SimpleNamespace(_execution_device = _DEV)) == (None, None)


def test_offloaded_vae_binds_and_queues_instead_of_unbinding(monkeypatch, wino):
    vae = _tiny_wan()  # weights on the host: model offload parks the VAE there at load
    _cuda_host(monkeypatch, wino)
    pipe = types.SimpleNamespace(vae = vae, _execution_device = _DEV)
    out = wino.bind_at_load(pipe, start = False)
    assert "skip" not in out, out
    assert out.get("queued") and wino._JOB[0] is not None and wino._JOB[0].device == _DEV
    convs = wino.resblock_convs(vae)
    assert convs and all(getattr(c, wino._ATTR, None) is not None for c, _ in convs)
    # the plan never moved the VAE
    assert all(p.device.type == "cpu" for p in vae.parameters())


def test_offloaded_fp32_vae_still_skips(monkeypatch, wino):
    vae = _tiny_wan(torch.float32)
    _cuda_host(monkeypatch, wino)
    out = wino.bind_at_load(types.SimpleNamespace(vae = vae, _execution_device = _DEV), start = False)
    assert out.get("skip") == "VAE not bf16 / fp16 on a CUDA card"


def test_race_one_copies_host_weights_without_moving_the_conv(monkeypatch, wino):
    """race_one on an offloaded conv times a temporary on-card copy; the conv keeps its host weight."""
    vae = _tiny_wan()
    conv, norm = wino.resblock_convs(vae)[0]
    seen = []
    target = torch.device("meta")  # stands in for the card: any device other than the weight's

    def fake_to(self, *a, **k):
        seen.append(k.get("device"))
        return torch.zeros_like(self, device = "cpu")

    monkeypatch.setattr(wino, "eligible", lambda x, w: False)
    monkeypatch.setattr(wino, "_input", lambda *a, **k: None)
    monkeypatch.setattr(torch.Tensor, "to", fake_to)
    rec = wino.race_one(conv, norm, (8, 4, 8, 8, 8), target, torch.bfloat16)
    assert rec == {"skip": "not eligible"} and seen == [target]
    assert conv.weight.device.type == "cpu"


def _conv_at(
    wino,
    vae,
    hw,
    fpc = 1,
    size = (1280, 704),
):
    """The residual conv whose ``fpc``-frame shape at ``size`` has spatial ``hw`` (one class spans several stages)."""
    convs = dict((id(c), c) for c, _ in wino.resblock_convs(vae))
    for cid, shape in wino.stage_shapes(vae, size[0], size[1], fpc).items():
        if (shape[2], shape[3]) == hw and shape[0] == shape[4] == 16:
            return convs[cid], shape
    raise AssertionError(hw)


def test_a_class_spanning_stages_keeps_each_depth_apart(monkeypatch, wino):
    """The 16x16 class spans stages 0-2: a one-frame stage 1 call (d 4) takes the verdict raced at d 4, which here lost
    at the stage 1 sizes, never the paired stage 1 verdict (d 6) that won."""
    vae = _tiny_wan()
    store = _cuda_host(monkeypatch, wino)
    monkeypatch.setattr(wino, "_race_device", lambda v, pipe = None: (_DEV, torch.bfloat16))
    _, _, _, plan = wino._plan_race(vae, {})
    for skey, (shape, _, hw) in plan.items():
        store.table[skey] = {"winograd": not (shape[1] == 4 and hw >= 60 * 104)}
    wino.bind_at_load(vae, start = False)
    _route_probe(monkeypatch, wino)
    stage1, shape = _conv_at(wino, vae, (88, 160))
    assert shape[1] == 4
    assert (
        wino.maybe_conv(stage1, _X((1, 16, 4, 88, 160))) is None
    )  # one-frame stage 1: its depth lost
    assert (
        wino.maybe_conv(stage1, _X((1, 16, 6, 88, 160))) == "wino-out"
    )  # paired stage 1: raced at d 6, won
    stage2, _ = _conv_at(wino, vae, (176, 320))
    assert wino.maybe_conv(stage2, _X((1, 16, 6, 176, 320))) == "wino-out"
    assert wino.maybe_conv(stage2, _X((1, 16, 10, 176, 320))) == "wino-out"


def test_unindexed_execution_device_is_pinned_at_load(monkeypatch, wino):
    vae = _tiny_wan()
    monkeypatch.setattr(wino, "_index", lambda device: 1)
    dev, dtype = wino._race_device(vae, types.SimpleNamespace(_execution_device = "cuda"))
    assert dev == torch.device("cuda", 1) and dtype == torch.bfloat16


def test_a_conv_never_takes_another_stages_verdict_at_the_same_depth(monkeypatch, wino):
    """Paired stage 0 and one-frame stage 1 of the 16x16 class are both 4 deep: stage 1 losing (or not raced yet)
    must not take a measured stage 0 win away, and stage 0 winning must not reach stage 1."""
    vae = _tiny_wan()
    store = _cuda_host(monkeypatch, wino)
    monkeypatch.setattr(wino, "_race_device", lambda v, pipe = None: (_DEV, torch.bfloat16))
    _, _, _, plan = wino._plan_race(vae, {})
    stage0, s0 = _conv_at(wino, vae, (44, 80), fpc = 2)
    stage1, s1 = _conv_at(wino, vae, (88, 160))
    assert s0[1] == s1[1] == 4 and stage0 is not stage1
    stage1_shapes = {
        shape for shape, pairs, _ in plan.values() if any(c is stage1 for c, _ in pairs)
    }
    for missing in (False, True):
        store.table.clear()
        for skey, (shape, _, hw) in plan.items():
            if shape[1] == 4 and shape in stage1_shapes and shape[2] * shape[3] >= 60 * 104:
                if not missing:
                    store.table[skey] = {"winograd": False}
            else:
                store.table[skey] = {"winograd": True}
        wino.bind_at_load(vae, start = False)
        _route_probe(monkeypatch, wino)
        assert wino.maybe_conv(stage0, _X((1, 16, 4, 44, 80))) == "wino-out"
        assert wino.maybe_conv(stage1, _X((1, 16, 4, 88, 160))) is None


def test_race_rejects_a_candidate_when_the_cudnn_error_is_not_finite(monkeypatch, wino):
    vae = _tiny_wan(torch.float32)
    conv, norm = wino.resblock_convs(vae)[0]
    real = torch.nn.functional.conv3d

    def conv3d(x, w, *a, **k):
        out = real(x, w, *a, **k)
        return out if x.dtype == torch.float64 else torch.full_like(out, float("inf"))

    monkeypatch.setattr(torch.nn.functional, "conv3d", conv3d)
    monkeypatch.setattr(wino, "eligible", lambda x, w: True)
    monkeypatch.setattr(wino, "_index", lambda device: 0)
    monkeypatch.setattr(
        wino, "_input", lambda c, d, h, w, dev, dt, seed: torch.randn((1, c, d, h, w))
    )
    monkeypatch.setattr(wino, "conv3d", lambda x, w, s, b = None, budget = None: torch.zeros(1))
    monkeypatch.setattr(
        wino, "_rel_l2", lambda y, ref: float("inf") if torch.isinf(y).any() else 1.0
    )
    c = conv.weight.shape[1]
    rec = wino.race_one(
        conv, norm, (c, 4, 8, 8, conv.weight.shape[0]), conv.weight.device, conv.weight.dtype
    )
    assert rec["accurate"] is False and rec["winograd"] is False
