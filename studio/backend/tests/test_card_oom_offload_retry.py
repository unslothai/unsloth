# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""OOM retries once with offloading; Fast memory mode errors instead."""

from __future__ import annotations

import dataclasses
import gc
import sys
import types
import weakref

import pytest

from core.inference import diffusion_memory as dm
from core.inference import diffusion_prequant as prequant
from core.inference.video import VideoBackend

from . import test_diffusion_pipeline_prequant as image
from . import test_video_quantised_offload as video
from .test_video_backend import _FakeLtx25Encoder
from .test_video_load_host_memory import ABSENT, SHORT, _no_file

CARD = RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
FAST = "graphics card ran out of memory .* Memory is set to Fast, .* was not downloaded"
TARGET = image._target()
image_runtime = image.fake_runtime
video_runtime = video.fake_runtime


def _plan(
    policy = "none",
    *,
    unified = False,
    **over,
):
    fields = dict(
        requested_mode = "auto",
        offload_policy = policy,
        vae_tiling = False,
        vae_slicing = False,
        device_memory = dm.DeviceMemory(
            "cuda", "cuda", "unified_memory" if unified else "discrete_vram", 9_000, 24_000
        ),
        estimates = {"model_dense_mib": 19_000, "companion_dense_mib": 7_500},
        reasons = ("planned",),
    )
    return dm.MemoryPlan(**{**fields, **over})


@pytest.mark.parametrize(
    "plan",
    [
        _plan(),
        _plan("group", stream_transformer = False, stream_text_encoders = True),
        _plan(secondary_ordinal = 1, secondary_components = ("text_encoder",), fallback_plan = _plan()),
        _plan(layer_split = object()),
    ],
    ids = ["resident", "resident denoiser", "encoder on a second card", "blocks on two cards"],
)
def test_a_denoiser_planned_on_the_card_streams(plan):
    new = dm.card_oom_offload_plan(plan, TARGET)
    assert new.offload_policy == dm.OFFLOAD_STREAMING
    assert not dm.plan_keeps_transformer_resident(new)
    assert (new.secondary_ordinal, new.layer_split, new.fallback_plan) == (None, None, None)
    assert new.reasons == ("planned", dm.CARD_OOM_REASON)


def test_a_plan_that_already_offloads_keeps_its_tier():
    new = dm.card_oom_offload_plan(_plan("group", resident_transformer_mib = 512), TARGET)
    assert (new.offload_policy, new.resident_transformer_mib) == ("group", 512)


@pytest.mark.parametrize("why", ["switch", "unified", "no offload", "no plan"])
def test_no_retry_where_nothing_can_be_offloaded(monkeypatch, why):
    target = TARGET
    plan = None if why == "no plan" else _plan(unified = why == "unified")
    if why == "switch":
        monkeypatch.setenv(dm.CARD_OOM_RETRY_ENV, "0")
    if why == "no offload":
        target = dataclasses.replace(TARGET, supports_model_cpu_offload = False)
    assert dm.card_oom_offload_plan(plan, target) is None


@pytest.mark.parametrize(
    "exc, card", [(CARD, True), (SHORT[1], False), (SHORT[2], False), (ABSENT, False)]
)
def test_the_loader_tells_a_full_card_from_other_faults(monkeypatch, exc, card):
    _no_file(monkeypatch, exc)
    source = prequant.PrequantSource(kind = "repo", location = "unsloth/x", filename = "x.pt")
    load = lambda: prequant.load_prequantized_transformer(
        object, "org/x", source, device = "cpu", dtype = None, scheme = "fp8"
    )
    assert load() is None
    assert prequant.take_card_oom() is card
    assert prequant.take_card_oom() is False


def test_a_failed_attempt_leaves_nothing_on_the_card(monkeypatch):
    """The second read needs the room: neither the error nor its traceback may keep the half-moved module."""
    import torch
    import core.inference.diffusion_comfy_quant as comfy

    held = []

    class Half(torch.nn.Module):
        def to(self, *_a, **_k):
            held.append(weakref.ref(self))
            raise RuntimeError(str(CARD))

    monkeypatch.setattr(prequant, "hosted_prequant_refusal", lambda *_a, **_k: None)
    monkeypatch.setattr(prequant, "_resolve_checkpoint_path", lambda *_a, **_k: "x.safetensors")
    monkeypatch.setattr(comfy, "scan_comfy_quant", lambda _p: object())
    monkeypatch.setattr(comfy, "load_comfy_prequant", lambda *_a, **_k: Half())
    source = prequant.PrequantSource(kind = "repo", location = "unsloth/x", filename = "x")
    assert (
        prequant.load_prequantized_transformer(
            object, "org/x", source, device = "cpu", dtype = None, scheme = "int8"
        )
        is None
    )
    assert prequant.take_card_oom()
    gc.collect()
    assert [ref() for ref in held] == [None]


def _image(
    monkeypatch,
    outcomes,
    *,
    streams = True,
    cached = False,
    plan = None,
):
    """``outcomes``: what each load of the hosted file does (an error, or None = it loads)."""
    import core.inference.diffusion_te_prequant as te

    backend, spy = image._load_backend(monkeypatch)
    spy.applied, spy.freed, left = [], [], list(outcomes)
    monkeypatch.setattr(dm, "torchao_scheme_streams", lambda *_a, **_k: streams)
    monkeypatch.setattr(dm, "_torchao_stream_pinnable", lambda *_a, **_k: streams)
    monkeypatch.setattr(image.DiffusionBackend, "_plan_memory", lambda *_a, **_k: plan or _plan())
    monkeypatch.setattr(image.dmod, "_dense_component_cached", lambda *_a, **_k: cached)
    monkeypatch.setattr(te, "_dense_component_cached", lambda *_a, **_k: cached)
    monkeypatch.setattr(image.dmod, "clear_gpu_cache", lambda: spy.freed.append(len(spy.seeds)))

    def load(_cls, base, source, **kwargs):
        spy.seeds.append({"source": source, **kwargs})
        exc = left.pop(0)
        prequant._LAST_FAILURE.card_oom = exc is CARD
        return image._FakeTransformer() if exc is None else None

    def apply(_pipe, placed, **_k):
        spy.applied.append(placed)
        return placed.offload_policy, False

    monkeypatch.setattr(prequant, "load_prequantized_transformer", load)
    monkeypatch.setattr(image.dmod, "apply_memory_plan", apply)
    return backend, spy


@pytest.mark.parametrize("mode", [None, "auto"])
def test_an_image_model_loads_the_same_file_again_offloaded(image_runtime, monkeypatch, mode):
    backend, spy = _image(monkeypatch, [CARD, None])
    status = image._load(backend, memory_mode = mode)

    first, second = spy.seeds
    assert first["source"] == second["source"]
    assert (first["placement_device"], second["placement_device"]) == ("cuda", "cpu")
    assert 1 in spy.freed  # the failed attempt went before the second one started
    assert spy.restored == [] and spy.quantised == []
    assert status["transformer_quant"] == "fp8"
    assert not dm.plan_keeps_transformer_resident(spy.applied[-1])
    assert status["resolved"]["memory_mode"]["reason"] == dm.CARD_OOM_REASON


def test_an_image_model_retries_where_only_pageable_memory_streams(image_runtime, monkeypatch):
    """WSL2: the first plan takes a stream without an up-front pin, so the second one must too."""
    backend, spy = _image(monkeypatch, [CARD, None])
    monkeypatch.setattr(dm, "_torchao_stream_pinnable", lambda *_a, **_k: False)
    monkeypatch.setattr(dm, "_torchao_stream_stageable", lambda *_a, **_k: True)
    image._load(backend)
    assert [seed["placement_device"] for seed in spy.seeds] == ["cuda", "cpu"]
    assert spy.restored == []


def test_an_image_model_stopped_after_the_full_card_is_not_read_again(image_runtime, monkeypatch):
    backend, spy = _image(monkeypatch, [CARD, None])
    checks = backend._raise_if_load_cancelled

    def cancelled(token):
        if spy.seeds:
            raise RuntimeError("Cancelled")
        return checks(token)

    monkeypatch.setattr(backend, "_raise_if_load_cancelled", cancelled)
    with pytest.raises(RuntimeError, match = "Cancelled"):
        image._load(backend)
    assert len(spy.seeds) == 1


def test_an_image_model_that_fits_loads_once_as_before(image_runtime, monkeypatch):
    backend, spy = _image(monkeypatch, [None])
    status = image._load(backend)
    assert [seed["placement_device"] for seed in spy.seeds] == ["cuda"]
    assert spy.applied[-1].offload_policy == "none"
    assert (
        status["resolved"]["memory_mode"]["reason"]
        == "everything fits on the GPU, no offload needed"
    )


@pytest.mark.parametrize(
    "outcomes, streams, loads",
    [([CARD, CARD], True, 2), ([CARD, ABSENT], True, 2), ([CARD], False, 1), ([ABSENT], True, 1)],
    ids = ["full again", "unreadable then", "cannot stream", "missing file"],
)
def test_an_image_model_falls_back_as_before_after_at_most_one_retry(
    image_runtime, monkeypatch, outcomes, streams, loads
):
    backend, spy = _image(monkeypatch, outcomes, streams = streams)
    status = image._load(backend)
    assert len(spy.seeds) == loads
    assert spy.restored
    assert status["resolved"]["memory_mode"]["reason"] != dm.CARD_OOM_REASON


@pytest.mark.parametrize("why", ["full size on disk", "switch off", ""])
def test_an_image_model_set_to_fast_is_not_offloaded(image_runtime, monkeypatch, why):
    backend, spy = _image(monkeypatch, [CARD], cached = why == "full size on disk")
    if why == "switch off":
        monkeypatch.setenv(dm.CARD_OOM_RETRY_ENV, "0")
    if why:
        image._load(backend, memory_mode = "fast")
    else:
        with pytest.raises(RuntimeError, match = FAST):
            image._load(backend, memory_mode = "fast")
        assert spy.restored == []
    assert len(spy.seeds) == 1


def _video(
    monkeypatch,
    outcomes,
    *,
    tier,
    free_after = None,
):
    import core.inference.diffusion_te_prequant as te
    import core.inference.video as V
    import core.inference.video_denoiser_prequant as vdp

    spy = video._spoof(monkeypatch, tier_gib = tier, cap = (8, 9))
    video._streaming_supported(monkeypatch)
    spy.hosted, left, before = [], list(outcomes), V.settled_snapshot_device_memory(None)

    def seed(_fam, _base, *, scheme, **kwargs):
        spy.seeded.append(scheme)
        spy.seed_kw.append(kwargs)
        exc = left.pop(0)
        prequant._LAST_FAILURE.card_oom = exc is CARD
        if exc is CARD and free_after is not None:
            now = dataclasses.replace(before, free_mib = free_after)
            monkeypatch.setattr(V, "settled_snapshot_device_memory", lambda *_a, **_k: now)
        return {"transformer": object()} if exc is None else {}

    def read_hosted(_fam, spec, **_k):
        spy.hosted.append(spec["scheme"])
        return {"transformer": object()}

    monkeypatch.setattr(vdp, "denoiser_prequant_pipe_kwargs", seed)
    monkeypatch.setattr(V, "_read_native_quant_from_cache", lambda *_a, **_k: {})
    monkeypatch.setattr(V, "_read_native_quant_from_hosted", read_hosted)
    monkeypatch.setattr(te, "_dense_component_cached", lambda *_a, **_k: False)
    return spy


@pytest.mark.parametrize("free_after", [None, 9_000], ids = ["same free memory", "card filled up"])
def test_a_video_model_streams_the_same_fp8_file(video_runtime, monkeypatch, free_after):
    spy = _video(monkeypatch, [CARD, None], tier = 24, free_after = free_after)
    status = VideoBackend().load_pipeline(video.FAMILIES["wan2.2-ti2v-5b"], transformer_quant = "fp8")
    assert spy.seeded == ["fp8", "fp8"]
    assert [kw["placement_device"] for kw in spy.seed_kw] == [None, "cpu"]
    assert status["transformer_quant"] == "fp8" and not spy.quant
    assert not dm.plan_keeps_transformer_resident(spy.plans[-1])
    assert status["resolved"]["memory_mode"]["reason"] == dm.CARD_OOM_REASON


@pytest.mark.parametrize("free_after", [None, 9_000], ids = ["same free memory", "card filled up"])
def test_a_video_model_reads_the_same_int8_file_offloaded(video_runtime, monkeypatch, free_after):
    import core.inference.video as V

    spy = _video(monkeypatch, [CARD], tier = 24, free_after = free_after)
    monkeypatch.setattr(V, "_video_native_hosted_scheme", lambda *_a, **_k: "int8")
    status = VideoBackend().load_pipeline(
        video.FAMILIES["wan2.2-ti2v-5b"], transformer_quant = "int8"
    )
    assert (spy.seeded, spy.hosted) == (["int8"], ["int8"])
    assert not dm.plan_keeps_transformer_resident(spy.plans[-1])
    assert status["resolved"]["memory_mode"]["reason"] == dm.CARD_OOM_REASON


@pytest.mark.parametrize("full", [True, False])
def test_the_ltx25_encoder_leaves_the_card_with_the_denoiser(video_runtime, monkeypatch, full):
    import core.inference.video as V

    spy = _video(monkeypatch, [CARD if full else None], tier = 80, free_after = 30_000)
    monkeypatch.setattr(V, "_video_native_hosted_scheme", lambda *_a, **_k: "int8")
    workers, events = [], []

    class Worker(_FakeLtx25Encoder):
        def __init__(self, **kw):
            self.config = kw
            workers.append(kw["resident"])
            events.append("start")

        def close(self):
            events.append("stop")

    monkeypatch.setattr("core.inference.video_ltx25.start_text_encoder", lambda **kw: Worker(**kw))
    VideoBackend().load_pipeline("Lightricks/LTX-2.5-Diffusers", transformer_quant = "int8")
    assert spy.seeded == ["int8"]
    assert workers == ([True, False] if full else [True])
    assert events[:2] == (["start", "stop"] if full else ["start"])


@pytest.mark.parametrize("told", [True, False])
def test_the_ltx25_encoder_learns_that_the_full_size_denoiser_comes(
    video_runtime, monkeypatch, told
):
    _video(monkeypatch, [None], tier = 128)
    monkeypatch.setattr(
        "core.inference.video_denoiser_prequant.denoiser_prequant_pipe_kwargs", lambda *_a, **_k: {}
    )
    monkeypatch.setattr(
        "core.inference.diffusion_fast_load._windows_rocm_igpu_ring", lambda _device: True
    )
    shares, stops = [], []

    class Worker(_FakeLtx25Encoder):
        def __init__(self, **kw):
            shares.append(kw["server_weights_mib"])
            self.config = {**kw, **({"server_takes_mib": shares[-1]} if told else {})}

        def close(self):
            stops.append(len(shares))

    monkeypatch.setattr("core.inference.video_ltx25.start_text_encoder", lambda **kw: Worker(**kw))
    VideoBackend().load_pipeline("Lightricks/LTX-2.5-Diffusers", transformer_quant = "int8")
    if told:
        assert stops[0] == 1 and len(shares) == 2 and shares[1] > shares[0] + 10_000
    else:
        assert len(shares) == 1


def test_a_video_status_does_not_claim_the_retry_when_the_file_cannot_be_read(
    video_runtime, monkeypatch
):
    import core.inference.video as V

    _video(monkeypatch, [CARD], tier = 24)
    monkeypatch.setattr(V, "_video_native_hosted_scheme", lambda *_a, **_k: "int8")
    monkeypatch.setattr(V, "_read_native_quant_from_hosted", lambda *_a, **_k: {})
    status = VideoBackend().load_pipeline(
        video.FAMILIES["wan2.2-ti2v-5b"], transformer_quant = "int8"
    )
    assert status["resolved"]["memory_mode"]["reason"] != dm.CARD_OOM_REASON


def test_a_video_model_that_fits_loads_once_as_before(video_runtime, monkeypatch):
    spy = _video(monkeypatch, [None], tier = 24)
    status = VideoBackend().load_pipeline(video.FAMILIES["wan2.2-ti2v-5b"])
    assert (spy.seeded, spy.hosted) == (["int8"], [])
    assert status["resolved"]["memory_mode"]["reason"] != dm.CARD_OOM_REASON


def test_a_video_model_set_to_fast_is_not_offloaded(video_runtime, monkeypatch):
    spy = _video(monkeypatch, [CARD], tier = 48)
    with pytest.raises(RuntimeError, match = FAST):
        VideoBackend().load_pipeline(
            video.FAMILIES["wan2.2-ti2v-5b"], transformer_quant = "int8", memory_mode = "fast"
        )
    assert spy.seeded == ["int8"]


@pytest.mark.parametrize("scheme", ["fp8", "int8"])
def test_a_video_model_set_to_fast_uses_the_full_size_model_on_disk(
    video_runtime, monkeypatch, scheme
):
    import core.inference.diffusion_te_prequant as te
    import core.inference.video as V

    spy = _video(monkeypatch, [CARD, None], tier = 48)
    monkeypatch.setattr(te, "_dense_component_cached", lambda *_a, **_k: True)
    monkeypatch.setattr(V, "_video_native_hosted_scheme", lambda *_a, **_k: "int8")
    status = VideoBackend().load_pipeline(
        video.FAMILIES["wan2.2-ti2v-5b"], transformer_quant = scheme, memory_mode = "fast"
    )
    assert (spy.seeded, spy.hosted) == ([scheme], [])
    assert spy.plans[-1].offload_policy == "none"
    assert status["resolved"]["memory_mode"]["reason"] != dm.CARD_OOM_REASON


def _h3(
    monkeypatch,
    outcomes,
    *,
    forced = None,
    vram = (80.0, 24.0),
):
    h3i = pytest.importorskip("core.inference.diffusion_minimax_h3_image")
    left, budgets, spy = list(outcomes), list(vram), types.SimpleNamespace(loads = [], dense = 0)

    class Stop(Exception):
        pass

    def hosted(_scheme, *, keep_on_device, **_k):
        spy.loads.append(keep_on_device)
        exc = left.pop(0)
        prequant._LAST_FAILURE.card_oom = exc is CARD
        if exc is None:
            raise Stop  # the rest of the load is not under test
        return None

    def dense(*_a, **_k):
        spy.dense += 1
        raise Stop

    if forced:
        monkeypatch.setenv(h3i.PLACEMENT_ENV, forced)
    monkeypatch.setattr(
        h3i,
        "device_budgets",
        lambda _d: (budgets.pop(0) if len(budgets) > 1 else budgets[0], 128.0),
    )
    monkeypatch.setattr(h3i, "_h3_image_prelock_stage_enabled", lambda: False)
    monkeypatch.setattr(h3i, "_hub_files", lambda *_a, **_k: h3i.Path("missing"))
    monkeypatch.setattr(h3i, "link_measurements", lambda *_a: (None, None))
    monkeypatch.setattr(h3i, "resolve_dit_scheme", lambda *_a, **_k: ("int8", "auto"))
    monkeypatch.setattr(h3i, "_rdna_reason", lambda *_a: None)
    monkeypatch.setattr(h3i, "load_hosted_prequant_transformer", hosted)
    monkeypatch.setattr(h3i, "load_h3_image_transformer", dense)
    monkeypatch.setattr(
        "core.inference.diffusion_precision.torchao_quantize_importable", lambda: True
    )
    with pytest.raises(Stop):
        h3i.load_minimax_h3_image_pipeline(device = "cuda")
    return spy


def test_h3_image_streams_the_same_file(monkeypatch):
    spy = _h3(monkeypatch, [CARD, None])
    assert (spy.loads, spy.dense) == ([True, False], 0)


@pytest.mark.parametrize(
    "outcomes, forced, loads",
    [
        ([None], None, [True]),
        ([ABSENT], None, [True]),
        ([CARD], "resident", [True]),
        ([CARD, CARD], None, [True, False]),
    ],
    ids = ["fits", "missing file", "placement forced", "full again"],
)
def test_h3_image_retries_only_a_full_card_and_only_once(monkeypatch, outcomes, forced, loads):
    spy = _h3(monkeypatch, outcomes, forced = forced)
    assert spy.loads == loads
    assert spy.dense == (0 if outcomes == [None] else 1)
