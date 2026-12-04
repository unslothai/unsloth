# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image stream tier on CPU: parked layout planning, pricing and bit-identical parked renders."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
for p in (_BACKEND, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

STREAM = dict(dit_gb = 21.9, te_gb = 27.2, inflight = 2)
# RTX 6000 Ada capped to 8 GB (the 8 GB OOM report: 7.73 GB free at load, 80.5 GB host)
CARD_8GB = dict(vram_gb = 7.73, host_gb = 80.53)
# RTX 3090 on PCIe 3.0 x4 (19 of 50 blocks streamed, 2.83 s/step); int8 GEMM ~220 TOPS
RTX3090_X4 = dict(vram_gb = 25.06, host_gb = 84.44, h2d_gib_s = 3.0, block_tops = 220 * 0.67)


@pytest.fixture(scope = "module")
def h3i():
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    pytest.importorskip("transformers")
    from core.inference import diffusion_minimax_h3_image

    return diffusion_minimax_h3_image


@pytest.fixture(autouse = True)
def _auto_layout(monkeypatch):
    for name in (
        "UNSLOTH_H3_IMAGE_PARK",
        "UNSLOTH_H3_IMAGE_H2D_GIBS",
        "UNSLOTH_H3_IMAGE_PLACEMENT",
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_SOURCE_RESIZE", "0")
    # old pricing; measured pricing is in test_h3_image_resident_route.py
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_MEASURED_WORKING_SET", "0")


def _device_need_gb(
    h3i,
    plan,
    width = 2048,
    height = 2048,
):
    act = h3i.activation_gb(width, height) + 1.5
    block = (plan.dit_gb - h3i.DIT_TOP_GB) / 50
    layer = (plan.te_gb - h3i.TE_TOP_GB) / 50
    resident = plan.dit_resident_blocks * block
    if plan.parked:
        phase = max(2 * block, 2 * layer + h3i.TE_VISION_GB, h3i.DIT_REFINER_GB)
        if plan.vae_parked:
            return act + resident + h3i.DIT_TOP_GB - h3i.DIT_REFINER_GB + max(phase, plan.vae_gb)
        return act + resident + h3i.DIT_TOP_GB - h3i.DIT_REFINER_GB + plan.vae_gb + phase
    return act + resident + h3i.DIT_TOP_GB + h3i.TE_TOP_GB + plan.vae_gb + 2 * block


def test_an_8gb_card_gets_a_layout_that_fits_it(h3i):
    plan = h3i.plan_placement(**CARD_8GB, **STREAM)
    assert plan.placement == h3i.PLACE_STREAM
    assert plan.parked and plan.vae_parked, plan.reasons
    assert _device_need_gb(h3i, plan) <= CARD_8GB["vram_gb"]
    assert plan.host_need_gb is not None and plan.host_need_gb <= CARD_8GB["host_gb"]


def test_a_card_too_small_for_any_layout_is_refused_at_load(h3i):
    with pytest.raises(RuntimeError, match = r"needs about [0-9.]+ GB of free GPU memory"):
        h3i.plan_placement(vram_gb = 6.0, host_gb = 80.0, **STREAM)


def test_forcing_todays_layout_on_8gb_is_refused_not_run_out_of_memory(h3i, monkeypatch):
    with pytest.raises(RuntimeError, match = "free GPU memory"):
        h3i.plan_placement(**CARD_8GB, **STREAM, park = False)


def test_a_slow_link_keeps_more_blocks_on_the_card(h3i):
    unpriced = h3i.plan_placement(
        vram_gb = RTX3090_X4["vram_gb"], host_gb = RTX3090_X4["host_gb"], **STREAM
    )
    slow = h3i.plan_placement(**RTX3090_X4, **STREAM)
    assert not unpriced.parked and unpriced.dit_resident_blocks == 31  # the reported 3090 plan
    assert slow.parked and slow.h2d_gib_s == 3.0
    assert slow.dit_resident_blocks >= unpriced.dit_resident_blocks + 7, slow.reasons
    assert _device_need_gb(h3i, slow) <= RTX3090_X4["vram_gb"]
    assert "priced faster" in slow.reasons[-1]


@pytest.mark.parametrize("int8_tops", [150.0, 220.0, 284.0])
def test_the_slow_link_decision_holds_across_compute_readings(h3i, int8_tops):
    card = dict(RTX3090_X4, block_tops = int8_tops * h3i.INT8_BLOCK_EFFICIENCY)
    assert h3i.plan_placement(**card, **STREAM).parked


@pytest.mark.parametrize(
    "card",
    [
        dict(
            vram_gb = 24.91, host_gb = 84.1, h2d_gib_s = 24.0, block_tops = 368.0
        ),  # RTX 6000 Ada x16 at 24 GB
        dict(vram_gb = 22.0, host_gb = 60.0, h2d_gib_s = 12.0, block_tops = 134.0),  # L4
        dict(vram_gb = 24.64, host_gb = 160.0, h2d_gib_s = 24.0, block_tops = 272.0),  # A100 on a x16 link
    ],
)
def test_a_fast_link_keeps_todays_layout(h3i, card):
    priced = h3i.plan_placement(**card, **STREAM)
    unpriced = h3i.plan_placement(vram_gb = card["vram_gb"], host_gb = card["host_gb"], **STREAM)
    assert not priced.parked, priced.reasons
    assert priced.dit_resident_blocks == unpriced.dit_resident_blocks


def test_the_render_pricing_matches_the_reported_3090_step(h3i):
    per_step = h3i.stream_render_seconds(
        resident = 31,
        num_blocks = 50,
        block_gb = 0.398,
        steps = 1,
        h2d_gib_s = 3.0,
        block_tops = 220 * 0.67,
        width = 2048,
        height = 2048,
    )
    assert 2.6 < per_step < 3.1


def test_the_render_pricing_matches_the_a100_measurements(h3i):
    # A100 (11.5 GiB/s, int8 GEMM 406 TOPS): 30 resident + 20 streamed 0.953 s/step, all 50 streamed 1.593 s/step
    priced = dict(num_blocks = 50, block_gb = 0.398, steps = 1, h2d_gib_s = 11.5, width = 2048, height = 2048)
    tops = 406 * h3i.INT8_BLOCK_EFFICIENCY
    assert h3i.stream_render_seconds(resident = 30, block_tops = tops, **priced) == pytest.approx(
        0.953, rel = 0.08
    )
    assert h3i.stream_render_seconds(resident = 0, block_tops = tops, **priced) == pytest.approx(
        1.593, rel = 0.08
    )
    assert h3i.stream_render_seconds(resident = 50, block_tops = tops, **priced) == pytest.approx(
        0.578, rel = 0.08
    )


def test_env_switches(h3i, monkeypatch):
    monkeypatch.setenv(h3i.PARK_ENV, "1")
    assert h3i.park_setting() is True
    monkeypatch.setenv(h3i.PARK_ENV, "0")
    assert h3i.park_setting() is False
    monkeypatch.setenv(h3i.PARK_ENV, "auto")
    assert h3i.park_setting() is None
    monkeypatch.setenv(h3i.H2D_ENV, "2.5")
    assert h3i.link_measurements("cpu")[0] == 2.5
    big = dict(vram_gb = 40.0, host_gb = 160.0, **STREAM)
    assert h3i.plan_placement(**big, forced = "stream", park = True).parked


def test_host_parking_brings_weights_in_only_around_the_forward(h3i):
    import torch

    lin = torch.nn.Linear(4, 4)
    seen = []
    parked = h3i.park_on_host(lin, "meta", per_forward = True)
    lin.register_forward_pre_hook(lambda m, a: seen.append(m.weight.device.type))
    assert lin.weight.device.type == "cpu" and parked.bytes == 4 * 4 * 4 + 4 * 4
    out = lin(torch.empty(2, 4, device = "meta"))
    assert out.device.type == "meta" and seen == ["meta"]
    assert lin.weight.device.type == "cpu" and parked.depth == 0
    with pytest.raises(RuntimeError):
        lin(torch.empty(2, 3, device = "meta"))
    assert lin.weight.device.type == "cpu" and parked.depth == 0  # a raising forward still leaves
    assert h3i.park_on_host(lin, "meta") is parked
    assert h3i.unpark(lin) and len(lin._forward_pre_hooks) == 1
    assert not h3i.unpark(lin)


def test_host_lookup_is_bit_identical(h3i):
    import torch

    emb = torch.nn.Embedding(50, 8)
    ids = torch.tensor([[1, 5, 7, 49]])
    want = emb(ids).clone()
    h3i.lookup_on_host(emb, "cpu")
    assert torch.equal(emb(ids), want)


def _stream_plan(h3i, parked, vae_parked):
    real = h3i.plan_placement

    def plan(**kw):
        p = real(**kw)
        p.placement, p.dit_resident_blocks, p.te_resident_layers = h3i.PLACE_STREAM, 1, 0
        p.parked, p.vae_parked = parked, vae_parked
        return p

    return plan


def _render(h3i, root, te, parked, vae_parked, monkeypatch):
    import torch

    monkeypatch.setattr(h3i, "plan_placement", _stream_plan(h3i, parked, vae_parked))
    pipe = h3i.load_minimax_h3_image_pipeline(
        str(root), device = "cpu", text_encoder = copy.deepcopy(te)
    )
    try:
        assert pipe._unsloth_h3_plan.parked is parked
        marks = {
            "refiner": pipe.transformer.token_refiner,
            "vae": pipe.vae,
            "vision": pipe.text_encoder.model.visual,
            "embed": pipe.text_encoder.model.language_model.embed_tokens,
        }
        want = {k: parked for k in marks}
        want["vae"] = vae_parked
        assert {k: h3i.PARKED_ATTR in m.__dict__ for k, m in marks.items()} == want
        image = pipe(
            prompt = "a red cube", height = 64, width = 64, generator = torch.Generator().manual_seed(5)
        ).images[0]
        if vae_parked:
            assert pipe.vae.__dict__[h3i.PARKED_ATTR].depth == 0
            assert pipe.vae.post_quant_conv.weight.device.type == "cpu"
        if parked:
            assert pipe.transformer.token_refiner.__dict__[h3i.PARKED_ATTR].depth == 0
        return torch.tensor(list(image.getdata()))
    finally:
        pipe.release()


def test_the_parked_layout_renders_bit_identically(h3i, tmp_path, monkeypatch):
    import torch

    import _minimax_h3_image_tiny as tiny

    root = tmp_path / "rel"
    ref = tiny.make_tiny_release(root)
    te = tiny.make_text_encoder(ref["tokenizer"])
    today = _render(h3i, root, te, False, False, monkeypatch)
    assert torch.equal(today, _render(h3i, root, te, True, False, monkeypatch))
    assert torch.equal(today, _render(h3i, root, te, True, True, monkeypatch))


def test_a_parked_vae_keeps_its_fp32_fallback_across_decodes(h3i, tmp_path, monkeypatch):
    """After an fp16 overflow recasts the VAE to fp32, the next parked decode must upload fp32, not the snapshot."""
    import torch

    import _minimax_h3_image_tiny as tiny
    from core.inference import diffusion_vae_canvas as canvas

    root = tmp_path / "rel"
    ref = tiny.make_tiny_release(root)
    te = tiny.make_text_encoder(ref["tokenizer"])
    monkeypatch.setattr(h3i, "plan_placement", _stream_plan(h3i, True, True))
    pipe = h3i.load_minimax_h3_image_pipeline(str(root), device = "cpu", text_encoder = te)
    try:
        vae = pipe.vae
        assert canvas._block_linears(vae)
        assert h3i.unpark(vae)
        canvas.install(vae, "cpu", speed = False)
        canvas.set_decoder_dtype(vae, torch.float16)
        vae._unsloth_canvas_half = True
        h3i.park_on_host(vae, "cpu", pin = False)
        seen = []

        def fake_stock(z, *a, **k):
            seen.append(canvas._block_linears(vae)[0].weight.dtype)
            return torch.zeros(1, 3, 64, 64)

        vae.__dict__["_unsloth_canvas_stock_decode"] = fake_stock
        vae.use_tiling = False
        verdicts = iter(["nonfinite"])
        monkeypatch.setattr(canvas, "_probe", lambda out: next(verdicts, None))
        latents = torch.zeros(1, int(vae.config.latent_channels), 4, 4)
        pipe._decode(latents, 64, 64, "pil")
        assert seen == [torch.float16, torch.float32]  # overflowed in fp16, decoded again in fp32
        assert vae._unsloth_canvas_half is False
        assert canvas._block_linears(vae)[0].weight.device.type == "cpu"
        pipe._decode(latents, 64, 64, "pil")
        assert seen[2:] == [torch.float32]
        assert canvas._block_linears(vae)[0].weight.dtype == torch.float32
    finally:
        pipe.release()


def test_a_parked_module_keeps_tensors_its_phase_adds(h3i):
    import torch

    lin = torch.nn.Linear(4, 4)
    parked = h3i.park_on_host(lin, "cpu", pin = False)
    parked.enter()
    lin.register_buffer("extra", torch.ones(3))
    lin.weight = torch.nn.Parameter(torch.full((4, 4), 2.0), requires_grad = False)
    parked.leave()
    parked.enter()
    assert torch.equal(lin.extra, torch.ones(3)) and torch.equal(
        lin.weight, torch.full((4, 4), 2.0)
    )
    parked.leave()
    assert parked.bytes == 4 * 4 * 4 + 4 * 4 + 3 * 4


def test_a_parked_upload_that_runs_out_of_memory_rolls_back(h3i, monkeypatch):
    import torch

    lin = torch.nn.Linear(4, 4)
    parked = h3i.park_on_host(lin, "meta", pin = False)
    real_to = torch.Tensor.to
    calls = []

    def to(self, *args, **kwargs):
        if args and str(args[0]) == "meta":
            calls.append(1)
            if len(calls) == 2:
                raise torch.cuda.OutOfMemoryError("injected: the second tensor does not fit")
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        parked.enter()
    # nothing is left half on the card, and the failed upload does not count as an entry
    assert parked.depth == 0
    assert lin.weight.device.type == "cpu" and lin.bias.device.type == "cpu"
    parked.enter()  # the retry uploads every tensor again
    assert parked.depth == 1 and len(calls) == 4
    assert lin.weight.device.type == "meta" and lin.bias.device.type == "meta"
    parked.leave()
    assert parked.depth == 0 and lin.weight.device.type == "cpu" and lin.bias.device.type == "cpu"
    assert parked.bytes == 4 * 4 * 4 + 4 * 4


@pytest.mark.parametrize(
    "raw, want", [(None, None), ("auto", None), ("0", 0), ("off", 0), ("6", 6), ("junk", None)]
)
def test_denoise_keep_setting(h3i, monkeypatch, raw, want):
    if raw is None:
        monkeypatch.delenv(h3i.DENOISE_KEEP_ENV, raising = False)
    else:
        monkeypatch.setenv(h3i.DENOISE_KEEP_ENV, raw)
    assert h3i.denoise_keep_setting() == want


def test_denoise_keep_fills_only_the_room_past_the_working_set_and_window(h3i):
    gb = 10**9
    block = int(0.389 * gb)
    kw = dict(working_bytes = int(1.75 * gb), window_bytes = 2 * block, block_bytes = block, streamed = 42)
    # 4.1 GB free at the denoise: 4 blocks past a 1.75 GB working set and a 2-block window
    assert h3i.denoise_keep_blocks(available_bytes = int(4.1 * gb), **kw) == 4
    assert h3i.denoise_keep_blocks(available_bytes = int(2.0 * gb), **kw) == 0
    assert h3i.denoise_keep_blocks(available_bytes = 100 * gb, **kw) == 42
    assert h3i.denoise_keep_blocks(available_bytes = 100 * gb, **dict(kw, streamed = 0)) == 0


class _FakeKeepStreamer:
    def __init__(
        self,
        streamed = 40,
        block = 400_000_000,
    ):
        import types

        self.groups = [object() for _ in range(streamed)]
        self.prefetcher = types.SimpleNamespace(
            nbytes = {id(g): block for g in self.groups}, window = 2 * block, kept = {}
        )
        self.armed = []
        self.released = 0
        self._unsloth_role = "transformer"

    def keep_for_phase(self, count):
        self.armed.append(count)
        self.prefetcher.kept = {i: None for i in range(count)}
        return count

    def release_phase(self):
        n = len(self.prefetcher.kept)
        self.prefetcher.kept = {}
        self.released += n
        return n


def _keep_pipe(h3i, placement, streamer):
    import types

    pipe = types.SimpleNamespace()
    pipe._unsloth_h3_plan = h3i.H3ImagePlan(
        placement = placement,
        dit_gb = 21.9,
        te_gb = 27.2,
        vae_gb = 2.34,
        vram_gb = 7.73,
        host_gb = 80.0,
        layout = h3i.LAYOUT_PARKED,
    )
    pipe._unsloth_h3_streamers = [streamer]
    pipe._dit_streamer = lambda: streamer
    pipe._device = lambda: types.SimpleNamespace(type = "cuda")
    for name in ("_keep_for_denoise", "_release_denoise_keep", "_keep_oom"):
        setattr(pipe, name, types.MethodType(getattr(h3i.MiniMaxH3ImagePipeline, name), pipe))
    return pipe


def test_a_denoise_keeps_what_fits_and_gives_it_back(h3i, monkeypatch):
    import torch

    gb = 10**9
    monkeypatch.delenv(h3i.DENOISE_KEEP_ENV, raising = False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_a: (int(4.2 * gb), 8 * gb))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_a: int(1.0 * gb))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *_a: int(0.6 * gb))
    emptied = []
    monkeypatch.setattr(h3i, "_empty_cache", lambda: emptied.append(1))
    streamer = _FakeKeepStreamer()
    pipe = _keep_pipe(h3i, h3i.PLACE_STREAM, streamer)
    job = {"stats": {"canvas": (2048, 2048)}, "ref_images": 0}
    working = h3i.stream_working_gb(h3i.LAYOUT_PARKED, 2048, 2048, 0, 7.73)
    want = int((4.6 * gb - working * gb - 0.8 * gb) // (0.4 * gb))
    assert want > 0
    assert pipe._keep_for_denoise([job]) == want
    assert job["stats"]["denoise_keep_armed"] == want
    assert pipe._release_denoise_keep([job]) == want
    assert job["stats"]["denoise_kept"] == want and emptied
    # forced count (A/B) and the kill switch
    monkeypatch.setenv(h3i.DENOISE_KEEP_ENV, "7")
    assert pipe._keep_for_denoise([job]) == 7
    pipe._release_denoise_keep([job])
    monkeypatch.setenv(h3i.DENOISE_KEEP_ENV, "0")
    assert pipe._keep_for_denoise([job]) == 0
    # only the stream tier keeps anything
    monkeypatch.delenv(h3i.DENOISE_KEEP_ENV)
    assert (
        _keep_pipe(h3i, h3i.PLACE_DIT_RESIDENT, _FakeKeepStreamer())._keep_for_denoise([job]) == 0
    )


def test_an_oom_with_blocks_kept_turns_keeping_off_for_the_session(h3i, monkeypatch):
    monkeypatch.setenv(h3i.DENOISE_KEEP_ENV, "5")
    pipe = _keep_pipe(h3i, h3i.PLACE_STREAM, _FakeKeepStreamer())
    job = {"stats": {"canvas": (2048, 2048)}, "ref_images": 0}
    assert not pipe._keep_oom()  # nothing armed: the old demotion path
    assert pipe._keep_for_denoise([job]) == 5
    assert pipe._keep_oom() is True
    assert pipe._keep_for_denoise([job]) == 0


# RTX 6000 Ada (tester r12: 18.3 GiB/s, 324 TOPS) and Colab A100-40 (11.5 GiB/s, 271 TOPS) at simulated caps.
ADA = dict(h2d_gib_s = 18.3, block_tops = 324)
A100_LINK = dict(h2d_gib_s = 11.5, block_tops = 271)


@pytest.mark.parametrize(
    "card, vram, want",
    [
        (
            ADA,
            7.72,
            "parked+vae",
        ),  # was parked (2 resident): spread pricing with the kept blocks moves it
        (ADA, 11.6, "parked+vae"),
        (ADA, 15.6, "parked"),
        (ADA, 23.6, "parked"),
        (A100_LINK, 7.72, "parked+vae"),
        (A100_LINK, 23.6, "parked"),
        (dict(h2d_gib_s = 11.5, block_tops = 100), 7.72, "parked"),  # L4: compute-bound, the VAE stays
        (dict(h2d_gib_s = 53.0, block_tops = 446), 15.6, "today"),  # G4: fast link
    ],
)
def test_spread_pricing_only_moves_copy_bound_cards_to_more_parked_layouts(
    h3i, monkeypatch, card, vram, want
):
    monkeypatch.delenv(h3i.DENOISE_KEEP_ENV, raising = False)
    monkeypatch.delenv(h3i.MEASURED_WORKING_SET_ENV)  # Studio's default (measured) pricing
    plan = h3i.plan_placement(vram_gb = vram, host_gb = 86.0, **STREAM, **card)
    assert plan.layout == want, plan.reasons


def test_spread_pricing_never_picks_a_less_parked_layout_than_the_tail_formula(h3i, monkeypatch):
    order = [h3i.LAYOUT_TODAY, h3i.LAYOUT_PARKED, h3i.LAYOUT_PARKED_VAE]
    cards = (
        ADA,
        A100_LINK,
        dict(h2d_gib_s = 3.0, block_tops = 147),
        dict(h2d_gib_s = 53.0, block_tops = 446),
    )
    monkeypatch.delenv(h3i.MEASURED_WORKING_SET_ENV)
    for keep in ("0", "auto"):
        monkeypatch.setenv(h3i.DENOISE_KEEP_ENV, keep)
        for card in cards:
            for vram in (7.72, 9.0, 11.6, 13.5, 15.6, 19.0, 23.6):
                plan = h3i.plan_placement(vram_gb = vram, host_gb = 86.0, **STREAM, **card)
                with monkeypatch.context() as m:
                    m.setattr(
                        h3i, "PARK_MIN_SAVING_SPREAD", 10.0
                    )  # spread pricing never moves the pick
                    tail = h3i.plan_placement(vram_gb = vram, host_gb = 86.0, **STREAM, **card)
                assert order.index(plan.layout) >= order.index(tail.layout), (
                    card,
                    vram,
                    plan.reasons,
                )


def test_spread_pricing_matches_the_a100_steps(h3i):
    # A100-40 at 11.5 GiB/s, 2048x2048: 48 streamed 1.55 s/step, 38 streamed 1.235 s/step; a denoise keeping 4 on top
    # of 8 resident (parked+vae) 7.71 s for 6 steps (priced 7.31 s: the release and per-step overheads are not priced)
    priced = dict(
        num_blocks = 50, block_gb = 0.389, h2d_gib_s = 11.5, block_tops = 271, width = 2048, height = 2048
    )
    step = lambda resident: h3i.stream_render_seconds(
        resident = resident, steps = 1, spread = True, **priced
    )
    assert step(2) == pytest.approx(1.55, rel = 0.05)
    assert step(12) == pytest.approx(1.235, rel = 0.05)
    six = h3i.stream_render_seconds(resident = 8, steps = 6, spread = True, kept = 4, **priced)
    assert six == pytest.approx(7.71, rel = 0.08)


def test_a_second_oom_after_a_kept_retry_still_demotes(h3i, monkeypatch):
    import types

    import torch

    monkeypatch.setenv(h3i.DENOISE_KEEP_ENV, "5")
    monkeypatch.setattr(h3i, "_empty_cache", lambda: None)
    pipe = _keep_pipe(h3i, h3i.PLACE_STREAM, _FakeKeepStreamer())
    calls, demoted = [], []

    def render(*_a, batch_index = 0):
        calls.append(batch_index)
        if len(calls) == 1:
            pipe._keep_for_denoise([{"stats": {"canvas": (2048, 2048)}, "ref_images": 0}])
        if len(calls) < 3:
            raise torch.OutOfMemoryError("injected")
        return ["image"]

    pipe._render_one = render
    pipe._oom_demotable = lambda: True
    pipe._oom_demote = lambda why: demoted.append(why) or True
    pipe._render_one_retrying = types.MethodType(
        h3i.MiniMaxH3ImagePipeline._render_one_retrying, pipe
    )
    assert pipe._render_one_retrying((), 0) == ["image"]
    assert len(calls) == 3 and demoted == ["injected"]
    assert pipe.__dict__.get("_unsloth_h3_keep_off") is True
