# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 dev STG prefix reuse on a tiny real Diffusers LTX-2 DiT (4 blocks, STG on block 2) on CPU.

fp32 reuse matches the stock recompute to rounding; the kill switch is bit-exact stock."""

from __future__ import annotations

import types

import pytest

from core.inference import video_ltx25_stg_prefix as sp

_STG = [2]
_LAYERS = 4
_HELPERS: list = []


def _batch_helpers():
    """test_video_batch_ltx25's tiny LTX-2 pipeline builder (and its stub encoder), loaded by path."""
    if not _HELPERS:
        import importlib.util
        from pathlib import Path

        path = Path(__file__).with_name("test_video_batch_ltx25.py")
        spec = importlib.util.spec_from_file_location("_ltx25_stg_prefix_batch_helpers", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _HELPERS.append(module)
    return _HELPERS[0]


def _transformer(layers: int = _LAYERS):
    helpers = _batch_helpers()
    _CAPTION = helpers._CAPTION
    m = helpers._ltx2_modules()
    import inspect

    import torch

    if "perturbed_attn" not in inspect.signature(m.transformer.__init__).parameters:
        pytest.skip("this Diffusers' LTX-2 DiT has no STG (perturbed_attn)")
    torch.manual_seed(0)
    t = m.transformer(
        in_channels = 4,
        out_channels = 4,
        patch_size = 1,
        patch_size_t = 1,
        num_attention_heads = 2,
        attention_head_dim = 8,
        cross_attention_dim = 16,
        audio_in_channels = 4,
        audio_out_channels = 4,
        audio_num_attention_heads = 2,
        audio_attention_head_dim = 4,
        audio_cross_attention_dim = 8,
        num_layers = layers,
        qk_norm = "rms_norm_across_heads",
        caption_channels = _CAPTION,
        rope_double_precision = False,
        rope_type = "split",
        perturbed_attn = True,
    ).eval()
    # Random init leaves the gates near zero; spread them so every block (and the STG perturbation) matters.
    with torch.no_grad():
        for name, p in t.named_parameters():
            if "scale_shift_table" in name:
                p.normal_(0, 0.5)
    return t


def _pipe():
    from core.inference import video_ltx25

    pipe = _batch_helpers()._tiny_ltx25([])
    pipe.transformer = _transformer()
    assert video_ltx25.prepare_scheduler(pipe, dev = True)
    return pipe


def _call(
    prompts = "a cat on a sofa",
    seeds = (11,),
    **over,
):
    import torch

    gens = [torch.Generator().manual_seed(s) for s in seeds]
    call = dict(
        prompt = prompts,
        negative_prompt = "blurry" if isinstance(prompts, str) else ["blurry"] * len(prompts),
        width = 64,
        height = 64,
        num_frames = 9,
        num_inference_steps = 3,
        guidance_scale = 3.0,
        stg_scale = 1.0,
        modality_scale = 3.0,
        spatio_temporal_guidance_blocks = list(_STG),
        generator = gens[0] if len(gens) == 1 else gens,
        output_type = "latent",
        return_dict = False,
    )
    call.update(over)
    return call


def _run(pipe, call, wrap: bool):
    import torch
    with torch.no_grad():
        if not wrap:
            return pipe(**call)
        with sp.stg_prefix_reuse(pipe, call):
            return pipe(**call)


def _close(
    a,
    b,
    tol = 1e-4,
):
    import torch
    for x, y in zip(a, b):
        assert x.shape == y.shape
        assert torch.allclose(x.float(), y.float(), rtol = tol, atol = tol), float((x - y).abs().max())


def _equal(a, b):
    import torch
    assert all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    # Forced on: Auto needs a CUDA card's verdict (test_auto_* cover it).
    monkeypatch.setenv(sp.STG_PREFIX_ENV, "1")
    monkeypatch.delenv(sp.STG_PREFIX_CHECK_ENV, raising = False)
    sp.reset_stats()


def test_kill_switch_installs_nothing_and_is_exact_stock(monkeypatch):
    pipe = _pipe()
    cls = type(pipe.transformer)
    stock = _run(pipe, _call(), wrap = False)
    monkeypatch.setenv(sp.STG_PREFIX_ENV, "0")
    with sp.stg_prefix_reuse(pipe, _call()) as state:
        assert state is None and type(pipe.transformer) is cls
    _equal(_run(pipe, _call(), wrap = True), stock)
    assert sp.STATS["renders"] == sp.STATS["reused"] == sp.STATS["captured"] == 0


def test_dev_pipeline_reuses_every_step_and_matches_stock():
    pipe = _pipe()
    cls = type(pipe.transformer)
    stock = _run(pipe, _call(), wrap = False)
    reused = _run(pipe, _call(), wrap = True)
    assert type(pipe.transformer) is cls and "transformer_blocks" not in pipe.transformer.__dict__
    assert sp.STATS["renders"] == 1
    assert sp.STATS["captured"] == sp.STATS["reused"] == 3
    assert sp.STATS["skipped_blocks"] == 3 * _STG[0]
    assert sp.STATS["computed"] == 0 and sp.STATS["declined"] == 0, sp.STATS["decline_reasons"]
    _close(reused, stock)
    # A plain run afterwards is stock again (nothing left installed).
    _equal(_run(pipe, _call(), wrap = False), stock)


def test_a_stop_ends_a_reused_step_before_its_next_block():
    from core.inference.stop_pacing import StopRequested, stop_between_blocks

    pipe = _pipe()
    blocks = pipe.transformer.transformer_blocks
    whole = _run(pipe, _call(), wrap = True)
    ran, stop_after = [], [None]

    def check():
        if len(ran) == stop_after[0]:
            raise StopRequested()

    handles = [b.register_forward_hook(lambda *_: ran.append(1)) for b in blocks]
    try:
        with stop_between_blocks([pipe.transformer], check):
            _equal(_run(pipe, _call(), wrap = True), whole)
        # The CFG call runs every block, the STG call only those from the first perturbed one.
        for stop_after[0] in (1, _LAYERS + 1):
            ran.clear()
            with pytest.raises(StopRequested), stop_between_blocks([pipe.transformer], check):
                _run(pipe, _call(), wrap = True)
            assert len(ran) == stop_after[0]
            assert "transformer_blocks" not in pipe.transformer.__dict__
    finally:
        for handle in handles:
            handle.remove()
    _equal(_run(pipe, _call(), wrap = True), whole)


def test_stg_actually_changes_the_result():
    """Guard for the harness: the STG pass must matter, else reuse-vs-stock proves nothing."""
    import torch

    pipe = _pipe()
    on = _run(pipe, _call(), wrap = False)
    off = _run(pipe, _call(stg_scale = 0.0, audio_stg_scale = 0.0), wrap = False)
    assert not torch.allclose(on[0], off[0], atol = 1e-4)


def test_skipped_blocks_really_do_not_run():
    pipe = _pipe()
    ran: list = []
    handles = [
        b.register_forward_pre_hook(lambda m, a, i = i: ran.append(i))
        for i, b in enumerate(pipe.transformer.transformer_blocks)
    ]
    try:
        _run(pipe, _call(num_inference_steps = 2), wrap = True)
    finally:
        for h in handles:
            h.remove()
    # Per step: CFG call all 4; STG call blocks 2, 3 only; modality call all 4.
    assert ran == [0, 1, 2, 3, 2, 3, 0, 1, 2, 3] * 2


def test_batched_clips_reuse_their_positive_rows():
    pipe = _pipe()
    call = _call(prompts = ["a cat on a sofa", "a dog in the snow"], seeds = (11, 22))
    stock = _run(pipe, call, wrap = False)
    call = _call(prompts = ["a cat on a sofa", "a dog in the snow"], seeds = (11, 22))
    reused = _run(pipe, call, wrap = True)
    assert stock[0].shape[0] == 2
    assert sp.STATS["reused"] == 3 and sp.STATS["computed"] == 0, sp.STATS["decline_reasons"]
    _close(reused, stock)


def test_cfg_off_reuses_the_whole_batch():
    pipe = _pipe()
    stock = _run(pipe, _call(guidance_scale = 1.0, audio_guidance_scale = 1.0), wrap = False)
    reused = _run(pipe, _call(guidance_scale = 1.0, audio_guidance_scale = 1.0), wrap = True)
    assert sp.STATS["reused"] == 3 and sp.STATS["computed"] == 0, sp.STATS["decline_reasons"]
    _close(reused, stock)


def test_stg_off_captures_nothing():
    pipe = _pipe()
    _run(pipe, _call(stg_scale = 0.0, audio_stg_scale = 0.0), wrap = True)
    assert sp.STATS["renders"] == 1 and sp.STATS["captured"] == sp.STATS["reused"] == 0


def test_check_mode_records_drift_and_keeps_the_reused_result(monkeypatch):
    pipe = _pipe()
    reused = _run(pipe, _call(), wrap = True)
    sp.reset_stats()
    monkeypatch.setenv(sp.STG_PREFIX_CHECK_ENV, "1")
    checked = _run(pipe, _call(), wrap = True)
    _equal(checked, reused)
    assert sp.STATS["reused"] == sp.STATS["check_calls"] == 3 and len(sp.STATS["check"]) == 3
    assert sp.STATS["skipped_blocks"] == 0
    for key in ("video_rel_l2", "audio_rel_l2"):
        assert sp.STATS[f"check_max_{key}"] < 1e-5
    assert [r["step"] for r in sp.STATS["check"]] == [1, 2, 3]


# ---- Studio's render (dev branch): t2v and i2v (per-token timesteps) ---------------------------


def _render(
    pipe,
    image = None,
    **over,
):
    import torch

    from core.inference import video_ltx25

    kwargs = dict(
        prompt = "a cat on a sofa",
        negative_prompt = "blurry",
        width = 64,
        height = 64,
        num_frames = 9,
        num_inference_steps = 2,
        guidance_scale = 3.0,
        spatio_temporal_guidance_blocks = list(_STG),
        generator = torch.Generator().manual_seed(5),
        output_type = "latent",
        return_dict = False,
    )
    kwargs.update(over)
    with torch.no_grad():
        return video_ltx25._render(pipe, kwargs, dev = True, image = image)


@pytest.mark.parametrize("i2v", [False, True])
def test_studio_dev_render_engages(monkeypatch, i2v):
    image = None
    if i2v:
        from PIL import Image
        image = Image.new("RGB", (64, 64), (120, 30, 200))
    pipe = _pipe()
    monkeypatch.setenv(sp.STG_PREFIX_ENV, "0")
    stock = _render(pipe, image)
    assert sp.STATS["renders"] == 0
    monkeypatch.setenv(sp.STG_PREFIX_ENV, "1")
    reused = _render(pipe, image)
    assert sp.STATS["renders"] == 1 and sp.STATS["reused"] == 2, sp.STATS
    assert sp.STATS["computed"] == 0, sp.STATS["decline_reasons"]
    _close(reused, stock)


# ---- call-level guards: same step, same latents, else the stock prefix ----------------------------


class _Runner:
    def __init__(
        self,
        transformer,
        cfg = True,
        stg = True,
    ):
        self.transformer = transformer
        self._flags = (cfg, stg)

    @property
    def do_classifier_free_guidance(self):
        return self._flags[0]

    @property
    def do_spatio_temporal_guidance(self):
        return self._flags[1]

    def __call__(self, spatio_temporal_guidance_blocks = (2,)):
        raise AssertionError("not called")


def _main_kwargs(
    t,
    seed = 0,
    rows = 2,
):
    import torch

    g = torch.Generator().manual_seed(seed)
    frames, height, width, audio_frames, tokens = 2, 2, 2, 3, 5
    n = rows // 2
    latents = torch.randn(n, frames * height * width, 4, generator = g)
    audio = torch.randn(n, audio_frames, 4, generator = g)
    vc = t.rope.prepare_video_coords(n, frames, height, width, latents.device, fps = 24.0)
    ac = t.audio_rope.prepare_audio_coords(n, audio_frames, latents.device)
    tt = torch.tensor(0.6)
    mask = torch.ones(rows, tokens, dtype = torch.long)
    return (
        dict(
            hidden_states = torch.cat([latents] * 2),
            audio_hidden_states = torch.cat([audio] * 2),
            encoder_hidden_states = torch.randn(rows, tokens, 32, generator = g),
            audio_encoder_hidden_states = torch.randn(rows, tokens, 32, generator = g),
            timestep = tt.expand(rows),
            sigma = tt.expand(rows),
            encoder_attention_mask = mask,
            audio_encoder_attention_mask = mask,
            num_frames = frames,
            height = height,
            width = width,
            fps = 24.0,
            audio_num_frames = audio_frames,
            video_coords = vc.repeat((2,) + (1,) * (vc.ndim - 1)),
            audio_coords = ac.repeat((2,) + (1,) * (ac.ndim - 1)),
            isolate_modalities = False,
            spatio_temporal_guidance_blocks = None,
            perturbation_mask = None,
            use_cross_timestep = True,
            attention_kwargs = None,
            return_dict = False,
        ),
        latents,
        audio,
    )


def _stg_kwargs(main, latents, audio):
    out = dict(main)
    out.update(
        hidden_states = latents.clone(),
        audio_hidden_states = audio.clone(),
        encoder_hidden_states = main["encoder_hidden_states"].chunk(2)[1],
        audio_encoder_hidden_states = main["audio_encoder_hidden_states"].chunk(2)[1],
        encoder_attention_mask = main["encoder_attention_mask"].chunk(2)[1],
        audio_encoder_attention_mask = main["audio_encoder_attention_mask"].chunk(2)[1],
        timestep = main["timestep"].chunk(2)[0],
        sigma = main["timestep"].chunk(2)[0],
        video_coords = main["video_coords"].chunk(2)[0],
        audio_coords = main["audio_coords"].chunk(2)[0],
        spatio_temporal_guidance_blocks = list(_STG),
    )
    return out


def test_one_call_reuse_matches_the_stock_stg_call():
    import torch

    t = _transformer()
    main, lat, aud = _main_kwargs(t)
    with torch.no_grad():
        stock = t(**_stg_kwargs(main, lat, aud))
        with sp.stg_prefix_reuse(_Runner(t), {"spatio_temporal_guidance_blocks": _STG}):
            t(**main)
            reused = t(**_stg_kwargs(main, lat, aud))
    assert sp.STATS["reused"] == 1
    _close(reused, stock, tol = 1e-5)


def test_no_reuse_across_steps_or_latents():
    import torch

    t = _transformer()
    main, lat, aud = _main_kwargs(t)
    other, lat2, aud2 = _main_kwargs(t, seed = 1)
    with torch.no_grad():
        stock_other = t(**_stg_kwargs(main, lat2, aud))
        with sp.stg_prefix_reuse(_Runner(t), {"spatio_temporal_guidance_blocks": _STG}):
            # Different latents than the CFG call: stock prefix.
            t(**main)
            out = t(**_stg_kwargs(main, lat2, aud))
            _equal(out, stock_other)
            assert sp.STATS["computed"] == 1 and sp.STATS["reused"] == 0
            # A second STG call after one CFG call (the kept rows were consumed): stock prefix.
            t(**main)
            assert t(**_stg_kwargs(main, lat, aud)) is not None and sp.STATS["reused"] == 1
            t(**_stg_kwargs(main, lat, aud))
            assert sp.STATS["computed"] == 2 and sp.STATS["reused"] == 1
            # A modality call in between drops what the CFG call kept.
            t(**main)
            t(
                **dict(
                    _stg_kwargs(main, lat, aud),
                    isolate_modalities = True,
                    spatio_temporal_guidance_blocks = None,
                )
            )
            t(**_stg_kwargs(main, lat, aud))
            # The next step's CFG call (new latents) replaces the kept rows; the old step's STG inputs no longer match.
            t(**main)
            t(**other)
            t(**_stg_kwargs(main, lat, aud))
            assert sp.STATS["reused"] == 1 and sp.STATS["computed"] == 4
            # Different timestep (another step at the same latents): stock prefix.
            t(**main)
            moved = _stg_kwargs(main, lat, aud)
            moved["timestep"] = moved["sigma"] = torch.tensor(0.4).expand(1)
            t(**moved)
            assert sp.STATS["reused"] == 1 and sp.STATS["computed"] == 5
    reasons = sp.STATS["decline_reasons"]
    assert any("hidden_states differs" in r for r in reasons), reasons
    assert any("timestep differs" in r for r in reasons), reasons
    assert any("no CFG call" in r for r in reasons), reasons
    # The render ended: nothing kept, the class restored.
    assert not getattr(type(t), "_unsloth_stg_prefix_cls", False)


def test_decline_paths():
    t = _transformer()
    runner = _Runner(t)
    cases = []
    with sp.stg_prefix_reuse(runner, {"spatio_temporal_guidance_blocks": [0]}) as state:
        cases.append(state)
    with sp.stg_prefix_reuse(runner, {"spatio_temporal_guidance_blocks": [9]}) as state:
        cases.append(state)
    with sp.stg_prefix_reuse(runner, {"spatio_temporal_guidance_blocks": None}) as state:
        cases.append(state)
    t._diffusers_hook = types.SimpleNamespace(hooks = {"group_offloading": object()})
    with sp.stg_prefix_reuse(runner, {"spatio_temporal_guidance_blocks": _STG}) as state:
        cases.append(state)
    del t._diffusers_hook
    t.transformer_blocks[1]._diffusers_hook = types.SimpleNamespace(
        hooks = {"group_offloading_lazy_prefetch": object()}
    )
    with sp.stg_prefix_reuse(runner, {"spatio_temporal_guidance_blocks": _STG}) as state:
        cases.append(state)
    del t.transformer_blocks[1]._diffusers_hook
    with sp.stg_prefix_reuse(types.SimpleNamespace(transformer = object()), {}) as state:
        cases.append(state)
    assert cases == [None] * 6
    reasons = sp.STATS["decline_reasons"]
    assert sp.STATS["declined"] == 6 and sp.STATS["renders"] == 0
    assert "the first perturbed block is 0 (no prefix)" in reasons
    assert "the first perturbed block is past the last block" in reasons
    assert "no STG blocks" in reasons
    assert reasons["group offloading (streamed denoiser: block prefetch order)"] == 2
    assert any(r.startswith("denoiser is object") for r in reasons)


def test_per_block_compile_is_kept_and_reused():
    """Studio compiles each block (``block.compile()``); the views call those same compiled blocks."""
    import torch

    t = _transformer()
    for block in t.transformer_blocks:
        block.compile(backend = "eager", dynamic = False)
    main, lat, aud = _main_kwargs(t)
    with torch.no_grad():
        stock = t(**_stg_kwargs(main, lat, aud))
        with sp.stg_prefix_reuse(_Runner(t), {"spatio_temporal_guidance_blocks": _STG}):
            t(**main)
            reused = t(**_stg_kwargs(main, lat, aud))
    assert sp.STATS["reused"] == 1
    assert all(b._compiled_call_impl is not None for b in t.transformer_blocks)
    _close(reused, stock, tol = 1e-5)


# ---- Auto gate and the fused-or-separate switch point ----------------------------------------------


def test_mode_parsing(monkeypatch):
    for raw, mode in (
        ("0", False),
        ("off", False),
        ("1", True),
        ("on", True),
        ("", None),
        ("auto", None),
    ):
        monkeypatch.setenv(sp.STG_PREFIX_ENV, raw)
        assert sp.stg_prefix_mode() is mode, raw
    monkeypatch.delenv(sp.STG_PREFIX_ENV)
    assert sp.stg_prefix_mode() is None and sp.stg_prefix_enabled()


def test_auto_without_a_card_verdict_installs_nothing_and_is_exact_stock(monkeypatch):
    from core.inference import diffusion_batch_quality as q

    pipe = _pipe()
    cls = type(pipe.transformer)
    stock = _run(pipe, _call(), wrap = False)
    monkeypatch.delenv(sp.STG_PREFIX_ENV)
    monkeypatch.setattr(q, "pipe_device_class", lambda p: None)
    with sp.stg_prefix_reuse(pipe, _call()) as state:
        assert state is None and type(pipe.transformer) is cls
    monkeypatch.setattr(q, "pipe_device_class", lambda p: "NVIDIA Test Card")
    monkeypatch.setattr(q, "_read", lambda: {})
    _equal(_run(pipe, _call(), wrap = True), stock)
    failing = dict(verdict = "FAIL", n = 48, upper = 0.5)
    monkeypatch.setitem(q.SHIPPED, (sp.QUALITY_FAMILY, "NVIDIA Test Card", "any"), failing)
    _equal(_run(pipe, _call(), wrap = True), stock)
    reasons = sp.STATS["decline_reasons"]
    assert sp.STATS["renders"] == sp.STATS["reused"] == 0, sp.STATS
    assert reasons == {
        "Auto: no CUDA or MPS card to key a verdict on": 1,
        "Auto: no quality verdict for NVIDIA Test Card": 1,
        "Auto: the quality verdict for NVIDIA Test Card does not pass": 1,
    }, reasons


def test_auto_with_a_passing_card_verdict_engages(monkeypatch):
    from core.inference import diffusion_batch_quality as q

    pipe = _pipe()
    stock = _run(pipe, _call(), wrap = False)
    monkeypatch.delenv(sp.STG_PREFIX_ENV)
    monkeypatch.setattr(q, "pipe_device_class", lambda p: "NVIDIA Test Card")
    monkeypatch.setattr(q, "_read", lambda: {})
    verdict = dict(verdict = "PASS", n = 48, upper = 0.004)
    monkeypatch.setitem(q.SHIPPED, (sp.QUALITY_FAMILY, "NVIDIA Test Card", "any"), verdict)
    reused = _run(pipe, _call(), wrap = True)
    assert sp.STATS["renders"] == 1 and sp.STATS["reused"] == 3, sp.STATS
    _close(reused, stock)


@pytest.mark.parametrize("fused", [False, True])
def test_dev_guidance_runs_the_lever_only_when_fused_does_not_engage(fused):
    import torch

    from core.inference import video_ltx25_fused_guidance as fg

    pipe = _pipe()
    cls = type(pipe.transformer)
    call = _call()
    fg.reset_stats()
    with torch.no_grad():
        with fg.dev_guidance(
            pipe, call, decision = {"on": fused, "key": None}, separate = (sp.stg_prefix_reuse,)
        ) as kind:
            pipe(**call)
    assert kind == ("fused" if fused else "separate")
    assert type(pipe.transformer) is cls
    if fused:
        assert fg.FUSED_STATS["fused_calls"] == 3, fg.FUSED_STATS
        assert sp.STATS["renders"] == sp.STATS["captured"] == sp.STATS["reused"] == 0, sp.STATS
    else:
        assert fg.FUSED_STATS["fused_calls"] == 0
        assert sp.STATS["renders"] == 1 and sp.STATS["reused"] == 3, sp.STATS


def test_shipped_verdict_covers_only_the_gated_card(monkeypatch):
    from core.inference import diffusion_batch_quality as q

    monkeypatch.setattr(q, "_read", lambda: {})
    assert q.passes(q.lookup(sp.QUALITY_FAMILY, "NVIDIA A100-SXM4-80GB", sp.QUALITY_PATH))
    # A100-40 group-offloads this load (the lever declines there) and L4 was not gated.
    for card in (
        "NVIDIA A100-SXM4-40GB",
        "NVIDIA L4",
        "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    ):
        assert q.lookup(sp.QUALITY_FAMILY, card, sp.QUALITY_PATH) is None, card
    # The fused-guidance verdicts never stand in for this lever's.
    assert q.lookup("ltx-2.5-dev-fused-guidance", "NVIDIA L4", "any") is None
    monkeypatch.delenv(sp.STG_PREFIX_ENV)
    monkeypatch.setattr(q, "pipe_device_class", lambda p: "NVIDIA A100-SXM4-80GB")
    assert sp.auto_decline(object()) is None
    monkeypatch.setattr(q, "pipe_device_class", lambda p: "NVIDIA A100-SXM4-40GB")
    assert sp.auto_decline(object()) == "Auto: no quality verdict for NVIDIA A100-SXM4-40GB"


# ---- speed mode off ----


def _speed_render(pipe, speed_mode):
    import torch

    from core.inference import video_ltx25

    kwargs = dict(
        prompt = "a cat on a sofa",
        negative_prompt = "blurry",
        width = 64,
        height = 64,
        num_frames = 9,
        num_inference_steps = 2,
        guidance_scale = 3.0,
        spatio_temporal_guidance_blocks = list(_STG),
        generator = torch.Generator().manual_seed(5),
        output_type = "latent",
        return_dict = False,
    )
    with torch.no_grad():
        return video_ltx25.render(pipe, kwargs, dev = True, speed_mode = speed_mode)


@pytest.mark.parametrize("auto", [False, True])
def test_speed_off_installs_nothing_and_is_exact_stock(monkeypatch, auto):
    """Speed "off" (bit-exact) declines the reuse under Auto with a passing card verdict and when forced on."""
    from core.inference import diffusion_batch_quality as q

    pipe = _pipe()
    cls = type(pipe.transformer)
    if auto:
        monkeypatch.delenv(sp.STG_PREFIX_ENV)
        monkeypatch.setattr(q, "pipe_device_class", lambda p: "NVIDIA Test Card")
        monkeypatch.setattr(q, "_read", lambda: {})
        verdict = dict(verdict = "PASS", n = 48, upper = 0.004)
        monkeypatch.setitem(q.SHIPPED, (sp.QUALITY_FAMILY, "NVIDIA Test Card", "any"), verdict)
    monkeypatch.setenv(sp.STG_PREFIX_ENV, "0")
    stock = _speed_render(pipe, "off")
    if auto:
        monkeypatch.delenv(sp.STG_PREFIX_ENV)
    else:
        monkeypatch.setenv(sp.STG_PREFIX_ENV, "1")
    sp.reset_stats()
    with sp.stg_prefix_reuse(pipe, _call(), speed_mode = "off") as state:
        assert state is None and type(pipe.transformer) is cls
    _equal(_speed_render(pipe, "off"), stock)
    assert sp.STATS["renders"] == sp.STATS["reused"] == sp.STATS["captured"] == 0, sp.STATS
    assert sp.STATS["decline_reasons"] == {"speed_mode=off keeps the output bit-identical": 2}
    # Any other speed mode keeps today's behaviour: the same render reuses the prefix.
    reused = _speed_render(pipe, "default")
    assert sp.STATS["renders"] == 1 and sp.STATS["reused"] == 2, sp.STATS
    _close(reused, stock)


def test_studio_generate_passes_the_load_speed_mode_to_the_render():
    import inspect

    from core.inference import video as vm

    src = inspect.getsource(vm.VideoBackend.generate)
    call = src[src.index("return ltx25_render(") :]
    call = call[: call.index("\n                        )\n")]
    assert "speed_mode = state.speed_mode" in call, call
