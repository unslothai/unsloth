# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Cooperative Stop across non-modular video conditioning, pre-Step-0 denoise entry,
HunyuanVideo-1.5 tiled VAE decode, and post-video-decode audio_vae / vocoder passes."""

from __future__ import annotations

import pickle
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

# First: it hides an unusable xFormers before diffusers looks for it.
import core.inference.video as video_module  # noqa: E402
from core.inference import diffusion_prompt_cache, video_stream_residency  # noqa: E402
from core.inference import video_vae_seamfree_tiles as seamfree_mod  # noqa: E402
from core.inference.video_families import (  # noqa: E402
    VIDEO_CANCELLED_MSG,
    detect_video_family,
)

VIDEO_STOP_SCOPE_ENV = "UNSLOTH_VIDEO_STOP"

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_video_batch as wan  # noqa: E402
import test_video_batch_first_frame as wan_i2v  # noqa: E402
import test_video_batch_ltx25 as ltx  # noqa: E402
import test_video_stop_before_decode as stop_decode  # noqa: E402

diffusers = pytest.importorskip("diffusers")

saved = ltx.saved


def _set_scope_switch(monkeypatch, enabled: bool) -> None:
    if enabled:
        monkeypatch.delenv(VIDEO_STOP_SCOPE_ENV, raising = False)
    else:
        monkeypatch.setenv(VIDEO_STOP_SCOPE_ENV, "0")


class _HV15ChatTokenizer:
    """Minimal chat-template tokenizer for HunyuanVideo15Pipeline._get_mllm_prompt_embeds."""

    def apply_chat_template(
        self,
        messages,
        *,
        max_length = 12,
        **_kwargs,
    ):
        batch = len(messages)
        ids = torch.zeros(batch, max_length, dtype = torch.long)
        mask = torch.zeros(batch, max_length, dtype = torch.long)
        for row, msg in enumerate(messages):
            if isinstance(msg, (list, tuple)) and msg and isinstance(msg[-1], dict):
                content = msg[-1].get("content", "")
            elif isinstance(msg, dict):
                content = msg.get("content", "")
            else:
                content = msg
            if isinstance(content, (list, tuple)) and content and isinstance(content[0], dict):
                text = str(content[0].get("text", ""))
            else:
                text = str(content)
            toks = [sum(map(ord, w)) % 90 + 5 for w in text.split()][: max_length - 1] + [1]
            ids[row, : len(toks)] = torch.tensor(toks, dtype = torch.long)
            mask[row, : len(toks)] = 1
        return types.SimpleNamespace(input_ids = ids, attention_mask = mask)


class _HV15GlyphTokenizer:
    """Minimal glyph tokenizer for HunyuanVideo15Pipeline._get_byt5_prompt_embeds."""

    def __call__(
        self,
        text,
        *,
        max_length = 8,
        **_kwargs,
    ):
        texts = [text] if isinstance(text, str) else list(text)
        ids = torch.zeros(len(texts), max_length, dtype = torch.long)
        mask = torch.zeros(len(texts), max_length, dtype = torch.long)
        for row, item in enumerate(texts):
            toks = [ord(ch) % 90 + 5 for ch in str(item)][: max_length - 1] + [1]
            ids[row, : len(toks)] = torch.tensor(toks, dtype = torch.long)
            mask[row, : len(toks)] = 1
        return types.SimpleNamespace(
            input_ids = ids,
            attention_mask = mask,
            to = lambda _device: types.SimpleNamespace(input_ids = ids, attention_mask = mask),
        )


class _TinyMLLMTextEncoder(torch.nn.Module):
    """Tiny 4-layer encoder returning hidden_states tuple like Qwen2_5_VLTextModel."""

    def __init__(
        self,
        vocab_size: int = 128,
        dim: int = 32,
    ) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, dim)
        self.layers = torch.nn.ModuleList([torch.nn.Linear(dim, dim) for _ in range(4)])

    @property
    def dtype(self):
        return self.embed.weight.dtype

    @property
    def device(self):
        return self.embed.weight.device

    def forward(
        self,
        input_ids,
        attention_mask = None,
        output_hidden_states = True,
    ):
        h = self.embed(input_ids)
        states = [h]
        for layer in self.layers:
            h = torch.tanh(layer(h))
            states.append(h)
        return types.SimpleNamespace(hidden_states = tuple(states))


def _tiny_hv15_backend(monkeypatch, *, seamfree: bool = False):
    hv_pipe_cls = getattr(diffusers, "HunyuanVideo15Pipeline", None)
    hv_dit_cls = getattr(diffusers, "HunyuanVideo15Transformer3DModel", None)
    hv_vae_cls = getattr(diffusers, "AutoencoderKLHunyuanVideo15", None)
    guider_cls = getattr(diffusers, "ClassifierFreeGuidance", None)
    sched_cls = getattr(diffusers, "FlowMatchEulerDiscreteScheduler", None)
    if not all((hv_pipe_cls, hv_dit_cls, hv_vae_cls, guider_cls, sched_cls)):
        pytest.skip("HunyuanVideo15Pipeline classes unavailable in this diffusers build")
    from transformers import T5Config, T5EncoderModel

    from core.inference import diffusion_attention

    monkeypatch.setattr(diffusion_attention, "_SDPA_PROBE_CACHE", {})
    monkeypatch.setattr(video_module, "validate_video_request_shape", lambda *a, **k: None)

    torch.manual_seed(0)
    text_encoder = _TinyMLLMTextEncoder(vocab_size = 128, dim = 32).eval()
    torch.manual_seed(1)
    text_encoder_2 = T5EncoderModel(
        T5Config(
            vocab_size = 128,
            d_model = 16,
            d_kv = 8,
            d_ff = 32,
            num_layers = 2,
            num_heads = 2,
            relative_attention_num_buckets = 8,
        )
    ).eval()
    torch.manual_seed(2)
    vae = hv_vae_cls(
        in_channels = 3,
        out_channels = 3,
        latent_channels = 4,
        block_out_channels = (8, 8, 8, 8, 8),
        layers_per_block = 1,
        spatial_compression_ratio = 16,
        temporal_compression_ratio = 4,
    ).eval()
    # 256 px (16-latent) tiles with 0.25 overlap tile a 384x384 (24x24-latent) clip into multiple spatial tiles
    # under both stock AutoencoderKLHunyuanVideo15.tiled_decode and video_vae_seamfree_tiles (low_memory=True).
    vae.enable_tiling(
        tile_sample_min_height = 256,
        tile_sample_min_width = 256,
        tile_overlap_factor = 0.25,
    )
    if seamfree:
        assert seamfree_mod.install(vae, low_memory = True)
    torch.manual_seed(3)
    transformer = hv_dit_cls(
        in_channels = 9,
        out_channels = 4,
        num_attention_heads = 2,
        attention_head_dim = 16,
        num_layers = 1,
        num_refiner_layers = 1,
        mlp_ratio = 2.0,
        patch_size = 1,
        patch_size_t = 1,
        text_embed_dim = 32,
        text_embed_2_dim = 16,
        image_embed_dim = 16,
        rope_axes_dim = (4, 6, 6),
        target_size = 256,
    ).eval()
    pipe = hv_pipe_cls(
        text_encoder = text_encoder,
        tokenizer = _HV15ChatTokenizer(),
        transformer = transformer,
        vae = vae,
        scheduler = sched_cls(),
        text_encoder_2 = text_encoder_2,
        tokenizer_2 = _HV15GlyphTokenizer(),
        guider = guider_cls(guidance_scale = 6.0),
    )
    pipe.prompt_template_encode_start_idx = 2
    pipe.tokenizer_max_length = 8
    pipe.tokenizer_2_max_length = 8
    pipe.vision_num_semantic_tokens = 4

    backend = video_module.VideoBackend()
    backend._state = video_module._VideoLoadState(
        pipe = pipe,
        family = detect_video_family("hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v"),
        repo_id = "tiny/hv15",
        base_repo = "tiny/hv15",
        device = "cpu",
        dtype = "float32",
        kind = "pipeline",
    )
    backend._encode_mp4 = lambda frames, fps, audio, p, **kw: pickle.dumps(frames)
    return backend


# ---- 1. Wan T2V conditioning & pre-Step-0 Stop -----------------------------------------------------


@pytest.mark.parametrize("enabled", [True, False])
def test_wan_stop_during_positive_prompt_skips_negative_prompt_begin_denoise_and_step0(
    monkeypatch, saved, enabled
):
    import numpy as np

    wan._wan_classes()
    with pytest.MonkeyPatch.context() as mp:
        ref_backend = wan._backend(mp)
        wan._solo(ref_backend, "a red fox", 11, "ref")
    reference = np.asarray(saved.pop("ref")[0]).copy()

    _set_scope_switch(monkeypatch, enabled)
    backend = wan._backend(monkeypatch)
    pipe = backend._state.pipe
    diffusion_prompt_cache.install(pipe, identity = {"family": "wan2.2-ti2v-5b", "repo": "tiny/wan"})

    begin_denoise_calls: list[int] = []
    real_begin = video_stream_residency.begin_denoise
    monkeypatch.setattr(
        video_stream_residency,
        "begin_denoise",
        lambda p, **kw: (begin_denoise_calls.append(1), real_begin(p, **kw))[1],
    )

    te_calls: list[int] = []
    dit_calls: list[int] = []
    decode_counts = stop_decode._count_decodes(monkeypatch, pipe, ("vae",))
    accepted: list[bool] = []
    account = video_module.current_account_id()

    def _on_te(_mod, _inp, _out):
        te_calls.append(1)
        if len(te_calls) == 1:
            accepted.append(
                backend.cancel_generate(expected_video_id = "stopped", expected_account = account)
            )

    te_pre_before = tuple(pipe.text_encoder._forward_pre_hooks)
    dit_pre_before = tuple(pipe.transformer._forward_pre_hooks)
    h_te = pipe.text_encoder.register_forward_hook(_on_te)
    h_dit = pipe.transformer.register_forward_pre_hook(lambda *_: dit_calls.append(1))
    try:
        wan._solo(backend, "a red fox", 11, "stopped")
    finally:
        h_te.remove()
        h_dit.remove()

    assert accepted == [True]
    assert "stopped" not in saved
    assert backend._gen.get("error") == VIDEO_CANCELLED_MSG
    assert len(te_calls) == (1 if enabled else 2)
    assert len(begin_denoise_calls) == (0 if enabled else 1)
    assert len(dit_calls) == (0 if enabled else 2)
    assert decode_counts["vae"] == 0
    assert "progress_bar" not in vars(pipe)
    assert "_unsloth_decode_layers" not in vars(pipe)
    assert tuple(pipe.text_encoder._forward_pre_hooks) == te_pre_before
    assert tuple(pipe.transformer._forward_pre_hooks) == dit_pre_before

    # Cancelled prompt encode must not poison the prompt cache; next render matches reference bitwise.
    te_calls.clear()
    wan._solo(backend, "a red fox", 11, "next")
    assert "next" in saved
    assert np.array_equal(np.asarray(saved["next"][0]), reference)


# ---- 2. Wan I2V multi-module conditioning Stop -----------------------------------------------------


@pytest.mark.parametrize("stop_in", ["negative_te", "vae_encoder"])
@pytest.mark.parametrize("enabled", [True, False])
def test_wan_i2v_stop_skips_remaining_conditioning_and_step0(monkeypatch, saved, stop_in, enabled):
    import numpy as np

    wan._wan_classes()
    with pytest.MonkeyPatch.context() as mp:
        ref_backend = wan_i2v._backend(mp)
        wan_i2v._solo(ref_backend, "ocean waves", 19, "ref", wan_i2v.RED)
    reference = np.asarray(saved.pop("ref")[0]).copy()

    _set_scope_switch(monkeypatch, enabled)
    backend = wan_i2v._backend(monkeypatch)
    pipe = backend._state.pipe
    account = video_module.current_account_id()

    te_calls: list[int] = []
    enc_calls: list[int] = []
    dit_calls: list[int] = []
    accepted: list[bool] = []

    def _after_te(_mod, _inp, _out):
        te_calls.append(1)
        if stop_in == "negative_te" and len(te_calls) == 2:
            accepted.append(
                backend.cancel_generate(expected_video_id = "stopped", expected_account = account)
            )

    def _after_enc(_mod, _inp, _out):
        enc_calls.append(1)
        if stop_in == "vae_encoder" and len(enc_calls) == 1:
            accepted.append(
                backend.cancel_generate(expected_video_id = "stopped", expected_account = account)
            )

    h1 = pipe.text_encoder.register_forward_hook(_after_te)
    h2 = pipe.vae.encoder.register_forward_hook(_after_enc)
    h3 = pipe.transformer.register_forward_pre_hook(lambda *_: dit_calls.append(1))
    try:
        wan_i2v._solo(backend, "ocean waves", 19, "stopped", wan_i2v.RED)
    finally:
        h1.remove()
        h2.remove()
        h3.remove()

    assert accepted == [True]
    assert "stopped" not in saved
    assert backend._gen.get("error") == VIDEO_CANCELLED_MSG
    if stop_in == "negative_te":
        assert len(enc_calls) == (0 if enabled else 1)
    else:
        assert len(enc_calls) == 1
    assert len(dit_calls) == (0 if enabled else 2)

    wan_i2v._solo(backend, "ocean waves", 19, "next", wan_i2v.RED)
    assert np.array_equal(np.asarray(saved["next"][0]), reference)


# ---- 3. Shared batch AllCancelled preservation -----------------------------------------------------


def test_wan_shared_batch_conditioning_stop_preserves_surviving_rider_and_aborts_when_all_stop(
    monkeypatch, saved
):
    import numpy as np

    wan._wan_classes()
    with pytest.MonkeyPatch.context() as mp:
        ref_backend = wan._backend(mp)
        wan._solo(ref_backend, "rider prompt", 29, "ref_ride")
    ref_ride = np.asarray(saved.pop("ref_ride")[0]).copy()

    # Case A: leader cancels during first TE call; rider remains live -> rider clip still renders identically.
    backend = wan._backend(monkeypatch)
    pipe = backend._state.pipe
    account = video_module.current_account_id()
    te_seen = {"n": 0}
    accepted_one: list[bool] = []

    def _stop_leader_only(_mod, _inp, _out):
        te_seen["n"] += 1
        if te_seen["n"] == 1:
            accepted_one.append(
                backend.cancel_generate(expected_video_id = "lead", expected_account = account)
            )

    h = pipe.text_encoder.register_forward_hook(_stop_leader_only)
    try:
        wan._batch(backend, [("leader prompt", 23, "lead"), ("rider prompt", 29, "ride")])
    finally:
        h.remove()
    assert accepted_one == [True]
    assert set(saved) == {"ride"}
    assert np.array_equal(np.asarray(saved.pop("ride")[0]), ref_ride)

    # Case B: both leader and rider cancel during first TE call -> batch aborts before remaining TE calls and Step 0.
    dit_calls: list[int] = []
    te_all = {"n": 0}
    accepted_all: list[bool] = []

    def _stop_all(_mod, _inp, _out):
        te_all["n"] += 1
        if te_all["n"] == 1:
            for vid in ("lead2", "ride2"):
                accepted_all.append(
                    backend.cancel_generate(expected_video_id = vid, expected_account = account)
                )

    h_te = pipe.text_encoder.register_forward_hook(_stop_all)
    h_dit = pipe.transformer.register_forward_pre_hook(lambda *_: dit_calls.append(1))
    try:
        wan._batch(backend, [("leader two", 31, "lead2"), ("rider two", 37, "ride2")])
    finally:
        h_te.remove()
        h_dit.remove()
    assert accepted_all == [True, True]
    assert saved == {}
    assert te_all["n"] == 1
    assert dit_calls == []


# ---- 4. HunyuanVideo-1.5 dual-TE conditioning & tiled 3D VAE decode Stop --------------------------


@pytest.mark.parametrize("seamfree", [False, True], ids = ["stock_tiles", "seamfree_lowmem_tiles"])
@pytest.mark.parametrize("enabled", [True, False])
def test_hv15_stop_during_dual_te_conditioning_and_tiled_vae_decode(
    monkeypatch, saved, seamfree, enabled
):
    import numpy as np

    shape = dict(width = 384, height = 384, num_frames = 5, steps = 2, guidance = 6.0, fps = 24)
    prompt = 'a neon sign reading "HI"'

    with pytest.MonkeyPatch.context() as mp:
        ref_backend = _tiny_hv15_backend(mp, seamfree = seamfree)
        ref_backend.begin_generate(prompt = prompt, seed = 5, video_id = "ref", **shape)
        wan._wait_idle(ref_backend)
    reference = np.asarray(saved.pop("ref")[0]).copy()

    _set_scope_switch(monkeypatch, enabled)
    backend = _tiny_hv15_backend(monkeypatch, seamfree = seamfree)
    pipe = backend._state.pipe
    account = video_module.current_account_id()

    # Part A: Stop after first Qwen text_encoder call -> skips ByT5, negative Qwen, and Step 0 DiT forwards.
    mllm_calls: list[int] = []
    byt5_calls: list[int] = []
    dit_calls: list[int] = []
    accepted_cond: list[bool] = []

    def _stop_in_mllm(_mod, _inp, _out):
        mllm_calls.append(1)
        if len(mllm_calls) == 1:
            accepted_cond.append(
                backend.cancel_generate(expected_video_id = "stop_cond", expected_account = account)
            )

    h_mllm = pipe.text_encoder.register_forward_hook(_stop_in_mllm)
    h_byt5 = pipe.text_encoder_2.register_forward_pre_hook(lambda *_: byt5_calls.append(1))
    h_dit = pipe.transformer.register_forward_pre_hook(lambda *_: dit_calls.append(1))
    try:
        backend.begin_generate(prompt = prompt, seed = 5, video_id = "stop_cond", **shape)
        wan._wait_idle(backend)
    finally:
        h_mllm.remove()
        h_byt5.remove()
        h_dit.remove()

    assert accepted_cond == [True]
    assert "stop_cond" not in saved
    assert backend._gen.get("error") == VIDEO_CANCELLED_MSG
    assert len(mllm_calls) == (1 if enabled else 2)
    assert len(byt5_calls) == (0 if enabled else 1)
    assert len(dit_calls) == (0 if enabled else 2)

    # Part B: Stop after the first tile, then after the first block of the first tile.
    decoder = pipe.vae.decoder
    blocks = [resnet for up in decoder.up_blocks for resnet in up.resnets]
    hooks_before = [tuple(m._forward_pre_hooks) for m in (decoder, *blocks)]
    for stop_in, tiles, ran in ((decoder, 1, len(blocks)), (blocks[0], 0, 1)):
        calls = {"tile": 0, "block": 0}
        accepted_dec: list[bool] = []

        def _count(key):
            def after(module, _inp, _out):
                calls[key] += 1
                if module is stop_in and not accepted_dec:
                    accepted_dec.append(
                        backend.cancel_generate(
                            expected_video_id = "stop_dec", expected_account = account
                        )
                    )

            return after

        handles = [decoder.register_forward_hook(_count("tile"))]
        handles += [block.register_forward_hook(_count("block")) for block in blocks]
        try:
            backend.begin_generate(prompt = prompt, seed = 5, video_id = "stop_dec", **shape)
            wan._wait_idle(backend)
        finally:
            for handle in handles:
                handle.remove()

        assert accepted_dec == [True]
        assert "stop_dec" not in saved
        assert backend._gen.get("error") == VIDEO_CANCELLED_MSG
        expected = (tiles, ran) if enabled else (4, 4 * len(blocks))
        assert (calls["tile"], calls["block"]) == expected
        assert pipe.vae.use_tiling is True
        assert [tuple(m._forward_pre_hooks) for m in (decoder, *blocks)] == hooks_before
    if seamfree:
        assert pipe.vae.__dict__.get(seamfree_mod.STATS_ATTR, {}).get("oom_fallback", 0) == 0

    # Recovery render matches baseline bitwise.
    backend.begin_generate(prompt = prompt, seed = 5, video_id = "next", **shape)
    wan._wait_idle(backend)
    assert np.array_equal(np.asarray(saved["next"][0]), reference)


# ---- 5. LTX post-video-decode audio_vae / vocoder Stop --------------------------------------------


@pytest.mark.parametrize("two_stage", [False, True], ids = ["one_stage", "two_stage"])
@pytest.mark.parametrize("enabled", [True, False])
def test_ltx_stop_during_video_vae_decode_skips_audio_vae_and_vocoder(
    monkeypatch, saved, two_stage, enabled
):
    import numpy as np

    ltx._ltx2_modules()
    from core.inference import video_ltx25

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(video_ltx25.TWO_STAGE_ENV, "1" if two_stage else "0")
        ref_backend = ltx._backend(mp, [])
        ltx._solo(ref_backend, "rain on leaves", 3, "ref")
    ref_clip = ltx._clip(saved, "ref")

    _set_scope_switch(monkeypatch, enabled)
    monkeypatch.setenv(video_ltx25.TWO_STAGE_ENV, "1" if two_stage else "0")
    backend = ltx._backend(monkeypatch, [])
    pipe = backend._state.pipe
    account = video_module.current_account_id()

    counts = stop_decode._count_decodes(monkeypatch, pipe, ("vae",))
    audio_calls: list[int] = []
    vocoder_calls: list[int] = []
    accepted: list[bool] = []
    vocoder_pre_before = tuple(pipe.vocoder._forward_pre_hooks)

    def _stop_after_video_vae(_mod, _inp, _out):
        if not accepted:
            accepted.append(
                backend.cancel_generate(expected_video_id = "stopped", expected_account = account)
            )

    h_vae = pipe.vae.decoder.register_forward_hook(_stop_after_video_vae)
    h_audio = pipe.audio_vae.decoder.register_forward_hook(lambda *_: audio_calls.append(1))
    h_voc = pipe.vocoder.register_forward_hook(lambda *_: vocoder_calls.append(1))
    try:
        ltx._solo(backend, "rain on leaves", 3, "stopped")
    finally:
        h_vae.remove()
        h_audio.remove()
        h_voc.remove()

    assert accepted == [True]
    assert "stopped" not in saved
    assert backend._gen.get("error") == VIDEO_CANCELLED_MSG
    assert counts["vae"] == 1
    assert len(audio_calls) == (0 if enabled else 1)
    assert len(vocoder_calls) == (0 if enabled else 1)
    assert "decode" not in vars(pipe.vae)
    assert "decode" not in vars(pipe.audio_vae)
    assert "_unsloth_decode_layers" not in vars(pipe.audio_vae)
    assert tuple(pipe.vocoder._forward_pre_hooks) == vocoder_pre_before

    # Next render produces identical video and audio.
    ltx._solo(backend, "rain on leaves", 3, "next")
    for expected, actual in zip(ref_clip, ltx._clip(saved, "next")):
        assert expected is not None
        np.testing.assert_array_equal(expected, actual)


# ---- 6. pacing -------------------------------------------------------------------------------------


def test_after_a_long_call_each_call_waits_for_the_one_before_it():
    from core.inference.stop_pacing import stop_before_calls
    class Event:
        def __init__(self):
            self.polls = 2

        def query(self):
            self.polls -= 1
            return self.polls < 0

    for long_call_s, unfinished in ((None, 1), (0.0, 0)):
        module, events = torch.nn.Identity(), []

        def record():
            events.append(Event())
            return events[-1]

        with stop_before_calls([module], lambda: None, record, long_call_s):
            for _ in range(3):
                module(torch.zeros(1))
        assert sum(event.polls >= 0 for event in events) == unfinished


def test_a_stop_inside_a_fused_vae_block_does_not_fall_back_to_the_stock_block():
    from core.inference.diffusion_vae_fused import _guard
    from core.inference.stop_pacing import StopRequested

    def fast(_x):
        raise StopRequested("stopped")

    block = torch.nn.Identity()
    _guard(block, fast, lambda _x: pytest.fail("ran the stock block"), "block", None)
    with pytest.raises(StopRequested):
        block(torch.zeros(1))
    assert not getattr(block, "_unsloth_vae_fused_failed", False)
