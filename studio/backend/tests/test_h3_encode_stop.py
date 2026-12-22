# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 Stop during a reference / keyframe VAE encode: checked before every encoder tile call, with the
encode output and the condition latent cache key unchanged."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from core.inference import video as video_mod  # noqa: E402
from core.inference import video_minimax_h3_ref_cache as ref_cache  # noqa: E402
from core.inference import video_minimax_h3_ref_encode as ref_encode  # noqa: E402
from core.inference import video_minimax_h3_vae as h3_vae  # noqa: E402


@pytest.fixture(autouse = True)
def _few_threads():
    threads = torch.get_num_threads()
    torch.set_num_threads(min(2, threads))
    yield
    torch.set_num_threads(threads)


def _vae():
    cls = getattr(diffusers, "AutoencoderKLMiniMaxH3", None)
    if cls is None:
        pytest.skip("diffusers without AutoencoderKLMiniMaxH3")
    torch.manual_seed(0)
    vae = cls(
        block_out_channels = (16, 32),
        layers_per_block = 1,
        spatial_downsample_factors = (2, 2),
        temporal_downsample_factors = (2, 1),
        norm_num_groups = 8,
        latent_channels = 8,
        decoder_num_layers = 1,
        decoder_num_attention_heads = 2,
        decoder_attention_head_dim = 16,
        decoder_num_register_tokens = 2,
        decoder_ffn_mult = 2,
        clip_length = 9,
        token_drop = 1,
    ).eval()
    vae.tile_sample_min_height = vae.tile_sample_min_width = 16
    vae.tile_sample_min_overlap_height = vae.tile_sample_min_overlap_width = 4
    return vae


class _Stopped(Exception):
    pass


class _Pipe:
    def __init__(self, vae):
        self.vae = vae


@pytest.mark.parametrize("fused", [False, True])
def test_stop_lands_before_the_next_encoder_tile(fused):
    vae = _vae()
    if fused:
        assert h3_vae._install_encoder(vae, fp16 = False)
    pipe = _Pipe(vae)
    # two temporal chunks x 2 x 2 spatial tiles = 8 encoder calls
    x = torch.randn(1, 3, 18, 24, 24)
    with torch.inference_mode():
        reference = vae.encode(x, return_dict = False)[0].mean
    calls = []
    vae.encoder.register_forward_pre_hook(lambda *_: calls.append(1))
    with torch.inference_mode():
        vae.encode(x, return_dict = False)
    total = len(calls)
    assert total >= 4

    fingerprint = ref_cache._vae_fingerprint(vae)
    calls.clear()

    def check_cancel():
        assert ref_cache._vae_fingerprint(vae) == fingerprint
        if len(calls) >= 2:
            raise _Stopped()

    with pytest.raises(_Stopped):
        with torch.inference_mode(), video_mod._h3_encode_stop(pipe, check_cancel):
            vae.encode(x, return_dict = False)
    # hooks run in registration order: the counter saw the stopped call, whose forward never ran
    assert len(calls) == 2

    calls.clear()
    with torch.inference_mode():
        out = vae.encode(x, return_dict = False)[0].mean
    assert len(calls) == total
    assert torch.equal(out, reference)
    assert ref_cache._vae_fingerprint(vae) == fingerprint
    # the Stop is not taken for a failure of the fused encoder
    assert not getattr(vae.encoder, "_unsloth_fast_failed", False)


def test_a_stopped_reference_encode_leaves_no_cache_entry(monkeypatch):
    monkeypatch.delenv(ref_cache.H3_REF_LATENT_CACHE_ENV, raising = False)
    vae = _vae()
    vae.register_to_config(latents_mean = [0.0] * 8, latents_std = [1.0] * 8)

    def stock(*_args):
        raise AssertionError("the posterior mean never calls the stock encode")

    encode = ref_encode._make_shim(stock)
    pixels = torch.randint(0, 256, (1, 3, 18, 24, 24), dtype = torch.uint8)
    args = (vae, pixels, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    calls = []
    vae.encoder.register_forward_pre_hook(lambda *_: calls.append(1))

    def check_cancel():
        if len(calls) >= 3:
            raise _Stopped()

    ref_cache.clear()
    try:
        with torch.inference_mode():
            with pytest.raises(_Stopped), video_mod._h3_encode_stop(_Pipe(vae), check_cancel):
                encode(*args)
            assert ref_cache.stats()["entries"] == 0
            calls.clear()
            first = encode(*args)
            total = len(calls)
            again = encode(*args)
        assert total > 3 and len(calls) == total  # a full encode, then a hit under the same key
        assert torch.equal(first, again)
    finally:
        ref_cache.clear()


def test_calls_do_not_queue_up_ahead_of_the_device(monkeypatch):
    """Call n waits for call n - 2, never for call n - 1, and a Stop during that wait is seen."""
    events, stopped = [], []

    class Event:
        def __init__(self):
            self.polls = 0
            events.append(self)

        def query(self):
            self.polls += 1
            if stopped:
                return False
            return self.polls >= 3

    monkeypatch.setattr(video_mod, "_record_device_event", Event)
    pipe = _Pipe(type("V", (), {"encoder": torch.nn.Identity()})())
    x = torch.zeros(1)

    def check_cancel():
        if stopped and events[-1].polls >= 2:
            raise _Stopped()

    with video_mod._h3_encode_stop(pipe, check_cancel):
        pipe.vae.encoder(x)
        pipe.vae.encoder(x)
        assert [e.polls for e in events] == [3, 0]
        stopped.append(1)
        with pytest.raises(_Stopped):
            pipe.vae.encoder(x)
        assert len(events) == 2
    assert not pipe.vae.encoder._forward_pre_hooks


def test_no_vae_or_hookless_encoder_is_a_no_op():
    seen = []
    with video_mod._h3_encode_stop(object(), lambda: seen.append(1)):
        pass
    pipe = _Pipe(type("V", (), {"encoder": object()})())
    with video_mod._h3_encode_stop(pipe, lambda: seen.append(1)):
        pass
    assert seen == []
