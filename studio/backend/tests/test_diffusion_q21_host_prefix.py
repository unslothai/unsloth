# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen-Image-2.1 edits with several pictures on 8 to 16 GB cards: the pictures' stored keys and values go to system
memory instead of the edit being refused, and the result has the same bits."""

from __future__ import annotations

import dataclasses
import types
import weakref

import pytest

import core.inference.diffusion_memory as dm
from core.inference import diffusion as diff
from core.inference import diffusion_qwenimage21 as q
from core.inference.diffusion_memory import DeviceMemory

from .test_diffusion_backend import _FakeImage, fake_runtime  # noqa: F401
from .test_diffusion_unified_edit import _Fake21Pipe, _png, backend21  # noqa: F401

torch = pytest.importorskip("torch")
qmod = pytest.importorskip("diffusers.models.transformers.transformer_qwenimage21")

ENV = "UNSLOTH_DIFFUSION_Q21_HOST_PREFIX"
CARDS = {"8 GB": 8_188, "10 GB": 10_240, "12 GB": 12_282, "16 GB": 16_376, "24 GB": 24_564}
REF = 1024 * 1024


def _active(pipe):
    try:
        from core.inference.diffusion_q21_host_prefix import active
    except ImportError:
        return False
    return active(pipe)


@pytest.fixture
def fast_forward(monkeypatch):
    monkeypatch.delenv(q.FAST_STEP_ENV, raising = False)
    q.uninstall()
    assert q.install()
    yield
    q.uninstall()


class _Vae:
    """What the check reads of the real VAE: 512 px tiles, tiling and slicing."""

    tile_sample_min_height = tile_sample_min_width = 512
    use_tiling = use_slicing = False

    def enable_tiling(self, *args, **kwargs):
        self.use_tiling = True

    def disable_tiling(self):
        self.use_tiling = False

    def enable_slicing(self):
        self.use_slicing = True

    def disable_slicing(self):
        self.use_slicing = False

    def decode(self, *args, **kwargs):
        raise AssertionError("the stand-in pipeline decodes nothing")


def _forward(
    self,
    hidden_states = None,
    kv_cache = None,
    kv_cache_mode = None,
):
    raise AssertionError("the stand-in pipeline runs no denoiser")


_forward.__unsloth_q21_fast_step__ = True


class _Denoiser:
    """The published Qwen-Image-2.1 sizes; every weight already on the card or not counted."""

    forward = _forward

    def __init__(self):
        self.config = types.SimpleNamespace(
            num_layers = 32,
            num_attention_heads = 32,
            attention_head_dim = 128,
            patch_size = 1,
            causal_condition = True,
        )
        self.transformer_blocks = []

    def modules(self):
        return iter((self,))


class _Pipe(_Fake21Pipe):
    """The pipeline's call signature; notes for every call whether the store was sent to system memory."""

    fail = False

    def __init__(self):
        super().__init__()
        self.transformer = _Denoiser()
        self.vae = _Vae()
        self.vae_scale_factor = 16
        self.stores, self.rows = [], []

    def __call__(
        self,
        *,
        prompt = None,
        image = None,
        true_cfg_scale = 1.0,
        height = None,
        width = None,
        num_inference_steps = 40,
        num_images_per_prompt = 1,
        generator = None,
        callback_on_step_end = None,
        output_resolution = 1024,
    ):
        self.stores.append(_active(self))
        self.rows.append(len(prompt) if isinstance(prompt, list) else 1)
        if self.fail:
            raise RuntimeError("stopped here")
        return types.SimpleNamespace(images = [_FakeImage() for _ in range(self.rows[-1])])


@pytest.fixture
def on_card(backend21, monkeypatch):  # noqa: F811
    """The loaded model on a card with nothing resident: the most room this card can offer a render."""
    monkeypatch.delenv(ENV, raising = False)

    def place(total, ram = 24_000):
        backend21._state = dataclasses.replace(backend21._state, pipe = _Pipe(), dtype = "bfloat16")
        snapshot = lambda target, **kw: DeviceMemory(  # noqa: E731
            "cuda", "cuda", "discrete_vram", total - 1_000, total
        )
        monkeypatch.setattr(diff, "settled_snapshot_device_memory", snapshot)
        monkeypatch.setattr(diff, "reclaimable_snapshot_device_memory", snapshot)
        monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: ram)
        return backend21

    return place


def _edit(backend, pictures, **kwargs):
    side = (1024, 1024)
    return backend.generate(
        prompt = "the person in image 1 holds the cup from image 2 in the room of image 3",
        steps = 3,
        seed = 1,
        width = 2048,
        height = 2048,
        init_image = _png(side),
        reference_images = [_png(side)] * (pictures - 1) or None,
        **kwargs,
    )


@pytest.mark.parametrize(
    "card, pictures",
    [("8 GB", 2), ("10 GB", 2), ("12 GB", 2), ("12 GB", 3), ("16 GB", 3), ("16 GB", 4)],
)
def test_pictures_the_card_has_room_for_are_not_refused(on_card, card, pictures):
    backend = on_card(CARDS[card])
    assert len(_edit(backend, pictures)["images"]) == 1
    assert backend._state.pipe.stores == [True]


@pytest.mark.parametrize("card, pictures", [("10 GB", 1), ("16 GB", 2), ("24 GB", 4)])
def test_what_passed_before_keeps_the_store_on_the_card(on_card, card, pictures):
    backend = on_card(CARDS[card])
    _edit(backend, pictures)
    assert backend._state.pipe.stores == [False]


@pytest.mark.parametrize("streamed, stored", [(1_272, True), (400, False)])
def test_one_picture_that_the_check_lets_in(on_card, monkeypatch, streamed, stored):
    """8 GB: main ran out of memory with the 16-bit model (424 MiB a block) and had room with Q4_K_M."""
    from core.inference import diffusion_q21_host_prefix as hp

    monkeypatch.setattr(hp, "_weights_to_come_mib", lambda transformer: streamed)
    held = 700  # by the model itself, as measured on a card held to 8 GB
    backend = on_card(CARDS["8 GB"] - held)
    _edit(backend, 1)
    assert backend._state.pipe.stores == [stored]
    backend = on_card(CARDS["8 GB"] - held, ram = 2_000)
    _edit(backend, 1)
    assert backend._state.pipe.stores == [False]


@pytest.mark.parametrize("ram, released", [(24_000, 0), (9_300, 1)])
def test_the_page_locked_memory_is_kept_only_with_ram_to_spare(on_card, monkeypatch, ram, released):
    backend = on_card(CARDS["12 GB"], ram = ram)
    left = iter((ram, ram - 5_000))
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: next(left, ram - 5_000))
    calls = []
    monkeypatch.setattr(dm, "release_pinned_host_memory", lambda: calls.append(1))
    _edit(backend, 2)
    assert backend._state.pipe.stores == [True]
    assert len(calls) == released


def test_the_store_takes_whole_chunks(monkeypatch):
    """torch rounds a page-locked block up to a power of two: one per tensor would lock twice the memory."""
    from core.inference import diffusion_q21_host_prefix as hp

    monkeypatch.setattr(hp, "_CHUNK_BYTES", 1 << 12)
    store = hp.Store()
    tensors = [torch.randn(1, 2, 35, 4).to(torch.bfloat16) for _ in range(9)]
    tensors.append(torch.randn(1, 2, 700, 4).transpose(1, 2))  # larger than a chunk, not contiguous
    copies = [store.copy(t) for t in tensors]
    assert all(torch.equal(a, b) for a, b in zip(tensors, copies))
    chunks = {c.untyped_storage().data_ptr(): c.untyped_storage().nbytes() for c in copies}
    assert sorted(chunks.values()) == [1 << 12, 1 << 12, 1 << 14 | 6_016]


@pytest.mark.parametrize("pictures, stored", [(4, False), (5, True)])
def test_guidance_keeps_the_pictures_twice(on_card, pictures, stored):
    """24 GB: main lets five pictures in and counts one store, 10 GiB, although each branch keeps its own."""
    backend = on_card(CARDS["24 GB"], ram = 32_000)
    _edit(backend, pictures, guidance = 4.0, negative_prompt = "blurry")
    assert backend._state.pipe.stores == [stored]


def test_a_guided_edit_that_passed_before_is_not_refused_for_little_ram(on_card):
    backend = on_card(CARDS["24 GB"], ram = 2_000)
    _edit(backend, 5, guidance = 4.0, negative_prompt = "blurry")
    assert backend._state.pipe.stores == [False]


def test_the_next_picture_after_it_runs_as_before(on_card):
    backend = on_card(CARDS["12 GB"])
    _edit(backend, 2)
    _edit(backend, 1)
    assert backend._state.pipe.stores == [True, False]
    assert not _active(backend._state.pipe)


def test_a_failed_render_leaves_nothing_behind(on_card):
    backend = on_card(CARDS["12 GB"])
    backend._state.pipe.fail = True
    with pytest.raises(Exception, match = "stopped here"):
        _edit(backend, 2)
    assert not _active(backend._state.pipe)
    backend._state.pipe.fail = False
    _edit(backend, 1)
    assert backend._state.pipe.stores == [True, False]


def test_the_lower_peak_is_not_learned(on_card, monkeypatch):
    from core.inference import diffusion_measured_peaks as peaks

    backend = on_card(CARDS["12 GB"])
    pipe = backend._state.pipe
    pipe._unsloth_peak_identity = ("qwen-image-2.1", "q", "default")
    probe = types.SimpleNamespace(finish = lambda: 100, device = torch.device("cpu"))
    monkeypatch.setattr(diff, "_peak_identity_matches", lambda *a: True)
    monkeypatch.setattr(diff, "_live_peak_identity", lambda *a: pipe._unsloth_peak_identity)
    monkeypatch.setattr(diff, "_attention_scaling_known", lambda *a: True)
    learned = []
    monkeypatch.setattr(peaks, "record", lambda **k: learned.append(k["peak_mib"]))
    note = lambda: diff._record_peak_probe(  # noqa: E731
        backend._state, probe, width = 2048, height = 2048, batch_size = 1
    )
    note()
    assert len(learned) == 1
    pipe.transformer.__dict__["_unsloth_q21_host_prefix"] = True
    note()
    assert len(learned) == 1


def test_several_pictures_of_one_request_render_one_by_one(on_card):
    backend = on_card(CARDS["12 GB"])
    assert len(_edit(backend, 2, batch_size = 3)["images"]) == 3
    assert backend._state.pipe.rows == [1, 1, 1]
    assert backend._state.pipe.stores == [True] * 3


@pytest.mark.parametrize("why", ["switch", "little system memory"])
def test_the_refusal_stays_when_the_store_has_no_place(on_card, monkeypatch, why):
    backend = on_card(CARDS["12 GB"], ram = 2_000 if why == "little system memory" else 24_000)
    if why == "switch":
        monkeypatch.setenv(ENV, "0")
    with pytest.raises(dm.ImageActivationShortfallError, match = "with its input images") as refusal:
        _edit(backend, 2)
    # with room on the card, the refusal names the memory that is missing
    assert ("9.0 GB of free system memory" in str(refusal.value)) == (why == "little system memory")
    assert backend._state.pipe.stores == []


# --- the store itself, and its price


def _cached_steps(
    model,
    cache,
    inp,
    steps = 3,
):
    with torch.inference_mode():
        for step in range(steps):
            model(
                hidden_states = torch.cat([inp["cond"], inp["latents"]], 1),
                timestep = torch.full((1,), 1.0 - step / steps),
                encoder_hidden_states = inp["encoder_hidden_states"],
                encoder_hidden_states_mask = None,
                img_shapes = inp["img_shapes"],
                img_mask = inp["img_mask"],
                kv_cache = cache,
                kv_cache_mode = "extract" if step == 0 else "cached",
                return_dict = False,
            )


def test_the_card_holds_no_block_after_it_stored_the_pictures(fast_forward, monkeypatch):
    from core.inference import diffusion_q21_host_prefix as hp
    from core.inference.diffusion_multigpu import _walk_cache
    from core.inference.diffusion_prefix_kv import install_prefix_kv_compaction

    from .test_diffusion_qwenimage21 import _inputs, _model

    model = _model()
    assert install_prefix_kv_compaction(
        model
    )  # compiled loads: copies out what lies in a larger buffer
    model.__dict__[hp._ACTIVE_ATTR] = hp.Store()
    cache = qmod.QwenImage21KVCache(len(model.transformer_blocks))
    seen, originals, offload = [], [], hp.offload
    monkeypatch.setattr(
        hp, "offload", lambda m, e: (originals.append(weakref.ref(e.k)), offload(m, e))[1]
    )
    for block in model.transformer_blocks:
        block.register_forward_pre_hook(
            lambda m, a, k: seen.append(hp.on_host(k["layer_cache"])), with_kwargs = True
        )
    _cached_steps(model, cache, _inputs(cond = (4, 4)))
    assert len(originals) == 2 and all(ref() is None for ref in originals)
    assert all(hp.on_host(cache.get_layer(i)) for i in range(2))
    stored = [t for i in range(2) for t in (cache.get_layer(i).k, cache.get_layer(i).v)]
    assert len({t.untyped_storage().data_ptr() for t in stored}) == 1
    assert seen == [False] * 6  # every block got its entry on its own device
    # a second card's copy of the store (the guidance branch it computes) is read where it lies
    mirror = _walk_cache(cache, lambda t: t.to("meta"), []).get_layer(0)
    assert hp.onload(mirror) is mirror


def test_a_stored_render_has_the_same_bits(fast_forward, monkeypatch):
    from core.inference import diffusion_q21_host_prefix as hp

    from .test_diffusion_qwenimage21 import _inputs, _model, _render

    model = _model()
    moved, offload = [], hp.offload
    monkeypatch.setattr(hp, "offload", lambda m, e: (moved.append(offload(m, e)), moved[-1])[1])
    for case in ({"cond": (4, 4)}, {"cond": (4, 8), "pad": 2}, {"batch": 2, "cond": (4, 8)}):
        want = _render(model, _inputs(**case))
        assert moved and not any(moved)
        model.__dict__[hp._ACTIVE_ATTR] = hp.Store()
        moved.clear()
        got = _render(model, _inputs(**case))
        del model.__dict__[hp._ACTIVE_ATTR]
        assert moved and all(moved)
        moved.clear()
        assert all(torch.equal(a, b) for a, b in zip(want, got))


def test_both_guidance_branches_read_their_own_store(fast_forward, monkeypatch):
    from core.inference import diffusion_cfg_batch as cb
    from core.inference import diffusion_q21_host_prefix as hp

    from .test_diffusion_cfg_pair import _offload, _q21, _q21_loop
    from .test_diffusion_cfg_pair import _Pipe as _PairPipe

    want, _ = _q21_loop(_offload(_q21()))
    model = _offload(_q21())
    pipe = _PairPipe(model)
    assert cb.install_cfg_batch(pipe, offload_policy = "group") is None
    model.__dict__[hp._ACTIVE_ATTR] = hp.Store()
    loaded, onload = [], hp.onload
    monkeypatch.setattr(hp, "onload", lambda e: (loaded.append(hp.on_host(e)), onload(e))[1])
    got, _ = _q21_loop(model)
    assert cb.router_for(pipe).stats["paired_steps"] == 4
    assert loaded.count(True) >= 4 * 2 * len(model.transformer_blocks)
    assert torch.equal(got, want)


def _real_sizes():
    from .test_diffusion_edit_load_placement import _Qwen21
    return types.SimpleNamespace(transformer = _Qwen21(), vae_scale_factor = 16)


@pytest.mark.parametrize(
    "pictures, measured, streamed",
    [(1, 4_828, 3_444), (2, 7_428, 3_982), (3, 10_034, 4_603)],
)
def test_the_price_covers_what_a_radeon_measured(pictures, measured, streamed):
    """``streamed``: with the store in system memory and the 16-bit denoiser (424 MiB a block) streamed."""
    from core.inference import diffusion_q21_host_prefix as hp

    sizes = dict(width = 2048, height = 2048, reference_pixels = pictures * REF)
    stored = pictures * 2_048
    need = hp.need_mib(_real_sizes(), **sizes, branches = 1)
    assert stored <= need.host <= 1.1 * stored + 700
    assert measured <= need.on_card <= 1.1 * measured
    assert measured - stored <= need.card <= 1.2 * (measured - stored)
    assert streamed <= need.card + hp._STREAMED_BLOCKS * 424
    assert hp.need_mib(_real_sizes(), **sizes, branches = 2).on_card == need.on_card + stored
