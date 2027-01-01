# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import dataclasses
import functools
import re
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


@pytest.fixture(autouse = True)
def _plain_reading(monkeypatch):
    """The tests set the free memory themselves; a limit of the machine that runs them must not replace it."""
    monkeypatch.setenv(dm.PIN_CREDIT_MAPPED_ENV, "0")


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
        negative_prompt = None,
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


@pytest.mark.parametrize(
    "card_mib, pictures, fits",
    [(14_000, 3, False), (16_000, 3, True), (19_000, 5, False), (21_000, 5, True)],
)
def test_an_edit_that_keeps_all_on_the_card_needs_no_system_memory(
    on_card, card_mib, pictures, fits
):
    backend = on_card(card_mib, ram = 2_000)
    if fits:
        _edit(backend, pictures)
        assert backend._state.pipe.stores == [True]
        return
    with pytest.raises(dm.ImageActivationShortfallError, match = "of free system memory"):
        _edit(backend, pictures)


def test_an_edit_that_overflows_a_large_card_goes_on_picture_by_picture(on_card, monkeypatch):
    """The system memory of the second try is priced for one picture per call."""
    from core.inference import diffusion_q21_host_prefix as hp

    backend = on_card(48 * 1024)
    pipe = backend._state.pipe
    call, tries = _Pipe.__call__, []

    def full_once(self, **kwargs):
        store = self.transformer.__dict__[hp._ACTIVE_ATTR]
        tries.append(store.whole)
        if len(tries) == 1:
            entry = types.SimpleNamespace(k = torch.zeros(1, 4), v = torch.zeros(1, 4))
            assert store.keeps(entry)
            several = isinstance(kwargs["prompt"], list)
            self.rows.append(len(kwargs["prompt"]) if several else kwargs["num_images_per_prompt"])
            raise torch.OutOfMemoryError("CUDA out of memory")
        return call(self, **kwargs)

    monkeypatch.setattr(_Pipe, "__call__", functools.wraps(call)(full_once))
    assert len(_edit(backend, 1, batch_size = 4)["images"]) == 4
    assert pipe.rows == [4, 1, 1, 1, 1] and tries == [True] + [False] * 4


@pytest.mark.parametrize("card, pictures", [("10 GB", 1), ("16 GB", 2), ("24 GB", 4)])
def test_what_passed_before_keeps_the_store_on_the_card(on_card, card, pictures):
    backend = on_card(CARDS[card])
    _edit(backend, pictures)
    assert backend._state.pipe.stores == [False]


@pytest.mark.parametrize("streamed, stored", [(1_272, True), (400, False)])
def test_one_picture_that_the_check_lets_in(on_card, monkeypatch, streamed, stored):
    from core.inference import diffusion_q21_host_prefix as hp

    monkeypatch.setattr(hp, "_weights_to_come_mib", lambda transformer: streamed)
    held = 700  # held by the model itself
    backend = on_card(CARDS["8 GB"] - held)
    _edit(backend, 1)
    assert backend._state.pipe.stores == [stored]
    backend = on_card(CARDS["8 GB"] - held, ram = 2_000)
    _edit(backend, 1)
    assert backend._state.pipe.stores == [False]


@pytest.mark.parametrize("ram, released", [(24_000, 0), (8_500, 1)])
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
    """torch rounds a page-locked block up to a power of two."""
    from core.inference import diffusion_q21_host_prefix as hp

    monkeypatch.setattr(hp, "_CHUNK_BYTES", 1 << 12)
    store = hp.Store()
    tensors = [torch.randn(1, 2, 35, 4).to(torch.bfloat16) for _ in range(9)]
    tensors.append(torch.randn(1, 2, 700, 4).transpose(1, 2))  # larger than a chunk, not contiguous
    copies = [store.copy(t) for t in tensors]
    assert all(torch.equal(a, b) for a, b in zip(tensors, copies))
    chunks = {c.untyped_storage().data_ptr(): c.untyped_storage().nbytes() for c in copies}
    assert sorted(chunks.values()) == [1 << 12, 1 << 12, 1 << 14 | 6_016]


def test_larger_chunks_hold_what_would_waste_half_of_a_small_one(monkeypatch):
    from core.inference import diffusion_q21_host_prefix as hp

    monkeypatch.setattr(hp, "_CHUNK_BYTES", 1 << 12)
    tensors = [torch.randn(1, 2, 130, 4).to(torch.bfloat16) for _ in range(16)]
    tensors += [torch.randn(1, 2, 132, 4).to(torch.bfloat16) for _ in range(16)]
    store = hp.Store(0, 16, 2_112)
    for _ in range(2):
        copies = [store.copy(t) for t in tensors]
        assert all(torch.equal(a, b) for a, b in zip(tensors, copies))
        chunks = {c.untyped_storage().data_ptr(): c.untyped_storage().nbytes() for c in copies}
        assert sum(chunks.values()) <= sum(store.chunks()) < 0.6 * 32 * (1 << 12)
        store.end_render()


@pytest.mark.parametrize("pictures, stored", [(4, False), (5, True)])
def test_guidance_keeps_the_pictures_twice(on_card, pictures, stored):
    backend = on_card(CARDS["24 GB"], ram = 32_000)
    _edit(backend, pictures, guidance = 4.0, negative_prompt = "blurry")
    assert backend._state.pipe.stores == [stored]


@pytest.mark.parametrize(
    "free, own, spills, allowed, fits",
    [
        (23_600, 0, False, False, True),
        (23_300, 0, False, False, False),
        (23_300, 0, True, False, True),
        (23_300, 0, False, True, True),
        # a text encoder or recorded graphs that leave the card before it is full
        (23_000, 500, False, False, True),
        (23_000, 300, False, False, False),
        (23_300, None, False, False, True),
    ],
)
def test_a_guided_edit_without_ram_is_refused_only_when_the_card_cannot_hold_it(
    on_card, monkeypatch, free, own, spills, allowed, fits
):
    """2,479 MiB for the picture, 5 x 560 for the input pictures, 5 x 2 x 2,048 for what is kept of them"""
    from core.inference import diffusion_q21_host_prefix as hp

    monkeypatch.setattr(hp, "_driver_spills", lambda: spills)
    monkeypatch.setattr(hp, "_own_card_mib", lambda device = None: own)
    backend = on_card(free + 1_000, ram = 2_000)
    if own:
        card = lambda target, **kw: DeviceMemory("cuda", "cuda", "discrete_vram", free, 32_000)  # noqa: E731
        monkeypatch.setattr(diff, "settled_snapshot_device_memory", card)
        monkeypatch.setattr(diff, "reclaimable_snapshot_device_memory", card)
    if allowed:
        monkeypatch.setenv(dm.OVERSIZED_GENERATE_ENV, "1")
    pipe = backend._state.pipe
    if fits:
        _edit(backend, 5, guidance = 4.0, negative_prompt = "blurry")
        assert pipe.stores == [False]
        return
    with pytest.raises(dm.ImageActivationShortfallError) as refusal:
        _edit(backend, 5, guidance = 4.0, negative_prompt = "blurry")
    assert "needs about 25.2 GB" in str(refusal.value) and "guidance off" in str(refusal.value)
    assert "of free system memory" in str(refusal.value)
    assert pipe.stores == [] and not _active(pipe)


# what a 16 GB card had free for the edit that ran out of memory, and with 1 and 2 GB used by a desktop
@pytest.mark.parametrize("free, whole", [(14_034, True), (13_400, True), (12_400, False)])
def test_a_guided_edit_on_a_16_gb_card_can_start_over_in_system_memory(
    on_card, monkeypatch, free, whole
):
    from core.inference import diffusion_q21_host_prefix as hp

    monkeypatch.setattr(hp, "_weights_to_come_mib", lambda transformer: 650)
    backend, seen = on_card(CARDS["16 GB"]), []
    card = lambda target, **kw: DeviceMemory("cuda", "cuda", "discrete_vram", free, 14_911)  # noqa: E731
    monkeypatch.setattr(diff, "settled_snapshot_device_memory", card)
    monkeypatch.setattr(diff, "reclaimable_snapshot_device_memory", card)
    pipe = backend._state.pipe
    call = type(pipe).__call__

    @functools.wraps(call)
    def full_once(self, **kwargs):
        store = self.transformer.__dict__[hp._ACTIVE_ATTR]
        seen.append((store.whole, store.keep_bytes > 0, _active(self)))
        if len(seen) == 1:
            assert store.layers == 32 and store.entries == 64
            assert any([store.keeps(_ONE) for _ in range(64)])
            raise torch.OutOfMemoryError("CUDA out of memory")
        return call(self, **kwargs)

    monkeypatch.setattr(type(pipe), "__call__", full_once)
    _edit(backend, 2, guidance = 4.0, negative_prompt = "blurry")
    assert seen == [(whole, True, not whole), (False, False, True)]
    assert not pipe.transformer.__dict__.get(hp._ACTIVE_ATTR)


def test_without_system_memory_the_full_card_stays_the_error(on_card, monkeypatch):
    from core.inference import diffusion_q21_host_prefix as hp

    backend, calls = on_card(CARDS["24 GB"], ram = 6_000), []
    pipe = backend._state.pipe
    call = type(pipe).__call__

    @functools.wraps(call)
    def full(self, **kwargs):
        calls.append(self.transformer.__dict__[hp._ACTIVE_ATTR].keeps(_ONE))
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(type(pipe), "__call__", full)
    with pytest.raises(torch.OutOfMemoryError):
        _edit(backend, 2)
    assert calls == [True] and not _active(pipe)


def test_small_input_pictures_keep_the_store_of_the_pipeline(on_card):
    from core.inference import diffusion_q21_host_prefix as hp

    backend, seen = on_card(CARDS["24 GB"]), []
    pipe = backend._state.pipe
    admit = hp.admit
    for resolution, installed in ((512, False), (1024, True)):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                hp,
                "admit",
                lambda p, *a, **k: (
                    admit(p, *a, **k),
                    seen.append(hp._ACTIVE_ATTR in p.transformer.__dict__),
                )[0],
            )
            _edit(backend, 1, reference_resolution = resolution)
        assert seen.pop() is installed
        assert hp._ACTIVE_ATTR not in pipe.transformer.__dict__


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
    backend = on_card(CARDS["8 GB"], ram = 2_000 if why == "little system memory" else 24_000)
    if why == "switch":
        monkeypatch.setenv(ENV, "0")
    with pytest.raises(dm.ImageActivationShortfallError, match = "with its input images") as refusal:
        _edit(backend, 2)
    assert ("7.5 GB of free system memory" in str(refusal.value)) == (why == "little system memory")
    assert backend._state.pipe.stores == []


def test_other_programs_on_a_windows_card_never_refuse_an_edit(on_card, monkeypatch):
    backend = on_card(CARDS["16 GB"], ram = 2_000)
    full = lambda target, **kw: DeviceMemory(  # noqa: E731
        "cuda", "cuda", "discrete_vram", CARDS["8 GB"] - 1_000, CARDS["16 GB"]
    )
    monkeypatch.setattr(diff, "reclaimable_snapshot_device_memory", full)
    with pytest.raises(dm.ImageActivationShortfallError):
        _edit(backend, 2)
    monkeypatch.setattr("utils.hardware.other_programs_bytes", lambda *_a: 8 << 30)
    _edit(backend, 2)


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
    )  # compiled loads copy out what lies in a larger buffer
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
    assert seen == [False] * 6
    # A second card's copy of the store is read where it lies.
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
    """streamed: store in system memory, 16-bit denoiser streamed"""
    from core.inference import diffusion_q21_host_prefix as hp

    sizes = dict(width = 2048, height = 2048, reference_pixels = pictures * REF)
    stored = pictures * 2_048
    need = hp.need_mib(_real_sizes(), **sizes, branches = 1)
    assert stored <= need.host <= 1.1 * stored + 700
    assert measured <= need.on_card <= 1.1 * measured
    assert measured - stored <= need.card <= 1.2 * (measured - stored)
    assert streamed <= need.card + hp._STREAMED_BLOCKS * 424
    assert hp.need_mib(_real_sizes(), **sizes, branches = 2).on_card == need.on_card + stored


@pytest.fixture
def card(monkeypatch):
    """Fake card: logs events, waits and copies in queue order, with their stream."""
    log, current = [], ["compute"]

    class Stream:
        def __init__(self, device = None):
            self.name = "copies"

        def wait_event(self, event):
            log.append((self.name, "wait", event.after))

    class Compute(Stream):
        def __init__(self):
            self.name = "compute"

    class Event:
        def record(self, stream):
            self.after = (
                stream.name,
                sum(1 for e in log if e[0] == stream.name and e[1] != "wait"),
            )

    class On:
        def __init__(self, stream):
            self.name = stream.name

        def __enter__(self):
            current.append(self.name)

        def __exit__(self, *exc):
            current.pop()

    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "stream", On)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device = None: Compute())
    return types.SimpleNamespace(log = log, current = current, home = types.SimpleNamespace(type = "cuda"))


class _Entry:
    """pinned answers for memory this host cannot page-lock"""

    def __init__(
        self,
        value,
        tokens = 6,
        pinned = True,
    ):
        self.name = value
        self.pinned = pinned
        self.k = self._tensor(value, tokens)
        self.v = self._tensor(-value, tokens)

    def _tensor(self, value, tokens):
        t = torch.full((1, tokens, 2, 4), float(value), dtype = torch.bfloat16)
        t.is_pinned = lambda: self.pinned
        return t


# made before a test puts its stand-in for torch in place
_ONE = _Entry(1)


def _ahead(card, entries, monkeypatch):
    from core.inference import diffusion_q21_host_prefix as hp

    monkeypatch.setattr(hp, "on_host", lambda entry: True)
    real_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, device = None, **k: real_empty(*a, **k))
    fill = hp._Slot.fill
    monkeypatch.setattr(
        hp._Slot,
        "fill",
        lambda slot, entry: (
            card.log.append((card.current[-1], "copy", entry.name)),
            fill(slot, entry),
        )[1],
    )
    ahead = hp.Ahead()
    for entry in entries:
        ahead.note_stored(entry)
    return ahead


def _run(ahead, card, order):
    for entry in order:
        k, v = ahead.onload(entry, card.home)
        assert torch.equal(k, entry.k) and torch.equal(v, entry.v)
        assert k.storage_offset() == 0 and k.stride() == entry.k.stride()
        card.log.append(("compute", "block", entry.name))


def test_no_block_waits_for_its_own_share_after_the_first(card, monkeypatch):
    entries = [_Entry(i + 1) for i in range(5)]
    ahead = _ahead(card, entries, monkeypatch)
    with torch.inference_mode():
        _run(ahead, card, entries * 3)
    assert ahead.stats == {"ahead": 14, "waited": 1}
    assert [e for e in card.log if e[1] == "copy" and e[0] == "compute"] == [("compute", "copy", 1)]
    # A place is refilled only after the block that read it.
    copies = [i for i, e in enumerate(card.log) if e[:2] == ("copies", "copy")]
    done = [e for e in card.log if e[0] == "compute" and e[1] != "wait"]
    for i in copies[1:]:
        assert card.log[i - 1][:2] == ("copies", "wait")
        stream, count = card.log[i - 1][2]
        reader = card.log[i][2] - 2 if card.log[i][2] > 2 else card.log[i][2] + 3
        assert stream == "compute" and done[count - 1] == ("compute", "block", reader)
    assert len(ahead.slots) == 2


@pytest.mark.parametrize("paired", [False, True])
def test_both_guidance_branches_are_read_ahead(card, monkeypatch, paired):
    yes, no = [_Entry(i + 1) for i in range(4)], [_Entry(i + 11, tokens = 9) for i in range(4)]
    ahead = _ahead(card, yes + no, monkeypatch)
    order = [e for pair in zip(yes, no) for e in pair] if paired else yes + no
    with torch.inference_mode():
        _run(ahead, card, order * 2)
        learned = ahead.stats["waited"]
        _run(ahead, card, order * 2)
    assert learned == (6 if paired else 1)  # block by block is seen in the first step
    assert ahead.stats["waited"] == learned
    copies = sum(1 for e in card.log if e[1] == "copy")
    assert copies <= 4 * 8 + 2


def test_the_order_may_change_in_the_middle(card, monkeypatch):
    yes, no = [_Entry(i + 1) for i in range(4)], [_Entry(i + 11) for i in range(4)]
    ahead = _ahead(card, yes + no, monkeypatch)
    with torch.inference_mode():
        _run(ahead, card, [e for pair in zip(yes, no) for e in pair] * 2)
        _run(ahead, card, yes * 2)
        waited = ahead.stats["waited"]
        _run(ahead, card, yes * 2)
    assert ahead.stats["waited"] == waited


def test_a_stop_waits_for_the_copy_before_the_memory_goes_back(card, monkeypatch):
    entries = [_Entry(i + 1) for i in range(3)]
    ahead = _ahead(card, entries, monkeypatch)
    with torch.inference_mode():
        _run(ahead, card, entries[:2])
    assert ahead.slots[0].ready is not None
    card.log.clear()
    ahead.close()
    assert [e[:2] for e in card.log] == [("compute", "wait")] and ahead.slots == []
    fresh = [_Entry(i + 21) for i in range(3)]
    for entry in fresh:
        ahead.note_stored(entry)
    with torch.inference_mode():
        _run(ahead, card, fresh * 2)


def test_an_entry_stored_again_is_copied_again(card, monkeypatch):
    entries = [_Entry(i + 1) for i in range(3)]
    ahead = _ahead(card, entries, monkeypatch)
    with torch.inference_mode():
        _run(ahead, card, entries)
        entries[0].k.fill_(77)
        ahead.note_stored(entries[0])
        _run(ahead, card, entries)


def test_memory_that_is_not_page_locked_and_other_devices_take_the_plain_copy(card, monkeypatch):
    entries = [_Entry(1, pinned = False), _Entry(2)]
    ahead = _ahead(card, entries, monkeypatch)
    assert ahead.onload(entries[0], card.home) is None
    assert ahead.onload(entries[1], types.SimpleNamespace(type = "cpu")) is None
    monkeypatch.setenv("UNSLOTH_DIFFUSION_ASYNC_PREFETCH", "0")
    assert ahead.onload(entries[1], card.home) is None
    assert card.log == [] and ahead.slots == []


def test_no_room_for_two_places_takes_the_plain_copy(card, monkeypatch):
    from core.inference import diffusion_q21_host_prefix as hp

    entries = [_Entry(1), _Entry(2)]
    ahead = _ahead(card, entries, monkeypatch)

    def full(*args):
        raise torch.OutOfMemoryError("full")

    monkeypatch.setattr(hp, "_Slot", full)
    assert ahead.onload(entries[0], card.home) is None
    assert ahead.onload(entries[1], card.home) is None


@pytest.mark.parametrize(
    "card_name, pictures, low, high", [("12 GB", 2, 24, 48), ("8 GB", 2, 6, 12), ("8 GB", 3, 0, 5)]
)
def test_room_that_is_left_keeps_part_of_the_store_on_the_card(
    on_card, monkeypatch, card_name, pictures, low, high
):
    from core.inference import diffusion_q21_host_prefix as hp

    backend, seen = on_card(CARDS[card_name]), []
    init, info = hp.Store.__init__, []
    monkeypatch.setattr(
        hp.Store, "__init__", lambda s, *args: (seen.append(args), init(s, *args))[1]
    )
    monkeypatch.setattr(diff.logger, "info", lambda *a, **k: info.append(a), raising = False)
    _edit(backend, pictures)
    ((keep, entries, _),) = seen
    share = (pictures * 2_048 << 20) // 32
    assert low <= keep // share <= high and entries == 32
    ((_, _, planned, need, room),) = [
        a for a in info if str(a[0]).startswith("diffusion.host_prefix")
    ]
    assert planned == keep >> 20 and need + planned <= room


def test_the_kept_blocks_are_spread_evenly(fast_forward):
    from core.inference import diffusion_q21_host_prefix as hp

    entries = [_Entry(i + 1) for i in range(32)]
    size = 2 * entries[0].k.numel() * 2
    for keep, want in ((0, 0), (size - 1, 0), (8 * size, 8), (24 * size + 5, 24), (99 * size, 32)):
        store = hp.Store(keep, 32)
        for _ in range(2):
            on_card = [store.keeps(e) for e in entries]
            assert sum(on_card) == want
            if want == 8:
                assert [i for i, on in enumerate(on_card) if on] == list(range(3, 32, 4))
            store.end_render()


@pytest.mark.parametrize("keep", [1, 2])
def test_what_stays_on_the_card_lies_in_one_buffer_per_guidance_branch(
    fast_forward, monkeypatch, keep
):
    from core.inference import diffusion_q21_host_prefix as hp

    monkeypatch.setattr(hp, "_PACK_BYTES", 0)
    buffers, empty = [], torch.empty
    entries = [_Entry(i + 1) for i in range(8)]
    size = 2 * entries[0].k.numel() * 2
    store = hp.Store(8 * size // keep, 8)
    store.layers = 4
    model = types.SimpleNamespace()
    model.__dict__[hp._ACTIVE_ATTR] = store
    monkeypatch.setattr(
        torch, "empty", lambda n, *a, **k: (buffers.append(n), empty(n, *a, **k))[1]
    )
    want = [(e.k.clone(), e.v.clone()) for e in entries]
    for _ in range(2):
        buffers.clear()
        kept = [e for e in entries if not hp.offload(model, e)]
        assert len(kept) == 8 // keep
        if keep == 1:
            assert len(buffers) == 2 and len(set(buffers)) == 1
        assert all(torch.equal(e.k, k) and torch.equal(e.v, v) for e, (k, v) in zip(entries, want))
        for t in [t for e in kept for t in (e.k, e.v)]:
            assert t.storage_offset() == 0
            assert t.untyped_storage().nbytes() == t.numel() * t.element_size()
        store.end_render()
        assert store.card is None


def test_a_store_that_stays_whole_never_moves_an_entry_to_system_memory():
    from core.inference import diffusion_q21_host_prefix as hp

    store = hp.Store(1 << 62, 2)
    store.whole = True
    assert all([store.keeps(_ONE) for _ in range(5)]) and store.kept


def test_what_studio_holds_on_the_card_counts_the_recorded_graphs(monkeypatch):
    from core.inference import diffusion_q21_host_prefix as hp

    held = {None: 300, 0: 300, 1: 4_000}
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda card = None: held[card] << 20)
    monkeypatch.setattr(dm, "_graph_held_cache_bytes", lambda card = None: 200 << 20)
    assert hp._own_card_mib() == 500
    assert hp._own_card_mib("cuda:1") == 4_200  # the model is there, this thread is not


@pytest.mark.parametrize("card, refused", [("cuda:0", True), ("cuda:1", False)])
def test_an_edit_is_judged_by_the_card_that_holds_the_model(monkeypatch, card, refused):
    """A chat model on the first card made no room on the second one, nor did an empty first card take it away."""
    from core.inference import diffusion_q21_host_prefix as hp

    monkeypatch.setattr(hp, "_driver_spills", lambda: False)
    monkeypatch.setattr(dm, "_graph_held_cache_bytes", lambda card = None: 0)
    monkeypatch.setattr(
        torch.cuda, "memory_allocated", lambda card = None: (6_000 if card == 1 else 0) << 20
    )
    memory = DeviceMemory("cuda", card, "discrete_vram", 10_000, 16_000)
    assert hp._card_cannot_hold(12_000, {"device_memory": memory}) is refused


def test_no_room_for_the_buffer_leaves_the_entries_as_they_are(fast_forward, monkeypatch):
    from core.inference import diffusion_q21_host_prefix as hp

    monkeypatch.setattr(hp, "_PACK_BYTES", 0)
    entries, asked = [_Entry(i + 1) for i in range(4)], []

    def full(*a, **k):
        asked.append(a)
        raise torch.OutOfMemoryError("CUDA out of memory")

    store = hp.Store(1 << 62, 4)
    store.layers = 2
    held = [(e.k, e.v) for e in entries]
    monkeypatch.setattr(torch, "empty", full)
    for entry in entries:
        assert store.keeps(entry)
        store.pack(entry)
    assert all(e.k is k and e.v is v for e, (k, v) in zip(entries, held)) and len(asked) == 2


def test_a_packed_render_has_the_same_bits(fast_forward, monkeypatch):
    from core.inference import diffusion_q21_host_prefix as hp

    from .test_diffusion_qwenimage21 import _inputs, _model, _render

    monkeypatch.setattr(hp, "_PACK_BYTES", 0)
    model = _model()
    views, own_view = [], hp._own_view
    monkeypatch.setattr(hp, "_own_view", lambda b, t: (views.append(1), own_view(b, t))[1])
    for case, packed in (({"cond": (4, 4)}, True), ({"batch": 2, "cond": (4, 8)}, False)):
        want = _render(model, _inputs(**case))
        store = hp.Store(1 << 62, 2)
        store.layers, store.whole = 2, True
        model.__dict__[hp._ACTIVE_ATTR] = store
        views.clear()
        got = _render(model, _inputs(**case))
        del model.__dict__[hp._ACTIVE_ATTR]
        assert bool(views) is packed
        assert all(torch.equal(a, b) for a, b in zip(want, got))


def test_a_render_with_part_of_the_store_on_the_card_has_the_same_bits(fast_forward, monkeypatch):
    from core.inference import diffusion_q21_host_prefix as hp

    from .test_diffusion_qwenimage21 import _inputs, _model, _render

    model = _model()
    want = _render(model, _inputs(cond = (4, 4)))
    store, kept = hp.Store(), []
    monkeypatch.setattr(
        store, "keeps", lambda entry: (kept.append(len(kept) % 2 == 0), kept[-1])[1]
    )
    model.__dict__[hp._ACTIVE_ATTR] = store
    assert all(torch.equal(a, b) for a, b in zip(want, _render(model, _inputs(cond = (4, 4)))))
    assert True in kept and False in kept and store.used


@pytest.mark.parametrize("stored", [True, False])
def test_out_of_memory_gives_the_kept_part_up_once(on_card, monkeypatch, stored):
    from core.inference import diffusion_q21_host_prefix as hp

    backend, keeps = on_card(CARDS["12 GB"]), []
    pipe = backend._state.pipe
    call = type(pipe).__call__

    def full_once(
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
        store = self.transformer.__dict__[hp._ACTIVE_ATTR]
        keeps.append(store.keep_bytes)
        if keeps[-1]:
            if stored:
                assert any([store.keeps(_Entry(1)) for _ in range(32)])
            raise torch.OutOfMemoryError("CUDA out of memory")
        return call(self, prompt = prompt, image = image, height = height, width = width)

    monkeypatch.setattr(type(pipe), "__call__", full_once)
    if not stored:  # nothing of the store on the card: a retry would fail again
        with pytest.raises(torch.OutOfMemoryError):
            _edit(backend, 2)
        assert len(keeps) == 1
        return
    assert len(_edit(backend, 2)["images"]) == 1
    assert keeps[0] > 0 and keeps[1:] == [0]


class _Tokenizer:
    def __call__(self, text):
        parts = re.findall(r"<\|\w+\|>|\w+|[^\w\s]", text)
        return {"input_ids": [1 if p == "<|image_pad|>" else 2 for p in parts]}


class _Processor:
    tokenizer = _Tokenizer()

    def __call__(self, text, images, **kwargs):
        sizes, (line,) = iter(images), text
        ids = []
        for i in self.tokenizer(line)["input_ids"]:
            w, h = next(sizes).size if i == 1 else (32, 32)
            ids += [i] * (w * h // 1024)
        out = types.SimpleNamespace(
            input_ids = torch.tensor([ids]), attention_mask = torch.ones(1, len(ids), dtype = torch.long)
        )
        out.to = lambda device: out
        return out


def _as_published(pipe):
    pipe.processor, pipe._drop_idx = _Processor(), 7
    pipe.prompt_template_ti2i = (
        "<|im_start|>system\nComprehend.<|im_end|>\n<|im_start|>user\n"
        "<image1><|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n<|im_start|>assistant\n"
    )
    return pipe


SIDES = [(1024, 1024), (1536, 1024), (1080, 1920), (3000, 500)]


@pytest.mark.parametrize("resolution", [512, 1024, 2048])
@pytest.mark.parametrize("words", [0, 8, 300])
def test_the_counted_tokens_are_the_ones_the_pipeline_stores(resolution, words):
    from PIL import Image

    from core.inference import diffusion_q21_host_prefix as hp
    from diffusers.pipelines.qwenimage21 import pipeline_qwenimage21 as up

    from .test_diffusion_qwenimage21 import _model

    pipe, prompt = _as_published(types.SimpleNamespace()), "word " * words
    resized = [up.calculate_dimensions(resolution**2, w / h)[:2] for w, h in SIDES]

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.norm = torch.nn.Identity()

        def forward(self, input_ids, **kwargs):
            return types.SimpleNamespace(hidden_states = [torch.zeros(*input_ids.shape, 1)])

    pipe.text_encoder, pipe._img_token_id = Encoder(), 1
    pipe._extract_masked_hidden = lambda h, m: up.QwenImage21Pipeline._extract_masked_hidden(
        pipe, h, m
    )
    _, _, pads = up.QwenImage21Pipeline._get_qwen_prompt_embeds(
        pipe, prompt, [Image.new("RGB", s) for s in resized], torch.device("cpu")
    )
    mask = torch.cat([pads, pads.new_ones(1, 16)], dim = 1)
    shapes = [(1, h // 16, w // 16) for w, h in resized] + [(1, 8, 8)]
    layout = q._build_layout(_model(), qmod, mask, shapes, torch.device("cpu"))
    assert hp.prefix_tokens(pipe, [prompt], SIDES, resolution) == layout.prefix_len


@pytest.mark.parametrize(
    "tokens, mib", [(8_192, 4_096), (8_193, 4_608), (16_384, 8_192), (16_385, 8_704)]
)
def test_one_token_more_than_a_chunk_holds(tokens, mib):
    from core.inference import diffusion_q21_host_prefix as hp
    sizes = dict(width = 2048, height = 2048, reference_pixels = 2 * REF, branches = 1)
    assert hp.need_mib(_real_sizes(), **sizes, stored_tokens = tokens).host == mib


@pytest.fixture
def lock_limit(monkeypatch):
    from core.inference import host_pinning

    taken, limit, empty = [], [0], torch.empty

    def limited(
        size,
        *,
        dtype,
        pin_memory = False,
    ):
        mib = size >> 20
        if pin_memory and mib + sum(m for m, locked in taken if locked) > limit[0]:
            raise RuntimeError("CUDA error: out of memory")
        taken.append((mib, pin_memory))
        return empty(size, dtype = dtype, device = "meta")

    monkeypatch.setattr(torch, "empty", limited)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(host_pinning, "host_pinning_allowed", lambda device: True)
    monkeypatch.setattr(dm, "release_pinned_host_memory", lambda: None)

    def render(store, limit_mib):
        limit[0] = limit_mib
        taken.clear()
        share = empty(store.tensor_bytes, dtype = torch.uint8, device = "meta")
        for _ in range(2 * store.entries):
            store.copy(share)
        store.end_render()
        return list(taken)

    return render


def test_a_refused_large_chunk_is_locked_in_smaller_ones(lock_limit):
    from core.inference import diffusion_q21_host_prefix as hp

    store = hp.Store(0, 32, 65 << 20)
    assert lock_limit(store, 1 << 20) == [(4096, True), (512, True)]
    assert lock_limit(store, 3_600) == [
        (2048, True),
        (1024, True),
        (512, True),
        (512, False),
        (512, False),
    ]
    chunks = lock_limit(store, 100)
    assert chunks and not any(locked for _, locked in chunks)
    assert lock_limit(store, 1 << 20) == [(4096, True), (512, True)]


def test_smaller_chunks_do_not_take_more_memory_than_is_free(lock_limit):
    from core.inference import diffusion_q21_host_prefix as hp

    store = hp.Store(0, 32, 257 << 20)
    priced = sum(store.chunks()) >> 20
    store.budget = priced << 20
    assert sum(mib for mib, _ in lock_limit(store, 10_000)) <= priced
    store.budget = float("inf")
    assert sum(mib for mib, locked in lock_limit(store, 10_000) if locked) >= 10_000 - 512


def test_prompts_of_one_request_stay_in_the_checked_memory_after_a_refusal(monkeypatch):
    from core.inference import diffusion_q21_host_prefix as hp
    from core.inference import host_pinning

    held, cached, plain, empty = [], [], [], torch.empty

    def torch_like(
        size,
        *,
        dtype,
        pin_memory = False,
    ):
        """torch keeps freed page-locked chunks and locks 1 GiB in all"""
        if not pin_memory:
            plain.append(size)
        elif size in cached:
            cached.remove(size)
            held.append(size)
        elif sum(held + cached) + size > 1 << 30:
            raise RuntimeError("CUDA error: out of memory")
        else:
            held.append(size)
        return empty(size, dtype = dtype, device = "meta")

    monkeypatch.setattr(torch, "empty", torch_like)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(host_pinning, "host_pinning_allowed", lambda device: True)
    monkeypatch.setattr(dm, "release_pinned_host_memory", cached.clear)
    store, used = hp.Store(0, 32, 129 << 20), []
    store.budget = sum(store.chunks())
    for mib in (128, 129, 128):
        for _ in range(64):
            store.copy(empty(mib << 20, dtype = torch.uint8, device = "meta"))
        used.append(sum(held + cached + plain))
        store.end_render()
        cached += held
        held.clear()
        plain.clear()
    assert max(used) <= store.budget


def test_locked_memory_of_a_failed_attempt_goes_back_before_the_next(lock_limit, monkeypatch):
    from core.inference import diffusion_q21_host_prefix as hp

    released = []
    monkeypatch.setattr(dm, "release_pinned_host_memory", lambda: released.append(1))
    store = hp.Store(2_000 << 20, 32, 257 << 20)
    pipe = types.SimpleNamespace(transformer = types.SimpleNamespace(**{hp._ACTIVE_ATTR: store}))
    store.kept = True
    assert hp.give_up_room(pipe) and not released
    assert lock_limit(store, 1 << 20) and released == [1]
    assert lock_limit(store, 1 << 20) and released == [1]


@pytest.mark.parametrize("broken", ["template", "tokenizer", "dropped"])
def test_an_unreadable_template_is_priced_as_before(broken):
    from core.inference import diffusion_q21_host_prefix as hp

    def refuse(text):
        raise TypeError("not this tokenizer")

    pipe = _as_published(types.SimpleNamespace())
    if broken == "template":
        pipe.prompt_template_ti2i += "{name}"
    elif broken == "tokenizer":
        pipe.processor = types.SimpleNamespace(tokenizer = refuse)
    else:
        pipe._drop_idx = None
    assert hp.prefix_tokens(pipe, ["a"], [(1024, 1024)], 1024) is None
    sizes = dict(width = 1024, height = 1024, reference_pixels = REF, branches = 1)
    assert hp.need_mib(_real_sizes(), **sizes).host > 0


@pytest.fixture
def stores(monkeypatch):
    from core.inference import diffusion_q21_host_prefix as hp

    seen, admit = [], hp.admit

    def noted(pipe, *args, **kwargs):
        out = admit(pipe, *args, **kwargs)
        seen.append(pipe.transformer.__dict__.get(hp._ACTIVE_ATTR))
        return out

    monkeypatch.setattr(hp, "admit", noted)
    return seen


def _locked_mib(store, tokens):
    sizes, held = [], []
    store._new_chunk = lambda size, device, needed: (
        sizes.append(1 << (size - 1).bit_length()),
        torch.empty(size, dtype = torch.uint8, device = "meta"),
    )[1]
    for count in tokens:
        share = torch.empty(1, count, 32, 128, dtype = torch.bfloat16, device = "meta")
        for _ in range(32):
            entry = types.SimpleNamespace(k = share, v = share)
            if not store.keeps(entry):
                held += [store.copy(share), store.copy(share)]
    store.end_render()
    return sum(sizes) >> 20


@pytest.mark.parametrize("guided", [False, True])
@pytest.mark.parametrize("words", [8, 1_000])
@pytest.mark.parametrize(
    "card, resolution, sides",
    [
        ("8 GB", 1024, [(1024, 1024)] * 2),
        ("10 GB", 1024, [(1536, 1024), (1080, 1920), (1024, 1024)]),
        ("12 GB", 1024, [(1024, 1024)] * 4),
        ("12 GB", 2048, [(1536, 1024)]),
        ("16 GB", 2048, [(1536, 1024)] * 2),
        ("16 GB", 2048, [(1024, 1024)] * 2),
        ("24 GB", 2048, [(1024, 1024)] * 4),
    ],
)
def test_an_edit_runs_when_its_store_fits_and_not_with_one_mib_less(
    on_card, stores, card, resolution, sides, words, guided
):
    from core.inference import diffusion_q21_host_prefix as hp

    prompt, negative = "word " * words, "word " * 500

    def edit(ram):
        backend = on_card(CARDS[card], ram = ram)
        pipe = _as_published(backend._state.pipe)
        extra = {"guidance": 4.0, "negative_prompt": negative} if guided else {}
        backend.generate(
            prompt = prompt,
            steps = 3,
            seed = 1,
            width = 2048,
            height = 2048,
            init_image = _png(sides[0]),
            reference_images = [_png(s) for s in sides[1:]] or None,
            reference_resolution = resolution,
            **extra,
        )
        return pipe

    pipe = edit(999_999)
    texts = [prompt, negative] if guided else [prompt]
    tokens = [hp.prefix_tokens(pipe, [t], sides, resolution) for t in texts]
    locked = _locked_mib(
        stores[-1], [max(tokens)] * len(tokens)
    )  # both branches as long as the longer one
    assert 0 < _locked_mib(stores[-1], tokens) <= locked
    assert edit(locked + 4_096).stores == [True]
    try:
        assert edit(locked + 4_095).stores == [False]
    except dm.ImageActivationShortfallError as refusal:
        assert "of free system memory" in str(refusal)


def test_unequal_guidance_branches_share_one_card_budget(on_card, stores):
    from core.inference import diffusion_q21_host_prefix as hp

    backend = on_card(CARDS["8 GB"])
    pipe = _as_published(backend._state.pipe)
    sides = [(1536, 1024)] * 2
    prompt = "word " * 1_000
    backend.generate(
        prompt = prompt,
        negative_prompt = "",
        guidance = 4.0,
        steps = 3,
        width = 2048,
        height = 2048,
        init_image = _png(sides[0]),
        reference_images = [_png(sides[1])],
        reference_resolution = 1024,
    )
    (store,) = stores
    tokens = [hp.prefix_tokens(pipe, [text], sides, 1024) for text in (prompt, "")]
    for _ in range(2):
        kept = 0
        for count in tokens:
            # Only the shape and dtype enter the decision.
            share = torch.empty(1, dtype = torch.bfloat16).expand(1, count, 32, 128)
            entry = types.SimpleNamespace(k = share, v = share)
            kept += (
                sum(store.keeps(entry) for _ in range(32))
                * 2
                * share.numel()
                * share.element_size()
            )
        assert 0 < kept <= store.keep_bytes
        store.end_render()
    assert _locked_mib(store, tokens) <= sum(store.chunks()) >> 20


@pytest.mark.parametrize("ram, more", [(24_000, True), (8_000, False)])
def test_a_kept_part_that_system_memory_cannot_take_stays_the_error(on_card, stores, ram, more):
    from core.inference import diffusion_q21_host_prefix as hp

    backend = on_card(CARDS["16 GB"], ram = ram)
    pipe = backend._state.pipe
    _edit(backend, 4)
    (store,) = stores
    assert 0 < [store.keeps(_Entry(1)) for _ in range(32)].count(True)
    pipe.transformer.__dict__[hp._ACTIVE_ATTR] = store
    assert hp.give_up_room(pipe) is more
