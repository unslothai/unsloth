# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen-Image-2.1 edits on two cards that each run half of every block: each card stores half of the input pictures'
keys and values, on the card or in system memory, instead of the edit being refused."""

from __future__ import annotations

import copy
import dataclasses
import sys
import types

import pytest

import core.inference.diffusion_memory as dm
from core.inference import diffusion as diff
from core.inference import diffusion_q21_host_prefix as hp
from core.inference import diffusion_tp2 as tp2
from core.inference.diffusion_memory import DeviceMemory

from . import test_diffusion_q21_host_prefix as one_card
from .test_diffusion_backend import _FakeImage, fake_runtime  # noqa: F401
from .test_diffusion_q21_host_prefix import (  # noqa: F401
    ENV,
    _edit,
    _Pipe,
    fast_forward,
    lock_limit,
    qmod,
)
from .test_diffusion_unified_edit import _Fake21Pipe, backend21  # noqa: F401

torch = pytest.importorskip("torch")
real_diffusers = pytest.importorskip("diffusers")


@pytest.fixture
def place(backend21, monkeypatch):  # noqa: F811
    """``place(pipe, total, free, second)``: the loaded model on two cards of ``total`` MiB."""
    monkeypatch.delenv(ENV, raising = False)

    def put(
        pipe,
        total,
        free,
        second,
        ram = 24_000,
        dtype = "bfloat16",
    ):
        backend21._state = dataclasses.replace(
            backend21._state, pipe = pipe, dtype = dtype, calibrated_placement = True
        )
        cards = [DeviceMemory("cuda", "cuda", "discrete_vram", f, total) for f in (free, second)]
        for name in ("settled_snapshot_device_memory", "reclaimable_snapshot_device_memory"):
            monkeypatch.setattr(diff, name, lambda target, **kw: cards[0])
        monkeypatch.setattr(hp, "_other_card_memory", lambda *a: cards[1], raising = False)
        monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: ram)
        return backend21

    return put


def _split_pipe():
    """The stand-in pipeline with the published sizes, its denoiser marked as split over two cards."""

    class TPStack:
        _devices = [torch.device("cuda", 0), torch.device("cuda", 1)]

        def shards(self):
            return [[], []]

    stack, pipe = TPStack(), _Pipe()
    stack._lora_skeleton = []
    pipe.transformer.transformer_blocks = [stack]
    pipe.transformer.__dict__[tp2.TP_ATTR] = {"devices": ["cuda:0", "cuda:1"]}
    return pipe


def _per_card(pipe):
    held = pipe.transformer.__dict__.get(hp._ACTIVE_ATTR)
    return held and tuple(s and s.keep_bytes >> 20 for s in held)


T4, GB12, GB16 = 15_102, 12_282, 16_376
_ENTRY = one_card._Entry(1)  # made before a test puts its stand-in for torch in place
GUIDED = {"guidance": 4.0, "negative_prompt": "blurry"}


@pytest.mark.parametrize(
    "total, free, second, pictures, guided, in_ram",
    [
        (T4, 10_700, 11_400, 1, False, None),
        (T4, 10_700, 11_400, 2, False, None),
        (T4, 10_700, 11_400, 4, False, (True, False)),
        (T4, 10_700, 11_400, 2, True, None),
        (T4, 10_700, 11_400, 4, True, (True, True)),
        (T4, 7_300, 8_100, 2, False, (True, False)),  # float16 weights
        (T4, 10_700, 7_300, 2, False, (False, True)),  # another program on the second card
        (GB12, 8_000, 8_600, 1, False, None),
        (GB12, 8_000, 8_600, 4, False, (True, True)),
        (GB16, 12_000, 12_700, 4, False, None),
    ],
)
def test_an_edit_that_the_cards_have_room_for_is_not_refused(
    place, monkeypatch, total, free, second, pictures, guided, in_ram
):
    backend, seen = place(_split_pipe(), total, free, second), []
    monkeypatch.setattr(one_card, "_active", lambda pipe: seen.append(_per_card(pipe)))
    assert len(_edit(backend, pictures, **(GUIDED if guided else {}))["images"]) == 1
    (stores,) = seen
    assert (stores and tuple(s is not None for s in stores)) == in_ram
    assert not hp.active(backend._state.pipe)
    assert hp.card_stores(backend._state.pipe.transformer.transformer_blocks[0]) is None


@pytest.mark.parametrize("why", ["second card full", "switched off", "little RAM"])
def test_the_refusal_stays_where_the_edit_has_no_place(place, monkeypatch, why):
    second = 4_000 if why == "second card full" else 11_400
    backend = place(_split_pipe(), T4, 10_700, second, ram = 4_000 if why == "little RAM" else 24_000)
    if why == "switched off":
        monkeypatch.setenv(ENV, "0")
    with pytest.raises(dm.ImageActivationShortfallError):
        _edit(backend, 4)
    assert not hp.active(backend._state.pipe)


@pytest.mark.parametrize("comes", [True, False])
def test_a_radeon_pair_is_asked_again_when_only_the_second_card_is_late(place, monkeypatch, comes):
    from core.inference import rocm_card_room

    backend, reads = place(_split_pipe(), T4, 10_700, 11_400), []

    def second(*_a):
        reads.append(1)
        free = 11_400 if comes and len(reads) > 4 else 4_000
        return DeviceMemory("cuda", "cuda", "discrete_vram", free, T4)

    monkeypatch.setattr(hp, "_other_card_memory", second)
    monkeypatch.setattr(rocm_card_room, "discrete_rocm_card", lambda _device: 0)
    if comes:
        assert len(_edit(backend, 2)["images"]) == 1
    else:
        with pytest.raises(dm.ImageActivationShortfallError):
            _edit(backend, 2)
    assert not hp.active(backend._state.pipe)


def test_only_a_card_that_is_short_takes_system_memory(place):
    # both halves would take 9 GiB, and 4 GiB stay free for the computer
    assert _edit(place(_split_pipe(), T4, 10_700, 11_400, ram = 9_500), 4)["images"]


def test_out_of_memory_gives_the_kept_parts_up_on_both_cards(place, monkeypatch):
    backend, keeps = place(_split_pipe(), T4, 9_300, 9_900), []

    def full_once(pipe):
        keeps.append(_per_card(pipe))
        if len(keeps) == 1:
            for store in pipe.transformer.__dict__[hp._ACTIVE_ATTR]:
                assert any([store.keeps(_ENTRY) for _ in range(32)])
            raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(one_card, "_active", full_once)
    assert len(_edit(backend, 4)["images"]) == 1
    assert all(k > 0 for k in keeps[0]) and keeps[1:] == [(0, 0)]


def test_refused_locks_on_both_cards_stay_in_the_memory_that_is_free(lock_limit):  # noqa: F811
    stores = [hp.Store(0, 32, 257 << 20), hp.Store(0, 32, 257 << 20)]
    whole = 2 * sum(stores[0].chunks()) >> 20
    hp._share_budget(stores, (whole + 1_024) << 20)
    assert sum(mib for store in stores for mib, _ in lock_limit(store, 10_000)) <= whole + 1_024

    # the kept part moves only if both whole stores fit, and they share the same memory again
    pipe = types.SimpleNamespace(
        transformer = types.SimpleNamespace(**{hp._ACTIVE_ATTR: tuple(stores)})
    )
    stores[1].keep_bytes, stores[1].kept = 2_000 << 20, True
    hp._share_budget(stores, (whole - 1) << 20)
    assert not hp.give_up_room(pipe) and stores[1].keep_bytes
    hp._share_budget(stores, whole << 20)
    assert hp.give_up_room(pipe) and not stores[1].keep_bytes
    assert [store.budget for store in stores] == [(whole << 20) / 2] * 2
    assert sum(mib for store in stores for mib, _ in lock_limit(store, 10_000)) <= whole


class _RealPipe(_Fake21Pipe):
    """The pipeline's loop around a real denoiser; ``latents`` of the last picture and where its store lay."""

    at_step = staticmethod(lambda step: None)

    def __init__(self, model):
        super().__init__()
        self.transformer, self.vae, self.vae_scale_factor = model, one_card._Vae(), 16

    def __call__(
        self,
        *,
        prompt = None,
        image = None,
        negative_prompt = None,
        true_cfg_scale = 1.0,
        height = None,
        width = None,
        num_inference_steps = 3,
        num_images_per_prompt = 1,
        generator = None,
        callback_on_step_end = None,
        output_resolution = 1024,
    ):
        from .test_diffusion_qwenimage21 import _inputs

        cond = (4, 8) if image is not None else None
        branches = [_inputs(cond = cond, seed = 11)]
        if (true_cfg_scale or 1.0) > 1.0:
            branches.append(_inputs(cond = cond, text = 7, seed = 19))
        caches = [
            qmod.QwenImage21KVCache(len(self.transformer.transformer_blocks)) for _ in branches
        ]
        stack, lat = tp2._stack(self.transformer), branches[0]["latents"].clone()
        with torch.inference_mode():
            for step in range(num_inference_steps):
                out = []
                for b, cache in zip(branches, caches):
                    out.append(
                        self.transformer(
                            hidden_states = lat if cond is None else torch.cat([b["cond"], lat], 1),
                            timestep = torch.full((1,), 1.0 - step / num_inference_steps),
                            encoder_hidden_states = b["encoder_hidden_states"],
                            encoder_hidden_states_mask = None,
                            img_shapes = b["img_shapes"],
                            img_mask = b["img_mask"],
                            kv_cache = cache,
                            kv_cache_mode = "cached" if step else "extract",
                            return_dict = False,
                        )[0][:, -lat.shape[1] :]
                    )
                pred = out[0] if len(out) == 1 else out[1] + true_cfg_scale * (out[0] - out[1])
                per_card = zip(*stack._kv.values())
                self.in_ram = [
                    sum(hp.on_host(e) for entries in card for e in entries) for card in per_card
                ]
                self.entry_bytes = max(
                    e.k.nbytes + e.v.nbytes
                    for per in stack._kv.values()
                    for card in per
                    for e in card
                )
                lat = lat - 0.1 * pred
                self.at_step(step)
                if callback_on_step_end is not None:
                    callback_on_step_end(self, step, None, {"latents": lat})
        self.latents = lat
        return types.SimpleNamespace(images = [_FakeImage()])


@pytest.mark.parametrize("guided", [False, True])
def test_the_real_denoiser_makes_the_same_bits(fast_forward, place, backend21, monkeypatch, guided):  # noqa: F811
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "diffusers", real_diffusers)
    torch.manual_seed(0)
    model = qmod.QwenImage21Transformer2DModel(
        num_layers = 4,
        attention_head_dim = 16,
        num_attention_heads = 4,
        context_in_dim = 24,
        in_channels = 8,
        out_channels = 8,
        axes_dims_rope = (4, 6, 6),
    ).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.1)
    # the tiny model stores little; the published sizes decide where the store goes
    sizes = _split_pipe()
    monkeypatch.setattr(
        hp,
        "need_mib",
        lambda pipe, *, _need = hp.need_mib, **kw: _need(sizes, **{**kw, "itemsize": 2}),
    )
    split = copy.deepcopy(model)
    tp2.install(split, [torch.device("cpu"), torch.device("cpu")])
    pipe, extra = _RealPipe(split), GUIDED if guided else {}
    entries = 4 * (2 if guided else 1)

    def edit(
        free,
        second,
        keep = 0,
    ):
        init = hp.Store.__init__
        with monkeypatch.context() as patch:
            patch.setattr(hp.Store, "__init__", lambda s, _keep, n, _size: init(s, keep, n))
            _edit(place(pipe, GB16, free, second), 4, **extra)
        assert not hp.active(pipe) and hp.card_stores(tp2._stack(split)) is None
        return pipe.latents, pipe.in_ram

    want, in_ram = edit(16_000, 16_000)
    assert in_ram == [0, 0]
    got, in_ram = edit(7_200, 7_200)
    assert in_ram == [entries, entries] and torch.equal(got, want)
    got, in_ram = edit(16_000, 7_200)
    assert in_ram == [0, entries] and torch.equal(got, want)
    cache = next(iter(tp2._stack(split)._kv.values()), None)
    assert cache is None  # nothing outlives the picture
    got, in_ram = edit(7_200, 7_200, keep = entries // 2 * pipe.entry_bytes)
    assert all(0 < n < entries for n in in_ram) and torch.equal(got, want)

    # a stop in the middle leaves nothing behind; a plain picture and the next edit run as before
    pipe.at_step = lambda step: step == 1 and backend21.cancel_generate()
    with pytest.raises(Exception, match = "(?i)cancel|stop"):
        edit(7_200, 7_200)
    del pipe.at_step
    assert not hp.active(pipe) and hp.card_stores(tp2._stack(split)) is None
    place(pipe, GB16, 7_200, 7_200).generate(
        prompt = "a cup", steps = 3, seed = 1, width = 1024, height = 1024
    )
    assert pipe.in_ram == [0, 0]
    got, in_ram = edit(7_200, 7_200)
    assert in_ram == [entries, entries] and torch.equal(got, want)


def test_the_second_card_is_read_on_its_own(monkeypatch):
    from core.inference import diffusion_device

    scopes = []

    class scope:
        def __init__(self, ordinal):
            scopes.append(ordinal)

        def __enter__(self):
            scopes.append("in")

        def __exit__(self, *exc):
            scopes.append("out")

    monkeypatch.setattr(diffusion_device, "diffusion_device_scope", scope)
    card = DeviceMemory("cuda", "cuda", "discrete_vram", 9_000, T4)
    monkeypatch.setattr(
        dm, "reclaimable_snapshot_device_memory", lambda t: (scopes.append(t.device), card)[1]
    )
    primary = DeviceMemory("cuda", "cuda", "discrete_vram", 5_000, T4)
    assert hp._other_card_memory(torch.device("cuda", 1), primary) is card
    assert scopes == [1, "in", "cuda", "out"]
