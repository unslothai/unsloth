# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A request is not refused while the resident denoiser could still stream: FLUX.3 klein on 12 GB refused a 1024 px
edit although the 2048 px edit ran."""

from __future__ import annotations

import inspect
import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion as diff  # noqa: E402
import core.inference.diffusion_memory as dm  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402

_SIZES = tuple(range(512, 2049, 128))
_HINT = "flux.3-klein"
_SWITCH = "UNSLOTH_DIFFUSION_GUARD_STREAM"
_SEED_MIB = 2816  # the reserve of the real 12 GB load


class _Group:
    def __init__(self, card, mib):
        self.card, self.mib, self._unsloth_resident = card, mib, True
        self._unsloth_resident_bytes = mib << 20
        self.held = 0.0  # share that another holder keeps on the card

    def move(self, resident):
        if resident != self._unsloth_resident:
            mib = self.mib - round(self.mib * self.held)
            self.card.free += -mib if resident else mib
            self._unsloth_resident = resident


@pytest.fixture
def load(monkeypatch):
    """A card and a pipeline placed on it as the loader does; the release and the size check are the real ones."""

    def make(total, dit, encoder):
        card = types.SimpleNamespace(total = total, free = total - 560 - dit - encoder)
        pipe = types.SimpleNamespace(components = {})
        for name, mib, count in (("transformer", dit, 44), ("text_encoder", encoder, 236)):
            module = torch.nn.Linear(1, 1)
            module.groups = [_Group(card, mib // count) for _ in range(count)]
            card.free += mib % count
            module._unsloth_resident_room, module._unsloth_resident_device = mib, "cpu"
            pipe.components[name] = module
        pipe._unsloth_measured_reserve = (_SEED_MIB, _HINT, "default")
        pipe._unsloth_phase_seeds = True
        return card, pipe

    def keep(
        module,
        _room,
        _device,
        _logger = None,
        only = None,
    ):
        for group in module.groups:
            if id(group) in (only or ()):
                group.move(True)

    monkeypatch.setattr(dm, "_offload_groups", lambda m: getattr(m, "groups", None))
    monkeypatch.setattr(dm, "_release_group", lambda g: g.move(False))
    monkeypatch.setattr(dm, "_keep_groups_resident", keep)
    monkeypatch.delenv(_SWITCH, raising = False)
    return make


def _edit(
    card,
    pipe,
    size,
    pictures = 1,
    batch = 1,
    streams = True,
):
    """generate()'s order: the priced release, then what the size check still lacks. (action, MiB streamed, undo)"""
    fam = detect_family("black-forest-labs/flux-3-image-klein")
    pixels = diff._guard_condition_pixels(fam, True, pictures - 1, None)

    def kwargs():
        return dict(
            device_memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", card.free, card.total),
            width = size,
            height = size,
            batch_size = batch,
            family = _HINT,
            condition_pixels = pixels,
            vae_tile_side = 1024,
            vae_sliced = True,
            calibrated_placement = True,
            measured_activation = dm.calibrated_image_activation(_HINT, max_speed = False),
            conditioned_denoise_mib = dm.flux3_conditioned_denoise_mib(
                width = size,
                height = size,
                references = pictures,
                batch_size = batch,
                dense = False,
                capability = (8, 6),
            ),
            logger = None,
        )

    before = card.free
    extra = dm.measured_request_extra_mib(
        pipe, width = size, height = size, batch_size = batch, condition_pixels = pixels
    )
    undo = dm.release_resident_groups(pipe, max(extra, 1424)) if extra > 0 else None
    asked = kwargs()
    if streams:
        undo, asked = diff._stream_before_refusal(pipe, undo, asked, kwargs, "cpu", None)
    action = dm.image_activation_verdict(**{k: v for k, v in asked.items() if k != "logger"}).action
    return action, card.free - before, undo


@pytest.mark.parametrize(
    "total, dit, encoder", [(11909, 6144, 1424), (9900, 6144, 0), (7800, 4100, 0)]
)
@pytest.mark.parametrize("pictures", (1, 2))
def test_every_smaller_edit_is_made_when_a_larger_one_is(load, total, dit, encoder, pictures):
    made = []
    for size in _SIZES:
        action, _, undo = _edit(*load(total, dit, encoder), size, pictures)
        made.append(action != dm.ACTIVATION_REFUSE)
        assert undo is None or undo.released_mib > 0
    assert made[-1] and all(made), list(zip(_SIZES, made))


def test_the_reported_edit_was_refused_beside_a_resident_denoiser(load):
    assert _edit(*load(11909, 6144, 1424), 1024, streams = False)[0] == dm.ACTIVATION_REFUSE
    assert _edit(*load(11909, 6144, 1424), 2048, streams = False)[0] != dm.ACTIVATION_REFUSE


@pytest.mark.parametrize("size", _SIZES)
def test_an_admitted_request_streams_nothing_more(load, size):
    action, streamed, _ = _edit(*load(11909, 6144, 1424), size, streams = False)
    if action != dm.ACTIVATION_REFUSE:
        assert _edit(*load(11909, 6144, 1424), size)[1] == streamed


def test_groups_that_free_less_than_they_weigh_stream_until_the_edit_fits(load, monkeypatch):
    """The numbers of an RTX 3060 12 GB: 2221 MiB short, 19 blocks freed 1731 of 2223 MiB, 5 more 455 of 585, refused
    36 MiB short. The rest was joined Q / K / V rows (3 of a block's 13 d^2) that a second holder kept."""
    card, pipe = load(11909, 6144, 1424)
    blocks = [_Group(card, 300) for _ in range(8)] + [_Group(card, 117) for _ in range(32)]
    pipe.components["transformer"].groups = blocks
    for group in blocks:
        group.held = 0.2215
    card.free = 4716 - 1424
    asked = []
    release = diff.release_resident_groups
    monkeypatch.setattr(
        diff,
        "release_resident_groups",
        lambda pipe, need, *a, **k: asked.append(need) or release(pipe, need, *a, **k),
    )
    action, _, undo = _edit(card, pipe, 1024)
    assert action != dm.ACTIVATION_REFUSE, asked
    assert abs(asked[0] - 2221) < 30 and len(asked) == 3 and asked[2] < 117, asked
    before = dm.resident_group_mib(pipe)
    undo()
    assert dm.resident_group_mib(pipe) - before > 25 * 117


def test_nothing_left_to_stream_ends_the_search(load):
    card, pipe = load(11909, 6144, 1424)
    before = card.free
    for group in pipe.components["transformer"].groups:
        group.held = 1.0
    action, _, undo = _edit(card, pipe, 1024)
    undo()
    assert action == dm.ACTIVATION_REFUSE and card.free == before


def test_a_request_that_cannot_fit_is_refused_with_the_weights_in_place(load):
    card, pipe = load(7800, 800, 0)
    card.free -= 4500  # another program
    before = card.free
    action, _, undo = _edit(card, pipe, 2048, 2)
    if undo is not None:
        undo()
    assert action == dm.ACTIVATION_REFUSE
    assert abs(card.free - before) <= 1


def test_the_streamed_groups_come_back(load):
    card, pipe = load(11909, 6144, 1424)
    before = card.free
    action, streamed, undo = _edit(card, pipe, 1024)
    assert action != dm.ACTIVATION_REFUSE and streamed > 1424
    undo()
    assert card.free == before and dm.resident_group_mib(pipe) > 7000


def test_the_denoiser_returns_before_the_encoder(load, monkeypatch):
    """Where the room has shrunk meanwhile, the encoder is the one that stays streamed."""
    card, pipe = load(11909, 6144, 1424)
    encoder = {id(g) for g in pipe.components["text_encoder"].groups}
    undo = _edit(card, pipe, 1024)[2]
    back = []
    move = _Group.move
    monkeypatch.setattr(_Group, "move", lambda g, r: (back.append(id(g) in encoder), move(g, r)))
    undo()
    assert True in back and False in back and back == sorted(back)


def test_a_release_that_fails_ends_the_search(load, monkeypatch):
    card, pipe = load(11909, 6144, 0)
    tries = []

    def broken(group):
        tries.append(group)
        if len(tries) > 8:
            pytest.fail("endless")
        raise RuntimeError("no host memory")

    monkeypatch.setattr(dm, "_release_group", broken)
    assert _edit(card, pipe, 1024)[0] == dm.ACTIVATION_REFUSE


def test_a_failed_reading_of_the_card_puts_the_groups_back(load, monkeypatch):
    card, pipe = load(11909, 6144, 0)
    before = card.free
    monkeypatch.setattr(diff, "_refusal_short_mib", lambda *_: 2000)

    def broken():
        assert card.free > before
        raise RuntimeError("no reading")

    with pytest.raises(RuntimeError, match = "no reading"):
        diff._stream_before_refusal(pipe, None, {}, broken, "cpu", None)
    assert card.free == before


def test_the_switch_keeps_the_refusal(load, monkeypatch):
    monkeypatch.setenv(_SWITCH, "0")
    assert _edit(*load(11909, 6144, 1424), 1024)[0] == dm.ACTIVATION_REFUSE


def test_generate_streams_before_both_refusals():
    src = inspect.getsource(diff.DiffusionBackend)
    ordinary = src.index("verdict = raise_on_image_activation_shortfall(**guard_kwargs)")
    stored = src.index("raise ImageActivationShortfallError(verdict)")
    first = src.index("_stream_before_refusal(")
    assert first < stored < src.index("_stream_before_refusal(", stored) < ordinary
