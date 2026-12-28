# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Two cards, an INT8 load with a LoRA: another strength reaches the copy on the second card without building it again.
The engine, the router, PEFT and a tiny random Z-Image pipeline are real; both "cards" are the CPU."""

from __future__ import annotations

import contextlib
import gc
import sys
import types
import weakref
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
pytest.importorskip("diffusers.models.transformers.transformer_z_image")

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_multigpu as mg  # noqa: E402
from core.inference import diffusion_sequence_parallel as sp  # noqa: E402
from core.inference.diffusion_quant_pad import PadToMinM  # noqa: E402
from test_diffusion_zimage_rows_pairs import (  # noqa: E402,F401  (fixture)
    _backend,
    _clean,
    _equal,
    _render,
)

SWITCH = "UNSLOTH_DIFFUSION_REPLICA_LORA_SCALES"
PATHS = {"style": "/loras/style.safetensors", "ink": "/loras/ink.safetensors"}


@pytest.fixture(autouse = True)
def _default_switch(monkeypatch):
    monkeypatch.delenv(SWITCH, raising = False)


def _lora_layers(module):
    return [m for m in module.modules() if isinstance(m.__dict__.get("scaling"), dict)]


def _engine(
    monkeypatch,
    *,
    two_cards,
    names = ("style",),
    padded = False,
):
    """A load that baked ``names`` at 0.8, as ``load_pipeline`` leaves it: adapters attached, scales pinned."""
    engine, pipe, router = _backend(monkeypatch, two_cards = two_cards)
    dit = pipe.transformer
    for i, name in enumerate(names):
        torch.manual_seed(100 + i)
        config = peft.LoraConfig(
            r = 4, lora_alpha = 4, target_modules = ["to_q", "to_k", "to_v"], init_lora_weights = False
        )
        peft.inject_adapter_in_model(config, dit, adapter_name = name)
    layers = _lora_layers(dit)
    assert layers
    for layer in layers:
        layer.set_adapter(list(names))
        for name in names:
            layer.set_scale(name, 0.8)
    if padded:  # as an INT8 load on NVIDIA wraps its small layers
        parents = [m for m in dit.modules() if getattr(m, "to_q", None) in layers]
        assert parents
        for parent in parents:
            parent.to_q = PadToMinM(parent.to_q)
    dit.requires_grad_(False)
    pipe._unsloth_loras = tuple((n, PATHS[n], 0.8) for n in names)
    pipe._unsloth_loras_baked = True
    object.__setattr__(engine._state, "transformer_quant", "int8")
    assert D._pin_baked_lora_scales(pipe, torch.device("cpu")) == len(layers) * len(names)
    monkeypatch.setattr(
        engine,
        "_resolve_lora_set",
        lambda specs, **_kw: tuple((n, PATHS[n], float(w)) for n, w in specs),
    )
    return engine, pipe, router


def test_the_copy_holds_scales_of_its_own_that_can_be_written(monkeypatch):
    engine, pipe, router = _engine(monkeypatch, two_cards = True)
    _sweep(engine, GRID[:1], batch_size = 2)  # built at the first step, inside inference mode
    for mine, first in zip(_lora_layers(router.replica), _lora_layers(pipe.transformer)):
        assert not mine.scaling["style"].is_inference()
        assert mine.scaling["style"].data_ptr() != first.scaling["style"].data_ptr()


def _sweep(engine, strengths, **call):
    out = []
    for loras in strengths:
        out += _render(engine, seed = 5, loras = loras, **call)
    return out


GRID = [[("style", w)] for w in (0.8, 0.4, 1.0, 0.8)]


@pytest.mark.parametrize("pictures", [1, 2])
def test_a_strength_grid_builds_the_second_card_copy_once(monkeypatch, pictures):
    alone, _pipe, _none = _engine(monkeypatch, two_cards = False)
    want = _sweep(alone, GRID, batch_size = pictures)
    assert not (want[0] == want[pictures]).all()  # the strength shows in the picture
    engine, pipe, router = _engine(monkeypatch, two_cards = True)
    if pictures == 1:
        sp.note_min_tokens(
            pipe.transformer, 1
        )  # a tiny picture splits its steps by tokens like a large one
    got = _sweep(engine, GRID, batch_size = pictures)
    assert router.stats["steps_parallel"] > 0 and router.disabled_reason is None, router.stats
    assert router.stats["replica_rebuilds"] == 0, router.stats
    if pictures == 2:  # one whole picture per card: the one-card pixels
        _equal(got, want)
    else:
        assert max(int(abs(a.astype(int) - b.astype(int)).max()) for a, b in zip(got, want)) <= 2


def test_a_padded_int8_layer_follows_too(monkeypatch):
    alone, _pipe, _none = _engine(monkeypatch, two_cards = False, padded = True)
    want = _sweep(alone, GRID, batch_size = 2)
    engine, _pipe, router = _engine(monkeypatch, two_cards = True, padded = True)
    got = _sweep(engine, GRID, batch_size = 2)
    assert router.stats["pairs_parallel"] > 0
    assert router.stats["replica_rebuilds"] == 0, router.stats
    _equal(got, want)


def test_off_and_on_again_keeps_the_copy(monkeypatch):
    steps = [[("style", 0.8)], [], [("style", 0.8)]]
    alone, _pipe, _none = _engine(monkeypatch, two_cards = False)
    want = _sweep(alone, steps, batch_size = 2)
    engine, _pipe, router = _engine(monkeypatch, two_cards = True)
    got = _sweep(engine, steps, batch_size = 2)
    assert router.stats["pairs_parallel"] > 0
    assert router.stats["replica_rebuilds"] == 0, router.stats
    _equal(got, want)


def test_two_loras_keep_their_own_strengths_on_both_cards(monkeypatch):
    names = ("style", "ink")
    steps = [
        [("style", 0.8), ("ink", 0.8)],
        [("style", 0.2), ("ink", 1.0)],
        [("ink", 0.6)],
    ]
    alone, _pipe, _none = _engine(monkeypatch, two_cards = False, names = names)
    want = _sweep(alone, steps, batch_size = 2)
    engine, _pipe, router = _engine(monkeypatch, two_cards = True, names = names)
    got = _sweep(engine, steps, batch_size = 2)
    assert router.stats["replica_rebuilds"] == 0, router.stats
    _equal(got, want)


def test_the_compiled_calls_stay_warm_for_a_new_strength_only(monkeypatch):
    engine, _pipe, router = _engine(monkeypatch, two_cards = True)
    _sweep(engine, GRID[:1], batch_size = 2)
    warm = set(router.warm_replica)
    layers = _lora_layers(router.replica)
    dicts, held = [m.scaling for m in layers], [m.scaling["style"] for m in layers]
    assert warm and held
    engine._apply_loras(engine._state, [("style", 0.4)], None)
    assert set(router.warm_replica) == warm  # a tensor's value is no compile guard
    # Written in place: the INT8 kernels of the copy read these very tensors (views of one, with LoRA columns).
    assert all(m.scaling is d for m, d in zip(layers, dicts))
    now = [m.scaling["style"] for m in layers]
    assert all(a is b and a.item() == pytest.approx(0.4) for a, b in zip(held, now))
    engine._apply_loras(engine._state, [], None)
    assert not router.warm_replica  # the layers' off flag is one


@pytest.mark.parametrize(
    "why", ["switch", "copy out of date", "scale is no tensor", "lokr", "norms"]
)
def test_a_copy_that_cannot_follow_is_built_again(monkeypatch, why):
    alone, _pipe, _none = _engine(monkeypatch, two_cards = False)
    engine, pipe, router = _engine(monkeypatch, two_cards = True)
    _sweep(engine, GRID[:1], batch_size = 2)
    _sweep(alone, GRID[:1], batch_size = 2)
    if why == "switch":
        monkeypatch.setenv(SWITCH, "0")
    elif why == "copy out of date":
        for each in (engine, alone):
            weight = _lora_layers(each._state.pipe.transformer)[0].lora_B["style"].weight
            with torch.no_grad():
                weight.mul_(3.0)
    elif why == "lokr":
        monkeypatch.setattr(D.lora_files, "kron_names", lambda _pipe: ("lokr",))
    elif why == "norms":  # the LoRA changes a norm as well, by its strength
        for each in (engine, alone):
            dit = each._state.pipe.transformer
            name = next(n for n, _p in dit.named_parameters() if "norm" in n)
            change = torch.full_like(dit.get_parameter(name), 0.5)
            D.lora_changes.attach(each._state.pipe, "style", {name: change})
            D.lora_changes.set_weights(each._state.pipe, {"style": 0.8})
        _equal(
            _sweep(engine, GRID[:1], batch_size = 2),
            _sweep(alone, GRID[:1], batch_size = 2),
        )
        router.stats["replica_rebuilds"] = 0
    else:
        _lora_layers(router.replica)[-1].scaling["style"] = 0.8
    got = _sweep(engine, GRID[1:2], batch_size = 2)
    assert router.stats["replica_rebuilds"] == 1, router.stats
    _equal(got, _sweep(alone, GRID[1:2], batch_size = 2))


def _hold_like_a_real_copy(router):
    """The INT8 kernels point back at their modules, so only a full collection frees a dropped copy."""
    block = _lora_layers(router.replica)[0]
    block.kernel = types.MethodType(lambda _self: None, block)
    return weakref.ref(block)


@pytest.mark.parametrize("why", ["strength", "weights", "announced"])
def test_a_rebuilt_copy_does_not_count_the_dropped_one_as_another_program(monkeypatch, why):
    monkeypatch.setenv(SWITCH, "0")
    engine, pipe, router = _engine(monkeypatch, two_cards = True)
    _sweep(engine, GRID[:1], batch_size = 2)
    first = _hold_like_a_real_copy(router)
    router.automatic_idle_only, router.secondary = (
        True,
        torch.device("cpu", 0),
    )  # a card has a number
    held = lambda: 4_129 if first() is not None else 105  # noqa: E731
    monkeypatch.setattr(router, "_secondary_free_total_mib", lambda: (14_911 - held(), 14_911))
    # Two T4: 0% busy before the dropped copy's memory is given back, 88 to 99% right after it.
    freed = []
    free_dropped = router.free_dropped
    monkeypatch.setattr(router, "free_dropped", lambda: (freed.append(1), free_dropped()))
    monkeypatch.setattr(mg, "_smi_util_pct", lambda _ordinal: 88.0 if freed else 0.0)
    gc.collect()
    gc.disable()
    try:
        if why == "weights":
            with torch.no_grad():
                _lora_layers(pipe.transformer)[0].lora_B["style"].weight.mul_(3.0)
        elif why == "announced":  # what every other LoRA change calls
            assert mg.invalidate_cfg_replica(pipe, "the LoRA adapters changed")
        _sweep(engine, GRID[1:2] if why == "strength" else GRID[:1], batch_size = 2)
    finally:
        gc.enable()
    assert router.disabled_reason is None, router.disabled_reason
    assert router.replica is not None and router.stats["replica_rebuilds"] == 1


def _out_of_memory(*_args, **_kwargs):
    raise torch.cuda.OutOfMemoryError("CUDA out of memory")


@pytest.mark.parametrize("how", ["split call", "built at load"])
def test_after_a_failure_the_next_build_finds_the_card_free(monkeypatch, how):
    engine, pipe, router = _engine(monkeypatch, two_cards = True)
    build, copies = router.replica_factory, []

    def half_built():
        router.replica = build()
        copies.append(_hold_like_a_real_copy(router))
        router.replica = None
        _out_of_memory()

    gc.collect()
    gc.disable()
    try:
        if how == "split call":
            sp.note_min_tokens(pipe.transformer, 1)
            _sweep(engine, GRID[:1])
            copies.append(_hold_like_a_real_copy(router))
            _lora_layers(router.replica)[0].forward = _out_of_memory
            _sweep(engine, GRID[:1])
            assert router.sequence_split_off and router.replica is None
        else:
            router.replica_factory = half_built
            assert "out of memory" in router._build_replica(None, at_load = True)
            router.replica_factory = build
        router.automatic_idle_only, router.secondary = True, torch.device("cpu", 0)
        monkeypatch.setattr(mg, "_smi_util_pct", lambda _ordinal: 0.0)
        monkeypatch.setattr(
            router,
            "_secondary_free_total_mib",
            lambda: (14_911 - (105 if copies[0]() is None else 4_129), 14_911),
        )
        _sweep(engine, GRID[:1], batch_size = 2)
    finally:
        gc.enable()
    assert router.disabled_reason is None, router.disabled_reason
    assert router.replica is not None


@pytest.mark.parametrize("how", ["compiled", "another model", "failed", "hooks"])
def test_a_copy_that_is_given_up_leaves_the_card(monkeypatch, how):
    engine, pipe, router = _engine(monkeypatch, two_cards = True)
    _sweep(engine, GRID[:1], batch_size = 2)
    first = _hold_like_a_real_copy(router)
    router.secondary = torch.device("cuda", 1)
    monkeypatch.setattr(mg, "_empty_cache_synced", lambda: None)
    monkeypatch.setattr(mg, "_device_context", lambda _card: contextlib.nullcontext())
    monkeypatch.setattr(mg, "_card_mib", lambda _card: (0, 0, 0))
    gc.collect()
    gc.disable()
    try:
        if how == "compiled":
            mg.note_default_request(pipe, guided = False, steps = 2)
            assert mg.release_sequence_split_replica(pipe, "compiled")
        elif how == "another model":
            assert mg.release_idle_copy(pipe, "a chat model", lambda _card: True)
        elif how == "hooks":
            router.disable("denoiser gained hooks after the replica was built (test)")
        else:
            try:
                router.replica.apply(_out_of_memory)
            except torch.cuda.OutOfMemoryError as exc:
                router.disable(f"replica call failed: {exc}")
            mg.end_cfg_render(pipe)
        assert first() is None
    finally:
        gc.enable()
