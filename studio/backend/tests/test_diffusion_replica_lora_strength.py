# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The engine, the router, PEFT and a tiny random Z-Image pipeline are real; both "cards" are the CPU."""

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
    if padded:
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
    _sweep(engine, GRID[:1], batch_size = 2)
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
    assert not (want[0] == want[pictures]).all()
    engine, pipe, router = _engine(monkeypatch, two_cards = True)
    if pictures == 1:
        sp.note_min_tokens(pipe.transformer, 1)
    got = _sweep(engine, GRID, batch_size = pictures)
    assert router.stats["steps_parallel"] > 0 and router.disabled_reason is None, router.stats
    assert router.stats["replica_rebuilds"] == 0, router.stats
    if pictures == 2:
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
    assert set(router.warm_replica) == warm
    assert all(m.scaling is d for m, d in zip(layers, dicts))
    now = [m.scaling["style"] for m in layers]
    assert all(a is b and a.item() == pytest.approx(0.4) for a, b in zip(held, now))
    engine._apply_loras(engine._state, [], None)
    assert not router.warm_replica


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
    elif why == "norms":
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
    )
    held = lambda: 4_129 if first() is not None else 105  # noqa: E731
    monkeypatch.setattr(router, "_secondary_free_total_mib", lambda: (14_911 - held(), 14_911))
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
        elif why == "announced":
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


FILES = {"style": (1, 4), "other": (2, 4), "small": (3, 2)}


def _with_files(monkeypatch, tmp_path, two_cards):
    """As ``_engine``, with LoRA files, so that another one can take the place of the loaded one."""
    from safetensors.torch import save_file

    engine, pipe, router = _engine(monkeypatch, two_cards = two_cards)
    if two_cards:
        build = router.replica_factory

        def build_apart():
            copy = build()
            for param in copy.parameters():
                param.data = param.data.clone()  # one device: the copy would share them
            return copy

        router.replica_factory = build_apart
    layers = D.lora_slot._layers(pipe.transformer)
    for name, (seed, rank) in FILES.items():
        torch.manual_seed(seed)
        tensors = {}
        for layer, m in layers.items():
            a, b = m.lora_A["style"].weight, m.lora_B["style"].weight
            tensors[f"diffusion_model.{layer}.lora_A.weight"] = torch.randn(rank, a.shape[1]) * 0.3
            tensors[f"diffusion_model.{layer}.lora_B.weight"] = torch.randn(b.shape[0], rank) * 0.3
            tensors[f"diffusion_model.{layer}.alpha"] = torch.tensor(float(rank))
        save_file(tensors, str(tmp_path / f"{name}.safetensors"))
    monkeypatch.setattr(
        engine,
        "_resolve_lora_set",
        lambda specs, **_kw: tuple(
            (n, str(tmp_path / f"{n}.safetensors"), float(w)) for n, w in specs
        ),
    )
    return engine, pipe, router


SWAPS = [[("other", 0.8)], [("other", 0.5)], [("small", 1.0)], [], [("style", 0.8)]]


def _factors(module):
    return {n: m.lora_A["style"].weight.data_ptr() for n, m in D.lora_slot._layers(module).items()}


def test_another_lora_is_written_into_the_copy_too(monkeypatch, tmp_path):
    alone, _pipe, _none = _with_files(monkeypatch, tmp_path, False)
    want = _sweep(alone, SWAPS, batch_size = 2)
    assert not (want[0] == want[4]).all()
    engine, pipe, router = _with_files(monkeypatch, tmp_path, True)
    _sweep(engine, SWAPS[:1], batch_size = 2)
    copy, where = router.replica, _factors(router.replica)
    router.stats["replica_rebuilds"] = 0
    got = []
    for loras in SWAPS:
        pairs = router.stats["pairs_parallel"]
        got += _sweep(engine, [loras], batch_size = 2)
        assert router.stats["pairs_parallel"] > pairs, loras
    assert router.stats["replica_rebuilds"] == 0 and router.replica is copy
    assert _factors(copy) == where and not set(where.values()) & set(
        _factors(pipe.transformer).values()
    )
    _equal(got, want)


@pytest.mark.parametrize("why", ["error", "another shape", "switch"])
def test_a_copy_that_cannot_take_another_lora_is_built_again(monkeypatch, tmp_path, why):
    alone, _pipe, _none = _with_files(monkeypatch, tmp_path, False)
    engine, _pipe, router = _with_files(monkeypatch, tmp_path, True)
    for each in (engine, alone):
        _sweep(each, SWAPS[1:2], batch_size = 2)
    router.stats["replica_rebuilds"] = 0
    if why == "switch":
        monkeypatch.setenv(SWITCH, "0")
    elif why == "another shape":
        layer = _lora_layers(router.replica)[-1]
        layer.lora_A["style"].weight = torch.nn.Parameter(torch.zeros(5, 7))
    else:

        def half(*_args):
            for layer in _lora_layers(router.replica)[:1]:
                layer.lora_B["style"].weight.data.mul_(9.0)
            raise RuntimeError("no memory")

        monkeypatch.setattr(D.lora_slot, "write_copy", half)
    got = _sweep(engine, SWAPS[2:3], batch_size = 2)
    assert router.stats["replica_rebuilds"] == 1 and router.disabled_reason is None
    _equal(got, _sweep(alone, SWAPS[2:3], batch_size = 2))


def test_pairs_go_on_when_the_dropped_copy_still_fills_the_card(monkeypatch):
    # Two cards of 12 GB: 6800 MiB for a copy, and 5289 MiB free until the old one is collected.
    engine, pipe, router = _engine(monkeypatch, two_cards = True)
    _sweep(engine, GRID[:1], batch_size = 2)
    first = _hold_like_a_real_copy(router)
    need = mg.replica_need_mib(pipe.transformer, None)
    monkeypatch.setattr(mg, "replica_need_mib", lambda *_a, **_k: need + 6_800)
    monkeypatch.setattr(mg, "_replica_reserve_mib", lambda *_a, **_k: 0)
    monkeypatch.setattr(
        router,
        "_secondary_free_total_mib",
        lambda: (11_779 if first() is None else 5_289, 12_288),
    )
    gc.collect()
    gc.disable()
    try:
        assert mg.invalidate_cfg_replica(pipe, "the LoRA adapters changed")
        pairs = router.stats["pairs_parallel"]
        _sweep(engine, GRID[:1], batch_size = 2)
    finally:
        gc.enable()
    assert router.stats["pairs_parallel"] > pairs, router.stats
