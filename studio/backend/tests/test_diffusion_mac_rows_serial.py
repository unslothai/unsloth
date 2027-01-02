# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import dataclasses
import sys
import types
from pathlib import Path

import pytest

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_families as families  # noqa: E402
from test_diffusion_flux2_request_pairs import (  # noqa: E402
    STEPS,
    _render,
    _tiny_engine,
)

FLUX2_ENV = "UNSLOTH_DIFFUSION_FLUX2_ROWS_SERIAL"
QWEN_ENV = "UNSLOTH_DIFFUSION_QWEN21_ROWS_SERIAL"


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for env in (FLUX2_ENV, QWEN_ENV, "UNSLOTH_DIFFUSION_FLUX2_REQUEST_PAIRS"):
        monkeypatch.delenv(env, raising = False)


def _mac(monkeypatch, on_mps = True):
    """A real tiny FLUX.2 Klein behind the real engine; records the rows of every denoiser call."""
    engine, _router = _tiny_engine(monkeypatch, two_cards = False)
    monkeypatch.setattr(D, "_zimage_rows_nvidia", lambda pipe: False)
    monkeypatch.setattr(D, "_denoiser_on_mps", lambda pipe: on_mps, raising = False)
    rows = []
    engine._state.pipe.transformer.register_forward_pre_hook(
        lambda module, args, kwargs: rows.append(int(kwargs["hidden_states"].shape[0])),
        with_kwargs = True,
    )
    return engine, rows


def test_four_klein_pictures_on_a_mac_are_four_calls_with_the_pixels_of_single_ones(monkeypatch):
    import numpy as np
    from core.inference import finished_images

    engine, rows = _mac(monkeypatch)
    assert engine.request_batching()["mode"] == "serial"
    shown = []
    finished = types.SimpleNamespace(
        offer = lambda images, describe: shown.append((len(images), len(rows))),
        lap = lambda: 0.0,
        wait = lambda: None,
    )
    with finished_images.collecting(finished):
        got = _render(engine, seed = 7, batch_size = 4)
    # Each picture is handed out right after its own steps, the first at a quarter.
    assert shown[:3] == [(1, STEPS), (2, 2 * STEPS), (3, 3 * STEPS)]
    assert rows == [1] * (4 * STEPS)
    want = [_render(engine, seed = seed)[0] for seed in (7, 8, 9, 10)]
    assert len(got) == 4 and all(np.array_equal(a, b) for a, b in zip(got, want))


@pytest.mark.parametrize("case", ["not_a_mac", "switched_off", "race_won", "streamed"])
def test_every_other_load_keeps_the_batched_call(monkeypatch, case):
    engine, rows = _mac(monkeypatch, on_mps = case != "not_a_mac")
    if case == "switched_off":
        monkeypatch.setenv(FLUX2_ENV, "0")
    if case in ("race_won", "streamed"):
        mode = {"race_won": "measured", "streamed": "any"}[case]
        monkeypatch.setattr(engine, "request_batching", lambda: {"mode": mode, "reason": "x"})
    _render(engine, seed = 7, batch_size = 4)
    assert rows == [4] * STEPS


def test_guided_models_and_the_reference_cache_pipeline_are_not_covered(monkeypatch):
    engine, _rows = _mac(monkeypatch)
    state = engine._state
    assert engine._flux3_rows_alone(state, 1.0)
    kv = type("Flux2KleinKVPipeline", (), {})()
    kv.config, kv.transformer = state.pipe.config, state.pipe.transformer
    base = types.SimpleNamespace(
        config = types.SimpleNamespace(is_distilled = False), transformer = state.pipe.transformer
    )
    for pipe in (kv, base):
        assert not engine._flux3_rows_alone(dataclasses.replace(state, pipe = pipe), 1.0)


@pytest.mark.parametrize(
    "guidance, env, alone", [(1.0, None, True), (4.0, None, False), (1.0, "0", False)]
)
def test_qwen_image_21_without_guidance_renders_alone_on_a_mac(monkeypatch, guidance, env, alone):
    engine, _rows = _mac(monkeypatch)
    family = next(f for f in families._FAMILIES if f.name == "qwen-image-2.1")
    if env is not None:
        monkeypatch.setenv(QWEN_ENV, env)
    state = dataclasses.replace(engine._state, family = family)
    engine._state = state
    assert engine._flux3_rows_alone(state, guidance) is alone


def _nvidia_int8(monkeypatch, **changes):
    engine, rows = _mac(monkeypatch, on_mps = False)
    monkeypatch.setattr(D, "_zimage_rows_nvidia", lambda pipe: True)
    engine._state = dataclasses.replace(
        engine._state, **{"kind": "pipeline", "transformer_quant": "int8", **changes}
    )
    return engine, rows


def test_four_int8_klein_pictures_on_one_nvidia_card_need_no_graph_of_their_own(monkeypatch):
    import numpy as np

    engine, rows = _nvidia_int8(monkeypatch)
    assert engine.request_batching()["mode"] == "serial"
    got = _render(engine, seed = 7, batch_size = 4)
    assert rows == [1] * (4 * STEPS)
    want = [_render(engine, seed = seed)[0] for seed in (7, 8, 9, 10)]
    assert len(got) == 4 and all(np.array_equal(a, b) for a, b in zip(got, want))


@pytest.mark.parametrize(
    "case", ["not_nvidia", "switched_off", "16_bit", "gguf", "race_won", "streamed", "compiled"]
)
def test_an_int8_klein_load_that_was_not_measured_keeps_the_batched_call(monkeypatch, case):
    changes = {"16_bit": {"transformer_quant": None}, "gguf": {"kind": "gguf"}}.get(case, {})
    engine, rows = _nvidia_int8(monkeypatch, **changes)
    if case == "not_nvidia":
        monkeypatch.setattr(D, "_zimage_rows_nvidia", lambda pipe: False)
    if case == "switched_off":
        monkeypatch.setenv(FLUX2_ENV, "0")
    mode = {"race_won": "measured", "streamed": "any", "compiled": "compiled_sizes"}.get(case)
    if mode:
        monkeypatch.setattr(engine, "request_batching", lambda: {"mode": mode, "reason": "x"})
    _render(engine, seed = 7, batch_size = 4)
    assert rows == [4] * STEPS


def test_the_device_is_read_from_the_denoiser():
    torch = pytest.importorskip("torch")
    pipe = types.SimpleNamespace(transformer = torch.nn.Linear(2, 2))
    assert D._denoiser_on_mps(pipe) is False
    assert D._denoiser_on_mps(types.SimpleNamespace()) is False
    if torch.backends.mps.is_available():
        pipe.transformer.to("mps")
        assert D._denoiser_on_mps(pipe) is True
