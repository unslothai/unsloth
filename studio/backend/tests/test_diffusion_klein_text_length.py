# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A FLUX.2 klein prompt over 512 tokens keeps its end, up to 1024 tokens; a shorter one renders as before."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from core.inference import diffusion_text_length as lengths
from test_diffusion_zimage_text_length import _tokenizer

KLEIN = "flux.2-klein"
SWITCH = "UNSLOTH_FLUX2_KLEIN_LONG_PROMPTS"
PARAMS = {"max_sequence_length": None}
LONG = "red " * 600


@pytest.fixture(autouse = True)
def _default_switch(monkeypatch):
    monkeypatch.delenv(SWITCH, raising = False)


@pytest.mark.parametrize(
    "tokens, expected",
    [(3, None), (512, None), (513, 544), (576, 576), (1000, 1024), (1024, 1024), (3000, 1024)],
)
def test_window_grows_only_for_a_longer_prompt(tokens, expected):
    pipe = SimpleNamespace(tokenizer = _tokenizer())
    call = {"prompt": "blue " * (tokens - 2)}
    assert lengths.klein_kwarg(KLEIN, pipe, PARAMS, call) == expected


def test_what_keeps_the_pipeline_default(monkeypatch):
    pipe = SimpleNamespace(tokenizer = _tokenizer())
    call = {"prompt": ["blue", LONG]}
    assert lengths.klein_kwarg(KLEIN, pipe, PARAMS, call) == 608
    assert lengths.klein_kwarg("flux.2-dev", pipe, PARAMS, call) is None
    assert lengths.klein_kwarg(KLEIN, pipe, {}, call) is None
    assert lengths.klein_kwarg(KLEIN, pipe, PARAMS, {**call, "max_sequence_length": 77}) is None
    assert lengths.klein_kwarg(KLEIN, SimpleNamespace(), PARAMS, call) is None
    assert lengths.klein_kwarg(KLEIN, pipe, PARAMS, {"prompt_embeds": object()}) is None
    monkeypatch.setenv(SWITCH, "0")
    assert lengths.klein_kwarg(KLEIN, pipe, PARAMS, call) is None


def test_only_prompts_of_one_window_share_a_call(monkeypatch):
    pipe = SimpleNamespace(tokenizer = _tokenizer())
    short = [("blue", 1), ("red", 2)]
    long = [(LONG, 3), ("blue " * 590, 4)]
    runs = lengths.klein_length_runs
    assert runs(KLEIN, pipe, short) == [short]
    assert runs(KLEIN, pipe, long) == [long]
    assert runs(KLEIN, pipe, short + long + short) == [short, long, short]
    assert runs("z-image", pipe, short + long) == [short + long]
    monkeypatch.setenv(SWITCH, "0")
    assert runs(KLEIN, pipe, short + long) == [short + long]


@pytest.fixture(scope = "module")
def backend():
    pytest.importorskip("torch")
    pytest.importorskip("diffusers", minversion = "0.42")
    from test_image_stop_scope import _backend, _flux2_klein

    pipe = _flux2_klein()
    pipe.tokenizer = _tokenizer()
    pipe.set_progress_bar_config(disable = True)
    return _backend(KLEIN, pipe)


def _render(backend, prompts, **kwargs):
    seen = []

    def observe(_module, _args, kw):
        seen.append(kw["input_ids"].tolist())

    hook = backend._state.pipe.text_encoder.register_forward_pre_hook(observe, with_kwargs = True)
    size = {"width": 256, "height": 256, "steps": 2, "guidance": 1.0, **kwargs}
    try:
        result = backend.generate(
            prompt = prompts[0], prompts = prompts, seeds = [98] * len(prompts), **size
        )
    finally:
        hook.remove()
    return [im.tobytes() for im in result["images"]], seen


def test_backend_encodes_the_end_of_a_long_prompt(backend):
    (red,), seen_red = _render(backend, ["blue " * 520 + "red"])
    (blue,), seen_blue = _render(backend, ["blue " * 520 + "blue"])
    assert [len(batch[0]) for batch in seen_red + seen_blue] == [544, 544]
    assert (seen_red[0][0][521], seen_blue[0][0][521]) == (3, 2)
    assert red != blue
    _, seen_short = _render(backend, ["blue"])
    assert [len(batch[0]) for batch in seen_short] == [512]


def test_a_long_prompt_leaves_the_other_pictures_of_the_request_alone(backend):
    prompts = ["blue", LONG, "red"]
    together, _ = _render(backend, prompts)
    alone = [_render(backend, [prompt])[0][0] for prompt in prompts]
    assert together == alone


def test_a_long_prompt_leaves_the_step_graphs_to_the_usual_length(backend, monkeypatch):
    seen = []
    handle = SimpleNamespace(set_bypass = seen.append)
    monkeypatch.setattr(backend, "_state", replace(backend._state, cuda_graphs = (handle,)))
    _render(backend, [LONG])
    assert seen == [True, False]
    seen.clear()
    _render(backend, ["blue"])
    assert seen == [False]
