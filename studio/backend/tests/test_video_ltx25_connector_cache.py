# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5: a clip with the prompt of an earlier clip takes the streamed text connectors' outputs from the prompt cache.
Real (tiny, random) diffusers connectors; "streamed" is a parameter that is not on the input's device."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
connectors_mod = pytest.importorskip("diffusers.pipelines.ltx2.connectors")

import inspect  # noqa: E402

if (
    "per_modality_projections"
    not in inspect.signature(connectors_mod.LTX2TextConnectors.__init__).parameters
):
    pytest.skip("diffusers predates the LTX-2.3 connectors", allow_module_level = True)

from core.inference import diffusion_multistage as MS  # noqa: E402
from core.inference import diffusion_prompt_cache as PC  # noqa: E402
from core.inference import video_lora as VL  # noqa: E402
from core.inference import video_ltx25 as v25  # noqa: E402
from core.inference import video_stream_residency as VR  # noqa: E402

CAPTION, LAYERS, SEQ = 8, 3, 32


def _connectors(seed: int = 0, streamed: bool = True) -> object:
    torch.manual_seed(seed)
    module = connectors_mod.LTX2TextConnectors(
        caption_channels = CAPTION,
        text_proj_in_factor = LAYERS,
        video_connector_num_attention_heads = 2,
        video_connector_attention_head_dim = 4,
        video_connector_num_layers = 1,
        video_connector_num_learnable_registers = 16,
        audio_connector_num_attention_heads = 2,
        audio_connector_attention_head_dim = 4,
        audio_connector_num_layers = 1,
        audio_connector_num_learnable_registers = 16,
        per_modality_projections = True,
        video_hidden_dim = 8,
        audio_hidden_dim = 8,
    ).eval()
    if streamed:
        # Never read by ``forward``: stands for a layer that waits in host RAM.
        module.register_parameter("waits", torch.nn.Parameter(torch.empty(1, device = "meta")))
    module.calls = 0
    inner = type(module).forward

    def forward(*args, **kwargs):
        module.calls += 1
        return inner(module, *args, **kwargs)

    module.forward = forward
    return module


class _Pipe:
    """The two calls diffusers' LTX-2 pipelines make: ``encode_prompt``, then ``self.connectors``."""

    _execution_device = torch.device("cpu")

    def __init__(self, connectors = None):
        self.connectors = _connectors() if connectors is None else connectors
        self.transformer = SimpleNamespace(dtype = torch.float32)
        self.encodes = 0

    def encode_prompt(
        self,
        prompt = None,
        negative_prompt = None,
        do_classifier_free_guidance = True,
        device = None,
        dtype = None,
    ):
        self.encodes += 1

        def one(text):
            texts = [text] if isinstance(text, str) else text
            embeds = torch.zeros(len(texts), SEQ, CAPTION * LAYERS)
            mask = torch.zeros(len(texts), SEQ, dtype = torch.long)
            for row, value in enumerate(texts):
                n = 3 + len(value) % 20
                g = torch.Generator().manual_seed(sum(map(ord, value)))
                embeds[row, -n:] = torch.randn(n, CAPTION * LAYERS, generator = g)
                mask[row, -n:] = 1
            return embeds, mask

        out = one(prompt)
        return (*out, *(one(negative_prompt) if do_classifier_free_guidance else (None, None)))

    def __call__(
        self,
        prompt = "a fox",
        negative = "blurry",
        guidance = False,
        edit = None,
    ):
        pe, pm, ne, nm = self.encode_prompt(
            prompt = prompt,
            negative_prompt = negative,
            do_classifier_free_guidance = guidance,
            device = self._execution_device,
        )
        if guidance:
            pe, pm = torch.cat([ne, pe]), torch.cat([nm, pm])
        if edit is not None:
            edit(pe)
        return self.connectors(pe, pm, padding_side = "left")


def _installed(connectors = None, budget = None) -> _Pipe:
    pipe = _Pipe(connectors)
    assert PC.install(pipe)
    if budget is not None:
        PC.cache_for(pipe).budget = budget
    return pipe


def _render(
    pipe,
    *,
    runner = None,
    stages: int = 2,
    **call,
) -> list:
    """One request; two stages as the distilled recipe, one as the dev and single-stage calls."""
    runner = pipe if runner is None else runner
    with torch.inference_mode():
        if stages == 2:
            with MS.encode_once(runner), v25.reuse_connector_outputs(runner, pipe):
                return [_Pipe.__call__(runner, **call) for _ in range(2)]
        with v25.reuse_connector_outputs(runner, pipe, again = False):
            return [_Pipe.__call__(runner, **call)]


def _reference(connectors = None, **call) -> tuple:
    """What the connectors give without any reuse."""
    with torch.inference_mode():
        return _Pipe(connectors)(**call)


def _equal(got, want) -> bool:
    return len(got) == len(want) and all(
        a.dtype == b.dtype and torch.equal(a, b) for a, b in zip(got, want)
    )


class _ClipPipe(_Pipe):
    """``_Pipe`` with the call Studio's LTX-2.5 render makes, once per stage."""

    vae_spatial_compression_ratio = 32
    vae_temporal_compression_ratio = 8

    def __init__(self):
        super().__init__()
        self.scheduler = SimpleNamespace()
        self.conditioning = []

    def __call__(
        self,
        prompt = None,
        negative_prompt = None,
        width = None,
        height = None,
        num_frames = None,
        num_inference_steps = None,
        sigmas = None,
        guidance_scale = None,
        output_type = None,
        return_dict = True,
        latents = None,
        audio_latents = None,
        noise_scale = None,
        callback_on_step_end = None,
        generator = None,
    ):
        self.conditioning.append(
            _Pipe.__call__(self, prompt, negative_prompt, guidance = guidance_scale > 1)
        )
        return torch.zeros(1, 4, 1, height // 32, width // 32), torch.zeros(1, 4, 8)


class _Upsampler(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, latents):
        return torch.nn.functional.interpolate(latents, scale_factor = (1, 2, 2))


@pytest.mark.parametrize("recipe", ["two-stage", "one-stage", "dev"])
def test_studios_render_runs_the_connectors_once_per_prompt(monkeypatch, recipe):
    """Fails without the cache: a run for each of the four clips."""
    monkeypatch.setenv(v25.TWO_STAGE_ENV, "0" if recipe == "one-stage" else "1")
    pipe = _ClipPipe()
    assert PC.install(pipe)
    guidance = 3.0 if recipe == "dev" else 1.0
    asked = ("a fox", "a fox", "an owl", "a fox")
    runs = []
    for prompt in asked:
        before, pipe.conditioning = pipe.connectors.calls, []
        call = dict(prompt = prompt, negative_prompt = "blurry", guidance_scale = guidance)
        call.update(width = 1280, height = 704, num_frames = 121, num_inference_steps = 8)
        with torch.inference_mode():
            v25.render(pipe, call, dev = recipe == "dev", upsampler = _Upsampler())
        runs.append(pipe.connectors.calls - before)
        assert len(pipe.conditioning) == (2 if recipe == "two-stage" else 1)
        want = _reference(prompt = prompt, guidance = recipe == "dev")
        assert all(_equal(out, want) for out in pipe.conditioning)
    assert runs == [1, 0, 1, 0]


@pytest.mark.parametrize("stages", [2, 1])
def test_the_same_prompt_runs_the_connectors_once_with_the_same_bits(stages):
    pipe = _installed()
    outs = [_render(pipe, stages = stages, prompt = p) for p in ("a fox", "a fox", "an owl", "a fox")]
    assert pipe.connectors.calls == 2
    for prompt, out in zip(("a fox", "a fox", "an owl", "a fox"), outs):
        assert all(_equal(o, _reference(prompt = prompt)) for o in out)


def test_editing_a_clips_outputs_does_not_reach_the_next_clip():
    pipe = _installed()
    for _ in range(3):
        for out in _render(pipe):
            assert _equal(out, _reference())
            with torch.inference_mode():
                for t in out:
                    t.zero_()
    assert pipe.connectors.calls == 1


@pytest.mark.parametrize("stages", [2, 1])
def test_guided_clips_key_on_the_negative_prompt(stages):
    pipe = _installed()
    asked = [("a fox", "blurry"), ("a fox", "blurry"), ("a fox", "dark"), ("a fox", "blurry")]
    seen = []
    for prompt, negative in asked:
        before = pipe.connectors.calls
        for out in _render(pipe, stages = stages, prompt = prompt, negative = negative, guidance = True):
            assert _equal(out, _reference(prompt = prompt, negative = negative, guidance = True))
        seen.append(pipe.connectors.calls - before)
    assert seen[1] == 0 and seen[2] >= 1 and seen[3] == 0
    # The same prompt without guidance is another input.
    assert _equal(_render(pipe, stages = stages)[0], _reference())


def test_a_guided_input_that_is_not_the_encoders_runs():
    """An input changed between the encode and the connectors is never answered from, or stored under, the prompt."""

    def edit(t):
        t[0, -1] += 1

    pipe = _installed()
    changed = _render(pipe, stages = 1, guidance = True, edit = edit)[0]
    assert _equal(changed, _reference(guidance = True, edit = edit))
    assert _equal(_render(pipe, stages = 1, guidance = True)[0], _reference(guidance = True))
    assert _equal(_render(pipe, stages = 1, guidance = True, edit = edit)[0], changed)
    assert pipe.connectors.calls == 3


def test_a_batch_keys_on_all_its_prompts():
    pipe = _installed()
    for prompts, runs in (
        (["a fox", "an owl"], 1),
        (["a fox", "an owl"], 1),
        (["an owl", "a fox"], 2),
    ):
        out = _render(pipe, prompt = prompts)[0]
        assert pipe.connectors.calls == runs
        assert _equal(out, _reference(prompt = prompts))


def test_a_start_picture_pipeline_shares_the_outputs():
    pipe = _installed()
    _render(pipe)
    picture = _Pipe(pipe.connectors)
    picture.encode_prompt = lambda **k: pipe.encode_prompt(**k)
    assert _equal(_render(pipe, runner = picture)[0], _reference())
    assert pipe.connectors.calls == 1


@pytest.mark.parametrize("change", ["connectors", "loras", "baked", "unload"])
def test_another_connector_a_lora_or_unload_runs_them_again(change):
    pipe = _installed()
    _render(pipe)
    want = _connectors()
    if change == "connectors":
        pipe.connectors, want = _connectors(seed = 7), _connectors(seed = 7)
    elif change == "loras":
        setattr(pipe, VL.LORAS_ATTR, (("style", "/a.safetensors", 1.0),))
    elif change == "baked":
        setattr(pipe.connectors, VL.LORAS_BAKED_ATTR, True)
    else:
        PC.release(pipe)
        assert PC.cache_for(pipe).describe()["bytes"] == 0
    before = pipe.connectors.calls
    assert _equal(_render(pipe)[0], _reference(want))
    assert pipe.connectors.calls == before + 1


def test_another_dtype_runs_them_again():
    pipe = _installed()
    encode = _Pipe.encode_prompt
    _render(pipe)

    def encode_bf16(**kwargs):
        return tuple(
            t.to(torch.bfloat16) if t is not None and t.is_floating_point() else t
            for t in encode(pipe, **kwargs)
        )

    pipe.encode_prompt = encode_bf16
    for p in pipe.connectors.parameters():
        p.data = p.data.to(torch.bfloat16)
    out = _render(pipe)[0]
    assert pipe.connectors.calls == 2 and out[0].dtype == torch.bfloat16


@pytest.mark.parametrize("why", ["resident", "switch", "cache_off", "fresh"])
def test_nothing_is_kept_when_it_cannot_help_or_is_off(monkeypatch, why):
    if why == "switch":
        monkeypatch.setenv(v25.CONNECTOR_CACHE_ENV, "0")
    if why == "cache_off":
        monkeypatch.setenv(PC._ENV_ENABLE, "0")
    pipe = _Pipe(_connectors(streamed = why != "resident"))
    PC.install(pipe)
    for _ in range(2):
        if why == "fresh":
            with PC.fresh_encodes():
                out = _render(pipe)
        else:
            out = _render(pipe)
        assert _equal(out[0], _reference())
    assert pipe.connectors.calls == 2


def test_an_error_in_the_cache_only_costs_the_reuse(monkeypatch):
    pipe = _installed()
    _render(pipe)

    def broken(*_a, **_k):
        raise RuntimeError("no room")

    monkeypatch.setattr(PC.cache_for(pipe), "get", broken)
    monkeypatch.setattr(PC.cache_for(pipe), "put", broken)
    pipe.encode_prompt = lambda **k: _Pipe.encode_prompt(pipe, **k)
    assert _equal(_render(pipe)[0], _reference())


def _kept(n: int) -> torch.Tensor:
    return torch.zeros(n, dtype = torch.uint8)


def test_connector_outputs_never_push_out_an_encoder_output():
    cache = PC.PromptCache(budget = 100)
    assert cache.put("text a", _kept(40)) and cache.put("text b", _kept(30))
    assert cache.put("conn a", _kept(20), spare = True)
    # No room beside the encoder outputs once the older connector outputs are gone: refused.
    assert not cache.put("conn big", _kept(31), spare = True)
    assert cache.put("conn b", _kept(20), spare = True)
    assert not cache.contains("conn a") and cache.contains("text a") and cache.contains("text b")
    # An encoder output takes the room back, although the connector output is the newest entry.
    assert cache.put("text c", _kept(30))
    assert [cache.contains(k) for k in ("text a", "text b", "text c", "conn b")] == [
        True,
        True,
        True,
        False,
    ]
    assert cache.bytes == cache.encoder_bytes() == 100
    # Alone, encoder outputs leave oldest first, as before.
    assert cache.put("text d", _kept(30))
    assert not cache.contains("text a") and cache.contains("text b") and cache.bytes == 90
    cache.clear()
    assert cache.put("conn c", _kept(100), spare = True) and cache.encoder_bytes() == 0


class _Card:
    """``torch.cuda`` peak counters of one request."""

    def __init__(self, monkeypatch):
        self.peak = 0
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_a: self.peak << 20)
        monkeypatch.setattr(VR, "_stream_window_pad", lambda _p: 0)

    def arm(self, pipe):
        self.peak = 10
        pipe.transformer._unsloth_video_pending = (1000, 10 << 20, torch.device("cuda", 0))


def test_a_clip_that_skipped_the_connectors_still_records_their_peak(monkeypatch):
    """Else the next new prompt at that size is planned without the card memory its connectors need."""
    card = _Card(monkeypatch)
    pipe = _installed()
    inner = pipe.connectors.forward

    def forward(*args, **kwargs):
        card.peak = max(card.peak, 910)
        return inner(*args, **kwargs)

    pipe.connectors.forward = forward
    recorded = []
    for _ in range(2):
        card.arm(pipe)
        _render(pipe)
        card.peak = max(card.peak, 310)
        VR.prepare_decode(pipe)
        assert pipe.transformer._unsloth_video_pre_extra == 900
        recorded.append(VR.record_request_peak(pipe))
    assert pipe.connectors.calls == 1 and recorded == [900, 900]
    assert pipe.transformer._unsloth_video_skipped_peak is None


def test_a_skipped_peak_nobody_measured_is_not_recorded(monkeypatch):
    card = _Card(monkeypatch)
    pipe = _installed()
    _render(pipe)
    card.arm(pipe)
    _render(pipe)
    assert pipe.connectors.calls == 1 and VR.record_request_peak(pipe) is None


@pytest.mark.parametrize("guidance", [False, True])
def test_a_clip_that_skips_the_connectors_still_offloads_the_text_encoder(guidance):
    """Whole-module offload: the connectors' hook moves the encoder off the card before the denoiser comes."""
    accelerate = pytest.importorskip("accelerate")
    pipe = _installed(_connectors(streamed = False))
    encoder = torch.nn.Linear(1, 1, device = "meta")  # "on the card": not on the CPU
    offloaded = []
    prev = accelerate.hooks.UserCpuOffloadHook(encoder, SimpleNamespace(init_hook = offloaded.append))
    accelerate.cpu_offload_with_hook(pipe.connectors, torch.device("cpu"), prev_module_hook = prev)
    # In a child: accelerate reads the first parameter's device as the module's.
    waits = torch.nn.Parameter(torch.empty(1, device = "meta"))
    list(pipe.connectors.children())[-1].register_parameter("waits", waits)
    for clip in (1, 2):
        out = _render(pipe, stages = 1, guidance = guidance)[0]
        assert _equal(out, _reference(guidance = guidance))
        assert pipe.connectors.calls == 1 and offloaded == [encoder] * clip
    encoder.to_empty(device = "cpu")
    _render(pipe, stages = 1, guidance = guidance)
    assert len(offloaded) == 2


@pytest.mark.parametrize("kind", ["distilled", "dev"])
def test_studios_ltx23_clips_run_the_connectors_once_per_prompt(monkeypatch, kind):
    """LTX-2.0 / 2.3 through ``VideoBackend``: another seed or a start frame skips them, frames and sound the same."""
    import dataclasses
    import sys
    from pathlib import Path

    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent))
    import test_video_batch_ltx25 as base
    import test_video_batch_ltx25_i2v as i2v
    from core.inference.video_families import detect_video_family

    encodes, clips = [], {}
    backend = base._backend(monkeypatch, encodes)
    monkeypatch.setattr(
        base.video_gallery,
        "save",
        lambda mp4, meta, video_id = None: clips.update({video_id: base.pickle.loads(mp4)})
        or {"id": video_id},
    )
    monkeypatch.setattr(base.video_gallery, "record_job_outcome", lambda *a, **k: None)
    pipe = backend._state.pipe
    pipe.scheduler = base._ltx2_modules().scheduler()
    PC.install(pipe)
    pipe.connectors.register_parameter("waits", torch.nn.Parameter(torch.empty(1, device = "meta")))
    calls = []
    pipe.connectors.register_forward_pre_hook(lambda *_a: calls.append("asked"))
    inner = pipe.connectors.forward
    pipe.connectors.forward = lambda *a, **k: calls.append("ran") or inner(*a, **k)
    backend._state = dataclasses.replace(
        backend._state,
        family = detect_video_family("unsloth/LTX-2.3-GGUF"),
        repo_id = "unsloth/LTX-2.3-GGUF",
        gguf_filename = f"ltx-2.3-22b-{kind}-Q4_K_M.gguf",
        variant_id = f"ltx-2.3-22b-{kind}",
        kind = "gguf",
    )
    guided = dict(guidance = 4.0, steps = 4) if kind == "dev" else {}
    fox = dict(guided, prompt = "a fox", negative_prompt = "blurry" if guided else None)
    other = dict(fox, negative_prompt = "dark") if guided else dict(fox, prompt = "an owl")
    plan = [("a", fox, 1), ("b", fox, 2), ("c", other, 3), ("d", dict(fox, first_frame = i2v.RED), 4)]

    def render(tag: str) -> list:
        ran = []
        for name, call, seed in plan:
            calls.clear()
            backend.begin_generate(**{**base._SHAPE, **call}, seed = seed, video_id = tag + name)
            base._wait_idle(backend)
            assert not backend._gen.get("error"), backend._gen
            assert calls.count("asked") == 1
            ran.append(calls.count("ran"))
        return ran

    assert render("on ") == [1, 0, 1, 0]
    monkeypatch.setenv(v25.CONNECTOR_CACHE_ENV, "0")
    assert render("off ") == [1, 1, 1, 1]
    for name, _call, _seed in plan:
        assert all(
            np.array_equal(x, y)
            for x, y in zip(clips["on " + name], clips["off " + name], strict = True)
        )
    assert not np.array_equal(clips["on a"][0], clips["on b"][0])
