# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Concurrent FLUX.2 Klein requests on a load with a denoiser copy on a second card share a call two at a time, so each
card renders one image, and one request for several images renders them two at a time the same way, from the first
step on. Every other FLUX.2 load renders as before. CPU only."""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path

import pytest

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_batch_trace as trace  # noqa: E402
from core.inference import diffusion_families as families  # noqa: E402
from core.inference import diffusion_multigpu as mg  # noqa: E402
from core.inference.diffusion_cuda_graph import current_batch_rows  # noqa: E402
from test_image_concurrency import (  # noqa: E402,F401  (fixture)
    _post_while_rendering,
    _waiting,
    studio,
)

KEY = ("layout", 512)
PAIR_KEY = ("flux2 pair", KEY)
PAIRS_ENV = "UNSLOTH_DIFFUSION_FLUX2_REQUEST_PAIRS"


class _Pipe:
    def __init__(self, distilled = True):
        self.config = types.SimpleNamespace(is_distilled = distilled)


class _Router:
    def __init__(self, refusal = None):
        self.refusal = refusal

    def rows_pair_refusal(self):
        return self.refusal


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for env in (PAIRS_ENV, "UNSLOTH_STUDIO_IMAGE_BATCH_MAX"):
        monkeypatch.delenv(env, raising = False)
    trace.reset()
    yield
    trace.reset()


def _engine(
    monkeypatch,
    *,
    name = "flux.2-klein",
    distilled = True,
    router = "ok",
    cache_auto = True,
    steps = 4,
    nvidia = True,
):
    engine = D.DiffusionBackend()
    pipe = _Pipe(distilled)
    engine._state = types.SimpleNamespace(
        family = next(f for f in families._FAMILIES if f.name == name),
        pipe = pipe,
        speed_optims = ("compiled",),
        speed_mode = "default",
        cuda_graphs = (),
        compile_cache_ctx = None,
        offload_policy = "none",
        cache_auto = cache_auto,
        transformer_cache = None,
    )
    if router is not None:
        monkeypatch.setitem(mg._CFG_ROUTERS, pipe, _Router(None if router == "ok" else router))
    monkeypatch.setitem(
        mg._DEFAULT_REQUESTS, pipe, types.SimpleNamespace(steps = steps, guided = False)
    )
    monkeypatch.setattr(D, "coalesce_prompt_key", lambda family, p, prompt: KEY)
    monkeypatch.setattr(D, "_zimage_rows_nvidia", lambda p: nvidia)
    return engine


def test_two_waiting_requests_pair_on_a_two_card_load(monkeypatch):
    engine = _engine(monkeypatch)
    # The rule for the load itself stays "serial": resident weights gain nothing from a shared call on one card.
    assert engine.request_batching()["mode"] == "serial"
    assert engine.coalesce_plan("a fox", False) == (PAIR_KEY, False)
    assert engine.coalesce_plan("a fox", True) == (PAIR_KEY, True)
    assert engine.coalesce_batch_sizes(1024, 1024, guidance = 1.0, steps = 4) == frozenset({2})
    assert engine.coalesce_batch_sizes(1024, 1024) == frozenset({2})
    # A fixed seed keeps its solo render: no verdict admits it into a shared call.
    assert engine.coalesce_seeded_sizes(1024, 1024, 1.0, 1, steps = 4) == frozenset()


@pytest.mark.parametrize(
    "case",
    [
        "one_card",
        "refused",
        "guided_model",
        "kill",
        "step_cache",
        "other_family",
        "batch_max_1",
        "not_nvidia",
    ],
)
def test_every_other_load_renders_each_request_alone(monkeypatch, case):
    kw = {
        "one_card": {"router": None},
        "refused": {"router": "replica needs 9000 MiB, 4000 MiB free on cuda:1"},
        "guided_model": {"distilled": False},
        "step_cache": {"steps": 50},
        "other_family": {"name": "flux.2-dev"},
        "not_nvidia": {"nvidia": False},
    }.get(case, {})
    if case == "step_cache":
        monkeypatch.setattr(D, "_step_cache_couples_rows", lambda state, steps: steps == 50)
    engine = _engine(monkeypatch, **kw)
    if case == "kill":
        monkeypatch.setenv(PAIRS_ENV, "0")
    if case == "batch_max_1":
        monkeypatch.setenv("UNSLOTH_STUDIO_IMAGE_BATCH_MAX", "1")
    else:
        assert engine.coalesce_plan("a fox", False) is None
    assert engine.coalesce_batch_sizes(1024, 1024, guidance = 1.0) == frozenset()


def _status():
    return {
        "loaded": True,
        "repo_id": "unsloth/FLUX.2-klein-4B",
        "family": "flux.2-klein",
        "base_repo": None,
    }


def test_four_users_render_as_two_pairs(studio):  # noqa: F811
    # The pair left out of the first call rejoins before that call takes the slot; it must not render alone.
    app, backend, _saved = studio
    backend.status = _status
    backend.coalesce_plan = lambda prompt, loras: (PAIR_KEY, bool(loras))
    backend.coalesce_batch_sizes = lambda width, height: frozenset({2})
    line = {"queued": False}
    backend.slot_turns_queued = lambda: line["queued"]
    inner = backend.generate
    batch_labels = []

    def generate(**kwargs):
        batch_labels.append(current_batch_rows())
        if not backend.calls:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and not (
                trace.snapshot()["counts"].get("rejoined", 0) >= 2 and _waiting() >= 2
            ):
                time.sleep(0.01)
        try:
            return inner(**kwargs)
        finally:
            line["queued"] = False

    backend.generate = generate

    async def free_the_slot():
        line["queued"] = True

    posts = [
        ("/v1/images/generations", name, {"prompt": f"a {name}", "size": "256x256"})
        for name in ("alice", "bob", "carol", "dave")
    ]
    responses = _post_while_rendering(app, backend, posts, waiting = 4, then = free_the_slot)
    assert [r.status_code for r in responses] == [200] * 4
    assert [len(call["prompts"] or ()) for call in backend.calls] == [2, 2]
    # One user's prompts list to the engine: labelled as a batch of 2, the rows would not go one per card.
    assert batch_labels == [None, None]


# ------------------------------------------------------- one request for several images, on a real (tiny) denoiser

STEPS = 4


def _denoiser():
    torch = pytest.importorskip("torch")
    flux2 = pytest.importorskip("diffusers.models.transformers.transformer_flux2")
    torch.manual_seed(0)
    return flux2.Flux2Transformer2DModel(
        patch_size = 1,
        in_channels = 16,
        num_layers = 1,
        num_single_layers = 1,
        attention_head_dim = 16,
        num_attention_heads = 2,
        joint_attention_dim = 24,
        timestep_guidance_channels = 16,
        mlp_ratio = 2.0,
        axes_dims_rope = (4, 4, 4, 4),
    ).eval()


def _denoise(model, latents, emb):
    """The denoise loop of Flux2KleinPipeline: one call per step, all rows of the pipeline call in it."""
    import torch

    n = latents.shape[0]
    img_ids = torch.zeros(n, latents.shape[1], 4, dtype = torch.long)
    img_ids[:, :, 1] = torch.arange(latents.shape[1]) // 4
    img_ids[:, :, 2] = torch.arange(latents.shape[1]) % 4
    txt_ids = torch.zeros(n, emb.shape[1], 4, dtype = torch.long)
    txt_ids[:, :, 3] = torch.arange(emb.shape[1])
    for i in range(STEPS):
        with torch.no_grad():
            out = model(
                hidden_states = latents,
                encoder_hidden_states = emb,
                timestep = torch.full((n,), 0.9 - 0.2 * i),
                guidance = None,
                img_ids = img_ids,
                txt_ids = txt_ids,
                joint_attention_kwargs = None,
                return_dict = False,
            )[0]
        latents = latents - 0.2 * out
    return latents


def _rows(kwargs):
    return int(kwargs["hidden_states"].shape[0])


def _two_card_load(monkeypatch):
    """A fresh load: the engine, its denoiser behind the real router (both "cards" the CPU), and each card's calls."""
    engine = _engine(monkeypatch, router = None)
    pipe, model = engine._state.pipe, _denoiser()
    pipe.transformer = model
    calls = {"primary": [], "replica": []}

    def replica():
        copy = mg.build_replica(model, "cpu")
        forward = copy.forward

        def counted(*args, **kwargs):
            calls["replica"].append(_rows(kwargs))
            return forward(*args, **kwargs)

        copy.forward = counted
        return copy

    router = mg.CfgParallelRouter(model, primary = "cpu", secondary = "cpu", replica_factory = replica)
    source = router.orig_forward

    def counted_source(*args, **kwargs):
        calls["primary"].append(_rows(kwargs))
        return source(*args, **kwargs)

    router.orig_forward = counted_source
    model.forward = router
    monkeypatch.setitem(mg._CFG_ROUTERS, pipe, router)
    return engine, router, calls


def _request(engine, jobs, latents, emb):
    """generate()'s own plan for these jobs, then one denoise loop per planned call."""
    import torch

    state, model, outs = engine._state, engine._state.pipe.transformer, []
    alone = len(jobs) > 1 and engine._flux3_rows_alone(state, 1.0)
    pairs = alone and engine._flux3_rows_pairs(state, 1.0)
    chunks = D._generation_chunks(
        state.family, jobs, len(jobs), pipe = state.pipe, rows_alone = alone, rows_pairs = pairs
    )
    assert [job for chunk in chunks for job in chunk] == jobs
    at = 0
    for chunk in chunks:
        rows = slice(at, at + len(chunk))
        with mg.flux3_rows_pair_render(state.pipe, pairs and len(chunk) == 2):
            outs.append(_denoise(model, latents[rows], emb[rows]))
        mg.end_cfg_render(state.pipe)
        at += len(chunk)
    return torch.cat(outs, dim = 0)


def _inputs(n):
    import torch

    g = torch.Generator().manual_seed(7)
    jobs = [(("fox", "car", "tree", "coin", "hat")[i], 10 + i) for i in range(n)]
    return jobs, torch.randn(n, 16, 16, generator = g), torch.randn(n, 8, 24, generator = g)


@pytest.mark.parametrize("n", [2, 4])
def test_the_first_request_of_a_load_sends_one_image_to_each_card_from_step_0(monkeypatch, n):
    import torch

    jobs, latents, emb = _inputs(n)
    solo = _denoiser()
    alone = torch.cat([_denoise(solo, latents[i : i + 1], emb[i : i + 1]) for i in range(n)])
    engine, _router, calls = _two_card_load(monkeypatch)
    images = _request(engine, jobs, latents, emb)
    # No call of 4 (step 0) or 2 (every later step): on a fresh compiled load each is one more graph to build.
    assert calls == {"primary": [1] * (STEPS * n // 2), "replica": [1] * (STEPS * n // 2)}
    assert torch.equal(images, alone)


def test_an_odd_image_is_rendered_as_a_single_request():
    pytest.importorskip("torch")
    jobs, _latents, _emb = _inputs(5)
    family = next(f for f in families._FAMILIES if f.name == "flux.2-klein")
    chunks = D._generation_chunks(family, jobs, 5, rows_alone = True, rows_pairs = True)
    assert [len(c) for c in chunks] == [2, 2, 1]


@pytest.mark.parametrize("case", ["switched_off", "refused", "guided_model", "not_nvidia"])
def test_every_other_load_keeps_its_batched_multi_image_call(monkeypatch, case):
    engine = _engine(
        monkeypatch,
        router = "no room" if case == "refused" else "ok",
        distilled = case != "guided_model",
        nvidia = case != "not_nvidia",
    )
    if case == "switched_off":
        monkeypatch.setenv(PAIRS_ENV, "0")
    assert engine._flux3_rows_alone(engine._state, 1.0) is False


def test_a_second_card_too_full_for_the_next_encode_gets_no_copy_and_keeps_the_images(monkeypatch):
    """The text encoder sits on the second card. Room for the copy but not for the next encode beside it: the copy is
    refused before a byte is allocated, and both images still render as single images on the first card."""
    import torch

    jobs, latents, emb = _inputs(2)
    solo = _denoiser()
    alone = torch.cat([_denoise(solo, latents[i : i + 1], emb[i : i + 1]) for i in range(2)])
    engine, router, calls = _two_card_load(monkeypatch)
    router.encoder_card, router.pipe_ref = True, lambda: engine._state.pipe
    need, reserve, encode = 5000, 1000, 1500
    monkeypatch.setattr(mg, "replica_need_mib", lambda *a, **k: need)
    monkeypatch.setattr(mg, "_replica_reserve_mib", lambda free, total: reserve)
    monkeypatch.setattr(mg, "beside_encoder_extra_mib", lambda *a, **k: encode)
    monkeypatch.setattr(
        router, "_secondary_free_total_mib", lambda: (need + reserve + encode // 3, 15109)
    )
    images = _request(engine, jobs, latents, emb)
    assert calls == {"primary": [1] * (2 * STEPS), "replica": []}
    assert f"{encode} MiB more for the next encode" in router.disabled_reason
    assert torch.equal(images, alone)
    assert (
        engine._flux3_rows_alone(engine._state, 1.0) is False
    )  # and the load goes back to its batched call
