# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Concurrent FLUX.2 Klein requests on a load with a denoiser copy on a second card share a call two at a time, so each
card renders one image, and one request for several images renders them two at a time the same way, from the first
step on. Every other FLUX.2 load renders as before. CPU only."""

from __future__ import annotations

import asyncio
import functools
import sys
import threading
import time
import types
from pathlib import Path

import httpx
import pytest

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_batch_trace as trace  # noqa: E402
from core.inference import diffusion_engine_router as engine_router  # noqa: E402
from core.inference import diffusion_families as families  # noqa: E402
from core.inference import diffusion_multigpu as mg  # noqa: E402
from core.inference.diffusion_cuda_graph import current_batch_rows  # noqa: E402
from test_image_concurrency import (  # noqa: E402,F401  (fixture)
    _create,
    _post_while_rendering,
    _until,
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
    def __init__(
        self,
        refusal = None,
        cards = 2,
    ):
        self.refusal = refusal
        self.load_cards = cards

    def rows_pair_refusal(self, tokens = None):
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
    cards = 2,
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
        monkeypatch.setitem(
            mg._CFG_ROUTERS, pipe, _Router(None if router == "ok" else router, cards)
        )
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


STEPS = 4


def _denoiser(joint_attention_dim = 24):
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
        joint_attention_dim = joint_attention_dim,
        timestep_guidance_channels = 16,
        mlp_ratio = 2.0,
        axes_dims_rope = (4, 4, 4, 4),
    ).eval()


def _denoise(model, latents, emb):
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
        state.family, jobs, len(jobs), pipe = state.pipe, rows_alone = alone, any_pairs = pairs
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
    chunks = D._generation_chunks(family, jobs, 5, rows_alone = True, any_pairs = True)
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


def test_the_step_cache_reads_this_requests_steps(monkeypatch):
    engine = _engine(monkeypatch)
    assert engine.coalesce_batch_sizes(1024, 1024, guidance = 1.0, steps = 28) == frozenset()
    assert D._flux2_rows_pairable(engine._state, 1.0, 28) is False
    assert D._flux2_rows_pairable(engine._state, 1.0, 4) is True


def test_three_cards_keep_todays_path(monkeypatch):
    engine = _engine(monkeypatch, cards = 3)
    assert engine.coalesce_plan("a fox", False) is None
    assert engine._flux3_rows_alone(engine._state, 1.0) is False


SIDE = 256
FOX, CAT, OWL = "a red fox", "a secret cat at night under the stars", "an owl"


def _tiny_engine(monkeypatch, *, two_cards):
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    pytest.importorskip("transformers")
    from core.inference import diffusion_prompt_cache as prompt_cache
    from test_diffusion_prompt_cache_rows import _qwen3, _Tokenizer

    def register(self, **kwargs):
        for name, module in kwargs.items():
            self.register_to_config(**{name: (type(module).__module__, type(module).__name__)})
            setattr(self, name, module)

    torch.manual_seed(0)
    vae = diffusers.AutoencoderKLFlux2(
        block_out_channels = (8, 8, 8, 8),
        layers_per_block = 1,
        latent_channels = 4,
        norm_num_groups = 4,
        sample_size = SIDE,
    ).eval()
    model = _denoiser(joint_attention_dim = 96)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(diffusers.DiffusionPipeline, "register_modules", register)
        pipe = diffusers.Flux2KleinPipeline(
            scheduler = diffusers.FlowMatchEulerDiscreteScheduler(),
            vae = vae,
            text_encoder = _qwen3(layers = 28),
            tokenizer = _Tokenizer(),
            transformer = model,
            is_distilled = True,
        )
    prompt_cache.install(pipe, identity = {"family": "flux.2-klein"})
    router = None
    if two_cards:
        router = mg.CfgParallelRouter(
            model,
            primary = "cpu",
            secondary = "cpu",
            replica_factory = lambda: mg.build_replica(model, torch.device("cpu")),
        )
        model.forward = router
        monkeypatch.setitem(mg._CFG_ROUTERS, pipe, router)
        mg.note_default_request(pipe, guided = False, steps = STEPS)
    monkeypatch.setattr(D, "_zimage_rows_nvidia", lambda p: True)
    engine = D.DiffusionBackend()
    family = next(f for f in families._FAMILIES if f.name == "flux.2-klein")
    engine._state = D._LoadState(
        pipe, family, "r/k", "r/k", "cpu", "float32", False, cache_auto = True
    )
    return engine, router


def _render(engine, **kw):
    import numpy as np

    call = {"prompt": FOX, "steps": STEPS, "guidance": 1.0, "width": SIDE, "height": SIDE}
    out = engine.generate(**{**call, "live_preview": False, **kw})
    return [np.asarray(image.convert("RGB")) for image in out["images"]]


def _solo(monkeypatch, jobs):
    engine, _router = _tiny_engine(monkeypatch, two_cards = False)
    return [_render(engine, prompt = p, seed = s)[0] for p, s in jobs]


def _same_picture(a, b):
    # The latents are bit-equal; decoding two at once on the CPU may round a pixel by one.
    return abs(a.astype(int) - b.astype(int)).max() <= 1


def test_a_request_for_three_pictures_is_a_pair_and_a_single(monkeypatch):
    want = _solo(monkeypatch, [(FOX, s) for s in (7, 8, 9)])
    engine, router = _tiny_engine(monkeypatch, two_cards = True)
    done = []
    split = router._sequence_split

    def progress(*args):
        done.append((engine._gen.step, engine._gen.total_steps))
        return split(*args)

    monkeypatch.setattr(router, "_sequence_split", progress)
    got = _render(engine, seed = 7, batch_size = 3)
    assert router.stats["pairs_parallel"] == STEPS and router.disabled_reason is None
    # Only the third picture reaches the token split, and the bar runs on from the pair's steps.
    assert len(done) == STEPS and {total for _step, total in done} == {2 * STEPS}
    assert [step for step, _total in done] == sorted(step for step, _total in done)
    assert done[0][0] >= STEPS
    assert len(got) == 3 and all(_same_picture(a, b) for a, b in zip(got, want))
    assert not _same_picture(want[0], want[1])


def test_each_prompt_of_a_pair_is_encoded_as_in_its_single_render(monkeypatch):
    engine, router = _tiny_engine(monkeypatch, two_cards = True)
    pipe = engine._state.pipe
    sizes = []
    pipe.text_encoder.register_forward_pre_hook(
        lambda module, args, kwargs: sizes.append(int(kwargs["input_ids"].shape[0])),
        with_kwargs = True,
    )
    before = pipe.encode_prompt
    got = _render(engine, prompts = [FOX, CAT], seeds = [7, 8])
    assert router.stats["pairs_parallel"] == STEPS
    assert sizes == [1, 1] and pipe.encode_prompt == before
    want = _solo(monkeypatch, [(FOX, 7), (CAT, 8)])
    assert all(_same_picture(a, b) for a, b in zip(got, want))


def test_a_many_step_request_never_runs_two_rows_through_one_step_cache(monkeypatch):
    engine, router = _tiny_engine(monkeypatch, two_cards = True)
    pairs = []
    render = D.flux3_rows_pair_render
    monkeypatch.setattr(
        D, "flux3_rows_pair_render", lambda p, on: (pairs.append(on), render(p, on))[1]
    )
    assert len(_render(engine, seed = 7, batch_size = 2, steps = 24)) == 2
    assert pairs == [False] and router.stats["rows_alone_steps"] == 0


def test_a_canvas_too_large_for_the_second_card_does_not_pair(monkeypatch):
    engine, router = _tiny_engine(monkeypatch, two_cards = True)
    _render(engine, seed = 7, batch_size = 2)
    assert router.replica is not None
    small = (SIDE, SIDE)
    monkeypatch.setattr(mg, "replica_activation_mib", lambda module, tokens = None: 5000)
    monkeypatch.setattr(router, "_secondary_free_total_mib", lambda: (3000, 15109))
    assert engine.coalesce_batch_sizes(*small, guidance = 1.0, steps = STEPS) == frozenset({2})
    assert engine.coalesce_batch_sizes(2048, 2048, guidance = 1.0, steps = STEPS) == frozenset()
    # The next request of the size the copy was built for still pairs.
    assert router.disabled_reason is None


def _two_users(
    monkeypatch,
    studio,
    on_step = None,
):  # noqa: F811
    """Alice (FOX) and Bob (CAT) wait behind Carol (OWL) and share one call."""
    app, _fake, saved = studio
    engine, router = _tiny_engine(monkeypatch, two_cards = True)
    engine.status = lambda: {
        "loaded": True,
        "repo_id": "r/k",
        "family": "flux.2-klein",
        "base_repo": "r/k",
    }
    monkeypatch.setattr(D, "get_diffusion_backend", lambda: engine)
    monkeypatch.setattr(engine_router, "get_active_diffusion_engine", lambda: engine)
    calls, seen = [], {}
    started, release = threading.Event(), threading.Event()
    paired, resume = threading.Event(), threading.Event()
    generate, run_pair, split = engine.generate, router.run_pair, router._sequence_split

    @functools.wraps(generate)  # the route reads the signature for live_preview
    def spy(**kwargs):
        calls.append((kwargs.get("prompts") or [kwargs["prompt"]], kwargs.get("live_preview")))
        return generate(**kwargs)

    def carol_holds_the_slot(*args):
        started.set()
        assert release.wait(60)
        return split(*args)

    def pair(*args, **kwargs):
        if router.stats["pairs_parallel"] == 1:
            paired.set()
            assert resume.wait(60)
        return run_pair(*args, **kwargs)

    monkeypatch.setattr(engine, "generate", spy)
    monkeypatch.setattr(router, "_sequence_split", carol_holds_the_slot)
    monkeypatch.setattr(router, "run_pair", pair)

    async def run():
        transport = httpx.ASGITransport(app = app)
        async with httpx.AsyncClient(transport = transport, base_url = "http://studio") as client:

            def post(name, prompt):
                return asyncio.ensure_future(
                    client.post(
                        "/api/inference/images/generate",
                        json = _create(prompt, steps = STEPS),
                        headers = {"x-test-account": name},
                        timeout = 120,
                    )
                )

            carol = post("carol", OWL)
            await _until(started.is_set, 60)
            alice = post("alice", FOX)
            await _until(lambda: _waiting() == 1, 60)
            bob = post("bob", CAT)
            await _until(lambda: _waiting() == 2, 60)
            release.set()
            assert (await carol).status_code == 200
            await _until(lambda: paired.is_set() or (alice.done() and bob.done()), 60)
            for name in ("alice", "bob"):
                got = await client.get(
                    "/api/inference/images/generate-progress", headers = {"x-test-account": name}
                )
                seen[name] = got.json()
            if on_step is not None:
                on_step(engine)
            resume.set()
            return await asyncio.gather(alice, bob)

    replies = dict(zip(("alice", "bob"), asyncio.run(run())))
    assert [call[0] for call in calls[:2]] == [[OWL], [FOX, CAT]]
    assert calls[1][1] is False  # no preview: it would show the first row to both
    return replies, {r["account"]: r for r in saved}, [call[0] for call in calls[2:]], seen


def _is_solo_render(monkeypatch, record):
    import numpy as np
    [want] = _solo(monkeypatch, [(record["prompt"], record["seed"])])
    assert _same_picture(np.asarray(record["image"].convert("RGB")), want)


def test_two_users_share_a_pair_and_each_gets_a_solo_picture(monkeypatch, studio):  # noqa: F811
    replies, saved, later, seen = _two_users(monkeypatch, studio)
    assert {k: r.status_code for k, r in replies.items()} == {"alice": 200, "bob": 200}
    assert later == [] and FOX not in replies["bob"].text and CAT not in replies["alice"].text
    assert (saved["alice"]["prompt"], saved["bob"]["prompt"]) == (FOX, CAT)
    for name in ("alice", "bob"):
        assert seen[name]["active"] is True and not seen[name].get("preview")
        _is_solo_render(monkeypatch, saved[name])


def test_a_pair_is_budgeted_and_recorded_as_single_images(monkeypatch, studio):  # noqa: F811
    guarded, peaks = [], []
    guard, record = D._activation_guard_batch, D._record_peak_probe

    def spy_guard(chunks):
        guarded.append(max(len(chunk) for chunk in chunks))
        return guard(chunks)

    def spy_record(*args, **kwargs):
        peaks.append(kwargs["batch_size"])
        return record(*args, **kwargs)

    monkeypatch.setattr(D, "_activation_guard_batch", spy_guard)
    monkeypatch.setattr(D, "_record_peak_probe", spy_record)
    replies, *_ = _two_users(monkeypatch, studio)
    assert {r.status_code for r in replies.values()} == {200}
    assert guarded == [1] and peaks == [1, 1]  # Carol's own call, then the pair


@pytest.mark.parametrize("stoppers", [("alice",), ("bob",), ("alice", "bob")])
def test_a_stop_during_a_pair_ends_only_its_own_request(monkeypatch, studio, stoppers):  # noqa: F811
    def stop(engine):
        for name in stoppers:
            engine.cancel_generate(expected_account = name)

    replies, saved, later, _seen = _two_users(monkeypatch, studio, on_step = stop)
    want = {name: 409 if name in stoppers else 200 for name in ("alice", "bob")}
    assert {k: r.status_code for k, r in replies.items()} == want, [
        r.text for r in replies.values()
    ]
    assert set(saved) == {"carol", *(name for name, code in want.items() if code == 200)}
    # Alice leads the call: her Stop ends it, and Bob's picture renders again alone.
    assert later == ([[CAT]] if stoppers == ("alice",) else [])


@pytest.mark.parametrize("error", [ValueError, RuntimeError])
@pytest.mark.parametrize("bad, other", [("alice", "bob"), ("bob", "alice")])
def test_one_failing_request_of_a_pair_leaves_the_other_picture(
    monkeypatch,
    studio,  # noqa: F811
    bad,
    other,
    error,
):
    from test_diffusion_prompt_cache_rows import _Tokenizer

    prompts = {"alice": FOX, "bob": CAT}
    call = _Tokenizer.__call__

    def tokenize(self, text, *args, **kwargs):
        if prompts[bad] in str(text):
            raise error("this prompt cannot be encoded")
        return call(self, text, *args, **kwargs)

    monkeypatch.setattr(_Tokenizer, "__call__", tokenize)
    replies, saved, later, _seen = _two_users(monkeypatch, studio)
    assert replies[other].status_code == 200 and replies[bad].status_code >= 400
    assert set(saved) == {"carol", other} and saved[other]["prompt"] == prompts[other]
    assert sorted(later) == sorted([[FOX], [CAT]])
