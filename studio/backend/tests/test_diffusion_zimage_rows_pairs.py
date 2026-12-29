# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import base64
import io
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
pytest.importorskip("diffusers.models.transformers.transformer_z_image")

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_attention as attention  # noqa: E402
from core.inference import diffusion_cuda_graph as cg  # noqa: E402
from core.inference import diffusion_dynamic_text as dynamic_text  # noqa: E402
from core.inference import diffusion_engine_router as engine_router  # noqa: E402
from core.inference import diffusion_families as families  # noqa: E402
from core.inference import diffusion_int8_fused as int8_fused  # noqa: E402
from core.inference import diffusion_multigpu as mg  # noqa: E402
from core.inference import diffusion_prompt_cache as prompt_cache  # noqa: E402
from core.inference import diffusion_step_skip as step_skip  # noqa: E402
from core.inference import diffusion_zimage_cfg_split as zs  # noqa: E402
from test_diffusion_prompt_cache_rows import _qwen3, _Tokenizer  # noqa: E402
from test_diffusion_zimage_cfg_split import _CONFIG  # noqa: E402
from test_image_concurrency import (  # noqa: E402,F401  (fixture)
    _create,
    _post_while_rendering,
    _until,
    _waiting,
    studio,
)

SIDE = 256
STEPS = 3
PAIRS_ENV = "UNSLOTH_DIFFUSION_ZIMAGE_ROWS_PAIRS"


def _family():
    return next(f for f in families._FAMILIES if f.name == "z-image")


def _pipe():
    torch.manual_seed(0)
    vae = diffusers.AutoencoderKL(
        in_channels = 3,
        out_channels = 3,
        latent_channels = 16,
        block_out_channels = (8, 8, 8, 8),
        down_block_types = ("DownEncoderBlock2D",) * 4,
        up_block_types = ("UpDecoderBlock2D",) * 4,
        layers_per_block = 1,
        norm_num_groups = 4,
        scaling_factor = 0.36,
        shift_factor = 0.11,
        use_quant_conv = False,
        use_post_quant_conv = False,
    ).eval()
    transformer = diffusers.ZImageTransformer2DModel(**{**_CONFIG, "cap_feat_dim": 32}).eval()
    scheduler = diffusers.FlowMatchEulerDiscreteScheduler(shift = 3.0)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(diffusers.DiffusionPipeline, "register_modules", _register_modules, raising = True)
        return diffusers.ZImagePipeline(
            scheduler = scheduler,
            vae = vae,
            text_encoder = _qwen3(causal = False),
            tokenizer = _Tokenizer(),
            transformer = transformer,
        )


def _register_modules(self, **kwargs):
    for name, module in kwargs.items():
        self.register_to_config(**{name: (type(module).__module__, type(module).__name__)})
        setattr(self, name, module)


def _backend(monkeypatch, *, two_cards):
    pipe = _pipe()
    prompt_cache.install(pipe, identity = {"family": "z-image"})
    router = None
    if two_cards:
        router = mg.CfgParallelRouter(
            pipe.transformer,
            primary = "cpu",
            secondary = "cpu",
            replica_factory = lambda: mg.build_replica(pipe.transformer, torch.device("cpu")),
        )
        pipe.transformer.forward = router
        pipe.transformer._unsloth_cfg_router = router
        mg._CFG_ROUTERS[pipe] = router
        mg.note_default_request(pipe, guided = False, steps = STEPS)
    zs.install_zimage_cfg_split(pipe, offload_policy = "none", compiled_only = True)
    backend = D.DiffusionBackend()
    # cache_auto: a default load may switch the step cache on at any step count.
    backend._state = D._LoadState(
        pipe, _family(), "r/z", "r/z", "cpu", "float32", False, cache_auto = True
    )
    return backend, pipe, router


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for env in (PAIRS_ENV, D.ZIMAGE_ROWS_SERIAL_ENV, mg.BATCH_SPLIT_ENV, zs.ZIMAGE_CFG_SPLIT_ENV):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setattr(D, "_zimage_rows_nvidia", lambda pipe: True)
    yield
    zs.uninstall_zimage_cfg_split()


def _pixels(result):
    import numpy as np
    from PIL import Image

    out = []
    for image in result["images"]:
        if isinstance(image, dict):
            image = image.get("b64_json") or image.get("image")
        if isinstance(image, str):
            image = Image.open(io.BytesIO(base64.b64decode(image.split(",")[-1])))
        out.append(np.asarray(image.convert("RGB")))
    return out


def _render(backend, **kw):
    call = {"prompt": "a red fox", "steps": STEPS, "guidance": 0.0, "width": SIDE, "height": SIDE}
    return _pixels(backend.generate(**{**call, "live_preview": False, **kw}))


def _solo(monkeypatch, jobs):
    backend, _pipe_, _router = _backend(monkeypatch, two_cards = False)
    return [_render(backend, prompt = p, seed = s)[0] for p, s in jobs]


def _equal(got, want):
    assert len(got) == len(want)
    worst = [int(abs(a.astype(int) - b.astype(int)).max()) for a, b in zip(got, want)]
    assert not any(worst), worst


def test_a_four_image_request_runs_one_whole_image_per_card(monkeypatch):
    want = _solo(monkeypatch, [("a red fox", s) for s in (7, 8, 9, 10)])
    assert not (want[0] == want[1]).all()
    backend, pipe, router = _backend(monkeypatch, two_cards = True)
    got = _render(backend, seed = 7, batch_size = 4)
    assert router.stats["pairs_parallel"] == 2 * STEPS, router.stats
    assert router.stats["sequence_splits"] == 0
    assert router.disabled_reason is None
    _equal(got, want)
    assert zs.zimage_cfg_split_status(pipe)["rows_paired"] == 2 * STEPS
    assert zs._ROWS_PAIR_ATTR not in pipe.transformer.__dict__
    assert zs._SAMPLES_ATTR not in pipe.transformer.__dict__
    assert pipe.vae.use_slicing is False


def test_a_pair_is_recorded_as_single_images(monkeypatch):
    peaks, shapes = [], []
    monkeypatch.setattr(D, "_record_peak_probe", lambda *a, **kw: peaks.append(kw["batch_size"]))
    monkeypatch.setattr(
        D.compile_cache, "register_shape", lambda ctx, shape, static: shapes.append(shape)
    )
    backend, _pipe_, router = _backend(monkeypatch, two_cards = True)
    _render(backend, batch_size = 2, seed = 5)
    assert router.stats["pairs_parallel"] == STEPS
    # each card held one image: a peak stored for two would under-size a later larger render
    assert peaks == [1] and shapes == [(SIDE, SIDE, 1)]


@pytest.mark.parametrize(
    "cache", [{}, {"UNSLOTH_DIFFUSION_PROMPT_CACHE": "0"}, {prompt_cache._ENV_ROWS: "0"}]
)
def test_prompts_of_different_lengths_pair_and_each_is_its_solo_render(monkeypatch, cache):
    for name, value in cache.items():
        monkeypatch.setenv(name, value)
    jobs = [("a red fox", 3), ("a castle at night under the stars by a lake", 4)]
    want = _solo(monkeypatch, jobs)
    backend, pipe, router = _backend(monkeypatch, two_cards = True)
    encodes = []
    encoder = pipe.text_encoder.forward
    pipe.text_encoder.forward = lambda *a, **k: (
        encodes.append(int(k["input_ids"].shape[0])),
        encoder(*a, **k),
    )[1]
    before = pipe.encode_prompt
    got = _render(backend, prompts = [p for p, _ in jobs], seeds = [s for _, s in jobs])
    assert router.stats["pairs_parallel"] == STEPS, router.stats
    assert encodes == [1, 1]
    assert pipe.encode_prompt == before
    _equal(got, want)


def test_a_new_prompt_length_in_the_same_text_bucket_is_warm_on_both_cards(monkeypatch):
    backend, _pipe_, router = _backend(monkeypatch, two_cards = True)
    turns = []
    submit = mg._ReplicaWorker.submit

    def spy(self, fn):
        job = submit(self, fn)
        event = job["event"]
        job["event"] = SimpleNamespace(
            wait = lambda *a, **k: (turns.append(router._pairing), event.wait(*a, **k))[1],
            set = event.set,
        )
        return job

    monkeypatch.setattr(mg._ReplicaWorker, "submit", spy)
    # collecting a finished half also waits on its event: leave those waits out
    collect = mg._ReplicaWorker.wait

    def quiet(job):
        kept = len(turns)
        try:
            return collect(job)
        finally:
            del turns[kept:]

    monkeypatch.setattr(mg._ReplicaWorker, "wait", staticmethod(quiet))
    _render(backend, prompts = ["a red fox", "tea"], seeds = [1, 2])
    assert turns
    turns.clear()
    _render(backend, prompts = ["a castle at night by a lake", "a lighthouse"], seeds = [3, 4])
    assert router.stats["pairs_parallel"] == 2 * STEPS
    assert turns == []


def test_the_odd_image_and_the_next_single_keep_the_token_split(monkeypatch):
    backend, _pipe_, router = _backend(monkeypatch, two_cards = True)
    tails = []
    split = router._sequence_split

    def spy(latent, args, kwargs):
        tails.append(len(args[0]))
        return split(latent, args, kwargs)

    monkeypatch.setattr(router, "_sequence_split", spy)
    _render(backend, seed = 1, batch_size = 3)
    assert router.stats["pairs_parallel"] == STEPS
    assert tails == [1] * STEPS
    _render(backend, seed = 1)
    assert tails == [1] * (2 * STEPS)


@pytest.mark.parametrize(
    "case", ["kill", "rows_serial_off", "one_card", "room", "root_hook", "step_skip"]
)
def test_other_loads_do_not_pair(monkeypatch, case):
    backend, pipe, router = _backend(monkeypatch, two_cards = case != "one_card")
    if case == "kill":
        monkeypatch.setenv(PAIRS_ENV, "0")
    elif case == "rows_serial_off":
        monkeypatch.setenv(D.ZIMAGE_ROWS_SERIAL_ENV, "0")
    elif case == "room":
        assert router._build_replica() is None
        router.admitted_tokens = 1
        monkeypatch.setattr(router, "_secondary_free_total_mib", lambda: (10, 15360))
    elif case == "root_hook":
        pipe.transformer.register_forward_pre_hook(lambda *a: None)
    elif case == "step_skip":
        assert step_skip.install_static_step_skip(pipe) == "static"
    got = _render(backend, seed = 7, batch_size = 2)
    assert len(got) == 2
    if router is not None:
        assert router.stats["pairs_parallel"] == 0
        assert router.disabled_reason is None
    assert backend.coalesce_batch_sizes(SIDE, SIDE, guidance = 0.0, steps = STEPS) == frozenset()


def _as_compiled_on_rtx(pipe, armed):
    """The hooks of a compiled load: the prompt-length ones stay, a kernel's own goes in the first forward."""
    assert dynamic_text.install(pipe.transformer, dynamic = None)
    int8_fused.run_on_first_call(pipe.transformer, "int8_gemm", lambda t: armed.append(t))


def _prompt_length_seen(monkeypatch, router):
    """What a compile on the second card would read."""
    seen, config = [], dynamic_text._compiler_config()
    submit = mg._ReplicaWorker.submit

    def spy(self, fn):
        return submit(self, lambda: (seen.append(config.dynamic_sources or ""), fn())[1])

    monkeypatch.setattr(mg._ReplicaWorker, "submit", spy)
    return seen


def test_a_compiled_load_pairs_too(monkeypatch):
    jobs = [("a red fox", 7), ("a castle at night under the stars by a lake", 8)]
    want = _solo(monkeypatch, jobs)
    backend, pipe, router = _backend(monkeypatch, two_cards = True)
    armed = []
    _as_compiled_on_rtx(pipe, armed)
    before = dynamic_text._compiler_config().dynamic_sources
    seen = _prompt_length_seen(monkeypatch, router)
    call = dict(prompts = [p for p, _ in jobs], seeds = [s for _, s in jobs])
    _equal(_render(backend, **call), want)
    # the first step stays on the first card: it arms the kernels the copy takes over
    assert len(armed) == 1
    assert router.stats["pairs_parallel"] == STEPS - 1, router.stats
    _equal(_render(backend, **call), want)
    assert router.stats["pairs_parallel"] == 2 * STEPS - 1
    assert len(seen) == 2 * STEPS - 1
    assert all(s in value for value in seen for s in dynamic_text.sources_for(pipe.transformer))
    assert dynamic_text._compiler_config().dynamic_sources == before
    assert router.disabled_reason is None


def test_a_copy_made_at_load_has_the_kernels_of_the_first_step(monkeypatch):
    jobs = [("a red fox", 7), ("a castle", 8)]
    want = _solo(monkeypatch, jobs)
    backend, pipe, router = _backend(monkeypatch, two_cards = True)
    armed = []

    def swap(transformer):
        armed.append(transformer)
        for m in transformer.modules():
            if type(m) is torch.nn.Linear:
                m.forward = types.MethodType(torch.nn.Linear.forward, m)

    def swapped(module):
        return sum("forward" in m.__dict__ for m in module.modules() if type(m) is torch.nn.Linear)

    assert dynamic_text.install(pipe.transformer, dynamic = None)
    int8_fused.run_on_first_call(pipe.transformer, "int8_gemm", swap)
    assert router.build_at_load(4096 + 64) is None
    assert swapped(router.replica) == swapped(pipe.transformer) > 0
    _equal(_render(backend, prompts = [p for p, _ in jobs], seeds = [s for _, s in jobs]), want)
    assert router.stats["pairs_parallel"] == STEPS, router.stats
    assert router.stats["replica_rebuilds"] == 0 and len(armed) == 1


def test_the_attention_gate_of_an_amd_card_runs_on_both_copies(monkeypatch):
    want = _solo(monkeypatch, [("a red fox", s) for s in (7, 8)])
    backend, pipe, router = _backend(monkeypatch, two_cards = True)
    attention._hook_rocm_flash_dit(pipe.transformer)
    _equal(_render(backend, seed = 7, batch_size = 2), want)
    assert router.stats["pairs_parallel"] == STEPS
    own = router.replica._unsloth_rocm_flash_hooks
    assert own and own[0].id in router.replica._forward_pre_hooks
    assert own[0].id not in pipe.transformer._forward_pre_hooks


def test_an_unknown_hook_beside_the_known_ones_is_named_and_refuses(monkeypatch):
    _backend_, pipe, router = _backend(monkeypatch, two_cards = True)
    _as_compiled_on_rtx(pipe, [])
    assert mg.zimage_rows_pair_refusal(pipe, SIDE, SIDE) is None

    def someone_elses_hook(*_args):
        return None

    for register in ("register_forward_pre_hook", "register_forward_hook"):
        handle = getattr(pipe.transformer, register)(someone_elses_hook)
        assert "someone_elses_hook" in mg.zimage_rows_pair_refusal(pipe, SIDE, SIDE)
        handle.remove()
    assert mg.zimage_rows_pair_refusal(pipe, SIDE, SIDE) is None


def test_a_guided_picture_of_a_compiled_load_uses_both_cards(monkeypatch):
    call = dict(seed = 7, guidance = 3.0, negative_prompt = "blurry")
    want = _render(_backend(monkeypatch, two_cards = True)[0], **call)
    backend, pipe, router = _backend(monkeypatch, two_cards = True)
    _as_compiled_on_rtx(pipe, [])
    _equal(_render(backend, **call), want)
    assert router.stats["pairs_parallel"] == STEPS - 1, router.stats


def test_a_guided_request_keeps_its_branches_on_the_two_cards(monkeypatch):
    backend, pipe, router = _backend(monkeypatch, two_cards = True)
    assert backend.coalesce_batch_sizes(SIDE, SIDE, guidance = 3.0, steps = STEPS) == frozenset()
    _render(backend, seed = 7, batch_size = 2, guidance = 3.0)
    assert zs.zimage_cfg_split_status(pipe).get("rows_paired", 0) == 0


def test_blocks_streamed_out_after_the_pairing_run_each_row_alone(monkeypatch):
    want = _solo(monkeypatch, [("a red fox", s) for s in (7, 8)])
    backend, pipe, router = _backend(monkeypatch, two_cards = True)
    pipe.transformer.__dict__[zs._POLICY_ATTR] = zs._GROUP_POLICY
    pipe.transformer.__dict__[zs._STREAM_STATE_ATTR] = {"streamed": 0}
    rows = []
    split = router._sequence_split
    monkeypatch.setattr(
        router,
        "_sequence_split",
        lambda latent, args, kwargs: (rows.append(len(args[0])), split(latent, args, kwargs))[1],
    )
    enter = zs._sliced_decode

    def released(vae):
        pipe.transformer.__dict__[zs._STREAM_STATE_ATTR] = {"streamed": 3}
        return enter(vae)

    monkeypatch.setattr(zs, "_sliced_decode", released)
    got = _render(backend, seed = 7, batch_size = 2)
    assert router.stats["pairs_parallel"] == 0
    assert rows and set(rows) == {1}
    _equal(got, want)


def test_two_waiting_users_share_one_pair_call(monkeypatch):
    backend, pipe, _router = _backend(monkeypatch, two_cards = True)
    assert backend.request_batching()["mode"] == "serial"
    plan = backend.coalesce_plan("a red fox", False)
    assert plan is not None and zs.is_pair_key(plan[0])
    assert backend.coalesce_plan("another prompt, much longer than the first", False) == plan
    assert backend.coalesce_batch_sizes(SIDE, SIDE, guidance = 0.0, steps = STEPS) == {2}
    # at a step count that switches the step cache on, one image would decide the other's skips
    assert backend.coalesce_batch_sizes(SIDE, SIDE, guidance = 0.0, steps = 50) == frozenset()
    # a seeded request still renders alone: its image is the token-split one it had before
    assert not backend.coalesce_seeded_sizes(SIDE, SIDE, 0.0, 1, STEPS)
    mg.note_default_request(pipe, guided = True, steps = STEPS)
    assert backend.coalesce_plan("a red fox", False) is None


def test_the_route_runs_the_pair_as_one_users_list(studio):  # noqa: F811
    app, backend, _saved = studio
    backend.status = lambda: {
        "loaded": True,
        "repo_id": "Tongyi-MAI/Z-Image-Turbo",
        "family": "z-image",
        "base_repo": None,
    }
    backend.coalesce_plan = lambda prompt, loras: (("z-image pair",), bool(loras))
    backend.coalesce_batch_sizes = lambda width, height: frozenset({2})
    rows = []
    inner = backend.generate

    def generate(**kwargs):
        rows.append(cg.current_batch_rows())
        return inner(**kwargs)

    backend.generate = generate
    posts = [
        ("/v1/images/generations", name, {"prompt": f"a {name}", "size": "256x256"})
        for name in ("alice", "bob")
    ]
    responses = _post_while_rendering(app, backend, posts, waiting = 2)
    assert [r.status_code for r in responses] == [200, 200]
    [call] = backend.calls
    assert call["prompts"] == ["a alice", "a bob"]
    # batch_rows would make the engine batch both rows on the first card
    assert rows == [None]


def _two_users(
    monkeypatch,
    studio,  # noqa: F811
    prompts,
    on_pair_step = None,
):
    app, _fake, saved = studio
    engine, pipe, router = _backend(monkeypatch, two_cards = True)
    engine.status = lambda: {
        "loaded": True,
        "repo_id": "r/z",
        "family": "z-image",
        "base_repo": "r/z",
    }
    monkeypatch.setattr(D, "get_diffusion_backend", lambda: engine)
    monkeypatch.setattr(engine_router, "get_active_diffusion_engine", lambda: engine)
    calls = []
    started, release = threading.Event(), threading.Event()
    generate, run_pair, split = engine.generate, router.run_pair, router._sequence_split

    def spy(**kwargs):
        calls.append(kwargs.get("prompts") or [kwargs["prompt"]])
        return generate(**kwargs)

    def carol_holds_the_slot(*args):
        started.set()
        assert release.wait(60)
        return split(*args)

    def pair(*args, **kwargs):
        if on_pair_step is not None and router.stats["pairs_parallel"] == 0:
            on_pair_step(engine)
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

            carol = post("carol", "a lighthouse")
            await _until(started.is_set, 60)
            sent = []
            for name, prompt in zip(("alice", "bob"), prompts):
                sent.append(post(name, prompt))
                await _until(lambda: _waiting() == len(sent), 60)
            release.set()
            assert (await carol).status_code == 200
            return await asyncio.gather(*sent)

    responses = asyncio.run(run())
    assert calls[:2] == [["a lighthouse"], list(prompts)]
    return engine, router, responses, {r["account"]: r for r in saved}, calls[2:]


def _is_solo_render(monkeypatch, record):
    [want] = _solo(monkeypatch, [(record["prompt"], record["seed"])])
    _equal(_pixels({"images": [record["image"]]}), [want])


FOX, CAT = "a red fox", "a secret cat at night under the stars"


def test_two_users_get_their_own_solo_picture_from_one_pair(monkeypatch, studio):  # noqa: F811
    _engine, router, responses, saved, later = _two_users(monkeypatch, studio, (FOX, CAT))
    assert [r.status_code for r in responses] == [200, 200], [r.text for r in responses]
    assert router.stats["pairs_parallel"] == STEPS and later == []
    assert (saved["alice"]["prompt"], saved["bob"]["prompt"]) == (FOX, CAT)
    assert FOX not in responses[1].text and CAT not in responses[0].text
    for name in ("alice", "bob"):
        _is_solo_render(monkeypatch, saved[name])


@pytest.mark.parametrize("stopper, other", [("alice", "bob"), ("bob", "alice")])
def test_one_users_stop_during_a_pair_leaves_the_other_picture(
    monkeypatch,
    studio,  # noqa: F811
    stopper,
    other,
):
    prompts = {"alice": FOX, "bob": CAT}
    _engine, _router, responses, saved, later = _two_users(
        monkeypatch,
        studio,
        (FOX, CAT),
        on_pair_step = lambda engine: engine.cancel_generate(expected_account = stopper),
    )
    status = dict(zip(("alice", "bob"), (r.status_code for r in responses)))
    assert status == {stopper: 409, other: 200}, [r.text for r in responses]
    assert set(saved) == {"carol", other}
    assert saved[other]["prompt"] == prompts[other]
    # Alice leads: her Stop ends the shared call; Bob renders again, alone.
    assert later == ([[CAT]] if stopper == "alice" else [])
    if stopper == "bob":
        _is_solo_render(monkeypatch, saved["alice"])


@pytest.mark.parametrize("error", [ValueError, RuntimeError])
@pytest.mark.parametrize("bad, other", [("alice", "bob"), ("bob", "alice")])
def test_one_users_error_in_a_pair_leaves_the_other_picture(
    monkeypatch,
    studio,  # noqa: F811
    bad,
    other,
    error,
):
    prompts = {"alice": FOX, "bob": CAT}
    call = _Tokenizer.__call__

    def tokenize(self, text, *args, **kwargs):
        if prompts[bad] in str(text):
            raise error("this prompt cannot be encoded")
        return call(self, text, *args, **kwargs)

    monkeypatch.setattr(_Tokenizer, "__call__", tokenize)
    _engine, _router, responses, saved, later = _two_users(monkeypatch, studio, (FOX, CAT))
    status = dict(zip(("alice", "bob"), (r.status_code for r in responses)))
    assert status[other] == 200 and status[bad] >= 400, [r.text for r in responses]
    assert set(saved) == {"carol", other}
    assert saved[other]["prompt"] == prompts[other]
    assert sorted(later) == sorted([[FOX], [CAT]])


def test_a_lora_request_never_pairs_with_another_account(monkeypatch, studio):  # noqa: F811
    engine, _pipe_, _router = _backend(monkeypatch, two_cards = True)
    app, fake, _saved = studio
    fake.coalesce_plan = engine.coalesce_plan
    fake.coalesce_batch_sizes = lambda width, height: frozenset({2})
    style = {"loras": [{"id": "style-lora", "weight": 0.5}]}
    for alice, bob in ((style, {}), ({}, style), (style, style)):
        fake.calls.clear()
        posts = [
            ("/api/inference/images/generate", "alice", _create(FOX, **alice)),
            ("/api/inference/images/generate", "bob", _create(CAT, **bob)),
        ]
        responses = _post_while_rendering(app, fake, posts, waiting = 2)
        assert [r.status_code for r in responses] == [200, 200], [r.text for r in responses]
        assert [call["prompts"] for call in fake.calls] == [None, None]
        by_prompt = {call["prompt"]: bool(call["kwargs"].get("loras")) for call in fake.calls}
        assert by_prompt == {FOX: bool(alice), CAT: bool(bob)}
