# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Two Qwen-Image-2.1 images on a tensor-parallel load render at once, one whole image per card, each as its one-card
render; a single image keeps the tensor-parallel path. Tiny model, two CPU "cards"."""

from __future__ import annotations

import contextlib
import copy
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
qmod = pytest.importorskip("diffusers.models.transformers.transformer_qwenimage21")

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_families as families  # noqa: E402
from core.inference import diffusion_multigpu as mg  # noqa: E402
from core.inference import diffusion_qwenimage21 as q  # noqa: E402
from core.inference import diffusion_qwenimage21_rope as rope  # noqa: E402
from core.inference import diffusion_tp2 as tp2  # noqa: E402
from test_diffusion_qwenimage21_row_layout import _inputs, _latents, _model, _render, _texts  # noqa: E402
from test_image_concurrency import (  # noqa: E402,F401  (fixture)
    _post_while_rendering,
    studio,
)

ENV = "UNSLOTH_DIFFUSION_TP_ROW_PAIRS"
CPU2 = [torch.device("cpu"), torch.device("cpu")]
JOBS = [("a fox", 1), ("a small owl", 2), ("a fox", 3)]


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for env in (ENV, D.QWEN21_ROWS_SERIAL_ENV, "UNSLOTH_STUDIO_IMAGE_BATCH_MAX", q.FAST_STEP_ENV):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setattr(D.batch_idle_race, "racing", lambda: False)
    q.uninstall()
    rope.uninstall()
    yield
    q.uninstall()
    rope.uninstall()


def _quantized(model):
    """The split layers as Studio's int8 loads hold them."""
    from core.inference.diffusion_native_quant import native_linear_class

    for block in model.transformer_blocks:
        for paths in tp2._paths(block):
            for path in paths:
                lin = tp2._get(block, path)
                tp2._set(block, path, native_linear_class()(lin, "int8", act_int8 = True))
    return model


def _loads(int8):
    """(one-card model, its tensor-parallel twin, pipeline)."""
    one = _quantized(_model()) if int8 else _model()
    two = copy.deepcopy(one)
    pipe = types.SimpleNamespace(transformer = two)
    assert q.install()
    tp2.install(two, CPU2)
    return one, two, pipe


def _pair(pipe, texts, lat):
    from core.inference import diffusion_tp2_rows as rows
    with rows.pair_render(pipe, True):
        return _render(pipe.transformer, _inputs(texts, lat))


@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize("lengths", [(5, 5), (5, 13), (13, 5)])
def test_each_row_is_its_one_card_render(int8, lengths):
    one, two, pipe = _loads(int8)
    texts, lat = _texts(*lengths), _latents(2)
    stack = two.transformer_blocks[0]
    object.__setattr__(stack, "_all_reduce", None)  # the split path cannot run without it
    got = _pair(pipe, texts, lat)
    assert tp2.status(two)["pair_calls"] == stack.calls == 3  # every step, the prefill included
    for r in range(2):
        alone = _render(one, _inputs([texts[r]], lat[r : r + 1]))[0]
        torch.testing.assert_close(got[r], alone, rtol = 1e-5, atol = 1e-5)


@pytest.mark.parametrize("int8", [False, True])
def test_a_single_image_keeps_the_tensor_parallel_path_bit_for_bit(int8):
    _one, two, pipe = _loads(int8)
    texts, lat = _texts(7), _latents(1)
    before = _render(two, _inputs(texts, lat))
    _pair(pipe, _texts(5, 9), _latents(2))
    # the row shards are views of the whole weights now: same bits, half the extra memory
    shard = two.transformer_blocks[0].shards()[1][0].attn.to_q
    weight = shard.weight_q if int8 else shard.weight
    assert weight.untyped_storage().nbytes() == 2 * weight.numel() * weight.element_size()
    assert torch.equal(_render(two, _inputs(texts, lat)), before)
    assert tp2.status(two)["pair_calls"] == 3


def test_an_unmarked_batch_is_not_split():
    _one, two, pipe = _loads(False)
    _pair(pipe, _texts(5, 5), _latents(2))
    _render(two, _inputs(_texts(5, 5), _latents(2)))
    assert tp2.status(two)["pair_calls"] == 3 and two.transformer_blocks[0].calls == 6


@pytest.mark.parametrize("group", [0, 256])
def test_whole_int8_layers_are_the_unsplit_ones(group):
    from core.inference import diffusion_tp2_rows as rows
    from core.inference.diffusion_native_quant import native_linear_class

    torch.manual_seed(0)
    full = native_linear_class()(
        torch.nn.Linear(1024, 512, bias = False), "int8", act_int8 = True, rot_group = group
    )
    x = torch.randn(3, 1024)
    for dim in (0, 1):
        parts = [tp2.shard_linear(full, dim, i, 2, "cpu") for i in range(2)]
        for card in range(2):
            whole = rows._whole_linear(parts, dim, card, torch.device("cpu"))
            assert (whole.in_features, whole.out_features) == (1024, 512)
            assert torch.equal(whole.weight_q, full.weight_q)
            assert torch.equal(whole.weight_scale, full.weight_scale)
            with torch.no_grad():
                assert torch.equal(whole(x), full(x))


def test_out_of_memory_while_building_keeps_todays_path(monkeypatch):
    from core.inference import diffusion_tp2_rows as rows

    _one, two, pipe = _loads(False)
    texts, lat = _texts(5, 5), _latents(2)
    want = _render(two, _inputs(texts, lat))
    build, calls = rows._whole_block, []

    def full_card(*args):
        calls.append(1)
        if len(calls) == 3:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return build(*args)

    monkeypatch.setattr(rows, "_whole_block", full_card)
    assert torch.equal(_pair(pipe, texts, lat), want)
    assert tp2.status(two)["pair_calls"] == 0
    assert "OutOfMemoryError" in rows.pair_refusal(pipe)
    for card in two.transformer_blocks[0].shards():  # the half-built blocks hold no memory
        for block in card:
            weight = block.attn.to_q.weight
            assert weight.untyped_storage().nbytes() == weight.numel() * weight.element_size()


def test_a_failing_second_card_raises_and_the_next_render_works(monkeypatch):
    from core.inference import diffusion_tp2_rows as rows

    one, two, pipe = _loads(False)
    texts, lat = _texts(5, 9), _latents(2)
    _pair(pipe, texts, lat)
    block = rows._state(two.transformer_blocks[0]).blocks[1][1]
    handle = block.register_forward_pre_hook(
        lambda *a: (_ for _ in ()).throw(torch.OutOfMemoryError("CUDA out of memory"))
    )
    with pytest.raises(torch.OutOfMemoryError):
        _pair(pipe, texts, lat)
    handle.remove()
    alone = _render(one, _inputs([texts[1]], lat[1:]))[0]
    torch.testing.assert_close(_pair(pipe, texts, lat)[1], alone, rtol = 1e-5, atol = 1e-5)


def test_a_second_card_failure_and_an_unload_hold_no_whole_block(monkeypatch):
    import gc
    import weakref

    from core.inference import diffusion_tp2_rows as rows

    _one, two, pipe = _loads(False)
    texts, lat = _texts(5, 9), _latents(2)
    _pair(pipe, texts, lat)
    state = rows._state(two.transformer_blocks[0])
    thread = state.worker._thread
    held = [weakref.ref(block) for block in state.blocks[1]]
    handle = state.blocks[1][1].register_forward_pre_hook(
        lambda *a: (_ for _ in ()).throw(torch.OutOfMemoryError("CUDA out of memory"))
    )
    gc.collect()
    gc.disable()
    try:
        with contextlib.suppress(torch.OutOfMemoryError):
            _pair(pipe, texts, lat)
        handle.remove()
        state.blocks = None
        assert [ref() for ref in held] == [None] * len(held)  # freed without the cycle collector
    finally:
        gc.enable()
    rows._drop(two.transformer_blocks[0])
    thread.join(10)
    assert not thread.is_alive()

    _pair(pipe, texts, lat)
    state = rows._state(two.transformer_blocks[0])
    thread, held = state.worker._thread, weakref.ref(state.blocks[0][0].attn.to_q.weight)
    del _one, two, pipe, state
    gc.collect()
    thread.join(10)
    assert held() is None and not thread.is_alive()


def test_room_counts_the_weights_on_each_card_not_a_render_in_progress(monkeypatch):
    from core.inference import diffusion_tp2_rows as rows

    _one, _two, pipe = _loads(True)
    stack = pipe.transformer.transformer_blocks[0]
    card = types.SimpleNamespace(type = "cuda")
    free = {"mib": 9000}
    monkeypatch.setattr(stack, "_devices", [card, card], raising = False)
    monkeypatch.setattr(tp2, "_card_free_total_mib", lambda device: (free["mib"], 15095))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: (14600 - free["mib"]) * 2**20)
    monkeypatch.setattr(rows, "_extra_mib", lambda card: 4352)  # the real int8 model's, per card
    monkeypatch.setattr(
        mg, "replica_activation_mib", lambda model, tokens: (tokens or 4096) * 1216 // 4096
    )
    # as on a T4: shards, embedders and VAE leave 10.8 GiB of the first card
    monkeypatch.setattr(tp2, "_storage_mib", lambda tensors: 3800)
    assert rows.pair_refusal(pipe, 4096) is None
    free["mib"] = 1500  # another render holds the memory now
    assert rows.pair_refusal(pipe, 4096) is None
    assert "needs" in rows.pair_refusal(pipe, 16384)  # 2048 x 2048
    monkeypatch.setattr(tp2, "_storage_mib", lambda tensors: 8000)
    assert "needs" in rows.pair_refusal(pipe, 4096)


def test_make_room_frees_the_whole_blocks_for_an_edit_only():
    from core.inference import diffusion_tp2_rows as rows

    _one, two, pipe = _loads(True)
    texts, lat = _texts(5, 5), _latents(2)
    first = _pair(pipe, texts, lat)
    state = rows._state(two.transformer_blocks[0])
    rows.make_room(pipe, 4096, True)
    assert state.blocks is not None
    rows.make_room(pipe, 4096, False)
    assert state.blocks is None and rows.pair_refusal(pipe) is None
    weight = two.transformer_blocks[0].shards()[0][0].attn.to_q.weight_q
    assert weight.untyped_storage().nbytes() == weight.numel()
    assert torch.equal(_pair(pipe, texts, lat), first)  # built again for the next pair


# ------------------------------------------------------------------------------------------- which requests pair
def _engine(
    monkeypatch,
    *,
    name = "qwen-image-2.1",
    nvidia = True,
    parallel = True,
    room = None,
):
    model = _model()
    assert q.install()
    if parallel:
        tp2.install(model, CPU2)

    class _Pipe:
        transformer = model

    engine, pipe = D.DiffusionBackend(), _Pipe()
    engine._state = types.SimpleNamespace(
        family = next(f for f in families._FAMILIES if f.name == name),
        pipe = pipe,
        speed_optims = (),
        speed_mode = "off",
        cuda_graphs = (),
        compile_cache_ctx = None,
        offload_policy = "group",
        cache_auto = False,
        transformer_cache = None,
    )
    monkeypatch.setitem(
        mg._DEFAULT_REQUESTS, pipe, types.SimpleNamespace(steps = 8, guided = False, tokens = None)
    )
    monkeypatch.setattr(D, "_zimage_rows_nvidia", lambda p: nvidia)
    monkeypatch.setattr(D, "_denoiser_streams_from_host", lambda state: False)
    if room is not None:
        from core.inference import diffusion_tp2_rows as rows
        monkeypatch.setattr(rows, "_room_refusal", lambda pipe, stack, tokens: room)
    return engine


def test_a_request_for_several_images_renders_them_two_at_a_time(monkeypatch):
    engine = _engine(monkeypatch)
    state = engine._state
    assert engine._flux3_rows_alone(state, 1.0)
    assert D._qwen21_rows_pairable(state, 1.0, 8, 1024, 1024)
    chunks = D._generation_chunks(
        state.family,
        JOBS,
        4,
        pipe = state.pipe,
        rows_alone = True,
        rows_pairs = True,
        any_pairs = True,
    )
    assert chunks == [JOBS[:2], JOBS[2:]]


def test_two_waiting_users_share_a_pair(monkeypatch):
    engine = _engine(monkeypatch)
    assert engine.request_batching()["mode"] == "serial"
    plan = engine.coalesce_plan("a fox", False)
    assert plan is not None and plan == engine.coalesce_plan("a much longer prompt", False)
    assert engine.coalesce_batch_sizes(1024, 1024, guidance = 1.0, steps = 8) == frozenset({2})
    # a fixed seed keeps the picture it has alone
    assert engine.coalesce_seeded_sizes(1024, 1024, 1.0, 1, steps = 8) == frozenset()
    assert engine.coalesce_plan("a fox", True) is None  # LoRAs run on the shards


@pytest.mark.parametrize(
    "case", ["one_card", "not_nvidia", "no_room", "kill", "rows_kill", "guided", "step_cache"]
)
def test_every_other_load_renders_one_image_after_the_other(monkeypatch, case):
    kw = {
        "one_card": {"parallel": False},
        "not_nvidia": {"nvidia": False},
        "no_room": {"room": "cuda:1 needs 9000 MiB"},
    }.get(case, {})
    engine = _engine(monkeypatch, **kw)
    if case == "kill":
        monkeypatch.setenv(ENV, "0")
    if case == "rows_kill":
        monkeypatch.setenv(D.QWEN21_ROWS_SERIAL_ENV, "0")
    if case == "step_cache":
        engine._state.transformer_cache = "fbcache"
    guidance = 4.0 if case == "guided" else 1.0
    assert engine.coalesce_batch_sizes(1024, 1024, guidance = guidance, steps = 8) == frozenset()
    if case != "guided":
        assert engine.coalesce_plan("a fox", False) is None


def test_four_users_render_as_two_pairs(studio):  # noqa: F811
    from core.inference.diffusion_cuda_graph import current_batch_rows
    from core.inference.diffusion_tp2_rows import pair_key

    app, backend, _saved = studio
    backend.status = lambda: {
        "loaded": True,
        "repo_id": "unsloth/Qwen-Image-2.1-Turbo-FP8",
        "family": "qwen-image-2.1",
        "base_repo": None,
    }
    backend.coalesce_plan = lambda prompt, loras: (pair_key(), False)
    backend.coalesce_batch_sizes = lambda width, height: frozenset({2})
    inner, labels = backend.generate, []

    def generate(**kwargs):
        labels.append(current_batch_rows())
        return inner(**kwargs)

    backend.generate = generate
    posts = [
        ("/v1/images/generations", name, {"prompt": f"a {name}", "size": "256x256"})
        for name in ("alice", "bob", "carol", "dave")
    ]
    responses = _post_while_rendering(app, backend, posts, waiting = 4)
    assert [r.status_code for r in responses] == [200] * 4
    assert [len(call["prompts"] or ()) for call in backend.calls][:1] == [2]
    # one user's prompts list to the engine: labelled as a batch of 2, the rows would not go one per card
    assert labels == [None] * len(labels)


# ----------------------------------------------------------------------- whole requests through generate()
SIDE, STEPS = 256, 4


class _Vae(torch.nn.Module):
    dtype, device = torch.float32, torch.device("cpu")

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.config = types.SimpleNamespace(z_dim = 8, latents_mean = [0.0] * 8, latents_std = [1.0] * 8)

    def decode(
        self,
        z,
        return_dict = False,
    ):
        image = z[:, :3].repeat_interleave(16, -1).repeat_interleave(16, -2)
        return (image.clamp(-1, 1),)


def _tiny_engine(monkeypatch, *, parallel):
    diffusers = pytest.importorskip("diffusers")

    class QwenImage21Pipeline(diffusers.QwenImage21Pipeline):
        _execution_device = torch.device("cpu")

        def register_modules(self, **kwargs):
            for name, module in kwargs.items():
                self.register_to_config(**{name: (type(module).__module__, type(module).__name__)})
                setattr(self, name, module)

        def encode_prompt(
            self,
            prompt,
            device = None,
            num_images_per_prompt = 1,
            **kwargs,
        ):
            """One token per letter, right-padded, as the real encoder lays out a list of prompts."""
            prompts = [prompt] if isinstance(prompt, str) else list(prompt)
            rows = [_texts(len(p), seed = sum(map(ord, p)))[0] for p in prompts]
            width = max(len(r) for r in rows)
            embeds, mask = torch.zeros(len(rows), width, 24), torch.zeros(len(rows), width).long()
            for i, row in enumerate(rows):
                embeds[i, : len(row)], mask[i, : len(row)] = row, 1
            pads = torch.zeros(len(rows), width, dtype = torch.bool)
            embeds = embeds.repeat_interleave(num_images_per_prompt, 0)
            mask = mask.repeat_interleave(num_images_per_prompt, 0)
            return embeds, None if bool(mask.all()) else mask, pads

    model = _model()
    assert q.install()
    if parallel:
        tp2.install(model, CPU2)
    processor = types.SimpleNamespace(
        apply_chat_template = lambda *a, **k: [[0, 1, 2]],
        tokenizer = types.SimpleNamespace(encode = lambda text: [0]),
    )
    pipe = QwenImage21Pipeline(
        diffusers.FlowMatchEulerDiscreteScheduler(), _Vae(), torch.nn.Linear(1, 1), processor, model
    )
    mg.note_default_request(pipe, guided = False, steps = STEPS)
    monkeypatch.setattr(D, "_zimage_rows_nvidia", lambda p: True)
    monkeypatch.setattr(D, "_denoiser_streams_from_host", lambda state: False)
    engine = D.DiffusionBackend()
    family = next(f for f in families._FAMILIES if f.name == "qwen-image-2.1")
    engine._state = D._LoadState(pipe, family, "r/k", "r/k", "cpu", "float32", False)
    return engine, model


def _images(engine, **kw):
    import numpy as np

    call = {"prompt": "a fox", "steps": STEPS, "guidance": 1.0, "width": SIDE, "height": SIDE}
    out = engine.generate(**{**call, "live_preview": False, **kw})
    return [np.asarray(image.convert("RGB")).astype(int) for image in out["images"]]


def _same(a, b):
    return (
        abs(a - b).max() <= 1
    )  # two rows share the embedders and the decode, which may round by one


def test_a_request_for_three_pictures_is_a_pair_and_a_single(monkeypatch):
    one, _model_ = _tiny_engine(monkeypatch, parallel = False)
    want = [_images(one, seed = s)[0] for s in (7, 8, 9)]
    engine, model = _tiny_engine(monkeypatch, parallel = True)
    got = _images(engine, seed = 7, batch_size = 3)
    status = tp2.status(model)
    assert (status["pair_calls"], status["calls"]) == (STEPS, 2 * STEPS)
    assert len(got) == 3 and all(_same(a, b) for a, b in zip(got, want))
    assert not _same(want[0], want[1])


def test_two_users_prompts_of_different_lengths_pair(monkeypatch):
    prompts, seeds = ["a fox", "a small owl on a branch"], [3, 4]
    one, _model_ = _tiny_engine(monkeypatch, parallel = False)
    want = [_images(one, prompt = p, seed = s)[0] for p, s in zip(prompts, seeds)]
    engine, model = _tiny_engine(monkeypatch, parallel = True)
    got = _images(engine, prompts = prompts, seeds = seeds, batch_size = 2)
    assert tp2.status(model)["pair_calls"] == STEPS
    assert all(_same(a, b) for a, b in zip(got, want))


def _out_of_memory_once(monkeypatch, engine, model, where):
    """The next call at ``where`` runs out of memory while the whole blocks are on the cards."""
    from core.inference import diffusion_tp2_rows as rows

    state = rows._state(model.transformer_blocks[0])

    def failing(real):
        def call(*args, **kw):
            if state.blocks is not None:
                raise torch.OutOfMemoryError("CUDA out of memory")
            return real(*args, **kw)

        return call

    if where == "decode":
        vae = engine._state.pipe.vae
        monkeypatch.setattr(vae, "decode", failing(vae.decode))
    elif where == "single":
        block = type(model.transformer_blocks[0])
        monkeypatch.setattr(block, "forward", failing(block.forward))
    else:
        block = state.blocks[0 if where == "first_card" else 1][1]
        monkeypatch.setattr(block, "forward", failing(block.forward), raising = False)
    return state


@pytest.mark.parametrize("where", ["first_card", "second_card", "decode"])
def test_running_out_of_memory_renders_the_pair_one_after_the_other(monkeypatch, where):
    from core.inference import diffusion_tp2_rows as rows

    engine, model = _tiny_engine(monkeypatch, parallel = True)
    want = [_images(engine, seed = s)[0] for s in (7, 8)]
    _images(engine, seed = 7, batch_size = 2)  # the whole blocks are built
    state = _out_of_memory_once(monkeypatch, engine, model, where)
    before = tp2.status(model)["pair_calls"]
    got = _images(engine, seed = 7, batch_size = 2)
    assert len(got) == 2 and all(_same(a, b) for a, b in zip(got, want))
    assert state.blocks is None
    assert "ran out of memory" in rows.pair_refusal(engine._state.pipe)
    # the load stays usable: the next request renders one image after the other from the start
    pairs = tp2.status(model)["pair_calls"]
    assert pairs - before <= STEPS
    assert len(_images(engine, seed = 7, batch_size = 2)) == 2
    assert tp2.status(model)["pair_calls"] == pairs


@pytest.mark.parametrize("where", ["single", "decode"])
def test_a_single_image_beside_the_whole_blocks_is_rendered_again_without_them(monkeypatch, where):
    engine, model = _tiny_engine(monkeypatch, parallel = True)
    want = _images(engine, seed = 7)[0]
    _images(engine, seed = 7, batch_size = 2)
    state = _out_of_memory_once(monkeypatch, engine, model, where)
    assert state.blocks is not None
    got = _images(engine, seed = 7)
    assert len(got) == 1 and _same(got[0], want)
    assert state.blocks is None
