# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import copy
import sys
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
for _p in (_BACKEND, _BACKEND / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")
pytest.importorskip("accelerate")

import _minimax_h3_image_tiny as tiny  # noqa: E402
from core.inference import diffusion_minimax_h3_image as h3i  # noqa: E402
from core.inference import diffusion_minimax_h3_image_cards as cards  # noqa: E402
from core.inference import diffusion_card_trial as card_trial  # noqa: E402
from core.inference import diffusion_minimax_h3_image_split as split  # noqa: E402
from core.inference import diffusion_multigpu as mg  # noqa: E402
from core.inference import video_minimax_h3_attn as attn  # noqa: E402
from core.inference import video_minimax_h3_rowmod as rowmod  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_SOURCE_RESIZE", "0")
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_BATCHED", "0")
    monkeypatch.delenv(split.SPLIT_ENV, raising = False)
    # Both fake cards are the host, so deepcopy stops a replica sharing memory with its source.
    real = mg.build_replica
    monkeypatch.setattr(mg, "build_replica", lambda m, d: real(copy.deepcopy(m), d))


def _strided(transformer):
    assert attn.install_strided_attention(transformer, qk_rope = False, native_default = True)
    for block in transformer.transformer_blocks:
        block.forward = types.MethodType(rowmod._row_mod_block_forward, block)


def _model(blocks = 8, int8 = True):
    cfg = h3i.transformer_config_from_native(tiny.TINY_TRANSFORMER_NATIVE)
    torch.manual_seed(0)
    model = h3i.transformer_class()(**dict(cfg, num_layers = blocks)).eval()
    tiny.randomize(model, 0)
    model = model.to(torch.float16)
    if int8:
        pytest.importorskip("torchao")
        for block in model.transformer_blocks:
            assert h3i.quantize_block_(block, "int8", device = "cpu")
    h3i.conditioning_computes_in_float32(model)
    if int8:
        assert h3i.int8_blocks_rescale_in_float32(model)
        assert h3i.stream_runs_rescaled(model)
    h3i.install_h3_image_forward(model)
    _strided(model)
    return model


def _inputs(
    model,
    lh = 32,
    lw = 32,
    n_text = 9,
    seed = 1,
):
    g = torch.Generator().manual_seed(seed)
    patch = tuple(model.config.patch_size)
    tags = torch.full((n_text,), h3i.H3_IMAGE_TEXT_TAG, dtype = torch.long)
    pos, tags, image_idx, text_idx, _n = h3i.build_packed_layout(tags, [], lh, lw, patch)
    unique, index = h3i.row_timestep_plan(torch.tensor([0.75]), int(tags.numel()), image_idx[:0])[0]
    rows = h3i.patchify(torch.randn((1, 24, 1, lh, lw), generator = g), patch)
    width = int(model.context_embedder.in_features)
    return dict(
        hidden_states = rows[None].to(torch.float16),
        encoder_hidden_states = torch.randn(1, n_text, width, generator = g).to(torch.float16),
        timestep = unique,
        timestep_indices = index,
        token_tags = tags,
        position_ids = pos,
        image_indices = image_idx,
        text_indices = text_idx,
        pdd_step_index = 0,
        return_dict = False,
        output_indices = image_idx,
    )


def _streamer(blocks, streamed):
    groups = []
    for i in streamed:
        host = {t: t.detach().clone() for t in [*blocks[i].parameters(), *blocks[i].buffers()]}
        groups.append(types.SimpleNamespace(offload_leader = blocks[i], cpu_param_dict = host))
    return types.SimpleNamespace(groups = groups)


@pytest.mark.parametrize("int8", [False, True])
@torch.no_grad()
def test_a_split_step_equals_the_one_card_step(int8):
    model = _model(int8 = int8)
    blocks = model.transformer_blocks
    assert split.block_refusal(list(blocks)) is None
    inputs = [_inputs(model, n_text = n, seed = n) for n in (9, 14)]
    want = [model(**kw)[0] for kw in inputs]
    # the tolerance must notice one wrong block out of eight
    weights = [p for n, p in blocks[5].named_parameters() if n == "norm1.weight"][0]
    kept = weights.detach().clone()
    weights.mul_(1.5)
    wrong = float((model(**inputs[0])[0] - want[0]).abs().max())
    weights.copy_(kept)
    limit = min(wrong / 4, 1e-4)
    two = split.StepSplit(model, _streamer(blocks, (1, 2, 4, 5, 7)), CPU, CPU)
    model.__dict__[split.SPLIT_ATTR] = two
    try:
        for _ in range(2):  # the second step refills shells that hold the last blocks
            for kw, one in zip(inputs, want):
                assert float((model(**kw)[0] - one).abs().max()) <= limit
        first, second = inputs
        together = model(**first, lockstep = [second])
        for got, one in zip(together, want):
            assert float((got - one).abs().max()) <= limit
    finally:
        model.__dict__.pop(split.SPLIT_ATTR)
        two.close()
    assert all(b.attn.processor._unsloth_split is None for b in blocks)
    assert torch.equal(model(**inputs[0])[0], want[0])


@torch.no_grad()
def test_a_pinned_kernel_is_used_on_both_halves_without_the_process_wide_switch(monkeypatch):
    from core.inference import diffusion_sdpa_pin as pin

    model = _model(int8 = False)
    blocks = model.transformer_blocks
    inputs = _inputs(model)
    want = model(**inputs)[0]
    kinds = []

    def pinned(kind, q, k, v):
        kinds.append(kind)
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    monkeypatch.setattr(pin, "pinned_sdpa", pinned)
    for block in blocks:
        block.attn.processor._attention_backend = attn._FLASH
        block.attn.processor._unsloth_native_default = False
        block.attn.processor._unsloth_native_kernel = False
    assert split.block_refusal(list(blocks)) is None
    two = split.StepSplit(model, _streamer(blocks, (1,)), CPU, CPU)
    model.__dict__[split.SPLIT_ATTR] = two
    try:
        assert float((model(**inputs)[0] - want).abs().max()) <= 1e-4
    finally:
        model.__dict__.pop(split.SPLIT_ATTR)
        two.close()
    assert kinds == [pin.FLASH] * (2 * len(blocks))


def test_blocks_that_are_not_alike_are_not_split():
    model = _model(blocks = 3)
    blocks = list(model.transformer_blocks)
    assert split.block_refusal(blocks) is None
    blocks[2].norm1.eps = 1.0
    assert "alike" in split.block_refusal(blocks)
    blocks[2].norm1.eps = blocks[0].norm1.eps
    blocks[2].norm1.table = torch.ones(2)  # no parameter and no buffer: a shell would never get it
    assert "alike" in split.block_refusal(blocks)
    del blocks[2].norm1.table
    blocks[1].attn.processor._attention_backend = "sage"
    assert "sage" in split.block_refusal(blocks)
    blocks[1].attn.processor = object()
    assert "attention runs object" in split.block_refusal(blocks)


def test_the_attention_a_t4_load_installs_is_split(monkeypatch):
    """Use the load's own speed install: hand-set flags once hid that this route was refused."""
    import test_h3_image_fp16_strided as fp16

    fp16.base._fake_card(monkeypatch, fp16.T4)
    loaded, levers = fp16._install()
    assert "h3_strided_attn" in levers
    assert all(b.attn.processor._unsloth_sage for b in loaded.transformer.transformer_blocks)
    assert split.block_refusal(list(loaded.transformer.transformer_blocks)) is None


def test_the_price_takes_2048_on_a_t4_and_leaves_small_images_and_fast_cards():
    card = dict(blocks = 50, block_bytes = int(0.398e9), hidden = 5376)
    t4 = dict(card, link = (9.9, 38.0))
    assert split.priced(rows = 4200, **t4) < 0.65
    assert split.priced(rows = 1100, **t4) > split.MIN_GAIN
    fast = dict(card, link = (12.0, 200.0))
    assert split.priced(rows = 4200, **fast) > split.MIN_GAIN
    assert split.priced(rows = 4200, **dict(t4, link = (None, 38.0))) > split.MIN_GAIN


@pytest.fixture(scope = "module")
def pipe(tmp_path_factory):
    root = tmp_path_factory.mktemp("h3img_split")
    ref = tiny.make_tiny_release(root)
    te = tiny.make_text_encoder(ref["tokenizer"])
    p = h3i.load_minimax_h3_image_pipeline(str(root), device = "cpu", text_encoder = te)
    _strided(p.transformer)
    p._unsloth_h3_plan.placement = h3i.PLACE_STREAM
    yield p
    p.release()


def _arm(pipe, monkeypatch):
    streamer = _streamer(pipe.transformer.transformer_blocks, (1,))
    streamer._unsloth_role = "transformer"
    monkeypatch.setattr(pipe, "_unsloth_h3_streamers", [streamer])
    monkeypatch.setattr(split, "_cards", lambda pipe, o: (CPU, CPU))
    monkeypatch.setattr(split, "card_free_bytes", lambda card: 10**12)
    monkeypatch.setattr(split, "card_unused_bytes", lambda card: 10**12, raising = False)
    monkeypatch.setitem(pipe.__dict__, "_unsloth_h3_split_card", 1)
    monkeypatch.setitem(pipe.__dict__, "_unsloth_h3_link", (1e9, 1.0))


def _render(pipe, **kw):
    gen = [torch.Generator().manual_seed(s) for s in range(kw.pop("images", 1))]
    return pipe(
        prompt = kw.pop("prompt", "a cat"),
        height = 256,
        width = 256,
        num_images_per_prompt = len(gen),
        generator = gen,
        min_generation_area = 1024,
        output_type = "latent",
        **kw,
    ).images


def test_renders_split_every_step_and_match(pipe, monkeypatch):
    want = _render(pipe, images = 2)
    _arm(pipe, monkeypatch)
    before = split.STATS["steps"]
    got = _render(pipe, images = 2)
    assert split.STATS["steps"] - before in (6, 12)  # together, or one image after the other
    for a, b in zip(got, want):
        assert torch.equal(a, b)
    assert pipe._unsloth_h3_last_stats["split"] == "on"
    assert split.SPLIT_ATTR not in pipe.transformer.__dict__
    split.drop(pipe)
    assert pipe._unsloth_h3_split is None


def test_a_failing_second_card_finishes_the_image_on_one(pipe, monkeypatch):
    want = _render(pipe)
    _arm(pipe, monkeypatch)
    real, calls = split.BlockFeeder.take, []

    def broken(self, i):
        calls.append(i)
        if len(calls) > 3:
            raise torch.OutOfMemoryError("CUDA out of memory on the second card")
        return real(self, i)

    monkeypatch.setattr(split.BlockFeeder, "take", broken)
    recorded = []
    monkeypatch.setattr(cards, "record", lambda p, _plan: recorded.append(p._unsloth_h3_split_card))
    forgotten = []
    monkeypatch.setattr("core.inference.media_load_ids.forget_key", forgotten.append)
    got = _render(pipe)
    assert torch.equal(got[0], want[0]) and forgotten == ["diffusion"]
    assert pipe._unsloth_h3_split_card is None and pipe._unsloth_h3_split is None
    assert recorded == [None]
    failures = split.STATS["failures"]
    assert torch.equal(_render(pipe)[0], want[0]) and split.STATS["failures"] == failures


@pytest.mark.parametrize("where", ["build", "hand over"])
def test_a_second_card_that_is_full_finishes_the_image_on_one(pipe, monkeypatch, where):
    want = _render(pipe)
    _arm(pipe, monkeypatch)
    to = torch.Tensor.to

    def full(self, *args, **kw):
        here = sys._getframe(1).f_locals
        if isinstance(here.get("self"), split.StepSplit) and "halves" in here:
            raise torch.OutOfMemoryError("CUDA out of memory on the second card")
        return to(self, *args, **kw)

    def no_room(*_args, **_kw):
        raise torch.OutOfMemoryError("CUDA out of memory on the second card")

    if where == "build":
        monkeypatch.setattr(split, "StepSplit", no_room)
    else:
        monkeypatch.setattr(torch.Tensor, "to", full)
    forgotten = []
    monkeypatch.setattr("core.inference.media_load_ids.forget_key", forgotten.append)
    assert torch.equal(_render(pipe)[0], want[0])
    # the same load pressed again must load afresh, or the second card stays idle for good
    assert forgotten == ["diffusion"]
    assert pipe._unsloth_h3_split_card is None and pipe._unsloth_h3_split is None


def test_stop_ends_a_split_render_between_steps(pipe, monkeypatch):
    _arm(pipe, monkeypatch)
    before = split.STATS["steps"]

    def stop(p, i, t, kw):
        p._interrupt = True
        return {}

    _render(pipe, callback_on_step_end = stop)
    assert split.STATS["steps"] - before == 1
    assert split.SPLIT_ATTR not in pipe.transformer.__dict__
    split.drop(pipe)


def test_off_and_other_attention_keep_one_card(pipe, monkeypatch):
    _arm(pipe, monkeypatch)
    before = split.STATS["steps"]
    monkeypatch.setattr(pipe, "_unsloth_h3_link", (None, None))
    _render(pipe)
    assert "priced at inf" in pipe._unsloth_h3_last_stats["split"]
    proc = pipe.transformer.transformer_blocks[1].attn.processor
    monkeypatch.setattr(pipe, "_unsloth_h3_link", (1e9, 1.0))
    monkeypatch.setattr(proc, "_unsloth_int8_exact", True)
    _render(pipe)
    assert split.STATS["steps"] == before
    assert "not split" in pipe._unsloth_h3_last_stats["split"]


def test_every_render_is_priced_against_the_second_cards_free_memory(pipe, monkeypatch):
    _arm(pipe, monkeypatch)
    room = {"free": 10**12}
    monkeypatch.setattr(split, "card_free_bytes", lambda card: room["free"])
    _render(pipe)
    built = pipe._unsloth_h3_split
    before = split.STATS["steps"]
    # The shells exist, but this render's own rows do not fit beside them.
    room["free"] = split.RESERVE_BYTES
    _render(pipe)
    assert "GB needed" in pipe._unsloth_h3_last_stats["split"]
    assert split.STATS["steps"] == before
    assert pipe._unsloth_h3_split is built
    room["free"] = 10**12
    _render(pipe)
    assert pipe._unsloth_h3_last_stats["split"] == "on" and split.STATS["steps"] > before
    split.drop(pipe)


def test_the_first_cards_free_memory_is_asked_for_too(pipe, monkeypatch):
    _arm(pipe, monkeypatch)
    home, card = torch.device("cpu", 0), CPU
    monkeypatch.setattr(split, "_cards", lambda pipe, o: (home, card))
    free = {str(home): split.working_bytes(256), str(card): 10**12}
    monkeypatch.setattr(split, "card_free_bytes", lambda c: free[str(c)])
    monkeypatch.setattr(pipe._unsloth_h3_plan, "block_gb", 0.4)
    monkeypatch.setitem(pipe.__dict__, "_unsloth_h3_link", (1e9, 1e-3))
    monkeypatch.setattr(
        pipe, "_keep_for_denoise", lambda jobs: pipe.__dict__.update(_unsloth_h3_keep_armed = 3)
    )
    before = split.STATS["steps"]
    _render(pipe)
    assert pipe._unsloth_h3_last_stats["split"].startswith("cpu:0 has")
    assert split.STATS["steps"] == before
    free[str(home)] += 3 * 400_000_000
    _render(pipe)
    assert pipe._unsloth_h3_last_stats["split"] == "on" and split.STATS["steps"] > before
    split.drop(pipe)


def test_cached_pieces_go_back_before_the_first_split_step(pipe, monkeypatch):
    _arm(pipe, monkeypatch)
    order = []
    monkeypatch.setattr(h3i, "_empty_cache", lambda: order.append("empty"))
    run = split.StepSplit.run
    monkeypatch.setattr(
        split.StepSplit, "run", lambda self, *a: order.append("step") or run(self, *a)
    )
    _render(pipe)
    assert "empty" not in order[: order.index("step")]
    split.drop(pipe)
    order.clear()
    monkeypatch.setattr(split, "card_unused_bytes", lambda card: 0, raising = False)
    _render(pipe)
    assert order[:2] == ["empty", "step"] and order.count("step") == 6
    split.drop(pipe)


def test_a_lost_card_is_not_asked_again(monkeypatch):
    calls, gave_up = [], []

    def transformer(**_kw):
        calls.append(1)
        raise split.StepSplitError(
            "AcceleratorError: CUDA error: unspecified launch failure\nSearch for `cudaErrorLaunchFailure' in"
        )

    monkeypatch.setattr(split, "_give_up", lambda pipe: gave_up.append(1))
    with pytest.raises(RuntimeError, match = "launch failure"):
        split.step(None, transformer)
    assert calls == [1] and not gave_up


def test_pictures_made_together_are_priced_together(pipe, monkeypatch):
    want = _render(pipe, images = 4)
    _arm(pipe, monkeypatch)
    room = {"free": 10**12}
    monkeypatch.setattr(split, "card_free_bytes", lambda card: room["free"])
    monkeypatch.setattr(pipe._unsloth_h3_plan, "block_gb", 0.398)
    pipe._unsloth_h3_streamers[0].streamed = 1
    monkeypatch.setattr(pipe, "_lockstep_room", lambda job: 100.0)
    jobs = []
    setup = pipe._render_setup
    monkeypatch.setattr(
        pipe, "_render_setup", lambda *a, **k: jobs.append(setup(*a, **k)) or jobs[-1]
    )
    _render(pipe)
    rows = int(jobs[-1]["seq"])
    blocks = len(pipe.transformer.transformer_blocks)
    copies = blocks * 0.398e9 / (1e6 * 2**30)
    tops = blocks * 2.0 * h3i.BLOCK_PARAMS * rows * 1.5 / copies / 1e12
    monkeypatch.setitem(pipe.__dict__, "_unsloth_h3_link", (1e6, tops))
    before = split.STATS["steps"]
    _render(pipe)
    assert "priced at" in pipe._unsloth_h3_last_stats["split"] and split.STATS["steps"] == before
    got = _render(pipe, images = 4)
    assert pipe._unsloth_h3_last_stats["lockstep"] == 4
    assert pipe._unsloth_h3_last_stats["split"] == "on" and split.STATS["steps"] - before == 6
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    room["free"] = split.working_bytes(rows)
    _render(pipe, images = 4)
    assert "GB needed" in pipe._unsloth_h3_last_stats["split"]
    room["free"] += split.STATE_ROW_BYTES * 3 * rows
    _render(pipe, images = 4)
    assert pipe._unsloth_h3_last_stats["split"] == "on"
    split.drop(pipe)


def test_a_batch_verdict_of_one_card_does_not_serve_a_load_on_two(monkeypatch):
    from core.inference import diffusion_batch_race
    from core.inference import diffusion_minimax_h3_image_batch_race as race

    monkeypatch.setattr(diffusion_batch_race, "load_key", lambda state: "load")
    p = types.SimpleNamespace(_unsloth_h3_split_card = None)
    state = types.SimpleNamespace(pipe = p)
    one = race.verdict_key(state, 1024, 1024, 6, 4)
    assert "two_cards" not in one
    p._unsloth_h3_split_card = 1
    assert race.verdict_key(state, 1024, 1024, 6, 4) == one + "#two_cards"


def test_the_working_set_covers_the_largest_tensors_of_half_a_step():
    half = 2100
    assert split.working_bytes(2 * half) > half * 2 * 14336 * 4 + 6 * half * 56 * 128 * 2
    assert split.working_bytes(4 * 4200) > 3 * split.working_bytes(4200) - 2 * split.RESERVE_BYTES


def test_the_second_card_is_done_before_a_step_returns(pipe, monkeypatch):
    """Emptying the cache after the last step must not take memory the second card still uses."""
    _arm(pipe, monkeypatch)
    order = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d = None: order.append("wait"))
    real = split.StepSplit._other_half

    def as_on_a_card(self, states, swap):
        real(self, states, swap)
        self.feeder.cuda = True
        order.append("half")

    monkeypatch.setattr(split.StepSplit, "_other_half", as_on_a_card)
    monkeypatch.setattr(split.StepSplit, "close", lambda self: self.worker.shutdown())
    run = split.StepSplit.run

    def reset(self, *a):
        run(self, *a)
        self.feeder.cuda = False

    monkeypatch.setattr(split.StepSplit, "run", reset)
    _render(pipe)
    assert order == ["half", "wait"] * 6
    split.drop(pipe)


def test_emptying_the_cache_waits_for_the_other_card_first(monkeypatch):
    from core.inference import diffusion_cuda_graph as graphs

    order = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: order.append("empty"))
    monkeypatch.setattr(graphs, "sync_other_cards", lambda *a, **k: order.append("wait"))
    h3i._empty_cache()
    assert order == ["wait", "empty"]


def test_blocks_that_leave_the_first_card_are_not_kept_by_the_split(monkeypatch, tmp_path):
    root = tmp_path / "rel"
    ref = tiny.make_tiny_release(root)
    p = h3i.load_minimax_h3_image_pipeline(
        str(root), device = "cpu", text_encoder = tiny.make_text_encoder(ref["tokenizer"])
    )
    try:
        plan = p._unsloth_h3_plan
        blocks = p.transformer.transformer_blocks
        plan.placement, plan.dit_resident_blocks = h3i.PLACE_STREAM, len(blocks)
        old = h3i.ModuleListStreamer(blocks, CPU, len(blocks))
        old._unsloth_role, old._unsloth_resident = "transformer", len(blocks)
        p._unsloth_h3_streamers.append(old)
        monkeypatch.setattr(h3i, "demotion_host_refusal", lambda *a, **k: None)
        p._unsloth_h3_split = split.StepSplit(p.transformer, _streamer(blocks, ()), CPU, CPU)
        feeder = p._unsloth_h3_split.feeder
        assert h3i.demote_dit_blocks(p, 0, "out of memory")
        assert p._unsloth_h3_split is None and feeder.sources == []
    finally:
        p.release()


def test_a_new_prompt_gets_the_room_of_the_shells_on_the_encoders_card(pipe, monkeypatch):
    dropped = []
    monkeypatch.setattr(split, "drop", lambda pipe: dropped.append(1))
    monkeypatch.setattr(pipe, "_unsloth_h3_split", object())
    pipe._enter("text_encoder")
    assert not dropped
    monkeypatch.setattr(pipe._unsloth_h3_plan, "te_card", 1)
    pipe._enter("text_encoder")
    pipe._enter("transformer")
    assert dropped == [1]


def _clocked(
    pipe,
    monkeypatch,
    whole,
    shared,
    warm_up = 0.0,
):
    """Real steps on a made-up clock: seconds a step takes on one card and on two, by the number of pictures."""
    now, ran, inside = [0.0], [], {}  # on two cards the clock moves block by block
    monkeypatch.setattr(card_trial, "applies", lambda card: True)
    monkeypatch.setattr(card_trial, "finished", lambda card: now[0])
    monkeypatch.setitem(pipe.__dict__, "_unsloth_h3_split_times", card_trial.StepTrial())
    monkeypatch.setitem(pipe.__dict__, "_unsloth_h3_warm", False)
    blocks = list(pipe.transformer.transformer_blocks)
    real = split._step

    def one(p, transformer, inputs):
        on = split.SPLIT_ATTR in transformer.__dict__
        pictures = 1 + len(inputs.get("lockstep") or ())
        step_s = (shared if on else whole)[pictures]
        inside["block_s"] = step_s / len(blocks) / pictures
        if on and warm_up and transformer.__dict__[split.SPLIT_ATTR].steps == 0:
            now[0] += warm_up
        now[0] += 0.0 if on else step_s
        ran.append("two" if on else "one")
        return real(p, transformer, inputs)

    monkeypatch.setattr(split, "_step", one)
    real_half = split.StepSplit._own_half

    def own_half(self, *a):
        self.blocks = [_Ticking(b, now, inside) for b in blocks]
        try:
            real_half(self, *a)
        finally:
            self.blocks = blocks

    monkeypatch.setattr(split.StepSplit, "_own_half", own_half)
    return ran


class _Ticking:
    def __init__(self, block, now, inside):
        self.block, self.now, self.inside = block, now, inside

    def __call__(self, *a):
        self.now[0] += self.inside["block_s"]
        return self.block(*a)


def _together(pipe, monkeypatch):
    pipe._unsloth_h3_streamers[0].streamed = 1
    monkeypatch.setattr(pipe, "_lockstep_room", lambda job: 100.0)


def test_two_cards_that_are_slower_get_one_step_per_load(pipe, monkeypatch):
    """Two RTX 3060, 4 pictures: 2.52 s a step on one card, 5.37 s on two."""
    want = _render(pipe, images = 4)
    _arm(pipe, monkeypatch)
    _together(pipe, monkeypatch)
    ran = _clocked(pipe, monkeypatch, {1: 3.03, 4: 2.52}, {1: 4.83, 4: 5.37}, warm_up = 0.8)
    real = split.StepSplit.run

    def rounds_differently(
        self,
        states,
        gate = None,
    ):
        real(self, states, gate)
        for state in states:
            state[0] = state[0] + 0.01

    monkeypatch.setattr(split.StepSplit, "run", rounds_differently)
    got = _render(pipe, images = 4)
    # the lost step runs again on one card: its picture is the one a single card makes
    assert ran == ["one", "one", "two", "one", "one", "one", "one"]
    assert "one card is faster: 2.52 s" in pipe._unsloth_h3_last_stats["split"]
    assert "5.37 s on two" in pipe._unsloth_h3_last_stats["split"]
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    assert pipe._unsloth_h3_split is None  # the second card's memory is free again
    ran.clear()
    _render(pipe, images = 4)
    assert ran == ["one"] * 6 and split.TRIAL_ATTR not in pipe.transformer.__dict__


def test_a_size_like_a_lost_one_is_not_tried(pipe, monkeypatch):
    _arm(pipe, monkeypatch)
    _together(pipe, monkeypatch)
    ran = _clocked(pipe, monkeypatch, {1: 3.03, 2: 3.1, 4: 2.52}, {1: 4.83, 2: 5.0, 4: 5.37})
    monkeypatch.setattr(split, "priced", lambda **k: 0.75)
    _render(pipe, images = 2)
    assert ran.count("two") == 1
    ran.clear()
    _render(pipe)
    assert ran == ["one"] * 6
    assert pipe._unsloth_h3_last_stats["split"] == "one card was faster at a similar size"
    ran.clear()
    _render(pipe, images = 4)  # twice the work: its own try
    assert ran == ["one", "two", "one", "one", "one", "one", "one"]


def test_a_t4_pair_still_shares(pipe, monkeypatch):
    """The measured seconds of two T4: 9.2 against 6.3 a step for 4 pictures, 10.3 against 5.9 for one of 2048 px."""
    want = _render(pipe, images = 4)
    _arm(pipe, monkeypatch)
    _together(pipe, monkeypatch)
    ran = _clocked(pipe, monkeypatch, {1: 10.3, 4: 9.2}, {1: 5.9, 4: 6.3}, warm_up = 2.9)
    got = _render(pipe, images = 4)
    assert ran == ["one", "one", "two", "two", "two", "two"]
    assert pipe._unsloth_h3_last_stats["split"] == "on"
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    ran.clear()
    _render(pipe, images = 4)
    assert ran == ["two"] * 6
    ran.clear()
    _render(pipe)  # another number of pictures: its own trial
    assert ran == ["one"] + ["two"] * 5
    split.drop(pipe)


def test_a_longer_prompt_keeps_the_answer(pipe, monkeypatch):
    _arm(pipe, monkeypatch)
    ran = _clocked(pipe, monkeypatch, {1: 10.3}, {1: 5.9})
    _render(pipe)
    asked, real = [], split._rows
    monkeypatch.setattr(split, "_rows", lambda jobs: asked.append(real(jobs)) or asked[-1])
    ran.clear()
    _render(pipe)
    rows = asked[-1]
    _render(pipe, prompt = "a cat on a mat")
    assert rows < asked[-1]
    assert ran == ["two"] * 12
    split.drop(pipe)


def test_stop_after_a_lost_step_does_not_run_it_again(pipe, monkeypatch):
    import threading

    _arm(pipe, monkeypatch)
    ran = _clocked(pipe, monkeypatch, {1: 3.03}, {1: 4.83})
    cancel, real = threading.Event(), split.StepSplit.run

    def stopped(self, *a):
        cancel.set()
        real(self, *a)

    monkeypatch.setattr(split.StepSplit, "run", stopped)
    with h3i.deferred_te_stop_scope(cancel), pytest.raises(RuntimeError):
        _render(pipe)
    assert ran == ["one", "one", "two"]
    assert not {split.SPLIT_ATTR, split.TRIAL_ATTR} & set(pipe.transformer.__dict__)


def test_two_cards_that_become_slower_stop_sharing(pipe, monkeypatch):
    _arm(pipe, monkeypatch)
    shared = {1: 5.9}
    ran = _clocked(pipe, monkeypatch, {1: 10.3}, shared)
    _render(pipe)
    shared[1] = 12.0
    ran.clear()
    _render(pipe)
    assert ran == ["two", "two", "one", "one", "one", "one"]


def test_a_timed_step_replaces_the_speed_probe(pipe, monkeypatch):
    """A cool card's probe reads 56 TOPS where a real T4 step reaches 20: 1536 px was then kept on one card."""
    card = dict(blocks = 50, block_bytes = int(0.398e9), hidden = 5376, link = (10.5, 56.0))
    assert split.priced(rows = 2319, **card) > split.MIN_GAIN
    assert split.priced(rows = 2319, whole_s = 4.4, **card) < split.MIN_GAIN
    assert split.priced(rows = 2319, whole_s = 1.6, **card) > split.MIN_GAIN


def test_a_failing_trial_finishes_the_image_on_one_card(pipe, monkeypatch):
    want = _render(pipe)
    _arm(pipe, monkeypatch)
    ran = _clocked(pipe, monkeypatch, {1: 10.3}, {1: 5.9})

    def full(self, i):
        raise torch.OutOfMemoryError("CUDA out of memory on the second card")

    monkeypatch.setattr(split.BlockFeeder, "take", full)
    monkeypatch.setattr(cards, "record", lambda p, _plan: None)
    got = _render(pipe)
    assert ran == ["one", "one", "two", "one", "one", "one"]
    assert torch.equal(got[0], want[0]) and pipe._unsloth_h3_split_card is None
    assert split.TRIAL_ATTR not in pipe.transformer.__dict__


def test_stop_during_the_trial_leaves_nothing_armed(pipe, monkeypatch):
    _arm(pipe, monkeypatch)
    ran = _clocked(pipe, monkeypatch, {1: 10.3}, {1: 5.9})

    def stop(p, i, t, kw):
        p._interrupt = i == 2
        return {}

    _render(pipe, callback_on_step_end = stop)
    assert ran == ["one", "one", "two"]
    assert not {split.SPLIT_ATTR, split.TRIAL_ATTR} & set(pipe.transformer.__dict__)
    ran.clear()
    _render(pipe)
    assert ran == ["two"] * 6
    split.drop(pipe)


def test_one_card_never_reads_the_clock(pipe, monkeypatch):
    monkeypatch.delitem(pipe.__dict__, "_unsloth_h3_split_times", raising = False)
    monkeypatch.setattr(card_trial, "applies", lambda card: True)
    monkeypatch.setattr(card_trial, "finished", lambda card: pytest.fail("a card was waited for"))
    _render(pipe)
    assert "_unsloth_h3_split_times" not in pipe.__dict__
