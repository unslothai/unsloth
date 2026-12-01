# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Permanent G1 guard for the intra-call / family batching paths of Studio images: a single run is never worse for
batching existing. Any PR touching these files must keep this file green:

  diffusion_cfg_batch.py, diffusion_cfg_pair.py (CFG cond/uncond in one forward or one block upload),
  diffusion_minimax_h3_image_batch.py, diffusion_minimax_h3_image_batch_race.py (H3-Image lockstep / batched forward),
  diffusion_moss_image.py (layer-major batch), diffusion_qwenimage21.py (per-row layout, text-length runs),
  diffusion_sd_controls.py (SD / SDXL CLIP chunk-count runs), diffusion_flux3.py / diffusion_anima.py (rows in one
  modular call), diffusion_multigpu.py (UNSLOTH_DIFFUSION_BATCH_SPLIT).

G1 (a single run): one request alone, with N=1 or with batch_size > 1 / a prompt or seed list inside that request.
Its clauses, named in each test's docstring:
  G1a no wait: no timer, partner wait or cross-request hold enters the call;
  G1b same bytes: output identical to the path's kill switch (where the path engages at N > 1 by design, N=1 must
      not engage it at all);
  G1c no reservation: no extra VRAM / host-RAM headroom and no measurement / verdict store for a batch shape;
  G1d no cache churn: never declines, evicts or recompiles a CUDA graph / compiled entry because of a batch shape.

CPU only: tiny stub modules, no weights, no downloads. Whole file well under 30 s."""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_TESTS = Path(__file__).resolve().parent
for _p in (_TESTS.parent, _TESTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core.inference import diffusion_cfg_batch as cb  # noqa: E402


def _no_wait(monkeypatch):
    """G1a probe: any sleep / Event.wait / Condition.wait on the calling thread fails the test (other threads, such
    as tqdm's monitor, keep the real ones)."""
    import threading

    me = threading.get_ident()
    try:  # tqdm's monitor thread start waits on an Event: not a wait of the render
        import tqdm
        monkeypatch.setattr(tqdm.tqdm, "monitor_interval", 0)
    except ImportError:
        pass

    def guard(real):
        def probe(*a, **k):
            if threading.get_ident() == me:
                raise AssertionError("a single run entered a wait")
            return real(*a, **k)

        return probe

    monkeypatch.setattr(time, "sleep", guard(time.sleep))
    monkeypatch.setattr(threading.Event, "wait", guard(threading.Event.wait))
    monkeypatch.setattr(threading.Condition, "wait", guard(threading.Condition.wait))


# --- CFG batch (diffusion_cfg_batch / diffusion_cfg_pair) ------------------------------------------------------------


class Flux2Transformer2DModel(torch.nn.Module):
    """Stateless FLUX.2-klein call shape; rows independent, records each call's batch."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.linspace(0.5, 1.5, 8))
        self.calls = []

    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        txt_ids,
        img_ids,
        guidance = None,
        joint_attention_kwargs = None,
        return_dict = False,
    ):
        self.calls.append(int(hidden_states.shape[0]))
        text = encoder_hidden_states.mean(dim = 1, keepdim = True)
        return (hidden_states * self.w + text + timestep.view(-1, 1, 1) + img_ids.float().mean(),)


class HiDreamImageTransformer2DModel(Flux2Transformer2DModel):
    pass


class FluxTransformer2DModel(Flux2Transformer2DModel):
    pass


for _cls in (Flux2Transformer2DModel, HiDreamImageTransformer2DModel, FluxTransformer2DModel):
    _cls.__module__ = "diffusers.models.fake"


def _offloaded(module):
    sub = torch.nn.Linear(1, 1)
    module.add_module("offloaded_group", sub)
    sub._diffusers_hook = types.SimpleNamespace(hooks = {"group_offloading": object()})
    return module


class _Pipe:
    def __init__(self, transformer):
        self.transformer = transformer


def _cfg_loop(
    model,
    batch = 1,
    steps = 5,
):
    """diffusers FLUX.2 loop: one latent object per step, cond then uncond call on it, CFG combine."""
    g = torch.Generator().manual_seed(0)
    latents = torch.randn(batch, 4, 8, generator = g)
    pos, neg = torch.randn(batch, 5, 8, generator = g), torch.randn(batch, 5, 8, generator = g)
    txt_ids, img_ids = torch.zeros(batch, 5, 4), torch.ones(batch, 4, 4)
    preds = []
    for i in range(steps):
        t = torch.full((batch,), 1.0 - i / steps)
        x = latents.clone()
        kw = dict(timestep = t, txt_ids = txt_ids, img_ids = img_ids, return_dict = False)
        c = model(hidden_states = x, encoder_hidden_states = pos, **kw)[0]
        u = model(hidden_states = x, encoder_hidden_states = neg, **kw)[0]
        pred = u + 4.0 * (c - u)
        latents = latents - 0.1 * pred
        preds.append(pred)
    return latents, preds


@pytest.fixture
def cfg_env(monkeypatch, tmp_path):
    for name in (cb.CFG_BATCH_ENV, cb.COMPILED_RESIDENT_ENV, cb.VERDICTS_ENV):
        monkeypatch.delenv(name, raising = False)
    store = tmp_path / "verdicts.json"
    monkeypatch.setenv(cb.VERDICTS_FILE_ENV, str(store))
    return store


def _cfg_run(
    monkeypatch,
    *,
    offloaded,
    batch,
    mode = None,
    speed_mode = None,
):
    if mode is None:
        monkeypatch.delenv(cb.CFG_BATCH_ENV, raising = False)
    else:
        monkeypatch.setenv(cb.CFG_BATCH_ENV, mode)
    model = Flux2Transformer2DModel()
    if offloaded:
        _offloaded(model)
    pipe = _Pipe(model)
    declined = cb.install_cfg_batch(
        pipe, offload_policy = "group" if offloaded else "none", speed_mode = speed_mode
    )
    out = _cfg_loop(model, batch = batch)
    status = cb.cfg_batch_status(pipe)
    cb.end_cfg_batch_render(pipe)
    cb.uninstall_cfg_batch(pipe)
    return out, model.calls, declined, status


@pytest.mark.parametrize("batch", [1, 2])
def test_cfg_batch_resident_cpu_single_request_is_the_kill_switch_bytes(
    cfg_env, monkeypatch, batch
):
    """G1a + G1b + G1c: a resident denoiser off CUDA arms the router but never doubles a call (no device timer to
    price it): the same bytes and per-call batches as UNSLOTH_DIFFUSION_CFG_BATCH=0, no sleep, no verdict stored."""
    (ref, ref_preds), ref_calls, declined, _ = _cfg_run(
        monkeypatch, offloaded = False, batch = batch, mode = "0"
    )
    assert declined == f"{cb.CFG_BATCH_ENV}=0"
    _no_wait(monkeypatch)
    (got, preds), calls, declined, status = _cfg_run(monkeypatch, offloaded = False, batch = batch)
    assert declined is None  # armed: this checks the armed path, not a decline
    assert calls == ref_calls == [batch] * 10
    assert status["batched_steps"] == 0 and "no device timer" in (status["shape_off"] or "")
    assert torch.equal(got, ref) and all(torch.equal(a, b) for a, b in zip(preds, ref_preds))
    assert not cfg_env.exists()


@pytest.mark.parametrize("batch", [1, 2])
def test_cfg_batch_offloaded_engages_inside_one_request_without_waits_or_row_change(
    cfg_env, monkeypatch, batch
):
    """G1a + G1b + G1c for the one CFG path that engages at N=1 by design (an offloaded load doubles cond + uncond
    into one call from step 2, documented "not always bit-exact": it trades GEMM tiling, not rows). On rows that are
    independent the merge / predict / split wiring returns the kill switch's bytes, enters no wait, and writes no
    verdict (untimed, off CUDA). The bit-exact request is speed_mode=off (next test)."""
    (ref, ref_preds), ref_calls, _, _ = _cfg_run(monkeypatch, offloaded = True, batch = batch, mode = "0")
    _no_wait(monkeypatch)
    (got, preds), calls, declined, status = _cfg_run(monkeypatch, offloaded = True, batch = batch)
    assert declined is None
    assert ref_calls == [batch] * 10
    assert (
        calls == [batch, batch] + [2 * batch] * 4
    )  # engaged: one doubled call per guided step from step 2
    assert status["batched_steps"] == 4 and status["hits"] == 4 and status["misses"] == 0
    assert torch.equal(got, ref) and all(torch.equal(a, b) for a, b in zip(preds, ref_preds))
    assert not cfg_env.exists()


@pytest.mark.parametrize("offloaded", [False, True])
def test_cfg_batch_speed_mode_off_is_never_armed(cfg_env, monkeypatch, offloaded):
    """G1b: an explicit speed_mode=off request (the bit-identical reference path) keeps one branch per call: the
    router is not installed and the denoiser's forward slot is untouched."""
    model = Flux2Transformer2DModel()
    if offloaded:
        _offloaded(model)
    pipe = _Pipe(model)
    why = cb.install_cfg_batch(
        pipe, offload_policy = "group" if offloaded else "none", speed_mode = "off"
    )
    assert why is not None and "speed_mode=off" in why
    assert "forward" not in model.__dict__ and cb.router_for(pipe) is None


def test_cfg_batch_never_displaces_cuda_graphs_or_a_compiled_resident_denoiser(
    cfg_env, monkeypatch
):
    """G1d: a pipe replaying CUDA graphs, a denoiser compiled whole, or compiled blocks kept resident (not on the
    compiled-resident list) decline the router, so no doubled shape ever reaches a captured graph or a compiled
    entry of the cond-only shape."""
    model = Flux2Transformer2DModel()
    pipe = _Pipe(model)
    pipe._unsloth_cuda_graphs = {"captured": True}
    assert cb.install_cfg_batch(pipe, offload_policy = "none") == "the denoiser replays CUDA graphs"
    assert "forward" not in model.__dict__

    whole = Flux2Transformer2DModel()
    whole._compiled_call_impl = lambda *a, **k: None
    assert cb.install_cfg_batch(_Pipe(whole), offload_policy = "none") == "denoiser is compiled whole"

    blocks = Flux2Transformer2DModel()
    monkeypatch.setattr(cb, "compiled_denoiser", lambda m: "compiled blocks")
    assert (
        cb.install_cfg_batch(_Pipe(blocks), offload_policy = "none") == "compiled blocks and resident"
    )
    assert "forward" not in blocks.__dict__


def test_cfg_batch_router_passes_through_under_dynamo_tracing(cfg_env, monkeypatch):
    """G1d: while Dynamo traces, the armed router calls the plain forward with the request's own batch (no doubled
    shape is traced, so no batch-2 entry joins or evicts the compile cache)."""
    model = _offloaded(Flux2Transformer2DModel())
    pipe = _Pipe(model)
    assert cb.install_cfg_batch(pipe, offload_policy = "group") is None
    router = cb.router_for(pipe)
    router._is_compiling = lambda: True
    _cfg_loop(model, batch = 1)
    assert model.calls == [1] * 10 and router.stats["batched_steps"] == 0
    assert router.stats["plain_calls"] == 0  # not even the router's bookkeeping ran
    cb.uninstall_cfg_batch(pipe)


def test_cfg_batch_memory_gate_reads_nothing_off_cuda(cfg_env, monkeypatch):
    """G1c: the doubled call's memory gate only reads free memory (never reserves); off CUDA it reads nothing at
    all, and a plain first-branch call off CUDA records no activation peak."""
    monkeypatch.setattr(cb, "_usable_free_mib", lambda d: pytest.fail("read free memory off CUDA"))
    router = cb.CfgBatchRouter(Flux2Transformer2DModel(), reason = "t")
    shape = cb._Shape(((1, 4, 8),))
    shape.activation_mib = 10**9
    assert router._memory_ok(torch.zeros(1), shape) is True
    shape2 = cb._Shape(((1, 4, 8),))
    router._measured_plain(
        (),
        dict(
            hidden_states = torch.zeros(1, 4, 8),
            timestep = torch.zeros(1),
            encoder_hidden_states = torch.zeros(1, 5, 8),
            txt_ids = torch.zeros(1, 5, 4),
            img_ids = torch.zeros(1, 4, 4),
        ),
        torch.zeros(1, 4, 8),
        shape2,
    )
    assert shape2.activation_mib is None


def test_cfg_pair_declines_a_resident_denoiser(cfg_env):
    """G1b: block-level CFG pairing (diffusion_cfg_pair) only arms on a streamed denoiser; a resident one keeps the
    plain forward (and the pairing itself keeps every block call's own shapes: bit-identical by construction)."""
    pipe = _Pipe(Flux2Transformer2DModel())
    assert cb.cfg_pair_decline(pipe, offload_policy = "none") == "the denoiser stays on the card"


def test_hidream_pipeline_batches_its_own_branches_and_the_router_stays_out(cfg_env):
    """G1b + G1d: HiDream's pipeline already doubles its latents for CFG (torch.cat([latents] * 2), unchanged by
    #20105 / #20135, which only toggled cross-request batching): the router never arms on it."""
    model = HiDreamImageTransformer2DModel()
    assert cb.cfg_policy(model)[0] == "pipeline"
    pipe = _Pipe(model)
    assert cb.install_cfg_batch(pipe, offload_policy = "none") is not None
    assert "forward" not in model.__dict__


# --- MiniMax-H3-Image lockstep / batched forward ---------------------------------------------------------------------


@pytest.fixture(scope = "module")
def h3():
    pytest.importorskip("diffusers")
    try:
        from core.inference import diffusion_minimax_h3_image as h3i
    except Exception as exc:  # noqa: BLE001 - a broken diffusers / transformers pair
        pytest.skip(
            reason = f"H3-Image module does not import with this diffusers / transformers pair: {exc}"
        )
    return h3i


@pytest.mark.parametrize("mode", ["1", None, "0"])
def test_h3_one_image_never_reaches_lockstep_batched_forward_or_the_race(h3, monkeypatch, mode):
    """G1a + G1b + G1c: one image is refused before any placement, room, race verdict or batch cap is read, under the
    forced, Auto and off settings alike, so it runs the unchanged single-image path (_render_one)."""
    from core.inference import diffusion_minimax_h3_image_batch as hb
    from core.inference import diffusion_minimax_h3_image_batch_race as race

    if mode is None:
        monkeypatch.delenv(hb.BATCHED_ENV, raising = False)
    else:
        monkeypatch.setenv(hb.BATCHED_ENV, mode)
    pipe = object.__new__(h3.MiniMaxH3ImagePipeline)
    for name in ("_placement", "_dit_streamer", "_together_room", "_measured_size", "_batch_cap"):
        monkeypatch.setattr(
            h3.MiniMaxH3ImagePipeline, name, lambda *a, _n = name, **k: pytest.fail(f"{_n} read")
        )
    monkeypatch.setattr(race, "state_of", lambda p: pytest.fail("race state read for one image"))
    assert pipe._together_refusal(1, (1024, 1024, 6)) == "one image"
    assert race.measured_size(pipe, 1024, 1024, 6, 1) is None
    assert hb.batch_cap(1, 1e9, 0.0, 0.0, measured = 1) == 1


def test_h3_batched_row_ops_at_one_row_are_the_stock_kernel_call(h3, monkeypatch):
    """G1b: the batch-aware row-mod ops and step merge are pass-through at batch 1: the same kernel call with the same
    tensor objects (no flatten, no repeat, no cat), so a one-image forward is the stock forward."""
    from core.inference import diffusion_minimax_h3_image_batch as hb

    seen = []
    rowmod = types.SimpleNamespace(
        modulate = lambda *a: seen.append(("m", a)) or a[0],
        gated_residual = lambda *a: seen.append(("g", a)) or a[0],
    )
    x, s, t, idx = (
        torch.randn(1, 3, 4),
        torch.randn(2, 4),
        torch.randn(2, 4),
        torch.tensor([0, 0, 1]),
    )
    assert hb.batched_modulate(rowmod, x, s, t, idx) is x
    assert hb.batched_gated_residual(rowmod, x, s, x.clone(), idx) is x
    assert seen[0][1][0] is x and seen[0][1][3] is idx and seen[1][1][3] is idx
    call = {"hidden_states": x, "encoder_hidden_states": torch.zeros(1, 2, 4)}
    merged = hb.merge_step_calls([call])
    assert merged == call and merged["hidden_states"] is x


# --- MOSS-Image layer-major batch ------------------------------------------------------------------------------------


@pytest.fixture(scope = "module")
def moss():
    pytest.importorskip("diffusers")
    pytest.importorskip("transformers")
    from core.inference import diffusion_moss_image

    return diffusion_moss_image


def _moss_render(moss, model, rows):
    """The MOSS pipeline with CFG + skip layer: ``rows`` = [(text length, seed)] in ONE request."""
    pipe = moss.MOSSImagePipeline(transformer = model, scheduler = moss.MOSSImageScheduler())
    pipe.set_progress_bar_config(disable = True)

    def embeds(spec):
        width = max(n for n, _ in spec)
        text, mask = (
            torch.zeros(len(spec), width, 24),
            torch.zeros(len(spec), width, dtype = torch.bool),
        )
        for i, (n, seed) in enumerate(spec):
            text[i, :n] = torch.randn(n, 24, generator = torch.Generator().manual_seed(seed))
            mask[i, :n] = True
        return text, mask

    text, mask = embeds([(n, 100 + s) for n, s in rows])
    neg, neg_mask = embeds([(2, 4)] * len(rows))
    with torch.no_grad():
        return pipe(
            prompt_embeds = text,
            prompt_attention_mask = mask,
            negative_prompt_embeds = neg,
            negative_prompt_attention_mask = neg_mask,
            generator = [torch.Generator().manual_seed(s) for _, s in rows],
            height = 64,
            width = 96,
            num_inference_steps = 3,
            guidance_scale = 2.5,
            uncond_skip_layers = (2,),
            output_type = "latent",
        ).images


def test_moss_one_image_request_is_the_kill_switch_bytes(moss, monkeypatch):
    """G1a + G1b: a one-image MOSS request on an offloaded DiT (where layer-major would engage for 2+ rows) runs every
    forward per sample: zero layer-major forwards, and the same bytes as UNSLOTH_MOSS_LAYER_MAJOR=0."""
    from test_diffusion_moss_layer_major import _tiny

    model = _tiny(moss)
    monkeypatch.delenv(moss.LAYER_MAJOR_ENV, raising = False)
    moss.layer_major_stats(reset = True)
    _no_wait(monkeypatch)
    on = _moss_render(moss, model, [(5, 1)])
    stats = moss.layer_major_stats(reset = True)
    assert stats["forwards"] == 0 and stats["serial"] == {}
    monkeypatch.setenv(moss.LAYER_MAJOR_ENV, "0")
    off = _moss_render(moss, model, [(5, 1)])
    assert torch.equal(on, off)


def test_moss_two_image_request_rows_equal_their_solo_renders(moss, monkeypatch):
    """G1b at batch_size 2 in ONE request: layer-major engages and each row is bit-identical to that image rendered
    alone (the kill switch's per-sample batch is only close: its batch-2 modulation GEMM rounds differently)."""
    from test_diffusion_moss_layer_major import _tiny

    model = _tiny(moss)
    monkeypatch.delenv(moss.LAYER_MAJOR_ENV, raising = False)
    moss.layer_major_stats(reset = True)
    both = _moss_render(moss, model, [(5, 1), (3, 2)])
    assert moss.layer_major_stats(reset = True)["forwards"] > 0
    for i, row in enumerate([(5, 1), (3, 2)]):
        assert torch.equal(both[i], _moss_render(moss, model, [row])[0])


# --- Qwen-Image-2.1 per-row layout / text-length runs, SD / SDXL chunk runs, FLUX.3 / Anima rows ---------------------


class QwenImage21Transformer2DModel(torch.nn.Module):
    pass


def test_qwen21_one_prompt_never_tokenizes_or_lays_out_rows(monkeypatch):
    """G1a + G1b: one job (or one prompt repeated as batch_size 2) is one run without a tokenizer pass; a one-row
    text mask never builds per-row RoPE tables (the stock row-0 layout)."""
    from core.inference import diffusion_qwenimage21 as q21

    monkeypatch.setattr(q21, "_prompt_tokens", lambda *a: pytest.fail("tokenized a single run"))
    monkeypatch.setattr(
        q21, "mixed_lengths_batch", lambda *a, **k: pytest.fail("mixed batch probe")
    )
    pipe = types.SimpleNamespace(transformer = QwenImage21Transformer2DModel())
    one = [("a cat", 1)]
    two = [("a cat", 1), ("a cat", 2)]
    assert q21.text_length_runs(pipe, one) == [one]
    assert q21.text_length_runs(pipe, two) == [two]
    assert q21.layout_groups(pipe, one) == [[0]]
    assert q21._rows_for(None, None, None, torch.ones(1, 7, dtype = torch.bool), [], "cpu") is None


def test_sd_chunk_runs_keep_one_prompt_whole(monkeypatch):
    """G1a + G1b: SD / SDXL chunk-count runs (#19745) never split or encode-probe a single prompt (N=1 or one prompt
    at batch_size 2): one run, the call the kill-free path makes."""
    from core.inference import diffusion_sd_controls as sdc

    monkeypatch.setattr(sdc, "_clip_chunk_counts", lambda *a, **k: pytest.fail("chunk probe"))
    monkeypatch.setattr(sdc, "weighting_engaged", lambda *a, **k: pytest.fail("weighting probe"))
    one = [("a cat", 1)]
    two = [("a cat", 1), ("a cat", 2)]
    assert sdc.chunk_count_runs(None, None, None, one) == [one]
    assert sdc.chunk_count_runs(None, None, None, two) == [two]


@pytest.mark.parametrize("env", [None, "0"])
def test_flux3_and_anima_one_row_is_one_call_whatever_the_switch(monkeypatch, env):
    """G1b: FLUX.3 (#20071) and Anima row grouping return the one-call-per-row plan for a single row before reading
    the text step, encoder or tokenizer, with UNSLOTH_DIFFUSION_FLUX3_BATCH / UNSLOTH_DIFFUSION_ANIMA_BATCH on or off."""
    pytest.importorskip("diffusers")
    from core.inference import diffusion_anima as anima
    from core.inference import diffusion_flux3 as f3

    for name in (f3.BATCH_ROWS_ENV, anima.BATCH_ROWS_ENV):
        if env is None:
            monkeypatch.delenv(name, raising = False)
        else:
            monkeypatch.setenv(name, env)
    monkeypatch.setattr(f3, "_text_step", lambda *a: pytest.fail("FLUX.3 text step read"))
    gen = torch.Generator().manual_seed(3)
    groups, encoded, text_args = f3._Flux3KleinPipelineMixin._row_groups(
        None,
        None,
        [("a cat", gen, 1)],
        height = 64,
        width = 64,
        latents = None,
        max_sequence_length = 512,
        negative = None,
        seeded_noise = True,
    )
    assert groups == [[0]] and encoded == {} and text_args is None
    assert anima._AnimaPipelineMixin._row_groups(
        None, None, [("a cat", gen, 1)], None, [gen], str
    ) == [[0]]
    tok = types.SimpleNamespace(t5_tokenizer = lambda *a, **k: pytest.fail("tokenized"))
    assert anima.prompt_length_runs(tok, [("a cat", 1)]) == [[("a cat", 1)]]


# --- multi-GPU batch split (diffusion_multigpu UNSLOTH_DIFFUSION_BATCH_SPLIT) ----------------------------------------


@pytest.mark.parametrize("env", [None, "0"])
def test_batch_split_never_engages_or_waits_for_one_row(monkeypatch, env):
    """G1a + G1b: a batch of one never splits across cards: _batch_split returns before any replica, worker or
    partner wait (run_pair), with UNSLOTH_DIFFUSION_BATCH_SPLIT on or off. An even batch inside one request is what
    engages it (checked so this test cannot pass on a dead path)."""
    pytest.importorskip("diffusers")
    from core.inference import diffusion_multigpu as mg

    if env is None:
        monkeypatch.delenv(mg.BATCH_SPLIT_ENV, raising = False)
    else:
        monkeypatch.setenv(mg.BATCH_SPLIT_ENV, env)
    model = FluxTransformer2DModel()
    router = mg.CfgParallelRouter(
        model,
        primary = "cpu",
        secondary = "cpu",
        replica_factory = lambda: pytest.fail("built a replica for one row"),
    )
    pairs = []
    monkeypatch.setattr(router, "run_pair", lambda *a, **k: pairs.append(1))
    _no_wait(monkeypatch)

    def kw(b):
        return dict(
            hidden_states = torch.zeros(b, 4, 8),
            encoder_hidden_states = torch.zeros(b, 5, 8),
            timestep = torch.zeros(b),
            img_ids = torch.zeros(4, 3),
            txt_ids = torch.zeros(5, 3),
            return_dict = False,
        )

    one = kw(1)
    assert router._batch_split(one["hidden_states"], (), one) is None
    assert pairs == [] and router.stats.get("batch_splits", 0) == 0
    assert router.stats["batch_split_skip"] is None
    two = kw(2)
    router._batch_split(two["hidden_states"], (), two)
    assert pairs == ([] if env == "0" else [1])
