# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.3 multi-image requests on two cards: where the batch split can run, the rows of a request reach the denoiser
two at a time and each card renders one image at batch 1, from the first step on, so every image is the one-card
render of that image. An odd last image, one card, or the kill switch keep one image per call. CPU only."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_families as families  # noqa: E402
from core.inference import diffusion_multigpu as mg  # noqa: E402
from core.inference import diffusion_sequence_parallel as sp  # noqa: E402
from core.inference.diffusion_flux3 import (  # noqa: E402
    FLUX3_KLEIN_BASE_FAMILY_NAME,
    FLUX3_KLEIN_FAMILY_NAME,
)

Flux3Transformer2DModel = getattr(diffusers, "Flux3Transformer2DModel", None)
needs_flux3 = pytest.mark.skipif(
    Flux3Transformer2DModel is None,
    reason = "diffusers < 0.42 has no Flux3Transformer2DModel (Python 3.10 pins 0.41.0)",
)

STEPS = 4
IMG, TXT = 24, 16
CH, JOINT = 8, 16


def _family(name):
    return next(f for f in families._FAMILIES if f.name == name)


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.setenv(sp.SP_ENV, "force")
    for env in (mg.BATCH_SPLIT_ENV, mg.FLUX3_ROWS_PAIRS_ENV, D.FLUX3_ROWS_SERIAL_ENV):
        monkeypatch.delenv(env, raising = False)
    for k in list(sp.STATS):
        sp.STATS[k] = None if k == "last_error" else 0


# ----------------------------------------------------------------------------------------------- the pairing plan


def _jobs(n, prompt = "a"):
    return [(prompt, i) for i in range(n)]


@pytest.mark.parametrize(
    "n, plan",
    [(2, [[0, 1]]), (3, [[0, 1], [2]]), (4, [[0, 1], [2, 3]]), (5, [[0, 1], [2, 3], [4]])],
)
def test_pairs_plan_two_rows_per_call_and_an_odd_tail_alone(n, plan):
    jobs = _jobs(n)
    for name in (FLUX3_KLEIN_FAMILY_NAME, FLUX3_KLEIN_BASE_FAMILY_NAME):
        chunks = D._generation_chunks(_family(name), jobs, 1, rows_alone = True, rows_pairs = True)
        assert chunks == [[jobs[i] for i in c] for c in plan]


def test_without_window_keys_pair_only_rows_of_one_prompt():
    jobs = [("a", 1), ("b", 2), ("b", 3), ("a", 4), ("a", 5)]
    chunks = D._generation_chunks(
        _family(FLUX3_KLEIN_FAMILY_NAME), jobs, 1, rows_alone = True, rows_pairs = True
    )
    assert chunks == [[("a", 1)], [("b", 2), ("b", 3)], [("a", 4), ("a", 5)]]


def test_distinct_prompts_pair_only_adjacent_matching_windows(monkeypatch):
    from core.inference import diffusion_flux3 as f3

    monkeypatch.delenv("UNSLOTH_DIFFUSION_FLUX3_MIXED_PAIRS", raising = False)
    monkeypatch.delenv(f3.BATCH_ROWS_ENV, raising = False)
    windows = {"a": 80, "b": 80, "c": 160, "d": 160}
    monkeypatch.setattr(f3, "flux3_row_key", lambda pipe, text: windows.get(text))

    def plan(texts, distilled = True):
        jobs = [(p, 17 + i) for i, p in enumerate(texts)]
        chunks = D._generation_chunks(
            _family(FLUX3_KLEIN_FAMILY_NAME if distilled else FLUX3_KLEIN_BASE_FAMILY_NAME),
            jobs,
            1,
            pipe = SimpleNamespace(is_distilled = distilled),
            rows_alone = True,
            rows_pairs = True,
        )
        assert [job for chunk in chunks for job in chunk] == jobs
        return [len(chunk) for chunk in chunks]

    assert plan("abcd") == [2, 2]
    assert plan("acd") == [1, 2]
    assert plan("xyab") == [1, 1, 2]
    assert plan("abbcd") == [1, 2, 2]
    assert plan("abc", distilled = False) == [1, 1, 1]
    monkeypatch.setenv(f3.BATCH_ROWS_ENV, "0")
    assert plan("abcc") == [1, 1, 2]
    monkeypatch.delenv(f3.BATCH_ROWS_ENV)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_FLUX3_MIXED_PAIRS", "0")
    assert plan("abcc") == [1, 1, 2]


def test_pair_leftover_windows_by_position(monkeypatch):
    from core.inference import diffusion_flux3 as f3

    for env in (
        f3.BATCH_ROWS_ENV,
        "UNSLOTH_DIFFUSION_FLUX3_MIXED_PAIRS",
        "UNSLOTH_DIFFUSION_FLUX3_WINDOW_REORDER",
    ):
        monkeypatch.delenv(env, raising = False)
    windows = {"a": 80, "b": 160, "c": 80, "d": 160}
    monkeypatch.setattr(f3, "flux3_row_key", lambda pipe, text: windows.get(text))

    def plan(texts):
        jobs = [(p, 555 + i) for i, p in enumerate(texts)]
        order = []
        chunks = D._generation_chunks(
            _family(FLUX3_KLEIN_FAMILY_NAME),
            jobs,
            1,
            pipe = SimpleNamespace(is_distilled = True),
            rows_alone = True,
            rows_pairs = True,
            row_order = order,
        )
        assert [job for chunk in chunks for job in chunk] == [
            jobs[i] for i in (order or range(len(jobs)))
        ]
        return [[seed - 555 for _, seed in chunk] for chunk in chunks]

    assert plan("abcd") == [[0, 2], [1, 3]]
    assert plan("abc") == [[0, 2], [1]]
    assert plan("axbycd") == [[0, 4], [1], [2, 5], [3]]
    assert plan("abac") == [[0], [1], [2, 3]]
    assert plan("abbc") == [[0, 3], [1, 2]]
    monkeypatch.setenv("UNSLOTH_DIFFUSION_FLUX3_WINDOW_REORDER", "0")
    assert plan("abcd") == [[0], [1], [2], [3]]
    assert plan("acbd") == [[0, 1], [2, 3]]


def test_flux3_ordered_prefix_survives_split_and_duplicate_jobs():
    images, seeds, ready = [], [], {}
    order = [0, 2, 1, 3]
    jobs = [("short", 7), ("long", 9), ("short", 7), ("other long", 7)]

    def finish(indices):
        D._append_flux3_rows(images, seeds, order, ready, [jobs[i] for i in indices], list(indices))

    finish([0, 2])
    assert (images, seeds) == ([0], [7])
    finish([1])
    assert (images, seeds) == ([0, 1, 2], [7, 9, 7])
    finish([3])
    assert (images, seeds) == ([0, 1, 2, 3], [7, 9, 7, 7])
    assert not ready


def test_without_pairs_rows_stay_alone_and_without_rows_alone_the_batch_is_whole():
    jobs = _jobs(4)
    fam = _family(FLUX3_KLEIN_FAMILY_NAME)
    assert D._generation_chunks(fam, jobs, 1, rows_alone = True) == [[j] for j in jobs]
    # UNSLOTH_DIFFUSION_FLUX3_ROWS_SERIAL=0: today's batched call, pairs or not
    assert D._generation_chunks(fam, jobs, 1, rows_pairs = True) == [jobs]


# ------------------------------------------------------------------------------------ the backend's pairing decision


class _Pipe:
    pass


class _Backend:
    def __init__(self):
        self._flux3_pair_logged = None


def _state(name = FLUX3_KLEIN_FAMILY_NAME, pipe = None):
    return SimpleNamespace(family = _family(name), pipe = pipe if pipe is not None else _Pipe())


def _pairs(state, guidance = 1.0):
    return D.DiffusionBackend._flux3_rows_pairs(_Backend(), state, guidance)


def test_one_card_keeps_one_image_per_call():
    # no router on the pipeline: the load runs on one card
    assert mg.flux3_rows_pair_refusal(_Pipe()) == "CFG-parallel not armed"
    assert not _pairs(_state())


def test_kill_switch_keeps_one_image_per_call(monkeypatch):
    monkeypatch.setenv(mg.FLUX3_ROWS_PAIRS_ENV, "0")
    assert mg.flux3_rows_pair_refusal(_Pipe()) == f"{mg.FLUX3_ROWS_PAIRS_ENV}=0"
    assert not _pairs(_state())


def test_guided_base_keeps_one_image_per_call(monkeypatch):
    monkeypatch.setattr(mg, "flux3_rows_pair_refusal", lambda pipe: None)
    # the base runs CFG above its guidance threshold: two calls per step, the replica takes the guidance branch
    assert not _pairs(_state(FLUX3_KLEIN_BASE_FAMILY_NAME), guidance = 4.0)
    assert _pairs(_state(FLUX3_KLEIN_FAMILY_NAME), guidance = 4.0)


def test_generate_wires_pairs_only_behind_rows_alone():
    import inspect

    src = inspect.getsource(D.DiffusionBackend.generate)
    assert "rows_alone = len(jobs) > 1 and self._flux3_rows_alone(state, guidance)" in src
    assert "rows_pairs = rows_alone and self._flux3_rows_pairs(state, guidance)" in src
    assert "flux3_rows_pair_render(state.pipe, rows_pairs and len(chunk) == 2)" in src


# -------------------------------------------------------------------------------------- the router on two "cards"


def _model():
    torch.manual_seed(0)
    return Flux3Transformer2DModel(
        in_channels = CH,
        cond_in_channels = CH,
        num_layers = 1,
        num_single_layers = 2,
        attention_head_dim = 16,
        num_attention_heads = 4,
        joint_attention_dim = JOINT,
        timestep_channels = 16,
        mlp_ratio = 2.0,
        axes_dims_rope = (4, 4, 4, 4),
        flow_map = True,
    ).eval()


def _ids(img = IMG, txt = TXT):
    h, w = 4, -(-img // 4)
    grid = torch.stack(
        torch.meshgrid(torch.arange(h), torch.arange(w), indexing = "ij"), dim = -1
    ).reshape(-1, 2)
    img_ids = torch.zeros(img, 4)
    img_ids[:, 1:3] = grid[:img].float()
    txt_ids = torch.zeros(txt, 4)
    txt_ids[:, 3] = torch.arange(txt).float()
    return img_ids, txt_ids


def _inputs(batch, seed = 1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, IMG, CH, generator = g), torch.randn(batch, TXT, JOINT, generator = g)


def _loop(
    model,
    latents,
    emb,
    extra = None,
):
    """The distilled denoise loop: one call per step, ids shared by every sample (``[S, 4]``)."""
    img_ids, txt_ids = _ids()
    n = latents.shape[0]
    for i in range(STEPS):
        t = torch.full((n,), 0.9 - 0.2 * i)
        with torch.no_grad():
            out = model(
                hidden_states = latents,
                encoder_hidden_states = emb,
                img_ids = img_ids,
                txt_ids = txt_ids,
                timestep = t,
                target_timestep = t - 0.2,
                return_dict = False,
                **(extra or {}),
            )[0]
        latents = latents - 0.2 * out
    return latents


def _one_card_rows(
    latents,
    emb,
    extra_rows = None,
):
    """Each image rendered alone on one card (batch 1): the reference every paired image must equal."""
    model = _model()
    return torch.cat(
        [
            _loop(model, latents[j : j + 1], emb[j : j + 1], extra_rows[j] if extra_rows else None)
            for j in range(latents.shape[0])
        ]
    )


def _armed(factory = None):
    model = _model()
    built = []

    def make():
        if factory is not None:
            return factory()
        r = mg.build_replica(model, torch.device("cpu"))
        built.append(r)
        return r

    router = mg.CfgParallelRouter(model, primary = "cpu", secondary = "cpu", replica_factory = make)
    model.forward = router
    pipe = _Pipe()
    pipe.transformer = model
    mg._CFG_ROUTERS[pipe] = router
    return pipe, model, router, built


@needs_flux3
def test_a_pair_splits_from_the_first_step_and_each_image_is_its_one_card_render():
    latents, emb = _inputs(2)
    ref = _one_card_rows(latents, emb)
    pipe, model, router, built = _armed()
    assert mg.flux3_rows_pair_refusal(pipe) is None
    with mg.flux3_rows_pair_render(pipe, True):
        out = _loop(model, latents, emb)
    mg.end_cfg_render(pipe)
    # same shapes as a single render on each side: bit-exact, not just close
    assert torch.equal(out, ref)
    assert router.stats["batch_splits"] == STEPS, router.stats
    assert router.stats["sequence_splits"] == 0
    assert len(built) == 1
    assert not router.rows_paired


@needs_flux3
@pytest.mark.parametrize(
    "case", ["1536", "2048", "default", "off", "fits", "short", "lost", "unknown", "edit"]
)
def test_large_pair_reprices_one_row_after_the_encoder_loan(monkeypatch, case):
    from core.inference import diffusion_vae_oom as recovery

    pipe, model, router, built = _armed()
    pipe.is_distilled = True
    pipe.vae = torch.nn.Identity()
    layers = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(32)])
    pipe.text_encoder = torch.nn.Sequential(layers)
    monkeypatch.setenv("UNSLOTH_FLUX3_SPLIT_TE_LOAN", "0" if case == "off" else "1")
    if case == "default":
        monkeypatch.delenv("UNSLOTH_FLUX3_PAIR_TE_LOAN", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_FLUX3_PAIR_TE_LOAN", "1")
    monkeypatch.setattr(sp, "_card_identity", lambda dev: ("Tesla T4", (7, 5)))
    monkeypatch.setattr(recovery, "_host_free_mib", lambda: 8192)
    parked, returned = [], []
    monkeypatch.setattr(recovery, "_to_host", parked.append)
    monkeypatch.setattr(recovery, "_return_to", lambda layer, device: returned.append(layer))

    def room():
        if case == "unknown" or (case == "lost" and parked):
            return None, None
        freed = len(parked) == 16 and case != "short"
        return (5000 if freed or case == "fits" else 500), 15360

    try:
        assert router.build_at_load(4096) is None
        router.admitted_tokens = IMG - 1
        monkeypatch.setattr(router, "_secondary_free_total_mib", room)
        side = 1536 if case == "1536" else 2048
        kwargs = dict(height = side, width = side, image = 1 if case == "edit" else None)
        latents, emb = _inputs(2)
        with mg.flux3_rows_pair_render(pipe, True), mg.flux3_split_room(pipe, 16, kwargs):
            assert not parked
            out = _loop(model, latents, emb)
            assert not returned
        assert torch.equal(out, _one_card_rows(latents, emb))
        split = case in ("1536", "2048", "fits")
        assert router.stats["batch_splits"] == (STEPS if split else 0)
        assert router.stats["rows_alone_steps"] == (0 if split else STEPS)
        assert router.stats["sequence_splits"] == 0
        assert parked == (list(layers[:16]) if case in ("1536", "2048", "short", "lost") else [])
        assert returned == parked[::-1]
        assert router._lend_split_room is None and not router.rows_paired
        assert len(built) == 1
    finally:
        mg.uninstall_cfg_parallel(pipe)


@needs_flux3
def test_four_images_as_two_pairs_are_each_their_one_card_render():
    latents, emb = _inputs(4, seed = 3)
    ref = _one_card_rows(latents, emb)
    pipe, model, router, built = _armed()
    outs = []
    for lo in (0, 2):
        with mg.flux3_rows_pair_render(pipe, True):
            outs.append(_loop(model, latents[lo : lo + 2], emb[lo : lo + 2]))
        mg.end_cfg_render(pipe)
    assert torch.equal(torch.cat(outs), ref)
    assert router.stats["batch_splits"] == 2 * STEPS
    assert len(built) == 1


@needs_flux3
def test_the_odd_tail_takes_the_token_split():
    latents, emb = _inputs(1)
    pipe, model, router, _ = _armed()
    with mg.flux3_rows_pair_render(pipe, False):
        _loop(model, latents, emb)
    assert router.stats["batch_splits"] == 0
    # a fresh load learns one call per step at step 1, then splits by tokens
    assert router.stats["sequence_splits"] == STEPS - 1, router.stats


@needs_flux3
def test_an_edit_pair_carries_its_own_references():
    latents, emb = _inputs(2, seed = 5)
    g = torch.Generator().manual_seed(7)
    refs = torch.randn(2, 8, CH, generator = g)
    ref_ids = _ids(8)[0]
    rows = [
        {"image_cond_hidden_states": refs[j : j + 1], "image_cond_ids": ref_ids} for j in (0, 1)
    ]
    ref = _one_card_rows(latents, emb, rows)
    pipe, model, router, _ = _armed()
    with mg.flux3_rows_pair_render(pipe, True):
        out = _loop(
            model, latents, emb, {"image_cond_hidden_states": refs, "image_cond_ids": ref_ids}
        )
    assert torch.equal(out, ref)
    assert router.stats["batch_splits"] == STEPS


@needs_flux3
def test_a_pair_the_replica_cannot_take_runs_its_rows_one_by_one_on_the_source():
    """A refused split must not run the pair at batch 2 on one card: each row runs alone, still the one-card render."""
    latents, emb = _inputs(2)
    ref = _one_card_rows(latents, emb)

    def no_room():
        raise RuntimeError("replica needs 99999 MiB, 0 MiB free on cpu")

    pipe, model, router, _ = _armed(no_room)
    with mg.flux3_rows_pair_render(pipe, True):
        out = _loop(model, latents, emb)
    assert torch.equal(out, ref)
    assert router.stats["batch_splits"] == 0
    assert router.stats["rows_alone_steps"] == STEPS


@needs_flux3
def test_a_pair_rendered_while_its_compile_is_in_flight_runs_each_row_alone():
    from core.inference import diffusion_bg_compile as bg

    latents, emb = _inputs(2, seed = 7)
    ref = _one_card_rows(latents, emb)
    pipe, model, router, built = _armed()
    with bg.force_eager(True), mg.flux3_rows_pair_render(pipe, True):
        out = _loop(model, latents, emb)
    mg.end_cfg_render(pipe)
    assert torch.equal(out, ref)
    assert router.stats["rows_alone_steps"] == STEPS, router.stats
    assert router.stats["batch_splits"] == 0
    assert not built
    with mg.flux3_rows_pair_render(pipe, True):
        out = _loop(model, latents, emb)
    mg.end_cfg_render(pipe)
    assert torch.equal(out, ref)
    assert router.stats["batch_splits"] == STEPS, router.stats


@needs_flux3
def test_refusals_name_why(monkeypatch):
    pipe, model, router, _ = _armed()
    monkeypatch.setenv(mg.BATCH_SPLIT_ENV, "0")
    assert mg.BATCH_SPLIT_ENV in mg.flux3_rows_pair_refusal(pipe)
    monkeypatch.delenv(mg.BATCH_SPLIT_ENV)
    from core.inference import diffusion_cfg_batch

    monkeypatch.setattr(
        diffusion_cfg_batch, "per_call_scaled", lambda module: "x: DynamicNVFP4Linear"
    )
    router._split_scaled = None
    assert "per-call activation scaling" in mg.flux3_rows_pair_refusal(pipe)
    monkeypatch.undo()
    router._split_scaled = None
    monkeypatch.setattr(router, "_secondary_free_total_mib", lambda: (10, 16000))
    assert "replica needs" in mg.flux3_rows_pair_refusal(pipe)
    monkeypatch.setenv(mg.FLUX3_ROWS_PAIRS_ENV, "off")
    assert mg.flux3_rows_pair_refusal(pipe) == f"{mg.FLUX3_ROWS_PAIRS_ENV}=0"
    monkeypatch.delenv(mg.FLUX3_ROWS_PAIRS_ENV)
    router.disable("test")
    assert "disabled" in mg.flux3_rows_pair_refusal(pipe)


@needs_flux3
def test_outside_a_pair_scope_the_router_is_unchanged():
    """No hint: a two-row call still learns one call per step at step 1 (main's behaviour)."""
    latents, emb = _inputs(2)
    pipe, model, router, _ = _armed()
    _loop(model, latents, emb)
    assert router.stats["batch_splits"] == STEPS - 1
