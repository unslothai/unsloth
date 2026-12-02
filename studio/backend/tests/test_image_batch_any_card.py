# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from core.inference import diffusion_batch_quality as quality
from core.inference import diffusion_batch_race as race

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_image_batch_infra import _engine, _verdicts  # noqa: E402
from test_image_concurrency import studio  # noqa: E402,F401  (fixture)

CARD = "NVIDIA B200"
FAMILY = "flux.2-klein"
# The B200 klein 4B default-load verdict from the PR #20735 confirmation: neighbour-exact, rows off by a few levels.
NEAR = {
    "promoted": True,
    "arm": "batched",
    "path": "graph",
    "aa_exact": True,
    "neighbour_exact": True,
    "replay_exact": False,
    "replay_max_abs": 5,
    "b_exact": False,
    "rows_exact": False,
}
EXACT = dict(NEAR, replay_exact = True, replay_max_abs = 0, b_exact = True, rows_exact = True)


@pytest.fixture(autouse = True)
def _local_file(monkeypatch, tmp_path):
    monkeypatch.setattr(quality, "_file", lambda: tmp_path / quality.FILE_NAME)
    monkeypatch.setattr(quality, "SHIPPED", {})
    for name in (
        "UNSLOTH_STUDIO_IMAGE_BATCH_BIT_EXACT",
        "UNSLOTH_STUDIO_IMAGE_BATCH_ON_DEVICE_CHECK",
        "UNSLOTH_STUDIO_IMAGE_BATCH_ON_DEVICE_BUDGET_S",
        "UNSLOTH_STUDIO_IMAGE_BATCH_UNGRAPHED_SIZES",
    ):
        monkeypatch.delenv(name, raising = False)


def _table(monkeypatch, table):
    _verdicts(monkeypatch, table)
    monkeypatch.setattr(
        race,
        "promoted_verdicts",
        lambda state: [v for v in table.values() if v.get("promoted")],
        raising = False,
    )


def _state(**kw):
    base = dict(family = types.SimpleNamespace(name = FAMILY), device_name = CARD)
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_a_neighbour_exact_win_without_any_quality_verdict_stays_serial(monkeypatch):
    _table(monkeypatch, {4: dict(NEAR), 2: {"promoted": False}})
    engine = _engine(device_name = CARD, cuda_graphs = (object(),))
    assert engine.request_batching()["mode"] == "serial"
    assert engine.coalesce_batch_sizes(1024, 1024, 1.0) == frozenset()
    held = quality.gate(dict(NEAR), _state())
    assert held["promoted"] is False and "no G2c verdict" in held["quality_gate"]


def test_a_bit_exact_win_serves_on_a_card_with_no_g2c_verdict(monkeypatch):
    _table(monkeypatch, {4: dict(EXACT), 2: {"promoted": False}})
    engine = _engine(device_name = CARD, cuda_graphs = (object(),))
    assert engine.request_batching()["mode"] == "measured"
    assert engine.coalesce_batch_sizes(1024, 1024, 1.0) == frozenset({4})
    served = quality.gate(dict(EXACT), _state())
    assert served["promoted"] is True and served["quality_gate"] == "bit-exact"


@pytest.mark.parametrize(
    "missing",
    [
        {"rows_exact": False},
        {"rows_exact": None},
        {"b_exact": False},
        {"neighbour_exact": False},
    ],
)
def test_anything_short_of_bit_exact_needs_a_quality_verdict(monkeypatch, missing):
    verdict = dict(EXACT, **missing)
    _table(monkeypatch, {4: verdict})
    engine = _engine(device_name = CARD, cuda_graphs = (object(),))
    assert engine.coalesce_batch_sizes(1024, 1024, 1.0) == frozenset()
    assert quality.gate(dict(verdict), _state())["promoted"] is False


def test_the_bit_exact_kill_switch_restores_the_g2c_rule(monkeypatch):
    monkeypatch.setenv(quality.BIT_EXACT_ENV, "0")
    _table(monkeypatch, {4: dict(EXACT)})
    engine = _engine(device_name = CARD, cuda_graphs = (object(),))
    assert engine.request_batching()["mode"] == "serial"
    assert engine.coalesce_batch_sizes(1024, 1024, 1.0) == frozenset()
    assert quality.gate(dict(EXACT), _state())["promoted"] is False


def test_a_graph_win_whose_graph_is_gone_is_not_bit_exact_any_more(monkeypatch):
    monkeypatch.setattr(race, "batched_graph_sizes", lambda state: set())
    graphed = dict(EXACT, arms = {"batched_eager": {"promoted": True}})
    fallback = race.effective_verdict(graphed, 4, types.SimpleNamespace(cuda_graphs = (object(),)))
    assert quality.gate(fallback, _state())["promoted"] is False


def test_a_bit_exact_win_admits_seeded_joins_and_nothing_else_changes_for_them(monkeypatch):
    _table(monkeypatch, {4: dict(EXACT)})
    engine = _engine(device_name = CARD, cuda_graphs = (object(),))
    assert engine.coalesce_seeded_ok(1024, 1024, 1.0, 1) is True


class _Img:
    def __init__(self, pixels):
        self.pixels = pixels

    def convert(self, _mode):
        return self.pixels


def _picture(prompt, seed):
    rng = np.random.default_rng(abs(hash((prompt, seed))) % (2**32))
    return rng.integers(0, 256, size = (32, 32, 3), dtype = np.uint8)


def _generate(drift, *, cost = lambda rows: 1.0 + 0.4 * (rows - 1)):
    """Each image depends only on its (prompt, seed); a batched row is ``drift(pixels)`` of its solo image."""
    clock = {"t": 0.0}
    calls: list = []

    def generate(
        prompt = None,
        prompts = None,
        seeds = None,
        seed = None,
        batch_size = 1,
        **kw,
    ):
        rows = list(prompts) if prompts else [prompt]
        row_seeds = list(seeds) if seeds else [seed]
        calls.append(len(rows))
        clock["t"] += cost(len(rows))
        out = []
        for p, s in zip(rows, row_seeds):
            pixels = _picture(p, s)
            out.append(_Img(drift(pixels) if len(rows) > 1 else pixels))
        return {"images": out}

    return generate, clock, calls


def _one_level(pixels):
    out = pixels.copy()
    out[0, 0, 0] = out[0, 0, 0] ^ 1
    return out


def _blurred(pixels):
    return np.clip(pixels.astype("int16") + 40, 0, 255).astype("uint8")


def _race(
    monkeypatch,
    drift,
    *,
    held_out = lambda v: True,
    budget = 1e9,
    cost = None,
):
    monkeypatch.setattr(race, "record", lambda *a, **k: True)
    kw = {} if cost is None else {"cost": cost}
    generate, clock, calls = _generate(drift, **kw)
    report = race.run_race(
        generate,
        types.SimpleNamespace(cuda_graphs = ()),
        idle = lambda: True,
        width = 512,
        height = 512,
        sizes = (4,),
        repeats = 3,
        clock = lambda: clock["t"],
        held_out = held_out,
        held_out_budget_s = budget,
    )
    return report["sizes"]["4"], calls


def test_the_owners_race_checks_a_near_exact_win_on_held_out_pairs(monkeypatch):
    verdict, calls = _race(monkeypatch, _one_level)
    assert verdict["promoted"] is True and verdict["neighbour_exact"] is True
    assert verdict["rows_exact"] is False, "the rows are not bit-exact, so this is the check's case"
    check = verdict["quality_check"]
    assert check["verdict"] == "PASS" and check["rule"] == quality.ON_DEVICE_RULE
    assert check["n"] >= quality.MIN_PAIRS and check["worst_psnr"] >= quality.PSNR_MIN
    assert check["worst_max_abs"] == 1 and check["path"] == "eager" and check["size"] == 4
    assert quality.passes(check)
    held = {p for p, _ in race._held_out_pairs(4)}
    assert not held & set(race.RACE_PROMPTS) and not held & set(race.NEIGHBOUR_PROMPTS)
    assert len(race._held_out_pairs(4)) == len(set(race._held_out_pairs(4)))


def test_a_visible_drift_fails_the_check(monkeypatch):
    verdict, _ = _race(monkeypatch, _blurred)
    check = verdict["quality_check"]
    assert check["verdict"] == "FAIL" and check["worst_psnr"] < quality.PSNR_MIN
    assert not quality.passes(check)


def test_no_check_renders_without_a_request_for_one(monkeypatch):
    with_check, calls_with = _race(monkeypatch, _one_level)
    without, calls_without = _race(monkeypatch, _one_level, held_out = None)
    assert "quality_check" not in without
    declined, calls_declined = _race(monkeypatch, _one_level, held_out = lambda v: False)
    assert "quality_check" not in declined and calls_declined == calls_without
    pairs = len(race._held_out_pairs(4))
    assert len(calls_with) - len(calls_without) == pairs + pairs // 4


def test_a_check_over_its_budget_is_skipped_before_it_renders(monkeypatch):
    verdict, calls = _race(monkeypatch, _one_level, budget = 5.0)
    _, plain = _race(monkeypatch, _one_level, held_out = None)
    assert (
        verdict["quality_check"]["verdict"] == "SKIPPED"
        and "budget" in verdict["quality_check"]["reason"]
    )
    assert calls == plain


def test_a_request_arriving_during_the_check_aborts_the_size(monkeypatch):
    monkeypatch.setattr(
        race, "record", lambda *a, **k: pytest.fail("an aborted size persists nothing")
    )
    generate, clock, calls = _generate(_one_level)
    budget = {"renders": 0}

    def idle():
        budget["renders"] += 1
        return (
            budget["renders"] < 40
        )  # past the race and neighbour check, inside the held-out pairs

    report = race.run_race(
        generate,
        types.SimpleNamespace(cuda_graphs = ()),
        idle = idle,
        width = 512,
        height = 512,
        sizes = (4,),
        repeats = 3,
        clock = lambda: clock["t"],
        held_out = lambda v: True,
        held_out_budget_s = 1e9,
    )
    assert report["aborted"] is True and "aborted" in report["sizes"]["4"]


def test_needs_on_device_check_only_for_an_undecided_neighbour_exact_win():
    state = _state()
    assert quality.needs_on_device_check(dict(NEAR), state) is True
    assert quality.needs_on_device_check(dict(EXACT), state) is False, "bit-exact needs no check"
    assert quality.needs_on_device_check(dict(NEAR, neighbour_exact = False), state) is False
    assert quality.needs_on_device_check(dict(NEAR, aa_exact = False), state) is False
    assert quality.needs_on_device_check(dict(NEAR, promoted = False), state) is False
    assert quality.needs_on_device_check(dict(NEAR), _state(device_name = None)) is False
    quality.record(FAMILY, CARD, "graph", {"verdict": "PASS", "n": 24, "upper": 0.004})
    assert (
        quality.needs_on_device_check(dict(NEAR), state) is False
    ), "an offline verdict decides it"


def _passed(path = "graph"):
    scores = [{"psnr": 52.0, "max_abs": 3}] * quality.MIN_PAIRS
    return quality.on_device_verdict(scores, size = 4, path = path, steps = 4)


def test_an_on_device_pass_serves_the_win_for_this_load_only(monkeypatch):
    _table(monkeypatch, {4: dict(NEAR), 2: {"promoted": False}})
    engine = _engine(
        device_name = CARD, cuda_graphs = (object(),), memory_mode = "auto", transformer_quant = None
    )
    assert quality.record_on_device(engine._state, _passed()) is True
    assert engine.request_batching()["mode"] == "measured"
    assert engine.coalesce_batch_sizes(1024, 1024, 1.0) == frozenset({4})
    other = _engine(
        device_name = CARD, cuda_graphs = (object(),), memory_mode = "low_vram", transformer_quant = None
    )
    assert other.coalesce_batch_sizes(1024, 1024, 1.0) == frozenset()
    # an on-device verdict never admits a seeded join
    assert engine.coalesce_seeded_ok(1024, 1024, 1.0, 1) is False


def test_an_on_device_pass_admits_no_win_whose_rows_follow_their_neighbours(monkeypatch):
    _table(monkeypatch, {4: dict(NEAR, neighbour_exact = False), 2: dict(NEAR)})
    engine = _engine(
        device_name = CARD, cuda_graphs = (object(),), memory_mode = "auto", transformer_quant = None
    )
    assert quality.record_on_device(engine._state, _passed()) is True
    assert engine.coalesce_batch_sizes(1024, 1024, 1.0) == frozenset({2})
    held = quality.gate(dict(NEAR, neighbour_exact = False), engine._state)
    assert held["promoted"] is False and "neighbours" in held["quality_gate"]


def test_an_offline_verdict_supersedes_an_on_device_pass(monkeypatch):
    _table(monkeypatch, {4: dict(NEAR)})
    engine = _engine(
        device_name = CARD, cuda_graphs = (object(),), memory_mode = "auto", transformer_quant = None
    )
    assert quality.record_on_device(engine._state, _passed())
    assert engine.coalesce_batch_sizes(1024, 1024, 1.0) == frozenset({4})
    quality.record(FAMILY, CARD, "graph", {"verdict": "FAIL", "n": quality.MIN_PAIRS, "upper": 1.0})
    assert engine.coalesce_batch_sizes(1024, 1024, 1.0) == frozenset()
    quality.record(FAMILY, CARD, "graph", {"verdict": "PASS", "n": quality.MIN_PAIRS, "upper": 0.0})
    monkeypatch.setenv(quality.ON_DEVICE_ENV, "0")
    assert engine.coalesce_batch_sizes(1024, 1024, 1.0) == frozenset({4})


def test_the_on_device_kill_switch_stops_serving_what_it_recorded(monkeypatch):
    _table(monkeypatch, {4: dict(NEAR)})
    engine = _engine(
        device_name = CARD, cuda_graphs = (object(),), memory_mode = "auto", transformer_quant = None
    )
    assert quality.record_on_device(engine._state, _passed())
    monkeypatch.setenv(quality.ON_DEVICE_ENV, "off")
    assert engine.request_batching()["mode"] == "serial"
    assert engine.coalesce_batch_sizes(1024, 1024, 1.0) == frozenset()
    assert quality.needs_on_device_check(dict(NEAR), engine._state) is False
    assert quality.record_on_device(engine._state, _passed()) is False


@pytest.mark.parametrize(
    "scores",
    [
        [{"psnr": 52.0, "max_abs": 3}] * (quality.MIN_PAIRS - 1),
        [{"psnr": 52.0, "max_abs": 3}] * (quality.MIN_PAIRS - 1) + [{"psnr": 31.0, "max_abs": 60}],
        [{"psnr": 52.0, "max_abs": 3}] * (quality.MIN_PAIRS - 1)
        + [{"psnr": None, "max_abs": None}],
    ],
)
def test_an_on_device_fail_is_neither_recorded_nor_served(monkeypatch, scores):
    _table(monkeypatch, {4: dict(NEAR)})
    engine = _engine(
        device_name = CARD, cuda_graphs = (object(),), memory_mode = "auto", transformer_quant = None
    )
    verdict = quality.on_device_verdict(scores, size = 4, path = "graph")
    assert verdict["verdict"] == "FAIL" and not quality.passes(verdict)
    assert quality.record_on_device(engine._state, verdict) is False
    assert engine.coalesce_batch_sizes(1024, 1024, 1.0) == frozenset()


def test_the_engine_records_a_pass_from_the_race_and_reports_it_serving(monkeypatch):
    engine = _engine(
        device_name = CARD,
        offload_policy = "sequential",
        memory_mode = "auto",
        transformer_quant = None,
    )
    seen = {}

    def fake_run_race(*a, **kw):
        seen.update(kw)
        return {
            "sizes": {"4": dict(NEAR, path = "eager", arm = "batched", quality_check = _passed("eager"))}
        }

    monkeypatch.setattr(race, "run_race", fake_run_race)
    report = engine.batch_race(width = 512, height = 512)
    verdict = report["sizes"]["4"]
    assert verdict["quality_check"]["recorded"] is True
    assert verdict["serves"] is True and "quality_gate" not in verdict
    assert seen["held_out_budget_s"] == quality.ON_DEVICE_BUDGET_S


def test_the_engine_reports_a_bit_exact_win_as_serving(monkeypatch):
    engine = _engine(device_name = CARD, offload_policy = "sequential")
    monkeypatch.setattr(
        race, "run_race", lambda *a, **kw: {"sizes": {"4": dict(EXACT, path = "eager")}}
    )
    verdict = engine.batch_race(width = 512, height = 512)["sizes"]["4"]
    assert verdict["serves"] is True and verdict["quality_gate"] == "bit-exact"


def test_an_old_quality_file_still_reads_and_a_scoped_record_does_not_overwrite_it(tmp_path):
    old = {
        f"{FAMILY}|{CARD}|graph": {
            "verdict": "PASS",
            "n": 24,
            "upper": 0.004,
            "precision": "int8",
            "t": 1.0,
        },
    }
    (tmp_path / quality.FILE_NAME).write_text(json.dumps(old), encoding = "utf-8")
    int8 = _state(transformer_quant = "int8", memory_mode = "auto")
    dense = _state(transformer_quant = None, memory_mode = "auto")
    assert quality.quality_ok(int8, "graph") is True
    assert quality.quality_ok(dense, "graph") is False
    assert quality.record_on_device(dense, _passed()) is True
    assert quality.quality_ok(dense, "graph") is True
    assert quality.quality_ok(int8, "graph") is True, "the old unscoped verdict is still there"
    data = json.loads((tmp_path / quality.FILE_NAME).read_text(encoding = "utf-8"))
    assert f"{FAMILY}|{CARD}|graph" in data and len(data) == 2


def test_psnr_of_identical_and_differing_images():
    a = np.zeros((4, 4, 3), dtype = np.uint8)
    b = a.copy()
    assert quality.psnr(a, b) == quality.PSNR_CAP
    b[0, 0, 0] = 255
    assert 10 < quality.psnr(a, b) < quality.PSNR_MIN
    assert (
        quality.psnr(a, None) is None
        and quality.psnr(a, np.zeros((2, 2, 3), dtype = np.uint8)) is None
    )


def _shape_route(studio, monkeypatch, body_extra):
    """The route asks the engine at the resolved defaults, the steps and guidance the owner race records verdicts at."""
    app, backend, _saved = studio
    backend.status = lambda: {
        "loaded": True,
        "repo_id": "unsloth/FLUX.2-klein-4B",
        "family": FAMILY,
        "base_repo": None,
        "generation_defaults": {"steps": 4, "guidance": 1.0},
    }
    asked: list = []
    verdicts = {(4, 1.0): frozenset({2})}

    def coalesce_batch_sizes(
        width,
        height,
        guidance = None,
        steps = None,
        layout = None,
    ):
        asked.append((steps, guidance))
        return verdicts.get((steps, guidance), frozenset())

    backend.coalesce_batch_sizes = coalesce_batch_sizes
    backend.coalesce_plan = lambda prompt, has_loras: ((), False)
    body = lambda prompt: {
        "prompt": prompt,
        "width": 512,
        "height": 512,
        "seed_is_random": True,
        "seed": 11,
        **body_extra,
    }  # noqa: E731
    posts = [
        ("/api/inference/images/generate", "alice", body("a fox")),
        ("/api/inference/images/generate", "bob", body("a cat")),
    ]
    return backend, asked, posts, app


def test_a_defaulted_request_matches_a_verdict_recorded_at_the_default_steps_and_guidance(
    studio, monkeypatch
):
    from test_image_batch_infra import _batched_calls, _post_while_rendering

    backend, asked, posts, app = _shape_route(studio, monkeypatch, {})
    responses = _post_while_rendering(app, backend, posts, waiting = 2)
    assert all(r.status_code == 200 for r in responses)
    assert asked and set(asked) == {
        (4, 1.0)
    }, "the lookup saw the resolved defaults, not the raw (absent) fields"
    assert len(_batched_calls(backend)) == 1


def test_an_explicit_other_step_count_does_not_match_the_default_verdict(studio, monkeypatch):
    from test_image_batch_infra import _batched_calls

    backend, asked, posts, app = _shape_route(studio, monkeypatch, {"steps": 8})
    import asyncio

    import httpx

    async def run():
        transport = httpx.ASGITransport(app = app)
        async with httpx.AsyncClient(transport = transport, base_url = "http://studio") as client:
            backend.rendering = True
            sent = [
                asyncio.ensure_future(client.post(p, json = b, headers = {"x-test-account": a}))
                for p, a, b in posts
            ]
            await asyncio.sleep(0.3)
            backend.rendering = False
            return await asyncio.gather(*sent)

    responses = asyncio.run(run())
    assert all(r.status_code == 200 for r in responses)
    assert asked and set(asked) == {(8, 1.0)}
    assert _batched_calls(backend) == [], "8 steps has no verdict: each request renders alone"


def _step_graphs(held = ()):
    batched = {f"k{k}": k for k in held}
    return types.SimpleNamespace(
        set_bypass = lambda on: None,
        drop_batched = lambda size = None: 0,
        _batched = batched,
        cache = {k: object() for k in batched},
        _batched_canvas = {},
    )


def _race_size3(monkeypatch, handle):
    monkeypatch.setattr(race, "record", lambda *a, **k: True)
    generate, clock, _ = _generate(lambda pixels: pixels)
    report = race.run_race(
        generate,
        types.SimpleNamespace(cuda_graphs = (handle,)),
        idle = lambda: True,
        width = 512,
        height = 512,
        sizes = (3,),
        repeats = 3,
        layout = (),
        clock = lambda: clock["t"],
    )
    return report["sizes"]["3"]


def test_a_graphed_win_at_a_size_with_no_batch_graph_is_an_eager_win_that_serves(monkeypatch):
    """No batch-3 graph, so the graphed arm ran eager: a win demanding one could never serve a 1 + 3 burst from idle."""
    handle = _step_graphs(held = (2, 4))
    verdict = _race_size3(monkeypatch, handle)
    assert verdict["promoted"] is True and verdict["arm"] == "batched"
    assert verdict["path"] == "eager" and verdict["ungraphed"] is True
    state = types.SimpleNamespace(cuda_graphs = (handle,))
    applied = race.effective_verdict(dict(verdict), 3, state, layout = ())
    assert applied["promoted"] is True and not applied.get("graph_missing")
    assert quality.path_of(applied) == "eager"


def test_an_ungraphed_win_is_withheld_once_a_batch_graph_for_that_size_exists(monkeypatch):
    verdict = _race_size3(monkeypatch, _step_graphs(held = (2, 4)))
    later = types.SimpleNamespace(cuda_graphs = (_step_graphs(held = (2, 3, 4)),))
    applied = race.effective_verdict(dict(verdict), 3, later, layout = ())
    assert applied["promoted"] is False and "recorded since" in applied["reason"]


def test_the_ungraphed_kill_switch_keeps_the_graph_requirement(monkeypatch):
    verdict = _race_size3(monkeypatch, _step_graphs(held = (2, 4)))
    monkeypatch.setenv("UNSLOTH_STUDIO_IMAGE_BATCH_UNGRAPHED_SIZES", "0")
    state = types.SimpleNamespace(cuda_graphs = (_step_graphs(held = (2, 4)),))
    applied = race.effective_verdict(dict(verdict), 3, state, layout = ())
    assert applied.get("graph_missing") is True


def test_a_size_whose_batch_graph_recorded_stays_a_graph_win(monkeypatch):
    handle = _step_graphs(held = (2, 3, 4))
    verdict = _race_size3(monkeypatch, handle)
    assert verdict["path"] == "graph" and "ungraphed" not in verdict


def test_a_size_one_handle_graphs_is_not_ungraphed_and_an_ungraphed_win_yields_to_any_handle(
    monkeypatch,
):
    monkeypatch.setattr(race, "record", lambda *a, **k: True)
    generate, clock, _ = _generate(lambda pixels: pixels)
    mixed = types.SimpleNamespace(
        cuda_graphs = (_step_graphs(held = (2, 3, 4)), _step_graphs(held = (2, 4)))
    )
    report = race.run_race(
        generate,
        mixed,
        idle = lambda: True,
        width = 512,
        height = 512,
        sizes = (3,),
        repeats = 3,
        layout = (),
        clock = lambda: clock["t"],
    )
    assert "ungraphed" not in report["sizes"]["3"] and report["sizes"]["3"]["path"] == "graph"
    verdict = _race_size3(monkeypatch, _step_graphs(held = (2, 4)))
    applied = race.effective_verdict(dict(verdict), 3, mixed, layout = ())
    assert applied["promoted"] is False and "recorded since" in applied["reason"]


def test_the_check_estimate_uses_the_median_race_timings():
    samples = [([1.0, 12.0, 12.0, 12.0], 2.0), ([12.0] * 4, 20.0), ([12.0] * 4, 20.0)]
    pairs = len(race._held_out_pairs(4))
    assert race._held_out_estimate(samples, 4) == pairs * 12.0 + (pairs // 4) * 20.0
