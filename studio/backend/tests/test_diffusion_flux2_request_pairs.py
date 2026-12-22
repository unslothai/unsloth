# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Concurrent FLUX.2 Klein requests on a load with a denoiser copy on a second card share a call two at a time, so each
card renders one image. Every other FLUX.2 load renders each request alone, as before. CPU only."""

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
from test_image_concurrency import (  # noqa: E402,F401  (fixture)
    _post_while_rendering,
    _waiting,
    studio,
)

KEY = ("layout", 512)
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
    assert engine.coalesce_plan("a fox", False) == (KEY, False)
    assert engine.coalesce_plan("a fox", True) == (KEY, True)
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
    backend.coalesce_plan = lambda prompt, loras: (KEY, bool(loras))
    backend.coalesce_batch_sizes = lambda width, height: frozenset({2})
    line = {"queued": False}
    backend.slot_turns_queued = lambda: line["queued"]
    inner = backend.generate

    def generate(**kwargs):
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
