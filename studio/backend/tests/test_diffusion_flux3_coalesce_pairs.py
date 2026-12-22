# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Concurrent FLUX.3 Klein requests on a two-card load that pairs rows (one image per card at batch 1) share one
prompts-list call, so same-window rows run as the measured pairs instead of one token-split render each. Every other
FLUX.3 load still renders each request alone. CPU only."""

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
from core.inference import diffusion_batch_adapters as adapters  # noqa: E402
from core.inference import diffusion_batch_trace as trace  # noqa: E402
from core.inference import diffusion_families as families  # noqa: E402
from core.inference import diffusion_flux3 as F  # noqa: E402
from core.inference import diffusion_multigpu as mg  # noqa: E402
from test_image_concurrency import (  # noqa: E402,F401  (fixture)
    _post_while_rendering,
    _waiting,
    studio,
)

WINDOW = ("flux3 window", 128)
COALESCE_PAIRS_ENV = "UNSLOTH_DIFFUSION_FLUX3_COALESCE_PAIRS"


def _family(name):
    return next(f for f in families._FAMILIES if f.name == name)


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for env in (
        COALESCE_PAIRS_ENV,
        F.BATCH_ROWS_ENV,
        "UNSLOTH_DIFFUSION_FLUX3_MIXED_PAIRS",
        D.FLUX3_ROWS_SERIAL_ENV,
        "UNSLOTH_STUDIO_IMAGE_BATCH_MAX",
    ):
        monkeypatch.delenv(env, raising = False)
    trace.reset()
    yield
    trace.reset()


def _engine(
    monkeypatch,
    *,
    name = F.FLUX3_KLEIN_FAMILY_NAME,
    distilled = True,
    refusal = None,
):
    engine = D.DiffusionBackend()
    pipe = types.SimpleNamespace(is_distilled = distilled)
    engine._state = types.SimpleNamespace(
        family = _family(name),
        pipe = pipe,
        speed_optims = (),
        speed_mode = "off",
        cuda_graphs = (),
        compile_cache_ctx = None,
        offload_policy = "none",
        cache_auto = False,
    )
    monkeypatch.setattr(mg, "flux3_rows_pair_refusal", lambda p: refusal)
    monkeypatch.setattr(D, "_flux3_coalesce_key", lambda p, prompt: WINDOW, raising = False)
    return engine


# ------------------------------------------------------------------------------------------- route capability


def test_the_route_already_admits_klein_and_leaves_the_decision_to_the_engine():
    # FLUX.3 families batch one modular call per text window (#20071): the route admits them, the engine decides.
    for name in (F.FLUX3_KLEIN_FAMILY_NAME, F.FLUX3_KLEIN_BASE_FAMILY_NAME):
        assert adapters.admits_without_pipe(_family(name)) is True


# ------------------------------------------------------------------------------------------- engine policy


def test_a_two_card_pair_load_coalesces_same_window_requests_in_pairs(monkeypatch):
    engine = _engine(monkeypatch)
    assert engine.request_batching()["mode"] == "serial"
    assert engine.coalesce_plan("a fox", False) == (WINDOW, False)
    assert engine.coalesce_plan("a fox", True) == (WINDOW, True)
    # Pairs only: a longer call would hold every member's image until its last pair ends.
    assert engine.coalesce_batch_sizes(1024, 1024, guidance = 1.0) == frozenset({2})
    assert engine.coalesce_batch_sizes(1024, 1024) == frozenset({2})
    monkeypatch.setenv("UNSLOTH_STUDIO_IMAGE_BATCH_MAX", "1")
    assert engine.coalesce_batch_sizes(1024, 1024) == frozenset()
    monkeypatch.delenv("UNSLOTH_STUDIO_IMAGE_BATCH_MAX")
    # A multi-image request inside the coalesced call still renders rows alone (pairs), as a user's own list does.
    assert engine._flux3_rows_alone(engine._state) is True


@pytest.mark.parametrize(
    "case",
    ["one_card", "base", "not_distilled", "kill", "pairs_off", "mixed_off", "rows_serial_off"],
)
def test_every_other_flux3_load_keeps_rendering_each_request_alone(monkeypatch, case):
    kw = {}
    if case == "one_card":
        kw["refusal"] = "CFG-parallel not armed"
    elif case == "base":
        kw["name"] = F.FLUX3_KLEIN_BASE_FAMILY_NAME
        kw["distilled"] = False
    elif case == "not_distilled":
        kw["distilled"] = False
    engine = _engine(monkeypatch, **kw)
    env = {
        "kill": (COALESCE_PAIRS_ENV, "0"),
        "pairs_off": (F.BATCH_ROWS_ENV, "0"),
        "mixed_off": ("UNSLOTH_DIFFUSION_FLUX3_MIXED_PAIRS", "0"),
        "rows_serial_off": (D.FLUX3_ROWS_SERIAL_ENV, "0"),
    }.get(case)
    if env is not None:
        monkeypatch.setenv(*env)
    assert engine.coalesce_plan("a fox", False) is None
    assert engine.coalesce_batch_sizes(1024, 1024, guidance = 1.0) == frozenset()


def test_an_unmeasurable_window_renders_alone(monkeypatch):
    engine = _engine(monkeypatch)
    monkeypatch.setattr(D, "_flux3_coalesce_key", lambda p, prompt: None, raising = False)
    assert engine.coalesce_plan("a fox", False) is None


# ------------------------------------------------------------------------------------------- key off the slot


class _Fast:
    is_fast = True

    def __call__(self, text, **_kw):
        return {"input_ids": list(range(len(text.split())))}


class _Processor:
    def __init__(self) -> None:
        self.tokenizer = _Fast()

    def apply_chat_template(self, messages, **_kw):
        return messages[0]["content"]


def test_the_key_uses_a_private_tokenizer_copy_and_never_builds_the_modular_pipeline(monkeypatch):
    processor = _Processor()
    seen = []

    def row_key(view, prompt):
        seen.append((view.tokenizer.tokenizer, view.modular_pipeline()))
        return WINDOW

    monkeypatch.setattr(F, "flux3_row_key", row_key)

    def build():
        raise AssertionError("the request thread built the modular pipeline")

    pipe = types.SimpleNamespace(tokenizer = processor, _modular = None, modular_pipeline = build)
    # No render built it yet: alone.
    assert D._flux3_coalesce_key(pipe, "a fox") is None
    pipe._modular = object()
    # No private copy yet: alone, and the next render in the slot primes one.
    assert D._flux3_coalesce_key(pipe, "a fox") is None
    assert processor.tokenizer in D._KEY_TOKENIZERS_WANTED
    assert processor.tokenizer in D._pipe_tokenizers(pipe)
    D.prime_coalesce_tokenizers(_family(F.FLUX3_KLEIN_FAMILY_NAME), pipe)
    own = D._KEY_TOKENIZERS[processor.tokenizer]
    assert own is not processor.tokenizer
    assert D._flux3_coalesce_key(pipe, "a fox") == WINDOW
    assert seen == [(own, pipe._modular)]


@pytest.mark.parametrize("speed", [{"speed_optims": ("compiled",)}, {"cuda_graphs": (object(),)}])
def test_the_first_render_copies_no_tokenizer_until_a_request_asked_for_a_pair_key(speed):
    """The copy takes 0.6 s inside the render. A compiled or graphed Klein load made it in its first image, on one card
    too, where no request ever reads it."""
    pipe = types.SimpleNamespace(tokenizer = _Processor(), _modular = object())
    state = types.SimpleNamespace(
        family = _family(F.FLUX3_KLEIN_FAMILY_NAME),
        pipe = pipe,
        **{"speed_optims": (), "cuda_graphs": (), "offload_policy": "none", **speed},
    )
    D.prime_coalesce_tokenizers_for(state)
    assert pipe.tokenizer.tokenizer not in D._KEY_TOKENIZERS
    # A waiting request on a load that pairs asks for it: the next render makes the copy.
    assert D._flux3_coalesce_key(pipe, "a fox") is None
    D.prime_coalesce_tokenizers_for(state)
    assert pipe.tokenizer.tokenizer in D._KEY_TOKENIZERS


# ------------------------------------------------------------------------------------------- route


def test_two_users_on_a_pair_load_share_one_prompts_list_call_outside_batch_rows(studio):  # noqa: F811
    from core.inference import diffusion_cuda_graph as cg

    app, backend, _saved = studio
    backend.status = lambda: {
        "loaded": True,
        "repo_id": "unsloth/FLUX.3-klein",
        "family": F.FLUX3_KLEIN_FAMILY_NAME,
        "base_repo": None,
    }
    backend.coalesce_plan = lambda prompt, loras: (WINDOW, bool(loras))
    rows = []
    inner = backend.generate

    def generate(**kwargs):
        rows.append(cg.current_batch_rows())
        return inner(**kwargs)

    backend.generate = generate
    posts = [
        ("/v1/images/generations", "alice", {"prompt": "a red fox", "size": "256x256"}),
        ("/v1/images/generations", "bob", {"prompt": "a blue car", "size": "256x256"}),
    ]
    responses = _post_while_rendering(app, backend, posts, waiting = 2)
    assert [r.status_code for r in responses] == [200, 200]
    [call] = backend.calls
    assert call["prompts"] == ["a red fox", "a blue car"]
    # Rendered as one user's prompts list, so the engine pairs the rows one per card (no batched-row call).
    assert rows == [None]


def test_members_left_out_of_a_pair_rejoin_behind_it_instead_of_rendering_alone(studio):  # noqa: F811
    # Four queued requests, pairs only: the second pair is left out when the first fires and rejoins before the first
    # pair's call holds the slot (its turn is still queued). It must pair behind that call, not render alone.
    app, backend, _saved = studio
    backend.status = lambda: {
        "loaded": True,
        "repo_id": "unsloth/FLUX.3-klein",
        "family": F.FLUX3_KLEIN_FAMILY_NAME,
        "base_repo": None,
    }
    backend.coalesce_plan = lambda prompt, loras: (WINDOW, bool(loras))
    backend.coalesce_batch_sizes = lambda width, height: frozenset({2})
    line = {"queued": False}
    backend.slot_turns_queued = lambda: line["queued"]
    inner = backend.generate

    def generate(**kwargs):
        if not backend.calls:
            # The fake returns at once; hold it until the left-out pair has rejoined, or the test races its end.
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
        # The slot frees with the first pair's turn queued: holder None until its call starts.
        line["queued"] = True

    posts = [
        ("/v1/images/generations", name, {"prompt": f"a {name}", "size": "256x256"})
        for name in ("alice", "bob", "carol", "dave")
    ]
    responses = _post_while_rendering(app, backend, posts, waiting = 4, then = free_the_slot)
    assert [r.status_code for r in responses] == [200] * 4
    assert [len(call["prompts"] or ()) for call in backend.calls] == [2, 2]
    assert trace.snapshot()["fallbacks"].get("slot free") is None
