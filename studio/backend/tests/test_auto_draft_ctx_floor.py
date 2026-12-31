# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto may spend context on a drafter, but not the first 32K."""

import sys
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core.inference.llama_cpp as lc  # noqa: E402


AUTO = lc.GgufLoadIntent(
    model_identifier = "DeepSeek-V4.1-Flash-1214",
    n_ctx = 0,
    n_parallel = 4,
    n_parallel_from_default = True,
    dspark_draft_path = "/models/dspark-head.gguf",  # resolved by Studio
)
SWITCH = "UNSLOTH_AUTO_DRAFT_CTX_FLOOR"


@pytest.mark.parametrize(
    "changed",
    [
        dict(n_ctx = 8192),
        dict(n_parallel_from_default = False),
        dict(speculative_type = "dspark"),
        dict(speculative_type = "mtp"),
        dict(speculative_type = "off"),
        dict(spec_draft_n_max = 2),
        dict(spec_draft_cache_type = "q8_0"),
        dict(extra_args = ("--spec-type", "draft-mtp")),
        dict(extra_args = ("--spec-draft-n-max", "3")),
        dict(extra_args = ("-md", "/models/chosen.gguf")),
        dict(extra_args = ("-ngld", "0")),
        dict(extra_args = ("-np", "1")),
        dict(extra_args = ("-c", "8192")),
    ],
)
def test_manual_choices_win(changed):
    assert lc._draft_ctx_is_auto(AUTO, {})
    assert not lc._draft_ctx_is_auto(replace(AUTO, **changed), {})


@pytest.mark.parametrize("key", ["CTX_SIZE", "N_PARALLEL", "SPEC_TYPE", "SPEC_DRAFT_MODEL"])
def test_inherited_choices_win(key):
    assert not lc._draft_ctx_is_auto(AUTO, {"LLAMA_ARG_" + key: "1"})


def _launch(ctx, kind, slots):
    args = ["-c", str(ctx), "--parallel", str(slots)]
    if kind:
        args += ["--spec-type", "draft-" + kind]
    return lc._LaunchFacts.read(args, {}, False)


@pytest.fixture
def switch(monkeypatch):
    monkeypatch.delenv(SWITCH, raising = False)
    lc._draft_ctx_floor_enabled.cache_clear()
    yield
    lc._draft_ctx_floor_enabled.cache_clear()


def test_switch_is_read_once(switch, monkeypatch):
    monkeypatch.setenv(SWITCH, "0")
    assert not lc._draft_ctx_floor_enabled()
    monkeypatch.setenv(SWITCH, "1")
    assert not lc._draft_ctx_floor_enabled()


@pytest.mark.parametrize(
    "kind, ctx, plain, ngram, slots, want",
    [
        ("dspark", 8192, 8192, 0, 1, "keep"),  # 6/8 GB: no gain
        ("dspark", 8192, 11264, 11264, 1, "keep"),  # 1.4x is not worth the drafter
        ("dspark", 8192, 12288, 0, 1, "off"),  # 1.5x is
        ("dspark", 8192, 14592, 12800, 1, "off"),  # 10 GB: ngram would cost context
        ("dspark", 8192, 28160, 28160, 1, "ngram"),
        ("dspark", 8192, 39936, 38144, 1, "ngram"),  # 12 GB, 128 GB RAM
        ("dspark", 8192, 90368, 86784, 2, "ngram"),  # 16 GB: a second chat, too
        ("mtp", 8192, 184064, 184064, 1, "ngram"),  # NemoChonk, 6 GB, 32 GB RAM
        ("mtp", 8192, 32768, 32767, 1, "off"),
        ("dspark", 32768, 90368, 86784, 1, "keep"),
        ("", 188160, 0, 0, 2, "keep"),  # 24 GB, 256 GB RAM: expert-first
        ("", 159744, 0, 0, 2, "keep"),  # 32 GB, 256 GB RAM
    ],
)
def test_plans_before_spawning(switch, monkeypatch, kind, ctx, plain, ngram, slots, want):
    # Exercise the actual trial/restart loop. Stand in only for the hardware and fitter.
    monkeypatch.setattr(lc, "_draft_ctx_is_auto", lambda intent, env: True)
    backend = SimpleNamespace(
        _serial_load_lock = threading.RLock(),
        _cancel_event = threading.Event(),
        _cpu_fallback_reason = None,
    )
    calls = []

    @lc._plan_again_as_auto
    def load(self, intent, load_cancel_event):
        state = lc._AS_AUTO_PLAN
        if state.plan is None:
            plan = state.compare(lc._AsAutoPlan(_launch(ctx, kind, 1), ()))
            if plan is not None:
                raise plan
            return "keep"
        mode = state.plan.now.floor_spec
        calls.append(mode)
        facts = _launch(plain if mode == "off" else ngram, "", slots)
        if state.silent:
            assert self is not backend
            raise lc._AsAutoFacts(facts)
        assert state.plan.starts(facts, 0, None)
        return mode

    assert load(backend, AUTO) == want
    if not kind or ctx >= 32768:
        assert calls == []
    assert lc._AS_AUTO_PLAN.plan is None


@pytest.mark.parametrize(
    "ram_mib, by_hand, want, calls",
    [
        (9000, False, ("ngram", 160000), 2),  # room for all of it
        (1800, False, ("ngram", 119808), 3),  # one step shorter
        (1400, False, ("ngram", 67328), 5),
        (850, False, ("ngram", 32768), 8),  # one saved chat of 32K still fits
        (700, False, "keep", 7),  # not even that: the drafted start with all its saved chats
        (1630, False, ("off", 119808), 3),  # n-grams would take the last 35 MiB of them
        (700, True, ("ngram", 160000), 2),  # a small prompt cache set by hand is no reason
    ],
)
def test_a_longer_context_leaves_room_for_saved_chats(
    switch, monkeypatch, ram_mib, by_hand, want, calls
):
    monkeypatch.setattr(lc, "_draft_ctx_is_auto", lambda intent, env: True)
    seen = []
    backend = SimpleNamespace(
        _serial_load_lock = threading.RLock(),
        _cancel_event = threading.Event(),
        _cpu_fallback_reason = None,
    )

    def launch(ctx, kind = None):
        saved = 64 if by_hand else min(8192, ram_mib - (5 * ctx) // 1000)
        args = ["-c", str(ctx), "--parallel", "1", "--cache-ram", str(max(0, saved))]
        return lc._LaunchFacts.read(args + (["--spec-type", kind] if kind else []), {}, False)

    @lc._plan_again_as_auto
    def load(self, intent, load_cancel_event):
        state = lc._AS_AUTO_PLAN
        if state.plan is None:
            own = launch(8192, "draft-mtp")._replace(prompt_cache_mib = 64 if by_hand else 8192)
            plan = state.compare(lc._AsAutoPlan(own, ()))
            if plan is not None:
                raise plan
            return "keep"
        now = state.plan.now
        facts = launch(min(160000, now.ctx_cap or 160000))
        if now.floor_spec == "ngram" and not by_hand:
            facts = facts._replace(prompt_cache_mib = facts.prompt_cache_mib - 35)
        if state.silent:
            seen.append(now.ctx_cap)
            raise lc._AsAutoFacts(facts)
        assert state.plan.starts(facts, 0, None)
        return now.floor_spec, facts.ctx

    assert load(backend, AUTO) == want
    assert len(seen) == calls, seen
