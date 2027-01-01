# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402


AUTO = lc.GgufLoadIntent(
    model_identifier = "DeepSeek-V4.1-Flash-1214",
    n_ctx = 0,
    n_parallel = 4,
    n_parallel_from_default = True,
    dspark_draft_path = "/models/dspark-head.gguf",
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
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: False)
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
        ("dspark", 8192, 8192, 0, 1, "keep"),
        ("dspark", 8192, 11264, 11264, 1, "keep"),
        ("dspark", 8192, 12288, 0, 1, "off"),
        ("dspark", 8192, 14592, 12800, 1, "off"),
        ("dspark", 8192, 28160, 28160, 1, "ngram"),
        ("dspark", 8192, 39936, 38144, 1, "ngram"),
        ("dspark", 8192, 90368, 86784, 2, "ngram"),
        ("mtp", 8192, 184064, 184064, 1, "ngram"),
        ("mtp", 8192, 32768, 32767, 1, "off"),
        ("dspark", 32768, 90368, 86784, 1, "keep"),
        ("", 188160, 0, 0, 2, "keep"),
        ("", 159744, 0, 0, 2, "keep"),
    ],
)
def test_plans_before_spawning(switch, monkeypatch, kind, ctx, plain, ngram, slots, want):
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


@pytest.mark.parametrize("mac", [False, True])
@pytest.mark.parametrize("ctx", [3072, 8192, 24576])
def test_a_mac_keeps_its_drafter(switch, monkeypatch, mac, ctx):
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: mac)
    backend = SimpleNamespace(
        _serial_load_lock = threading.RLock(),
        _cancel_event = threading.Event(),
        _cpu_fallback_reason = None,
    )

    @lc._plan_again_as_auto
    def load(self, intent, load_cancel_event):
        state = lc._AS_AUTO_PLAN
        if state.plan is None:
            plan = state.compare and state.compare(lc._AsAutoPlan(_launch(ctx, "mtp", 1), ()))
            if plan:
                raise plan
            return "keep"
        facts = _launch(90368, "", 1)
        if state.silent:
            raise lc._AsAutoFacts(facts)
        return state.plan.now.floor_spec

    assert load(backend, AUTO) == ("keep" if mac else "ngram")


@pytest.mark.parametrize(
    "ram_mib, by_hand, want, calls",
    [
        (9000, False, ("ngram", 160000), 2),
        (1800, False, ("ngram", 119808), 3),
        (1400, False, ("ngram", 67328), 5),
        (850, False, ("ngram", 32768), 8),
        (700, False, "keep", 7),
        (1630, False, ("off", 119808), 3),
        (700, True, ("ngram", 160000), 2),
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


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux launch harness")
def test_real_plan_drops_only_autos_drafter_and_is_reused(tmp_path):
    card = {**H.PROFILES["commit_none"], "server_runs": 1}
    profiles = {"auto_runs": card, "mtp_runs": {**card, "spec": "mtp"}}
    cell = "rocm-win|nemochonk_95b_a7b_q4kxl|v08|g4|r64|"
    auto, typed = (cell + name for name in profiles)
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    on, off = H.plan_variants(
        tmp_path,
        [([auto, typed], {}, release), ([auto, typed], {SWITCH: "0"}, release)],
        profiles = profiles,
    )
    for rows in (on, off):
        assert all(row["started"]["reused"] for row, _, _ in rows.values())
    assert "c=8192 " in off[auto][1] and "spec=mtp" in off[auto][1], off[auto][1]
    assert on[auto][0]["started"]["context_length"] >= lc._DRAFTER_TRIM_CTX_FLOOR
    assert "spec=ngram-mod" in on[auto][1], on[auto][1]
    assert on[typed][1] == off[typed][1] and "spec=mtp" in on[typed][1]


@pytest.mark.parametrize(
    "change, hit",
    [
        ({}, True),
        ({"ctx": 8192}, True),
        ({"ctx": 8192, "architecture": "qwen4exp"}, True),
        ({"ctx": 0}, False),
        ({"typed": True}, False),
        ({"typed": True, "ctx": 8192}, True),
        ({"backend": "vulkan"}, False),
        ({"backend": "vulkan", "ctx": 8192}, True),
        # Timed down to 4,900 MiB.
        ({"detected_gpus": [(0, 4900)]}, True),
        ({"detected_gpus": [(0, 4800)]}, False),
        # More memory free: a little more context.
        ({"ctx": 36864}, True),
        ({"ctx": 49152}, False),
        ({"architecture": "qwen4exp"}, False),
        # UD-Q4_K_XL was not timed.
        ({"file_bytes": 49 * 1024**3}, False),
        ({"detected_gpus": [(0, 5900), (1, 5900)]}, False),
        ({"total_by_idx": {0: 6141}}, True),
        ({"total_by_idx": {0: 4096}}, False),
        # An 8 GB card writes new text faster with its drafter.
        ({"total_by_idx": {0: 8192}}, False),
        ({"total_by_idx": {}}, False),
    ],
)
def test_nemochonk_on_a_small_card_counts_32768_tokens_as_short(monkeypatch, change, hit):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    card = {
        "ctx": 32768,
        "architecture": "nemochonk",
        "file_bytes": 26_760_020_512,
        "detected_gpus": [(0, 5900)],
        "total_by_idx": {0: 6144},
    }
    assert lc._draft_ctx_floor_hit(**{**card, **change}) is hit


@pytest.mark.parametrize(
    "args, env, by_hand",
    [
        ([], {}, False),
        ([], {"LLAMA_ARG_THREADS": "8"}, False),
        (["--fit-target", "1024"], {}, True),
        ([], {"LLAMA_ARG_FIT_TARGET": "1024"}, True),
        ([], {"LLAMA_ARG_UBATCH": "1024"}, True),
        ([], {"LLAMA_ARG_CACHE_TYPE_K": "q4_0"}, True),
    ],
)
def test_a_variable_of_the_users_own_counts_like_its_flag(args, env, by_hand):
    assert lc._sized_by_hand(args, env) is by_hand


@pytest.mark.parametrize(
    "marked, plain, want", [(True, 165120, "ngram"), (True, 40960, "keep"), (False, 165120, "keep")]
)
def test_a_marked_launch_is_planned_without_its_drafter(switch, monkeypatch, marked, plain, want):
    monkeypatch.setattr(lc, "_draft_ctx_is_auto", lambda intent, env: True)
    backend = SimpleNamespace(
        _serial_load_lock = threading.RLock(),
        _cancel_event = threading.Event(),
        _cpu_fallback_reason = None,
    )

    @lc._plan_again_as_auto
    def load(self, intent, load_cancel_event):
        state = lc._AS_AUTO_PLAN
        if state.plan is None:
            own = _launch(32768, "mtp", 1)._replace(draft_floor = marked)
            plan = state.compare(lc._AsAutoPlan(own, ()))
            if plan is not None:
                raise plan
            return "keep"
        if state.silent:
            raise lc._AsAutoFacts(_launch(plain, "", 1))
        return state.plan.now.floor_spec

    assert load(backend, AUTO) == want


@pytest.mark.parametrize(
    "change, want",
    [
        ({}, "544"),
        ({"spec": "draft-mtp"}, None),
        ({"ctx": "32768"}, None),
        ({"target": "768"}, None),
        ({"cache": ["--moe-cache-mib", "auto"]}, None),
        ({"total": [8192]}, None),
        ({"arch": "qwen4exp"}, None),
    ],
)
def test_the_long_context_of_a_small_card_leaves_room_for_a_picture(monkeypatch, change, want):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    now = {"spec": "ngram-mod", "ctx": "165120", "target": "512", "cache": [], "total": [6144]}
    now |= {"arch": "nemochonk", **change}
    cmd = ["llama-server", "-c", now["ctx"], "--fit", "on", "--fit-target", now["target"]]
    cmd += ["--spec-type", now["spec"], *now["cache"]]
    out = lc._nemochonk_small_card_fit_target_argv(cmd, {}, now["arch"], now["total"])
    assert (out and out[out.index("--fit-target") + 1]) == want
