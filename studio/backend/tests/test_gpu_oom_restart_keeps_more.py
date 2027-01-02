# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The restart after a GPU out-of-memory crash never is the launch that crashed, and keeps 256 MiB more free."""

from __future__ import annotations

import dataclasses

import pytest

import core.inference.llama_cpp as llama_cpp
from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend

from . import _launch_plan_harness as H
from . import _sidecar_fit_helpers as h
from .test_llama_cpp_gpu_oom_respawn import _planned_ctx_backend, _spawn, _strike_and_respawn

FIT = ["llama-server", "-m", "m.gguf", "-c", "32768", "--parallel", "1", "--fit", "on"]
FIXED = ["llama-server", "-m", "m.gguf", "-ngl", "-1", "--fit", "off"]


def _fit(target, *more):
    return [*FIT, "--fit-target", str(target), *more]


def _fixed(ctx, *more):
    return [*FIXED, "-c", str(ctx), *more]


def _crashed(argv, env = None):
    backend = LlamaCppBackend()
    # 1 MiB of K/V cache for every 32 tokens, and nothing else that grows.
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda ctx, *_a, **_k: ctx * 32 * 1024
    backend._compute_buffer_ctx_bytes = lambda *_a, **_k: 0
    backend._estimate_compute_buffer_bytes = lambda **_k: 0
    backend._estimate_mtp_overhead_bytes = lambda *_a, **_k: 0
    backend._gpu_oom_crashed_launch = (argv, env or {})
    return backend


def _keeps_more(
    backend,
    launch,
    env = None,
    user_args = (),
):
    return backend._mib_more_free_than_crashed(launch, env or {}, user_args) >= 256


def _passes(
    crashed,
    launch,
    user_args = (),
    env = None,
    now_env = None,
):
    return _keeps_more(_crashed(crashed, env), launch, now_env, user_args)


@pytest.mark.parametrize(
    "crashed, launch, passes",
    [
        # NemoChonk on 24 GB: the special launch crashed at 1815, the plain one keeps 1760.
        (_fit(1815), _fit(1760), False),
        (_fit(1815), _fit(1815), False),
        (_fit(1815), _fit(2070), False),
        (_fit(1815), _fit(2071), True),
        (_fit("1024,1024"), _fit("2048,1100"), False),
        (_fit("1024,1024"), _fit("2048,2048"), True),
        (_fit("1024"), _fit("2048,2048"), True),
        (_fixed(65536), _fixed(65536), False),
        (_fixed(65536), _fixed(57600), False),
        (_fixed(65536), _fixed(57344), True),
        # Without the fitter a launch leaves about the fitter's default.
        (_fixed(65536), _fit(1100), False),
        (_fixed(65536), _fit(2048), True),
        (_fit(1024), _fixed(65536), True),
    ],
)
def test_what_a_restart_must_keep_free(crashed, launch, passes):
    assert _passes(crashed, launch) is passes


def test_other_weights_on_the_card_only_have_to_differ():
    assert _passes(_fixed(65536), _fixed(65536, "--n-cpu-moe", "4"))
    assert _passes(
        _fixed(65536),
        _fixed(65536),
        env = {"CUDA_VISIBLE_DEVICES": "0"},
        now_env = {"CUDA_VISIBLE_DEVICES": "0,1"},
    )


@pytest.mark.parametrize(
    "free, target, more, passes",
    [
        # 4,096 MiB of weights and 2,048 of K/V cache after a crash that kept the fit target free.
        (10_000, 3000, (), True),
        (9_399, 3000, (), False),
        (9_400, 3000, (), True),
        (None, 3000, (), True),
        (9_399, 3000, ("--n-cpu-moe", "4"), True),
    ],
)
def test_a_whole_model_after_a_launch_with_a_fit_target(free, target, more, passes):
    backend = _crashed(_fit(target))
    backend._gpu_oom_plan_free_mib = free
    backend._get_gguf_size_bytes = lambda _path: 4096 * 1024**2
    assert _keeps_more(backend, _fixed(65536, *more)) is passes


@pytest.mark.parametrize("free, passes", [(20_000, True), (10_239, False), (10_240, True)])
def test_a_small_model_on_a_large_card_starts_again_as_it_was(free, passes):
    # 4,096 MiB of weights and 2,048 of K/V cache: with 4,096 left, other programs had filled the card.
    backend = _crashed(_fixed(65536))
    backend._gpu_oom_plan_free_mib = free
    backend._get_gguf_size_bytes = lambda _path: 4096 * 1024**2
    assert _keeps_more(backend, _fixed(65536)) is passes
    # A plan after it, and the crash of such a plan, are not let off: the restart has to keep more.
    for wanted in (llama_cpp._OomTry(slots = 1), llama_cpp._OomTry(least_ctx = 32768)):
        backend._gpu_oom_try = wanted
        assert not _keeps_more(backend, _fixed(65536))


def test_the_drafter_is_sized_by_its_own_micro_batch(tmp_path):
    head = tmp_path / "draft.gguf"
    head.write_bytes(b"0" * 1024**2)
    backend, asked = _crashed(_fixed(4096)), []
    backend._estimate_mtp_overhead_bytes = lambda ctx, **kw: asked.append(kw) or 7 * 1024**2
    drafts = ["--model-draft", str(head), "--spec-draft-n-ubatch", "64", "--ubatch-size", "1024"]
    for kind in ("ngram-mod,draft-dspark", "draft-mtp"):
        assert backend._fixed_launch_mib(_fixed(4096, "--spec-type", kind, *drafts), {}) == 128 + 7
    assert [kw["n_ubatch"] for kw in asked] == [64, 64]
    assert [kw["mtp_keeps_target_ctx"] for kw in asked] == [False, True]
    assert {kw["draft_weights_bytes"] for kw in asked} == {1024**2}
    off = _fixed(4096, "--spec-type", "draft-mtp", *drafts, "--spec-draft-ngl", "0")
    assert backend._fixed_launch_mib(off, {}) == 128


def test_a_typed_fit_target_stays_and_the_rest_must_differ():
    typed = ["--fit-target", "3000"]
    assert not _passes(_fit(3000), [*_fit(3000), "--port", "5000"], typed)
    assert _passes(_fit(3000), _fit(3000, "--ubatch-size", "256"), typed)
    assert _passes(_fit(3000), _fit(3000), typed, env = {"LLAMA_KV_LEND": "8192"})


def test_a_crash_that_named_its_card_is_cured_on_that_card():
    backend = _crashed(_fit("1024,1024"))
    launch = _fit("2048,1024")
    assert not _keeps_more(backend, launch)
    backend._gpu_oom_recovery = ("key", {("p", 0): 2048.0}, 1024.0)
    assert _keeps_more(backend, launch)
    # One card is written with two entries, the second for no card.
    backend = _crashed(_fixed(65536))
    backend._gpu_oom_recovery = ("key", {("p", 0): 2048.0}, 1024.0)
    assert _keeps_more(backend, _fit("2048,512"))
    assert not _keeps_more(backend, _fit("1200,512"))


def test_an_unknown_crash_or_an_unread_size_starts_as_planned():
    assert _keeps_more(LlamaCppBackend(), _fit(1))
    backend = _crashed(_fixed(65536))
    backend._estimate_kv_cache_bytes = lambda *_a, **_k: 1 / 0
    assert _keeps_more(backend, _fixed(65536))


def _special_backend(tmp_path, keeps):
    """A model whose launch keeps ``keeps(reserve)`` MiB free, whatever Studio planned."""
    backend, gguf = h.cuda_backend(tmp_path, memory = ((0, 46_000, 46_000),))
    plans = []

    def special(
        cmd,
        _env,
        _ids,
        _user = None,
    ):
        # A plan may ask more than once.
        reserve = backend._gpu_oom_headroom_mib(backend._restart_guard_intent)
        if plans[-1:] != [reserve]:
            plans.append(reserve)
        return llama_cpp._with_flag_value(
            [*cmd, "--fit-target", "0"], "--fit-target", str(keeps(reserve))
        )

    backend._device_fit_target_argv = special
    return backend, GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test", n_ctx = 8192), plans


@pytest.mark.parametrize(
    "keeps, target, reserves",
    [
        # Enough at once: one plan, as before.
        (lambda reserve: 1815 + int(reserve), "2839", [0, 1024]),
        # The special launch leaves, and the plain one keeps less free than the crashed one.
        (lambda reserve: 736 + int(reserve) if reserve else 1815, "2272", [0, 1024, 1536]),
        (lambda reserve: 1815 if reserve < 2000 else 4000, "4000", [0, 1024, 1536, 2048]),
        # No reserve helps: three more plans, then the launch without them.
        (lambda reserve: 1815, "1815", [0, 1024, 1536, 2048, 2560, 1024]),
    ],
    ids = ["enough", "less-free", "two-steps", "never"],
)
def test_the_reserve_grows_until_the_restart_keeps_more(tmp_path, keeps, target, reserves):
    backend, intent, plans = _special_backend(tmp_path, keeps)
    first, _mask, respawn, _ = _strike_and_respawn(backend, intent)
    assert h.last(first, "--fit-target") == "1815"
    assert h.last(respawn, "--fit-target") == target
    assert plans == reserves
    # The next load of the same settings starts from the strikes alone.
    assert backend._gpu_oom_headroom_mib(intent) == 1024


@pytest.mark.parametrize("kv", [None, "q8_0"])
def test_more_reserve_shortens_the_context_before_16_bit_kv_goes(tmp_path, kv):
    backend, intent, _plans = _special_backend(
        tmp_path, lambda reserve: 1815 + (reserve > 2000) * 512
    )
    fit_target, steps = backend._device_fit_target_argv, {}

    def seen(cmd, *args):
        reserve = backend._gpu_oom_headroom_mib(backend._restart_guard_intent)
        steps[reserve] = llama_cpp._kv_step_enabled()
        return fit_target(cmd + (["--cache-type-k", kv, "--cache-type-v", kv] if kv else []), *args)

    backend._device_fit_target_argv = seen
    _strike_and_respawn(backend, intent)
    # A launch that crashed with 8 bits may keep them.
    assert steps == {0: True, 1024: True, 1536: kv is not None, 2048: kv is not None}
    assert llama_cpp._kv_step_enabled()


def _plan(
    ctx,
    slots,
    drafter = False,
    fit = "off",
    kv = "f16",
):
    argv = ["llama-server", "-c", str(ctx), "--parallel", str(slots), "--fit", fit]
    argv += ["--cache-type-k", kv, "--cache-type-v", kv]
    argv += ["--spec-type", "draft-mtp"] if drafter else []
    return llama_cpp._OomReservePlan(argv, {}, 0.0)


@pytest.mark.parametrize(
    "today, moe, auto_slots, tries",
    [
        # Context first, then experts to RAM, then one chat less, and the drafter last.
        (
            _plan(100_000, 2, True),
            True,
            True,
            [(n, card, d) for d in (True, False) for n in (2, 1) for card in (True, False)],
        ),
        (_plan(100_000, 3), False, True, [(3, True, False), (2, True, False), (1, True, False)]),
        (_plan(100_000, 4), True, False, [(0, True, False), (0, False, False)]),
        (_plan(100_000, 2, fit = "on"), True, True, [(2, False, False), (1, False, False)]),
    ],
    ids = ["experts", "dense", "typed-chats", "spilled"],
)
def test_what_the_restart_gives_up_in_turn(today, moe, auto_slots, tries):
    found = list(llama_cpp._oom_tries(today, moe, auto_slots, True))
    # The last one leaves the chats to Studio.
    last = [(0, None, False)] * auto_slots
    assert [(t.slots, t.on_card, t.drafter) for t in found] == [*tries, *last]
    assert {(t.least_ctx, t.full_kv) for t in found} == {(60_000, True)}


def test_the_picture_encoder_goes_to_ram_before_a_chat_goes():
    today = _plan(100_000, 2)
    today.mmproj = True
    found = [
        (t.slots, t.full_kv, t.mmproj_in_ram)
        for t in llama_cpp._oom_tries(today, False, True, False)
    ]
    assert found[:3] == [(2, True, False), (2, True, True), (1, True, False)]
    # Once in RAM it stays there.
    today.mmproj_in_ram = True
    assert all(t.mmproj_in_ram for t in [*llama_cpp._oom_tries(today, False, False, False)])


@pytest.mark.parametrize(
    "crashed_full_kv, kv, kept",
    [
        (True, "f16", True),
        (True, "q8_0", True),
        (False, "q8_0", False),
        (False, "f16", True),
    ],
)
def test_16_bit_kv_is_not_given_up(crashed_full_kv, kv, kept):
    (only,) = llama_cpp._oom_tries(_plan(50_000, 1, kv = kv), False, False, crashed_full_kv)
    assert only.full_kv is kept


@pytest.mark.parametrize(
    "ctx, least", [(200_000, 120_000), (54_000, 32_768), (40_000, 32_768), (8192, 8192)]
)
def test_the_least_context_of_a_restart(ctx, least):
    (*_, last) = llama_cpp._oom_tries(_plan(ctx, 1), False, True, True)
    assert last.least_ctx == least
    # After a restart that had given up context: half of that.
    (*_, last) = llama_cpp._oom_tries(_plan(ctx, 1), False, True, True, 150_000)
    assert last.least_ctx == 150_000


@pytest.mark.parametrize(
    "sizes, started",
    [
        # Two chats keep enough context, three do not.
        ({0: 32768, 3: 16384, 2: 32768}, 2),
        # No plan does: the longest context, from half of Studio's own restart on.
        ({0: 32768, 3: 12288, 2: 10240, 1: 16384}, 1),
        ({0: 32768, 3: 12288, 2: 10240, 1: 14336}, 0),
    ],
    ids = ["one-chat-less", "longest", "under-half"],
)
def test_the_restart_takes_the_first_plan_that_keeps_enough(tmp_path, sizes, started):
    backend, intent, _plans = _special_backend(
        tmp_path, lambda reserve: 1815 + (reserve > 1100) * 512
    )
    intent = dataclasses.replace(intent, n_parallel = 3, n_parallel_from_default = True)
    fit_target, seen = backend._device_fit_target_argv, []

    def plan(cmd, *args):
        slots, step = backend._gpu_oom_try.slots, backend._gpu_oom_try.step
        seen.append(slots)
        size = sizes[slots] if slots or not step else 8192
        cmd = llama_cpp._with_flag_value(cmd, "-c", str(size))
        return fit_target(llama_cpp._with_flag_value(cmd, "--parallel", str(slots or 3)), *args)

    backend._gpu_oom_try = llama_cpp._OomTry(checked = False)
    backend._device_fit_target_argv = plan
    _first, _mask, respawn, _ = _strike_and_respawn(backend, intent)
    assert seen[-1] == started
    assert h.last(respawn, "-c") == str(sizes[started])


@pytest.mark.parametrize("enough", [True, False])
def test_where_no_plan_keeps_enough_the_drafter_goes(tmp_path, enough):
    backend, intent, plans = _special_backend(
        tmp_path, lambda reserve: 1815 + enough * int(reserve)
    )
    backend._gpu_oom_can_drop_drafter = True
    if enough:
        _strike_and_respawn(backend, intent)
        return
    with pytest.raises(llama_cpp._ReloadWithoutDrafter):
        _strike_and_respawn(backend, intent)
    assert plans == [0, 1024, 1536, 2048, 2560]


@pytest.mark.parametrize("gave_up, started", [(True, 2), (False, 0)])
def test_a_second_restart_keeps_half_of_the_first(tmp_path, gave_up, started):
    # Studio's own second restart has too little context and enough room; one chat less has both.
    backend, intent, _plans = _special_backend(tmp_path, lambda reserve: 1815 + int(reserve))
    intent = dataclasses.replace(intent, n_parallel = 3, n_parallel_from_default = True)
    fit_target = backend._device_fit_target_argv
    sizes = {0: 8192, 3: 12288, 2: 65536}

    def plan(cmd, *args):
        slots = backend._gpu_oom_try.slots
        size = sizes[slots] if backend._gpu_oom_headroom_mib(intent) else 131072
        cmd = llama_cpp._with_flag_value(cmd, "-c", str(size))
        return fit_target(llama_cpp._with_flag_value(cmd, "--parallel", str(slots or 3)), *args)

    backend._gpu_oom_try = llama_cpp._OomTry(checked = False)
    backend._device_fit_target_argv = plan
    strike = backend._note_gpu_oom_strike

    def noted(*args):
        backend._gpu_oom_shorter_argv = list(backend._launched_argv) if gave_up else None
        strike(*args)

    backend._note_gpu_oom_strike = noted
    _first, _mask, respawn, _ = _strike_and_respawn(backend, intent)
    assert h.last(respawn, "-c") == str(sizes[started])


def test_a_cancelled_restart_plans_no_further(tmp_path):
    backend, intent, plans = _special_backend(tmp_path, lambda _reserve: 1815)
    _spawn(backend, intent)
    backend._process.poll = lambda: 1
    backend._healthy = False
    backend._note_gpu_oom_strike(intent)
    more_free = backend._mib_more_free_than_crashed

    def cancel(*args):
        backend._cancel_event.set()
        return more_free(*args)

    backend._mib_more_free_than_crashed = cancel
    with llama_cpp._automatic_recovery_load():
        assert backend.load_model(intent) is False
    assert plans == [0, 1024]


def test_a_shorter_planned_context_needs_no_second_plan(tmp_path):
    backend, gguf = _planned_ctx_backend(tmp_path)
    intent = GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test", n_ctx = 0)
    asked = []
    more_free = backend._mib_more_free_than_crashed
    backend._mib_more_free_than_crashed = lambda *a: asked.append(more_free(*a)) or asked[-1]
    first, _mask, respawn, _ = _strike_and_respawn(backend, intent)
    assert int(h.last(respawn, "-c")) < int(h.last(first, "-c"))
    (more,) = asked
    assert more >= 256


def test_gemma_does_not_start_again_as_it_crashed(tmp_path):
    # #29394: with the projector in RAM the same four chats fit once more, whatever the first reserve keeps free.
    card = {"cuda_card": ("NVIDIA GeForce RTX 5090", "12.0"), "total_mib": 32607}
    sizes = range(26_500, 27_300, 100)
    profiles = {str(f): {**card, "free_mib": f, "gpu_oom_restarts": 1} for f in sizes}
    cells = ["cuda-linux|gemma4_26b_a4b_q4kxl|v32|g4|r64|" + p for p in profiles]
    (rows,) = H.plan_variants(
        tmp_path, [(cells, {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles = profiles
    )
    for cell, (row, _summary, _argv) in rows.items():
        assert row["error"] is None, cell
        ((again, _env),) = row["restarts"]
        seats = [(int(H.flag(a, "-c")), int(H.flag(a, "--parallel"))) for a in (row["argv"], again)]
        assert seats[0] == (262144, 4), cell
        # Fewer chats or less context.
        assert seats[1] < seats[0], cell
        for flag in ("--spec-type", "--cache-type-k"):
            assert H.flag(again, flag) == H.flag(row["argv"], flag), cell


def test_a_whole_model_does_not_start_again_as_it_crashed(tmp_path):
    # 24 GB cards with 18.9 to 20.1 GB free: four chats with 8-bit K/V, all on the card.
    card = {"cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"), "total_mib": 24564}
    sizes = range(18_900, 20_101, 400)
    profiles = {str(f): {**card, "free_mib": f, "gpu_oom_restarts": 2} for f in sizes}
    cells = ["cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r64|" + p for p in profiles]
    (rows,) = H.plan_variants(
        tmp_path, [(cells, {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles = profiles
    )
    for cell, (row, _summary, _argv) in rows.items():
        assert row["error"] is None, cell
        launches = [row["argv"], *(argv for argv, _env in row["restarts"])]
        assert len(launches) == 3, cell
        for crashed, again in zip(launches, launches[1:]):
            keeps = [int(H.flag(a, "--fit-target") or 0) for a in (crashed, again)]
            seats = [(int(H.flag(a, "-c")), int(H.flag(a, "--parallel"))) for a in (crashed, again)]
            assert keeps[1] >= keeps[0] + 256 or seats[1] < seats[0], cell
            # 16-bit K/V is not given up, and a model that left the card does not come back whole.
            assert H.flag(again, "--cache-type-k") is None or H.flag(
                crashed, "--cache-type-k"
            ), cell
            assert keeps[1] or not keeps[0], cell
        # As long as the context stays long enough, the model stays on the card.
        assert keeps[1] or seats[1][0] >= 32768, cell
    row = next(row for cell, (row, *_rest) in rows.items() if cell.endswith("|18900"))
    assert int(H.flag(row["restarts"][1][0], "--fit-target")) >= 2048
    # The chats of Studio's own restart stay.
    row = next(row for cell, (row, *_rest) in rows.items() if cell.endswith("|19700"))
    assert H.flag(row["restarts"][0][0], "--parallel") == "3"


def test_muse_keeps_16_bit_kv_and_its_context_with_the_picture_encoder_in_ram(tmp_path):
    card = {"cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"), "total_mib": 24564}
    profiles = {str(f): {**card, "free_mib": f, "gpu_oom_restarts": 2} for f in (20_050, 20_350)}
    cells = ["cuda-linux|muse_glimmer_q4kxl|v24|g4|r64|" + p for p in profiles]
    (rows,) = H.plan_variants(
        tmp_path, [(cells, {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles = profiles
    )
    for cell, (row, _summary, _argv) in rows.items():
        assert row["error"] is None, cell
        (crashed, _), (again, _) = row["restarts"]
        # The second crash had 8 bits and the encoder on the card.
        assert H.flag(crashed, "--cache-type-k") == "q8_0", cell
        assert "--no-mmproj-offload" not in crashed, cell
        assert H.flag(again, "--cache-type-k") is None, cell
        assert "--no-mmproj-offload" in again, cell
        assert (H.flag(again, "-ngl"), H.flag(again, "--fit")) == ("-1", "off"), cell
        assert H.flag(again, "-c") == H.flag(crashed, "-c"), cell


@pytest.mark.parametrize("gen", [3, 4])
def test_a_launch_that_lends_chat_memory_does_not_write_its_own_fit_target_again(tmp_path, gen):
    card = {"cuda_card": ("NVIDIA GeForce RTX 5060 Ti", "12.0"), "total_mib": 16311}
    link = {"width": 8, "cpus": 32, "phys": 16}
    profiles = {"5060": {**card, **link, "free_mib": 15_800, "gpu_oom_restarts": 1}}
    cell = f"cuda-linux|qwen4_35b_a3b_q4kxl|v16|g{gen}|r64|5060"
    (rows,) = H.plan_variants(
        tmp_path, [([cell], {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles = profiles
    )
    row = rows[cell][0]
    assert row["error"] is None
    assert row["env_added"]["LLAMA_KV_LEND"] == "8192"
    ((again, env),) = row["restarts"]
    targets = [int(H.flag(a, "--fit-target").split(",")[0]) for a in (row["argv"], again)]
    assert targets[1] >= targets[0] + 256
    assert "LLAMA_KV_LEND" not in env
