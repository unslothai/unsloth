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


def _passes(
    crashed,
    launch,
    user_args = (),
    env = None,
    now_env = None,
):
    return _crashed(crashed, env)._keeps_more_free_than_crashed(launch, now_env or {}, user_args)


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
    assert backend._keeps_more_free_than_crashed(_fixed(65536, *more), {}, ()) is passes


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
    assert not backend._keeps_more_free_than_crashed(launch, {}, ())
    backend._gpu_oom_recovery = ("key", {("p", 0): 2048.0}, 1024.0)
    assert backend._keeps_more_free_than_crashed(launch, {}, ())


def test_an_unknown_crash_or_an_unread_size_starts_as_planned():
    assert LlamaCppBackend()._keeps_more_free_than_crashed(_fit(1), {}, ())
    backend = _crashed(_fixed(65536))
    backend._estimate_kv_cache_bytes = lambda *_a, **_k: 1 / 0
    assert backend._keeps_more_free_than_crashed(_fixed(65536), {}, ())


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


@pytest.mark.parametrize(
    "chats, drafter, kept",
    [
        ({"n_parallel": 4, "n_parallel_from_default": True}, False, [(4, False)] * 3),
        (
            {"n_parallel": 4, "n_parallel_from_default": True},
            True,
            [(4, True)] * 3 + [(0, True)] * 3,
        ),
        ({"n_parallel": 1, "n_parallel_from_default": True}, True, [(0, True)] * 3),
        ({"n_parallel": 4}, False, []),
    ],
    ids = ["chats", "both", "one-chat", "typed"],
)
def test_chats_go_after_the_context_and_the_drafter_last(tmp_path, chats, drafter, kept):
    backend, intent, _plans = _special_backend(tmp_path, lambda _reserve: 1815)
    intent = dataclasses.replace(intent, **chats)
    _spawn(backend, intent)
    backend._process.poll = lambda: 1
    backend._healthy = False
    backend._note_gpu_oom_strike(intent)
    keeps_more, seen = backend._keeps_more_free_than_crashed, []
    if drafter:
        fit_target = backend._device_fit_target_argv
        backend._device_fit_target_argv = lambda cmd, *a: fit_target(
            [*cmd, "--spec-type", "draft-mtp"], *a
        )

    def note(*args):
        seen.append((backend._gpu_oom_keeps_slots, backend._gpu_oom_keeps_drafter))
        return keeps_more(*args)

    backend._keeps_more_free_than_crashed = note
    with llama_cpp._automatic_recovery_load():
        _spawn(backend, intent)
    # The last plan is not compared.
    assert seen == [(0, False), *kept, *[(0, False)] * 3]
    assert (backend._gpu_oom_keeps_slots, backend._gpu_oom_keeps_drafter) == (0, False)


def test_a_cancelled_restart_plans_no_further(tmp_path):
    backend, intent, plans = _special_backend(tmp_path, lambda _reserve: 1815)
    _spawn(backend, intent)
    backend._process.poll = lambda: 1
    backend._healthy = False
    backend._note_gpu_oom_strike(intent)
    keeps_more = backend._keeps_more_free_than_crashed

    def cancel(*args):
        backend._cancel_event.set()
        return keeps_more(*args)

    backend._keeps_more_free_than_crashed = cancel
    with llama_cpp._automatic_recovery_load():
        assert backend.load_model(intent) is False
    assert plans == [0, 1024]


def test_a_shorter_planned_context_needs_no_second_plan(tmp_path):
    backend, gguf = _planned_ctx_backend(tmp_path)
    intent = GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test", n_ctx = 0)
    asked = []
    keeps_more = backend._keeps_more_free_than_crashed
    backend._keeps_more_free_than_crashed = lambda *a: asked.append(keeps_more(*a)) or asked[-1]
    first, _mask, respawn, _ = _strike_and_respawn(backend, intent)
    assert int(h.last(respawn, "-c")) < int(h.last(first, "-c"))
    assert asked == [True]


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


def test_a_whole_model_moves_to_ram_instead_of_starting_as_it_crashed(tmp_path):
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
        assert int(H.flag(launches[2], "--fit-target")) >= 2048, cell
    # The context gives way before the chats: the restart that crashed the same way again had three.
    row = next(row for cell, (row, *_rest) in rows.items() if cell.endswith("|19700"))
    assert [H.flag(argv, "--parallel") for argv, _env in row["restarts"]] == ["3", "2"]


def test_the_projector_goes_to_ram_before_layers_of_a_dense_model(tmp_path):
    card = {"cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"), "total_mib": 24564}
    profiles = {"20050": {**card, "free_mib": 20_050, "gpu_oom_restarts": 2}}
    cell = "cuda-linux|muse_glimmer_q4kxl|v24|g4|r64|20050"
    (rows,) = H.plan_variants(
        tmp_path, [([cell], {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles = profiles
    )
    row = rows[cell][0]
    assert row["error"] is None
    (crashed, _), (again, _) = row["restarts"]
    # The same chats with 8 bits crashed with the projector on the card.
    assert "--no-mmproj-offload" not in crashed
    assert "--no-mmproj-offload" in again
    assert (H.flag(again, "-ngl"), H.flag(again, "--fit")) == ("-1", "off")
    assert int(H.flag(again, "-c")) > 100_000
    assert H.flag(again, "--cache-type-k") is None
