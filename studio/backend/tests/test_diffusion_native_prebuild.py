# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""First start on NVIDIA: the native INT8 checks' kernels are compiled on several threads beside the load. CPU only."""

from __future__ import annotations

import contextlib
import threading
import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_convrot_quant as cq
from core.inference import diffusion_int8_gemm as g8
from core.inference import diffusion_native_w8a8_cuda as cr
from core.inference.diffusion_triton_build import compile_only

_DEVICE = torch.device


class _Kernel:
    """Stands in for a Triton kernel: notes the binary a call needs, and whether it was launched or only built."""

    def __init__(self, name, scalars, seen):
        self.name, self.scalars, self.seen = name, scalars, seen

    def _key(self, args, meta):
        ints = tuple((v == 1, v % 16 == 0) for v in args[-self.scalars :])
        types_ = tuple(getattr(a, "dtype", None) for a in args[: -self.scalars])
        return (self.name, types_, ints, tuple(sorted(meta.items())))

    def __getitem__(self, grid):
        return lambda *args, **meta: self.seen.append(("launch", self._key(args, meta)))

    def warmup(self, *args, grid, **meta):
        self.seen.append(("build", self._key(args, meta)))


@pytest.fixture
def card(monkeypatch):
    """A card of capability ``card.cap`` whose tensors live on the CPU."""
    monkeypatch.delenv(cq.PROBE_PREWARM_ENV, raising = False)
    state = types.SimpleNamespace(cap = (12, 0), seen = [], stored = set())
    monkeypatch.setattr(torch, "device", lambda *_a, **_k: _DEVICE("cpu"))
    monkeypatch.setattr(torch.cuda, "device", lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: state.cap)
    triton = types.SimpleNamespace(
        cdiv = lambda a, b: -(-a // b),
        next_power_of_2 = lambda n: 1 << (n - 1).bit_length(),
    )
    monkeypatch.setitem(__import__("sys").modules, "triton", triton)
    monkeypatch.setattr(g8, "triton", triton, raising = False)
    # M is not specialised, so it is left out of the key by passing it through as a multiple of 16.
    gemm = types.SimpleNamespace(
        i8mm_dq = _Kernel("dq", 9, state.seen), i8mm_dq_tma = _Kernel("tma", 7, state.seen)
    )
    rotq = types.SimpleNamespace(triton = triton, rotq_i8 = _Kernel("rotq", 4, state.seen))
    monkeypatch.setattr(g8, "_kernels", lambda: gemm)
    monkeypatch.setattr(cq, "_kernels", lambda: rotq)
    monkeypatch.setattr(cq, "_triton_ok", lambda: True)
    monkeypatch.setattr(cq, "_rotq_scale_fp32", lambda _kind: True)
    monkeypatch.setattr(g8, "_triton_version_ok", lambda *_a: True)
    monkeypatch.setattr(g8, "_prefetch_fix_key", lambda: False)
    monkeypatch.setattr(g8, "_triton38_sm8x", lambda _cap: False)
    desc = types.SimpleNamespace(from_tensor = lambda t, _block: t)
    monkeypatch.setattr(g8, "_tensor_descriptor", lambda: desc)
    monkeypatch.setattr(g8, "_stored_cfg", lambda *_a: None)
    monkeypatch.setattr(g8, "_stored_verdict", lambda *_a: None)
    for name in ("_DEVICE_CFG", "_DEVICE_TILES", "_DEVICE_TMA"):
        monkeypatch.setattr(g8, name, {})
    monkeypatch.setattr(g8, "_UNLISTED_CARDS", set())
    monkeypatch.setattr(cr, "_stored", lambda _index, slot: slot in state.stored)
    monkeypatch.setattr(cr, "_BUILT", {})
    monkeypatch.setattr(cr, "_PREBUILD", {})
    saved = {k: (v.copy() if isinstance(v, (dict, set)) else v) for k, v in cr._STATE.items()}
    for key in ("devices", "gemm", "gemm_cfg", "res", "act", "tma", "tma_res", "tma_act"):
        cr._STATE[key] = {}
    yield state
    cr._STATE.clear()
    cr._STATE.update(saved)


def _run_checks(card, monkeypatch):
    """Every check of a first start on its own operands, the maths they compare with switched off."""
    one = lambda *_a, **_k: torch.zeros(1)
    monkeypatch.setattr(torch, "equal", lambda *_a: True)
    monkeypatch.setattr(cr, "bf16_close", lambda *_a: True)
    monkeypatch.setattr(cr, "reference", lambda *_a: (torch.zeros(1), torch.zeros(1)))
    for name in ("reference_gemm", "reference_gemm_res", "gelu_reference"):
        monkeypatch.setattr(cr, name, one)
    monkeypatch.setattr(g8, "reference", one)
    jobs = g8._gemm_probe_jobs(0)
    assert cr._probe(0, *cr._rotq_plan(card.cap))[0] is not None
    assert all(job() for job in jobs)
    cr._STATE["gemm_cfg"][0], cr._STATE["gemm"][0] = g8.arch_config(card.cap), True
    assert cr._gemm_cases_probe(0) is None
    assert cr._res_probe(0) and cr._act_probe(0)
    cr._STATE["tma"][0] = cr._tma_probe(0)
    if cr._STATE["tma"][0] is not None:
        assert cr._tma_fold_probe(0, "res") and cr._tma_fold_probe(0, "act")


@pytest.mark.parametrize("cap, count", [((12, 0), 38), ((8, 9), 19), ((8, 0), 19)])
def test_the_early_builds_are_exactly_the_kernels_the_checks_launch(card, monkeypatch, cap, count):
    card.cap = cap
    cr._prebuild(0)
    assert {how for how, _ in card.seen} == {"build"}  # nothing ran on the card
    built = [key for _, key in card.seen]
    assert len(built) == len(set(built)) == count  # each once
    card.seen.clear()
    _run_checks(card, monkeypatch)
    assert {how for how, _ in card.seen} == {"launch"}
    assert {key for _, key in card.seen} == set(built)


def test_a_card_with_a_settled_cutlass_tile_builds_the_native_race_ahead_too(card, monkeypatch):
    """RTX 30: the compiled layers skip the tile race there, the native kernels still run it (``settled`` False)."""
    card.cap = (8, 6)
    monkeypatch.setattr(g8, "_cutlass_settled", lambda *_a, **_k: ((0,), (0,)))
    monkeypatch.setattr(g8, "_race_key", lambda *_a: None)
    monkeypatch.setattr(g8, "_stored_verdict", lambda *_a: None)
    tiles = {job[0] for key, job in cr._tile_probe_jobs(0).items() if key[0] == "tile"}
    assert tiles == {g8._FALLBACK_CONFIG, *g8._UNLISTED_RACE_TILES}


def test_a_used_home_builds_nothing(card):
    card.stored.add(cr._rotq_slot(*cr._rotq_plan(card.cap)))
    cr._prebuild(0)
    assert card.seen == []


def test_the_switch_and_a_card_without_bf16_build_nothing(card, monkeypatch):
    monkeypatch.setenv(cq.PROBE_PREWARM_ENV, "0")
    cr._prebuild(0)
    monkeypatch.delenv(cq.PROBE_PREWARM_ENV)
    card.cap = (7, 5)
    cr._prebuild(0)
    assert card.seen == []


def test_a_second_call_builds_nothing_again_and_a_failed_build_is_left_to_the_check(
    card, monkeypatch
):
    real = cr._build_gemm

    def failing(index, tile, tma, *rest):
        if tma:
            raise RuntimeError("no such kernel here")
        real(index, tile, tma, *rest)

    monkeypatch.setattr(cr, "_build_gemm", failing)
    cr._prebuild(0)
    assert len(card.seen) == 28
    cr._prebuild(0)
    assert len(card.seen) == 28


def test_a_stop_skips_the_rest_and_the_next_load_builds_it(card):
    cr._prebuild(0, lambda: len(card.seen) >= 1)
    assert 1 <= len(card.seen) <= cq._PREWARM_MAX_WORKERS
    cr._prebuild(0, lambda: False)
    assert len({key for _, key in card.seen}) == len(card.seen) == 38


def _early(monkeypatch, body):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr("core.inference.rocm_bf16.is_rocm_torch", lambda *_a: False)
    monkeypatch.setattr(cr, "_prebuild", body)
    monkeypatch.setattr(torch, "device", lambda *_a: types.SimpleNamespace(type = "cuda", index = 0))


def test_the_check_and_any_timed_check_wait_for_the_early_builds(card, monkeypatch):
    gate, order = threading.Event(), []

    def body(index, stopped = None):
        assert gate.wait(10)
        order.append("built")

    _early(monkeypatch, body)
    assert cr.start_prebuild("cuda:0", lambda: False)
    waiter = threading.Thread(
        target = lambda: (g8.join_early_probe_prewarm(0), order.append("timed"))
    )
    waiter.start()
    waiter.join(0.1)
    assert waiter.is_alive() and order == []
    gate.set()
    waiter.join(10)
    assert order == ["built", "timed"]


def test_a_stopped_load_decides_nothing_and_a_new_load_follows_it(card, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    ran, gone = [], [False]
    first, second = (lambda: gone[0]), (lambda: False)
    _early(monkeypatch, lambda index, stopped = None: ran.append(stopped))
    assert cr.start_prebuild("cuda:0", first)
    gone[0] = True
    assert cr.prepare("cuda:0") is False
    assert 0 not in cr._STATE["devices"]  # no verdict for this card yet
    assert cr.start_prebuild("cuda:0", second)
    cr.end_prebuild(first)  # the stopped load unwinds after the new one began
    assert cr._PREBUILD[0][1] is second
    cr.end_prebuild(second)
    assert cr._PREBUILD == {} and ran == [first, second]


def test_another_load_still_checks_while_a_stopped_one_unwinds(card, monkeypatch):
    _early(monkeypatch, lambda index, stopped = None: None)
    assert cr.start_prebuild("cuda:0", lambda: True)
    seen = [cr._stopped(0)]
    other = threading.Thread(target = lambda: seen.append(cr._stopped(0)))
    other.start()
    other.join(10)
    assert seen == [True, False]


def test_rocm_starts_only_its_own_early_builds_and_nvidia_only_these(card, monkeypatch):
    _early(monkeypatch, lambda index, stopped = None: None)
    amd = []
    monkeypatch.setattr(g8, "_start_rdna_parity_prewarm", lambda *a: amd.append(a) or True)
    monkeypatch.setattr(cq, "verdict_file_present", lambda: True)
    for rocm in (False, True):
        monkeypatch.setattr("core.inference.rocm_bf16.is_rocm_torch", lambda *_a: rocm)
        monkeypatch.setattr(g8, "is_rocm_torch", lambda *_a: rocm)
        assert cr.start_prebuild("cuda:0", lambda: False) is not rocm
        assert g8.start_early_probe_prewarm(0, rotated = True, producer = False) is rocm
        cr.join_prebuild()
    assert len(amd) == 1


def test_compile_only_copies_the_launch_and_leaves_the_original(card):
    x = torch.empty((2, 512), dtype = torch.bfloat16)
    tile = cr._rotq_plan(card.cap)[0]
    compile_only(cq._rotq_launch, cq._kernels())(x, 256, "native", tile)
    cq._rotq_launch(x, 256, "native", tile)
    assert [how for how, _ in card.seen] == ["build", "launch"]
    assert card.seen[0][1] == card.seen[1][1]


@pytest.mark.parametrize(
    "spec, starts",
    [
        ({"act_int8": True, "rot_group": 256}, True),
        ({"act_int8": True, "rot_group": 0}, False),
        ({"act_int8": False, "rot_group": 0}, False),
        (None, False),
    ],
)
def test_a_video_load_starts_them_only_for_an_offloaded_int8_convrot_model(
    monkeypatch, spec, starts
):
    from core.inference.video import VideoBackend

    calls, ended = [], []
    monkeypatch.setattr(cr, "start_prebuild", lambda device, stopped: calls.append(stopped) or True)
    monkeypatch.setattr(cr, "end_prebuild", ended.append)
    backend = VideoBackend()
    backend._load_token = 4
    backend._start_int8_check_builds(spec, types.SimpleNamespace(torch_device = "cuda:0"), 4)
    assert bool(calls) is starts
    if starts:
        assert calls[0]() is False
        backend._end_int8_check_builds(3)  # another load's end
        assert ended == []
        backend._load_token += 1  # Stop or unload
        assert calls[0]() is True
        backend._start_int8_check_builds(spec, types.SimpleNamespace(torch_device = "cuda:1"), 5)
    backend._end_int8_check_builds(4)
    assert ended == calls[:1]
    backend._end_int8_check_builds(5)
    assert ended == calls and backend._int8_check_builds == {}
