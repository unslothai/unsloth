# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""RDNA W8A8 parity probe: its Triton builds run on a thread pool first (the same builds the probe launches, so its
launches hit Triton's cache), and a ROCm RDNA W8A8 build quantised at load starts the probe with the load. CPU only:
recording kernels stand in for Triton and compute the eager reference."""

from __future__ import annotations

import contextlib
import threading
import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_native_w8a8_rdna as rdna
from core.inference import diffusion_rdna_int8_tile_race as race


def _sig(name, args, kwargs, m_index):
    """What Triton keys a build on, as far as these kernels go: tensor dtypes, int arguments by their
    specialisation (1, a multiple of 16, other; M is never specialised), constexprs and launch options."""
    parts = []
    for i, a in enumerate(args):
        if isinstance(a, torch.Tensor):
            parts.append(str(a.dtype))
        elif i == m_index:
            parts.append("M")
        else:
            parts.append("one" if a == 1 else "div16" if a % 16 == 0 else "int")
    return (name, tuple(parts), tuple(sorted(kwargs.items())))


class _Kernel:
    def __init__(self, name, m_index, run, log):
        self.name, self.m_index, self.run, self.log = name, m_index, run, log

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.log.append(("launch", _sig(self.name, args, kwargs, self.m_index)))
            self.run(*args, **kwargs)

        return launch

    def warmup(self, *args, grid, **kwargs):
        self.log.append(("build", _sig(self.name, args, kwargs, self.m_index)))


def _rotq_ref(x2, h, q, s, *rest, **kw):
    group = kw["G"] if kw.get("ROT", True) else 0
    rq, rs = rdna.reference_rotq(x2, group)
    q.copy_(rq)
    s.copy_(rs)


def _mm_ref(xq, wq, xs, ws, b, out, m, n, k, **kw):
    out.copy_(rdna.reference_mm(xq, xs, wq, ws, b if kw["HAS_BIAS"] else None, out.dtype))


@pytest.fixture
def fake_card(monkeypatch):
    """CPU tensors through the real launch helpers; the kernels record each launch / build and compute the
    reference."""
    log: list = []
    kern = types.SimpleNamespace(
        triton = types.SimpleNamespace(
            cdiv = lambda a, b: -(-a // b),
            next_power_of_2 = lambda v: 1 << max(0, int(v) - 1).bit_length(),
        ),
        rotq_rows = _Kernel("rotq_rows", 4, _rotq_ref, log),
        rotq_rows_packed = _Kernel("rotq_rows_packed", 4, _rotq_ref, log),
        w8a8_mm = _Kernel("w8a8_mm", 6, _mm_ref, log),
    )
    monkeypatch.setattr(rdna, "_kernels", lambda: kern)
    monkeypatch.setattr(rdna, "_card_arch", lambda device: "gfx1151")
    monkeypatch.setattr(rdna, "_rotq_warps_for", lambda device: 8)
    monkeypatch.setattr(rdna, "_ROTQ_FAST_OFF", {})
    monkeypatch.delenv(rdna.ROTQ_FAST_ENV, raising = False)
    monkeypatch.delenv(rdna.PARALLEL_BUILD_ENV, raising = False)
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d = None: None)
    monkeypatch.setattr(
        rdna,
        "_ops",
        lambda: types.SimpleNamespace(
            rotq = lambda x, g: rdna._rotq_launch(x.reshape(-1, x.shape[-1]), g),
            mm = lambda xq, xs, wq, ws, bias, dt: rdna._mm_launch(xq, xs, wq, ws, bias, dt),
        ),
    )
    monkeypatch.setattr(
        rdna, "_STATE", {"devices": {}, "on": {}, "broken": None, "rotq": None, "mm": None}
    )
    return log


def test_build_threads_follow_the_cpus_and_the_switch(monkeypatch):
    monkeypatch.delenv(rdna.PARALLEL_BUILD_ENV, raising = False)
    monkeypatch.setattr(rdna.os, "cpu_count", lambda: 32)
    assert rdna.parallel_build_workers() == 8
    monkeypatch.setattr(rdna.os, "cpu_count", lambda: 6)
    assert rdna.parallel_build_workers() == 3
    monkeypatch.setattr(rdna.os, "cpu_count", lambda: 2)
    assert rdna.parallel_build_workers() == 0  # one thread: the probe builds as before
    for off in ("0", "off", "false"):
        monkeypatch.setenv(rdna.PARALLEL_BUILD_ENV, off)
        assert rdna.parallel_build_workers() == 0
    monkeypatch.setenv(rdna.PARALLEL_BUILD_ENV, "12")
    assert rdna.parallel_build_workers() == 12
    monkeypatch.setenv(rdna.PARALLEL_BUILD_ENV, "junk")
    monkeypatch.setattr(rdna.os, "cpu_count", lambda: 32)
    assert rdna.parallel_build_workers() == 8


def test_the_pool_builds_exactly_what_the_probe_launches(fake_card, monkeypatch):
    monkeypatch.setenv(rdna.PARALLEL_BUILD_ENV, "4")
    cpu = torch.device("cpu")
    stats = rdna._build_probe_kernels(cpu)
    built = [sig for kind, sig in fake_card if kind == "build"]
    assert not [sig for kind, sig in fake_card if kind == "launch"]  # the pool never launches
    assert stats["built"] == stats["jobs"] == len(built) == len(set(built))
    fake_card.clear()
    with race.suspended():
        assert rdna._probe(cpu) is None  # the stand-in kernels are the reference
    launched = {sig for kind, sig in fake_card if kind == "launch"}
    assert set(built) == launched
    names = {sig[0] for sig in launched}
    assert names == {"rotq_rows", "rotq_rows_packed", "w8a8_mm"}
    # bf16 and fp16, all three GEMM tiles, with and without a bias
    mm = [sig for sig in launched if sig[0] == "w8a8_mm"]
    assert len(mm) == 2 * 3 * 2


def test_the_pool_builds_the_slow_gemm_tiles_first(fake_card):
    jobs = rdna._probe_build_jobs(torch.device("cpu"))
    kinds = [j[0] for j in jobs]
    assert kinds[: kinds.count("mm")] == ["mm"] * kinds.count("mm")
    large = [j for j in jobs if j[0] == "mm" and j[4] >= 1024 and j[3] > rdna._SHORT_K]
    assert jobs[: len(large)] == large


def test_without_the_packed_kernel_the_pool_skips_it(fake_card, monkeypatch):
    monkeypatch.setenv(rdna.ROTQ_FAST_ENV, "0")
    jobs = rdna._probe_build_jobs(torch.device("cpu"))
    assert jobs and not [j for j in jobs if j[0] == "rotq_fast"]


def test_a_failed_build_leaves_the_judging_to_the_probe(fake_card, monkeypatch):
    kern = rdna._kernels()

    def broken(*args, grid, **kwargs):
        raise RuntimeError("no hsaco")

    monkeypatch.setattr(kern.rotq_rows_packed, "warmup", broken)
    monkeypatch.setenv(rdna.PARALLEL_BUILD_ENV, "4")
    stats = rdna._build_probe_kernels(torch.device("cpu"))
    assert 0 < stats["built"] < stats["jobs"]
    # nothing a probe failure would set
    assert rdna._STATE["broken"] is None and rdna._ROTQ_FAST_OFF == {}
    assert not getattr(rdna._WARM, "on", False)


def test_the_pool_is_off_with_the_switch(fake_card, monkeypatch):
    monkeypatch.setenv(rdna.PARALLEL_BUILD_ENV, "0")
    assert rdna._build_probe_kernels(torch.device("cpu")) is None
    assert fake_card == []


def test_a_stop_during_the_builds_decides_nothing(fake_card, monkeypatch):
    stop = threading.Event()
    kern = rdna._kernels()
    monkeypatch.setattr(kern.w8a8_mm, "warmup", lambda *a, grid, **k: stop.set())
    monkeypatch.setenv(rdna.PARALLEL_BUILD_ENV, "2")
    stats = rdna._build_probe_kernels(torch.device("cpu"), stop)
    assert 0 < stats["built"] <= 2 < stats["jobs"]
    order = []
    _ready(monkeypatch, order)
    assert rdna.prepare(stop = stop) is False
    assert [kind for kind, _ in order] == ["build"] and rdna.state() == {}
    assert rdna.prepare() is True and order[-1][0] == "probe"


def test_the_card_libraries_load_before_the_pool_starts(fake_card, monkeypatch):
    order, build_one = [], rdna._build_one

    def build(job, device):
        order.append("build")
        build_one(job, device)

    monkeypatch.setattr(rdna, "load_card_libraries", lambda: order.append("library"))
    monkeypatch.setattr(rdna, "_build_one", build)
    monkeypatch.setenv(rdna.PARALLEL_BUILD_ENV, "4")
    assert rdna._build_probe_kernels(torch.device("cpu"))["built"]
    assert order.count("library") == 1 and order[0] == "library"


def test_builds_run_on_the_pool_threads(fake_card, monkeypatch):
    names = set()
    kern = rdna._kernels()
    orig = kern.w8a8_mm.warmup

    def record(*args, grid, **kwargs):
        names.add(threading.current_thread().name)
        return orig(*args, grid = grid, **kwargs)

    monkeypatch.setattr(kern.w8a8_mm, "warmup", record)
    monkeypatch.setenv(rdna.PARALLEL_BUILD_ENV, "4")
    rdna._build_probe_kernels(torch.device("cpu"))
    assert names and all(n.startswith("unsloth-rdna-build") for n in names)


def _ready(
    monkeypatch,
    order,
    stored = None,
):
    import core.inference.rocm_bf16 as rb

    monkeypatch.setattr(
        rdna, "_STATE", {"devices": {}, "on": {}, "broken": None, "rotq": None, "mm": None}
    )
    monkeypatch.setattr(rdna, "rdna_triton_disabled", lambda: False)
    monkeypatch.setattr(rb, "is_rocm_torch", lambda t: True)
    monkeypatch.setattr(rb, "_device_gfx_arch", lambda t, i: "gfx1151")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(rdna, "_key", lambda device: torch.device("cuda", 0))
    monkeypatch.setattr(rdna, "_triton_version_ok", lambda: True)
    monkeypatch.setattr(rdna, "_kernels", lambda: object())
    monkeypatch.setattr(rdna, "_ops", lambda: types.SimpleNamespace(rotq = object(), mm = object()))
    monkeypatch.setattr(rdna, "_stored_parity", lambda key, slot: stored)
    monkeypatch.setattr(rdna, "_store_parity", lambda *a, **k: None)
    monkeypatch.setattr(
        rdna,
        "_build_probe_kernels",
        lambda key, stop = None: order.append(("build", str(key)))
        or {"built": 3, "jobs": 3, "threads": 2, "s": 0.5},
    )
    monkeypatch.setattr(rdna, "_probe", lambda key: order.append(("probe", str(key))))


def test_prepare_builds_on_the_pool_before_the_probe(monkeypatch):
    import sys

    order: list = []
    lines: list = []
    _ready(monkeypatch, order)
    fake = types.SimpleNamespace(
        info = lambda msg, *a: lines.append(msg % a), warning = lambda msg, *a: lines.append(msg % a)
    )
    monkeypatch.setitem(sys.modules, "loggers", types.SimpleNamespace(get_logger = lambda name: fake))
    assert rdna.prepare() is True
    assert order == [("build", "cuda:0"), ("probe", "cuda:0")]
    text = "\n".join(lines)
    assert "parity probe on cuda:0 took" in text
    assert "3 of 3 kernels built on 2 threads" in text


def test_a_stored_verdict_builds_nothing(monkeypatch):
    order: list = []
    _ready(monkeypatch, order, stored = (None, None))
    assert rdna.prepare() is True
    assert order == []


# -- the early start for a W8A8 build quantised at load (Krea-2: no hosted file) ------------------------------------


@pytest.fixture
def rocm_gfx1151(monkeypatch):
    import core.inference.diffusion as D
    import core.inference.rocm_bf16 as rb

    monkeypatch.setattr(rb, "is_rocm_torch", lambda t: True)
    monkeypatch.setattr(D, "dense_transformer_supported", lambda target: False)
    rows = {"auto": {"krea-2"}, "explicit": {"krea-2", "flux.3-klein"}}
    monkeypatch.setattr(
        D,
        "rdna_auto_w8a8_reason",
        lambda target, name: "measured" if name in rows["auto"] else None,
    )
    monkeypatch.setattr(
        D,
        "rdna_explicit_w8a8_reason",
        lambda target, name: "measured" if name in rows["explicit"] else None,
    )
    return D, rows


def _fam(name):
    return types.SimpleNamespace(name = name)


_CARD = types.SimpleNamespace(device = "cuda", ordinal = 0)


def test_a_w8a8_quantise_at_load_starts_the_probe_with_the_load(rocm_gfx1151):
    D, rows = rocm_gfx1151
    planned = lambda name, **kw: D._rdna_w8a8_quantise_planned(_fam(name), kw, lambda: _CARD)
    assert planned("krea-2", transformer_quant = "int8")
    assert planned("krea-2", transformer_quant = None)  # AUTO with an rdna_auto_w8a8 row
    assert planned("krea-2", transformer_quant = "auto", speed_mode = "default")
    assert planned("flux.3-klein", transformer_quant = "int8")
    assert not planned("flux.3-klein", transformer_quant = None)  # no AUTO row
    assert not planned("z-image", transformer_quant = "int8")  # no explicit W8A8 row
    assert not planned("krea-2", transformer_quant = "fp8")
    assert not planned("krea-2", transformer_quant = "off")
    assert not planned("krea-2", transformer_quant = "int8", memory_mode = "low_vram")
    assert not planned("krea-2", transformer_quant = "int8", cpu_offload = True)
    assert not planned("krea-2", transformer_quant = "int8", speed_mode = "off")
    assert not planned("krea-2", transformer_quant = "int8", loras = [{"path": "x", "scale": 1.0}])
    assert not D._rdna_w8a8_quantise_planned(None, {"transformer_quant": "int8"}, lambda: _CARD)


def test_the_early_start_stays_off_cuda_and_off_rocm(rocm_gfx1151, monkeypatch):
    D, _ = rocm_gfx1151
    import core.inference.rocm_bf16 as rb

    kw = {"transformer_quant": "int8"}
    mps = types.SimpleNamespace(device = "mps", ordinal = None)
    assert not D._rdna_w8a8_quantise_planned(_fam("krea-2"), kw, lambda: mps)
    monkeypatch.setattr(D, "dense_transformer_supported", lambda target: True)
    assert not D._rdna_w8a8_quantise_planned(_fam("krea-2"), kw, lambda: _CARD)
    monkeypatch.setattr(D, "dense_transformer_supported", lambda target: False)
    monkeypatch.setattr(rb, "is_rocm_torch", lambda t: False)
    assert not D._rdna_w8a8_quantise_planned(_fam("krea-2"), kw, lambda: _CARD)

    def boom():
        raise RuntimeError("no card")

    monkeypatch.setattr(rb, "is_rocm_torch", lambda t: True)
    assert not D._rdna_w8a8_quantise_planned(_fam("krea-2"), kw, boom)


def test_the_load_start_kicks_the_probe_for_a_w8a8_quantise_at_load():
    import ast
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "core" / "inference" / "diffusion.py").read_text(
        encoding = "utf-8"
    )
    tree = ast.parse(src)
    hits = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.If)
        and "_pipeline_prequant_planned" in ast.unparse(n.test)
        and "_rdna_w8a8_quantise_planned" in ast.unparse(n.test)
        and any(
            isinstance(c, ast.Call) and ast.unparse(c.func) == "_kick_early_probe_prewarm"
            for c in ast.walk(n)
        )
    ]
    assert len(hits) == 1
