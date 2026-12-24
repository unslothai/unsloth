# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""RDNA W8A8 GEMM with discarded M / N lanes redirected to index 0 (UNSLOTH_NATIVE_INT8_RDNA_ZERO_TAIL): bit for bit
main's indexing for every shipped and race tile in the Triton interpreter (fp16: the interpreter has no bf16 dot),
nothing stored past the [M, N] view, and the launcher / store-key wiring."""

import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from core.inference import diffusion_native_w8a8_rdna as rdna  # noqa: E402
from core.inference import diffusion_rdna_int8_tile_race as race  # noqa: E402

_INTERP = textwrap.dedent(
    """
    import os, sys
    os.environ["TRITON_INTERPRET"] = "1"
    sys.path.insert(0, sys.argv[1])
    import torch
    from core.inference import diffusion_native_w8a8_rdna as r
    from core.inference import diffusion_rdna_int8_tile_race as race
    kern = r._kernels()
    triton = kern.triton

    def launch(cfg, zt, xq, xs, wq, ws, bias, out, m, n, k):
        bm, bn, bk, gm, warps, stages = cfg
        kern.w8a8_mm[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](
            xq, wq, xs, ws, bias if bias is not None else ws, out, m, n, k,
            HAS_BIAS = bias is not None, EVEN_K = k % bk == 0, ZERO_TAIL = zt, BLOCK_M = bm, BLOCK_N = bn,
            BLOCK_K = bk, GROUP_M = gm, num_warps = warps, num_stages = stages)

    tiles = list(dict.fromkeys(
        list(race.RACE_TILES) + [r._CFG[k] for k in ("mm_small", "mm_large", "mm_large_short_k")]
        + [t for c in r._ARCH_CFG.values() for t in c.values()]))
    torch.manual_seed(0)
    # partial last M and N blocks for every tile; K 320: a partial 128-deep step (not EVEN_K); K 384 even
    for m, n, k in ((130, 200, 320), (65, 72, 384), (1, 48, 128)):
        xq = torch.randint(-127, 128, (m, k), dtype = torch.int8)
        xs = torch.rand(m, 1) * 1e-2 + 1e-4
        wq = torch.randint(-127, 128, (n, k), dtype = torch.int8)
        ws = torch.rand(n) * 1e-2 + 1e-4
        for bias in (torch.randn(n).half(), None):
            ref = r.reference_mm(xq, xs, wq, ws, bias, torch.float16)
            for t in tiles:
                main = torch.full((m + 2, n), float("nan"), dtype = torch.float16)
                head = torch.full((m + 2, n), float("nan"), dtype = torch.float16)
                try:
                    launch(t, False, xq, xs, wq, ws, bias, main, m, n, k)
                except Exception as exc:
                    print("TILE_UNSUPPORTED", t, type(exc).__name__, str(exc)[:120])
                    continue
                launch(t, True, xq, xs, wq, ws, bias, head, m, n, k)
                assert torch.equal(main[:m], head[:m]), (t, m, n, k, bias is None)
                assert torch.isnan(head[m:]).all(), ("stored past M", t, m, n, k)
                assert torch.equal(head[:m], ref), ("reference", t, m, n, k, bias is None)
                print("TILE_OK", t, m, n, k)
    print("INTERP_DONE")
    """
)


def test_zero_tail_matches_main_indexing_in_interpreter(tmp_path):
    pytest.importorskip("triton")
    script = tmp_path / "interp.py"
    script.write_text(_INTERP)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "")
    proc = subprocess.run(
        [sys.executable, str(script), str(BACKEND)],
        capture_output = True,
        text = True,
        timeout = 1800,
        env = env,
    )
    if (
        "INTERP_DONE" not in proc.stdout
        and "interpreter" in proc.stderr.lower()
        and "not supported" in proc.stderr.lower()
    ):
        pytest.skip(reason = "this Triton build has no interpreter (TRITON_INTERPRET=1)")
    assert "INTERP_DONE" in proc.stdout, proc.stderr[-3000:]
    assert "TILE_OK" in proc.stdout, proc.stdout[-3000:]


def _capture_launch(monkeypatch, zero_tail):
    got = []

    class _Grid:
        def __getitem__(self, grid):
            return lambda *args, **kw: got.append(kw)

    kern = types.SimpleNamespace(
        w8a8_mm = _Grid(), triton = types.SimpleNamespace(cdiv = lambda a, b: -(-a // b))
    )
    monkeypatch.setattr(rdna, "_kernels", lambda: kern)
    monkeypatch.setattr(rdna, "_ZERO_TAIL", zero_tail)
    import contextlib

    import torch

    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    return got


@pytest.mark.parametrize("zero_tail", [False, True])
def test_launcher_routes_zero_tail_per_tile(monkeypatch, zero_tail):
    torch = pytest.importorskip("torch")
    got = _capture_launch(monkeypatch, zero_tail)
    x = torch.zeros(1)
    tiles = list(race.RACE_TILES) + [
        rdna._CFG[k] for k in ("mm_small", "mm_large", "mm_large_short_k")
    ]
    tiles += [t for c in rdna._ARCH_CFG.values() for t in c.values()]
    for t in tiles:
        rdna._launch_tile(t, x, x, x, x, None, x, 4096, 3072, 3072)
    want = [zero_tail and t == (64, 128, 128, 8, 4, 2) for t in tiles]
    assert [kw["ZERO_TAIL"] for kw in got] == want
    # gfx1151's short-K default is the only redirected tile; the race alternatives keep main's indexing
    assert rdna._CFG["mm_large_short_k"] in rdna._ZERO_TAIL_TILES
    assert not set(race.RACE_TILES) & rdna._ZERO_TAIL_TILES


@pytest.mark.parametrize(
    "raw, on", [(None, True), ("", True), ("1", True), ("0", False), (" 0 ", False)]
)
def test_zero_tail_env(raw, on, tmp_path):
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); from core.inference import diffusion_native_w8a8_rdna as r; "
        "print(r._ZERO_TAIL)"
    )
    env = {k: v for k, v in os.environ.items() if k != rdna.ZERO_TAIL_ENV}
    env["CUDA_VISIBLE_DEVICES"] = ""
    if raw is not None:
        env[rdna.ZERO_TAIL_ENV] = raw
    out = subprocess.run(
        [sys.executable, "-c", code, str(BACKEND)], capture_output = True, text = True, env = env
    )
    assert out.stdout.strip().splitlines()[-1] == str(on), out.stderr[-2000:]


def test_zero_tail_has_its_own_store_key(monkeypatch):
    key = (0, 3072, 3072, 4096, "torch.bfloat16", False)
    today = (64, 128, 128, 8, 4, 2)
    monkeypatch.setattr(rdna, "_ZERO_TAIL", False)
    off = race._skey(key, today)
    monkeypatch.setattr(rdna, "_ZERO_TAIL", True)
    on = race._skey(key, today)
    assert on == off + "|zero_tail"
    # a today's tile that keeps main's indexing keeps main's key
    assert race._skey(key, (128, 128, 128, 8, 8, 2)).endswith("today128x128x128x8x8x2")


def test_preraced_today_holds_with_zero_tail(monkeypatch):
    monkeypatch.setattr(race, "race_mode", lambda: "auto")
    monkeypatch.setattr(race, "_card_arch", lambda index: "gfx1151")
    monkeypatch.setattr(rdna, "_ZERO_TAIL", True)
    key = (0, 3072, 3072, 4096, "torch.bfloat16", False)
    skey = race._skey(key, (64, 128, 128, 8, 4, 2))
    assert skey.endswith("|zero_tail") and race._preraced_today(0, skey)


@pytest.mark.parametrize(
    "arch, zero_tail, slot",
    [
        ("gfx1151", True, "parity:gfx1151:zero_tail"),
        ("gfx1151", False, "parity:gfx1151"),
        # gfx1201's short-K tile is 128x128: its stored verdict is still for the kernel it runs
        ("gfx1201", True, "parity:gfx1201"),
    ],
)
def test_parity_slot_marks_only_arches_running_the_tile(monkeypatch, arch, zero_tail, slot):
    torch = pytest.importorskip("torch")
    from core.inference import rocm_bf16

    store = {}

    class NS:
        def get(self, card, slot):
            return store.get((card, slot))

        def put(self, card, slot, value):
            store[(card, slot)] = value

    monkeypatch.setattr(rdna, "_parity_store", lambda: NS())
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda torch: True)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda torch, index: arch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(rdna, "_triton_version_ok", lambda: True)
    monkeypatch.setattr(rdna, "_kernels", lambda: types.SimpleNamespace())
    monkeypatch.setattr(rdna, "_ops", lambda: types.SimpleNamespace(rotq = None, mm = None))
    monkeypatch.setattr(rdna, "_probe", lambda key: None)
    monkeypatch.setattr(rdna, "_ZERO_TAIL", zero_tail)
    monkeypatch.setattr(rdna, "_ROTQ_OVERRIDDEN", False)
    monkeypatch.delenv(rdna.ROTQ_FAST_ENV, raising = False)
    monkeypatch.setitem(rdna._STATE, "devices", {})
    assert rdna.prepare(torch.device("cuda", 0)) is True
    assert list(store) == [("cuda:0", slot)]


def test_this_suite_imports_its_own_tree():
    for module in (rdna, race):
        assert Path(module.__file__).resolve().is_relative_to(BACKEND)
