# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""RDNA W8A8 packed rotate + int8 quant (``rotq_rows_packed``): the per-K tile plan, codes and scales byte for byte
equal to ``rotq_rows`` (Triton interpreter, fp16: it has no bf16 dot), and every way off it (kill switch, a tile
override, an unmeasured arch, a failed build, the probe's bit check) lands on ``rotq_rows``."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_native_w8a8_rdna as rdna

BACKEND = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv(rdna.ROTQ_FAST_ENV, raising = False)
    monkeypatch.setattr(rdna, "_ROTQ_OVERRIDDEN", False)
    monkeypatch.setattr(rdna, "_ROTQ_FAST_OFF", {})
    monkeypatch.setattr(
        rdna, "_STATE", {"devices": {}, "on": {}, "broken": None, "rotq": None, "mm": None}
    )


def test_packed_tile_for_the_family_shapes():
    # FLUX.3 klein / klein base: K 3072 (12 groups, 5 rows in 64 lanes) and 9216 (36 groups: 1 row in 64 lanes
    # before, 3 rows in 128 lanes now)
    assert rdna._rotq_fast_tile(3072, 256) == (12, 64, 5, 4)
    assert rdna._rotq_fast_tile(9216, 256) == (36, 128, 3, 8)
    # Z-Image 3840 / 10240, Qwen-Image 12288, Krea-2 6144 / 6912 / 16384, the 128-group cap
    assert rdna._rotq_fast_tile(3840, 256) == (15, 64, 4, 4)
    assert rdna._rotq_fast_tile(10240, 256) == (40, 128, 3, 8)
    assert rdna._rotq_fast_tile(12288, 256) == (48, 64, 1, 4)
    assert rdna._rotq_fast_tile(6144, 256) == (24, 128, 5, 8)
    assert rdna._rotq_fast_tile(6912, 256) == (27, 64, 2, 4)
    assert rdna._rotq_fast_tile(16384, 256) == (64, 64, 1, 4)
    assert rdna._rotq_fast_tile(256 * 128, 256) == (128, 128, 1, 8)


@pytest.mark.parametrize("ng", range(1, rdna._ROTQ_MAX_GROUPS + 1))
def test_packed_tile_holds_whole_rows(ng):
    n, lanes, rows, warps = rdna._rotq_fast_tile(ng * 256, 256)
    assert n == ng and (lanes, warps) in rdna._ROTQ_FAST_TILES
    assert rows >= 1 and rows * ng <= lanes
    # no other shipped tile holds a larger share of live lanes
    for other, _ in rdna._ROTQ_FAST_TILES:
        if other >= ng:
            assert (other // ng) * ng * lanes <= rows * ng * other


@pytest.mark.parametrize(
    "k, group", [(3072, 0), (3000, 256), (256 * 129, 256), (0, 256), (1024, 64)]
)
def test_packed_tile_only_where_rotq_rows_rotates(k, group):
    assert rdna._rotq_fast_tile(k, group) is None


_INTERP = textwrap.dedent(
    """
    import contextlib, os, sys
    os.environ["TRITON_INTERPRET"] = "1"
    sys.path.insert(0, sys.argv[1])
    import torch
    from core.inference import diffusion_native_w8a8_rdna as r
    torch.cuda.device = lambda d: contextlib.nullcontext()
    calls = {"fast": 0, "rows": 0}
    fast, rows = r._launch_rotq_fast, r._launch_rotq
    r._launch_rotq_fast = lambda *a, **k: (calls.__setitem__("fast", calls["fast"] + 1), fast(*a, **k))[1]
    r._launch_rotq = lambda *a, **k: (calls.__setitem__("rows", calls["rows"] + 1), rows(*a, **k))[1]
    gen = torch.Generator().manual_seed(0)
    n = 0
    for k, m in ((768, 70), (3072, 33), (3072, 1), (3840, 7), (4096, 5), (9216, 3), (6912, 2), (10240, 9)):
        x = torch.randn(m, k, generator = gen) * 3
        x[:, ::97] *= 1e-4
        x = x.half()
        x[min(3, m - 1)] = 0
        q, s = r._rotq_launch(x, 256)
        oq, os_ = r._rotq_launch(x, 256, fast = False)
        assert q.dtype == torch.int8 and s.dtype == torch.float32 and s.shape == (m, 1), (k, m)
        assert torch.equal(q, oq), (k, m, int((q != oq).sum()))
        assert torch.equal(s.view(torch.int32), os_.view(torch.int32)), (k, m)
        n += 1
    assert calls == {"fast": n, "rows": n}, calls  # each pair ran one kernel per path
    assert not r._ROTQ_FAST_OFF, r._ROTQ_FAST_OFF
    print("INTERP_OK")
    """
)


def test_packed_matches_rotq_rows_bytes_in_interpreter(tmp_path):
    pytest.importorskip("triton")
    script = tmp_path / "interp.py"
    script.write_text(_INTERP)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "")
    env.pop(rdna.ROTQ_FAST_ENV, None)
    proc = subprocess.run(
        [sys.executable, str(script), str(BACKEND)],
        capture_output = True,
        text = True,
        timeout = 900,
        env = env,
    )
    if (
        "INTERP_OK" not in proc.stdout
        and "interpreter" in proc.stderr.lower()
        and "not supported" in proc.stderr.lower()
    ):
        pytest.skip("Triton interpreter unavailable")
    assert "INTERP_OK" in proc.stdout, proc.stderr[-3000:]


def _fake_launchers(monkeypatch, fast_exc = None):
    seen = []

    def fast(kern, x2, h, q, s, m, tile):  # noqa: ARG001
        seen.append(("fast", tile))
        if fast_exc is not None:
            raise fast_exc

    def rows(kern, x2, h, q, s, m, ng, g, bm, bk, rows_, group, warps, stages):
        seen.append(("rows", ng))

    monkeypatch.setattr(rdna, "_launch_rotq_fast", fast)
    monkeypatch.setattr(rdna, "_launch_rotq", rows)
    monkeypatch.setattr(rdna, "_kernels", lambda: types.SimpleNamespace(triton = None))
    monkeypatch.setattr(rdna, "_rotq_warps_for", lambda device: 4)
    return seen


def test_rotq_launch_takes_the_packed_kernel(monkeypatch):
    seen = _fake_launchers(monkeypatch)
    rdna._rotq_launch(torch.zeros(4, 9216, dtype = torch.float16), 256)
    assert seen == [("fast", rdna._rotq_fast_tile(9216, 256))]


@pytest.mark.parametrize("value", ["0", "false", "off", "no"])
def test_kill_switch_runs_rotq_rows(monkeypatch, value):
    seen = _fake_launchers(monkeypatch)
    monkeypatch.setenv(rdna.ROTQ_FAST_ENV, value)
    rdna._rotq_launch(torch.zeros(4, 9216, dtype = torch.float16), 256)
    assert seen == [("rows", 36)]


def test_unrotated_quant_stays_on_rotq_rows(monkeypatch):
    seen = _fake_launchers(monkeypatch)
    rdna._rotq_launch(torch.zeros(4, 512, dtype = torch.float16), 0)
    assert seen == [("rows", 2)]


def test_failed_packed_build_falls_back_to_rotq_rows_for_good(monkeypatch):
    seen = _fake_launchers(monkeypatch, fast_exc = RuntimeError("triton: out of resources"))
    x = torch.zeros(4, 3072, dtype = torch.float16)
    rdna._rotq_launch(x, 256)
    rdna._rotq_launch(x, 256)
    assert seen == [("fast", rdna._rotq_fast_tile(3072, 256)), ("rows", 12), ("rows", 12)]
    assert "out of resources" in rdna._ROTQ_FAST_OFF[None]
    # rotq_rows still runs: the RDNA path as a whole stays on
    assert rdna._STATE["broken"] is None


def test_packed_oom_is_raised_not_swallowed(monkeypatch):
    _fake_launchers(monkeypatch, fast_exc = torch.cuda.OutOfMemoryError("HIP out of memory"))
    with pytest.raises(torch.cuda.OutOfMemoryError):
        rdna._rotq_launch(torch.zeros(4, 3072, dtype = torch.float16), 256)
    assert not rdna._ROTQ_FAST_OFF


def test_probe_turns_the_packed_kernel_off_when_its_bytes_differ(monkeypatch):
    """The per-card probe compares the packed codes with rotq_rows': a mismatch keeps rotq_rows, the card passes."""

    def rotq(x, group):
        q, s = rdna.reference_rotq(x, group)
        if group and rdna._rotq_fast_on(x.device):
            q = q.clone()
            q[0, 0] = q[0, 0] ^ 1  # one code off
        return q, s

    def launch(
        x2,
        group,
        fast = True,
    ):
        return rdna.reference_rotq(x2, group)

    ops = types.SimpleNamespace(rotq = rotq, mm = rdna.reference_mm)
    monkeypatch.setattr(rdna, "_ops", lambda: ops)
    monkeypatch.setattr(rdna, "_rotq_launch", launch)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    assert rdna._probe(torch.device("cpu")) is None
    assert "differ from rotq_rows" in rdna._ROTQ_FAST_OFF[None]


def test_probe_keeps_the_packed_kernel_when_bytes_match(monkeypatch):
    ops = types.SimpleNamespace(rotq = rdna.reference_rotq, mm = rdna.reference_mm)
    monkeypatch.setattr(rdna, "_ops", lambda: ops)
    monkeypatch.setattr(
        rdna, "_rotq_launch", lambda x2, group, fast = True: rdna.reference_rotq(x2, group)
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    assert rdna._probe(torch.device("cpu")) is None
    assert not rdna._ROTQ_FAST_OFF


def test_cached_probe_verdict_restores_the_packed_state(monkeypatch):
    store: dict = {}

    class NS:
        def get(self, card, slot):
            return store.get((card, slot))

        def put(self, card, slot, value):
            store[(card, slot)] = value

    monkeypatch.setattr(rdna, "_parity_store", lambda: NS())
    key = types.SimpleNamespace(index = 0)
    rdna._store_parity(
        key, "parity:gfx1151", None, "codes differ from rotq_rows (torch.bfloat16, K 3072)"
    )
    assert rdna._stored_parity(key, "parity:gfx1151") == (
        None,
        "codes differ from rotq_rows (torch.bfloat16, K 3072)",
    )
    rdna._store_parity(key, "parity:gfx1100", None)
    assert rdna._stored_parity(key, "parity:gfx1100") == (None, None)
    # an entry written before this field existed reads as "on"
    store[("cuda:0", "parity:old")] = {"why": None}
    assert rdna._stored_parity(key, "parity:old") == (None, None)


def test_rotq_tile_override_keeps_rotq_rows(monkeypatch):
    seen = _fake_launchers(monkeypatch)
    monkeypatch.setattr(rdna, "_ROTQ_OVERRIDDEN", True)
    rdna._rotq_launch(torch.zeros(4, 9216, dtype = torch.float16), 256)
    assert seen == [("rows", 36)]


@pytest.mark.parametrize(
    "arch, on", [("gfx1151", True), ("gfx1201", False), ("gfx1100", False), ("", False)]
)
def test_packed_kernel_runs_on_measured_archs_only(monkeypatch, arch, on):
    asked = []
    monkeypatch.setattr(rdna, "_card_arch", lambda device: asked.append(device.index) or arch)
    card = types.SimpleNamespace(type = "cuda", index = 0)
    assert rdna._rotq_fast_on(card) is on
    assert rdna._rotq_fast_on(card) is on
    # the arch is read once per card: an off card is remembered, an on card asks the cached _card_arch
    assert len(asked) == (2 if on else 1)
    assert (0 in rdna._ROTQ_FAST_OFF) is (not on)


_DYNAMIC = textwrap.dedent(
    """
    import contextlib, os, sys
    os.environ["TRITON_INTERPRET"] = "1"
    sys.path.insert(0, sys.argv[1])
    import torch
    from core.inference import diffusion_native_w8a8_rdna as r
    torch.cuda.device = lambda d: contextlib.nullcontext()
    calls = {"fast": 0}
    fast = r._launch_rotq_fast
    r._launch_rotq_fast = lambda *a, **k: (calls.__setitem__("fast", calls["fast"] + 1), fast(*a, **k))[1]
    ops = r._ops()

    def f(x, y):
        # an edit render: image tokens, then image + a variable count of reference tokens, in one graph
        q1, s1 = ops.rotq(x.reshape(-1, x.shape[-1]), 256)
        q2, s2 = ops.rotq(torch.cat([x, y], 1).reshape(-1, x.shape[-1]), 256)
        return q1.float() * s1, q2.float() * s2

    cf = torch.compile(f, dynamic = True, fullgraph = True)
    for m, n in ((33, 7), (40, 19), (5, 1)):
        x = (torch.randn(1, m, 768) * 3).half()
        y = (torch.randn(1, n, 768) * 3).half()
        got, want = cf(x, y), f(x, y)
        assert all(torch.equal(a, b) for a, b in zip(got, want)), (m, n)
    assert calls["fast"] == 12, calls
    assert r._STATE["broken"] is None and not r._ROTQ_FAST_OFF
    print("DYN_OK")
    """
)


def test_compiled_dynamic_row_counts_stay_opaque_and_exact(tmp_path):
    """Variable row counts (edit reference tokens) under torch.compile(dynamic=True): the op stays one opaque call per
    use, no size symbol reaches the launch, and compiled codes equal eager ones."""
    pytest.importorskip("triton")
    script = tmp_path / "dyn.py"
    script.write_text(_DYNAMIC)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "")
    env.pop(rdna.ROTQ_FAST_ENV, None)
    proc = subprocess.run(
        [sys.executable, str(script), str(BACKEND)],
        capture_output = True,
        text = True,
        timeout = 900,
        env = env,
    )
    if (
        "DYN_OK" not in proc.stdout
        and "interpreter" in proc.stderr.lower()
        and "not supported" in proc.stderr.lower()
    ):
        pytest.skip("Triton interpreter unavailable")
    assert "DYN_OK" in proc.stdout, proc.stderr[-3000:]


def _prepare_card(monkeypatch, store, probe):
    """prepare() on a fake gfx1151 ROCm card whose probe is ``probe``; the probe cache is ``store``."""
    from core.inference import rocm_bf16

    class NS:
        def get(self, card, slot):
            return store.get((card, slot))

        def put(self, card, slot, value):
            store[(card, slot)] = value

    monkeypatch.setattr(rdna, "_parity_store", lambda: NS())
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda torch: True)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda torch, index: "gfx1151")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(rdna, "_triton_version_ok", lambda: True)
    monkeypatch.setattr(rdna, "_kernels", lambda: types.SimpleNamespace())
    monkeypatch.setattr(rdna, "_ops", lambda: types.SimpleNamespace(rotq = None, mm = None))
    monkeypatch.setattr(rdna, "_probe", probe)
    return rdna.prepare(torch.device("cuda", 0))


@pytest.mark.parametrize(
    "why, stored",
    [
        (
            "build failed: RuntimeError: PassManager::run failed",
            False,
        ),  # a build failure: not stored, the next process re-probes
        (
            "codes differ from rotq_rows (torch.bfloat16, K 3072)",
            True,
        ),  # a bit mismatch: stored as off
        (None, True),  # packed checked and on: stored as on
    ],
)
def test_probe_cache_stores_only_a_checked_packed_verdict(monkeypatch, why, stored):
    store: dict = {}

    def probe(key):
        if why is not None:
            rdna._ROTQ_FAST_OFF[key.index] = why
        return None

    assert _prepare_card(monkeypatch, store, probe) is True
    assert bool(store) is stored
    if stored:
        assert list(store.values()) == [{"why": None, "fast_off": why}]
    # a returning process: re-probes after a build failure, else restores the stored state without probing
    rdna._ROTQ_FAST_OFF.clear()
    monkeypatch.setitem(rdna._STATE, "devices", {})
    probed = []
    assert _prepare_card(monkeypatch, store, lambda key: probed.append(key) or None) is True
    assert bool(probed) is (not stored)
    assert rdna._ROTQ_FAST_OFF.get(0) == (why if stored else None)


def test_kill_switch_probe_verdict_is_not_read_with_the_packed_kernel_on(monkeypatch):
    store: dict = {}
    monkeypatch.setenv(rdna.ROTQ_FAST_ENV, "0")
    assert _prepare_card(monkeypatch, store, lambda key: None) is True
    assert list(store) == [("cuda:0", "parity:gfx1151:rotq_rows:zero_tail")]
    monkeypatch.delenv(rdna.ROTQ_FAST_ENV)
    monkeypatch.setitem(rdna._STATE, "devices", {})
    probed = []
    assert _prepare_card(monkeypatch, store, lambda key: probed.append(key) or None) is True
    assert probed


def test_probe_does_not_blame_packed_when_rotq_rows_fails(monkeypatch):
    def launch(
        x2,
        group,
        fast = True,
    ):
        q, s = rdna.reference_rotq(x2, group)
        if not fast:
            # rotq_rows failed to build: stock maths came back, one bf16 tie a code apart from the Triton rotation
            rdna._STATE["broken"] = "rotate+quant: RuntimeError: no hsaco"
            q = q.clone()
            q[0, 0] ^= 1
        return q, s

    ops = types.SimpleNamespace(rotq = rdna.reference_rotq, mm = rdna.reference_mm)
    monkeypatch.setattr(rdna, "_ops", lambda: ops)
    monkeypatch.setattr(rdna, "_rotq_launch", launch)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    assert "no hsaco" in str(rdna._probe(torch.device("cpu")))
    assert not rdna._ROTQ_FAST_OFF


def test_unmeasured_arch_still_stores_the_card_verdict(monkeypatch):
    """A non-gfx1151 card turns the packed kernel off by arch during the probe; the probe verdict is still cached
    (as packed-on: the arch gate re-applies by itself), so a returning process does not probe again."""
    store: dict = {}

    def probe(key):
        rdna._ROTQ_FAST_OFF[key.index] = "not measured on gfx1201"
        return None

    assert _prepare_card(monkeypatch, store, probe) is True
    assert list(store.values()) == [{"why": None, "fast_off": None}]
    rdna._ROTQ_FAST_OFF.clear()
    monkeypatch.setitem(rdna._STATE, "devices", {})
    probed = []
    assert _prepare_card(monkeypatch, store, lambda key: probed.append(key) or None) is True
    assert probed == []


def test_failed_packed_launch_is_tagged_as_a_build_failure(monkeypatch):
    _fake_launchers(monkeypatch, fast_exc = RuntimeError("PassManager::run failed"))
    rdna._rotq_launch(torch.zeros(4, 3072, dtype = torch.float16), 256)
    assert rdna._ROTQ_FAST_OFF[None].startswith(rdna._FAST_BUILD_FAILED)


def test_unindexed_cuda_device_keys_the_current_card(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    rdna._rotq_fast_off(
        types.SimpleNamespace(type = "cuda", index = None), "codes differ from rotq_rows"
    )
    assert list(rdna._ROTQ_FAST_OFF) == [3]
