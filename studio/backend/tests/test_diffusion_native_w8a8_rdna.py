# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""RDNA W8A8 Triton kernels: gating on CPU / CUDA hosts, tile planning, and the kernels' maths in the Triton
interpreter (fp16: the interpreter has no bf16 dot)."""

from __future__ import annotations

import os
import types
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_native_quant as nq
import core.inference.diffusion_native_w8a8_rdna as rdna

BACKEND = Path(__file__).resolve().parents[1]


def test_tile_plan_whole_rows_per_program(shipped_rotq):
    assert rdna._rotq_tile(3072, 256) == (256, 12, 64, 5)
    assert rdna._rotq_tile(12288, 256) == (256, 48, 64, 1)
    assert rdna._rotq_tile(256 * 100, 256) == (256, 100, 128, 1)
    assert rdna._rotq_tile(512, 0) == (256, 2, 64, 32)
    assert rdna._rotq_tile(256 * 129, 256) is None
    assert rdna._rotq_tile(3000, 256) is None


def test_shape_supported_needs_aligned_features():
    assert rdna.shape_supported(3072, 3072, 256)
    assert not rdna.shape_supported(3072, 3000, 256)
    assert not rdna.shape_supported(3000, 3072, 0)


@pytest.mark.parametrize("group", [8, 16, 32, 64, 128, 512])
def test_rotation_groups_the_probe_does_not_check_keep_the_stock_path(group):
    # Group 16 with BLOCK_K 32 ran the rotation loop zero times and quantised every activation to zero.
    assert rdna._rotq_tile(3072, group) is None
    assert not rdna.shape_supported(3072, 512, group)


def test_prepare_off_rocm_and_kill_switch(monkeypatch):
    monkeypatch.setattr(
        rdna, "_STATE", {"devices": {}, "on": {}, "broken": None, "rotq": None, "mm": None}
    )
    if not getattr(torch.version, "hip", None):
        assert rdna.prepare() is False
        assert rdna._STATE["devices"] == {}
    monkeypatch.setenv(rdna.RDNA_TRITON_ENV, "0")
    assert rdna.prepare() is False
    assert rdna.enabled_for(0) is False


def test_cpu_layer_keeps_stock_path():
    lin = torch.nn.Linear(512, 256, dtype = torch.float32)
    layer = nq.native_linear_class()(lin, nq.NATIVE_INT8, act_int8 = True, rot_group = 256)
    # ``_rdna`` follows the card's probe (a CPU-built layer may move to the GPU); a CPU input never engages it.
    x = torch.randn(4, 512)
    assert layer._rdna_on(x) is False
    assert layer(x).shape == (4, 256)


def test_enabled_for_reads_only_prepared_cards(monkeypatch):
    monkeypatch.setattr(
        rdna, "_STATE", {"devices": {}, "on": {1: True}, "broken": None, "rotq": None, "mm": None}
    )
    assert rdna.enabled_for(1) is True
    assert rdna.enabled_for(0) is False


_INTERP = textwrap.dedent(
    """
    import contextlib, os, sys
    os.environ["TRITON_INTERPRET"] = "1"
    sys.path.insert(0, sys.argv[1])
    import torch
    from core.inference import diffusion_native_w8a8_rdna as r
    torch.cuda.device = lambda d: contextlib.nullcontext()
    torch.manual_seed(0)
    for group, k, m in ((256, 768, 70), (256, 3072, 33), (0, 512, 40)):
        x = (torch.randn(m, k) * 3).half()
        x[3] = 0
        q, s = r._rotq_launch(x, group)
        rq, rs = r.reference_rotq(x, group)
        assert torch.equal(q, rq), (group, k, m)
        assert torch.equal(s, rs), (group, k, m)
        wq = torch.randint(-127, 128, (48, k), dtype = torch.int8)
        ws = torch.rand(48) * 1e-2 + 1e-4
        for bias in (torch.randn(48).half(), None):
            out = r._mm_launch(rq, rs, wq, ws, bias, torch.float16)
            ref = r.reference_mm(rq, rs, wq, ws, bias, torch.float16)
            assert torch.equal(out, ref), (group, k, m, bias is None)
    print("INTERP_OK")
    """
)


def test_kernels_match_reference_in_interpreter(tmp_path):
    pytest.importorskip("triton")
    script = tmp_path / "interp.py"
    script.write_text(_INTERP)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "")
    proc = subprocess.run(
        [sys.executable, str(script), str(BACKEND)],
        capture_output = True,
        text = True,
        timeout = 600,
        env = env,
    )
    if (
        "INTERP_OK" not in proc.stdout
        and "interpreter" in proc.stderr.lower()
        and "not supported" in proc.stderr.lower()
    ):
        pytest.skip("Triton interpreter unavailable")
    assert "INTERP_OK" in proc.stdout, proc.stderr[-3000:]


def test_failed_launch_falls_back_to_stock_maths(monkeypatch):
    monkeypatch.setattr(
        rdna, "_STATE", {"devices": {}, "on": {}, "broken": None, "rotq": None, "mm": None}
    )
    monkeypatch.setattr(rdna, "_ROTQ_FAST_OFF", {})
    monkeypatch.setattr(rdna, "_kernels", lambda: types.SimpleNamespace(triton = None))

    def boom(*a, **k):
        raise RuntimeError("PassManager::run failed")

    monkeypatch.setattr(rdna, "_launch_rotq", boom)
    monkeypatch.setattr(rdna, "_launch_mm", boom)
    x = torch.randn(40, 512, dtype = torch.float32)
    q, s = rdna._rotq_launch(x, 256)
    rq, rs = rdna.reference_rotq(x, 256)
    assert torch.equal(q, rq) and torch.equal(s, rs)
    assert "rotate+quant" in rdna._STATE["broken"]
    wq = torch.randint(-127, 128, (32, 512), dtype = torch.int8)
    ws = torch.rand(32) * 1e-2
    b = torch.randn(32)
    out = rdna._mm_launch(rq, rs, wq, ws, b, torch.float32)
    torch.testing.assert_close(
        out, rdna.reference_mm(rq, rs, wq, ws, b, torch.float32), rtol = 1e-5, atol = 1e-4
    )
    assert set(rdna._STATE) == {"devices", "on", "broken", "rotq", "mm"}


def test_reduction_tile_meets_the_wmma_minimum():
    assert rdna._MIN_ROWS_P2 >= 16


def test_tile_overrides_parse_or_ignore():
    assert rdna._tile_overrides('{"rotq": [32, 64, 8, 1]}') == {"rotq": (32, 64, 8, 1)}
    assert rdna._tile_overrides('{"mm_large": [128, 256, 64, 8, 8, 2]}') == {
        "mm_large": (128, 256, 64, 8, 8, 2)
    }
    assert rdna._tile_overrides('{"rotq": [32, 64]}') == {}
    assert rdna._tile_overrides("not json") == {}
    assert rdna._tile_overrides(None) == {}


def test_gemm_tile_follows_rows_and_k():
    assert rdna._mm_cfg(512, 3072) == rdna._CFG["mm_small"]
    assert rdna._mm_cfg(4096, 3072) == rdna._CFG["mm_large_short_k"]
    assert rdna._mm_cfg(4096, 12288) == rdna._CFG["mm_large"]
    assert rdna._tile_overrides('{"mm_large_short_k": [64, 64, 128, 8, 4, 2]}') == {
        "mm_large_short_k": (64, 64, 128, 8, 4, 2)
    }


def _fresh_state(monkeypatch, on = None):
    monkeypatch.setattr(
        rdna,
        "_STATE",
        {"devices": {}, "on": dict(on or {}), "broken": None, "rotq": None, "mm": None},
    )


def _fake_linear(in_features, out_features, device):
    """An nn.Linear whose weights are fake tensors on ``device``, built inside an active FakeTensorMode.

    ``nn.Linear(..., device="cuda:N")`` initialises its weights, and on a CPU-only torch build the fake
    ``uniform_`` reaches CUDA's generator and raises "PyTorch is not linked with support for cuda devices";
    moving a fake CUDA tensor that requires grad aborts the process there. Inference weights carry no grad,
    so these are plain uninitialised fakes and the test runs on any build."""
    lin = torch.nn.Linear(in_features, out_features, device = "meta")
    lin.weight = torch.nn.Parameter(
        torch.empty(out_features, in_features, device = device), requires_grad = False
    )
    lin.bias = torch.nn.Parameter(torch.empty(out_features, device = device), requires_grad = False)
    return lin


def test_layer_probes_the_card_its_weight_is_on(monkeypatch):
    # A layer quantised on cuda:1 must probe cuda:1, not whichever card is current.
    from torch._subclasses.fake_tensor import FakeTensorMode

    _fresh_state(monkeypatch)
    seen = []
    monkeypatch.setattr(rdna, "prepare", lambda device = None: seen.append(device) or False)
    with FakeTensorMode(allow_non_fake_inputs = True):
        lin = _fake_linear(512, 256, "cuda:1")
        nq.native_linear_class()(lin, nq.NATIVE_INT8, act_int8 = True, rot_group = 256)
    assert seen == [torch.device("cuda", 1)]


def _operand(index):
    return types.SimpleNamespace(
        is_cuda = True,
        dtype = torch.bfloat16,
        requires_grad = False,
        device = torch.device("cuda", index),
        numel = lambda: 4096 * 512,
    )


@pytest.mark.parametrize("rocm", [True, False])
def test_layer_built_off_its_card_follows_the_operand_card(monkeypatch, rocm):
    # Built while an unsupported card (or the CPU) is current: an operand on a ready RDNA card still takes the kernels.
    import core.inference.rocm_bf16 as rocm_bf16

    _fresh_state(monkeypatch, on = {1: True} if rocm else {})
    monkeypatch.setattr(rdna, "prepare", lambda device = None: False)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda t: rocm)
    lin = torch.nn.Linear(512, 256, dtype = torch.float32)
    layer = nq.native_linear_class()(lin, nq.NATIVE_INT8, act_int8 = True, rot_group = 256)
    assert layer._rdna is False
    assert layer._rdna_on(_operand(1)) is rocm
    assert layer._rdna_on(_operand(0)) is False


def test_kill_switch_keeps_a_layer_off_the_rdna_kernels_after_a_card_passed(monkeypatch):
    # A card that passed its probe earlier in the process must not pull a new layer onto RDNA once disabled.
    import core.inference.rocm_bf16 as rocm_bf16

    _fresh_state(monkeypatch, on = {1: True})
    monkeypatch.setenv(rdna.RDNA_TRITON_ENV, "0")
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda t: True)
    lin = torch.nn.Linear(512, 256, dtype = torch.float32)
    layer = nq.native_linear_class()(lin, nq.NATIVE_INT8, act_int8 = True, rot_group = 256)
    assert layer._rdna is False and layer._rdna_rocm is False
    assert layer._rdna_on(_operand(1)) is False


@pytest.fixture
def shipped_rotq(monkeypatch):
    monkeypatch.delenv(rdna.RDNA_TILES_ENV, raising = False)
    monkeypatch.setattr(rdna, "_ROTQ_OVERRIDDEN", False)
    monkeypatch.setitem(rdna._CFG, "rotq", rdna._ROTQ_DEFAULT)
    monkeypatch.setattr(rdna, "_ROTQ_WARPS_BY_CARD", {})


@pytest.mark.parametrize(
    "version, warps",
    [
        ("3.8.0.post29", 8),
        ("3.8.0", 8),
        ("3.8.1", 8),
        ("3.9.0.post30", 4),
        ("3.9.1", 4),
        ("4.0.0", 4),
        ("3.6.0", 4),
        ("3.7.1", 4),
        ("3.2.0", 4),
        ("", 4),
    ],
)
def test_rotq_warps_follow_the_measured_triton_release(shipped_rotq, version, warps):
    assert rdna._rotq_warps(version, "gfx1151") == warps


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1101", "gfx1150", "gfx1201", "", None])
def test_rotq_warps_stay_at_the_tile_default_on_unmeasured_archs(shipped_rotq, arch):
    assert rdna._rotq_warps("3.8.0", arch) == 4


def test_rotq_warps_keep_an_explicit_tile_override(shipped_rotq, monkeypatch):
    monkeypatch.setattr(rdna, "_ROTQ_OVERRIDDEN", True)
    monkeypatch.setitem(rdna._CFG, "rotq", (64, 32, 2, 1))
    assert rdna._rotq_warps("3.8.0", "gfx1151") == 2
    assert rdna._rotq_warps("3.6.0", "gfx1151") == 2


def test_rotq_warps_read_the_installed_triton(shipped_rotq):
    triton = pytest.importorskip("triton")
    assert rdna._triton_version() == str(triton.__version__)
    assert rdna._rotq_warps(arch = "gfx1151") == rdna._rotq_warps(triton.__version__, "gfx1151")


def test_rotq_warps_are_read_once_per_card(shipped_rotq, monkeypatch):
    from core.inference import rocm_bf16

    asked = []

    def arch(_torch, index):
        asked.append(index)
        return {0: "gfx1151", 1: "gfx1100"}[index]

    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", arch)
    monkeypatch.setattr(rdna, "_triton_version", lambda: "3.8.0")
    card0, card1 = types.SimpleNamespace(index = 0), types.SimpleNamespace(index = 1)
    assert [rdna._rotq_warps_for(d) for d in (card0, card1, card0, card1)] == [8, 4, 8, 4]
    assert asked == [0, 1]


def test_rotq_launch_uses_the_cards_warps(shipped_rotq, monkeypatch):
    seen = {}

    def fake_launch(kern, x2, h, q, s, m, ng, g, bm, bk, rows, group, warps, stages):
        seen["warps"], seen["bm"], seen["bk"] = warps, bm, bk

    monkeypatch.setattr(rdna, "_launch_rotq", fake_launch)
    monkeypatch.setattr(rdna, "_kernels", lambda: types.SimpleNamespace(triton = None))
    monkeypatch.setattr(rdna, "_rotq_warps_for", lambda device: 8)
    monkeypatch.setattr(
        rdna, "_STATE", {"devices": {}, "on": {}, "broken": None, "rotq": None, "mm": None}
    )
    x = torch.zeros(4, 512, dtype = torch.float16)
    rdna._rotq_launch(x, 0)
    assert seen == {"warps": 8, "bm": 64, "bk": 32}


_SHARED_GEMM_TILES = {
    "mm_large": (128, 128, 128, 8, 8, 2),
    "mm_large_short_k": (64, 128, 128, 8, 4, 2),
    "mm_small": (64, 64, 64, 8, 4, 2),
}


@pytest.fixture
def shipped_gemm_tiles(monkeypatch):
    monkeypatch.delenv(rdna.RDNA_TILES_ENV, raising = False)
    monkeypatch.setattr(rdna, "_OVERRIDES", {})
    for name, tile in _SHARED_GEMM_TILES.items():
        monkeypatch.setitem(rdna._CFG, name, tile)
    monkeypatch.setattr(rdna, "_ARCH_BY_CARD", {})


@pytest.mark.parametrize(
    "arch", ["gfx1151", "gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1200", "", None]
)
def test_gemm_tiles_unchanged_off_gfx1201(shipped_gemm_tiles, arch):
    # Every card but gfx1201 keeps the shared (gfx1151-measured) tiles.
    assert rdna._mm_cfg(512, 3072, arch) == _SHARED_GEMM_TILES["mm_small"]
    assert rdna._mm_cfg(4160, 4096, arch) == _SHARED_GEMM_TILES["mm_large_short_k"]
    assert rdna._mm_cfg(4160, 12288, arch) == _SHARED_GEMM_TILES["mm_large"]
    assert rdna._mm_cfg(4160, 4096) == _SHARED_GEMM_TILES["mm_large_short_k"]


def test_gemm_tiles_gfx1201_are_the_measured_ones(shipped_gemm_tiles):
    # R9700 sweep at the Qwen-Image-2.1 1024^2 shapes: one stage, 4 warps; small-M calls keep the shared tile.
    assert rdna._mm_cfg(4160, 4096, "gfx1201") == (128, 128, 128, 8, 4, 1)
    assert rdna._mm_cfg(4301, 3072, "gfx1201") == (128, 128, 128, 8, 4, 1)
    assert rdna._mm_cfg(4160, 12288, "gfx1201") == (64, 128, 128, 8, 4, 1)
    assert rdna._mm_cfg(512, 4096, "gfx1201") == _SHARED_GEMM_TILES["mm_small"]


def test_long_calls_on_gfx1201_take_the_128_row_tile(shipped_gemm_tiles):
    # R9700 at MiniMax-H3 video's 15431 rows; the wide-K tile of the shorter calls stays theirs.
    for k in (5376, 7168, 14336):
        assert rdna._mm_cfg(15431, k, "gfx1201") == (128, 128, 128, 8, 4, 1)
        assert rdna._mm_cfg(4301, k, "gfx1201") == (64, 128, 128, 8, 4, 1)
        assert rdna._mm_cfg(15431, k, "gfx1151") == _SHARED_GEMM_TILES["mm_large"]


def test_gemm_tile_env_override_beats_the_arch_table(shipped_gemm_tiles, monkeypatch):
    tile = (64, 64, 128, 8, 4, 2)
    monkeypatch.setattr(rdna, "_OVERRIDES", {"mm_large_short_k": tile})
    monkeypatch.setitem(rdna._CFG, "mm_large_short_k", tile)
    assert rdna._mm_cfg(4160, 4096, "gfx1201") == tile
    assert rdna._mm_cfg(4160, 12288, "gfx1201") == (64, 128, 128, 8, 4, 1)


def test_gemm_tile_arch_tiles_are_bit_exact_shapes(shipped_gemm_tiles):
    # Same kernel, other blocking: int32 accumulation and the fp32 epilogue keep the output bit-identical, so the
    # tiles must be ones the kernel can launch (power-of-two blocks, BLOCK_K a multiple of the int8 WMMA K of 16).
    for table in rdna._ARCH_CFG.values():
        for name, (bm, bn, bk, gm, warps, stages) in table.items():
            assert name in ("mm_large", "mm_large_short_k", "mm_small", "mm_long")
            for v in (bm, bn, bk):
                assert v >= 16 and v & (v - 1) == 0
            assert gm >= 1 and warps in (4, 8) and stages >= 1


def test_gemm_launch_reads_the_operand_cards_arch_once(shipped_gemm_tiles, monkeypatch):
    from core.inference import rocm_bf16

    asked = []

    def arch(_torch, index):
        asked.append(index)
        return {0: "gfx1201", 1: "gfx1151"}[index]

    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", arch)
    assert rdna._card_arch(torch.device("cuda", 0)) == "gfx1201"
    assert rdna._card_arch(torch.device("cuda", 0)) == "gfx1201"
    assert rdna._card_arch(torch.device("cuda", 1)) == "gfx1151"
    assert asked == [0, 1]


def test_shared_gemm_tiles_are_the_shipped_ones():
    if rdna._OVERRIDES:
        pytest.skip(f"{rdna.RDNA_TILES_ENV} set at import")
    for name, tile in _SHARED_GEMM_TILES.items():
        assert rdna._CFG[name] == tile, name


def test_card_arch_is_empty_off_cuda_without_asking(shipped_gemm_tiles, monkeypatch):
    from core.inference import rocm_bf16

    asked = []
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _t, i: asked.append(i) or "gfx1201")
    assert rdna._card_arch(torch.device("cpu")) == ""
    assert rdna._card_arch(None) == ""
    assert asked == [] and rdna._ARCH_BY_CARD == {}
    # an unindexed CUDA device is the current card, cached under its index
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert rdna._card_arch(torch.device("cuda")) == "gfx1201"
    assert asked == [1] and rdna._ARCH_BY_CARD == {1: "gfx1201"}


def test_launch_mm_launches_the_operand_cards_tile(shipped_gemm_tiles, monkeypatch):
    from core.inference import diffusion_rdna_int8_tile_race as race

    seen = []
    monkeypatch.setattr(rdna, "_launch_tile", lambda cfg, *a: seen.append(tuple(cfg)))
    monkeypatch.setattr(race, "pick", lambda *a, **k: None)
    arch = {}
    monkeypatch.setattr(rdna, "_card_arch", lambda device: arch["now"])
    xq = torch.zeros(4160, 4096, dtype = torch.int8)
    out = torch.empty(4160, 64, dtype = torch.bfloat16)
    for arch["now"] in ("gfx1201", "gfx1151"):
        rdna._launch_mm(xq, None, None, None, None, out, 4160, 64, 4096)
    assert seen == [(128, 128, 128, 8, 4, 1), _SHARED_GEMM_TILES["mm_large_short_k"]]
