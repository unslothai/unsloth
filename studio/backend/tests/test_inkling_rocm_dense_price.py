# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Inkling 2 prompts take llama.cpp's dense attention on ROCm: the plan prices its index beside the mask, and on an AMD APU
also the pinned host copy of both, against the pool on Windows and the RAM on Linux. No other backend changes."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402
from utils import binary_scan  # noqa: E402

pytestmark = pytest.mark.xdist_group("inkling_rocm_dense_price")

DENSE = "LLAMA_INKLING_ROCM_DENSE_NMIN"
SWITCH = "UNSLOTH_INKLING_ROCM_DENSE_PRICE"
MIB = 1 << 20
APU = {
    "card": "AMD Radeon(TM) 8060S Graphics",
    "total_mib": 48000,
    "free_mib": 47843,
    "ram_mib": 64200,
    "avail_mib": 57000,
    "rocm_torch": "gfx1151",
    "apu_pool_mib": (47843, 48000),
    "ink_banded_lib": "r15",
    "disable_vision": True,
}
CARD = {"ink_banded_lib": "r15", "disable_vision": True}
APU_24 = {
    **APU,
    "total_mib": 24576,
    "free_mib": 24419,
    "apu_pool_mib": (24419, 24576),
    "n_parallel": 1,
    "extra_args": ["--ubatch-size", "1024"],
}
APU_CELL = "rocm-linux|inkling2_mini_q4kxl|v100|g4|r128|{}"
APU_WIN_CELL = APU_CELL.format("ink_apu_24").replace("linux", "win")
ROCM_CELL = "rocm-linux|inkling2_mini_q4kxl|{}|g4|r64|{}"
DSPARK_CELL = "rocm-linux|inkling2_mini_q4kxl_dspark|{}|g4|r64|ink_card"
# cell: free MiB of (the GPU, the RAM behind a GPU that shares it, less what Studio leaves to the host).
# 8060S, pinned host memory of a load against what left ROCm's free memory beyond the device buffers: on Windows 1,584 + 469 MiB
# took 2,258 to 2,269, on Linux 6,192 + 469 took 156 to 204. So one chip with one pool holds the host copy on Windows only.
SHRINKS = {
    APU_CELL.format("ink_apu_1k"): (47843, 57000 - 2560),
    APU_CELL.format("ink_apu_ram"): (47843, 49000 - 2560),
    APU_WIN_CELL: (24419, 57000 - 2560),
    "rocm-win|inkling2_mini_q4kxl|v48|g4|r64|ink_card": (48144, None),
    ROCM_CELL.format("v48", "ink_card"): (48144, None),
    ROCM_CELL.format("v32", "ink_card_q8"): (31949, None),
    ROCM_CELL.format("v24", "ink_card_q8"): (23851, None),
    DSPARK_CELL.format("v24"): (23851, None),
}
# On the GPU with room for the index in the margins, and plans that spill experts.
STAYS = {
    APU_CELL.format("ink_apu"): (47843, 57000 - 2560),
    APU_CELL.format("ink_apu_24"): (24419, 57000 - 2560),
    ROCM_CELL.format("v24", "ink_card"): (23851, None),
    ROCM_CELL.format("v32", "ink_card"): (31949, None),
    DSPARK_CELL.format("v32"): (31949, None),
    DSPARK_CELL.format("v48"): (48144, None),
    ROCM_CELL.format("v16", "ink_card"): None,
    ROCM_CELL.format("v12", "ink_card_q8"): None,
}
OTHERS = [
    *(f"{g}|inkling2_mini_q4kxl|v24|g4|r64|ink_card" for g in ("cuda-linux", "vulkan-linux")),
    "cuda-linux|inkling2_mini_q4kxl|v12|g4|r64|ink_card",
    "cpu-linux|inkling2_mini_q4kxl|v0|g0|r64|ink_card",
]


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    for name in (DENSE, SWITCH):
        monkeypatch.delenv(name, raising = False)
    binary_scan.clear()
    yield
    binary_scan.clear()


@pytest.fixture
def binary(tmp_path):
    def build(marker = True) -> str:
        name = DENSE.encode() if marker else b"LLAMA_INKLING_DENSE_NMAX"
        (tmp_path / "libllama.so").write_bytes(b"x\0" + name + b"\0")
        (tmp_path / "llama-server").write_bytes(b"\x7fELF" + b"\0" * 64)
        binary_scan.clear()
        return str(tmp_path / "llama-server")

    return build


@pytest.mark.parametrize(
    "env, least",
    [
        ({}, 33),
        ({DENSE: "0"}, None),
        ({DENSE: "-5"}, None),
        ({DENSE: "on"}, None),
        ({DENSE: ""}, None),
        ({DENSE: " 600"}, 600),
        ({SWITCH: "off"}, None),
    ],
)
def test_the_rule_is_llama_cpps(binary, env, least):
    assert lc._inkling2_rocm_dense_min(binary(), env) == least
    # A build without it runs the banded attention for every prompt.
    assert lc._inkling2_rocm_dense_min(binary(marker = False), env) is None


@pytest.mark.parametrize(
    "backends, unified, dense, shares",
    [
        ({"hip", "cpu"}, True, 33, True),
        ({"hip", "cpu"}, False, 33, False),
        ({"cuda", "cpu"}, True, None, False),
        ({"vulkan", "cpu"}, True, None, False),
        ({"sycl", "cpu"}, False, None, False),
        ({"cpu"}, False, None, False),
    ],
)
def test_only_rocm_takes_it(monkeypatch, binary, backends, unified, dense, shares):
    for name, value in (
        ("_build_has_metal", False),
        ("_installed_ggml_backends", set(backends)),
        ("probe_build_number", 13656),
        ("_inkling2_cuda_tile_kv", False),
        ("_amd_apu_wants_unified_memory", unified),
        ("_rocm_plans_as_apu", unified),
    ):
        monkeypatch.setattr(LlamaCppBackend, name, staticmethod(lambda *a, _v = value, **k: _v))
    monkeypatch.setattr(lc, "_gpu_lib_has_banded_quant_kv", lambda *a: True)
    monkeypatch.setattr(lc, "_llama_lib_has_multi_seq_dense", lambda *a: True)
    monkeypatch.setattr(lc, "_llama_lib_has_banded_pos", lambda *a: True)
    support = LlamaCppBackend.inkling2_banded_support(binary())
    assert (support.rocm_dense_min, support.shares_ram) == (dense, shares)


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    if not sys.platform.startswith("linux"):
        pytest.skip("Linux launch harness")
    root = tmp_path_factory.mktemp("ink_dense")
    cells = [*SHRINKS, *STAYS, *OTHERS]
    profiles = {
        "ink_apu": APU,
        "ink_apu_1k": {**APU, "extra_args": ["--ubatch-size", "1024"]},
        "ink_apu_ram": {**APU, "avail_mib": 49000},
        "ink_apu_24": APU_24,
        "ink_card": CARD,
        "ink_card_q8": {**CARD, "kv": "q8_0"},
    }
    old, new = H.plan_variants(root, [(cells, {SWITCH: "off"}), (cells, {})], profiles)
    return root / "models", old, new


def _backend(
    models,
    *,
    kind = "hip",
    least = 33,
    shares = False,
):
    [path] = models.glob("unsloth__Inkling-2-Mini-GGUF/*Q4_K_XL.gguf")
    backend = LlamaCppBackend()
    backend._read_gguf_metadata(str(path))
    backend._reserves_micro_batch_outputs = False
    backend._inkling2_banded_support = lc._Inkling2BandedSupport(
        kind, True, False, True, True, True, least, shares
    )
    return backend


def _price(backend, ctx, ub, slots, kv, **kw):
    flat = backend._estimate_compute_buffer_bytes(n_ubatch = ub, n_parallel = slots)
    return (flat + backend._compute_buffer_ctx_bytes(ctx, ub, kv, n_parallel = slots, **kw)) / MIB


# Inkling-2-Mini UD-Q4_K_XL on the GPU, flash attention on: ROCm and host compute buffer in MiB, as llama.cpp logs them.
LOADS = [
    ("8060S Linux", 335104, 1024, 4, "f16", 2415.0, 2011.5),
    ("8060S Linux", 1048576, 1024, 4, "f16", 6595.4, 6192.0),
    ("8060S Windows", 1048576, 512, 4, "f16", 3238.5, 3094.5),
    ("8060S Windows", 65536, 512, 1, "f16", 349.7, 205.5),
    ("R9700", 431872, 512, 4, "f16", 1489.3, 1287.8),
    ("R9700", 200960, 2048, 2, "q8_0", 4004.9, 2439.1),
    ("R9700", 32768, 512, 1, "q8_0", 426.6, 109.5),
    ("RX 7900 XTX", 142336, 512, 4, "f16", 641.4, 439.5),
    ("RX 9060 XT", 207360, 1024, 2, "q8_0", 2453.6, 1251.0),
    ("W6800", 314624, 512, 2, "f16", 1140.0, 938.3),
]


@pytest.mark.parametrize("load", LOADS, ids = lambda load: "-".join(map(str, load[:5])))
def test_the_price_covers_the_measured_buffers(plans, load):
    _card, ctx, ub, slots, kv, device, host = load
    models = plans[0]
    price = _price(_backend(models), ctx, ub, slots, kv)
    assert device < price < device + 200
    # A chip that shares the RAM also has to hold the host copy of the inputs.
    shared = _price(_backend(models, shares = True), ctx, ub, slots, kv)
    assert device + host < shared < device + host + 200


def test_a_banded_micro_batch_and_other_backends_keep_their_price(plans):
    models = plans[0]
    before = _price(_backend(models, least = None), 335104, 1024, 4, "f16")
    assert before == pytest.approx(1184.26, abs = 0.01)
    # A user's LLAMA_INKLING_ROCM_DENSE_NMIN above the micro-batch.
    assert _price(_backend(models, least = 2048), 335104, 1024, 4, "f16") == before
    off = [
        _price(_backend(models, least = n), 65536, 512, 4, "f16", flash_attn = False)
        for n in (None, 33)
    ]
    assert off[0] == off[1]


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_the_margins_of_the_plan_take_the_index_first(plans, monkeypatch, platform):
    monkeypatch.setattr(lc.sys, "platform", platform)
    kw = dict(ctx = 335104, ub = 1024, slots = 4, kv = "f16")
    mask = _price(_backend(plans[0], least = None), **kw)
    growth = LlamaCppBackend._INKLING2_RESERVED_RUNTIME_BYTES_PER_UB * 1024 // MIB
    card, shared = _backend(plans[0]), _backend(plans[0], shares = True)
    gpu, ram = _price(card, **kw), _price(shared, **kw)
    room = 1 << 20
    for backend, pool, host, price in (
        (card, growth, 0, gpu),
        (card, growth + 700, 0, gpu - 700),
        (card, room, 0, mask),
        # The pool holds the pinned host copy on Windows only.
        (shared, growth + 700, room, (ram if platform == "win32" else gpu) - 700),
        (shared, room, growth + 700, ram - 700),
        (shared, room, room, mask),
    ):
        backend._inkling2_dense_margins = pool * MIB, host * MIB
        assert _price(backend, **kw) == pytest.approx(price, abs = 0.01), (pool, host)
    # The plan charges a DSpark drafter 320 MiB more than its logged buffers.
    card._inkling2_dspark_priced, card._inkling2_dense_margins = True, (growth * MIB, 0)
    assert _price(card, **kw) == pytest.approx(gpu - 320, abs = 0.01)
    card._inkling2_dspark_priced = False
    # A plan that spills experts: llama.cpp measures the graph itself.
    card._inkling2_dense_margins = None
    assert _price(card, **kw) == mask
    card._inkling2_dense_margins = (0, 0)
    assert card._at_inkling2_mask_price(card._compute_buffer_ctx_bytes, 335104, 1024) / MIB < gpu
    assert card._inkling2_dense_margins == (0, 0)


def _launch(row):
    argv = row[2]
    num = lambda flag, default: int(H.flag(argv, flag) or default)
    kv = H.flag(argv, "--cache-type-k") or "f16"
    return num("-c", 0), num("--ubatch-size", 512), num("--parallel", 1), kv


def _spare(models, cell, row, free):
    """Free MiB beside the launch: weights, K/V, the compute buffers as measured and 320 MiB for the runtime. A chip that shares
    the RAM holds the input tables and the pinned host copies there, on Windows in the pool too."""
    ctx, ub, slots, kv = _launch(row)
    out = []
    for ram, mib in zip((False, True), free):
        if mib is None:
            continue
        host = ram or (free[1] is not None and cell.startswith("rocm-win"))
        backend = _backend(models, shares = host)
        cells = backend._estimate_kv_cache_bytes(
            ctx, kv, n_parallel = slots, swa_full = False, kv_unified = True, n_ubatch = ub
        )
        need = 16332 + (469 if host else 0) + 320 + cells / MIB
        # The price of a shared chip is the RAM's: the larger of both, with the host copy.
        backend._inkling2_dense_margins = (1 << 60, 0) if host else (0, 0)
        need += _price(backend, ctx, ub, slots, kv)
        if H.flag(row[2], "--model-draft"):
            # A DSpark drafter as logged: weights, 4 KiB per cell and 34 MiB of K/V, its graph, the target's layer inputs.
            need += 469 + 4 * ctx / 1024 + 34 + 99 + 72
        else:
            # --spec-default: 64 drafted tokens per slot to verify.
            rows = dict(n_ubatch = ub, n_parallel = slots, spec_draft_n_max = 64)
            need += backend._spec_verify_output_bytes(**rows) / MIB
        out.append(mib - need)
    return min(out)


@pytest.mark.parametrize("cell", SHRINKS)
def test_a_context_shrinks_where_the_load_does_not_fit(plans, cell):
    models, old, new = plans
    assert 0 < _launch(new[cell])[0] < _launch(old[cell])[0]
    assert _launch(new[cell])[1:] == _launch(old[cell])[1:]
    growth = LlamaCppBackend._INKLING2_RESERVED_RUNTIME_BYTES_PER_UB * _launch(new[cell])[1] / MIB
    before, after = (_spare(models, cell, plan[cell], SHRINKS[cell]) for plan in (old, new))
    # As far as the load needs, no further.
    assert before < 0 and growth <= after < growth + 120


@pytest.mark.parametrize("cell", STAYS)
def test_a_plan_that_fits_or_spills_stays(plans, cell):
    models, old, new = plans
    assert new[cell][2] == old[cell][2]
    assert H.flag(new[cell][2], "--fit") == ("off" if STAYS[cell] else "on")
    if STAYS[cell]:
        assert _spare(models, cell, new[cell], STAYS[cell]) > 0


def test_one_chip_two_systems(plans):
    _models, old, new = plans
    linux, windows = APU_CELL.format("ink_apu_24"), APU_WIN_CELL
    assert _launch(old[linux]) == _launch(old[windows]) == _launch(new[linux])
    assert _launch(new[windows])[0] < _launch(new[linux])[0]


@pytest.mark.parametrize("cell", OTHERS)
def test_other_backends_keep_their_launch(plans, cell):
    _models, old, new = plans
    assert old[cell][2] == new[cell][2]
    env = [{k: v for k, v in r[cell][0]["env_added"].items() if k != SWITCH} for r in (old, new)]
    assert env[0] == env[1]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux launch harness")
def test_the_price_alone_moves_no_picture_model_to_the_card(tmp_path):
    """The picture model stays on the CPU where it doubles the context, as before the dense graph was priced: an idle
    RX 7900 XT went from 96,512 to 47,872 tokens. It still goes to the card where the old price sends it."""
    cells = {f: ROCM_CELL.format("v24", f"free_{f}") for f in (19764, 19841, 20164)}
    card = {"ink_banded_lib": "r15", "card": "AMD Radeon RX 7900 XT", "total_mib": 20464}
    profiles = {f"free_{f}": {**card, "free_mib": f} for f in cells}
    ids = list(cells.values())
    old, new = H.plan_variants(tmp_path, [(ids, {SWITCH: "off"}), (ids, {})], profiles)
    on_cpu = lambda plan: ["--no-mmproj-offload" in plan[cell][2] for cell in ids]
    assert on_cpu(new) == on_cpu(old) == [True, True, False]
    for cell in ids:
        assert _launch(new[cell])[0] > 0.9 * _launch(old[cell])[0], (old[cell][1], new[cell][1])


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux launch harness")
def test_short_batches_do_not_copy_a_quantized_cache(tmp_path):
    """A prompt tail of 17 tokens made llama.cpp copy the whole K/V cache to f16: 238 MiB at once on an R9700."""
    q8, f16 = ROCM_CELL.format("v24", "ink_card_q8"), ROCM_CELL.format("v48", "ink_card")
    typed = ROCM_CELL.format("v24", "ink_typed")
    cells = [q8, f16, typed, *OTHERS]
    q8_card = {**CARD, "kv": "q8_0"}
    profiles = {
        "ink_card": CARD,
        "ink_card_q8": q8_card,
        "ink_typed": {**q8_card, "env": {DENSE: "33"}},
    }
    new, off = H.plan_variants(
        tmp_path, [(cells, {}), (cells, {"UNSLOTH_INKLING_ROCM_SHORT_BATCHES": "off"})], profiles
    )
    short = lambda plan, cell: plan[cell][0]["env_added"].get(DENSE)
    assert H.flag(new[q8][2], "--cache-type-k") == "q8_0"
    assert H.flag(new[f16][2], "--cache-type-k") in (None, "f16")
    assert short(new, q8) == "9" and short(off, q8) is None
    assert [short(new, cell) for cell in (f16, *OTHERS)] == [None] * (1 + len(OTHERS))
    assert short(new, typed) in (None, "33")
    # The switch changes nothing else.
    assert [new[cell][2] for cell in cells] == [off[cell][2] for cell in cells]
