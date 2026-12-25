# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Inkling 2 with the ROCm prompt kernels on Strix Halo (gfx1151) and gfx1201: the switches are set for the measured launch
only, and the plan prices the smaller compute buffers exactly when the spawn sets them. No plan loses context."""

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

pytestmark = pytest.mark.xdist_group("inkling_hip_prompts")

BANDED, EXPERTS = "GGML_HIP_FA_128_BANDED", "GGML_HIP_MOE_FFN_SITU"
RDNA3, MATMUL = "GGML_HIP_PROMPT_GFX11", "GGML_HIP_MM_F32_WMMA"
SEQS, CAUSAL = "LLAMA_INKLING_BANDED_CAUSAL_SEQS", "LLAMA_INKLING_BANDED_CAUSAL"
NAMES = (BANDED, EXPERTS, RDNA3, MATMUL, SEQS)
R9700 = {BANDED: "1", EXPERTS: "1", SEQS: "1"}
STRIX = dict.fromkeys(NAMES, "1")
GROUP = "UNSLOTH_HIP_PROMPT_KERNELS"
OFF = {
    **{name: name.replace("GGML_", "UNSLOTH_") for name in NAMES[:4]},
    SEQS: "UNSLOTH_INKLING_CAUSAL_SEQS",
}
MARKER = "ggml_backend_banded_prompts"
LLAMA = (CAUSAL, SEQS, MARKER)
LAUNCH = ["--parallel", "4", "--kv-unified", "--flash-attn", "on", "-ngl", "-1", "--fit", "off"]
MIB = 1 << 20


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    for name in (
        *(row.switch for row in lc._PIN_OPT_INS),
        *NAMES,
        *("LLAMA_INKLING_BANDED_POS", "LLAMA_INKLING_DENSE_NMAX", "LLAMA_ARG_KV_UNIFIED"),
        *(CAUSAL, GROUP, "UNSLOTH_INKLING_ROCM_DENSE_PRICE", "LLAMA_INKLING_ROCM_DENSE_NMIN"),
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(lc.sys, "platform", "linux")
    binary_scan.clear()
    yield
    binary_scan.clear()


def _build(
    path,
    hip = NAMES[:4],
    llama = LLAMA,
    gpu = "libggml-hip.so",
):
    path.mkdir(parents = True, exist_ok = True)
    for name, keys in ((gpu, hip), ("libllama.so", llama)):
        (path / name).write_bytes(b"x\0" + b"".join(k.encode() + b"\0" for k in keys))
    (path / "llama-server").write_bytes(b"\x7fELF" + b"\0" * 64)
    return str(path / "llama-server")


def _run(
    binary,
    args = (),
    env = None,
    arch = "inkling2_loop",
    backend = "unified",
    gfx = "gfx1151",
    n_gpus = 1,
):
    env = dict(env or {})
    lc._pin_opt_in_env(
        [binary, "-m", "m.gguf", *LAUNCH, *args],
        env,
        architecture = arch,
        backend = backend,
        n_gpus = n_gpus,
        hip_arch = gfx,
    )
    return env


CHIPS = {"gfx1151": STRIX, "gfx1201": R9700}


def _masked(env):
    return {k: v for k, v in env.items() if k != SEQS}


@pytest.mark.parametrize("gfx", CHIPS)
@pytest.mark.parametrize("backend", ["rocm", "unified"])
def test_the_measured_launch(tmp_path, gfx, backend):
    binary = _build(tmp_path)
    for arch in ("inkling2", "inkling2_loop"):
        assert _run(binary, arch = arch, backend = backend, gfx = gfx) == CHIPS[gfx]
    for args in (
        ["--cache-type-k", "f16"],
        ["--ubatch-size", "512"],
        ["--spec-type", "draft-dspark"],
    ):
        assert _run(binary, args, backend = backend, gfx = gfx) == CHIPS[gfx], args
    one = _run(binary, ["--parallel", "1"], backend = backend, gfx = gfx)
    # llama.cpp leaves out the mask of one slot by itself.
    assert one == _masked(CHIPS[gfx])
    assert _run(binary, ["--no-kv-unified"], backend = backend, gfx = gfx) == one


OTHER_LAUNCHES = [
    *({"gfx": g} for g in ("gfx1100", "gfx1101", "gfx1150", "gfx1200", "gfx1030", None)),
    *({"backend": b} for b in ("cuda", "vulkan", "cpu")),
    *({"arch": a} for a in ("qwen4exp", "inkling", "gemma4")),
    {"n_gpus": 2},
    {"args": ["--flash-attn", "off"]},
    {"args": ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]},
    {"args": ["--cache-type-v", "q8_0"]},
    {"args": ["--cache-type-v", "bf16"]},
    # A spill: experts or layers in RAM, or llama.cpp decides.
    {"args": ["--fit", "on"]},
    {"args": ["--moe-cache-mib", "auto"]},
    {"args": ["--n-cpu-moe", "4"]},
    {"args": ["-ot", "exps=CPU"]},
    {"args": ["-ngl", "20"]},
    {"args": ["-ngl", "0"]},
    {"args": ["--no-kv-offload"]},
    {"args": ["--device", "none"]},
]


@pytest.mark.parametrize("gfx", CHIPS)
@pytest.mark.parametrize("kw", OTHER_LAUNCHES, ids = str)
def test_other_launches_keep_the_library_default(tmp_path, gfx, kw):
    qwen4_rows = {RDNA3: "1", MATMUL: "1"} if kw.get("arch") == "qwen4exp" else {}
    got = _run(_build(tmp_path), **{"gfx": gfx, **kw})
    assert set(got) <= set(qwen4_rows), got


@pytest.mark.parametrize("gfx", CHIPS)
def test_older_libraries_and_windows_set_nothing(tmp_path, monkeypatch, gfx):
    # The released build has the RDNA3 switch and the matrix multiply already, but its libllama never asks for the kernel.
    released = _build(tmp_path / "released", hip = (RDNA3, MATMUL), llama = (CAUSAL, SEQS))
    assert _run(released, gfx = gfx) == {}
    assert _run(_build(tmp_path / "old_llama", llama = (CAUSAL, SEQS)), gfx = gfx) == {}
    assert _run(_build(tmp_path / "old_hip", hip = ()), gfx = gfx) == {}
    assert _run(_build(tmp_path / "cuda", gpu = "libggml-cuda.so"), gfx = gfx) == {}
    binary = _build(tmp_path / "win")
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _run(binary, gfx = gfx) == {}


def _without(name, gfx):
    """What is left when one switch is not set: the matrix multiply needs the RDNA3 switch, the slots flag the attention."""
    gone = {name, {RDNA3: MATMUL, BANDED: SEQS}.get(name)}
    return {k: v for k, v in CHIPS[gfx].items() if k not in gone}


@pytest.mark.parametrize("gfx", CHIPS)
@pytest.mark.parametrize("name", NAMES)
def test_each_switch_alone(tmp_path, monkeypatch, gfx, name):
    binary = _build(tmp_path / "full")
    lacks = _build(
        tmp_path / "lacks",
        hip = [n for n in NAMES[:4] if n != name],
        llama = [n for n in LLAMA if n != name],
    )
    left = _without(name, gfx)
    assert _run(lacks, gfx = gfx) == left
    # A user's own value wins, also an empty one.
    for value in ("0", ""):
        assert _run(binary, env = {name: value}, gfx = gfx) == {**left, name: value}
    assert _run(binary, env = {name: "1"}, gfx = gfx) == {**CHIPS[gfx], name: "1"}
    for value in ("0", "off"):
        monkeypatch.setenv(OFF[name], value)
        assert _run(binary, gfx = gfx) == left


@pytest.mark.parametrize("gfx", CHIPS)
def test_the_group_switch(tmp_path, monkeypatch, gfx):
    binary = _build(tmp_path)
    monkeypatch.setenv(GROUP, "0")
    assert _run(binary, gfx = gfx) == {}


# ---- the plan


def _backend(
    monkeypatch,
    *,
    gfx = None,
    kind = "unified",
    listed = None,
    real = None,
):
    backend = LlamaCppBackend()
    if real is not None:
        backend._read_gguf_metadata(str(real))
    else:
        backend._architecture = "inkling2_loop"
        backend._sliding_window = 0
        backend._embedding_length = 1024
        backend._kv_key_length = 128
    backend._reserves_micro_batch_outputs = False
    backend._detected_gpu_count = 1
    backend._inkling2_banded_support = lc._Inkling2BandedSupport(
        "hip", True, False, True, True, True, 33, kind == "unified"
    )
    backend._rocm_arch_by_physical_id = lambda: {0: "gfx1151"} if gfx is None else dict(gfx)
    backend._mtp_draft_gpu_backend = lambda _binary = None: kind
    monkeypatch.setattr(lc, "_hip_listed_arch_for_load", lambda *_a: listed)
    return backend


def _plan(
    backend,
    binary,
    *,
    extra = (),
    gpu_ids = (0,),
    types = ("f16", "f16"),
    flash = True,
    slots = 4,
    unified = True,
):
    backend._plan_inkling2_hip_prompts(
        binary,
        list(extra),
        gpu_ids = gpu_ids,
        cache_types = types,
        flash_attn = flash,
        n_parallel = slots,
        kv_unified = unified,
    )
    return backend._inkling2_hip_prompts, backend._inkling2_hip_maskless


def _price(
    backend,
    ctx = 335104,
    ub = 1024,
    kv = "f16",
    slots = 4,
    **kw,
):
    return backend._compute_buffer_ctx_bytes(ctx, ub, kv, n_parallel = slots, **kw)


CARD = {"gfx": {0: "gfx1201"}, "kind": "rocm"}
Q8 = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
YES, MASKED, NO = (True, True), (True, False), (False, False)


@pytest.mark.parametrize(
    "chip, extra, env, planned, spawned",
    [
        ({}, [], {}, YES, STRIX),
        ({"kind": "rocm"}, [], {}, YES, STRIX),
        ({"gfx": {}, "listed": "gfx1151"}, [], {}, YES, STRIX),
        ({}, ["--ubatch-size", "2048"], {}, YES, STRIX),
        ({}, [], {OFF[SEQS]: "off"}, MASKED, _masked(STRIX)),
        ({}, [], {SEQS: "0"}, MASKED, {**_masked(STRIX), SEQS: "0"}),
        ({}, [], {CAUSAL: "0"}, MASKED, {**_masked(STRIX), CAUSAL: "0"}),
        ({}, [], {OFF[EXPERTS]: "off"}, YES, _without(EXPERTS, "gfx1151")),
        ({}, [], {OFF[RDNA3]: "off"}, YES, _without(RDNA3, "gfx1151")),
        ({}, [], {OFF[BANDED]: "off"}, NO, _without(BANDED, "gfx1151")),
        ({}, [], {BANDED: "0"}, NO, {**_without(BANDED, "gfx1151"), BANDED: "0"}),
        ({}, [], {GROUP: "0"}, NO, {}),
        # The switches are set, but llama.cpp is told to stay on its dense graph.
        ({}, [], {"LLAMA_INKLING_BANDED_POS": "0"}, NO, {**STRIX, "LLAMA_INKLING_BANDED_POS": "0"}),
        (CARD, [], {}, YES, R9700),
        (CARD, [], {SEQS: "1"}, YES, R9700),
        (CARD, [], {SEQS: "0"}, MASKED, {**R9700, SEQS: "0"}),
        ({**CARD, "gfx": {}, "listed": "gfx1201"}, [], {}, YES, R9700),
        ({**CARD, "gfx": {0: "gfx1200"}}, [], {}, NO, {}),
        ({"gfx": {0: "gfx1100"}, "kind": "rocm"}, [], {}, NO, {}),
        ({"kind": "vulkan"}, [], {}, NO, {}),
        *((chip, Q8, {}, NO, {}) for chip in ({}, CARD)),
        *((chip, ["--flash-attn", "off"], {}, NO, {}) for chip in ({}, CARD)),
        *((chip, ["--fit", "on"], {}, NO, {}) for chip in ({}, CARD)),
        *((chip, ["--n-cpu-moe", "4"], {}, NO, {}) for chip in ({}, CARD)),
    ],
    ids = str,
)
def test_the_plan_and_the_spawn_agree(tmp_path, monkeypatch, chip, extra, env, planned, spawned):
    """The small buffers are priced only for a launch whose environment gets the switches that make them small."""
    binary = _build(tmp_path)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    backend = _backend(monkeypatch, **chip)
    today = _price(backend)
    assert _plan(backend, binary, extra = extra) == planned
    assert (_price(backend) < today) == planned[0]
    child = backend._pin_opt_in_spawn_env([binary, "-m", "m", *LAUNCH, *extra], env, (0,)) or env
    assert {k: v for k, v in child.items() if not k.startswith("UNSLOTH_")} == spawned


def test_the_plan_needs_one_known_card(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    two = _backend(monkeypatch, gfx = {0: "gfx1201", 1: "gfx1201"}, kind = "rocm")
    assert _plan(two, binary, gpu_ids = (0, 1)) == NO
    assert _plan(two, binary, gpu_ids = (1,)) == YES
    # =on sets the switches on other chips, but the smaller buffers were measured on these two only.
    monkeypatch.setenv(OFF[BANDED], "on")
    other = _backend(monkeypatch, gfx = {0: "gfx1100"}, kind = "rocm")
    assert _plan(other, binary) == NO
    old = _build(tmp_path / "old", llama = (CAUSAL, SEQS))
    assert _plan(_backend(monkeypatch), old) == NO


def test_slots_with_a_stream_each_keep_todays_price(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    backend = _backend(monkeypatch)
    assert _plan(backend, binary, unified = False) == NO
    # One slot is one stream.
    assert _plan(backend, binary, slots = 1, unified = False) == YES


@pytest.mark.parametrize("chip", [{}, CARD], ids = CHIPS)
def test_the_price_is_for_f16_on_the_card_only(tmp_path, monkeypatch, chip):
    backend = _backend(monkeypatch, **chip)
    kws = [
        *({"kv": "q8_0"}, {"kv": "bf16"}, {"flash_attn": False}, {"ub": 16}),
        {"layer_split": True},
    ]
    today, whole = [_price(backend, **kw) for kw in kws], _price(backend)
    spilled = backend._at_inkling2_mask_price(_price, backend)
    _plan(backend, _build(tmp_path))
    # Auto may still step to a quantized cache in the same plan: that keeps the price of the index.
    assert [_price(backend, **kw) for kw in kws] == today
    assert _price(backend) < whole
    # A plan that spills experts gets no switch.
    assert backend._at_inkling2_mask_price(_price, backend) == spilled
    with backend._inkling2_hip_prompts_off():
        assert _price(backend) == whole
    assert backend._inkling2_hip_prompts


def test_the_ram_behind_a_shared_pool_holds_the_host_copy(tmp_path, monkeypatch):
    """With a mask the host copy of it comes out of the RAM (gfx1151 on Linux: 684 MiB); no index is built."""
    monkeypatch.setenv(SEQS, "0")
    backend = _backend(monkeypatch)
    assert _plan(backend, _build(tmp_path)) == MASKED
    growth = LlamaCppBackend._INKLING2_RESERVED_RUNTIME_BYTES_PER_UB * 1024
    backend._inkling2_dense_margins = 0, 1 << 40
    pool = _price(backend)
    assert pool == 2 * 1024 * 335104 + LlamaCppBackend._INKLING2_BANDED_POS_BYTES_PER_UB * 1024
    backend._inkling2_dense_margins = 0, growth
    assert _price(backend) == 2 * pool


# ROCm compute buffer of the target in MiB (the larger of the load's reserves), Inkling-2-Mini UD-Q4_K_XL, F16 K/V.
LOADS = [
    ("Strix Halo", {}, {}, 335104, 1024, 4, 373.51),
    ("Strix Halo", {}, {}, 1048576, 1024, 2, 372.24),
    ("Strix Halo, mask kept", {}, {SEQS: "0"}, 335104, 1024, 4, 1024.18),
    ("Strix Halo", {}, {}, 1048576, 512, 2, 189.71),
    ("Strix Halo, mask kept", {}, {SEQS: "0"}, 1048576, 512, 2, 1209.71),
    ("R9700", CARD, {}, 335104, 1024, 4, 373.51),
    ("R9700", CARD, {}, 347904, 512, 2, 184.37),
    ("R9700, mask kept", CARD, {SEQS: "0"}, 335104, 1024, 4, 1024.18),
    ("R9700, mask kept", CARD, {SEQS: "0"}, 347904, 512, 2, 522.79),
]


@pytest.mark.parametrize("load", LOADS, ids = lambda load: f"{load[0]}-{load[3]}-{load[4]}")
def test_the_price_covers_the_measured_buffers(plans, tmp_path, monkeypatch, load):
    _name, chip, env, ctx, ub, slots, measured = load
    [path] = plans[0].glob("unsloth__Inkling-2-Mini-GGUF/*Q4_K_XL.gguf")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    backend = _backend(monkeypatch, real = path, **chip)
    assert _plan(backend, _build(tmp_path), slots = slots)[0]
    backend._inkling2_dense_margins = 0, 1 << 40
    flat = backend._estimate_compute_buffer_bytes(n_ubatch = ub, n_parallel = slots)
    price = (flat + _price(backend, ctx, ub, slots = slots)) / MIB
    assert measured < price < measured + 200


# R9700, Inkling-2-Mini UD-Q4_K_XL whole on the card, F16 K/V, DSpark: what the server took in all, in MiB (free memory before
# the load and at the end). The runtime is the part beyond the logged buffers, at most 780.
R9700_RUNS = [
    # context, prompt step, slots, mask left out, MiB
    (335104, 1024, 4, False, 31446),
    (335104, 1024, 4, True, 30778),
    (347904, 512, 2, False, 30840),
    (347904, 512, 2, True, 30492),
]
R9700_RUNTIME = 780
WEIGHTS = {"q4kxl": 16332, "iq2xxs": 7624}


def _took(
    models,
    monkeypatch,
    ctx,
    ub,
    slots,
    dspark,
    weights,
    maskless = True,
):
    """(price, use) of a gfx1201 launch with the kernels in MiB: the plan's own reserves, and the logged buffers with the
    runtime of that run."""
    [path] = models.glob("unsloth__Inkling-2-Mini-GGUF/*Q4_K_XL.gguf")
    backend = _backend(monkeypatch, real = path, **CARD)
    backend._inkling2_hip_prompts, backend._inkling2_hip_maskless = True, maskless
    kv = backend._estimate_kv_cache_bytes(
        ctx, "f16", n_parallel = slots, swa_full = False, kv_unified = True, n_ubatch = ub
    )
    compute = backend._estimate_compute_buffer_bytes(n_ubatch = ub, n_parallel = slots)
    compute += _price(backend, ctx, ub, slots = slots)
    if dspark:
        [draft] = models.glob("unsloth__Inkling-2-Mini-GGUF__dspark/dspark-*Q8_0.gguf")
        rest = backend._estimate_mtp_overhead_bytes(
            ctx,
            spec_draft_n_max = 2,
            drafter_path = str(draft),
            draft_weights_bytes = draft.stat().st_size,
            n_parallel = slots,
            mtp_keeps_target_ctx = False,
            n_ubatch = 64,
        )
        rest, logged = rest + backend._MTP_DRAFT_COMPUTE_BYTES, 469 + 4 * ctx / 1024 + 34 + 99 + 72
    else:
        rows = dict(n_ubatch = ub, n_parallel = slots, spec_draft_n_max = 64)
        rest = backend._spec_verify_output_bytes(**rows)
        logged = rest / MIB
    fixed = weights + kv / MIB
    price = fixed + (compute + rest + backend._CUDA_CONTEXT_RESERVE_BYTES) / MIB
    # The price of the compute buffer holds 160 KiB per token of the prompt step more than llama.cpp logs.
    return price, fixed + compute / MIB - 0.156 * ub + logged + R9700_RUNTIME


@pytest.mark.parametrize("run", R9700_RUNS, ids = str)
def test_the_price_covers_what_an_r9700_took(plans, monkeypatch, run):
    ctx, ub, slots, maskless, measured = run
    price, took = _took(
        plans[0], monkeypatch, ctx, ub, slots, True, WEIGHTS["q4kxl"], maskless = maskless
    )
    assert measured - 60 < took < measured + 200
    assert measured <= price < measured + 250


POOL_CELL = "rocm-linux|inkling2_mini_q4kxl{}|v100|g4|r128|{}"
CARD_CELL = "rocm-linux|inkling2_mini_q4kxl{}|v{}|g4|r64|{}"


def _pool(gib):
    total = int(gib * 1024)
    return {
        **H.PROFILES["gfx1151_ink_64_fa128"],
        "total_mib": total,
        "free_mib": total - 157,
        "apu_pool_mib": (total - 157, total),
        "ram_mib": int(total * 1.33),
        "avail_mib": int(total * 1.18),
    }


# Auto and typed contexts, one and several slots, a wider prompt step, --fit on, q8_0, a spill the user asked for.
WAYS = {
    "auto": {},
    "one": {"n_parallel": 1},
    "ub1024": {"extra_args": ["--ubatch-size", "1024"]},
    "c131072": {"ctx": 131072},
    "c262144": {"ctx": 262144},
    "c400000": {"ctx": 400000},
    "c1048576": {"ctx": 1048576},
    "fit_on": {"extra_args": ["--fit", "on"]},
    "q8": {"kv": "q8_0"},
    "ncmoe": {"extra_args": ["--n-cpu-moe", "4"]},
}


UB1024, UB2048 = ({"extra_args": ["--ubatch-size", str(n)]} for n in (1024, 2048))
# Launches that a price without these rules made worse: (memory in GiB, shared pool, drafter, launch).
HOLES = {
    # The freed memory raised the prompt step.
    "step": (32, False, "", {"ctx": 400000, "n_parallel": 1}),
    "step_strix": (55000 / 1024, True, "", {}),
    # The drafter went, although the kernel never ran.
    "draft": (32, False, "_dspark", {"ctx": 400000, **UB1024}),
    # One slot instead of two.
    "slots": (24, True, "_dspark", {"ctx": 131072}),
    # A typed context that spills, with another K/V type or expert cache than today.
    "spill": (29, True, "", {"ctx": 393216, "n_parallel": 1, **UB2048}),
    "spill_f16": (24, False, "", {"ctx": 491520, "n_parallel": 4, "kv": "f16"}),
    # F16 over the K/V step's target at half the context of q8_0.
    "kv_step": (24000 / 1024, True, "", {"n_parallel": 1}),
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    if not sys.platform.startswith("linux"):
        pytest.skip(reason = "the ROCm plans of this file are checked on Linux only")
    root = tmp_path_factory.mktemp("ink_hip")
    profiles, cells = {}, []
    for way, kw in WAYS.items():
        profiles[f"ink_hip_card_{way}"] = {**H.PROFILES["r9700_ink_fa128"], **kw}
        for draft in ("", "_dspark"):
            cells += [CARD_CELL.format(draft, v, f"ink_hip_card_{way}") for v in (16, 24, 32, 48)]
        for gib in (24, 32, 48, 64):
            name = f"ink_hip_pool{gib}_{way}"
            profiles[name] = {**_pool(gib), **kw}
            cells += [POOL_CELL.format(draft, name) for draft in ("", "_dspark")]
    for hole, (gib, shared, draft, kw) in HOLES.items():
        name = f"ink_hip_hole_{hole}"
        profiles[name] = {**(_pool(gib) if shared else H.PROFILES["r9700_ink_fa128"]), **kw}
        cells.append(
            POOL_CELL.format(draft, name) if shared else CARD_CELL.format(draft, gib, name)
        )
    cells += [
        CARD_CELL.format("", 16, f"ink_hip_card_{way}").replace("q4kxl", "iq2xxs")
        for way in ("auto", "one", "ub1024")
    ]
    cells += [
        c.replace("rocm-linux", "rocm-win")
        for c in (
            POOL_CELL.format("", "gfx1151_ink_64_fa128"),
            CARD_CELL.format("", 32, "r9700_ink_fa128"),
        )
    ]
    off, on = H.plan_variants(root, [(cells, {GROUP: "0"}), (cells, {})], profiles)
    return root / "models", off, on


def _launch(res, cell):
    row, _summary, argv = res[cell]
    env = {k: v for k, v in row["env_added"].items() if k in NAMES}
    kv = H.flag(argv, "--cache-type-k") or "f16"
    return int(H.flag(argv, "-c")), kv, env, argv


SAME = ("--parallel", "--ubatch-size", "--spec-type", "--model-draft", "--mmproj", "--kv-unified")


def test_no_plan_loses_anything(plans):
    """Against the same machine with the kernels off: never less context, the same slots, drafter and prompt step, and the
    switches exactly where the whole model is on the card with F16 K/V. Any other launch is today's, word for word."""
    _models, off, on = plans
    used = set()
    for cell in off:
        ctx, _kv, env, argv = _launch(off, cell)
        new_ctx, kv, new_env, new_argv = _launch(on, cell)
        assert env == {}, cell
        if not new_env:
            assert new_argv == argv, cell
            continue
        strix = "|v100|" in cell
        slots = int(H.flag(new_argv, "--parallel"))
        chip = STRIX if strix else R9700
        assert new_env == (chip if slots > 1 else _masked(chip)), cell
        assert kv == "f16" and lc._argv_fully_gpu_resident(new_argv, {}), cell
        assert ctx <= new_ctx, cell
        for flag in SAME:
            assert H.flag(new_argv, flag) == H.flag(argv, flag), (cell, flag)
        used.add((strix, "_dspark" in cell, cell.rsplit("_", 1)[-1]))
    for strix in (True, False):
        for draft in (True, False):
            assert {"auto", "one", "ub1024", "c131072"} <= {
                w for s, d, w in used if (s, d) == (strix, draft)
            }
    assert not {w for _s, _d, w in used} & {"on", "q8", "ncmoe"}


def test_every_card_keeps_room_by_the_measured_use(plans, monkeypatch):
    """By those figures each gfx1201 plan with the kernels, longer or not, ends with 256 MiB free or more."""
    models, _off, on = plans
    seen = 0
    for cell in on:
        ctx, _kv, env, argv = _launch(on, cell)
        if "|v100|" in cell or BANDED not in env:
            continue
        _group, model, vram, *_ = cell.split("|")
        # The memory follows from the card; the profiles of this file are not in the harness table.
        card = {**H.cell_from_id(cell), "profile": "r9700_ink_fa128"}
        _vendor, _spec, _total, free = H.fake_gpu(card)
        ub, slots = (
            int(H.flag(argv, f) or d) for f, d in (("--ubatch-size", 512), ("--parallel", 1))
        )
        weights = WEIGHTS[model.removeprefix("inkling2_mini_").removesuffix("_dspark")]
        dspark = H.flag(argv, "--spec-type") == "draft-dspark"
        _plan_mib, took = _took(models, monkeypatch, ctx, ub, slots, dspark, weights)
        assert free - took >= 256, cell
        seen += 1
    assert seen >= 25


def test_windows_keeps_its_launch(plans):
    _models, off, on = plans
    for cell in off:
        if cell.startswith("rocm-win"):
            assert _launch(on, cell) == _launch(off, cell)
            assert _launch(on, cell)[2] == {}


def test_freed_memory_becomes_context(plans):
    """The context may grow by what the kernel frees, no more: the mask and index of the old one over a cell of F16 K/V."""
    _models, off, on = plans
    grew = 0
    for cell in off:
        if not cell.endswith(("_auto", "_one", "_ub1024")) or "ink_hip" not in cell:
            continue
        ctx, kv, _env, _argv = _launch(off, cell)
        new_ctx, _kv, env, argv = _launch(on, cell)
        if not env or kv != "f16":
            continue
        ub = int(H.flag(argv, "--ubatch-size") or 512)
        cell_bytes = 32 * 1024
        assert ctx <= new_ctx <= ctx * (1 + 6 * ub / cell_bytes) + 16384, cell
        grew += new_ctx > ctx
    assert grew >= 8
