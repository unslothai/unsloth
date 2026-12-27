# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The code behind the stored INT8 kernel choices, one digest per name, so that a test can say which one moved."""

import hashlib
import importlib

ADVICE = (
    "Shipped tables (int8_cutlass_preraced) and the choices stored on users' PCs are keyed on this code: after this "
    "edit the first INT8 load times its kernels again. Put the change into a caller outside the listed names. If the "
    "edit has to change a verdict, time every shipped card again, export its table and paste the new values here."
)
RACE = {
    "diffusion_int8_gemm": """
        _kernels=eeca8d _launch=4805c6 _prefetch_fix_key=aecaf5 reference=c4f3be
        _launch_or_ref=e56db8 tile_for=00f766 _aligned=a8b151 _cutlass_tile=2ebf77
        _cutlass_plan=140ab9 _live_row_race=5d3f3f _huge_race_fits=8fe784
        _HUGE_RACE_HEADROOM=224f9a _CUT_LARGE_M=1ca7cd _CUT_SKIPPED=f19fdb
        _SHAPE_MIN_M=bb7d3c _MIN_ROWS=3fba1b tie_operands=025408 _payload=e55d4f
        _xs_dtype=50713a _act_quant_v1=dc898f _act_quant_v2=50d86c _cut_key=bef02b
        cutlass_wanted=96d7e8 int8_gemm_mode=2a14f6 _note_rows=41af23 _rows_cache_key=0d7726
        _cut_cache_path=54ca96 _cut_cache_read=a7136f _cut_cache_write=d924ae
        _CUT_UNSEEN=6c149d _CUT_HUGE_M=2a1c13 _huge_waits=a26362 _keep_rows=8c601b
        _huge_unit_run=d06481
    """,
    "diffusion_int8_cutlass": """
        ABI_VERSION=8a29ef _bind=63d575 _MARGIN=25512f _RACE_M=79ed19 _RACE_M_HUGE=662a61
        _HUGE_M=aab34c _LARGE_M=29999b ROW_BUCKET=03a33b _MAX_ROW_RACES=f541b3
        live_race_enabled=db7408 row_bucket=2707ac large_points=cb71a3 race_points=753b32
        slot=13d672 large_slots=a939f1 family=0d5407 out_dtype_for=c74156 _kind=43961e
        EPI_TORCHAO=8e6d5b EPI_NATIVE=2b0444 has_kernel=ae7e8f eligible=1bf13e launch=03502e
        reference=0d8d23 reference_native=121776 _SUSTAIN_S=e1aab2 sustained_for=c5fc17
        _CLOCK_DRIFT=2a5b26 sustained_decides=30f129 _QUICK_WIN=ae2cce
        quick_race_enabled=231b96 quick_on=69f296 quick_decides=3da2da
        _CLOCK_PROBE_NK=005aa1 _clock_key=380c6f clock_stable=d247ec _clock_note=b865c9
        time_sustained_us=6fda97 time_us=80aa4b race=771e76 paired_enabled=d64ca5
        paired_for=199468 PAIRED_ROW_FAMILIES=febb99 paired_rows=38e31a
        paired_cost_us=a44653 _FILL_TIE=e4e6e7 last_tile_fill=63c2dc pick=98fcf2
        _NATIVE_LARGE_M=0b7d30 native_prepare=f02557 _NATIVE_RACE_M=0c31b1
        native_served_kind=957444 _native_today=604f93 native_mm=7364b2 tiles=7d6de9
        _PROBE_SHAPES=5c048b _scale_dtypes=836aef _probe_tile=00c65e _is_oom=4dff01
        probed_tiles=04fceb mode=b91dc2 fill_ties_enabled=9e3aa4 huge_race_enabled=6d88ad
        row_race_enabled=c580d3 sustained_mode=c5e8a8 _native_cache_key=f83a54
        _native_cache_get=c07646 _native_cache_put=576e8f
    """,
    "diffusion_triton_prefetch": """
        _TRITON_PREFETCH_SALT=00a8bb
    """,
}
STEP = {
    "diffusion_int8_gemm": """
        _STEP_ROUND_CALLS=b9e111 _step_mix=2e498a _step_reps=c657d1 _step_sig=77ba17
        _step_operands=91bbd1 _step_pair=a96f16 _step_apply=bf675a
    """,
    "diffusion_int8_cutlass": """
        _STEP_SETTLE_S=e87b78 _STEP_MEASURE_S=44a91a _STEP_PAIRS=d55540 _STEP_UNIT_S=0e00df
        _STEP_YIELDS=43d8f0 _STEP_VETO=f7e07b time_round_us=631141 step_verdict=24ebd8
    """,
}


def moved(code, sources: dict, known: dict) -> list[str]:
    """``module.name=digest`` of every name whose parsed code is not the recorded one; ``code`` is g8._code."""
    out = []
    for module, names in sources.items():
        path = importlib.import_module(f"core.inference.{module}").__file__
        was = dict(pair.split("=") for pair in known.get(module, "").split())
        now = {n: hashlib.sha256(code(path, (n,)).encode()).hexdigest()[:6] for n in names}
        out += [f"{module}.{n}={d}" for n, d in now.items() if was.get(n) != d]
        out += [f"{module}.{n} is gone" for n in was if n not in now]
    return out
