# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

# Studio's Auto argv for Qwen4-35B-A3B UD-Q4_K_XL on an RTX 5070 12 GB (1 slot, MTP drafter, spilled MoE).
_QWEN4_12 = (
    "--parallel 1 --flash-attn on --no-context-shift -c 49152 --ubatch-size 1536 --cache-ram 8192 "
    "--fit on --fit-target 512 --spec-type draft-mtp --spec-draft-n-max 1 --load-mode none "
    "--no-mmproj-auto --moe-cache-mib auto --kv-resident 30720"
).split()
_MODEL = "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
_TRIO = {
    "LLAMA_MTP_DRAFT_HEAD_VIEW": "1",
    "LLAMA_MOE_LAYER_MAJOR_PARTIAL": "1",
    "LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB": "224",
}
_MARKERS = (
    *_TRIO,
    "LLAMA_MOE_LAYER_MAJOR_UNION",
    "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB",
)
# The 16 GB pair-batch class (studio-moe-lm-pair-batch); the module value once that branch is in.


def _write_lib(lib, names):
    (lib / "libllama.so.1").write_bytes(b"x\0" + b"".join(n.encode() + b"\0" for n in names))


@pytest.fixture
def lib(tmp_path):
    _write_lib(tmp_path, _MARKERS)
    (tmp_path / "libllama-common.so.1").write_bytes(b"x\0LLAMA_MOE_LAYER_MAJOR_BATCH\0")
    return tmp_path


def _env(
    lib,
    cmd = _QWEN4_12,
    env = None,
    extra_args = None,
    **kw,
):
    args = dict(
        qwen4 = True,
        model_path = _MODEL,
        studio_moe_cache = True,
        gpu_backend = "cuda",
        single_gpu = True,
        total_mib = 12227,
        gpu_sm = 120,
        lib_dir = lib,
        switch_env = {},
        platform = "linux",
    )
    args.update(kw)
    return lc._qwen4_spill_prefill_env({"A": "1"} if env is None else env, cmd, extra_args, **args)


def test_measured_plan_gets_the_trio(lib):
    env = {"A": "1"}
    assert _env(lib, env = env) == {"A": "1", **_TRIO}
    assert env == {"A": "1"}
    # 12 GB class range (5070 at 12227); Studio's -b 2048 or none.
    for total in (11776, 12282, 12288):
        assert _env(lib, total_mib = total) is not None
    assert _env(lib, _QWEN4_12 + ["--batch-size", "2048"]) == {"A": "1", **_TRIO}
    for spec in ("mtp", "draft-mtp,ngram-mod"):
        assert _env(lib, _QWEN4_12 + ["--spec-type", spec]) is not None
    for on in ("1", "on", "auto", ""):
        assert _env(lib, switch_env = {"UNSLOTH_QWEN4_12GB_PAIR_RESERVE": on}) is not None
    assert _env(lib, env = {"LLAMA_MOE_LAYER_MAJOR_LOG": "1"}) is not None
    assert _env(lib, extra_args = ["--temp", "0.6"]) is not None
    assert _env(lib, model_path = "Qwen4-35B-A3B-UD-Q4_K_XL.gguf") is not None


@pytest.mark.parametrize("off", ["0", "off", "false", "no"])
@pytest.mark.parametrize(
    "name", ["UNSLOTH_QWEN4_PAIR_RESERVE", "UNSLOTH_QWEN4_12GB_PAIR_RESERVE", "UNSLOTH_MOE_GROUPS"]
)
def test_kill_switch(lib, name, off):
    assert _env(lib, switch_env = {name: off}) is None


def test_kill_switch_reads_process_env(lib, monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_GROUPS", raising = False)
    for name in ("UNSLOTH_QWEN4_PAIR_RESERVE", "UNSLOTH_QWEN4_12GB_PAIR_RESERVE"):
        monkeypatch.setenv(name, "0")
        assert _env(lib, switch_env = None) is None
        monkeypatch.delenv(name)
    assert _env(lib, switch_env = None) is not None
    # UNSLOTH_MOE_LM_PAIR_BATCH only switches the 16 GB BATCH=2048 rule.
    assert _env(lib, switch_env = {"UNSLOTH_MOE_LM_PAIR_BATCH": "0"}) is not None


@pytest.mark.parametrize(
    "env",
    [
        {"LLAMA_MTP_DRAFT_HEAD_VIEW": "0"},
        {"LLAMA_MTP_DRAFT_HEAD_VIEW": "1"},
        {"LLAMA_MTP_VERIFY_KV": "1"},
        {"LLAMA_MOE_LAYER_MAJOR_PARTIAL": "0"},
        {"LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB": "600"},
        {"LLAMA_MOE_LAYER_MAJOR_BATCH": "2048"},
        {"LLAMA_MOE_LAYER_MAJOR": "0"},
        {"LLAMA_MOE_LAYER_MAJOR_SERVER": "0"},
        {"LLAMA_ARG_BATCH": "4096"},
        {"LLAMA_ARG_UBATCH": "1024"},
    ],
)
def test_user_env_wins(lib, env):
    assert _env(lib, env = env) is None


@pytest.mark.parametrize(
    "extra",
    [
        ["-b", "2048"],
        ["--batch-size", "4096"],
        ["--batch-size=1024"],
        ["-ub", "1536"],
        ["--ubatch-size=1024"],
    ],
)
def test_user_batch_flags_win(lib, extra):
    assert _env(lib, _QWEN4_12 + extra, extra_args = extra) is None


@pytest.mark.parametrize("missing", _MARKERS)
def test_build_without_a_marker_unchanged(lib, missing):
    _write_lib(lib, [m for m in _MARKERS if m != missing])
    assert _env(lib) is None
    # A longer name that only starts with the marker does not count.
    _write_lib(lib, [m if m != missing else m + "_X" for m in _MARKERS])
    assert _env(lib) is None


@pytest.mark.parametrize(
    "kw",
    [
        dict(total_mib = 10240),  # 10 GB 3080 (the -ub 1024 class)
        dict(total_mib = 11264),  # 11 GB 2080 Ti
        dict(total_mib = 15360),  # 15 GB T4
        dict(total_mib = 15999),
        dict(total_mib = 16897),
        dict(total_mib = 24564),
        dict(total_mib = None),
        dict(gpu_sm = 89),  # 4070 12 GB, not timed
        dict(gpu_sm = 86),  # 3060 12 GB, not timed
        dict(gpu_sm = None),  # unknown SM fails closed
        dict(gpu_backend = "rocm"),
        dict(gpu_backend = "vulkan"),
        dict(gpu_backend = "metal"),
        dict(single_gpu = False),  # multi-GPU
        dict(qwen4 = False),  # Gemma-4 and every other model
        dict(model_path = "/m/Qwen4-35B-A3B-UD-IQ3_XXS.gguf"),
        dict(model_path = "/m/Qwen4-35B-A3B-UD-Q3_K_XL.gguf"),
        dict(model_path = "/m/Qwen4-35B-A3B-Q4_K_M.gguf"),
        dict(model_path = "/m/Qwen4-122B-A10B-UD-Q4_K_XL.gguf"),
        dict(model_path = None),
        dict(studio_moe_cache = False),  # resident plan, or a user's own --moe-cache-mib
        dict(platform = "win32"),
        dict(platform = "darwin"),
        dict(lib_dir = None),
    ],
)
def test_unmeasured_launches_unchanged(lib, kw):
    assert _env(lib, **kw) is None


@pytest.mark.parametrize(
    "cmd",
    [
        [a for a in _QWEN4_12 if a not in ("--moe-cache-mib", "auto")],
        _QWEN4_12 + ["--moe-cache-mib", "0"],
        _QWEN4_12 + ["--ubatch-size", "512"],
        _QWEN4_12 + ["--ubatch-size", "1024"],
        _QWEN4_12 + ["--ubatch-size", "2048"],
        _QWEN4_12 + ["--batch-size", "4096"],
        _QWEN4_12 + ["--batch-size", "3072"],
        [a for a in _QWEN4_12 if a not in ("--ubatch-size", "1536")],
        _QWEN4_12 + ["--spec-type", "none"],
        _QWEN4_12 + ["--spec-type", "ngram-mod"],
        [a for a in _QWEN4_12 if a not in ("--spec-type", "draft-mtp")],
        _QWEN4_12 + ["--batch-size"],
    ],
)
def test_plans_the_rule_does_not_cover(lib, cmd):
    assert _env(lib, cmd) is None


def test_vram_classes_are_disjoint():
    ranges = sorted(e["vram_mib"] for e in lc._QWEN4_SPILL_PREFILL_CLASSES)
    for (_, hi), (lo, _) in zip(ranges, ranges[1:]):
        assert hi < lo
    assert lc._qwen4_spill_prefill_class(10240) is None  # the 10 GB -ub 1024 class
    assert lc._qwen4_spill_prefill_class(12227)["ubatch"] == 1536
    sixteen = lc._qwen4_spill_prefill_class(16380)
    assert tuple(sixteen["vram_mib"]) == tuple(lc._LM_PAIR_VRAM_MIB)
    assert sixteen["ubatch"] == lc._LM_PAIR_UBATCH and sixteen["batch"] == 2 * lc._LM_PAIR_UBATCH
    for entry in lc._QWEN4_SPILL_PREFILL_CLASSES:
        assert all(k.startswith(("LLAMA_MOE_LAYER_MAJOR_", "LLAMA_MTP_")) for k in entry["env"])


# Studio's Auto plan for Qwen4-35B-A3B UD-Q4_K_XL on an RTX 4060 Ti 16 GB (#23901's measured argv).
_QWEN4_16 = (
    "--parallel 2 --flash-attn on -c 65536 --batch-size 2048 --ubatch-size 1024 --fit on --fit-target 512 "
    "--spec-type draft-mtp --spec-draft-n-max 2 --load-mode none --moe-cache-mib auto"
).split()


def _pair(
    env,
    lib,
    cmd = _QWEN4_16,
    switch_env = None,
    **kw,
):
    args = dict(
        qwen4 = True,
        studio_moe_cache = True,
        gpu_backend = "cuda",
        single_gpu = True,
        total_mib = 16380,
        lib_dir = lib,
        switch_env = switch_env or {},
        platform = "linux",
    )
    args.update(kw)
    return lc._moe_lm_pair_batch_env(env, cmd, None, **args)


def _launch16(
    lib,
    switch_env = None,
    **kw,
):
    """The two rules in spawn order: the trio, then the BATCH=2048 pair rule on what it left."""
    sw = switch_env or {}
    env = {"A": "1"}
    trio = _env(lib, _QWEN4_16, env = env, total_mib = 16380, gpu_sm = 89, switch_env = sw, **kw)
    env = trio if trio is not None else env
    pair = _pair(env, lib, switch_env = sw)
    return pair if pair is not None else env


def test_16gb_trio_replaces_the_pair_batch_rule(lib):
    # Any SM, any Qwen4 quant, n_batch left at the library value (no LLAMA_MOE_LAYER_MAJOR_BATCH).
    assert _launch16(lib) == {"A": "1", **_TRIO}
    for total in (16000, 16311, 16896):
        assert _env(lib, _QWEN4_16, total_mib = total, gpu_sm = 120) == {"A": "1", **_TRIO}
    for sm in (86, 89, 120, None):
        assert _env(lib, _QWEN4_16, total_mib = 16380, gpu_sm = sm) is not None
    assert (
        _env(lib, _QWEN4_16, total_mib = 16380, model_path = "/m/Qwen4-35B-A3B-UD-IQ3_XXS.gguf")
        is not None
    )
    for cmd in (
        _QWEN4_12,
        _QWEN4_16 + ["--ubatch-size", "1536"],
        _QWEN4_16 + ["--batch-size", "4096"],
    ):
        assert _env(lib, cmd, total_mib = 16380) is None
    assert _env(lib, _QWEN4_16, total_mib = 16380, qwen4 = False) is None
    # The 12 GB plan on a 12 GB card is not changed by the 16 GB row, and vice versa.
    assert _env(lib, _QWEN4_16) is None


def test_16gb_pair_rule_is_the_fallback(lib):
    batch2048 = {"A": "1", "LLAMA_MOE_LAYER_MAJOR_BATCH": "2048"}
    # Trio switched off: #23901 behaviour returns.
    for name in ("UNSLOTH_QWEN4_PAIR_RESERVE",):
        assert _launch16(lib, switch_env = {name: "0"}) == batch2048
    # The 12 GB alias only switches the 12 GB row.
    assert _launch16(lib, switch_env = {"UNSLOTH_QWEN4_12GB_PAIR_RESERVE": "0"}) == {
        "A": "1",
        **_TRIO,
    }
    # UNSLOTH_MOE_LM_PAIR_BATCH=0 only switches the BATCH=2048 rule.
    assert _launch16(lib, switch_env = {"UNSLOTH_MOE_LM_PAIR_BATCH": "0"}) == {"A": "1", **_TRIO}
    assert _launch16(
        lib, switch_env = {"UNSLOTH_MOE_LM_PAIR_BATCH": "0", "UNSLOTH_QWEN4_PAIR_RESERVE": "0"}
    ) == {"A": "1"}
    # A build with the layer-major BATCH marker but without the trio's markers.
    for missing in _MARKERS:
        if missing == "LLAMA_MOE_LAYER_MAJOR_UNION":
            continue  # the pair rule needs the union too
        _write_lib(lib, [m for m in _MARKERS if m != missing])
        assert _launch16(lib) == batch2048
    _write_lib(lib, ["LLAMA_MOE_LAYER_MAJOR_UNION"])
    assert _launch16(lib) == batch2048
    # UNSLOTH_MOE_GROUPS=0 keeps the library default for both.
    _write_lib(lib, _MARKERS)
    assert _launch16(lib, switch_env = {"UNSLOTH_MOE_GROUPS": "0"}) == {"A": "1"}


def test_never_stacks_with_the_gemma_rule(lib):
    out = _env(lib)
    assert (
        lc._moe_layer_major_batch_env(
            out,
            _QWEN4_12,
            family = True,
            gpu_backend = "cuda",
            single_gpu = True,
            total_mib = 12227,
            available_mib = 60000,
            model_mib = 20000,
            lib_dir = lib,
            switch_env = {},
        )
        is None
    )
    assert _pair(out, lib, _QWEN4_12, total_mib = 12227) is None


def test_spawn_site_gates_and_order():
    src = Path(lc.__file__).read_text(encoding = "utf-8")
    small = src.index("_small_env := _qwen4_spill_prefill_env(")
    gemma = src.index("_lm_env := _moe_layer_major_batch_env(")
    pair = src.index("_pair_env := _moe_lm_pair_batch_env(")
    pins = src.index("else _cuda_pin_env(\n                                run_cmd,")
    assert small < gemma < pair < pins
    site = src[src.rindex("if (", 0, small) : small + 1200]
    for gate in (
        "not label",
        "not _spawn_attempt",
        "not _spawn_cpu_only",
        "not _user_named_batch",
        "_placed_by_fitter",
        "qwen4 = self._is_qwen4_model(model_path)",
        "model_path = model_path",
        "gpu_sm = self._single_cuda_gpu_sm(_detected_gpus[0][0])",
        'getattr(self, "_moe_cache_flags", None)',
        "single_gpu = _fit_devices == 1 and len(_detected_gpus) == 1",
        "extra_args,",
    ):
        assert gate in site, gate


_QWEN4_24 = (
    "--parallel 2 --flash-attn on --no-context-shift -c 152576 --ubatch-size 2048 --cache-ram 8672 --fit on "
    "--fit-target 736 --model-draft /m/dflash-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-dflash "
    "--spec-draft-n-max 3 --spec-draft-n-ubatch 64 --load-mode none --no-mmproj-auto --moe-cache-mib auto"
).split()
_RESERVE_24 = {"LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB": "448"}
_MARKERS_24 = ("LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB", "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB")


def _env24(
    lib,
    cmd = _QWEN4_24,
    **kw,
):
    args = dict(total_mib = 24564, gpu_sm = 89)
    args.update(kw)
    return _env(lib, cmd, **args)


def test_24gb_dflash_plan_gets_the_reserve(lib):
    env = {"A": "1"}
    assert _env24(lib, env = env) == {"A": "1", **_RESERVE_24}
    assert env == {"A": "1"}
    for total in (24064, 24564, 24576, 25088):
        assert _env24(lib, total_mib = total) == {"A": "1", **_RESERVE_24}
    for sm in (86, 89, 120, None):
        assert _env24(lib, gpu_sm = sm) is not None
    assert _env24(lib, _QWEN4_24 + ["--batch-size", "2048"]) == {"A": "1", **_RESERVE_24}
    for spec in ("dflash", "draft-dflash2", "draft-dflash,ngram-mod"):
        assert _env24(lib, _QWEN4_24 + ["--spec-type", spec]) is not None
    for on in ("1", "on", "auto", ""):
        assert _env24(lib, switch_env = {"UNSLOTH_QWEN4_24G_LM_RESERVE": on}) is not None
    assert _env24(lib, env = {"LLAMA_MOE_LAYER_MAJOR_LOG": "1"}) is not None
    assert _env24(lib, extra_args = ["--temp", "0.6"]) is not None


@pytest.mark.parametrize("off", ["0", "off", "false", "no"])
@pytest.mark.parametrize(
    "name", ["UNSLOTH_QWEN4_24G_LM_RESERVE", "UNSLOTH_QWEN4_PAIR_RESERVE", "UNSLOTH_MOE_GROUPS"]
)
def test_24gb_kill_switch(lib, name, off):
    assert _env24(lib, switch_env = {name: off}) is None


def test_24gb_kill_switch_reads_process_env(lib, monkeypatch):
    for name in ("UNSLOTH_MOE_GROUPS", "UNSLOTH_QWEN4_PAIR_RESERVE"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_QWEN4_24G_LM_RESERVE", "0")
    assert _env24(lib, switch_env = None) is None
    assert _env(lib, switch_env = None) == {"A": "1", **_TRIO}
    assert _env(lib, _QWEN4_16, total_mib = 16380, switch_env = None) == {"A": "1", **_TRIO}
    monkeypatch.delenv("UNSLOTH_QWEN4_24G_LM_RESERVE")
    assert _env24(lib, switch_env = None) is not None
    assert _env24(lib, switch_env = {"UNSLOTH_QWEN4_12GB_PAIR_RESERVE": "0"}) is not None


@pytest.mark.parametrize(
    "env",
    [
        {"LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB": "448"},
        {"LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB": "0"},
        {"LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB": "auto"},
        {"LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB": "256"},
        {"LLAMA_MOE_LAYER_MAJOR_PARTIAL": "1"},
        {"LLAMA_MOE_LAYER_MAJOR_BATCH": "4096"},
        {"LLAMA_MOE_LAYER_MAJOR": "0"},
        {"LLAMA_MOE_LAYER_MAJOR_SERVER": "0"},
        {"LLAMA_MOE_LAYER_MAJOR_RESPLIT": "0"},
        {"LLAMA_MTP_DRAFT_HEAD_VIEW": "1"},
        {"LLAMA_ARG_BATCH": "4096"},
        {"LLAMA_ARG_UBATCH": "2048"},
    ],
)
def test_24gb_user_env_wins(lib, env):
    assert _env24(lib, env = dict(env)) is None


@pytest.mark.parametrize(
    "extra", [["-b", "4096"], ["--batch-size=2048"], ["-ub", "2048"], ["--ubatch-size=1536"]]
)
def test_24gb_user_batch_flags_win(lib, extra):
    assert _env24(lib, _QWEN4_24 + extra, extra_args = extra) is None


@pytest.mark.parametrize("missing", _MARKERS_24)
def test_24gb_build_without_a_marker_unchanged(lib, missing):
    _write_lib(lib, [m for m in _MARKERS if m != missing])
    assert _env24(lib) is None
    _write_lib(lib, [m if m != missing else m + "_X" for m in _MARKERS])
    assert _env24(lib) is None


def test_24gb_needs_the_post_fit_batch_raise(lib):
    (lib / "libllama-common.so.1").write_bytes(b"x\0LLAMA_MOE_LAYER_MAJOR_BATCH_X\0")
    assert _env24(lib) is None
    (lib / "libllama-common.so.1").unlink()
    assert _env24(lib) is None
    assert _env(lib) == {"A": "1", **_TRIO}


def test_24gb_needs_only_its_own_markers(lib):
    _write_lib(lib, _MARKERS_24)
    assert _env24(lib) == {"A": "1", **_RESERVE_24}
    assert _env(lib) is None


@pytest.mark.parametrize(
    "kw",
    [
        dict(total_mib = 23552),
        dict(total_mib = 24063),
        dict(total_mib = 25089),
        dict(total_mib = 32607),
        dict(total_mib = 16380),
        dict(total_mib = 12227),
        dict(total_mib = None),
        dict(gpu_backend = "rocm"),
        dict(gpu_backend = "vulkan"),
        dict(single_gpu = False),
        dict(qwen4 = False),
        dict(model_path = "/m/Qwen4-35B-A3B-UD-IQ3_XXS.gguf"),
        dict(model_path = "/m/Qwen4-35B-A3B-Q4_K_M.gguf"),
        dict(model_path = "/m/Qwen4-122B-A10B-UD-Q4_K_XL.gguf"),
        dict(model_path = None),
        dict(studio_moe_cache = False),
        dict(platform = "win32"),
        dict(platform = "darwin"),
        dict(lib_dir = None),
    ],
)
def test_24gb_unmeasured_launches_unchanged(lib, kw):
    assert _env24(lib, **kw) is None


def _set(cmd, flag, value):
    out = list(cmd)
    out[out.index(flag) + 1] = value
    return out


@pytest.mark.parametrize(
    "cmd",
    [
        _set(_set(_QWEN4_24, "--parallel", "4"), "--ubatch-size", "1536"),
        _set(_QWEN4_24, "--ubatch-size", "1536"),
        _set(_QWEN4_24, "--ubatch-size", "1536") + ["--batch-size", "2048"],
        _set(_QWEN4_24, "--ubatch-size", "1024"),
        [a for a in _QWEN4_24 if a not in ("--ubatch-size", "2048")],
        _QWEN4_24 + ["--batch-size", "4096"],
        _set(_QWEN4_24, "--spec-type", "draft-mtp"),
        _set(_QWEN4_24, "--spec-type", "none"),
        _set(_QWEN4_24, "--spec-type", "ngram-mod"),
        [a for a in _QWEN4_24 if a not in ("--spec-type", "draft-dflash")],
        [a for a in _QWEN4_24 if a not in ("--moe-cache-mib", "auto")],
        _QWEN4_24 + ["--moe-cache-mib", "0"],
        _QWEN4_24 + ["--batch-size"],
    ],
)
def test_24gb_plans_the_rule_does_not_cover(lib, cmd):
    assert _env24(lib, cmd) is None


def test_24gb_row_leaves_the_12_16gb_trio_alone():
    rows = {e["vram_mib"]: e for e in lc._QWEN4_SPILL_PREFILL_CLASSES}
    twelve, sixteen = rows[(11776, 12288)], rows[(16000, 16896)]
    for row in (twelve, sixteen):
        assert row["env"] == _TRIO and row.get("spec", "mtp") == "mtp"
        assert tuple(row["markers"]) == (
            "LLAMA_MOE_LAYER_MAJOR_UNION",
            "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB",
        )
        assert not row.get("common_markers")
    assert twelve["switches"] == ("UNSLOTH_QWEN4_12GB_PAIR_RESERVE",) and sixteen["switches"] == ()
    t24 = lc._qwen4_spill_prefill_class(24564)
    assert t24["env"] == _RESERVE_24 and t24["ubatch"] == 2048 and t24["spec"] == "dflash"
    assert t24["switches"] == ("UNSLOTH_QWEN4_24G_LM_RESERVE",)


def test_24gb_never_stacks_with_the_other_rules(lib):
    out = _env24(lib)
    assert (
        lc._moe_layer_major_batch_env(
            out,
            _QWEN4_24,
            family = True,
            gpu_backend = "cuda",
            single_gpu = True,
            total_mib = 24564,
            available_mib = 60000,
            model_mib = 20000,
            lib_dir = lib,
            switch_env = {},
        )
        is None
    )
    assert _pair(out, lib, _QWEN4_24, total_mib = 24564) is None
    assert _env24(lib, env = {"A": "1"}) == out


def _add_auto_marker(lib, text = b"layer-major reserve auto v2"):
    path = lib / "libllama.so.1"
    path.write_bytes(path.read_bytes() + text + b"\0")


def test_24gb_reserve_stands_down_when_libllama_sizes_it(lib):
    assert _env24(lib) == {"A": "1", **_RESERVE_24}
    # The marker may sit inside a longer log string.
    _add_auto_marker(lib, b"llama: layer-major reserve auto v2: need %zu MiB")
    assert _env24(lib) is None
    for unset in (
        {},
        {"UNSLOTH_QWEN4_24G_LM_RESERVE": ""},
        {"UNSLOTH_QWEN4_24G_LM_RESERVE": "auto"},
    ):
        assert _env24(lib, switch_env = unset) is None
    for on in ("1", "on", "force"):
        assert _env24(lib, switch_env = {"UNSLOTH_QWEN4_24G_LM_RESERVE": on}) == {
            "A": "1",
            **_RESERVE_24,
        }
    for off in ("0", "off"):
        assert _env24(lib, switch_env = {"UNSLOTH_QWEN4_24G_LM_RESERVE": off}) is None
    # Other off switches still win over the keep switch.
    assert (
        _env24(
            lib,
            switch_env = {"UNSLOTH_QWEN4_24G_LM_RESERVE": "1", "UNSLOTH_MOE_GROUPS": "0"},
        )
        is None
    )
    # A user reserve is left alone either way.
    user = {"LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB": "300"}
    assert _env24(lib, env = user) is None
    assert _env24(lib, env = user, switch_env = {"UNSLOTH_QWEN4_24G_LM_RESERVE": "1"}) is None


def test_24gb_auto_marker_reads_process_env(lib, monkeypatch):
    for name in ("UNSLOTH_MOE_GROUPS", "UNSLOTH_QWEN4_PAIR_RESERVE"):
        monkeypatch.delenv(name, raising = False)
    _add_auto_marker(lib)
    monkeypatch.delenv("UNSLOTH_QWEN4_24G_LM_RESERVE", raising = False)
    assert _env24(lib, switch_env = None) is None
    monkeypatch.setenv("UNSLOTH_QWEN4_24G_LM_RESERVE", "1")
    assert _env24(lib, switch_env = None) == {"A": "1", **_RESERVE_24}


def test_auto_marker_leaves_12_and_16gb_classes(lib):
    _add_auto_marker(lib)
    assert _env(lib) == {"A": "1", **_TRIO}
    assert _env(lib, _QWEN4_16, total_mib = 16380) == {"A": "1", **_TRIO}
