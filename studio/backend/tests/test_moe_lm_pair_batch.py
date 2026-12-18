# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

# Studio's Auto plan for Qwen4-35B-A3B UD-Q4_K_XL on an RTX 4060 Ti 16 GB (2 slots, MTP drafter, spilled MoE).
_QWEN4_16 = (
    "--parallel 2 --flash-attn on -c 65536 --batch-size 2048 --ubatch-size 1024 --fit on --fit-target 512 "
    "--spec-type draft-mtp --spec-draft-n-max 2 --load-mode none --moe-cache-mib auto"
).split()
_GEMMA_16 = (
    "--parallel 2 --flash-attn on -c 163072 --ubatch-size 2048 --fit on --fit-target 512 "
    "--kv-unified --spec-type draft-mtp --spec-draft-n-max 2 --load-mode none --moe-cache-mib auto"
).split()


@pytest.fixture
def lib(tmp_path):
    (tmp_path / "libllama.so.1").write_bytes(b"x\0LLAMA_MOE_LAYER_MAJOR_UNION\0")
    (tmp_path / "libllama-common.so.1").write_bytes(b"x\0LLAMA_MOE_LAYER_MAJOR_BATCH\0")
    return tmp_path


def _env(
    lib,
    cmd = _QWEN4_16,
    env = None,
    extra_args = None,
    **kw,
):
    args = dict(
        qwen4 = True,
        studio_moe_cache = True,
        gpu_backend = "cuda",
        single_gpu = True,
        total_mib = 16380,
        lib_dir = lib,
        switch_env = {},
        platform = "linux",
    )
    args.update(kw)
    return lc._moe_lm_pair_batch_env({"A": "1"} if env is None else env, cmd, extra_args, **args)


def test_measured_plan_gets_pairs(lib):
    env = {"A": "1"}
    assert _env(lib, env = env) == {"A": "1", "LLAMA_MOE_LAYER_MAJOR_BATCH": "2048"}
    assert env == {"A": "1"}
    # 16 GB class: 4060 Ti / 4080 (16380), 5060 Ti (16311); without -b llama.cpp's default 2048 holds.
    assert _env(lib, total_mib = 16311) is not None
    no_b = [a for a in _QWEN4_16 if a not in ("--batch-size", "2048")]
    assert _env(lib, no_b)["LLAMA_MOE_LAYER_MAJOR_BATCH"] == "2048"
    for spec in ("mtp", "draft-mtp,ngram-mod"):
        assert _env(lib, _QWEN4_16 + ["--spec-type", spec]) is not None
    for on in ("1", "on", "auto", ""):
        assert _env(lib, switch_env = {"UNSLOTH_MOE_LM_PAIR_BATCH": on}) is not None
    assert _env(lib, env = {"LLAMA_MOE_LAYER_MAJOR_LOG": "1"}) is not None
    assert _env(lib, extra_args = ["--temp", "0.6"]) is not None


@pytest.mark.parametrize("off", ["0", "off", "false", "no"])
@pytest.mark.parametrize("name", ["UNSLOTH_MOE_LM_PAIR_BATCH", "UNSLOTH_MOE_GROUPS"])
def test_kill_switch(lib, name, off):
    assert _env(lib, switch_env = {name: off}) is None


def test_kill_switch_reads_process_env(lib, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_LM_PAIR_BATCH", "0")
    assert _env(lib, switch_env = None) is None
    monkeypatch.delenv("UNSLOTH_MOE_LM_PAIR_BATCH")
    monkeypatch.delenv("UNSLOTH_MOE_GROUPS", raising = False)
    assert _env(lib, switch_env = None) is not None


@pytest.mark.parametrize(
    "env",
    [
        {"LLAMA_MOE_LAYER_MAJOR_BATCH": "4096"},
        {"LLAMA_MOE_LAYER_MAJOR_BATCH": "0"},
        {"LLAMA_MOE_LAYER_MAJOR": "0"},
        {"LLAMA_MOE_LAYER_MAJOR_SERVER": "0"},
        {"LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB": "600"},
        {"LLAMA_ARG_BATCH": "4096"},
        {"LLAMA_ARG_UBATCH": "512"},
    ],
)
def test_user_env_wins(lib, env):
    assert _env(lib, env = env) is None


@pytest.mark.parametrize(
    "extra",
    [
        ["-b", "4096"],
        ["--batch-size", "4096"],
        ["--batch-size=1024"],
        ["--batch_size", "2048"],
        ["-ub", "1024"],
        ["--ubatch-size=1024"],
    ],
)
def test_user_batch_flags_win(lib, extra):
    assert _env(lib, _QWEN4_16 + extra, extra_args = extra) is None


@pytest.mark.parametrize(
    "kw",
    [
        dict(total_mib = 12282),  # 12 GB
        dict(total_mib = 15360),  # 15 GB T4
        dict(total_mib = 24564),  # 24 GB
        dict(total_mib = None),
        dict(gpu_backend = "rocm"),  # AMD, same VRAM
        dict(gpu_backend = "vulkan"),
        dict(gpu_backend = "metal"),
        dict(single_gpu = False),  # multi-GPU
        dict(qwen4 = False),  # Gemma-4 and every other model
        dict(studio_moe_cache = False),  # resident plan, or a user's own --moe-cache-mib
        dict(platform = "win32"),
        dict(lib_dir = None),
    ],
)
def test_unmeasured_launches_unchanged(lib, kw):
    assert _env(lib, **kw) is None


@pytest.mark.parametrize(
    "cmd",
    [
        [a for a in _QWEN4_16 if a not in ("--moe-cache-mib", "auto")],
        _QWEN4_16 + ["--moe-cache-mib", "0"],
        _QWEN4_16 + ["--ubatch-size", "512"],
        _QWEN4_16 + ["--ubatch-size", "1536"],
        _QWEN4_16 + ["--ubatch-size", "2048"],
        _QWEN4_16 + ["--batch-size", "4096"],
        _QWEN4_16 + ["--batch-size", "1024"],
        _QWEN4_16 + ["--spec-type", "none"],
        _QWEN4_16 + ["--spec-type", "ngram-mod"],
        [a for a in _QWEN4_16 if a not in ("--spec-type", "draft-mtp")],
        _QWEN4_16 + ["--batch-size"],
    ],
)
def test_plans_the_rule_does_not_cover(lib, cmd):
    assert _env(lib, cmd) is None


def test_build_without_the_layer_major_pin_unchanged(lib):
    (lib / "libllama-common.so.1").write_bytes(b"x\0")
    assert _env(lib) is None
    (lib / "libllama-common.so.1").write_bytes(b"x\0LLAMA_MOE_LAYER_MAJOR_BATCH\0")
    (lib / "libllama.so.1").write_bytes(b"x\0")
    assert _env(lib) is None
    (lib / "libllama.so.1").write_bytes(
        b"x\0LLAMA_MOE_LAYER_MAJOR_BATCH_SUFFIX\0LLAMA_MOE_LAYER_MAJOR_UNION\0"
    )
    (lib / "libllama-common.so.1").write_bytes(b"x\0LLAMA_MOE_LAYER_MAJOR_BATCH_X\0")
    assert _env(lib) is None


def test_gemma_rule_keeps_its_value(lib):
    # The Gemma-4 group rule is unchanged, and its value wins when it already set the batch.
    gemma = lc._moe_layer_major_batch_env(
        {"A": "1"},
        _GEMMA_16,
        family = True,
        gpu_backend = "cuda",
        single_gpu = True,
        total_mib = 16311,
        available_mib = 60000,
        model_mib = 16223,
        lib_dir = lib,
        switch_env = {},
    )
    assert gemma == {"A": "1", "LLAMA_MOE_LAYER_MAJOR_BATCH": "8192"}
    assert _env(lib, _GEMMA_16, qwen4 = False) is None
    # Studio's Gemma launch env on a 16 GB 4060 Ti (#23786: -ub 2048, no -b) stays exactly as it was,
    # even if the model check were to pass.
    studio_gemma = {"LLAMA_MOE_LAYER_MAJOR_BATCH": "8192", "LLAMA_MOE_CACHE_GEMMA_DMA": "1"}
    for qwen4 in (False, True):
        assert _env(lib, _GEMMA_16, env = studio_gemma, qwen4 = qwen4) is None
        assert _env(lib, env = studio_gemma, qwen4 = qwen4) is None
    assert studio_gemma["LLAMA_MOE_LAYER_MAJOR_BATCH"] == "8192"
    assert _env(lib, env = gemma) is None
    # The Qwen4 rule never makes the Gemma rule fire on a Qwen4 launch either.
    assert (
        lc._moe_layer_major_batch_env(
            {"A": "1"},
            _QWEN4_16,
            family = False,
            gpu_backend = "cuda",
            single_gpu = True,
            total_mib = 16380,
            available_mib = 60000,
            model_mib = 20000,
            lib_dir = lib,
            switch_env = {},
        )
        is None
    )


def test_spawn_site_runs_after_the_gemma_rule():
    src = Path(lc.__file__).read_text(encoding = "utf-8")
    gemma = src.index("_lm_env := _moe_layer_major_batch_env(")
    pair = src.index("_pair_env := _moe_lm_pair_batch_env(")
    pins = src.index("else _cuda_pin_env(\n                                run_cmd,")
    assert gemma < pair < pins
    site = src[src.rindex("if (", 0, pair) : pair + 1200]
    for gate in (
        "not label",
        "not _spawn_attempt",
        "not _spawn_cpu_only",
        "not _user_named_batch",
        "_placed_by_fitter",
        "qwen4 = self._is_qwen4_model(model_path)",
        'getattr(self, "_moe_cache_flags", None)',
        "single_gpu = _fit_devices == 1 and len(_detected_gpus) == 1",
        "extra_args,",
    ):
        assert gate in site, gate
