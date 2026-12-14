# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Default-on CUDA pin for resident sm_120 Gemma-4 MTP: GGML_CUDA_MMVQ_F32_ACT=1."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

MMVQ_F32 = {"GGML_CUDA_MMVQ_F32_ACT": "1"}
KEYS = tuple(MMVQ_F32)
PINNED = None


def _build(lib_dir, libs):
    lib_dir.mkdir(parents = True, exist_ok = True)
    for name, keys in libs.items():
        (lib_dir / name).write_bytes(b"x\0" + b"".join(k.encode() + b"\0" for k in keys))
    return lib_dir


@pytest.fixture(scope = "module", autouse = True)
def _pinned_build(tmp_path_factory):
    global PINNED
    PINNED = _build(
        tmp_path_factory.mktemp("pinned"),
        {"libggml-cuda.so": tuple(MMVQ_F32)},
    )


GEMMA_RESIDENT_MTP_CMD = [
    "llama-server",
    "-m",
    "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
    "-md",
    "mtp-gemma-4-26B-A4B-it.gguf",
    "--spec-type",
    "draft-mtp",
    "--spec-draft-n-max",
    "2",
    "--parallel",
    "4",
    "-c",
    "262144",
    "--fit",
    "off",
    "-ngl",
    "-1",
]

GEMMA_SPILLED_MTP_CMD = [
    "llama-server",
    "-m",
    "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
    "-md",
    "mtp-gemma-4-26B-A4B-it.gguf",
    "--spec-type",
    "draft-mtp",
    "--spec-draft-n-max",
    "2",
    "--parallel",
    "2",
    "-c",
    "134656",
    "--fit",
    "on",
    "--moe-cache-mib",
    "auto",
]


def _ours(out, env):
    if out is None:
        return None
    added = {k: v for k, v in out.items() if k in KEYS and k not in env}
    return {**env, **added} if added else None


def _pin(
    cmd,
    env = None,
    *,
    backend = "cuda",
    single = True,
    gemma4 = True,
    qwen4 = False,
    inkling2 = False,
    qwen38_gqa6 = False,
    qwen35moe = False,
    switch = None,
    lib_dir = "pinned",
    gpu_sm = 120,
):
    env = {} if env is None else env
    return _ours(
        lc._cuda_pin_env(
            cmd,
            env,
            gpu_backend = backend,
            single_gpu = single,
            gemma4 = gemma4,
            qwen4 = qwen4,
            inkling2 = inkling2,
            qwen38_gqa6 = qwen38_gqa6,
            qwen35moe = qwen35moe,
            switch_env = {} if switch is None else switch,
            lib_dir = PINNED if lib_dir == "pinned" else lib_dir,
            gpu_sm = gpu_sm,
        ),
        env,
    )


@pytest.mark.parametrize("sm", [120])
def test_resident_gemma_mtp_on_sm120_gets_pin(sm):
    env = {"A": "1"}
    assert _pin(GEMMA_RESIDENT_MTP_CMD, env, gpu_sm = sm) == {"A": "1", **MMVQ_F32}
    assert env == {"A": "1"}
    # Explicit --fit off without -ngl (llama.cpp defaults -ngl to -1) or with -ngl all also qualifies.
    no_ngl = [a for a in GEMMA_RESIDENT_MTP_CMD if a not in ("-ngl", "-1")]
    assert _pin(no_ngl, gpu_sm = sm) == MMVQ_F32
    assert _pin([*no_ngl, "-ngl", "all"], gpu_sm = sm) == MMVQ_F32


@pytest.mark.parametrize("sm", [75, 80, 86, 89, 90, 100, 119, 121, 130, None])
def test_other_or_unknown_sm_not_engaged(sm):
    assert _pin(GEMMA_RESIDENT_MTP_CMD, gpu_sm = sm) is None


@pytest.mark.parametrize(
    "cmd, env",
    [
        # Spilled 5070 Ti 16 GB case: --fit on + --moe-cache-mib auto (-6.0% d0 regression).
        (GEMMA_SPILLED_MTP_CMD, {}),
        # Omitted --fit defaults to --fit on in llama.cpp.
        ([a for a in GEMMA_RESIDENT_MTP_CMD if a not in ("--fit", "off")], {}),
        ([*GEMMA_RESIDENT_MTP_CMD, "--fit", "on"], {}),
        ([*GEMMA_RESIDENT_MTP_CMD, "--moe-cache-mib", "auto"], {}),
        (GEMMA_RESIDENT_MTP_CMD, {"LLAMA_ARG_MOE_CACHE_MIB": "auto"}),
        ([*GEMMA_RESIDENT_MTP_CMD, "-ot", "blk.0.ffn=CPU"], {}),
        (GEMMA_RESIDENT_MTP_CMD, {"LLAMA_ARG_OVERRIDE_TENSOR": "blk.0.ffn=CPU"}),
        ([*GEMMA_RESIDENT_MTP_CMD, "--cpu-moe"], {}),
        (GEMMA_RESIDENT_MTP_CMD, {"LLAMA_ARG_CPU_MOE": "1"}),
        ([*GEMMA_RESIDENT_MTP_CMD, "-ncmoe", "4"], {}),
        (GEMMA_RESIDENT_MTP_CMD, {"LLAMA_ARG_N_CPU_MOE": "4"}),
        ([*GEMMA_RESIDENT_MTP_CMD, "-ngl", "20"], {}),
        ([*GEMMA_RESIDENT_MTP_CMD, "-ngl", "0"], {}),
        (
            [a for a in GEMMA_RESIDENT_MTP_CMD if a not in ("-ngl", "-1")],
            {"LLAMA_ARG_N_GPU_LAYERS": "20"},
        ),
        ([*GEMMA_RESIDENT_MTP_CMD, "-nkvo"], {}),
        (GEMMA_RESIDENT_MTP_CMD, {"LLAMA_ARG_NO_KV_OFFLOAD": "1"}),
        ([*GEMMA_RESIDENT_MTP_CMD, "-ngld", "0"], {}),
        (GEMMA_RESIDENT_MTP_CMD, {"LLAMA_ARG_N_GPU_LAYERS_DRAFT": "0"}),
        ([*GEMMA_RESIDENT_MTP_CMD, "--device", "none"], {}),
    ],
)
def test_spilled_or_partial_offload_never_engaged(cmd, env):
    assert _pin(cmd, dict(env), gpu_sm = 120) is None


def test_non_mtp_gemma_not_engaged():
    no_mtp = [
        "llama-server",
        "-m",
        "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
        "--parallel",
        "1",
        "-c",
        "151296",
        "--fit",
        "off",
        "-ngl",
        "-1",
    ]
    assert _pin(no_mtp, gpu_sm = 120) is None
    assert _pin([*no_mtp, "--spec-type", "ngram-mod"], gpu_sm = 120) is None


def test_only_gemma4_single_gpu_cuda_engaged():
    assert _pin(GEMMA_RESIDENT_MTP_CMD, gemma4 = False, gpu_sm = 120) is None
    assert _pin(GEMMA_RESIDENT_MTP_CMD, gemma4 = False, qwen4 = True, gpu_sm = 120) is None
    assert _pin(GEMMA_RESIDENT_MTP_CMD, gemma4 = False, inkling2 = True, gpu_sm = 120) is None
    assert _pin(GEMMA_RESIDENT_MTP_CMD, gemma4 = False, qwen38_gqa6 = True, gpu_sm = 120) is None
    assert _pin(GEMMA_RESIDENT_MTP_CMD, gemma4 = False, qwen35moe = True, gpu_sm = 120) is None
    assert _pin(GEMMA_RESIDENT_MTP_CMD, single = False, gpu_sm = 120) is None
    for backend in ("rocm", "vulkan", "metal", "sycl", "unified"):
        assert _pin(GEMMA_RESIDENT_MTP_CMD, backend = backend, gpu_sm = 120) is None


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_kill_switch_disables_pin(value, monkeypatch):
    assert _pin(GEMMA_RESIDENT_MTP_CMD, switch = {"UNSLOTH_GEMMA_MMVQ_F32_ACT": value}) is None
    monkeypatch.setenv("UNSLOTH_GEMMA_MMVQ_F32_ACT", value)
    out = lc._cuda_pin_env(
        GEMMA_RESIDENT_MTP_CMD,
        {},
        gpu_backend = "cuda",
        single_gpu = True,
        gemma4 = True,
        qwen4 = False,
        lib_dir = PINNED,
        gpu_sm = 120,
    )
    assert _ours(out, {}) is None


@pytest.mark.parametrize("value", ["0", "", "1"])
def test_inherited_env_and_disable_switch_win(value):
    assert _pin(GEMMA_RESIDENT_MTP_CMD, {"GGML_CUDA_MMVQ_F32_ACT": value}) is None
    assert _pin(GEMMA_RESIDENT_MTP_CMD, {"GGML_CUDA_DISABLE_MMVQ_F32_ACT": value}) is None


def test_build_without_marker_fails_closed_and_skips_sm_probe(tmp_path):
    calls = []

    def probe():
        calls.append(1)
        return 120

    assert _pin(GEMMA_RESIDENT_MTP_CMD, lib_dir = None, gpu_sm = probe) is None
    old_build = _build(tmp_path / "old", {"libggml-cuda.so": ("GGML_CUDA_MMVQ_F32_ACT_X",)})
    assert _pin(GEMMA_RESIDENT_MTP_CMD, lib_dir = old_build, gpu_sm = probe) is None
    assert calls == []
    # Spilled launches also skip the lazy SM probe even on a pinned build.
    assert _pin(GEMMA_SPILLED_MTP_CMD, lib_dir = PINNED, gpu_sm = probe) is None
    assert calls == []
    # Qualifying launch invokes the lazy SM probe once.
    assert _pin(GEMMA_RESIDENT_MTP_CMD, lib_dir = PINNED, gpu_sm = probe) == MMVQ_F32
    assert calls == [1]


def test_single_cuda_gpu_sm_resolution(monkeypatch):
    from utils.hardware import nvidia

    monkeypatch.setattr(lc.LlamaCppBackend, "_cuda_compute_caps", staticmethod(lambda: {0: 120}))
    assert lc.LlamaCppBackend._single_cuda_gpu_sm(0) == 120
    assert lc.LlamaCppBackend._single_cuda_gpu_sm(1) is None

    # Single-GPU host with CUDA_VISIBLE_DEVICES=0 (no PCI_BUS_ID): _cuda_compute_caps returns {},
    # so _single_cuda_gpu_sm falls back to nvidia.get_compute_capabilities only when 1 GPU exists.
    monkeypatch.setattr(lc.LlamaCppBackend, "_cuda_compute_caps", staticmethod(lambda: {}))
    monkeypatch.setattr(nvidia, "get_compute_capabilities", lambda: {0: (12, 0)})
    assert lc.LlamaCppBackend._single_cuda_gpu_sm(0) == 120

    # Multi-GPU host with ambiguous ordering fails closed.
    monkeypatch.setattr(nvidia, "get_compute_capabilities", lambda: {0: (8, 9), 1: (12, 0)})
    assert lc.LlamaCppBackend._single_cuda_gpu_sm(0) is None


def test_spawn_site_wires_gpu_sm_and_logs_cuda_pins():
    src = Path(lc.__file__).read_text(encoding = "utf-8")
    j = src.index("else _cuda_pin_env(")
    block = src[j : j + 2000]
    assert "gpu_sm =" in block
    assert "self._single_cuda_gpu_sm" in block
    k = src.index('"CUDA pins: %s."')
    assert '"GGML_CUDA_"' in src[k : k + 1500]
