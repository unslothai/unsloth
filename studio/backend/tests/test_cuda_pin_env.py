# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CUDA pin switches: Q8_0 split-D attention for Gemma-4 MTP, MoE down-bank overlap for Qwen4,
the Gemma-4 DMA and FA-mask pins, and the Qwen3.8 Q8_0 MTP verify kernel."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

SPLIT_D = {"GGML_CUDA_FA_Q8_SPLIT_D": "1", "GGML_CUDA_FA_Q8_COMPACT_RESERVE": "1"}
DOWN = {"GGML_CUDA_MOE_DOWN_OVERLAP": "1"}
GDMA = {"LLAMA_MOE_CACHE_GEMMA_DMA": "1"}
VERIFY6 = {"GGML_CUDA_FA_Q8_VERIFY6": "1"}
MASK = {"GGML_SCHED_EARLY_FA_MASK": "1"}
GEMMA = {**SPLIT_D, **MASK}

GEMMA_CMD = [
    "llama-server",
    "-m",
    "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
    "-md",
    "mtp.gguf",
    "--spec-type",
    "mtp",
    "--spec-draft-n-max",
    "2",
    "--parallel",
    "1",
    "-c",
    "89088",
    "--cache-type-k",
    "q8_0",
    "--cache-type-v",
    "q8_0",
    "--fit",
    "on",
]
QWEN4_CMD = [
    "llama-server",
    "-m",
    "Qwen4-35B-A3B-UD-Q4_K_XL.gguf",
    "--parallel",
    "1",
    "--fit",
    "on",
    "--moe-cache-mib",
    "auto",
]
GEMMA_CACHE_CMD = [
    "llama-server",
    "-m",
    "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
    "--fit",
    "on",
    "--moe-cache-mib",
    "auto",
]
QWEN38_MTP2_CMD = [
    "llama-server",
    "-m",
    "Qwen3.8-27B-UD-Q4_K_XL.gguf",
    "--spec-type",
    "draft-mtp",
    "--spec-draft-n-max",
    "2",
    "--parallel",
    "1",
    "-c",
    "114944",
    "--cache-type-k",
    "q8_0",
    "--cache-type-v",
    "q8_0",
    "--fit",
    "off",
]


def _pin(
    cmd,
    env = None,
    *,
    backend = "cuda",
    single = True,
    gemma4 = False,
    qwen4 = False,
    qwen38_gqa6 = False,
    switch = None,
):
    return lc._cuda_pin_env(
        cmd,
        {} if env is None else env,
        gpu_backend = backend,
        single_gpu = single,
        gemma4 = gemma4,
        qwen4 = qwen4,
        qwen38_gqa6 = qwen38_gqa6,
        switch_env = {} if switch is None else switch,
    )


def test_gemma_q8_mtp_single_slot_gets_split_d():
    env = {"A": "1"}
    out = _pin(GEMMA_CMD, env, gemma4 = True)
    assert out == {"A": "1", **GEMMA}
    assert env == {"A": "1"}


def test_qwen4_moe_cache_gets_down_overlap():
    assert _pin(QWEN4_CMD, qwen4 = True) == DOWN
    assert _pin([*QWEN4_CMD[:-2], "--moe-cache-mib=auto"], qwen4 = True) == DOWN


@pytest.mark.parametrize("backend", ["rocm", "vulkan", "metal", "sycl", "unified"])
def test_non_cuda_backends_never_get_pins(backend):
    assert _pin(GEMMA_CMD, gemma4 = True, backend = backend) is None
    assert _pin(QWEN4_CMD, qwen4 = True, backend = backend) is None


def test_multi_gpu_never_gets_pins():
    assert _pin(GEMMA_CMD, gemma4 = True, single = False) is None
    assert _pin(QWEN4_CMD, qwen4 = True, single = False) is None


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_kill_switches(value):
    both = {"UNSLOTH_GEMMA_Q8_SPLIT_D": value, "UNSLOTH_GEMMA_EARLY_FA_MASK": value}
    assert _pin(GEMMA_CMD, gemma4 = True, switch = both) is None
    assert _pin(QWEN4_CMD, qwen4 = True, switch = {"UNSLOTH_MOE_DOWN_OVERLAP": value}) is None
    # Each switch only covers its own pin.
    assert _pin(GEMMA_CMD, gemma4 = True, switch = {"UNSLOTH_GEMMA_Q8_SPLIT_D": value}) == MASK
    assert _pin(GEMMA_CMD, gemma4 = True, switch = {"UNSLOTH_GEMMA_EARLY_FA_MASK": value}) == SPLIT_D
    assert _pin(GEMMA_CMD, gemma4 = True, switch = {"UNSLOTH_MOE_DOWN_OVERLAP": value}) == GEMMA
    assert _pin(QWEN4_CMD, qwen4 = True, switch = {"UNSLOTH_GEMMA_Q8_SPLIT_D": value}) == DOWN


def test_kill_switches_read_from_process_env(monkeypatch):
    def run(**kw):
        return lc._cuda_pin_env(kw.pop("cmd"), {}, gpu_backend = "cuda", single_gpu = True, **kw)

    assert run(cmd = GEMMA_CMD, gemma4 = True, qwen4 = False) == GEMMA
    assert run(cmd = QWEN4_CMD, gemma4 = False, qwen4 = True) == DOWN
    monkeypatch.setenv("UNSLOTH_GEMMA_EARLY_FA_MASK", "0")
    assert run(cmd = GEMMA_CMD, gemma4 = True, qwen4 = False) == SPLIT_D
    monkeypatch.setenv("UNSLOTH_GEMMA_Q8_SPLIT_D", "0")
    monkeypatch.setenv("UNSLOTH_MOE_DOWN_OVERLAP", "0")
    assert run(cmd = GEMMA_CMD, gemma4 = True, qwen4 = False) is None
    assert run(cmd = QWEN4_CMD, gemma4 = False, qwen4 = True) is None


@pytest.mark.parametrize(
    "inherited",
    [
        {"GGML_CUDA_FA_Q8_SPLIT_D": "0"},
        {"GGML_CUDA_FA_Q8_COMPACT_RESERVE": "0"},
        {"GGML_CUDA_FA_Q8_SPLIT_D": ""},
        {"GGML_CUDA_FA_Q8_SPLIT_D": "1"},
    ],
)
def test_inherited_split_d_value_wins(inherited):
    assert _pin(GEMMA_CMD, dict(inherited), gemma4 = True) == {**inherited, **MASK}


@pytest.mark.parametrize("value", ["0", "", "1"])
def test_inherited_down_overlap_value_wins(value):
    assert _pin(QWEN4_CMD, {"GGML_CUDA_MOE_DOWN_OVERLAP": value}, qwen4 = True) is None


def test_other_models_untouched():
    assert _pin(GEMMA_CMD) is None
    assert _pin(QWEN4_CMD) is None
    # Pins follow the gemma4/qwen4 flags, not the -m file: a Qwen4-shaped launch with gemma4 gets Gemma DMA.
    assert _pin(GEMMA_CMD, qwen4 = True) is None
    assert _pin(QWEN4_CMD, gemma4 = True) == GDMA


@pytest.mark.parametrize(
    "edit",
    [
        lambda c: [a if a != "q8_0" else "f16" for a in c],  # F16 K/V
        lambda c: c[: c.index("--cache-type-v")],  # V stays F16
        lambda c: [*c, "-ctk", "q4_0"],  # last-wins K type
        lambda c: [a if a != "mtp" else "none" for a in c],  # no MTP
        lambda c: [*c, "--parallel", "2"],  # two slots
        lambda c: [a for i, a in enumerate(c) if a != "--parallel" and c[i - 1] != "--parallel"],
    ],
)
def test_gemma_gate_needs_q8_kv_mtp_and_one_slot(edit):
    assert _pin(edit(list(GEMMA_CMD)), gemma4 = True) is None


def test_gemma_gate_reads_kv_type_from_env():
    cmd = [a for a in GEMMA_CMD]
    cut = cmd.index("--cache-type-k")
    cmd = cmd[:cut] + cmd[cut + 4 :]
    env = {"LLAMA_ARG_CACHE_TYPE_K": "q8_0", "LLAMA_ARG_CACHE_TYPE_V": "q8_0"}
    assert _pin(cmd, env, gemma4 = True) == {**env, **GEMMA}
    assert _pin(cmd, gemma4 = True) is None


@pytest.mark.parametrize(
    "tail",
    [[], ["--moe-cache-mib", "4096"], ["--moe-cache-mib", "auto", "--moe-cache-mib", "0"]],
)
def test_qwen4_gate_needs_moe_cache_auto(tail):
    assert _pin([*QWEN4_CMD[:-2], *tail], qwen4 = True) is None


def test_all_pins_compose_with_other_child_env():
    env = {"GGML_OP_OFFLOAD_MIN_BATCH": "48"}
    out = _pin([*GEMMA_CMD, "--moe-cache-mib", "auto"], env, gemma4 = True, qwen4 = True)
    assert out == {**env, **GEMMA, **DOWN, **GDMA}


def test_gemma_moe_cache_gets_down_dma():
    assert _pin(GEMMA_CACHE_CMD, gemma4 = True) == GDMA
    assert _pin([*GEMMA_CACHE_CMD[:-2], "--moe-cache-mib=auto"], gemma4 = True) == GDMA
    assert _pin([*GEMMA_CMD, "--moe-cache-mib", "auto"], gemma4 = True) == {**GEMMA, **GDMA}


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_gemma_down_dma_kill_switch(value):
    assert _pin(GEMMA_CACHE_CMD, gemma4 = True, switch = {"UNSLOTH_GEMMA_DOWN_DMA": value}) is None
    cmd = [*GEMMA_CMD, "--moe-cache-mib", "auto"]
    assert _pin(cmd, gemma4 = True, switch = {"UNSLOTH_GEMMA_DOWN_DMA": value}) == GEMMA
    assert _pin(cmd, gemma4 = True, switch = {"UNSLOTH_GEMMA_Q8_SPLIT_D": value}) == {**MASK, **GDMA}


def test_gemma_down_dma_kill_switch_read_from_process_env(monkeypatch):
    def run():
        return lc._cuda_pin_env(
            GEMMA_CACHE_CMD, {}, gpu_backend = "cuda", single_gpu = True, gemma4 = True, qwen4 = False
        )

    assert run() == GDMA
    monkeypatch.setenv("UNSLOTH_GEMMA_DOWN_DMA", "0")
    assert run() is None


@pytest.mark.parametrize("value", ["0", "", "1"])
def test_inherited_gemma_dma_value_wins(value):
    assert _pin(GEMMA_CACHE_CMD, {"LLAMA_MOE_CACHE_GEMMA_DMA": value}, gemma4 = True) is None


@pytest.mark.parametrize("backend", ["rocm", "vulkan", "metal", "sycl", "unified"])
def test_gemma_down_dma_needs_plain_cuda(backend):
    assert _pin(GEMMA_CACHE_CMD, gemma4 = True, backend = backend) is None


def test_gemma_down_dma_needs_one_device():
    assert _pin(GEMMA_CACHE_CMD, gemma4 = True, single = False) is None


@pytest.mark.parametrize(
    "tail",
    [[], ["--moe-cache-mib", "4096"], ["--moe-cache-mib", "auto", "--moe-cache-mib", "0"]],
)
def test_gemma_down_dma_needs_moe_cache_auto(tail):
    assert _pin([*GEMMA_CACHE_CMD[:-2], *tail], gemma4 = True) is None


def test_gemma_down_dma_skips_other_models():
    assert _pin(GEMMA_CACHE_CMD) is None
    assert _pin(QWEN4_CMD) is None
    assert _pin(QWEN4_CMD, qwen4 = True) == DOWN


def test_gemma_q8_mtp_single_slot_gets_early_fa_mask():
    out = _pin(GEMMA_CMD, gemma4 = True)
    assert out["GGML_SCHED_EARLY_FA_MASK"] == "1"
    assert "--moe-cache-mib" not in GEMMA_CMD


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_early_fa_mask_kill_switch(value):
    switch = {"UNSLOTH_GEMMA_EARLY_FA_MASK": value}
    assert _pin(GEMMA_CMD, gemma4 = True, switch = switch) == SPLIT_D
    cmd = [*GEMMA_CMD, "--moe-cache-mib", "auto"]
    assert _pin(cmd, gemma4 = True, switch = switch) == {**SPLIT_D, **GDMA}


def test_early_fa_mask_kill_switch_read_from_process_env(monkeypatch):
    def run():
        return lc._cuda_pin_env(
            GEMMA_CMD, {}, gpu_backend = "cuda", single_gpu = True, gemma4 = True, qwen4 = False
        )

    assert run() == GEMMA
    monkeypatch.setenv("UNSLOTH_GEMMA_EARLY_FA_MASK", "0")
    assert run() == SPLIT_D


@pytest.mark.parametrize("value", ["0", "", "1"])
def test_inherited_early_fa_mask_value_wins(value):
    env = {"GGML_SCHED_EARLY_FA_MASK": value}
    assert _pin(GEMMA_CMD, dict(env), gemma4 = True) == {**env, **SPLIT_D}


@pytest.mark.parametrize("backend", ["rocm", "vulkan", "metal", "sycl", "unified"])
def test_early_fa_mask_needs_plain_cuda(backend):
    assert _pin(GEMMA_CMD, gemma4 = True, backend = backend) is None


def test_early_fa_mask_needs_one_device():
    assert _pin(GEMMA_CMD, gemma4 = True, single = False) is None


def test_early_fa_mask_skips_other_models():
    assert _pin(GEMMA_CMD) is None
    assert _pin(GEMMA_CMD, qwen4 = True) is None
    assert "GGML_SCHED_EARLY_FA_MASK" not in (_pin(QWEN4_CMD, qwen4 = True) or {})


@pytest.mark.parametrize(
    "edit",
    [
        lambda c: [a if a != "q8_0" else "f16" for a in c],
        lambda c: [*c, "-ctv", "q4_0"],  # last-wins V type
        lambda c: [a if a != "mtp" else "none" for a in c],
        lambda c: [*c, "--parallel", "2"],
    ],
)
def test_early_fa_mask_needs_q8_kv_mtp_and_one_slot(edit):
    out = _pin(edit(list(GEMMA_CMD)), gemma4 = True) or {}
    assert "GGML_SCHED_EARLY_FA_MASK" not in out


def test_pin_log_line_reports_early_fa_mask():
    src = Path(lc.__file__).read_text(encoding = "utf-8")
    i = src.index('"CUDA pins: %s."')
    assert "_SCHED_EARLY_FA_MASK_ENV" in src[i : i + 800]
    assert lc._SCHED_EARLY_FA_MASK_ENV == "GGML_SCHED_EARLY_FA_MASK"


def test_spawn_survives_gpu_selection_failure(tmp_path):
    """A planner throw before devices are priced still launches (the pin gate reads the device count)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_llama_cpp_placement import _backend, _launch

    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, 24000, 24000)])

    def boom(*_args, **_kwargs):
        raise RuntimeError("injected")

    backend._sysmem_fallback_risk = boom
    launched = _launch(backend, gguf, speculative_type = "off", n_ctx = 0, n_parallel = 1)
    assert launched["cmd"][:2] == ["/fake/llama-server", "-m"]


# unslothai/llama.cpp#648 (Q8_0 FA for the 3-token GQA-6 MTP verify): default on for the measured launch.
V6_OFF = {"UNSLOTH_QWEN38_VERIFY6": "0"}


def _drop(cmd, flag):
    i = cmd.index(flag)
    return cmd[:i] + cmd[i + 2 :]


@pytest.mark.parametrize(
    "cmd, kw, expected",
    [
        # Engaged: CUDA, one GPU, Qwen3.8 GQA-6, Q8_0 K and V, one slot, MTP n-max 2.
        (QWEN38_MTP2_CMD, {"qwen38_gqa6": True}, VERIFY6),
        ([*QWEN38_MTP2_CMD, "--fit", "on"], {"qwen38_gqa6": True}, VERIFY6),
        ([*QWEN38_MTP2_CMD, "--spec-draft-n-max=2"], {"qwen38_gqa6": True}, VERIFY6),
        # Not engaged: another model.
        (QWEN38_MTP2_CMD, {}, None),
        (QWEN38_MTP2_CMD, {"qwen4": True}, None),
        # Not engaged: K or V not Q8_0.
        ([a if a != "q8_0" else "f16" for a in QWEN38_MTP2_CMD], {"qwen38_gqa6": True}, None),
        (_drop(QWEN38_MTP2_CMD, "--cache-type-v"), {"qwen38_gqa6": True}, None),
        (_drop(QWEN38_MTP2_CMD, "--cache-type-k"), {"qwen38_gqa6": True}, None),
        ([*QWEN38_MTP2_CMD, "-ctk", "q4_0"], {"qwen38_gqa6": True}, None),
        ([*QWEN38_MTP2_CMD, "-ctv", "q4_0"], {"qwen38_gqa6": True}, None),
        # Not engaged: more than one slot, or the slot count left to the server.
        ([*QWEN38_MTP2_CMD, "--parallel", "2"], {"qwen38_gqa6": True}, None),
        (_drop(QWEN38_MTP2_CMD, "--parallel"), {"qwen38_gqa6": True}, None),
        # Not engaged: no MTP, or a draft depth other than 2 (verify width 3).
        ([a if a != "draft-mtp" else "none" for a in QWEN38_MTP2_CMD], {"qwen38_gqa6": True}, None),
        (_drop(QWEN38_MTP2_CMD, "--spec-draft-n-max"), {"qwen38_gqa6": True}, None),
        ([*QWEN38_MTP2_CMD, "--spec-draft-n-max", "1"], {"qwen38_gqa6": True}, None),
        ([*QWEN38_MTP2_CMD, "--spec-draft-n-max", "3"], {"qwen38_gqa6": True}, None),
        # Not engaged: more than one GPU, or not plain CUDA.
        (QWEN38_MTP2_CMD, {"qwen38_gqa6": True, "single": False}, None),
        (QWEN38_MTP2_CMD, {"qwen38_gqa6": True, "backend": "rocm"}, None),
        (QWEN38_MTP2_CMD, {"qwen38_gqa6": True, "backend": "vulkan"}, None),
        (QWEN38_MTP2_CMD, {"qwen38_gqa6": True, "backend": "metal"}, None),
        (QWEN38_MTP2_CMD, {"qwen38_gqa6": True, "backend": "sycl"}, None),
        (QWEN38_MTP2_CMD, {"qwen38_gqa6": True, "backend": "unified"}, None),
    ],
)
def test_qwen38_verify6_golden(cmd, kw, expected):
    assert _pin(cmd, **kw) == expected


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_qwen38_verify6_kill_switch(value):
    sw = {"UNSLOTH_QWEN38_VERIFY6": value}
    assert _pin(QWEN38_MTP2_CMD, qwen38_gqa6 = True, switch = sw) is None
    # It only covers its own pin.
    assert _pin(QWEN4_CMD, qwen4 = True, switch = sw) == DOWN
    assert _pin(GEMMA_CMD, gemma4 = True, switch = sw) == GEMMA


@pytest.mark.parametrize("value", ["", "1", "on", "true", "auto", "garbage"])
def test_qwen38_verify6_other_switch_values_keep_pin(value):
    sw = {"UNSLOTH_QWEN38_VERIFY6": value}
    assert _pin(QWEN38_MTP2_CMD, qwen38_gqa6 = True, switch = sw) == VERIFY6


def test_qwen38_verify6_kill_switch_reads_process_env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_QWEN38_VERIFY6", raising = False)

    def run():
        return lc._cuda_pin_env(
            QWEN38_MTP2_CMD,
            {},
            gpu_backend = "cuda",
            single_gpu = True,
            gemma4 = False,
            qwen4 = False,
            qwen38_gqa6 = True,
        )

    assert run() == VERIFY6
    monkeypatch.setenv("UNSLOTH_QWEN38_VERIFY6", "0")
    assert run() is None


def test_qwen38_verify6_off_for_callers_that_omit_it():
    out = lc._cuda_pin_env(
        QWEN38_MTP2_CMD,
        {},
        gpu_backend = "cuda",
        single_gpu = True,
        gemma4 = False,
        qwen4 = False,
        switch_env = {},
    )
    assert out is None


@pytest.mark.parametrize("value", ["0", "", "1", "2"])
def test_inherited_verify6_value_wins(value):
    env = {"GGML_CUDA_FA_Q8_VERIFY6": value}
    assert _pin(QWEN38_MTP2_CMD, dict(env), qwen38_gqa6 = True) is None


def test_qwen38_verify6_reads_kv_type_from_env():
    cmd = _drop(_drop(QWEN38_MTP2_CMD, "--cache-type-k"), "--cache-type-v")
    env = {"LLAMA_ARG_CACHE_TYPE_K": "q8_0", "LLAMA_ARG_CACHE_TYPE_V": "q8_0"}
    assert _pin(cmd, dict(env), qwen38_gqa6 = True) == {**env, **VERIFY6}
    assert _pin(cmd, qwen38_gqa6 = True) is None


def test_qwen38_verify6_composes_with_other_child_env():
    env = {"GGML_OP_OFFLOAD_MIN_BATCH": "48"}
    assert _pin(QWEN38_MTP2_CMD, dict(env), qwen38_gqa6 = True) == {**env, **VERIFY6}
    assert env == {"GGML_OP_OFFLOAD_MIN_BATCH": "48"}


def _q38_backend(**attrs):
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    base = {
        "_architecture": "qwen35",
        "_n_heads": 24,
        "_n_kv_heads": 4,
        "_kv_key_length": 256,
        "_model_identifier": "unsloth/Qwen3.8-27B-GGUF",
        "_gguf_general_name": None,
        "_gguf_general_names": (),
    }
    for k, v in {**base, **attrs}.items():
        setattr(backend, k, v)
    return backend


@pytest.mark.parametrize(
    "attrs, path, expected",
    [
        ({}, "Qwen3.8-27B-UD-Q4_K_XL.gguf", True),
        ({"_model_identifier": None}, "/models/Qwen3.8-27B-UD-Q4_K_XL.gguf", True),
        ({"_model_identifier": "local", "_gguf_general_name": "Qwen3.8 27B"}, "x.gguf", True),
        ({"_model_identifier": "local"}, "x.gguf", False),  # no Qwen3.8 name anywhere
        ({"_model_identifier": "unsloth/Qwen3.6-27B-GGUF"}, "Qwen3.6-27B-Q4.gguf", False),
        ({"_model_identifier": "Qwen3.80-27B"}, "x.gguf", False),
        ({"_architecture": "qwen4exp"}, "Qwen3.8-Flash-Next.gguf", False),
        ({"_architecture": None}, "Qwen3.8-27B.gguf", False),
        ({"_n_heads": 16}, "Qwen3.8-27B.gguf", False),
        ({"_n_kv_heads": 2}, "Qwen3.8-27B.gguf", False),
        ({"_n_kv_heads": None}, "Qwen3.8-27B.gguf", False),  # unknown geometry is not GQA-6
        ({"_kv_key_length": 128}, "Qwen3.8-27B.gguf", False),
        ({"_kv_key_length": None}, "Qwen3.8-27B.gguf", False),
    ],
)
def test_is_qwen38_gqa6_model(attrs, path, expected):
    assert _q38_backend(**attrs)._is_qwen38_gqa6_model(path) is expected


def test_pin_log_line_reports_verify6():
    src = Path(lc.__file__).read_text(encoding = "utf-8")
    i = src.index('"CUDA pins: %s."')
    window = src[i : i + 800]
    assert '"GGML_CUDA_"' in window
    assert lc._CUDA_FA_Q8_VERIFY6_ENV == "GGML_CUDA_FA_Q8_VERIFY6"
    # The log keeps the pins the launch added, not an inherited value.
    out = _pin(QWEN38_MTP2_CMD, {"A": "1"}, qwen38_gqa6 = True)
    logged = [k for k in sorted(set(out) - {"A"}) if k.startswith("GGML_CUDA_")]
    assert logged == ["GGML_CUDA_FA_Q8_VERIFY6"]
    inherited = {"GGML_CUDA_FA_Q8_VERIFY6": "0"}
    assert _pin(QWEN38_MTP2_CMD, dict(inherited), qwen38_gqa6 = True) is None
