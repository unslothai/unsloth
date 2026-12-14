# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CUDA pin switches: Q8_0 split-D attention for Gemma-4 MTP, MoE down-bank overlap for Qwen4,
the Gemma-4 DMA and FA-mask pins, the Inkling down DMA and the Qwen4 prompt down / up DMA pins."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

SPLIT_D = {"GGML_CUDA_FA_Q8_SPLIT_D": "1", "GGML_CUDA_FA_Q8_COMPACT_RESERVE": "1"}
DOWN = {"GGML_CUDA_MOE_DOWN_OVERLAP": "1"}
GDMA = {"LLAMA_MOE_CACHE_GEMMA_DMA": "1"}
IDMA = {"LLAMA_MOE_CACHE_INKLING_DMA": "1"}
PDOWN = {"LLAMA_MOE_PROMPT_DOWN_DMA": "1"}
PUP = {"LLAMA_MOE_PROMPT_UP_DMA": "1"}
MASK = {"GGML_SCHED_EARLY_FA_MASK": "1"}
GEMMA = {**SPLIT_D, **MASK}
PROMPT = {**PDOWN, **PUP}
QWEN4 = {**DOWN, **PROMPT}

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
INKLING_CACHE_CMD = [
    "llama-server",
    "-m",
    "Inkling-2-Mini-UD-Q4_K_XL.gguf",
    "--fit",
    "on",
    "--moe-cache-mib",
    "auto",
]


def _pin(
    cmd,
    env = None,
    *,
    backend = "cuda",
    single = True,
    gemma4 = False,
    qwen4 = False,
    inkling2 = False,
    switch = None,
):
    return lc._cuda_pin_env(
        cmd,
        {} if env is None else env,
        gpu_backend = backend,
        single_gpu = single,
        gemma4 = gemma4,
        qwen4 = qwen4,
        inkling2 = inkling2,
        switch_env = {} if switch is None else switch,
    )


def test_gemma_q8_mtp_single_slot_gets_split_d():
    env = {"A": "1"}
    out = _pin(GEMMA_CMD, env, gemma4 = True)
    assert out == {"A": "1", **GEMMA}
    assert env == {"A": "1"}


def test_qwen4_moe_cache_gets_down_overlap():
    assert _pin(QWEN4_CMD, qwen4 = True) == QWEN4
    assert _pin([*QWEN4_CMD[:-2], "--moe-cache-mib=auto"], qwen4 = True) == QWEN4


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
    assert _pin(QWEN4_CMD, qwen4 = True, switch = {"UNSLOTH_MOE_DOWN_OVERLAP": value}) == PROMPT
    # Each switch only covers its own pin.
    assert _pin(GEMMA_CMD, gemma4 = True, switch = {"UNSLOTH_GEMMA_Q8_SPLIT_D": value}) == MASK
    assert _pin(GEMMA_CMD, gemma4 = True, switch = {"UNSLOTH_GEMMA_EARLY_FA_MASK": value}) == SPLIT_D
    assert _pin(GEMMA_CMD, gemma4 = True, switch = {"UNSLOTH_MOE_DOWN_OVERLAP": value}) == GEMMA
    assert _pin(QWEN4_CMD, qwen4 = True, switch = {"UNSLOTH_GEMMA_Q8_SPLIT_D": value}) == QWEN4


def test_kill_switches_read_from_process_env(monkeypatch):
    def run(**kw):
        return lc._cuda_pin_env(kw.pop("cmd"), {}, gpu_backend = "cuda", single_gpu = True, **kw)

    assert run(cmd = GEMMA_CMD, gemma4 = True, qwen4 = False) == GEMMA
    assert run(cmd = QWEN4_CMD, gemma4 = False, qwen4 = True) == QWEN4
    monkeypatch.setenv("UNSLOTH_GEMMA_EARLY_FA_MASK", "0")
    assert run(cmd = GEMMA_CMD, gemma4 = True, qwen4 = False) == SPLIT_D
    monkeypatch.setenv("UNSLOTH_GEMMA_Q8_SPLIT_D", "0")
    monkeypatch.setenv("UNSLOTH_MOE_DOWN_OVERLAP", "0")
    assert run(cmd = GEMMA_CMD, gemma4 = True, qwen4 = False) is None
    assert run(cmd = QWEN4_CMD, gemma4 = False, qwen4 = True) == PROMPT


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
    env = {"GGML_CUDA_MOE_DOWN_OVERLAP": value}
    assert _pin(QWEN4_CMD, dict(env), qwen4 = True) == {**env, **PROMPT}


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
    assert out == {**env, **GEMMA, **QWEN4, **GDMA}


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
    assert _pin(QWEN4_CMD, qwen4 = True) == QWEN4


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


# unslothai/llama.cpp#666 (Inkling down DMA), #667 / #668 (Qwen4 prompt down / up DMA): default on.
SP12_OFF = {
    "UNSLOTH_INKLING_DOWN_DMA": "0",
    "UNSLOTH_MOE_PROMPT_DOWN_DMA": "0",
    "UNSLOTH_MOE_PROMPT_UP_DMA": "0",
}


@pytest.mark.parametrize(
    "cmd, kw, expected",
    [
        # Engaged: CUDA, one fitted GPU, the measured family, --moe-cache-mib auto.
        (INKLING_CACHE_CMD, {"inkling2": True}, IDMA),
        ([*INKLING_CACHE_CMD[:-2], "--moe-cache-mib=auto"], {"inkling2": True}, IDMA),
        (QWEN4_CMD, {"qwen4": True}, QWEN4),
        ([*QWEN4_CMD[:-2], "--moe-cache-mib=auto"], {"qwen4": True}, QWEN4),
        (GEMMA_CACHE_CMD, {"gemma4": True}, GDMA),
        # Pins follow the family flags, not the -m file name.
        (INKLING_CACHE_CMD, {}, None),
        (INKLING_CACHE_CMD, {"qwen4": True}, QWEN4),
        (QWEN4_CMD, {"inkling2": True}, IDMA),
        (QWEN4_CMD, {}, None),
        (GEMMA_CACHE_CMD, {}, None),
        # Not engaged: no MoE cache, a fixed size, or auto overridden by a later value.
        (INKLING_CACHE_CMD[:-2], {"inkling2": True}, None),
        ([*INKLING_CACHE_CMD[:-1], "4096"], {"inkling2": True}, None),
        ([*INKLING_CACHE_CMD, "--moe-cache-mib", "0"], {"inkling2": True}, None),
        (QWEN4_CMD[:-2], {"qwen4": True}, None),
        ([*QWEN4_CMD[:-1], "4096"], {"qwen4": True}, None),
        ([*QWEN4_CMD, "--moe-cache-mib", "0"], {"qwen4": True}, None),
        # Not engaged: more than one fitted GPU, or not plain CUDA.
        (INKLING_CACHE_CMD, {"inkling2": True, "single": False}, None),
        (QWEN4_CMD, {"qwen4": True, "single": False}, None),
        (INKLING_CACHE_CMD, {"inkling2": True, "backend": "rocm"}, None),
        (QWEN4_CMD, {"qwen4": True, "backend": "rocm"}, None),
        (INKLING_CACHE_CMD, {"inkling2": True, "backend": "vulkan"}, None),
        (QWEN4_CMD, {"qwen4": True, "backend": "vulkan"}, None),
        (QWEN4_CMD, {"qwen4": True, "backend": "metal"}, None),
        (INKLING_CACHE_CMD, {"inkling2": True, "backend": "sycl"}, None),
        (INKLING_CACHE_CMD, {"inkling2": True, "backend": "unified"}, None),
        (QWEN4_CMD, {"qwen4": True, "backend": "unified"}, None),
    ],
)
def test_sp12_dma_pins_golden(cmd, kw, expected):
    assert _pin(cmd, **kw) == expected


def test_sp12_dma_pins_default_on():
    assert _pin(INKLING_CACHE_CMD, inkling2 = True) == IDMA
    assert _pin(QWEN4_CMD, qwen4 = True) == {**DOWN, **PDOWN, **PUP}


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_inkling_down_dma_kill_switch(value):
    switch = {"UNSLOTH_INKLING_DOWN_DMA": value}
    assert _pin(INKLING_CACHE_CMD, inkling2 = True, switch = switch) is None
    # It only covers its own pin.
    assert _pin(QWEN4_CMD, qwen4 = True, switch = switch) == QWEN4
    assert _pin(GEMMA_CACHE_CMD, gemma4 = True, switch = switch) == GDMA


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_qwen4_prompt_dma_kill_switches(value):
    down = {"UNSLOTH_MOE_PROMPT_DOWN_DMA": value}
    up = {"UNSLOTH_MOE_PROMPT_UP_DMA": value}
    assert _pin(QWEN4_CMD, qwen4 = True, switch = down) == {**DOWN, **PUP}
    assert _pin(QWEN4_CMD, qwen4 = True, switch = up) == {**DOWN, **PDOWN}
    assert _pin(QWEN4_CMD, qwen4 = True, switch = {**down, **up}) == DOWN
    # Independent of UNSLOTH_MOE_DOWN_OVERLAP, and of the Inkling pin.
    all_off = {**down, **up, "UNSLOTH_MOE_DOWN_OVERLAP": value}
    assert _pin(QWEN4_CMD, qwen4 = True, switch = all_off) is None
    assert _pin(INKLING_CACHE_CMD, inkling2 = True, switch = {**down, **up}) == IDMA


@pytest.mark.parametrize("value", ["", "1", "on", "true", "auto", "garbage"])
def test_sp12_switch_values_other_than_off_keep_pins(value):
    sw = {k: value for k in SP12_OFF}
    assert _pin(INKLING_CACHE_CMD, inkling2 = True, switch = sw) == IDMA
    assert _pin(QWEN4_CMD, qwen4 = True, switch = sw) == QWEN4


def test_sp12_kill_switches_read_from_process_env(monkeypatch):
    for name in (*SP12_OFF, "UNSLOTH_MOE_DOWN_OVERLAP"):
        monkeypatch.delenv(name, raising = False)

    def run(cmd, **kw):
        flags = {"gemma4": False, "qwen4": False, "inkling2": False, **kw}
        return lc._cuda_pin_env(cmd, {}, gpu_backend = "cuda", single_gpu = True, **flags)

    assert run(INKLING_CACHE_CMD, inkling2 = True) == IDMA
    assert run(QWEN4_CMD, qwen4 = True) == QWEN4
    monkeypatch.setenv("UNSLOTH_INKLING_DOWN_DMA", "0")
    assert run(INKLING_CACHE_CMD, inkling2 = True) is None
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_DOWN_DMA", "0")
    assert run(QWEN4_CMD, qwen4 = True) == {**DOWN, **PUP}
    monkeypatch.setenv("UNSLOTH_MOE_PROMPT_UP_DMA", "0")
    assert run(QWEN4_CMD, qwen4 = True) == DOWN


def test_inkling2_defaults_off_for_callers_that_omit_it():
    out = lc._cuda_pin_env(
        INKLING_CACHE_CMD,
        {},
        gpu_backend = "cuda",
        single_gpu = True,
        gemma4 = False,
        qwen4 = False,
        switch_env = {},
    )
    assert out is None


@pytest.mark.parametrize("value", ["0", "", "1", "2"])
def test_inherited_inkling_dma_value_wins(value):
    env = {"LLAMA_MOE_CACHE_INKLING_DMA": value}
    assert _pin(INKLING_CACHE_CMD, dict(env), inkling2 = True) is None


@pytest.mark.parametrize("value", ["0", "", "1", "2"])
def test_inherited_prompt_dma_values_win(value):
    down = {"LLAMA_MOE_PROMPT_DOWN_DMA": value}
    up = {"LLAMA_MOE_PROMPT_UP_DMA": value}
    assert _pin(QWEN4_CMD, dict(down), qwen4 = True) == {**down, **DOWN, **PUP}
    assert _pin(QWEN4_CMD, dict(up), qwen4 = True) == {**up, **DOWN, **PDOWN}
    both = {**down, **up}
    assert _pin(QWEN4_CMD, dict(both), qwen4 = True) == {**both, **DOWN}


def test_sp12_pins_compose_with_other_child_env():
    env = {"GGML_OP_OFFLOAD_MIN_BATCH": "48"}
    assert _pin(QWEN4_CMD, dict(env), qwen4 = True) == {**env, **QWEN4}
    assert _pin(INKLING_CACHE_CMD, dict(env), inkling2 = True) == {**env, **IDMA}
    assert env == {"GGML_OP_OFFLOAD_MIN_BATCH": "48"}


def test_is_inkling2_model_helper():
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    backend._architecture = "inkling2_loop"
    assert backend._is_inkling2_model(None) is True
    backend._architecture = "inkling2"
    assert backend._is_inkling2_model(None) is True
    backend._architecture = "qwen4exp"
    assert backend._is_inkling2_model(None) is False
    backend._architecture = None
    backend._gguf_tensor_scan = lambda _p: ("inkling2_loop", 0, 0)
    assert backend._is_inkling2_model("dummy.gguf") is True
    backend._gguf_tensor_scan = lambda _p: ("gemma4", 0, 0)
    assert backend._is_inkling2_model("dummy.gguf") is False

    def boom(_p):
        raise OSError("unreadable")

    backend._gguf_tensor_scan = boom
    assert backend._is_inkling2_model("dummy.gguf") is False


def _pin_log_prefixes():
    """The prefixes the "CUDA pins:" log line keeps, read from the launch code."""
    src = Path(lc.__file__).read_text(encoding = "utf-8")
    i = src.index('"CUDA pins: %s."')
    start = src.index("k.startswith(", i) + len("k.startswith(")
    start = src.index("(", start) + 1
    body = src[start : src.index(")", start)]
    prefixes = []
    for item in (x.strip() for x in body.split(",")):
        if item:
            prefixes.append(getattr(lc, item) if item.startswith("_") else item.strip("\"'"))
    return tuple(prefixes)


def test_pin_log_line_reports_sp12_dma_pins():
    prefixes = _pin_log_prefixes()
    for name in (
        "LLAMA_MOE_CACHE_INKLING_DMA",
        "LLAMA_MOE_PROMPT_DOWN_DMA",
        "LLAMA_MOE_PROMPT_UP_DMA",
        "LLAMA_MOE_CACHE_GEMMA_DMA",
        "GGML_SCHED_EARLY_FA_MASK",
        "GGML_CUDA_MOE_DOWN_OVERLAP",
    ):
        assert name.startswith(prefixes), name
    # Every pin the launch adds is logged; inherited values and other child env are not.
    env = {"LLAMA_MOE_PROMPT_UP_DMA": "0", "GGML_OP_OFFLOAD_MIN_BATCH": "48"}
    for cmd, kw in ((QWEN4_CMD, {"qwen4": True}), (INKLING_CACHE_CMD, {"inkling2": True})):
        out = _pin(cmd, dict(env), **kw)
        added = set(out) - set(env)
        assert added and {k for k in added if k.startswith(prefixes)} == added
        assert "LLAMA_MOE_PROMPT_UP_DMA" not in added
    assert not "GGML_OP_OFFLOAD_MIN_BATCH".startswith(prefixes)
