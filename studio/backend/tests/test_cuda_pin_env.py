# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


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
VERIFY6 = {"GGML_CUDA_FA_Q8_VERIFY6": "1"}
MASK = {"GGML_SCHED_EARLY_FA_MASK": "1"}
PACK_Q = {"GGML_ALLOC_PACK_Q": "1"}
VERIFY_KV = {"LLAMA_MTP_VERIFY_KV": "1"}
QWEN38_SPILLED = {**PACK_Q, **VERIFY_KV}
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
QWEN38_SPILLED_CMD = [
    "llama-server",
    "-m",
    "Qwen3.8-27B-UD-Q4_K_XL.gguf",
    "--spec-type",
    "draft-mtp",
    "--spec-draft-n-max",
    "1",
    "--spec-draft-n-ubatch",
    "128",
    "--parallel",
    "1",
    "-c",
    "32768",
    "--cache-type-k",
    "q8_0",
    "--cache-type-v",
    "q8_0",
    "--fit",
    "on",
    "--fit-target",
    "512",
]

# The #671 compact fetch pin rides on Qwen4 --moe-cache-mib auto launches; it is covered in
# test_moe_compact_fetch.py and held off here so each test sees only the pin it targets.
NO_COMPACT = {"UNSLOTH_MOE_COMPACT_FETCH": "0"}


@pytest.fixture(autouse = True)
def _no_compact_fetch(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_COMPACT_FETCH", "0")


def _pin(
    cmd,
    env = None,
    *,
    backend = "cuda",
    single = True,
    gemma4 = False,
    qwen4 = False,
    inkling2 = False,
    qwen38_gqa6 = False,
    cpu_share = False,
    total = 16304,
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
        qwen38_gqa6 = qwen38_gqa6,
        cpu_share = cpu_share,
        gpu_total_mib = total,
        switch_env = {**NO_COMPACT, **({} if switch is None else switch)},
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
    log_filter = src[i : src.index("logger.", i + 1)]
    assert "_ALLOC_PACK_Q_ENV" in log_filter
    assert "_MTP_VERIFY_KV_ENV" in log_filter


def test_qwen38_spilled_mtp_gets_pack_q_and_verify_kv():
    env = {"A": "1"}
    out = _pin(QWEN38_SPILLED_CMD, env, qwen38_gqa6 = True)
    assert out == {"A": "1", **QWEN38_SPILLED}
    assert env == {"A": "1"}
    cmd_eq = [*QWEN38_SPILLED_CMD[:-2], "--fit-target=512"]
    assert _pin(cmd_eq, qwen38_gqa6 = True) == QWEN38_SPILLED
    cmd_env = QWEN38_SPILLED_CMD[:-2]
    assert _pin(cmd_env, {"LLAMA_ARG_FIT_TARGET": "512"}, qwen38_gqa6 = True) == {
        "LLAMA_ARG_FIT_TARGET": "512",
        **QWEN38_SPILLED,
    }


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_qwen38_pack_verify_kv_kill_switches(value):
    both = {"UNSLOTH_QWEN38_PACK_Q": value, "UNSLOTH_QWEN38_VERIFY_KV": value}
    assert _pin(QWEN38_SPILLED_CMD, qwen38_gqa6 = True, switch = both) is None
    assert (
        _pin(QWEN38_SPILLED_CMD, qwen38_gqa6 = True, switch = {"UNSLOTH_QWEN38_PACK_Q": value})
        == VERIFY_KV
    )
    assert (
        _pin(QWEN38_SPILLED_CMD, qwen38_gqa6 = True, switch = {"UNSLOTH_QWEN38_VERIFY_KV": value})
        == PACK_Q
    )


def test_qwen38_pack_verify_kv_kill_switches_process_env(monkeypatch):
    def run():
        return lc._cuda_pin_env(
            QWEN38_SPILLED_CMD,
            {},
            gpu_backend = "cuda",
            single_gpu = True,
            gemma4 = False,
            qwen4 = False,
            qwen38_gqa6 = True,
            gpu_total_mib = 16304,
        )

    assert run() == QWEN38_SPILLED
    monkeypatch.setenv("UNSLOTH_QWEN38_PACK_Q", "0")
    assert run() == VERIFY_KV
    monkeypatch.setenv("UNSLOTH_QWEN38_VERIFY_KV", "0")
    assert run() is None


@pytest.mark.parametrize("value", ["0", "", "1"])
def test_inherited_qwen38_pack_and_verify_kv_win(value):
    assert _pin(QWEN38_SPILLED_CMD, {"GGML_ALLOC_PACK_Q": value}, qwen38_gqa6 = True) == {
        "GGML_ALLOC_PACK_Q": value,
        **VERIFY_KV,
    }
    assert _pin(QWEN38_SPILLED_CMD, {"LLAMA_MTP_VERIFY_KV": value}, qwen38_gqa6 = True) == {
        "LLAMA_MTP_VERIFY_KV": value,
        **PACK_Q,
    }


@pytest.mark.parametrize(
    "edit",
    [
        lambda c: [a if a != "on" else "off" for a in c],
        lambda c: c[:-2],
        lambda c: [*c[:-1], "592"],
        lambda c: [*c[:-1], "512,512"],
        lambda c: [*c, "-md", "draft.gguf"],
        lambda c: [a if a != "draft-mtp" else "none" for a in c],
        lambda c: [*c, "--parallel", "2"],
        lambda c: [a if a != "q8_0" else "f16" for a in c],
    ],
)
def test_qwen38_pack_verify_kv_gates(edit):
    assert _pin(edit(list(QWEN38_SPILLED_CMD)), qwen38_gqa6 = True) is None


@pytest.mark.parametrize("backend", ["rocm", "vulkan", "metal", "sycl", "unified"])
def test_qwen38_pack_verify_kv_needs_single_cuda_and_qwen38_gqa6(backend):
    assert _pin(QWEN38_SPILLED_CMD, qwen38_gqa6 = True, backend = backend) is None
    assert _pin(QWEN38_SPILLED_CMD, qwen38_gqa6 = True, single = False) is None
    assert _pin(QWEN38_SPILLED_CMD, qwen38_gqa6 = False) is None


@pytest.mark.parametrize("total", [6114, 8152, 10190, 11775, 0, None])
def test_qwen38_pack_verify_kv_skips_unmeasured_small_cards(total):
    assert _pin(QWEN38_SPILLED_CMD, qwen38_gqa6 = True, total = total) is None


@pytest.mark.parametrize("total", [11776, 12228, 16304])
def test_qwen38_pack_verify_kv_on_measured_cards(total):
    assert _pin(QWEN38_SPILLED_CMD, qwen38_gqa6 = True, total = total) == QWEN38_SPILLED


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


SP12_OFF = {
    "UNSLOTH_INKLING_DOWN_DMA": "0",
    "UNSLOTH_MOE_PROMPT_DOWN_DMA": "0",
    "UNSLOTH_MOE_PROMPT_UP_DMA": "0",
}
V6_OFF = {"UNSLOTH_QWEN38_VERIFY6": "0"}


def _drop(cmd, flag):
    i = cmd.index(flag)
    return cmd[:i] + cmd[i + 2 :]


@pytest.mark.parametrize(
    "cmd, kw, expected",
    [
        (INKLING_CACHE_CMD, {"inkling2": True}, IDMA),
        ([*INKLING_CACHE_CMD[:-2], "--moe-cache-mib=auto"], {"inkling2": True}, IDMA),
        (QWEN4_CMD, {"qwen4": True}, QWEN4),
        ([*QWEN4_CMD[:-2], "--moe-cache-mib=auto"], {"qwen4": True}, QWEN4),
        (GEMMA_CACHE_CMD, {"gemma4": True}, GDMA),
        (INKLING_CACHE_CMD, {}, None),
        (INKLING_CACHE_CMD, {"qwen4": True}, QWEN4),
        (QWEN4_CMD, {"inkling2": True}, IDMA),
        (QWEN4_CMD, {}, None),
        (GEMMA_CACHE_CMD, {}, None),
        (INKLING_CACHE_CMD[:-2], {"inkling2": True}, None),
        ([*INKLING_CACHE_CMD[:-1], "4096"], {"inkling2": True}, None),
        ([*INKLING_CACHE_CMD, "--moe-cache-mib", "0"], {"inkling2": True}, None),
        (QWEN4_CMD[:-2], {"qwen4": True}, None),
        ([*QWEN4_CMD[:-1], "4096"], {"qwen4": True}, None),
        ([*QWEN4_CMD, "--moe-cache-mib", "0"], {"qwen4": True}, None),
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
    assert _pin(QWEN4_CMD, qwen4 = True, switch = switch) == QWEN4
    assert _pin(GEMMA_CACHE_CMD, gemma4 = True, switch = switch) == GDMA


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_qwen4_prompt_dma_kill_switches(value):
    down = {"UNSLOTH_MOE_PROMPT_DOWN_DMA": value}
    up = {"UNSLOTH_MOE_PROMPT_UP_DMA": value}
    assert _pin(QWEN4_CMD, qwen4 = True, switch = down) == {**DOWN, **PUP}
    assert _pin(QWEN4_CMD, qwen4 = True, switch = up) == {**DOWN, **PDOWN}
    assert _pin(QWEN4_CMD, qwen4 = True, switch = {**down, **up}) == DOWN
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


@pytest.mark.parametrize(
    "cmd, kw, expected",
    [
        (QWEN38_MTP2_CMD, {"qwen38_gqa6": True}, VERIFY6),
        ([*QWEN38_MTP2_CMD, "--fit", "on"], {"qwen38_gqa6": True}, VERIFY6),
        ([*QWEN38_MTP2_CMD, "--spec-draft-n-max=2"], {"qwen38_gqa6": True}, VERIFY6),
        (QWEN38_MTP2_CMD, {}, None),
        (QWEN38_MTP2_CMD, {"qwen4": True}, None),
        ([a if a != "q8_0" else "f16" for a in QWEN38_MTP2_CMD], {"qwen38_gqa6": True}, None),
        (_drop(QWEN38_MTP2_CMD, "--cache-type-v"), {"qwen38_gqa6": True}, None),
        (_drop(QWEN38_MTP2_CMD, "--cache-type-k"), {"qwen38_gqa6": True}, None),
        ([*QWEN38_MTP2_CMD, "-ctk", "q4_0"], {"qwen38_gqa6": True}, None),
        ([*QWEN38_MTP2_CMD, "-ctv", "q4_0"], {"qwen38_gqa6": True}, None),
        ([*QWEN38_MTP2_CMD, "--parallel", "2"], {"qwen38_gqa6": True}, None),
        (_drop(QWEN38_MTP2_CMD, "--parallel"), {"qwen38_gqa6": True}, None),
        ([a if a != "draft-mtp" else "none" for a in QWEN38_MTP2_CMD], {"qwen38_gqa6": True}, None),
        (_drop(QWEN38_MTP2_CMD, "--spec-draft-n-max"), {"qwen38_gqa6": True}, None),
        ([*QWEN38_MTP2_CMD, "--spec-draft-n-max", "1"], {"qwen38_gqa6": True}, None),
        ([*QWEN38_MTP2_CMD, "--spec-draft-n-max", "3"], {"qwen38_gqa6": True}, None),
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
    assert _pin(QWEN4_CMD, qwen4 = True, switch = sw) == QWEN4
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
    env = {"LLAMA_MOE_PROMPT_UP_DMA": "0", "GGML_OP_OFFLOAD_MIN_BATCH": "48"}
    for cmd, kw in ((QWEN4_CMD, {"qwen4": True}), (INKLING_CACHE_CMD, {"inkling2": True})):
        out = _pin(cmd, dict(env), **kw)
        added = set(out) - set(env)
        assert added and {k for k in added if k.startswith(prefixes)} == added
        assert "LLAMA_MOE_PROMPT_UP_DMA" not in added
    assert not "GGML_OP_OFFLOAD_MIN_BATCH".startswith(prefixes)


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
        ({"_model_identifier": "local"}, "x.gguf", False),
        ({"_model_identifier": "unsloth/Qwen3.6-27B-GGUF"}, "Qwen3.6-27B-Q4.gguf", False),
        ({"_model_identifier": "Qwen3.80-27B"}, "x.gguf", False),
        ({"_architecture": "qwen4exp"}, "Qwen3.8-Flash-Next.gguf", False),
        ({"_architecture": None}, "Qwen3.8-27B.gguf", False),
        ({"_n_heads": 16}, "Qwen3.8-27B.gguf", False),
        ({"_n_kv_heads": 2}, "Qwen3.8-27B.gguf", False),
        ({"_n_kv_heads": None}, "Qwen3.8-27B.gguf", False),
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
    out = _pin(QWEN38_MTP2_CMD, {"A": "1"}, qwen38_gqa6 = True)
    logged = [k for k in sorted(set(out) - {"A"}) if k.startswith("GGML_CUDA_")]
    assert logged == ["GGML_CUDA_FA_Q8_VERIFY6"]
    inherited = {"GGML_CUDA_FA_Q8_VERIFY6": "0"}
    assert _pin(QWEN38_MTP2_CMD, dict(inherited), qwen38_gqa6 = True) is None


POOL = {"LLAMA_MOE_CPU_POOL": "1", "GGML_CPU_EXPERT_PIN": "0"}
SHARE_CMD = [*QWEN4_CMD, "--moe-cache-cpu-share", "0.75"]


def test_planned_cpu_share_gets_cpu_pool():
    assert _pin(SHARE_CMD, cpu_share = True) == POOL
    assert _pin([*QWEN4_CMD, "--moe-cache-cpu-share=0.75"], cpu_share = True) == POOL
    assert _pin(SHARE_CMD, qwen4 = True, cpu_share = True) == {**QWEN4, **POOL}
    # The pool follows the share Studio planned, not a share the user put in the argv.
    assert _pin(SHARE_CMD) is None


@pytest.mark.parametrize(
    "tail", [[], ["--moe-cache-cpu-share", "0"], ["--moe-cache-cpu-share", "x"]]
)
def test_cpu_pool_needs_a_positive_share_in_argv(tail):
    assert _pin([*QWEN4_CMD, *tail], cpu_share = True) is None


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_cpu_pool_kill_switch(value):
    assert _pin(SHARE_CMD, cpu_share = True, switch = {"UNSLOTH_MOE_CPU_POOL": value}) is None
    assert (
        _pin(SHARE_CMD, qwen4 = True, cpu_share = True, switch = {"UNSLOTH_MOE_CPU_POOL": value}) == QWEN4
    )
    assert _pin(SHARE_CMD, cpu_share = True, switch = {"UNSLOTH_MOE_DOWN_OVERLAP": value}) == POOL


def test_cpu_pool_kill_switch_read_from_process_env(monkeypatch):
    def run():
        return lc._cuda_pin_env(
            SHARE_CMD,
            {},
            gpu_backend = "cuda",
            single_gpu = True,
            gemma4 = False,
            qwen4 = False,
            cpu_share = True,
        )

    assert run() == POOL
    monkeypatch.setenv("UNSLOTH_MOE_CPU_POOL", "0")
    assert run() is None


@pytest.mark.parametrize("value", ["0", "", "1"])
def test_inherited_cpu_pool_value_wins(value):
    assert _pin(SHARE_CMD, {"LLAMA_MOE_CPU_POOL": value}, cpu_share = True) is None


@pytest.mark.parametrize("value", ["0", "", "1"])
def test_inherited_expert_pin_wins(value):
    env = {"GGML_CPU_EXPERT_PIN": value}
    assert _pin(SHARE_CMD, env, cpu_share = True) == {"LLAMA_MOE_CPU_POOL": "1", **env}
    assert env == {"GGML_CPU_EXPERT_PIN": value}


def test_expert_pin_only_with_our_pool():
    # No pool from Studio, no pin setting: the user's own pool and launches without a share stay as they are.
    assert _pin(SHARE_CMD, {"LLAMA_MOE_CPU_POOL": "1"}, cpu_share = True) is None
    assert "GGML_CPU_EXPERT_PIN" not in (_pin(QWEN4_CMD, qwen4 = True) or {})


@pytest.mark.parametrize("backend", ["rocm", "vulkan", "metal", "sycl", "unified"])
def test_cpu_pool_needs_plain_cuda(backend):
    assert _pin(SHARE_CMD, cpu_share = True, backend = backend) is None


def test_cpu_pool_needs_one_device():
    assert _pin(SHARE_CMD, cpu_share = True, single = False) is None


@pytest.mark.parametrize(
    "platform, expected",
    [("linux", POOL), ("win32", None), ("cygwin", None), ("darwin", None)],
)
def test_cpu_pool_is_linux_only(monkeypatch, platform, expected):
    monkeypatch.setattr(lc.sys, "platform", platform)
    assert _pin(SHARE_CMD, cpu_share = True) == expected
    assert _pin(SHARE_CMD, qwen4 = True, cpu_share = True) == ({**QWEN4, **POOL} if expected else QWEN4)


@pytest.mark.parametrize("platform", ["linux", "win32", "darwin"])
@pytest.mark.parametrize("value", ["0", "1", ""])
def test_user_cpu_pool_passes_through_on_every_os(monkeypatch, platform, value):
    monkeypatch.setattr(lc.sys, "platform", platform)
    env = {"LLAMA_MOE_CPU_POOL": value}
    assert _pin(SHARE_CMD, env, cpu_share = True) is None
    assert env == {"LLAMA_MOE_CPU_POOL": value}


# Windows multi-GPU: prebuilts from b13171 run the CUDA keep-alive by default there and halve decode (#23585).
KA_OFF = {"GGML_CUDA_KEEPALIVE": "0"}


def _ka(
    env = None,
    *,
    n = 2,
    backend = "cuda",
    switch = None,
):
    return lc._cuda_keepalive_off_env(
        {} if env is None else env,
        gpu_backend = backend,
        n_devices = n,
        switch_env = {} if switch is None else switch,
    )


def test_keepalive_off_on_windows_multi_gpu(monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _ka() == KA_OFF
    assert _ka(n = 4) == KA_OFF
    assert _ka(env = {"CUDA_VISIBLE_DEVICES": "0,1"}) == {"CUDA_VISIBLE_DEVICES": "0,1", **KA_OFF}


def test_keepalive_untouched_on_windows_single_gpu(monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _ka(n = 1) is None
    assert _ka(n = 0) is None


@pytest.mark.parametrize("platform", ["linux", "darwin", "cygwin"])
def test_keepalive_untouched_off_windows(monkeypatch, platform):
    # Studio treats only win32 as Windows for llama-server; there is no cygwin CUDA llama-server.
    monkeypatch.setattr(lc.sys, "platform", platform)
    assert _ka() is None
    assert _ka(n = 8) is None


@pytest.mark.parametrize("backend", ["rocm", "vulkan", "metal", "sycl", "unified"])
def test_keepalive_needs_cuda(monkeypatch, backend):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _ka(backend = backend) is None


@pytest.mark.parametrize("key", ["GGML_CUDA_KEEPALIVE", "ggml_cuda_keepalive"])
@pytest.mark.parametrize("value", ["0", "1", ""])
def test_user_keepalive_value_untouched(monkeypatch, key, value):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    env = {key: value}
    assert _ka(env = env) is None
    assert env == {key: value}


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_keepalive_kill_switch(monkeypatch, value):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _ka(switch = {"UNSLOTH_CUDA_KEEPALIVE_OFF": value}) is None


@pytest.mark.parametrize("value", ["1", "auto", ""])
def test_keepalive_switch_other_values_keep_mitigation(monkeypatch, value):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _ka(switch = {"UNSLOTH_CUDA_KEEPALIVE_OFF": value}) == KA_OFF


def test_keepalive_kill_switch_reads_process_env(monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    monkeypatch.setenv("UNSLOTH_CUDA_KEEPALIVE_OFF", "0")
    assert lc._cuda_keepalive_off_env({}, gpu_backend = "cuda", n_devices = 2) is None


@pytest.mark.parametrize(
    "visible, n, expected",
    [
        ("0,1", 1, KA_OFF),
        ("GPU-aaaa,GPU-bbbb", 1, KA_OFF),
        ("1", 2, None),
        ("", 2, None),
        ("-1", 2, None),
    ],
)
def test_keepalive_reads_child_visibility(monkeypatch, visible, n, expected):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    env = {"CUDA_VISIBLE_DEVICES": visible}
    out = _ka(env = env, n = n)
    assert out == (None if expected is None else {**env, **KA_OFF})


@pytest.mark.parametrize(
    "platform, gpu_ids, expected",
    [
        ("win32", None, "0"),
        ("win32", [0, 1], "0"),
        ("win32", [0], None),
        ("linux", None, None),
        ("linux", [0, 1], None),
    ],
)
def test_keepalive_wired_into_spawn_env(tmp_path, monkeypatch, platform, gpu_ids, expected):
    """A 30 GB model across two 24 GB CUDA cards: only the Windows multi-GPU spawn gets the variable."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_llama_cpp_placement import _backend, _launch

    monkeypatch.delenv("GGML_CUDA_KEEPALIVE", raising = False)
    monkeypatch.delenv("UNSLOTH_CUDA_KEEPALIVE_OFF", raising = False)
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, 24000, 24000), (1, 24000, 24000)])
    backend._mtp_draft_gpu_backend = lambda _binary = None: "cuda"
    backend._get_gguf_size_bytes = lambda _path: 30000 << 20
    kw = {} if gpu_ids is None else {"gpu_ids": gpu_ids}
    monkeypatch.setattr(lc.sys, "platform", platform)
    launched = _launch(backend, gguf, speculative_type = "off", n_ctx = 0, n_parallel = 1, **kw)
    assert launched["env"].get("GGML_CUDA_KEEPALIVE") == expected


KV_ROWS_OFF = {"LLAMA_KV_ROWS_DISABLE": "1"}
QWEN38_NEAR = {**VERIFY6, **KV_ROWS_OFF}


def _near_cmd(slots = "2", kv = "q8_0"):
    cmd = list(QWEN38_MTP2_CMD)
    cmd[cmd.index("--parallel") + 1] = slots
    cmd += ["--kv-unified"]
    if kv is None:
        i = cmd.index("--cache-type-k")
        del cmd[i : i + 4]
    else:
        cmd[cmd.index("--cache-type-k") + 1] = kv
        cmd[cmd.index("--cache-type-v") + 1] = kv
    return cmd


def _near_pin(
    cmd,
    env = None,
    *,
    slots = 2,
    qwen38_gqa6 = True,
    switch = None,
    backend = "cuda",
):
    return lc._cuda_pin_env(
        cmd,
        {} if env is None else env,
        gpu_backend = backend,
        single_gpu = True,
        gemma4 = False,
        qwen4 = False,
        qwen38_gqa6 = qwen38_gqa6,
        qwen38_slot_near_slots = slots,
        gpu_total_mib = 24564,
        switch_env = {**NO_COMPACT, **({} if switch is None else switch)},
    )


@pytest.mark.parametrize("slots", ["2", "3"])
def test_qwen38_near_slot_q8_plan_gets_dense_mask_and_verify6(slots):
    assert _near_pin(_near_cmd(slots), slots = int(slots)) == QWEN38_NEAR


def test_qwen38_near_slot_f16_plan_gets_no_pins():
    assert _near_pin(_near_cmd(kv = None)) is None
    assert _near_pin(_near_cmd(kv = "f16")) is None


def test_qwen38_near_slot_pins_need_the_rule_to_have_decided():
    assert _near_pin(_near_cmd(), slots = None) is None
    assert _near_pin(_near_cmd("4"), slots = 2) is None
    assert _near_pin(_near_cmd("1"), slots = 1) == VERIFY6


def test_qwen38_near_slot_pins_skip_other_models_and_backends():
    assert _near_pin(_near_cmd(), qwen38_gqa6 = False) is None
    assert _near_pin(_near_cmd(), backend = "rocm") is None


@pytest.mark.parametrize(
    "switch",
    [
        {"UNSLOTH_MTP_SLOT_NEAR": "0"},
        {"UNSLOTH_MTP_SLOT_NEAR": "off"},
        {"UNSLOTH_QWEN38_VERIFY6": "0"},
    ],
)
def test_qwen38_near_slot_pin_kill_switches(switch):
    assert _near_pin(_near_cmd(), switch = switch) is None


@pytest.mark.parametrize(
    "inherited",
    [VERIFY6, {"GGML_CUDA_FA_Q8_VERIFY6": "0"}, KV_ROWS_OFF, {"LLAMA_KV_ROWS_DISABLE": "0"}],
)
def test_qwen38_near_slot_pin_leaves_user_values_alone(inherited):
    assert _near_pin(_near_cmd(), inherited) is None


def test_qwen38_near_slot_pin_names_exist_in_the_shipped_libraries():
    assert lc._KV_ROWS_DISABLE_ENV == "LLAMA_KV_ROWS_DISABLE"
    assert lc._CUDA_FA_Q8_VERIFY6_ENV == "GGML_CUDA_FA_Q8_VERIFY6"


INLINE = {"GGML_CUDA_FA_Q8_INLINE": "1"}


@pytest.fixture
def inline_lib(tmp_path):
    (tmp_path / "libggml-cuda.so").write_bytes(b"x\0GGML_CUDA_FA_Q8_INLINE\0")
    return tmp_path


def _inline(
    cmd,
    env = None,
    *,
    lib_dir,
    backend = "cuda",
    single = True,
    gemma4 = True,
    qwen4 = False,
    switch = None,
):
    return lc._cuda_pin_env(
        cmd,
        {} if env is None else env,
        gpu_backend = backend,
        single_gpu = single,
        gemma4 = gemma4,
        qwen4 = qwen4,
        switch_env = {**NO_COMPACT, **({} if switch is None else switch)},
        lib_dir = lib_dir,
    )


def test_gemma_q8_mtp_single_slot_gets_fa_q8_inline(inline_lib):
    env = {"A": "1"}
    assert _inline(GEMMA_CMD, env, lib_dir = inline_lib) == {"A": "1", **GEMMA, **INLINE}
    assert env == {"A": "1"}


def test_fa_q8_inline_needs_the_lib_to_read_it(tmp_path):
    (tmp_path / "libggml-cuda.so").write_bytes(b"x\0GGML_CUDA_FA_Q8_SPLIT_D\0")
    assert _inline(GEMMA_CMD, lib_dir = tmp_path) == GEMMA
    assert _inline(GEMMA_CMD, lib_dir = None) == GEMMA


@pytest.mark.parametrize("value", ["0", "off"])
def test_fa_q8_inline_kill_switch(inline_lib, value):
    switch = {"UNSLOTH_GEMMA_FA_Q8_INLINE": value}
    assert _inline(GEMMA_CMD, lib_dir = inline_lib, switch = switch) == GEMMA
    split_off = {"UNSLOTH_GEMMA_Q8_SPLIT_D": value}
    assert _inline(GEMMA_CMD, lib_dir = inline_lib, switch = split_off) == {**MASK, **INLINE}


def test_fa_q8_inline_kill_switch_read_from_process_env(inline_lib, monkeypatch):
    def run():
        return lc._cuda_pin_env(
            GEMMA_CMD,
            {},
            gpu_backend = "cuda",
            single_gpu = True,
            gemma4 = True,
            qwen4 = False,
            lib_dir = inline_lib,
        )

    monkeypatch.delenv("UNSLOTH_GEMMA_FA_Q8_INLINE", raising = False)
    assert run() == {**GEMMA, **INLINE}
    monkeypatch.setenv("UNSLOTH_GEMMA_FA_Q8_INLINE", "0")
    assert run() == GEMMA


@pytest.mark.parametrize("value", ["0", "", "1"])
def test_inherited_fa_q8_inline_value_wins(inline_lib, value):
    env = {"GGML_CUDA_FA_Q8_INLINE": value}
    assert _inline(GEMMA_CMD, dict(env), lib_dir = inline_lib) == {**env, **GEMMA}


def test_fa_q8_inline_decided_apart_from_user_split_d(inline_lib):
    env = {"GGML_CUDA_FA_Q8_SPLIT_D": "0"}
    assert _inline(GEMMA_CMD, dict(env), lib_dir = inline_lib) == {**env, **MASK, **INLINE}


@pytest.mark.parametrize(
    "edit",
    [
        lambda c: [a if a != "q8_0" else "f16" for a in c],  # F16 K/V
        lambda c: c[: c.index("--cache-type-v")],  # V stays F16
        lambda c: [a if a != "mtp" else "none" for a in c],  # no MTP
        lambda c: [*c, "--parallel", "2"],  # two slots
    ],
)
def test_fa_q8_inline_needs_q8_kv_mtp_and_one_slot(inline_lib, edit):
    assert _inline(edit(list(GEMMA_CMD)), lib_dir = inline_lib) is None


@pytest.mark.parametrize("backend", ["rocm", "vulkan", "metal", "sycl", "unified"])
def test_fa_q8_inline_needs_plain_cuda(inline_lib, backend):
    assert _inline(GEMMA_CMD, lib_dir = inline_lib, backend = backend) is None


def test_fa_q8_inline_needs_one_device(inline_lib):
    assert _inline(GEMMA_CMD, lib_dir = inline_lib, single = False) is None


def test_fa_q8_inline_skips_other_models(inline_lib):
    assert _inline(GEMMA_CMD, lib_dir = inline_lib, gemma4 = False) is None
    assert _inline(QWEN4_CMD, lib_dir = inline_lib, gemma4 = False, qwen4 = True) == QWEN4


MISS = "LLAMA_MOE_CPU_MISS"
PROMOTE = "LLAMA_MOE_CPU_POOL_PROMOTE"
PCIE3_X16 = 0.985 * 16
PCIE4_X16 = 1.969 * 16


@pytest.mark.parametrize(
    "link, cores, platform, want",
    [
        (PCIE3_X16, 8, "linux", True),
        (1.969 * 8, 16, "linux", True),
        (0.985 * 8, 12, "linux", True),
        (16.0, 8, "linux", True),
        (16.01, 8, "linux", False),
        (PCIE4_X16, 16, "linux", False),
        (3.938 * 8, 16, "linux", False),
        (PCIE3_X16, 7, "linux", False),
        (PCIE3_X16, None, "linux", False),
        (None, 16, "linux", False),
        (0, 16, "linux", False),
        (PCIE3_X16, 16, "win32", False),
        (PCIE3_X16, 16, "darwin", False),
    ],
)
def test_cpu_miss_host_rule(link, cores, platform, want):
    assert lc._moe_cpu_miss_host_wins(link, cores, 12288, platform) is want


@pytest.mark.parametrize(
    "vram, want",
    [
        (12282, True),
        (16311, True),
        (11 * 1024, True),
        (17 * 1024, True),
        (11 * 1024 - 1, False),
        (17 * 1024 + 1, False),
        (8188, False),
        (24564, False),
        (None, False),
        (0, False),
    ],
)
def test_cpu_miss_host_rule_vram_bounds(vram, want):
    assert lc._moe_cpu_miss_host_wins(PCIE3_X16, 8, vram, "linux") is want


def test_cpu_miss_link_of_the_launch_gpu(monkeypatch):
    links = {0: 0.985 * 8, 1: PCIE4_X16}
    monkeypatch.setattr(lc.LlamaCppBackend, "_nvidia_host_links", staticmethod(lambda: links))
    assert lc._moe_cpu_miss_link_gbps(0, True) == pytest.approx(0.985 * 8)
    assert lc._moe_cpu_miss_link_gbps(1, True) == pytest.approx(PCIE4_X16)
    assert lc._moe_cpu_miss_link_gbps(2, True) is None
    assert lc._moe_cpu_miss_link_gbps(0, None) is None  # ordinals and the cards disagree
    links.pop(1)
    assert lc._moe_cpu_miss_link_gbps(None, None) == pytest.approx(0.985 * 8)
    links.clear()
    assert lc._moe_cpu_miss_link_gbps(0, True) is None


@pytest.fixture
def miss_lib(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    (tmp_path / "libllama.so").write_bytes(b"\0LLAMA_MOE_CPU_MISS\0")
    return tmp_path


def _miss(
    lib,
    switch = None,
    env = None,
    cmd = QWEN4_CMD,
    qwen4 = True,
    link = PCIE3_X16,
    cores = 16,
    vram = 12282,
    cpu_share = False,
    spare = True,
    iquant = False,
):
    return (
        lc._cuda_pin_env(
            cmd,
            {} if env is None else env,
            gpu_backend = "cuda",
            single_gpu = True,
            gemma4 = not qwen4,
            qwen4 = qwen4,
            switch_env = {**NO_COMPACT, **(switch or {})},
            lib_dir = lib,
            gpu_total_mib = vram,
            host_link_gbps = lambda: link,
            physical_cores = lambda: cores,
            cpu_share = cpu_share,
            spare_cpus = lambda: spare,
            iquant = iquant,
        )
        or {}
    )


def test_cpu_miss_auto_uses_launch_gpu_total(miss_lib):
    assert _miss(miss_lib, vram = 16311)[MISS] == "1"
    assert MISS not in _miss(miss_lib, vram = 8188)
    assert MISS not in _miss(miss_lib, vram = 24564)
    assert MISS not in _miss(miss_lib, vram = None)
    assert MISS not in _miss(miss_lib, vram = 0)
    assert _miss(miss_lib, {"UNSLOTH_MOE_CPU_MISS": "1"}, vram = 24564)[MISS] == "1"


def test_cpu_miss_auto_follows_host_rule(miss_lib):
    for switch in ({}, {"UNSLOTH_MOE_CPU_MISS": "auto"}, {"UNSLOTH_MOE_CPU_MISS": ""}):
        out = _miss(miss_lib, switch)
        assert out[MISS] == "1" and out[PROMOTE] == "4"
        assert MISS not in _miss(miss_lib, switch, link = PCIE4_X16)
        assert MISS not in _miss(miss_lib, switch, cores = 6)
        assert MISS not in _miss(miss_lib, switch, link = None)


def test_cpu_miss_auto_leaves_iquants_alone(miss_lib):
    out = _miss(miss_lib, iquant = True)
    assert MISS not in out and PROMOTE not in out
    assert _miss(miss_lib, {"UNSLOTH_MOE_CPU_MISS": "1"}, iquant = True)[MISS] == "1"


@pytest.mark.parametrize(
    "name, want",
    [
        ("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", False),
        ("Qwen4-35B-A3B-UD-Q3_K_XL.gguf", False),
        ("Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", True),
        ("qwen4-35b-a3b-iq4_xs.gguf", True),
    ],
)
def test_iquant_file_names(name, want):
    assert bool(lc._MOE_CACHE_THIN_IQUANT_RE.search(name)) is want


def test_cpu_miss_auto_needs_two_spare_cpus(miss_lib):
    out = _miss(miss_lib, spare = False)
    assert MISS not in out and PROMOTE not in out
    assert _miss(miss_lib, {"UNSLOTH_MOE_CPU_MISS": "1"}, spare = False)[MISS] == "1"


@pytest.mark.parametrize(
    "threads, usable, logical, want",
    [
        (8, 16, 16, True),  # 8 cores with SMT
        (16, 32, 32, True),
        (8, 8, 8, False),  # 8 cores without SMT: llama.cpp keeps all 8 threads
        (8, 8, 16, True),  # the same 8 CPUs as a container limit: 6 threads
        (7, 7, 16, False),  # RTX 3060 of 12-22: a quarter is not enough
        (8, 7, 16, False),
        (6, 11, 12, True),
        (30, 30, 64, True),
        (14, 16, 16, True),
        (15, 16, 16, False),
    ],
)
def test_cpu_miss_spare_cpu_rule_is_llama_cpps(threads, usable, logical, want):
    assert lc._moe_cpu_miss_leaves_cpus(threads, usable, logical) is want


@pytest.mark.parametrize(
    "quota, tail, want",
    [
        (None, [], True),
        (7.68, ["--threads", "7"], False),
        (7.68, ["--threads", "8"], False),
        (11.5, ["--threads", "6"], True),
        (8.0, ["--threads", "8"], True),
        (None, ["--threads", "15"], False),
        (None, ["--threads", "junk"], False),
    ],
)
def test_cpu_miss_spare_cpus_of_this_host(monkeypatch, quota, tail, want):
    import utils.cpu_threads as threads

    monkeypatch.setattr(lc.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(lc.os, "sched_getaffinity", lambda _pid: set(range(16)), raising = False)
    monkeypatch.setattr(threads, "_cgroup_v2_cpu_quota", lambda *a, **k: quota)
    monkeypatch.setattr(threads, "_cgroup_v1_cpu_quota", lambda *a, **k: None)
    monkeypatch.setattr(lc, "_spilled_decode_threads", lambda *a, **k: 8)
    assert lc._moe_cpu_miss_has_spare_cpus([*QWEN4_CMD, *tail]) is want


def test_cpu_miss_override_values(miss_lib):
    for value in ("1", "on"):
        out = _miss(miss_lib, {"UNSLOTH_MOE_CPU_MISS": value}, link = PCIE4_X16, cores = 4)
        assert out[MISS] == "1" and out[PROMOTE] == "4"
    for value in ("0", "off"):
        assert MISS not in _miss(miss_lib, {"UNSLOTH_MOE_CPU_MISS": value})


def test_cpu_miss_keeps_user_env(miss_lib):
    assert _miss(miss_lib, env = {MISS: "0"}).get(MISS) == "0"
    assert _miss(miss_lib, {"UNSLOTH_MOE_CPU_MISS": "1"}, env = {MISS: "0"}).get(MISS) == "0"
    out = _miss(miss_lib, env = {PROMOTE: "2"})
    assert out[MISS] == "1" and out[PROMOTE] == "2"


def test_cpu_miss_dormant_without_lib_marker(miss_lib):
    on = {"UNSLOTH_MOE_CPU_MISS": "1"}
    assert MISS not in _miss(None, on)
    (miss_lib / "libllama.so").write_bytes(b"\0nothing\0")
    assert MISS not in _miss(miss_lib)
    assert MISS not in _miss(miss_lib, on)


def test_cpu_miss_other_models_need_force(miss_lib):
    gemma_cache = [*GEMMA_CMD, "--moe-cache-mib", "auto"]
    assert MISS not in _miss(miss_lib, cmd = gemma_cache, qwen4 = False)
    assert _miss(miss_lib, {"UNSLOTH_MOE_CPU_MISS": "1"}, cmd = gemma_cache, qwen4 = False)[MISS] == "1"
    no_cache = [a for a in QWEN4_CMD if a != "--moe-cache-mib"]
    if "--moe-cache-mib" in QWEN4_CMD:
        i = QWEN4_CMD.index("--moe-cache-mib")
        no_cache = QWEN4_CMD[:i] + QWEN4_CMD[i + 2 :]
    assert MISS not in _miss(miss_lib, {"UNSLOTH_MOE_CPU_MISS": "1"}, cmd = no_cache)


def test_cpu_miss_non_linux_default_off(miss_lib, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert MISS not in _miss(miss_lib)
    assert _miss(miss_lib, {"UNSLOTH_MOE_CPU_MISS": "1"})[MISS] == "1"


def test_cpu_miss_keeps_workers_pinned(miss_lib):
    pin = "GGML_CPU_EXPERT_PIN"
    share = {"cmd": SHARE_CMD, "cpu_share": True}
    out = _miss(miss_lib, **share)
    assert out[MISS] == out["LLAMA_MOE_CPU_POOL"] == "1" and pin not in out
    assert pin not in _miss(None, env = {MISS: "1"}, **share)
    assert _miss(miss_lib, link = PCIE4_X16, **share)[pin] == "0"
    assert _miss(miss_lib, env = {MISS: "0"}, **share)[pin] == "0"
