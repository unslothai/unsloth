# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

_GEMMA_12 = (
    "--parallel 1 --flash-attn on --no-context-shift -c 177152 --batch-size 1792 --ubatch-size 896 "
    "--fit on --fit-target 512 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp "
    "--spec-draft-n-max 2 --spec-draft-n-ubatch 1 --load-mode none --moe-cache-mib auto"
).split()
_GEMMA_16 = (
    "--parallel 2 --flash-attn on -c 163072 --ubatch-size 2048 --fit on --fit-target 512 "
    "--kv-unified --spec-type draft-mtp --spec-draft-n-max 2 --load-mode none --moe-cache-mib auto"
).split()
_B2048_U1024 = "--parallel 1 -c 32768 --ubatch-size 1024 --fit on --fit-target 512 --moe-cache-mib auto".split()


@pytest.fixture
def lib(tmp_path):
    (tmp_path / "libllama.so.1").write_bytes(b"x\0LLAMA_MOE_LAYER_MAJOR_UNION\0")
    (tmp_path / "libllama-common.so.1").write_bytes(b"x\0LLAMA_MOE_LAYER_MAJOR_BATCH\0")
    return tmp_path


def _env(
    lib,
    cmd = _GEMMA_12,
    env = None,
    **kw,
):
    args = dict(
        family = True,
        gpu_backend = "cuda",
        single_gpu = True,
        total_mib = 12282,
        available_mib = 60000,
        model_mib = 16223,
        lib_dir = lib,
        switch_env = {},
    )
    args.update(kw)
    return lc._moe_layer_major_batch_env({"A": "1"} if env is None else env, cmd, **args)


def test_batch_covers_8k_tokens_within_ten_ubatches():
    assert lc._lm_group_batch(1792, 896, 177152) == 8960
    assert lc._lm_group_batch(2048, 2048, 163072) == 8192
    assert lc._lm_group_batch(2048, 1024, 32768) == 8192
    assert lc._lm_group_batch(3072, 1536, 32768) == 9216
    assert lc._lm_group_batch(2048, 512, 32768) is None
    assert lc._lm_group_batch(1024, 512, 32768) == 5120
    assert lc._lm_group_batch(1024, 256, 32768) is None
    assert lc._lm_group_batch(2048, 1536, 32768) is None
    assert lc._lm_group_batch(1792, 896, 5000) is None
    assert lc._lm_group_batch(1792, 896, 7168) == 7168
    assert lc._lm_group_batch(1792, 896, 8000) == 7168
    assert lc._lm_group_batch(0, 896, 32768) is None


def test_studio_plans_get_one_group_per_8k(lib):
    env = {"A": "1"}
    assert _env(lib, env = env) == {"A": "1", "LLAMA_MOE_LAYER_MAJOR_BATCH": "8960"}
    assert env == {"A": "1"}
    assert _env(lib, _GEMMA_16, total_mib = 16311)["LLAMA_MOE_LAYER_MAJOR_BATCH"] == "8192"
    # -ub 2048 below 16 GB (a 15 GB T4, a 12 GB vision launch) keeps the library default.
    assert _env(lib, _GEMMA_16, total_mib = 15360) is None
    assert _env(lib, _GEMMA_16, total_mib = 12282) is None
    assert _env(lib, _B2048_U1024, total_mib = 12288)["LLAMA_MOE_LAYER_MAJOR_BATCH"] == "8192"
    for on in ("1", "on", "auto", ""):
        assert _env(lib, switch_env = {"UNSLOTH_MOE_GROUPS": on}) is not None
    assert _env(lib, env = {"LLAMA_MOE_LAYER_MAJOR_LOG": "1"}) is not None


@pytest.mark.parametrize("off", ["0", "off", "false", "no"])
def test_kill_switch(lib, off):
    assert _env(lib, switch_env = {"UNSLOTH_MOE_GROUPS": off}) is None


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
        {"LLAMA_ARG_CTX_SIZE": "8192"},
    ],
)
def test_inherited_settings_win(lib, env):
    assert _env(lib, env = env) is None


@pytest.mark.parametrize(
    "kw",
    [
        dict(family = False),
        dict(gpu_backend = "rocm"),
        dict(gpu_backend = "vulkan"),
        dict(single_gpu = False),
        dict(total_mib = None),
        dict(total_mib = 10240),
        dict(total_mib = 24564),
        dict(available_mib = None),
        dict(model_mib = None),
        # weights + extra group masks (6 x 177152 x 896 x 2 bytes = 1816 MiB) + 4 GiB spare
        dict(available_mib = 16223 + 1816 + 4096 - 1),
        dict(lib_dir = None),
    ],
)
def test_stands_down(lib, kw):
    assert _env(lib, **kw) is None


def test_host_room_bound(lib):
    assert _env(lib, available_mib = 16223 + 1817 + 4096) is not None


def test_library_must_advertise_the_controls(lib):
    (lib / "libllama.so.1").write_bytes(b"x\0")
    assert _env(lib) is None
    (lib / "libllama.so.1").write_bytes(b"x\0LLAMA_MOE_LAYER_MAJOR_UNION\0")
    (lib / "libllama-common.so.1").write_bytes(b"x\0")
    assert _env(lib) is None


@pytest.mark.parametrize(
    "cmd",
    [
        [a for a in _GEMMA_12 if a not in ("--moe-cache-mib", "auto")],
        _GEMMA_12 + ["--moe-cache-mib", "0"],
        _GEMMA_12 + ["--ubatch-size", "512"],
        _B2048_U1024 + ["--ubatch-size", "1536"],
        _GEMMA_12 + ["-c", "4096"],
        [a for a in _GEMMA_12 if a not in ("-c", "177152")],
        _GEMMA_12 + ["--batch-size"],
    ],
)
def test_plans_the_rule_does_not_cover(lib, cmd):
    assert _env(lib, cmd) is None


def test_moe_cache_mib_number_counts(lib):
    assert _env(lib, _GEMMA_12 + ["--moe-cache-mib", "5000"]) is not None


_HIP_AUTO_CMD = (
    "-m gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf --parallel 2 --flash-attn on -c 166400 "
    "--ubatch-size 2048 --cache-ram 3370 --fit on --kv-unified --fit-target 512 "
    "--model-draft mtp-gemma-4-26B-A4B-it.gguf --spec-type draft-mtp --spec-draft-n-max 2 "
    "--ctx-checkpoints 3 --load-mode none --mmproj mmproj-F16.gguf --moe-cache-mib auto"
).split()
_HIP_AUTO_PEAK = 20282212352  # Studio's pinned peak estimate on the RX 9060 XT (19342.6 MiB)


@pytest.fixture
def hip_auto(lib, monkeypatch):
    for key in ("UNSLOTH_MOE_CACHE", "UNSLOTH_MOE_GROUPS", "UNSLOTH_GEMMA_HIP_AUTO"):
        monkeypatch.delenv(key, raising = False)
    cards = [("ROCm0", "AMD Radeon RX 9060 XT (16304 MiB, 16236 MiB free)")]
    monkeypatch.setattr(lc.LlamaCppBackend, "_run_list_device_rows", staticmethod(lambda *_: cards))
    fitter = {"ok": True}
    monkeypatch.setattr(lc, "_fitter_has_marker", lambda *_: fitter["ok"])
    (lib / "libllama.so.1").write_bytes(
        b"LLAMA_MOE_LAYER_MAJOR_UNION\0LLAMA_LM_HOST_FAST\0LLAMA_MOE_LAYER_MAJOR_GROW_MIB\0"
        b"LLAMA_SHARE_COMPUTE_BUFFERS\0"
    )
    (lib / "libggml-base.so.1").write_bytes(b"GGML_ALLOC_CHECK_CHUNKS\0")

    def launch(
        argv = None,
        child = None,
        *,
        peak = _HIP_AUTO_PEAK,
        avail = 29583,
        total = 16304,
        arch = "gfx1200",
        switch_env = None,
    ):
        return lc._gemma_hip_auto_launch(
            list(_HIP_AUTO_CMD if argv is None else argv),
            {"GGML_CUDA_INPUT_BATCH": "1"} if child is None else child,
            str(lib / "llama-server"),
            available_mib = avail,
            peak_bytes = peak,
            total_mib = total,
            arch = arch,
            switch_env = switch_env,
        )

    launch.cards = cards
    launch.fitter = fitter
    return launch


def _with(
    flag,
    value,
    base = _HIP_AUTO_CMD,
):
    cmd = list(base)
    cmd[cmd.index(flag) + 1] = value
    return cmd


def test_gemma_hip_auto_default_on(hip_auto):
    trial, child = hip_auto()
    assert trial == _with("--fit-target", "1088")
    assert child == {
        "GGML_CUDA_INPUT_BATCH": "1",
        "LLAMA_SHARE_COMPUTE_BUFFERS": "1",
        "LLAMA_MOE_LAYER_MAJOR_BATCH": "8192",
        "LLAMA_LM_HOST_FAST": "1",
        "LLAMA_MOE_LAYER_MAJOR_GROW_MIB": "0",
    }
    # Text-only launches qualify too.
    text = [x for x in _HIP_AUTO_CMD if x not in ("--mmproj", "mmproj-F16.gguf")] + [
        "--no-mmproj-auto"
    ]
    assert hip_auto(text) is not None
    # The kill switch, and the MoE group / cache switches.
    for value in ("0", "off", "false"):
        assert hip_auto(switch_env = {"UNSLOTH_GEMMA_HIP_AUTO": value}) is None
    assert hip_auto(switch_env = {"UNSLOTH_GEMMA_HIP_AUTO": "1"}) is not None
    assert hip_auto(switch_env = {"UNSLOTH_MOE_GROUPS": "0"}) is None
    assert hip_auto(switch_env = {"UNSLOTH_MOE_CACHE": "0"}) is None


def test_gemma_hip_auto_vram_band_and_card(hip_auto):
    """16 GB class only; 12 / 20 / 24 GB cards and other architectures keep the stock launch."""
    for total in (12272, 15360, 20464, 24560, 32624, None):
        assert hip_auto(total = total) is None, total
    for total in (15872, 16304, 16368, 16896):
        hip_auto.cards[0] = ("ROCm0", f"AMD Radeon RX 9060 XT ({total} MiB, 15000 MiB free)")
        assert hip_auto(total = total) is not None, total
    for gfx in (
        "gfx1100",
        "gfx1101",
        "gfx1102",
        "gfx1200",
        "gfx1201",
        "gfx1201:xnack-",
        lambda: "gfx1200",
    ):
        assert hip_auto(arch = gfx) is not None, gfx
    for gfx in ("gfx1030", "gfx1151", "gfx1150", "gfx906", "gfx90a", lambda: "gfx1030"):
        assert hip_auto(arch = gfx) is None, gfx
    # No ROCm torch: the listed device name decides.
    cards = hip_auto.cards
    for name in (
        "AMD Radeon RX 9060 XT",
        "AMD Radeon RX 9070 XT",
        "AMD Radeon RX 7800 XT",
        "AMD Radeon PRO W7800",
    ):
        cards[0] = ("ROCm0", f"{name} (16304 MiB, 16100 MiB free)")
        assert hip_auto(arch = None) is not None, name
    for name in (
        "AMD Radeon RX 6800 XT",
        "AMD Radeon VII",
        "AMD Instinct MI50",
        "AMD Radeon Graphics",
    ):
        cards[0] = ("ROCm0", f"{name} (16304 MiB, 16100 MiB free)")
        assert hip_auto(arch = None) is None, name
    cards[0] = ("ROCm0", "AMD Radeon RX 9060 XT (24560 MiB, 24000 MiB free)")
    assert hip_auto() is None  # the listing disagrees with Studio's total
    cards[0] = ("Vulkan0", "AMD Radeon RX 9060 XT (16304 MiB, 16236 MiB free)")
    assert hip_auto() is None
    cards[0] = ("ROCm0", "AMD Radeon RX 9060 XT (16304 MiB, 16236 MiB free)")
    cards.append(("ROCm1", cards[0][1]))
    assert hip_auto() is None
    cards.pop()
    assert hip_auto() is not None


def test_gemma_hip_auto_any_auto_ctx(hip_auto):
    """Any Auto -c: the margin and the host need follow -c instead of a fixed band."""
    assert lc._gemma_hip_auto_margin_mib(166400) == 1088
    assert lc._gemma_hip_auto_margin_mib(65536) == 1088
    assert lc._gemma_hip_auto_margin_mib(200000) == 512 + 693
    assert lc._gemma_hip_auto_host_need_mib(166400) == 2861 + 3072
    for n in (32768, 65536, 131072, 159488, 166400):
        trial, _ = hip_auto(_with("-c", str(n)))
        assert trial[trial.index("--fit-target") + 1] == "1088", n
    trial, _ = hip_auto(_with("-c", "200000"), avail = 40000)
    assert trial[trial.index("--fit-target") + 1] == "1205"
    for n in ("auto", "0", "-1"):
        assert hip_auto(_with("-c", n)) is None, n
    # Host RAM: Studio's pinned peak plus the masks of a four-member group plus 3 GiB.
    need = 19343 + lc._gemma_hip_auto_host_need_mib(166400)
    assert hip_auto(avail = need) is not None
    assert hip_auto(avail = need - 2) is None
    assert hip_auto(_with("-c", "65536"), avail = need - 2) is not None
    assert hip_auto(peak = None) is None
    assert hip_auto(avail = None) is None


def test_gemma_hip_auto_plan_shape_and_build(hip_auto, lib):
    assert hip_auto() is not None
    for flag, value in (
        ("--fit-target", "900"),
        ("--moe-cache-mib", "2048"),
        ("--load-mode", "mmap"),
        ("--ubatch-size", "1024"),
        ("--flash-attn", "off"),
        ("--spec-type", "none"),
    ):
        assert hip_auto(_with(flag, value)) is None, flag
    assert hip_auto(_HIP_AUTO_CMD + ["--batch-size", "4096"]) is None
    assert hip_auto(_HIP_AUTO_CMD + ["--mmproj-url", "http://x"]) is None
    assert hip_auto([x for x in _HIP_AUTO_CMD if x != "--kv-unified"]) is None
    no_draft = list(_HIP_AUTO_CMD)
    del no_draft[no_draft.index("--model-draft") : no_draft.index("--model-draft") + 2]
    assert hip_auto(no_draft) is None
    for key in (
        *lc._GEMMA_HIP_AUTO_ENV,
        "LLAMA_MOE_CACHE_MATERIALIZE",
        "LLAMA_ARG_BATCH",
        "LD_PRELOAD",
    ):
        assert hip_auto(child = {key: "0"}) is None, key
    assert hip_auto(child = {"LLAMA_MOE_LAYER_MAJOR_LOG": "1"}) is not None
    hip_auto.fitter["ok"] = False
    assert hip_auto() is None
    hip_auto.fitter["ok"] = True
    (lib / "libggml-base.so.1").write_bytes(b"x\0")
    assert hip_auto() is None  # no #703 allocator check
    (lib / "libggml-base.so.1").write_bytes(b"GGML_ALLOC_CHECK_CHUNKS\0")
    (lib / "libllama.so.1").write_bytes(b"LLAMA_MOE_LAYER_MAJOR_UNION\0")
    assert hip_auto() is None  # no sharing / host-fast / growth controls
