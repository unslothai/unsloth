# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402
from utils import binary_scan  # noqa: E402

KERNELS = {
    "GGML_HIP_MOE_FFN_WMMA": "1",
    "GGML_HIP_GDN_CHUNK16": "1",
    "GGML_HIP_LI_WMMA": "1",
    "GGML_HIP_MM_F32_WMMA": "1",
}
FUSE = {"GGML_HIP_HC_PROMPT_FUSE": "1"}
UPMIX = {"GGML_HIP_HC_UPMIX": "1"}
MASK = {"LLAMA_QSA_BIT_MASK": "1", "LLAMA_QSA_COMPACT_INDEXER": "1", "GGML_HIP_FA_256_GROUP": "1"}
ALL = {**KERNELS, **UPMIX, **MASK}
HIP = (*KERNELS, *UPMIX, "GGML_HIP_FA_256_GROUP")
LLAMA = ("LLAMA_QSA_BIT_MASK", "LLAMA_QSA_COMPACT_ALLFIT")
GROUP = "UNSLOTH_HIP_PROMPT_KERNELS"
RESIDENT = ["--parallel", "1", "--flash-attn", "on", "-c", "243456", "-ngl", "-1", "--fit", "off"]


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    for row in lc._PIN_OPT_INS:
        monkeypatch.delenv(row.switch, raising = False)
        monkeypatch.delenv(row.env, raising = False)
    for name in (GROUP, "LLAMA_QSA_COMPACT_INDEXER", "UNSLOTH_QWEN4_QSA_COMPACT"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(lc.sys, "platform", "linux")
    binary_scan.clear()
    yield
    binary_scan.clear()


def _build(
    path,
    hip = HIP,
    llama = LLAMA,
    hip_name = "libggml-hip.so",
    llama_name = "libllama.so",
):
    path.mkdir(parents = True, exist_ok = True)
    for name, keys in ((hip_name, hip), (llama_name, llama)):
        (path / name).write_bytes(b"x\0" + b"".join(k.encode() + b"\0" for k in keys))
    (path / "llama-server").write_bytes(b"\x7fELF" + b"\0" * 64)
    return str(path / "llama-server")


def _run(
    binary,
    args = RESIDENT,
    env = FUSE,
    arch = "qwen4exp",
    backend = "rocm",
    gfx = "gfx1201",
    n_gpus = 1,
):
    env = dict(env)
    before = dict(env)
    lc._pin_opt_in_env(
        [binary, "-m", "m.gguf", *args],
        env,
        architecture = arch,
        backend = backend,
        n_gpus = n_gpus,
        hip_arch = gfx,
    )
    assert all(env[k] == v for k, v in before.items())
    return {k: v for k, v in env.items() if k not in before}


def test_whole_qwen4_on_one_rdna4_card(tmp_path):
    binary = _build(tmp_path)
    assert _run(binary) == ALL
    assert _run(binary, gfx = "GFX1201:sramecc-:xnack-") == ALL
    assert _run(binary, [*RESIDENT, "--spec-type", "draft-mtp"]) == ALL


CACHED = ["--parallel", "2", "--fit", "on", "--moe-cache-mib", "auto"]
CACHED_ALL = {k: v for k, v in {**KERNELS, **UPMIX, **FUSE}.items() if k != "GGML_HIP_MOE_FFN_WMMA"}


def test_an_rx_9060_xt_with_the_expert_cache(tmp_path):
    binary = _build(tmp_path, hip = (*HIP, *FUSE))
    assert _run(binary, CACHED, env = {}, gfx = "gfx1200") == CACHED_ALL
    assert _run(binary, CACHED, env = {}, gfx = "gfx1201") == {}
    assert _run(binary, CACHED, env = {}, gfx = "gfx1200", arch = "gemma4") == {}
    assert _run(binary, RESIDENT, env = {}, gfx = "gfx1200") == {}


Q8 = ["--kv-unified", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
Q8_ALL = {**MASK, "GGML_HIP_FA_256_Q8": "1"}


def _q8(
    binary,
    *args,
    base = CACHED,
    **kw,
):
    got = _run(binary, [*base, *Q8, *args], env = {}, **kw)
    return {k: v for k, v in got.items() if k in Q8_ALL}


def test_q8_kv_takes_the_grouped_kernel(tmp_path):
    binary = _build(tmp_path, hip = (*HIP, *FUSE, "GGML_HIP_FA_256_Q8"))
    assert _q8(binary, gfx = "gfx1200") == Q8_ALL
    assert _q8(binary, gfx = "gfx1201") == Q8_ALL
    assert _q8(binary, base = RESIDENT, gfx = "gfx1201") == Q8_ALL
    assert _q8(binary, gfx = "gfx1100") == _q8(binary, gfx = "gfx1030") == {}
    assert _q8(binary, gfx = "gfx1200", arch = "gemma4") == {}
    assert _q8(binary, "--cache-type-v", "f16", gfx = "gfx1200") == {}
    assert _q8(binary, "--flash-attn", "off", gfx = "gfx1200") == {}
    assert _q8(binary, "--no-kv-unified", gfx = "gfx1200") == {}
    assert _q8(binary, "--no-kv-unified", "--parallel", "1", gfx = "gfx1200") == Q8_ALL


def test_q8_kv_needs_the_new_kernel(tmp_path):
    assert _q8(_build(tmp_path / "old", hip = (*HIP, *FUSE)), gfx = "gfx1200") == {}
    new = (*HIP, *FUSE, "GGML_HIP_FA_256_Q8")
    assert _q8(_build(tmp_path / "half", hip = new, llama = LLAMA[:1]), gfx = "gfx1200") == {}


@pytest.mark.parametrize(
    "name",
    [
        "UNSLOTH_HIP_FA_256_Q8",
        "UNSLOTH_HIP_FA_256_GROUP",
        "UNSLOTH_QSA_BIT_MASK",
        "UNSLOTH_QWEN4_QSA_COMPACT",
        GROUP,
    ],
)
def test_kill_switches_of_the_grouped_kernel_with_q8_kv(tmp_path, monkeypatch, name):
    monkeypatch.setenv(name, "0")
    binary = _build(tmp_path, hip = (*HIP, *FUSE, "GGML_HIP_FA_256_Q8"))
    assert _q8(binary, gfx = "gfx1200") == {}


def test_kill_switches_of_the_rx_9060_xt(tmp_path, monkeypatch):
    binary = _build(tmp_path, hip = (*HIP, *FUSE))
    monkeypatch.setenv("UNSLOTH_HIP_HC_PROMPT_FUSE", "off")
    left = {k: v for k, v in CACHED_ALL.items() if k not in (*FUSE, *UPMIX)}
    assert _run(binary, CACHED, env = {}, gfx = "gfx1200") == left
    monkeypatch.setenv(GROUP, "0")
    assert _run(binary, CACHED, env = {}, gfx = "gfx1200") == {}


GFX11 = {"GGML_HIP_PROMPT_GFX11": "1"}
STRIX_ALL = {**GFX11, **KERNELS, **UPMIX, "GGML_HIP_FA_256_GROUP": "1"}
STRIX_HIP = (*HIP, *GFX11)
STRIX = [
    *("--parallel", "4", "--flash-attn", "on", "-c", "1048576", "--ubatch-size", "1024"),
    *("-ngl", "-1", "--fit", "off", "--kv-unified", "--spec-type", "draft-mtp"),
]


def _strix(
    binary,
    args = STRIX,
    env = FUSE,
    backend = "unified",
    gfx = "gfx1151",
    **kw,
):
    return _run(binary, args, env, backend = backend, gfx = gfx, **kw)


@pytest.mark.parametrize("backend", ["rocm", "unified"])
@pytest.mark.parametrize("n_gpus", [None, 1])
def test_strix_halo(tmp_path, backend, n_gpus):
    binary = _build(tmp_path, hip = STRIX_HIP)
    assert _strix(binary, backend = backend, n_gpus = n_gpus) == STRIX_ALL
    assert _strix(binary, gfx = "GFX1151:xnack-") == STRIX_ALL
    assert _strix(binary, RESIDENT) == STRIX_ALL


@pytest.mark.parametrize(
    "kw",
    [
        *({"gfx": g} for g in ("gfx1150", "gfx1152", "gfx1153", "gfx1100", "gfx1030", "", None)),
        *({"backend": b} for b in ("cuda", "vulkan", "cpu", "unknown")),
        *({"arch": a} for a in ("gemma4", "inkling2", "nemochonk", "qwen35")),
        {"n_gpus": 2},
    ],
)
def test_strix_halo_only_as_measured(tmp_path, kw):
    assert _strix(_build(tmp_path, hip = STRIX_HIP), **kw) == {}


@pytest.mark.parametrize(
    "extra",
    [
        ["--fit", "on"],
        ["--moe-cache-mib", "auto"],
        ["-ngl", "0"],
        ["-ngl", "20"],
        ["-ot", "exps=CPU"],
        ["--n-cpu-moe", "4"],
        ["--no-kv-offload"],
        ["--device", "none"],
        ["--flash-attn", "off"],
        ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"],
        ["--cache-type-v", "q8_0"],
    ],
)
def test_strix_halo_needs_the_whole_model_and_f16_kv(tmp_path, extra):
    assert _strix(_build(tmp_path, hip = STRIX_HIP), [*STRIX, *extra]) == {}


@pytest.mark.parametrize("missing", STRIX_HIP)
def test_strix_halo_library_without_one_switch(tmp_path, missing):
    got = _strix(_build(tmp_path, hip = [k for k in STRIX_HIP if k != missing]))
    left = {k: v for k, v in STRIX_ALL.items() if k != missing}
    assert got == ({} if missing in GFX11 else left)


def test_strix_halo_read_kernel_needs_the_fusion(tmp_path):
    left = {k: v for k, v in STRIX_ALL.items() if k not in UPMIX}
    assert _strix(_build(tmp_path, hip = STRIX_HIP), env = {}) == left


def test_strix_halo_kill_switches(tmp_path, monkeypatch):
    binary = _build(tmp_path, hip = STRIX_HIP)
    for name in (GROUP, "UNSLOTH_HIP_PROMPT_GFX11"):
        monkeypatch.setenv(name, "0")
        assert _strix(binary) == {}
        monkeypatch.delenv(name)
    monkeypatch.setenv("UNSLOTH_HIP_FA_256_GROUP", "off")
    left = {k: v for k, v in STRIX_ALL.items() if k != "GGML_HIP_FA_256_GROUP"}
    assert _strix(binary) == left


@pytest.mark.parametrize("name", STRIX_ALL)
def test_strix_halo_user_value_wins(tmp_path, name):
    got = _strix(_build(tmp_path, hip = STRIX_HIP), env = {**FUSE, name: "0"})
    assert got == ({} if name in GFX11 else {k: v for k, v in STRIX_ALL.items() if k != name})


def test_strix_halo_on_windows(tmp_path, monkeypatch):
    binary = _build(tmp_path, hip = STRIX_HIP, hip_name = "ggml-hip.dll", llama_name = "llama.dll")
    assert _strix(binary) == STRIX_ALL
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _strix(binary) == STRIX_ALL
    assert _strix(binary, backend = "rocm", n_gpus = None) == STRIX_ALL
    assert _strix(binary, [*STRIX, "--fit", "on"]) == {}
    assert _strix(binary, backend = "vulkan") == {}
    assert _strix(binary, [*STRIX, "--cache-type-v", "q8_0"]) == {}
    assert _strix(binary, [*STRIX, "-ngl", "20"]) == {}
    for gfx in ("gfx1100", "gfx1200", "gfx1201"):
        assert _strix(binary, gfx = gfx) == {}
        assert _strix(binary, RESIDENT, gfx = gfx, backend = "rocm") == {}
    monkeypatch.setenv(GROUP, "0")
    assert _strix(binary) == {}
    monkeypatch.delenv(GROUP)
    monkeypatch.setattr(lc, "_HIP_PROMPT_GFX11_WINDOWS", frozenset())
    assert _strix(binary) == {}


def test_strix_halo_keeps_its_micro_batch(tmp_path, monkeypatch):
    assert not _raise(
        _build(tmp_path, hip = STRIX_HIP), monkeypatch, gfx = "gfx1151", backend = "unified"
    )


def _gguf(path, arch, n_embd, n_expert):
    def text(s):
        return struct.pack("<Q", len(s)) + s.encode()

    keys = [text("general.architecture") + struct.pack("<I", 8) + text(arch)]
    for name, value in (("embedding_length", n_embd), ("expert_count", n_expert)):
        keys.append(text(f"{arch}.{name}") + struct.pack("<II", 4, value))
    path.write_bytes(struct.pack("<IIQQ", 0x46554747, 3, 0, len(keys)) + b"".join(keys))
    return ["-m", str(path)]


MOE = {
    "qwen35moe": (
        256,
        {
            **GFX11,
            "GGML_HIP_MOE_FFN_WMMA": "1",
            "GGML_HIP_GDN_CHUNK16": "1",
            "GGML_HIP_MM_F32_WMMA": "1",
            "GGML_HIP_FA_256_GROUP": "1",
        },
    ),
    "lfm2moe": (64, {**GFX11, "GGML_HIP_MOE_FFN_WMMA": "1", "GGML_HIP_MM_F32_WMMA": "1"}),
}
MOE_ARGS = ["--parallel", "4", "--flash-attn", "on", "-c", "131072", "-ngl", "-1", "--fit", "off"]


def _moe(
    tmp_path,
    arch,
    extra = (),
    *,
    n_embd = 2048,
    n_expert = None,
    hip = STRIX_HIP,
    env = {},
    **kw,
):
    n_expert = MOE[arch][0] if n_expert is None else n_expert
    model = _gguf(tmp_path / "moe.gguf", arch, n_embd, n_expert)
    binary_scan.clear()
    args = [*MOE_ARGS, *model, *extra]
    return _strix(_build(tmp_path, hip = hip), args, env, arch = arch, **kw)


@pytest.mark.parametrize("arch", MOE)
def test_strix_halo_two_more_moe_models(tmp_path, arch):
    assert _moe(tmp_path, arch) == MOE[arch][1]
    assert _moe(tmp_path, arch, backend = "rocm", n_gpus = None) == MOE[arch][1]
    assert _moe(tmp_path, arch, env = FUSE) == MOE[arch][1]


@pytest.mark.parametrize("arch", MOE)
@pytest.mark.parametrize(
    "kw",
    [
        *({"gfx": g} for g in ("gfx1150", "gfx1100", "gfx1200", "gfx1201", "", None)),
        *({"backend": b} for b in ("cuda", "vulkan", "cpu", "unknown")),
        {"n_gpus": 2},
        {"n_embd": 3072},
        {"n_expert": 32},
        {"extra": ["--fit", "on"]},
        {"extra": ["--moe-cache-mib", "auto"]},
        {"extra": ["-ngl", "20"]},
        {"extra": ["-ot", "exps=CPU"]},
        {"extra": ["--no-kv-offload"]},
        {"extra": ["--flash-attn", "off"]},
        {"extra": ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]},
        {"extra": ["-m", "gone.gguf"]},
    ],
    ids = str,
)
def test_strix_halo_moe_only_as_measured(tmp_path, arch, kw):
    assert _moe(tmp_path, arch, **kw) == {}


@pytest.mark.parametrize("arch", MOE)
def test_strix_halo_moe_switches(tmp_path, monkeypatch, arch):
    want = MOE[arch][1]
    for name in want:
        left = {} if name in GFX11 else {k: v for k, v in want.items() if k != name}
        assert _moe(tmp_path, arch, env = {name: "0"}) == left
        assert _moe(tmp_path, arch, hip = [k for k in STRIX_HIP if k != name]) == left
        switch = name.replace("GGML_", "UNSLOTH_")
        monkeypatch.setenv(switch, "off")
        assert _moe(tmp_path, arch) == left
        monkeypatch.delenv(switch)
    monkeypatch.setenv(GROUP, "0")
    assert _moe(tmp_path, arch) == {}
    monkeypatch.delenv(GROUP)
    monkeypatch.setattr(lc.sys, "platform", "win32")
    monkeypatch.setattr(lc, "_HIP_PROMPT_GFX11_WINDOWS", frozenset({arch}))
    assert _moe(tmp_path, arch) == want
    monkeypatch.setattr(lc, "_HIP_PROMPT_GFX11_WINDOWS", frozenset({"qwen4exp"}))
    assert _moe(tmp_path, arch) == {}


@pytest.mark.parametrize("arch", MOE)
def test_strix_halo_moe_on_windows_as_shipped(tmp_path, monkeypatch, arch):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _moe(tmp_path, arch) == MOE[arch][1]
    assert _moe(tmp_path, arch, ["--fit", "on"]) == {}
    assert _moe(tmp_path, arch, backend = "vulkan") == {}
    monkeypatch.setenv(GROUP, "off")
    assert _moe(tmp_path, arch) == {}


def test_the_gfx11_switch_leaves_the_rdna4_cards_as_they_are(tmp_path):
    binary = _build(tmp_path, hip = (*STRIX_HIP, *FUSE))
    assert _run(binary) == ALL
    assert _run(binary, CACHED, env = {}, gfx = "gfx1200") == CACHED_ALL


def test_the_read_kernel_needs_the_fusion(tmp_path):
    assert _run(_build(tmp_path), env = {}) == {**KERNELS, **MASK}


@pytest.mark.parametrize("gfx", ["gfx1200", "gfx1100", "gfx1151", "gfx1030", "gfx942", "", None])
def test_unmeasured_cards_stay_off(tmp_path, gfx):
    assert _run(_build(tmp_path), gfx = gfx) == {}


@pytest.mark.parametrize("backend", ["cuda", "vulkan", "unified", "cpu", "unknown"])
def test_only_the_rocm_backend(tmp_path, backend):
    assert _run(_build(tmp_path), backend = backend) == {}


@pytest.mark.parametrize("arch", ["gemma4", "inkling2", "nemochonk", "qwen35"])
def test_only_qwen4(tmp_path, arch):
    assert _run(_build(tmp_path), arch = arch) == {}


def test_two_gpus_stay_off(tmp_path):
    assert _run(_build(tmp_path), n_gpus = 2) == {}


@pytest.mark.parametrize(
    "extra",
    [
        ["--fit", "on"],
        ["--moe-cache-mib", "auto"],
        ["-ngl", "20"],
        ["-ot", "exps=CPU"],
        ["--n-cpu-moe", "4"],
        ["--no-kv-offload"],
    ],
)
def test_a_split_model_stays_off(tmp_path, extra):
    assert _run(_build(tmp_path), [*RESIDENT, *extra]) == {}


@pytest.mark.parametrize(
    "extra",
    [
        ["--parallel", "2"],
        ["--flash-attn", "off"],
        ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"],
        ["--cache-type-v", "q8_0"],
    ],
)
def test_the_mask_needs_one_slot_flash_attention_and_f16_kv(tmp_path, extra):
    assert _run(_build(tmp_path), [*RESIDENT, *extra]) == {**KERNELS, **UPMIX}


@pytest.mark.parametrize("missing", HIP)
def test_each_kernel_waits_for_its_own_switch(tmp_path, missing):
    got = _run(_build(tmp_path, hip = [k for k in HIP if k != missing]))
    gone = set(MASK) if missing == "GGML_HIP_FA_256_GROUP" else {missing}
    assert got == {k: v for k, v in ALL.items() if k not in gone}


@pytest.mark.parametrize("missing", LLAMA)
def test_the_mask_needs_both_libraries(tmp_path, missing):
    got = _run(_build(tmp_path, llama = [k for k in LLAMA if k != missing]))
    assert got == {**KERNELS, **UPMIX}


def test_a_release_without_the_pins_is_left_alone(tmp_path):
    assert _run(_build(tmp_path, hip = ("GGML_HIP_HC_PROMPT_FUSE",), llama = ())) == {}


def test_the_switch_must_sit_in_the_rocm_library(tmp_path):
    assert _run(_build(tmp_path, hip_name = "libggml-cuda.so")) == {}


def test_windows_stays_off(tmp_path, monkeypatch):
    binary = _build(tmp_path, hip_name = "ggml-hip.dll", llama_name = "llama.dll")
    assert _run(binary) == ALL
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _run(binary) == {} and not _raise(binary, monkeypatch)


def test_kill_switches(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    monkeypatch.setenv(GROUP, "0")
    assert _run(binary) == {}
    monkeypatch.delenv(GROUP)
    monkeypatch.setenv("UNSLOTH_HIP_MOE_FFN_WMMA", "off")
    assert _run(binary) == {k: v for k, v in ALL.items() if k != "GGML_HIP_MOE_FFN_WMMA"}
    monkeypatch.setenv("UNSLOTH_QSA_BIT_MASK", "0")
    assert not set(MASK) & set(_run(binary))


@pytest.mark.parametrize("name", [*KERNELS, *UPMIX, "GGML_HIP_FA_256_GROUP"])
def test_a_user_value_wins(tmp_path, name):
    got = _run(_build(tmp_path), env = {**FUSE, name: "0"})
    assert got == {k: v for k, v in ALL.items() if k != name}


@pytest.mark.parametrize("name", ["LLAMA_QSA_BIT_MASK", "LLAMA_QSA_COMPACT_INDEXER"])
def test_a_user_value_turns_the_mask_off(tmp_path, name):
    got = _run(_build(tmp_path), env = {**FUSE, name: "0"})
    assert got == {**KERNELS, **UPMIX}


def test_the_compact_indexer_switch_keeps_the_mask_off(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    monkeypatch.setenv("UNSLOTH_QWEN4_QSA_COMPACT", "off")
    assert _run(binary) == {**KERNELS, **UPMIX}
    assert not _raise(binary, monkeypatch)
    explicit = {"LLAMA_QSA_COMPACT_INDEXER": "1"}
    assert set(MASK) - set(explicit) <= set(_run(binary, env = {**FUSE, **explicit}))
    assert _raise(binary, monkeypatch, env = explicit)


def _raise(
    binary,
    monkeypatch,
    gfx = "gfx1201",
    backend = "rocm",
    **kw,
):
    b = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    monkeypatch.setattr(b, "_mtp_draft_gpu_backend", lambda _b: backend, raising = False)
    monkeypatch.setattr(
        b, "_rocm_arch_by_physical_id", lambda: {0: gfx} if gfx else {}, raising = False
    )
    args = dict(
        gpu_ids = [0],
        gpu_count = 1,
        n_ctx = 243456,
        n_parallel = 1,
        flash_attn = True,
        extra_args = None,
        cache_type_kv = None,
        env = {},
    )
    args.update(kw)
    return b._hip_bit_mask_raise(binary, **args)


def test_the_larger_prompt_batch_follows_the_mask(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    assert _raise(binary, monkeypatch)
    assert _raise(binary, monkeypatch, cache_type_kv = "f16")
    assert _raise(binary, monkeypatch, cache_type_kv = "q8_0")
    assert _raise(binary, monkeypatch, extra_args = ["--top-k", "20"])
    assert _raise(binary, monkeypatch, n_ctx = lc._HIP_BIT_MASK_UBATCH_MIN_CTX)
    for bad in (
        {"n_ctx": lc._HIP_BIT_MASK_UBATCH_MIN_CTX - 1},
        {"n_parallel": 2},
        {"flash_attn": False},
        {"cache_type_kv": "q4_0"},
        {"extra_args": ["--cache-type-k", "q8_0"]},
        {"extra_args": ["-c", "262144"]},
        {"extra_args": ["--parallel", "2"]},
        {"extra_args": ["-np", "2"]},
        {"extra_args": ["--flash-attn", "off"]},
        {"extra_args": ["--no-kv-offload"]},
        {"extra_args": ["--fit", "on"]},
        {"extra_args": ["-ngl", "99"]},
        {"extra_args": ["-ot", "exps=ROCm0"]},
        {"extra_args": ["--spec-draft-ngl", "0"]},
        {"env": {"LLAMA_ARG_NO_KV_OFFLOAD": "1"}},
        {"env": {"LLAMA_ARG_CACHE_TYPE_V": "q8_0"}},
        {"env": {"LLAMA_ARG_CTX_SIZE": "262144"}},
        {"env": {"LLAMA_QSA_BIT_MASK": "0"}},
        {"env": {"LLAMA_QSA_BIT_MASK": "1"}},
        {"env": {"LLAMA_QSA_COMPACT_INDEXER": "0"}},
        {"gpu_ids": []},
        {"gpu_ids": [0, 1]},
        {"gpu_count": 2},
        {"gfx": "gfx1200"},
        {"gfx": None},
        {"backend": "vulkan"},
    ):
        assert not _raise(binary, monkeypatch, **bad), bad
    for name in (GROUP, "UNSLOTH_QSA_BIT_MASK"):
        monkeypatch.setenv(name, "0")
        assert not _raise(binary, monkeypatch), name
        monkeypatch.delenv(name)
    monkeypatch.setenv("UNSLOTH_HIP_Q8_KV_UBATCH", "0")
    assert _raise(binary, monkeypatch)
    assert not _raise(binary, monkeypatch, cache_type_kv = "q8_0")


@pytest.mark.parametrize("missing", ["GGML_HIP_FA_256_GROUP", *LLAMA])
def test_no_larger_batch_without_the_mask_in_both_libraries(tmp_path, monkeypatch, missing):
    binary = _build(
        tmp_path, hip = [k for k in HIP if k != missing], llama = [k for k in LLAMA if k != missing]
    )
    assert not _raise(binary, monkeypatch)
