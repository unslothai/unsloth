# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Default-on CUDA pins for Qwen4 DFlash2 launches: #682 fused depthwise conv
(``LLAMA_DFLASH2_CONV_FUSE=1``) and #683 restricted-vocab draft head view
(``LLAMA_DFLASH2_HEAD_VIEW=1``)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

CONV_FUSE = {"LLAMA_DFLASH2_CONV_FUSE": "1"}
HEAD_VIEW = {"LLAMA_DFLASH2_HEAD_VIEW": "1"}
BOTH = {**CONV_FUSE, **HEAD_VIEW}
KEYS = (*CONV_FUSE, *HEAD_VIEW)
GOLDEN = Path(__file__).resolve().parent / "fixtures" / "launch_plan" / "golden.txt"
PINNED = None  # a lib dir whose libraries carry both pins (set per module below)


def _build(lib_dir, libs):
    """Write fake libraries into lib_dir; each carries the env names listed for it."""
    for name, keys in libs.items():
        (lib_dir / name).write_bytes(b"x\0" + b"".join(k.encode() + b"\0" for k in keys))
    return lib_dir


@pytest.fixture(scope = "module", autouse = True)
def _pinned_build(tmp_path_factory):
    global PINNED
    PINNED = _build(tmp_path_factory.mktemp("pinned"), {"libllama.so": KEYS})


DFLASH_CMD = [
    "llama-server",
    "-m",
    "Qwen4-35B-A3B-UD-IQ3_XXS.gguf",
    "-md",
    "dflash-Qwen4-35B-A3B.gguf",
    "--spec-type",
    "draft-dflash",
    "--spec-draft-n-max",
    "3",
    "--parallel",
    "2",
    "--fit",
    "on",
    "--moe-cache-mib",
    "auto",
]


def _ours(out, env):
    """Launch env restricted to the two DFlash2 pins, or None when neither was added."""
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
    qwen4 = True,
    gemma4 = False,
    inkling2 = False,
    qwen38_gqa6 = False,
    qwen35moe = False,
    switch = None,
    lib_dir = "pinned",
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
        ),
        env,
    )


def test_qwen4_dflash_engages_both_pins_by_default():
    env = {"A": "1"}
    assert _pin(DFLASH_CMD, env) == {"A": "1", **BOTH}
    assert env == {"A": "1"}
    eq_cmd = [*DFLASH_CMD[:5], "--spec-type=draft-dflash", *DFLASH_CMD[7:]]
    assert _pin(eq_cmd) == BOTH
    no_cache = DFLASH_CMD[:-2]
    assert _pin(no_cache) == BOTH
    one_slot = [*DFLASH_CMD[:-4], "--parallel", "1"]
    assert _pin(one_slot) == BOTH
    # LLAMA_ARG_SPEC_TYPE also activates DFlash.
    no_flag = [
        a
        for i, a in enumerate(DFLASH_CMD)
        if a != "--spec-type" and DFLASH_CMD[i - 1] != "--spec-type"
    ]
    assert _pin(no_flag, {"LLAMA_ARG_SPEC_TYPE": "draft-dflash"}) == {
        "LLAMA_ARG_SPEC_TYPE": "draft-dflash",
        **BOTH,
    }


@pytest.mark.parametrize(
    "spec_args",
    [
        [],
        ["--spec-type", "none"],
        ["--spec-type", "draft-mtp"],
        ["--spec-type", "mtp"],
        ["--spec-type", "draft-dspark"],
    ],
)
def test_non_dflash_spec_types_not_engaged(spec_args):
    base = [
        a
        for i, a in enumerate(DFLASH_CMD)
        if a != "--spec-type" and DFLASH_CMD[i - 1] != "--spec-type"
    ]
    assert _pin([*base, *spec_args]) is None


def test_only_qwen4_gets_dflash2_pins():
    assert _pin(DFLASH_CMD, qwen4 = False) is None
    assert _pin(DFLASH_CMD, qwen4 = False, gemma4 = True) is None
    assert _pin(DFLASH_CMD, qwen4 = False, inkling2 = True) is None
    assert _pin(DFLASH_CMD, qwen4 = False, qwen38_gqa6 = True) is None
    assert _pin(DFLASH_CMD, qwen4 = False, qwen35moe = True) is None


def test_multi_gpu_not_engaged():
    assert _pin(DFLASH_CMD, single = False) is None


@pytest.mark.parametrize("backend", ["rocm", "vulkan", "metal", "sycl", "unified"])
def test_non_cuda_not_engaged(backend):
    assert _pin(DFLASH_CMD, backend = backend) is None


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_kill_switches_are_independent(value):
    assert _pin(DFLASH_CMD, switch = {"UNSLOTH_DFLASH2_CONV_FUSE": value}) == HEAD_VIEW
    assert _pin(DFLASH_CMD, switch = {"UNSLOTH_DFLASH2_HEAD_VIEW": value}) == CONV_FUSE
    assert (
        _pin(
            DFLASH_CMD,
            switch = {"UNSLOTH_DFLASH2_CONV_FUSE": value, "UNSLOTH_DFLASH2_HEAD_VIEW": value},
        )
        is None
    )


def test_kill_switches_read_from_process_env(monkeypatch):
    def run():
        out = lc._cuda_pin_env(
            DFLASH_CMD,
            {},
            gpu_backend = "cuda",
            single_gpu = True,
            gemma4 = False,
            qwen4 = True,
            lib_dir = PINNED,
        )
        return _ours(out, {})

    monkeypatch.delenv("UNSLOTH_DFLASH2_CONV_FUSE", raising = False)
    monkeypatch.delenv("UNSLOTH_DFLASH2_HEAD_VIEW", raising = False)
    assert run() == BOTH
    monkeypatch.setenv("UNSLOTH_DFLASH2_CONV_FUSE", "0")
    assert run() == HEAD_VIEW
    monkeypatch.setenv("UNSLOTH_DFLASH2_HEAD_VIEW", "0")
    assert run() is None


@pytest.mark.parametrize("value", ["0", "", "1"])
def test_inherited_values_win_independently(value):
    assert _pin(DFLASH_CMD, {"LLAMA_DFLASH2_CONV_FUSE": value}) == {
        "LLAMA_DFLASH2_CONV_FUSE": value,
        **HEAD_VIEW,
    }
    assert _pin(DFLASH_CMD, {"LLAMA_DFLASH2_HEAD_VIEW": value}) == {
        "LLAMA_DFLASH2_HEAD_VIEW": value,
        **CONV_FUSE,
    }
    assert (
        _pin(
            DFLASH_CMD,
            {"LLAMA_DFLASH2_CONV_FUSE": value, "LLAMA_DFLASH2_HEAD_VIEW": value},
        )
        is None
    )


def test_spawn_site_logs_dflash2_pins():
    src = Path(lc.__file__).read_text(encoding = "utf-8")
    j = src.index('"CUDA pins: %s."')
    block = src[j : j + 1500]
    assert "_LLAMA_DFLASH2_CONV_FUSE_ENV" in block
    assert "_LLAMA_DFLASH2_HEAD_VIEW_ENV" in block


def test_spawn_site_passes_the_lib_dir():
    src = Path(lc.__file__).read_text(encoding = "utf-8")
    j = src.index("else _cuda_pin_env(")
    assert "lib_dir = _llama_lib_dir(binary) if binary else None," in src[j : j + 2000]


def test_build_without_the_pins_gets_none(tmp_path):
    assert _pin(DFLASH_CMD, lib_dir = None) is None
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert _pin(DFLASH_CMD, lib_dir = _build(tmp_path / "a", {"libllama.so": ()})) is None
    # The env name must end at a NUL, so a longer name does not count.
    longer = {"libllama.so": [k + "_X" for k in KEYS]}
    assert _pin(DFLASH_CMD, lib_dir = _build(tmp_path / "b", longer)) is None


@pytest.mark.parametrize("pin", [CONV_FUSE, HEAD_VIEW])
def test_each_pin_needs_its_own_marker(tmp_path, pin):
    assert _pin(DFLASH_CMD, lib_dir = _build(tmp_path, {"libllama.so": tuple(pin)})) == pin


def test_windows_build_markers(tmp_path):
    assert _pin(DFLASH_CMD, lib_dir = _build(tmp_path, {"llama.dll": KEYS})) == BOTH


def test_golden_cells_carry_the_pins():
    """The published release has both pins; only launches that draft with DFlash2 on NVIDIA carry them."""
    rows = GOLDEN.read_text(encoding = "utf-8").splitlines()
    for key in KEYS:
        got = [r for r in rows if f"{key}=1" in r]
        assert got, key
        assert all(r.startswith("cuda-") and "dflash:" in r for r in got), key
