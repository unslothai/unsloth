# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The INT8 attention f2bf16 helpers match __float2bfloat16_rn, including NaN and Inf.
They are compiled as host C, so no GPU is needed."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

from core.inference import diffusion_int8_attention_cuda as K

_SOURCES = {"KERNEL_SOURCE": K.KERNEL_SOURCE, "QUANT_SOURCE": K.QUANT_SOURCE}
_HELPER = re.compile(r"__device__ __forceinline__ u32 f2bf16\(float x\) \{.*?\n\}", re.S)
_BIAS = "0x7fffu + ((u >> 16) & 1u)"


def _helpers(source: str) -> list:
    return _HELPER.findall(source)


def test_every_bf16_rounding_goes_through_the_nan_safe_helper():
    for name, source in _SOURCES.items():
        rest = _HELPER.sub("", source)
        assert _BIAS not in rest, f"{name} rounds fp32 to bf16 outside f2bf16"
    assert _helpers(K.KERNEL_SOURCE) and "f2bf16(x00)" in K.KERNEL_SOURCE
    assert _helpers(K.QUANT_SOURCE) and "f2bf16(y)" in K.QUANT_SOURCE


def _inputs() -> np.ndarray:
    specials = [
        0x7F800000,
        0xFF800000,  # +-Inf
        0x7F800001,
        0x7F807FFF,
        0x7F808000,
        0x7F80FFFF,
        0x7F810000,
        0x7FBFFFFF,  # signalling NaN payloads
        0x7FC00000,
        0x7FC08000,
        0x7FFF8000,
        0x7FFFFFFF,  # quiet NaN payloads
        0xFF800001,
        0xFF808000,
        0xFFC00000,
        0xFFFFFFFF,  # negative NaNs
        0x00000000,
        0x80000000,
        0x00000001,
        0x007FFFFF,
        0x00008000,
        0x00018000,  # zeros, subnormals, ties
        0x7F7FFFFF,
        0xFF7FFFFF,
        0x7F7F8000,
        0x7F7F7FFF,  # largest finite: rounds to Inf / stays
        0x3F808000,
        0x3F818000,
        0x3F807FFF,
        0x3F800001,  # ties to even both ways
    ]
    rng = np.random.default_rng(0)
    rand = rng.integers(0, 1 << 32, size = 200_000, dtype = np.uint64).astype(np.uint32)
    nan_payloads = (
        rng.integers(1, 1 << 23, size = 4096, dtype = np.uint64).astype(np.uint32) | 0x7F800000
    )
    return np.concatenate(
        [np.array(specials, dtype = np.uint32), rand, nan_payloads, nan_payloads | 0x80000000]
    )


def _msvc_env() -> dict | None:
    """The environment Studio's own Windows build loads (vcvars64.bat via vswhere), or None outside Windows or
    without Visual Studio."""
    if sys.platform != "win32":
        return None
    try:
        from core import _xpu_triton_toolchain as toolchain
        vcvars = toolchain._vcvars_path()
        env = toolchain._vcvars_environment(vcvars) if vcvars else None
    except Exception:  # noqa: BLE001 -- no Visual Studio found: the caller skips
        return None
    return {**os.environ, **env} if env else None


def _host_compiler() -> tuple[str, str, dict | None] | None:
    """(compiler, flavour, env): a gcc-style ``cc`` / ``gcc`` / ``clang`` on PATH, else MSVC ``cl`` (on PATH, as in a
    Developer Prompt, or through vcvars64.bat as Studio's Windows build finds it). None when there is no compiler."""
    for name in ("cc", "gcc", "clang"):
        found = shutil.which(name)
        if found:
            return found, "gcc", None
    found = shutil.which("cl")
    if found:
        return found, "msvc", None
    env = _msvc_env()
    if env is not None:
        found = shutil.which("cl", path = env.get("PATH"))
        if found:
            return found, "msvc", env
    return None


def _run_helper(helper: str, tmp_path, bits: np.ndarray) -> np.ndarray:
    compiler = _host_compiler()
    if compiler is None:
        pytest.skip("no host C compiler (cc, gcc, clang or MSVC cl) to run the device helper")
    cc, flavour, env = compiler
    src = tmp_path / "f2bf16.c"
    src.write_text(
        "#include <stdio.h>\n#include <string.h>\n#include <stdint.h>\n#include <stdbool.h>\n"
        "typedef unsigned int u32;\n#define __device__\n#define __forceinline__ static inline\n"
        "static inline u32 __float_as_uint(float x) { u32 u; memcpy(&u, &x, 4); return u; }\n"
        + helper
        + "\nint main(int argc, char** argv) {\n"
        '  FILE* in = fopen(argv[1], "rb"); FILE* out = fopen(argv[2], "wb"); u32 u;\n'
        "  while (fread(&u, 4, 1, in) == 1) { float f; memcpy(&f, &u, 4); unsigned short h = (unsigned short)f2bf16(f);"
        " fwrite(&h, 2, 1, out); }\n  fclose(in); fclose(out); return 0;\n}\n"
    )
    exe = tmp_path / ("f2bf16.exe" if sys.platform == "win32" else "f2bf16")
    if flavour == "msvc":
        argv = [cc, "/nologo", "/O2", "/TC", f"/Fe{exe}", f"/Fo{tmp_path}{os.sep}", str(src)]
    else:
        argv = [cc, "-O2", "-std=c99", "-o", str(exe), str(src)]
    subprocess.run(argv, check = True, cwd = str(tmp_path), env = env)
    (tmp_path / "in.bin").write_bytes(bits.astype("<u4").tobytes())
    subprocess.run([str(exe), str(tmp_path / "in.bin"), str(tmp_path / "out.bin")], check = True)
    return np.frombuffer((tmp_path / "out.bin").read_bytes(), dtype = "<u2")


def _reference(bits: np.ndarray) -> np.ndarray:
    b = bits.astype(np.uint64)
    rounded = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)
    nan = (bits & 0x7FFFFFFF) > 0x7F800000
    return np.where(nan, np.uint16(0x7FFF), rounded)


@pytest.mark.parametrize("name", sorted(_SOURCES))
def test_f2bf16_matches_float2bfloat16_rn(name, tmp_path):
    helpers = _helpers(_SOURCES[name])
    assert helpers, f"{name} has no f2bf16"
    bits = _inputs()
    want = _reference(bits)
    for i, helper in enumerate(helpers):
        d = tmp_path / str(i)
        os.makedirs(d)
        got = _run_helper(helper, d, bits)
        bad = np.nonzero(got != want)[0]
        assert bad.size == 0, [
            f"{bits[j]:#010x} -> {got[j]:#06x}, want {want[j]:#06x}" for j in bad[:8]
        ]
        f = np.frombuffer(bits.astype("<u4").tobytes(), dtype = "<f4")
        g = np.frombuffer((got.astype(np.uint32) << 16).astype("<u4").tobytes(), dtype = "<f4")
        assert np.array_equal(np.isnan(f), np.isnan(g))
        inf = np.isinf(f)
        assert np.array_equal(g[inf], f[inf])


def test_reference_matches_torch_on_finite_and_specials():
    torch = pytest.importorskip("torch")
    bits = _inputs()
    t = torch.from_numpy(bits.view(np.int32).copy()).view(torch.float32).to(torch.bfloat16)
    tb = t.view(torch.int16).numpy().view(np.uint16)
    want = _reference(bits)
    f = bits.view(np.float32)
    finite = np.isfinite(f)
    assert np.array_equal(tb[finite], want[finite])
    assert np.array_equal(np.isnan(f), np.isnan(t.float().numpy()))
    inf = np.isinf(f)
    assert np.array_equal(t.float().numpy()[inf], f[inf])


_CL_SHIM = """import os, subprocess, sys
args = sys.argv[1:]
with open(LOG, "a") as fh:
    fh.write(" ".join(args) + "\\n")
out = [a[3:] for a in args if a.startswith("/Fe")][0]
srcs = [a for a in args if a.endswith(".c")]
env = dict(os.environ, PATH = HOST_PATH)
sys.exit(subprocess.call([GCC, "-O2", "-std=c99", "-o", out] + srcs, env = env))
"""


def _cl_shim(directory, log) -> None:
    """A ``cl`` on PATH that takes MSVC's spelling and builds with the gcc beside it (no cc / gcc / clang on PATH)."""
    gcc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    shim = directory / "cl"
    head = f"#!{sys.executable}\nLOG = {str(log)!r}\nGCC = {gcc!r}\nHOST_PATH = {os.environ.get('PATH', '')!r}\n"
    shim.write_text(head + _CL_SHIM)
    shim.chmod(0o755)


@pytest.mark.skipif(sys.platform == "win32", reason = "the shim stands in for cl on a POSIX host")
def test_the_helper_builds_with_msvc_cl_alone(tmp_path, monkeypatch):
    """A Windows runner with only Visual Studio's cl: the helper is still built and checked, not failed."""
    if not (shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")):
        pytest.skip("no compiler to back the cl shim")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "cl.log"
    _cl_shim(bindir, log)
    monkeypatch.setenv("PATH", str(bindir))
    assert _host_compiler()[1] == "msvc"
    helper = _helpers(K.KERNEL_SOURCE)[0]
    bits = _inputs()[:4096]
    work = tmp_path / "work"
    work.mkdir()
    got = _run_helper(helper, work, bits)
    assert np.array_equal(got, _reference(bits))
    assert "/nologo" in log.read_text()


def test_no_host_compiler_skips_instead_of_failing(tmp_path, monkeypatch):
    """No compiler at all (no cc / gcc / clang, no cl, no Visual Studio): skip, as a missing toolchain is not a
    rounding failure."""
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(sys.modules[__name__], "_msvc_env", lambda: None)
    with pytest.raises(pytest.skip.Exception, match = "no host C compiler"):
        _run_helper(_helpers(K.KERNEL_SOURCE)[0], tmp_path, _inputs()[:16])
