# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""unsloth/_triton_driver_without_cc.py hands CUDA the same launches as Triton's compiled helper: both run against a
libcuda that writes down what it gets.
"""

import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILE = os.path.join(ROOT, "unsloth", "_triton_driver_without_cc.py")
CC = shutil.which("gcc") or shutil.which("clang")

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "only Linux uses it")

STUB = r"""
#include "cuda.h"
#include <stdio.h>
#include <string.h>
char stub_log[65536]; int stub_sizes[64]; int stub_count; static int current;
#define SAY(...) snprintf(stub_log + strlen(stub_log), sizeof(stub_log) - strlen(stub_log), __VA_ARGS__)
CUresult cuGetErrorString(CUresult e, const char **s) { *s = e == 1 ? "invalid argument" : "launch failure"; return 0; }
CUresult cuDeviceGet(CUdevice *d, int i) { *d = i; return 0; }
CUresult cuDeviceGetAttribute(int *v, CUdevice_attribute a, CUdevice d) { *v = a == 75 ? 8 : a == 76 ? 9 : a == 97 ? 101376 : a == 81 ? 102400 : 1000 + a; return 0; }
CUresult cuCtxGetCurrent(CUcontext *c) { *c = current ? (CUcontext)7 : 0; return 0; }
CUresult cuCtxSetCurrent(CUcontext c) { current = 1; return 0; }
CUresult cuDevicePrimaryCtxRetain(CUcontext *c, CUdevice d) { *c = (CUcontext)7; return 0; }
CUresult cuCtxGetDevice(CUdevice *d) { *d = 3; return 0; }
CUresult cuModuleLoadData(CUmodule *m, const void *data) { SAY("load %s;", (const char *)data); *m = (CUmodule)11; return 0; }
CUresult cuModuleGetFunction(CUfunction *f, CUmodule m, const char *n) { SAY("get %s;", n); *f = (CUfunction)13; return 0; }
CUresult cuModuleUnload(CUmodule m) { SAY("unload %d;", (int)(size_t)m); return 0; }
CUresult cuFuncGetAttribute(int *v, CUfunction_attribute a, CUfunction f) { *v = 40 + 4 * a; return 0; }
CUresult cuFuncSetAttribute(CUfunction f, CUfunction_attribute a, int v) { SAY("func %d=%d;", a, v); return a == 17 ? 1 : 0; }
CUresult cuFuncSetCacheConfig(CUfunction f, CUfunc_cache c) { SAY("cache %d;", c); return 0; }
CUresult cuPointerGetAttribute(void *d, CUpointer_attribute a, CUdeviceptr p) { if (p == 666) return 1; *(CUdeviceptr *)d = p + 1000; return 0; }
CUresult cuStreamIsCapturing(CUstream s, CUstreamCaptureStatus *c) { *c = s == (CUstream)5; return 0; }
CUresult cuCtxGetLimit(size_t *v, CUlimit l) { *v = 100; return 0; }
CUresult cuCtxSetLimit(CUlimit l, size_t v) { SAY("limit %d=%d;", l, (int)v); return 0; }
CUresult cuDriverGetVersion(int *v) { *v = 13000; return 0; }
CUresult cuOccupancyMaxActiveClusters(int *n, CUfunction f, const CUlaunchConfig *c) { SAY("clusters %u %u %u %u;", c->gridDimX, c->blockDimX, c->sharedMemBytes, c->attrs[0].value.clusterDim.x); *n = 9; return 0; }
CUresult cuTensorMapEncodeTiled(CUtensorMap *m, CUtensorMapDataType t, cuuint32_t r, void *a, const cuuint64_t *s, const cuuint64_t *st, const cuuint32_t *b, const cuuint32_t *e, CUtensorMapInterleave i, CUtensorMapSwizzle w, CUtensorMapL2promotion l, CUtensorMapFloatOOBfill f) {
  memset(m, 0xff, sizeof *m); SAY("map %d %u %d %d %d %d", t, r, (int)(size_t)a, w, l, f);
  for (unsigned k = 0; k < r; k++) SAY(" %d/%d/%u/%u", (int)s[k], (int)st[k], b[k], e[k]);
  SAY(";"); return 0;
}
static CUresult launch(CUfunction f, unsigned *g, unsigned shared, CUstream s, void **p) {
  SAY("launch %d %u %u %u | %u %u %u | %u %d |", (int)(size_t)f, g[0], g[1], g[2], g[3], g[4], g[5], shared, (int)(size_t)s);
  for (int i = 0; i < stub_count; i++) { SAY(" "); for (int j = 0; j < stub_sizes[i]; j++) SAY("%02x", ((unsigned char *)p[i])[j]); }
  SAY(";"); return f == (CUfunction)99 ? 719 : 0;
}
CUresult cuLaunchKernel(CUfunction f, unsigned x, unsigned y, unsigned z, unsigned a, unsigned b, unsigned c, unsigned shared, CUstream s, void **p, void **e) { unsigned g[] = {x, y, z, a, b, c}; return launch(f, g, shared, s, p); }
CUresult cuLaunchKernelEx(const CUlaunchConfig *c, CUfunction f, void **p, void **e) {
  for (unsigned i = 0; i < c->numAttrs; i++) SAY("attr %d=%d;", c->attrs[i].id, c->attrs[i].value.cooperative);
  unsigned g[] = {c->gridDimX, c->gridDimY, c->gridDimZ, c->blockDimX, c->blockDimY, c->blockDimZ}; return launch(f, g, c->sharedMemBytes, c->hStream, p);
}
"""

DRIVE = r"""
import ctypes, importlib.util, json, sys
file, python = sys.argv[1], sys.argv[2] == "python"
spec = importlib.util.spec_from_file_location("helper" if python else "cuda_utils", file); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
if python: m = m._module()
lib = ctypes.CDLL("libcuda.so.1"); log = (ctypes.c_char * 65536).in_dll(lib, "stub_log"); sizes = (ctypes.c_int * 64).in_dll(lib, "stub_sizes"); count = ctypes.c_int.in_dll(lib, "stub_count")
out = []
def say(name, fn):
    log[0] = b"\0"
    try: value = fn()
    except Exception as error: value = f"{type(error).__name__}: {error}"
    out.append([name, value if isinstance(value, (int, str, dict, type(None))) else str(value), log.value.decode()])
class Tensor:
    def __init__(self, address): self.address = address
    def data_ptr(self): return self.address
A, KERNEL, TUPLE, CONST = m.PyKernelArg, m.ARG_KERNEL, m.ARG_TUPLE, m.ARG_CONSTEXPR
WIDTH = dict(i8 = 1, i16 = 2, i1 = 4, i32 = 4, i64 = 8, u8 = 1, u16 = 2, u1 = 4, u32 = 4, u64 = 8, fp16 = 2, bf16 = 2, fp32 = 4, f32 = 4, fp64 = 8, nvTmaDesc = 128)
def run(name, types, notes, args, grid = (4, 1, 1), kernel = (2, 1, 0), stream = 5, function = 13, cooperative = 0, pdl = 0, scratch = None, twice = False, **k):
    signature = m.build_signature_metadata(types); w = [WIDTH.get(t, 8) for t in types] + [8, 8]
    for i, n in enumerate(w): sizes[i] = n
    count.value = len(w)
    def go(values = args): m.launch(*grid, stream, function, cooperative, pdl, kernel, "meta", k.get("enter"), k.get("leave"), scratch, None, notes, signature, values)
    say(name, go)
    if twice: say(name + " again", lambda: go(twice))
one = lambda n: [A(nested_tuple = None, type = KERNEL) for _ in range(n)]
if hasattr(m, "get_device_capability"): say("capability", lambda: m.get_device_capability(0))
say("properties", lambda: dict(sorted(m.get_device_properties(0).items())))
if hasattr(m, "get_current_device"): say("device", m.get_current_device)
if hasattr(m, "is_stream_capturing"): say("capturing", lambda: bool(m.is_stream_capturing(5)) and not m.is_stream_capturing(6))
say("load", lambda: m.load_binary("kernel", b"cubin", 100, 0)); say("load with much shared memory", lambda: m.load_binary("kernel", b"cubin", 60000, 0))
if hasattr(m, "unload_module"): say("unload", lambda: m.unload_module(11))
say("clusters", lambda: m.cuOccupancyMaxActiveClusters(13, 512, 4)); say("fifo", lambda: m.set_printf_fifo_size(200)); say("same fifo", lambda: m.set_printf_fifo_size(100)); say("bad fifo", lambda: m.set_printf_fifo_size(-1))
ints = ["i1", "i8", "i16", "i32", "i64", "u1", "u8", "u16", "u32", "u64"]
run("integers", ints, one(10), (True, -5, -300, -70000, -2**40, 1, 200, 60000, 4 * 10**9, 2**63 + 1), twice = tuple(range(10)))
run("integers that wrap", ints, one(10), (2, 200, 40000, 2**31 + 5, -1, 3, 300, 70000, 2**32 + 7, 5))
run("floats", ["fp16", "bf16", "fp32", "f32", "fp64"], one(5), (0.1, 0.1, 0.1, 1, 0.1), twice = (-2.5, float("inf"), 1e300, 3, -1e300))
run("float too large", ["fp32"], one(1), (1e60,))
run("pointers", ["*fp32", "*i8", "*u8", "*i32"], one(4), (Tensor(40), None, 77, Tensor(0)), scratch = 123)
run("cpu tensor", ["*fp32"], one(1), (Tensor(666),)); run("no pointer", ["*fp32"], one(1), ("x",))
run("tuples and constants", ["*fp32", "i32", "i64", "fp32"], [A(None, KERNEL), A(None, CONST), A([A(None, KERNEL), A(None, CONST), A([A(None, KERNEL)], TUPLE)], TUPLE), A(None, KERNEL)], (Tensor(8), 5, (3, 4, (9,)), 1.5), twice = (Tensor(16), 5, (4, 4, (8,)), 2.5))
run("no arguments", [], [], ()); run("empty grid", ["i32"], one(1), (1,), grid = (0, 1, 1))
run("clusters of 2", ["i32"], one(1), (1,), kernel = (8, 2, 1024)); run("clusters of 16", ["i32"], one(1), (1,), kernel = (8, 16, 1024))
run("cooperative and pdl", ["i32"], one(1), (1,), cooperative = 1, pdl = 1); run("oversized", ["i32"], one(1), (1,), kernel = (4, 1, 230 * 1024))
run("failing launch", ["i32"], one(1), (1,), function = 99)
seen = []; run("hooks", ["i32"], one(1), (1,), enter = lambda x: seen.append("in " + x), leave = lambda x: seen.append("out " + x)); out.append(["hooks seen", seen, ""])
say("unknown type", lambda: m.build_signature_metadata(["zz9"]))
def described(shape, strides, block):
    d = m.fill_tma_descriptor_tiled(4096, 3, 2, 6, block, shape, strides, 1); run(f"descriptor {shape}", ["i8", "nvTmaDesc", "i8", "*i8"], one(4), (1, d, 2, 3))
say("descriptor", lambda: described([64, 32], [32, 1], [16, 8])); say("large descriptor", lambda: described([4096, 512, 64], [32768, 64, 1], [1, 16, 8]))
print("OUT " + json.dumps(out))
"""


@pytest.fixture(scope = "module")
def answers(tmp_path_factory):
    if CC is None:
        pytest.skip("comparing with the compiled helper takes a C compiler")
    import importlib.util
    import sysconfig

    spec = importlib.util.find_spec("triton")
    backend = os.path.join(os.path.dirname(spec.origin), "backends", "nvidia") if spec else ""
    source = os.path.join(backend, "driver.c")
    if not os.path.isfile(source) or "launchKernel" not in open(source, encoding = "utf-8").read():
        pytest.skip("Triton 3.7 or later")
    d = tmp_path_factory.mktemp("stub")
    (d / "stub.c").write_text(STUB)
    base = [CC, "-shared", "-fPIC", "-O1", "-w", "-I", os.path.join(backend, "include")]
    subprocess.run(
        [*base, "-Wl,-soname,libcuda.so.1", "-o", str(d / "libcuda.so.1"), str(d / "stub.c")],
        check = True,
    )
    subprocess.run(
        [*base, "-I", sysconfig.get_paths()["include"], "-o", str(d / "cuda_utils.so"), source, "-L", str(d), "-l:libcuda.so.1"],
        check = True,
    )  # fmt: skip
    (d / "drive.py").write_text(DRIVE)
    out = {}
    for kind, file in (("compiled", d / "cuda_utils.so"), ("python", FILE)):
        env = {**os.environ, "LD_LIBRARY_PATH": str(d)}
        p = subprocess.run(
            [sys.executable, str(d / "drive.py"), str(file), kind],
            env = env,
            capture_output = True,
            text = True,
        )
        assert p.returncode == 0, (kind, p.stderr[-3000:])
        out[kind] = json.loads([l for l in p.stdout.splitlines() if l.startswith("OUT ")][-1][4:])
    return out


def test_same_calls_as_the_compiled_helper(answers):
    # Older Triton versions have fewer functions than the Python helper.
    compiled, python = answers["compiled"], {a[0]: a for a in answers["python"]}
    assert len(compiled) > 30
    if "func 17=" not in str(
        compiled
    ):  # Triton 3.7 never asks for more shared memory than a card has by default
        for name, (_, value, calls) in python.items():
            python[name] = [name, value, calls.replace("func 17=3;", "").replace("attr 18=3;", "")]
    different = [(c, python.get(c[0])) for c in compiled if c != python.get(c[0])]
    assert not different, "\n".join(f"compiled {c}\npython   {p}" for c, p in different)


def test_used_only_where_triton_cannot_compile(monkeypatch):
    build = pytest.importorskip("triton.runtime.build")
    import importlib.util

    spec = importlib.util.spec_from_file_location("_without_cc", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    entry = "_compile_so" if hasattr(build, "_compile_so") else "compile_module_from_src"

    def ask(result, name):
        def original(
            src,
            src_path = None,
            name = None,
            load_module = True,
            **_,
        ):
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(build, entry, original)
        assert module.serve_without_compiler()
        return getattr(build, entry)(src = b"", name = name, load_module = True)

    assert ask("compiled", "cuda_utils") == "compiled"
    missing = RuntimeError("Failed to find C compiler. Please specify via CC environment variable")
    assert ask(missing, "cuda_utils").launch is module.launch
    assert ask(subprocess.CalledProcessError(1, "gcc"), "cuda_utils").launch is module.launch
    with pytest.raises(RuntimeError, match = "C compiler"):
        ask(missing, "hip_utils")
