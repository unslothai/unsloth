# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""unsloth/_triton_driver_without_cc.py hands CUDA the same launches, byte for byte, as Triton's compiled helper of every
version it stands in for: both run against a CUDA library that writes down what it gets. Where Windows refuses new
libraries, the Python one runs against Python callbacks and data/triton_driver_calls.json, what the compiled ones said.
"""

import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILE = os.path.join(ROOT, "unsloth", "_triton_driver_without_cc.py")
WINDOWS = sys.platform == "win32"
CC = shutil.which("gcc") or shutil.which("clang")
CALLS = os.path.join(ROOT, "tests", "data", "triton_driver_calls.json")
CUDA = "nvcuda.dll" if WINDOWS else "libcuda.so.1"
_spec = importlib.util.spec_from_file_location("_without_cc", FILE)
helper = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(helper)
_triton = importlib.util.find_spec("triton")
BACKEND = os.path.join(os.path.dirname(_triton.origin), "backends", "nvidia") if _triton else ""

pytestmark = pytest.mark.skipif(
    not (WINDOWS or sys.platform.startswith("linux")) or not os.path.isdir(BACKEND + "/include"),
    reason = "takes Linux or Windows and Triton with its CUDA headers",
)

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

CALLBACKS = r"""
import ctypes, struct, types
I, U, P, Q = ctypes.c_int, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint64
class Log:
    def __init__(self): self.value = b""
    def __setitem__(self, i, x): self.value = b""
log, sizes, count, fake, current = Log(), [0] * 64, types.SimpleNamespace(value = 0), types.SimpleNamespace(), []
def say_(x): log.value += x.encode()
def cu(*args):
    def add(fn): setattr(fake, fn.__name__, ctypes.CFUNCTYPE(I, *args)(lambda *a: fn(*a) or 0)); return fn
    return add
def put(kind, at, *x): data = struct.pack("<" + kind, *x); ctypes.memmove(at, data, len(data))
def take(kind, at): return struct.unpack("<" + kind, ctypes.string_at(at, struct.calcsize("<" + kind)))
def config(c): return take("7I4xQQI", c)  # CUlaunchConfig as in cuda.h: grid, block, shared, stream, attributes, how many
TEXTS = [ctypes.create_string_buffer(b"launch failure"), ctypes.create_string_buffer(b"invalid argument")]
@cu(I, P)
def cuGetErrorString(e, s): put("Q", s, ctypes.addressof(TEXTS[e == 1]))
@cu(P, I)
def cuDeviceGet(d, i): put("i", d, i)
@cu(P, I, I)
def cuDeviceGetAttribute(v, a, d): put("i", v, {75: 8, 76: 9, 97: 101376, 81: 102400}.get(a, 1000 + a))
@cu(P)
def cuCtxGetCurrent(c): put("Q", c, 7 if current else 0)
@cu(P)
def cuCtxSetCurrent(c): current.append(c)
@cu(P, I)
def cuDevicePrimaryCtxRetain(c, d): put("Q", c, 7)
@cu(P)
def cuCtxGetDevice(d): put("i", d, 3)
@cu(P, P)
def cuModuleLoadData(m, data): say_(f"load {ctypes.string_at(data).decode()};"); put("Q", m, 11)
@cu(P, P, P)
def cuModuleGetFunction(f, m, n): say_(f"get {ctypes.string_at(n).decode()};"); put("Q", f, 13)
@cu(P)
def cuModuleUnload(m): say_(f"unload {m};")
@cu(P, I, P)
def cuFuncGetAttribute(v, a, f): put("i", v, 40 + 4 * a)
@cu(P, I, I)
def cuFuncSetAttribute(f, a, v): say_(f"func {a}={v};"); return a == 17
@cu(P, I)
def cuFuncSetCacheConfig(f, c): say_(f"cache {c};")
@cu(P, I, Q)
def cuPointerGetAttribute(d, a, p):
    if p == 666: return 1
    put("Q", d, p + 1000)
@cu(P, P)
def cuStreamIsCapturing(s, c): put("i", c, s == 5)
@cu(P, I)
def cuCtxGetLimit(v, l): put("Q", v, 100)
@cu(I, ctypes.c_size_t)
def cuCtxSetLimit(l, v): say_(f"limit {l}={v};")
@cu(P)
def cuDriverGetVersion(v): put("i", v, 13000)
@cu(P, P, P)
def cuOccupancyMaxActiveClusters(n, f, c): g = config(c); say_(f"clusters {g[0]} {g[3]} {g[6]} {take('I', g[8] + 8)[0]};"); put("i", n, 9)
@cu(P, I, U, P, P, P, P, P, I, I, I, I)
def cuTensorMapEncodeTiled(m, t, r, a, s, st, b, e, i, w, l, f):
    ctypes.memset(m, 0xff, 128); q = zip(take(f"{r}Q", s), take(f"{r}Q", st), take(f"{r}I", b), take(f"{r}I", e))
    say_(f"map {t} {r} {a or 0} {w} {l} {f}" + "".join(" %d/%d/%d/%d" % k for k in q) + ";")
@cu(P, P, P, P)
def cuLaunchKernelEx(c, f, p, e):
    *g, shared, stream, attributes, n = config(c)
    for i in range(n): a = take("i4xi", attributes + 72 * i); say_(f"attr {a[0]}={a[1]};")
    places = take(f"{count.value}Q", p); say_("launch %d %d %d %d | %d %d %d | %d %d |" % (f, *g, shared, stream))
    say_("".join(" " + ctypes.string_at(at, n).hex() for at, n in zip(places, sizes)) + ";"); return 719 if f == 99 else 0
"""

DRIVE = r"""
import ctypes, importlib.util, json, sys
file, python = sys.argv[1], sys.argv[2] != "compiled"
if sys.argv[2] != "callbacks": ctypes.CDLL(sys.argv[3])  # first, so that the name of the library means this one
spec = importlib.util.spec_from_file_location("helper" if python else "cuda_utils", file); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
if python: m = m._module()
if sys.argv[2] == "callbacks": ctypes.CDLL = lambda name: fake
else: lib = ctypes.CDLL(sys.argv[3]); log = (ctypes.c_char * 65536).in_dll(lib, "stub_log"); sizes = (ctypes.c_int * 64).in_dll(lib, "stub_sizes"); count = ctypes.c_int.in_dll(lib, "stub_count")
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


class _Remote(io.RawIOBase):
    """A wheel on PyPI, of which zipfile reads only the parts it needs."""

    def __init__(self, url, size):
        self.url, self.size, self.at = url, size, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(
        self,
        offset,
        whence = 0,
    ):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer):
        end = min(self.at + len(buffer), self.size)
        if end <= self.at:
            return 0
        ask = urllib.request.Request(self.url, headers = {"Range": f"bytes={self.at}-{end - 1}"})
        data = urllib.request.urlopen(ask, timeout = 60).read()
        buffer[: len(data)] = data
        self.at += len(data)
        return len(data)


def _source(key):
    """The driver.c with this checksum: the installed one, else from PyPI."""
    with open(os.path.join(BACKEND, "driver.c"), "rb") as f:
        source = f.read()
    if helper._key(source) != key:
        name, version = helper.KNOWN[key].split()[:2]
        try:
            index = json.load(
                urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout = 60)
            )
            wheel = next(f for f in index["urls"] if f["filename"].endswith(".whl"))
            remote = io.BufferedReader(_Remote(wheel["url"], wheel["size"]), 1 << 16)
            source = zipfile.ZipFile(remote).read("triton/backends/nvidia/driver.c")
        except OSError as error:
            if os.environ.get("CI"):
                raise
            pytest.skip(f"no network: {error}")
    assert helper._key(source) == key
    return source


@pytest.fixture(scope = "module")
def tools(tmp_path_factory):
    """Compiles C as Triton does here: on Windows with the compiler in its wheel."""
    if WINDOWS:
        from triton.windows_utils import find_cuda
        cc = os.path.join(BACKEND, "..", "..", "runtime", "tcc", "tcc.exe")
        folders = [f"-L{d}" for d in find_cuda()[2]]
    elif CC is None:
        pytest.skip("comparing with the compiled helper takes a C compiler")
    d = tmp_path_factory.mktemp("stub")
    (d / "stub.c").write_text(STUB.replace("\nCUresult cu", "\nCUresult CUDAAPI cu"))
    include = f"-I{BACKEND}/include"
    if WINDOWS:
        subprocess.run(
            [cc, "-shared", "-rdynamic", "-w", include, "-o", str(d / CUDA), str(d / "stub.c")],
            check = True,
        )
    else:
        subprocess.run(
            [
                CC,
                "-shared",
                "-fPIC",
                "-O1",
                "-w",
                include,
                f"-Wl,-soname,{CUDA}",
                "-o",
                str(d / CUDA),
                str(d / "stub.c"),
            ],
            check = True,
        )

    def compile_helper(source, out):
        import sysconfig

        python = f"-I{sysconfig.get_paths()['include']}"
        (out / "driver.c").write_bytes(source)
        so = out / f"cuda_utils{sysconfig.get_config_var('EXT_SUFFIX')}"
        if WINDOWS:
            from triton.windows_utils import find_python

            version = sysconfig.get_python_version().replace(".", "")
            link = [*folders, *(f"-L{p}" for p in find_python()), "-lcuda", f"-lpython{version}"]
            subprocess.run(
                [
                    cc,
                    str(out / "driver.c"),
                    "-std=c11",
                    "-shared",
                    "-w",
                    "-o",
                    str(so),
                    include,
                    python,
                    *link,
                ],
                check = True,
            )
        else:
            subprocess.run(
                [
                    CC,
                    "-shared",
                    "-fPIC",
                    "-O1",
                    "-w",
                    include,
                    python,
                    "-o",
                    str(so),
                    str(out / "driver.c"),
                    f"-L{d}",
                    f"-l:{CUDA}",
                ],
                check = True,
            )
        return so

    return d, compile_helper


def _answers(folder, file, kind):
    drive = CALLBACKS + DRIVE if kind == "callbacks" else DRIVE
    (folder / "drive.py").write_text(drive, encoding = "utf-8")
    p = subprocess.run(
        [sys.executable, str(folder / "drive.py"), str(file), kind, str(folder / CUDA)],
        env = {**os.environ, "LD_LIBRARY_PATH": str(folder)},
        capture_output = True,
        text = True,
    )
    assert p.returncode == 0, (kind, p.returncode, p.stderr[-3000:])
    return json.loads([l for l in p.stdout.splitlines() if l.startswith("OUT ")][-1][4:])


@pytest.mark.parametrize(
    "key", helper.KNOWN, ids = [v.replace(" ", "-") for v in helper.KNOWN.values()]
)
def test_same_calls_as_the_compiled_helper(tools, tmp_path, key):
    if WINDOWS and "windows" not in helper.KNOWN[key]:
        pytest.skip("written for Linux")
    folder, compile_helper = tools
    compiled = _answers(folder, compile_helper(_source(key), tmp_path), "compiled")
    # Older Triton versions have fewer functions than the Python helper.
    python = {a[0]: a for a in _answers(folder, FILE, "python")}
    assert len(compiled) > 30
    with open(CALLS, encoding = "utf-8") as f:
        assert list(python.values()) == json.load(
            f
        ), "data/triton_driver_calls.json is not what it says"
    if "func 17=" not in str(
        compiled
    ):  # Triton 3.7 never asks for more shared memory than a card has by default
        for name, (_, value, calls) in python.items():
            python[name] = [name, value, calls.replace("func 17=3;", "").replace("attr 18=3;", "")]
    if (
        WINDOWS
    ):  # C's long has 32 bits there, so the compiled helper refuses numbers that Linux shortens
        compiled = [c for c in compiled if c[0] != "integers that wrap"]
    different = [(c, python.get(c[0])) for c in compiled if c != python.get(c[0])]
    assert not different, "\n".join(f"compiled {c}\npython   {p}" for c, p in different)


def test_same_calls_without_any_compiled_library(tmp_path):
    """Also with Smart App Control, which refuses both the compiled helper and the library that writes down."""
    with open(CALLS, encoding = "utf-8") as f:
        recorded = json.load(f)
    got = _answers(tmp_path, FILE, "callbacks")
    different = [(a, b) for a, b in zip(recorded, got) if a != b]
    assert len(recorded) == len(got) > 30 and not different, "\n".join(
        f"recorded {a}\npython   {b}" for a, b in different
    )


NO_COMPILER = r"""
import importlib.util, json, sys
import triton.runtime.build as build
calls = []
def refused(*args, **kwargs):
    calls.append(args); raise ImportError("DLL load failed while importing cuda_utils" + (": An Application Control policy has blocked this file." if sys.argv[2] == "policy" else ""))
if sys.platform == "win32" or sys.argv[2] == "policy": build._load_module_from_path = refused
spec = importlib.util.spec_from_file_location("without_cc", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
if sys.argv[2] == "unknown": m.KNOWN.clear()
if sys.argv[2] != "main": assert m.serve_without_compiler()
import triton.backends.nvidia.driver as driver
try: print("OUT", driver.CudaUtils().launch.__module__, *[f"asked {bool(calls)}"] * (sys.argv[2] == "policy"))
except (ImportError, RuntimeError) as error: print("OUT", type(error).__name__)
"""


def test_tritons_driver_takes_it(tools, tmp_path):
    """The installed Triton builds its driver as at the first kernel, on a PC where its helper cannot be compiled or loaded."""
    with open(os.path.join(BACKEND, "driver.c"), "rb") as f:
        if helper._key(f.read()) not in helper.KNOWN:
            pytest.skip("Triton of another version")
    (tmp_path / "bin").mkdir()
    env = {k: v for k, v in os.environ.items() if k not in ("CC", "CXX")}
    env.update(TRITON_CACHE_DIR = str(tmp_path / "cache"), LD_LIBRARY_PATH = str(tools[0]))
    path = env["PATH"]
    got = {}
    for arm in ("main", "unknown", "served", "policy", "policy ", "policy  "):
        if not WINDOWS:
            env["PATH"] = path if "policy" in arm else str(tmp_path / "bin")
        if arm == "policy  ":  # a month later
            (note,) = (tmp_path / "cache").glob("unsloth-*")
            os.utime(note, (time.time() - 31 * 24 * 3600,) * 2)
        p = subprocess.run(
            [sys.executable, "-c", NO_COMPILER, FILE, arm.strip()],
            env = env,
            capture_output = True,
            text = True,
        )
        assert "OUT " in p.stdout, (arm, p.stderr[-2000:])
        got[arm] = p.stdout.split("OUT ")[-1].strip()
    error = "ImportError" if WINDOWS else "RuntimeError"
    assert got == {
        "main": error,
        "unknown": error,
        "served": "without_cc",
        "policy": "without_cc asked True",
        "policy ": "without_cc asked False",  # the next process does not ask Windows again
        "policy  ": "without_cc asked True",
    }


POLICY = "DLL load failed while importing cuda_utils: An Application Control policy has blocked this file."


def test_only_a_refusal_by_windows_is_remembered(monkeypatch, tmp_path):
    build = pytest.importorskip("triton.runtime.build")
    import triton

    entry = "_compile_so" if hasattr(build, "_compile_so") else "compile_module_from_src"
    monkeypatch.setattr(helper, "KNOWN", {helper._key(b"known"): "triton"})
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv(helper.SWITCH, raising = False)

    def process(answer):
        """(what a new process gets, whether it asked Triton's own helper first)"""
        asked = []

        def original(src, **kwargs):
            asked.append(src)
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(build, entry, original)
        helper.serve_without_compiler()
        got = getattr(build, entry)(src = b"known", name = "cuda_utils", load_module = True)
        return "python" if getattr(got, "launch", None) is helper.launch else got, bool(asked)

    def notes():
        return sorted((tmp_path / "cache").glob("*"))

    windows = OSError("blocked")
    windows.winerror = 4551
    wrapped = ImportError("your install seems to be broken")
    wrapped.__cause__ = windows
    for error in (RuntimeError("Failed to find C compiler."), ImportError("cuda_utils"), OSError()):
        assert process(error) == ("python", True) and not notes()
    for error in (ImportError(POLICY), windows, wrapped):
        assert process(error) == ("python", True) and len(notes()) == 1
        os.utime(notes()[0], (time.time() + 0.02,) * 2)  # as on Windows, whose clock moves in steps
        assert process("compiled") == ("python", False)
        os.utime(notes()[0], (time.time() - 31 * 24 * 3600,) * 2)
        assert process("compiled") == ("compiled", True) and not notes()  # Windows allows it by now

    process(ImportError(POLICY))
    with monkeypatch.context() as m:
        m.setattr(triton, "__version__", "99.0")
        assert process("compiled") == ("compiled", True) and len(notes()) == 1
    monkeypatch.setenv(helper.SWITCH, "compiled")
    assert process("compiled") == ("compiled", True) and not notes()
    with pytest.raises(ImportError, match = "policy"):
        process(ImportError(POLICY))
    assert not notes()
    monkeypatch.setenv(helper.SWITCH, "python")
    assert process("compiled") == ("python", False)

    monkeypatch.delenv(helper.SWITCH)
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "file"))  # no folder can be made there
    for _ in range(2):
        assert process(ImportError(POLICY)) == ("python", True)


def test_used_only_where_triton_cannot_compile(monkeypatch, tmp_path):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    build = pytest.importorskip("triton.runtime.build")
    entry = "_compile_so" if hasattr(build, "_compile_so") else "compile_module_from_src"
    monkeypatch.setattr(helper, "KNOWN", {helper._key(b"known"): "triton"})

    def ask(
        result,
        name = "cuda_utils",
        src = b"known",
        load_module = True,
    ):
        def original(src, **kwargs):
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(build, entry, original)
        assert helper.serve_without_compiler()
        return getattr(build, entry)(src = src, name = name, load_module = load_module)

    missing = RuntimeError("Failed to find C compiler. Please specify via CC environment variable")
    assert ask("compiled") == "compiled"
    for error in (
        missing,
        subprocess.CalledProcessError(1, "gcc"),
        ImportError("refused"),
        OSError(),
    ):
        assert ask(error).launch is helper.launch
    for other in (dict(name = "hip_utils"), dict(src = b"a later Triton"), dict(load_module = False)):
        with pytest.raises(RuntimeError, match = "C compiler"):
            ask(missing, **other)


def test_studios_copy_and_the_package_share_one_helper(monkeypatch, tmp_path):
    """Studio loads torch_native_fallback.py by path and may ask first; kernels/utils.py reads the package's copy."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv(helper.SWITCH, raising = False)
    monkeypatch.delitem(sys.modules, "_unsloth_triton_driver_without_cc", raising = False)
    build = pytest.importorskip("triton.runtime.build")
    entry = "_compile_so" if hasattr(build, "_compile_so") else "compile_module_from_src"

    def original(src, **kwargs):
        raise RuntimeError("Failed to find C compiler.")

    monkeypatch.setattr(build, entry, original)
    copies = []
    for name in ("_studios_copy", "_packages_copy"):
        path = os.path.join(ROOT, "unsloth", "torch_native_fallback.py")
        spec = importlib.util.spec_from_file_location(name, path)
        copies.append(importlib.util.module_from_spec(spec))
        spec.loader.exec_module(copies[-1])
    studio, package = copies
    try:
        studio._serve_triton_without_compiler()
        first = studio._DRIVER["helper"]
        monkeypatch.setattr(first, "KNOWN", {first._key(b"known"): "triton"})
        assert getattr(build, entry)(src = b"known", name = "cuda_utils").launch is first.launch
        package._serve_triton_without_compiler()
        assert package._DRIVER["helper"] is first and first.IN_USE
    finally:
        sys.modules.pop("_unsloth_triton_driver_without_cc", None)
