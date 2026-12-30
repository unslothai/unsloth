# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Triton's CUDA helper (cuda_utils, backends/nvidia/driver.c of Triton 3.7 and later) in Python. Triton compiles it once
per PC. That fails without a C compiler, and Windows Smart App Control can refuse the result. Standard library only:
Studio loads torch_native_fallback.py by path."""

import ctypes
import functools
import hashlib
import operator
import os
import struct
import subprocess
import sys
import sysconfig
import time
import types

__all__ = ["serve_without_compiler"]

_MARK = "_unsloth_without_cc"
# sha256 of each driver.c the tests compare this file with. Triton keeps to its own helper for any other.
KNOWN = {
    "835f068cf517d237": "triton 3.7.0 3.7.1",
    "c32586d1814fc677": "triton 3.8.0",
    "8494e9979949da12": "triton 3.9.0",
    "d219816a966d5d26": "triton-windows 3.7.0.post26",
    "e10b0ca2dc49c346": "triton-windows 3.7.1.post27",
    "6187bc02b7fee502": "triton-windows 3.8.0.post28 3.8.0.post29",
    "510db77e75a90815": "triton-windows 3.9.0.post30",
}
SWITCH = "UNSLOTH_TRITON_HELPER"  # "python": this file at once. "compiled": only Triton's own. Else as below.
_REMEMBER_SECONDS = 30 * 24 * 3600
_REFUSED = 4551  # An Application Control policy has blocked this file
_CLUSTER, _SPREAD, _PDL, _COOPERATIVE, _SHARED_MODE = 4, 5, 6, 2, 18  # CUlaunchAttribute ids
ARG_CONSTEXPR, ARG_KERNEL, ARG_TUPLE = 0, 1, 2
IN_USE = False  # True once Triton runs on this file
_INTS = {
    "i8": "b",
    "i16": "h",
    "i1": "i",
    "i32": "i",
    "i64": "q",
    "u8": "B",
    "u16": "H",
    "u1": "I",
    "u32": "I",
    "u64": "Q",
}
_FLOATS = {"fp16": "e", "fp32": "f", "f32": "f", "fp64": "d"}
_MAP_BYTES = 128  # CUtensorMap


class _Attribute(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_int), ("value", ctypes.c_uint * 16)]


class _Config(ctypes.Structure):
    _fields_ = [
        ("grid", ctypes.c_uint * 3), ("block", ctypes.c_uint * 3), ("shared", ctypes.c_uint),
        ("stream", ctypes.c_void_p), ("attrs", ctypes.POINTER(_Attribute)), ("num_attrs", ctypes.c_uint),
    ]  # fmt: skip


@functools.lru_cache(maxsize = None)
def _cuda():
    cuda = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    P, I = ctypes.c_void_p, ctypes.c_int
    cuda.cuLaunchKernelEx.argtypes = [P, P, P, P]
    cuda.cuModuleLoadData.argtypes = [P, ctypes.c_char_p]
    cuda.cuModuleGetFunction.argtypes = [P, P, ctypes.c_char_p]
    cuda.cuModuleUnload.argtypes = [P]
    cuda.cuCtxSetCurrent.argtypes = [P]
    cuda.cuFuncGetAttribute.argtypes = [P, I, P]
    cuda.cuFuncSetAttribute.argtypes = [P, I, I]
    cuda.cuFuncSetCacheConfig.argtypes = [P, I]
    cuda.cuPointerGetAttribute.argtypes = [P, I, ctypes.c_uint64]
    cuda.cuGetErrorString.argtypes = [I, P]
    cuda.cuCtxSetLimit.argtypes = [I, ctypes.c_size_t]
    return cuda


def _check(code):
    if code:
        text = ctypes.c_char_p()
        _cuda().cuGetErrorString(code, ctypes.byref(text))
        raise RuntimeError(f"Triton Error [CUDA]: {(text.value or b'unknown error').decode()}")


def _device_attribute(device, attribute):
    value, handle = ctypes.c_int(), ctypes.c_int()
    _check(_cuda().cuDeviceGet(ctypes.byref(handle), device))
    _check(_cuda().cuDeviceGetAttribute(ctypes.byref(value), attribute, handle))
    return value.value


def _function_attribute(function, attribute):
    value = ctypes.c_int()
    _check(_cuda().cuFuncGetAttribute(ctypes.byref(value), attribute, function))
    return value.value


def _ensure_context(device = 0):
    cuda, context = _cuda(), ctypes.c_void_p()
    _check(cuda.cuCtxGetCurrent(ctypes.byref(context)))
    if not context.value:
        handle = ctypes.c_int()
        _check(cuda.cuDeviceGet(ctypes.byref(handle), device))
        _check(cuda.cuDevicePrimaryCtxRetain(ctypes.byref(context), handle))
        _check(cuda.cuCtxSetCurrent(context))


def load_binary(name, data, shared, device):
    cuda, module, function = _cuda(), ctypes.c_void_p(), ctypes.c_void_p()
    _ensure_context(device)
    _check(cuda.cuModuleLoadData(ctypes.byref(module), data))
    _check(cuda.cuModuleGetFunction(ctypes.byref(function), module, name.encode()))
    registers, local, threads = (_function_attribute(function, a) for a in (4, 3, 0))
    optin = _device_attribute(device, 97)
    if (
        shared > 49152 and optin > 49152 and cuda.cuFuncSetAttribute(function, 17, 3)
    ):  # no oversized shared memory
        _check(cuda.cuFuncSetCacheConfig(function, 1))
        _check(cuda.cuFuncSetAttribute(function, 8, optin - _function_attribute(function, 1)))
    return module.value, function.value, registers, local // 4, threads


def unload_module(module):
    _check(_cuda().cuModuleUnload(module))


def get_device_capability(device):
    return _device_attribute(device, 75), _device_attribute(device, 76)


def get_device_properties(device):
    capability = get_device_capability(device)
    return {
        "max_shared_mem": _device_attribute(device, 150 if capability == (10, 7) else 97),
        "max_num_regs": _device_attribute(device, 12),
        "multiprocessor_count": _device_attribute(device, 16),
        "warpSize": _device_attribute(device, 10),
        "sm_clock_rate": _device_attribute(device, 13),
        "mem_clock_rate": _device_attribute(device, 36),
        "mem_bus_width": _device_attribute(device, 37),
    }


def get_current_device():
    _ensure_context()
    device = ctypes.c_int()
    _check(_cuda().cuCtxGetDevice(ctypes.byref(device)))
    return device.value


def set_current_device(device):
    context, handle = ctypes.c_void_p(), ctypes.c_int()
    _check(_cuda().cuDeviceGet(ctypes.byref(handle), device))
    _check(_cuda().cuDevicePrimaryCtxRetain(ctypes.byref(context), handle))
    _check(_cuda().cuCtxSetCurrent(context))


def get_default_stream(device):
    set_current_device(device)
    return 0


def is_stream_capturing(stream):
    status = ctypes.c_int()
    _check(_cuda().cuStreamIsCapturing(ctypes.c_void_p(stream), ctypes.byref(status)))
    return status.value == 1


def occupancy_max_active_clusters(function, shared, cluster):
    cuda, most = _cuda(), ctypes.c_int()
    _check(cuda.cuFuncSetAttribute(function, 8, shared))
    attribute = _Attribute(_CLUSTER, 0, (cluster, 1, 1))
    config = _Config((cluster, 1, 1), (128, 1, 1), shared, None, ctypes.pointer(attribute), 1)
    _check(cuda.cuFuncSetAttribute(function, 14, 1))
    _check(
        cuda.cuOccupancyMaxActiveClusters(
            ctypes.byref(most), ctypes.c_void_p(function), ctypes.byref(config)
        )
    )
    return most.value


def set_printf_fifo_size(size):
    if size < 0:
        raise ValueError("fifo size must be non-negative")
    _ensure_context()
    old = ctypes.c_size_t()
    _check(_cuda().cuCtxGetLimit(ctypes.byref(old), 1))
    if old.value != size:
        _check(_cuda().cuCtxSetLimit(1, size))


class PyCUtensorMap:
    """A tensor descriptor: 128 bytes that CUDA fills and a kernel takes by value."""

    __slots__ = ("data",)

    def __init__(self):
        self.data = bytes(_MAP_BYTES)


def fill_tma_descriptor_tiled(
    address, swizzle, elem_size, elem_type, block, shape, strides, padding
):
    rank = len(block)
    if rank != len(shape) or rank != len(strides):
        raise RuntimeError("Rank mismatch")
    shape = [int(s) for s in reversed(shape)]
    steps = [elem_size * int(s) for s in reversed(strides[:-1])]
    steps.append(shape[-1] * (steps[-1] if steps else elem_size))
    raw = ctypes.create_string_buffer(_MAP_BYTES + 64)
    place = -(-ctypes.addressof(raw) // 64) * 64
    _check(_cuda().cuTensorMapEncodeTiled(
        ctypes.c_void_p(place), elem_type, rank, ctypes.c_void_p(address), (ctypes.c_uint64 * rank)(*shape),
        (ctypes.c_uint64 * rank)(*steps), (ctypes.c_uint32 * rank)(*(int(b) for b in reversed(block))),
        (ctypes.c_uint32 * rank)(*[1] * rank), 0, swizzle, 2, int(padding == 1),
    ))  # fmt: skip
    words = (ctypes.c_uint64 * (_MAP_BYTES // 8)).from_address(place)
    version = ctypes.c_int()
    _check(_cuda().cuDriverGetVersion(ctypes.byref(version)))
    if version.value <= 13010:  # as driver.c: older drivers set a wrong bit for small tensors
        last = sum((s - 1) * step for s, step in zip(shape, [elem_size, *steps]))
        if last + 1 < 128 * 1024:
            words[1] &= ~(1 << 21) & 0xFFFFFFFFFFFFFFFF
    out = PyCUtensorMap()
    out.data = bytes(words)
    return out


def fill_tma_descriptor_im2col(*_):
    raise NotImplementedError("Triton's im2col descriptors need a C compiler: install gcc.")


class PyKernelArg:
    __slots__ = ("nested_tuple", "type")

    def __init__(
        self,
        nested_tuple,
        type = 0,
    ):
        self.nested_tuple, self.type = nested_tuple, type


class _Signature:
    """How the arguments of one kernel are packed. A launch takes a slot from `free`, as another thread may launch too."""

    __slots__ = ("kinds", "pointers", "others", "pick", "packer", "offsets", "free")

    def __init__(self, types_):
        self.kinds = []
        codes, self.offsets, at = [], [], 0
        for name in types_:
            if name[:1] == "*":
                kind, code = "P", "Q"
            elif name in _INTS:
                kind = code = _INTS[name]
            elif name in _FLOATS:
                kind = code = _FLOATS[name]
            elif name == "bf16":
                kind, code = "bf16", "H"
            elif name == "nvTmaDesc":
                kind, code = "map", f"{_MAP_BYTES}s"
            else:
                raise RuntimeError(f"Unknown data type: {name!r}")
            step = 64 if kind == "map" else 8
            pad = -at % step
            size = struct.calcsize("<" + code)
            self.offsets.append(at + pad)
            codes.append(f"{pad}x{code}" if pad else code)
            at += pad + size
            self.kinds.append(kind)
        pad = -at % 8
        self.offsets += [at + pad, at + pad + 8]
        self.packer = struct.Struct("<" + "".join(codes) + (f"{pad}x" if pad else "") + "QQ")
        self.pointers = [i for i, kind in enumerate(self.kinds) if kind == "P"]
        convert = {"bf16": _bf16, "map": operator.attrgetter("data")}
        self.others = [(i, convert[k]) for i, k in enumerate(self.kinds) if k in convert]
        self.free, self.pick = [], None

    def choose(self, annotations):
        """How to take the kernel's own arguments out of a call: the constants are compiled in."""
        keep = [i for i, a in enumerate(annotations) if a.type == ARG_KERNEL]
        if any(a.type == ARG_TUPLE for a in annotations):
            self.pick = functools.partial(_flatten, annotations)
        elif len(keep) > 1:
            self.pick = operator.itemgetter(*keep)
        else:
            self.pick = lambda args: [args[i] for i in keep]
        return self.pick

    def slot(self):
        slot = _Slot()
        size = self.packer.size
        raw = ctypes.create_string_buffer(size + 64)
        slot.shift = -ctypes.addressof(raw) % 64
        base = ctypes.addressof(raw) + slot.shift
        params = (ctypes.c_void_p * len(self.offsets))(*(base + o for o in self.offsets))
        slot.raw, slot.params, slot.grid = raw, ctypes.addressof(params), None
        slot.keep = (params,)
        return slot


class _Slot:
    __slots__ = ("raw", "shift", "params", "grid", "config", "keep")

    def set_grid(self, grid):
        x, y, z, stream, cooperative, pdl, (warps, ctas, shared) = grid
        wanted = []
        if shared > 228 * 1024:
            wanted.append((_SHARED_MODE, (3,)))
        if pdl:
            wanted.append((_PDL, (1,)))
        if cooperative:
            wanted.append((_COOPERATIVE, (1,)))
        if ctas != 1:
            wanted += [(_CLUSTER, (ctas, 1, 1)), (_SPREAD, (1,))]
        attributes = (_Attribute * len(wanted))(*(_Attribute(i, 0, v) for i, v in wanted))
        config = _Config(
            (x * ctas, y, z), (32 * warps, 1, 1), shared, stream, attributes, len(wanted)
        )
        self.keep = self.keep[0], attributes, config
        self.config, self.grid = ctypes.addressof(config), grid


def build_signature_metadata(signature):
    return _Signature(signature)


def _pointer(value):
    if value is None:
        return 0
    if isinstance(value, int):
        return value
    try:
        address = value.data_ptr()
    except AttributeError:
        raise TypeError("Pointer argument must be either uint64 or have data_ptr method") from None
    if not address or getattr(value, "is_cuda", False):
        return address
    _ensure_context()
    out = ctypes.c_uint64()  # pinned host memory has an address of its own on the card
    code = _cuda().cuPointerGetAttribute(ctypes.byref(out), 3, address)
    if code == 1:
        raise ValueError("Pointer argument cannot be accessed from Triton (cpu tensor?)")
    _check(code)
    return out.value


def _bf16(value):
    return struct.unpack("<I", struct.pack("<f", value))[0] >> 16


def _wrap(kind, value):
    """As the C casts: an integer keeps its low bits, a float too large for float32 becomes infinite."""
    if kind in "fed":
        return float(value) if kind == "d" else ctypes.c_float(value).value
    bits = 8 * struct.calcsize("<" + kind)
    value = int(value) & ((1 << bits) - 1)
    return value - (1 << bits) if kind.islower() and value >> (bits - 1) else value


def _flatten(annotations, args):
    out = []
    for annotation, value in zip(annotations, args):
        if annotation.type == ARG_KERNEL:
            out.append(value)
        elif annotation.type == ARG_TUPLE:
            out += _flatten(annotation.nested_tuple, value)
    return out


def launch(
    x, y, z, stream, function, cooperative, pdl, kernel, metadata, enter, leave, scratch, profile, annotations, signature, args
):  # fmt: skip
    if enter is not None:
        enter(metadata)
    pick = signature.pick or signature.choose(annotations)
    flat = [
        *pick(args),
        0 if scratch is None else _pointer(scratch),
        0 if profile is None else _pointer(profile),
    ]
    for i in signature.pointers:
        value = flat[i]
        flat[i] = value.data_ptr() if getattr(value, "is_cuda", False) else _pointer(value)
    for i, convert in signature.others:
        flat[i] = convert(flat[i])
    free = signature.free
    try:
        slot = free.pop()
    except IndexError:
        slot = signature.slot()
    try:
        signature.packer.pack_into(slot.raw, slot.shift, *flat)
    except (struct.error, OverflowError):
        for i, kind in enumerate(signature.kinds):
            if kind not in ("P", "bf16", "map"):
                flat[i] = _wrap(kind, flat[i])
        signature.packer.pack_into(slot.raw, slot.shift, *flat)
    if x * y * z > 0:
        grid = x, y, z, stream, cooperative, pdl, kernel
        if slot.grid != grid:
            slot.set_grid(grid)
        if kernel[1] == 16:
            _check(_cuda().cuFuncSetAttribute(function, 14, 1))
        launch_kernel = _cuda().cuLaunchKernelEx
        code = launch_kernel(slot.config, function, slot.params, None)
        if code == 201:  # this thread has no CUDA context yet
            _ensure_context()
            code = launch_kernel(slot.config, function, slot.params, None)
        if code:
            _check(code)
    free.append(slot)
    if leave is not None:
        leave(metadata)


def _module():
    global IN_USE
    IN_USE = True
    module = types.ModuleType("cuda_utils", __doc__)
    for name in (
        "load_binary", "unload_module", "get_device_capability", "get_device_properties", "get_current_device",
        "set_current_device", "get_default_stream", "is_stream_capturing", "set_printf_fifo_size",
        "fill_tma_descriptor_tiled", "fill_tma_descriptor_im2col", "build_signature_metadata", "launch",
        "PyCUtensorMap", "PyKernelArg", "ARG_CONSTEXPR", "ARG_KERNEL", "ARG_TUPLE",
    ):  # fmt: skip
        setattr(module, name, globals()[name])
    module.cuOccupancyMaxActiveClusters = occupancy_max_active_clusters
    return module


def _key(source):
    source = source.encode() if isinstance(source, str) else source
    return hashlib.sha256(source.replace(b"\r\n", b"\n")).hexdigest()[:16]


def _refused_by_windows(error):
    """Smart App Control or another policy, in English or this Windows' language: never a missing compiler."""
    texts = [
        "Application Control policy has blocked this file",
        "Windows Smart App Control blocked",
    ]
    if hasattr(ctypes, "FormatError"):
        texts.append(ctypes.FormatError(_REFUSED).strip())
    for _ in range(20):
        if error is None:
            break
        text = " ".join(str(error).split())
        if getattr(error, "winerror", None) == _REFUSED:
            return True
        if isinstance(error, (ImportError, OSError)) and any(t and t in text for t in texts):
            return True
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return False


def _note():
    """The file in Triton's cache that says that Windows refused the compiled helper of this Triton and this Python."""
    import triton
    from triton import knobs

    build = (
        sysconfig.get_config_var("EXT_SUFFIX") or sys.version.split()[0]
    )  # Python version and architecture
    return os.path.join(
        knobs.cache.dir, f"unsloth-cuda_utils-refused-{triton.__version__}{build}.txt"
    )


def _was_refused():
    # Smart App Control refuses some builds of the same file and allows others, and shows a notice at each refusal: so a
    # new process asks again only after 30 days.
    try:
        age = time.time() - os.stat(_note()).st_mtime
        return (
            abs(age) < _REMEMBER_SECONDS
        )  # a new file can be some milliseconds "younger" than Windows' clock
    except Exception:
        return False


def _remember(refused):
    try:
        note = _note()
        if refused:
            os.makedirs(os.path.dirname(note), exist_ok = True)
            with open(note, "w", encoding = "utf-8") as f:
                f.write(
                    "Windows refused the cuda_utils that Triton compiled here. Unsloth uses its Python version for 30 "
                    f"days, then asks again. To ask again now, delete this file or set {SWITCH}=compiled.\n"
                )
        elif os.path.exists(note):
            os.remove(note)
    except Exception:
        pass  # a folder that cannot be written: the next process asks Windows again


def serve_without_compiler():
    """Triton still compiles its helper where it can; where that fails, or Windows refuses the result, it gets the one
    above. True when it may."""
    if os.environ.get(SWITCH, "").strip().lower() == "compiled":
        _remember(False)
        return False
    if sys.platform != "win32" and not sys.platform.startswith("linux"):
        return False
    try:
        from triton.runtime import build
    except Exception:
        return False
    # Triton 3.8 and later compile through _compile_so; 3.7 through compile_module_from_src. Older ones compile per kernel.
    entry = "_compile_so" if hasattr(build, "_compile_so") else "compile_module_from_src"
    original = getattr(build, entry, None)
    if original is None or getattr(original, _MARK, False):
        return original is not None

    @functools.wraps(original)
    def compile_module(src, *args, **kwargs):
        place = 1 if entry == "_compile_so" else 0  # after src_path
        name = kwargs.get("name", args[place] if len(args) > place else None)
        ours = name == "cuda_utils" and kwargs.get("load_module", True) and _key(src) in KNOWN
        if not ours:
            return original(src, *args, **kwargs)
        if os.environ.get(SWITCH, "").strip().lower() == "python" or _was_refused():
            return _module()
        try:
            module = original(src, *args, **kwargs)
            _remember(False)
            return module
        except (OSError, RuntimeError, ImportError, subprocess.CalledProcessError) as error:
            if _refused_by_windows(error):
                _remember(True)
            if sys.platform == "win32":  # after the message that Windows blocks a file
                print("Unsloth: Triton works without cuda_utils.", file = sys.stderr, flush = True)
            return _module()

    setattr(compile_module, _MARK, True)
    setattr(build, entry, compile_module)
    # Triton 3.7's driver has its own reference, perhaps older than another change to `build`.
    driver = sys.modules.get("triton.backends.nvidia.driver")
    if hasattr(driver, entry):
        setattr(driver, entry, compile_module)
    return True
