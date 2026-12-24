# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Triton's ``cuda_utils`` and ``hip_utils`` (backends/*/driver.c, Triton 3.7 to 3.9) in Python, on ctypes.

Triton compiles that helper on this PC, so it is a new unsigned library that Smart App Control may refuse, and without
it no kernel starts. Nothing is built here: the card's own driver library, which torch has loaded already, is called.
Standard library only: Studio loads this file by path."""

import contextlib
import ctypes
import importlib
import os
import re
import struct
import sys
import threading
import types

ARG_CONSTEXPR, ARG_KERNEL, ARG_TUPLE = 0, 1, 2

_INVALID_VALUE = 1
_KINDS = {  # driver.c's extractor numbers; 8, 16 and 32 bit integers wrap as in C
    "i8": 2,
    "i16": 3,
    "i1": 4,
    "i32": 4,
    "i64": 5,
    "u8": 6,
    "u16": 7,
    "u1": 8,
    "u32": 8,
    "u64": 9,
    "fp16": 10,
    "bf16": 11,
    "fp32": 12,
    "f32": 12,
    "fp64": 13,
    "nvTmaDesc": 14,
}
_POINTER, _FP16, _BF16, _FP32, _FP64, _TMA = 1, 10, 11, 12, 13, 14
_MASKS = {
    2: 0xFF,
    3: 0xFFFF,
    4: 0xFFFFFFFF,
    5: 0xFFFFFFFFFFFFFFFF,
    6: 0xFF,
    7: 0xFFFF,
    8: 0xFFFFFFFF,
    9: 0xFFFFFFFFFFFFFFFF,
}
_u64 = ctypes.c_uint64
_CONFIG = struct.Struct("=7I4xQQI4x")  # CUlaunchConfig
_ATTRIBUTE = struct.Struct("=I4x3I52x")  # CUlaunchAttribute: id, then a 64-byte union

_cuda = None
_local = threading.local()
_plans = {}


def _driver():
    global _cuda
    if _cuda is None:
        lib = (
            ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        )
        lib.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        lib.cuLaunchKernelEx.argtypes = [ctypes.c_void_p, _u64, ctypes.c_void_p, ctypes.c_void_p]
        lib.cuPointerGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, _u64]
        _cuda = lib
    return _cuda


def _error_text(code):
    text = ctypes.c_char_p()
    _driver().cuGetErrorString(code, ctypes.byref(text))
    return (text.value or b"unknown error").decode("utf-8", "replace")


def _check(code):
    if code:
        raise RuntimeError(f"Triton Error [CUDA]: {_error_text(code)}")


def _device_attribute(device, attribute):
    value = ctypes.c_int()
    _check(_driver().cuDeviceGetAttribute(ctypes.byref(value), attribute, device))
    return value.value


def _function_attribute(function, attribute):
    value = ctypes.c_int()
    _check(_driver().cuFuncGetAttribute(ctypes.byref(value), attribute, _u64(function)))
    return value.value


def _set_function_attribute(function, attribute, value):
    return _driver().cuFuncSetAttribute(_u64(function), attribute, ctypes.c_int(value))


def set_current_device(device):
    context = ctypes.c_void_p()
    _check(_driver().cuDevicePrimaryCtxRetain(ctypes.byref(context), device))
    _check(_driver().cuCtxSetCurrent(context))


def _ensure_context(device = 0):
    context = ctypes.c_void_p()
    _check(_driver().cuCtxGetCurrent(ctypes.byref(context)))
    if not context.value:
        set_current_device(device)


def get_current_device():
    _ensure_context()
    device = ctypes.c_int()
    _check(_driver().cuCtxGetDevice(ctypes.byref(device)))
    return device.value


def get_default_stream(device):
    set_current_device(device)
    return 0


def is_stream_capturing(stream):
    status = ctypes.c_int()
    _check(_driver().cuStreamIsCapturing(_u64(stream), ctypes.byref(status)))
    return status.value != 0


def get_device_capability(device):
    return _device_attribute(device, 75), _device_attribute(device, 76)


def get_device_properties(device):
    # CU_DEVICE_ATTRIBUTE_*: shared memory per block that a kernel may opt in to (150: oversized, sm_107 only) and so on
    return {
        "max_shared_mem": _device_attribute(
            device, 150 if get_device_capability(device) == (10, 7) else 97
        ),
        "max_num_regs": _device_attribute(device, 12),
        "multiprocessor_count": _device_attribute(device, 16),
        "warpSize": _device_attribute(device, 10),
        "sm_clock_rate": _device_attribute(device, 13),
        "mem_clock_rate": _device_attribute(device, 36),
        "mem_bus_width": _device_attribute(device, 37),
    }


def load_binary(name, data, shared, device):
    cuda = _driver()
    _ensure_context(device)
    module, function = _u64(), _u64()
    _check(cuda.cuModuleLoadData(ctypes.byref(module), ctypes.c_char_p(data)))
    _check(cuda.cuModuleGetFunction(ctypes.byref(function), module, name.encode()))
    function = function.value
    registers, local_bytes, max_threads = (_function_attribute(function, a) for a in (4, 3, 0))
    optin = _device_attribute(device, 97)
    # Attribute 17 value 3 = oversized shared memory; drivers without it take the older route.
    if shared > 49152 and optin > 49152 and _set_function_attribute(function, 17, 3):
        _check(cuda.cuFuncSetCacheConfig(_u64(function), 1))
        _check(_set_function_attribute(function, 8, optin - _function_attribute(function, 1)))
    return module.value, function, registers, local_bytes // 4, max_threads


def unload_module(module):
    _check(_driver().cuModuleUnload(_u64(module)))


def set_printf_fifo_size(size):
    if size < 0:
        raise ValueError("fifo size must be non-negative")
    _ensure_context()
    old = ctypes.c_size_t()
    _check(_driver().cuCtxGetLimit(ctypes.byref(old), 1))
    if old.value != size:
        _check(_driver().cuCtxSetLimit(1, ctypes.c_size_t(size)))


def _cluster_attribute(size):
    return _ATTRIBUTE.pack(4, size, 1, 1)


def cuOccupancyMaxActiveClusters(function, shared, cluster_dim):  # noqa: N802 - Triton's name
    _check(_set_function_attribute(function, 8, shared))
    attributes = ctypes.create_string_buffer(_cluster_attribute(cluster_dim))
    config = ctypes.create_string_buffer(
        _CONFIG.pack(cluster_dim, 1, 1, 128, 1, 1, shared, 0, ctypes.addressof(attributes), 1)
    )
    _check(_set_function_attribute(function, 14, 1))
    clusters = ctypes.c_int()
    _check(_driver().cuOccupancyMaxActiveClusters(ctypes.byref(clusters), _u64(function), config))
    return clusters.value


class PyCUtensorMap:
    __slots__ = ("_memory", "address")

    def __init__(self):
        self._memory = ctypes.create_string_buffer(256)
        self.address = (ctypes.addressof(self._memory) + 127) & ~127

    def words(self):
        return (_u64 * 16).from_address(self.address)


class PyKernelArg:
    __slots__ = ("nested_tuple", "type")

    def __init__(
        self,
        nested_tuple,
        type = 0,
    ):  # noqa: A002 - Triton's name
        self.nested_tuple, self.type = nested_tuple, type


def _tensor_map(encode, address, swizzle, elem_size, elem_type, shape, strides, padding, boxes):
    rank = len(shape)
    if rank != len(strides):
        raise RuntimeError("Rank mismatch")
    sizes = [int(n) for n in reversed(shape)]
    steps = [elem_size * int(n) for n in reversed(strides[:-1])]
    steps.append(sizes[-1] * (steps[-1] if steps else elem_size))
    found = PyCUtensorMap()
    code = getattr(_driver(), encode)(
        ctypes.c_void_p(found.address),
        ctypes.c_int(elem_type),
        ctypes.c_uint32(rank),
        _u64(address),
        (_u64 * rank)(*sizes),
        (_u64 * rank)(*steps),
        *boxes,
        ctypes.c_int(0),  # not interleaved
        ctypes.c_int(swizzle),
        ctypes.c_int(2),  # CU_TENSOR_MAP_L2_PROMOTION_L2_128B
        ctypes.c_int(1 if padding == 1 else 0),
    )
    if code:
        raise RuntimeError(
            f"Triton Error [CUDA]: Failed to create tensor map descriptor: {_error_text(code)}\n"
            f"elemType={elem_type} rank={rank} global_address={address:#x} elemSize={elem_size} "
            f"swizzle={swizzle} padding={padding}\nshape={sizes}\nstrides={steps[:-1]}"
        )
    return found, sizes, steps


def fill_tma_descriptor_tiled(
    address, swizzle, elem_size, elem_type, block_size, shape, strides, padding
):
    rank = len(block_size)
    if rank != len(shape):
        raise RuntimeError("Rank mismatch")
    boxes = (
        (ctypes.c_uint32 * rank)(*(int(n) for n in reversed(block_size))),
        (ctypes.c_uint32 * rank)(*[1] * rank),
    )
    found, sizes, steps = _tensor_map(
        "cuTensorMapEncodeTiled",
        address,
        swizzle,
        elem_size,
        elem_type,
        shape,
        strides,
        padding,
        boxes,
    )
    version = ctypes.c_int()
    _check(_driver().cuDriverGetVersion(ctypes.byref(version)))
    # CUTLASS commit b7ecaa6: older drivers need this bit cleared for a tensor below 128 KB.
    if version.value <= 13010:
        last = sum((n - 1) * step for n, step in zip(sizes, [elem_size, *steps]))
        if last + 1 < 128 * 1024:
            found.words()[1] &= ~(1 << 21)
    return found


def fill_tma_descriptor_im2col(
    address,
    swizzle,
    elem_size,
    elem_type,
    block_size,
    shape,
    strides,
    padding,
    pixel_box_lower,
    pixel_box_upper,
    element_strides,
):
    if len(block_size) != 2:
        raise RuntimeError("blockSize must have exactly 2 dimensions for im2col")
    if len(pixel_box_lower) != len(pixel_box_upper):
        raise RuntimeError("Pixel box corner rank mismatch")
    if len(element_strides) != len(shape):
        raise RuntimeError("elementStrides length must match tensor rank")
    pixels, channels = (int(n) for n in block_size)
    corners = ctypes.c_int * 5
    boxes = (
        corners(*(int(n) for n in reversed(pixel_box_lower))),
        corners(*(int(n) for n in reversed(pixel_box_upper))),
        ctypes.c_uint32(channels),
        ctypes.c_uint32(pixels),
        (ctypes.c_uint32 * len(shape))(*(int(n) for n in reversed(element_strides))),
    )
    return _tensor_map(
        "cuTensorMapEncodeIm2col",
        address,
        swizzle,
        elem_size,
        elem_type,
        shape,
        strides,
        padding,
        boxes,
    )[0]


def build_signature_metadata(signature):
    kinds = bytearray()
    for name in signature:
        kind = _POINTER if name[:1] == "*" and len(name) > 1 else _KINDS.get(name)
        if kind is None:
            raise RuntimeError(f"Unknown data type: {name!r}")
        kinds.append(kind)
    return bytes(kinds)


def _cuda_pointer(address):
    found = _u64()
    code = _driver().cuPointerGetAttribute(ctypes.addressof(found), 3, address)
    if code != _INVALID_VALUE:
        _check(code)
    return code, found.value


def _pointer(value, look_up = _cuda_pointer):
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
    # Not a tensor on the card: pinned memory may be used, other host memory may not.
    code, found = look_up(address)
    if code == _INVALID_VALUE:
        raise ValueError("Pointer argument cannot be accessed from Triton (cpu tensor?)")
    return found


def _float_bits(value, kind):
    if kind == _FP64:
        return struct.unpack("<Q", struct.pack("<d", value))[0]
    if kind == _FP16:
        return struct.unpack("<H", struct.pack("<e", value))[0]
    # c_float turns a number that is too large into infinity, as C does; struct raises.
    bits = struct.unpack("<I", bytes(ctypes.c_float(value)))[0]
    return bits >> 16 if kind == _BF16 else bits


class _Plan:
    """What a launch of one kernel needs every time: its argument kinds and, per thread, the memory for them."""

    def __init__(self, annotations, kinds):
        self.annotations, self.kinds = annotations, kinds  # keeps the id used as key taken
        self.nested = any(a.type == ARG_TUPLE for a in annotations)
        self.wanted = [i for i, a in enumerate(annotations) if a.type == ARG_KERNEL]
        self.count = len(kinds) + 2  # and the global and the profile scratch
        self.pack = struct.Struct(f"={self.count}Q").pack_into
        self.maps = [i for i, kind in enumerate(kinds) if kind == _TMA]
        self.id = object()

    def memory(self):
        """(values, parameters, address of the parameters) of this thread: ctypes lets others run during a launch."""
        table = getattr(_local, "memory", None)
        if table is None:
            table = _local.memory = {}
        found = table.get(self.id)
        if found is None:
            values = (_u64 * self.count)()
            base = ctypes.addressof(values)
            parameters = (_u64 * self.count)(*(base + 8 * i for i in range(self.count)))
            found = table[self.id] = (values, parameters, ctypes.addressof(parameters))
        return found


def _flatten(args, annotations, out):
    for value, annotation in zip(args, annotations):
        if annotation.type == ARG_KERNEL:
            out.append(value)
        elif annotation.type == ARG_TUPLE:
            _flatten(value, annotation.nested_tuple, out)
    return out


def _launch_memory():
    found = getattr(_local, "launch", None)
    if found is None:
        _ensure_context()  # a new thread may have none yet
        config = ctypes.create_string_buffer(_CONFIG.size)
        attributes = ctypes.create_string_buffer(_ATTRIBUTE.size * 5)
        found = _local.launch = (
            config,
            ctypes.addressof(config),
            attributes,
            ctypes.addressof(attributes),
        )
    return found


def _parameters(
    annotations,
    signature,
    args,
    *scratch,
    look_up = _cuda_pointer,
):
    """(address of the kernel's parameters, what has to live until the launch returned)."""
    plan = _plans.get(id(annotations))
    if plan is None:
        plan = _plans[id(annotations)] = _Plan(annotations, signature)
    flat = _flatten(args, annotations, []) if plan.nested else [args[i] for i in plan.wanted]
    for i, kind in enumerate(plan.kinds):
        value = flat[i]
        if kind == _POINTER:
            flat[i] = _pointer(value, look_up)
        elif kind < _FP16:
            flat[i] = value & _MASKS[kind]
        elif kind != _TMA:
            flat[i] = _float_bits(value, kind)
        elif type(value) is not PyCUtensorMap:
            raise TypeError(f"object must be of type PyCUtensorMap, got {type(value).__name__}")
    values, parameters, address = plan.memory()
    kept = None
    if plan.maps:  # the driver reads a tensor map from the map itself
        kept = [flat[i] for i in plan.maps]
        for i, tensor_map in zip(plan.maps, kept):
            parameters[i] = tensor_map.address
            flat[i] = 0
    plan.pack(values, 0, *flat, *(_pointer(s, look_up) for s in scratch))
    return address, kept


def launch(
    grid_x,
    grid_y,
    grid_z,
    stream,
    function,
    cooperative_grid,
    pdl,
    kernel_metadata,
    launch_metadata,
    enter_hook,
    exit_hook,
    global_scratch,
    profile_scratch,
    annotations,
    signature,
    args,
):
    cuda = _cuda or _driver()
    if enter_hook is not None:
        enter_hook(launch_metadata)
    config, config_address, attributes, attributes_address = _launch_memory()
    # kept: the tensor maps, which the driver reads during the launch
    parameters, kept = _parameters(annotations, signature, args, global_scratch, profile_scratch)
    if grid_x * grid_y * grid_z > 0:
        warps, ctas, shared = kernel_metadata
        chosen = []
        if shared > 228 * 1024:
            chosen.append((18, 3, 0, 0))  # oversized shared memory
        if pdl:
            chosen.append((6, 1, 0, 0))
        if cooperative_grid:
            chosen.append((2, 1, 0, 0))
        if ctas != 1:
            chosen += [(4, ctas, 1, 1), (5, 1, 0, 0)]  # cluster size, spread over the card
            if ctas == 16:
                _check(_set_function_attribute(function, 14, 1))
        for i, attribute in enumerate(chosen):
            _ATTRIBUTE.pack_into(attributes, i * _ATTRIBUTE.size, *attribute)
        _CONFIG.pack_into(
            config,
            0,
            grid_x * ctas,
            grid_y,
            grid_z,
            32 * warps,
            1,
            1,
            shared,
            stream,
            attributes_address,
            len(chosen),
        )
        code = cuda.cuLaunchKernelEx(config_address, function, parameters, None)
        if code:
            _check(code)
    if exit_hook is not None:
        exit_hook(launch_metadata)


class _Hip:
    """``hip_utils``, on the HIP library Triton names."""

    def __init__(self, path):
        lib = ctypes.CDLL(path)
        lib.hipGetErrorString.argtypes, lib.hipGetErrorString.restype = (
            [ctypes.c_int],
            ctypes.c_char_p,
        )
        size, address = ctypes.c_uint, ctypes.c_void_p
        lib.hipModuleLaunchKernel.argtypes = [_u64, *[size] * 7, _u64, address, address]
        lib.hipModuleLaunchCooperativeKernel.argtypes = [_u64, *[size] * 7, _u64, address, address]
        lib.hipPointerGetAttribute.argtypes = [address, ctypes.c_int, _u64]
        self.lib = lib

    def check(self, code):
        if code:
            text = (self.lib.hipGetErrorString(code) or b"unknown error").decode("utf-8", "replace")
            raise RuntimeError(f"Triton Error [HIP]:  Code: {code}, Messsage: {text}")

    def pointer(self, address):
        found = _u64(address)
        code = self.lib.hipPointerGetAttribute(ctypes.addressof(found), 3, address)
        if code:
            self.lib.hipGetLastError()  # clears it
        return code, found.value

    def get_device_properties(self, device):
        memory = ctypes.create_string_buffer(4096)  # hipDeviceProp_tR0600: 1472 bytes
        self.check(self.lib.hipGetDevicePropertiesR0600(memory, device))
        found = {
            name: ctypes.c_int.from_buffer(memory, offset).value
            for name, offset in (
                ("max_shared_mem", 296),
                ("max_num_regs", 304),
                ("warpSize", 308),
                ("sm_clock_rate", 348),
                ("multiprocessor_count", 388),
                ("mem_clock_rate", 608),
                ("mem_bus_width", 612),
                ("max_threads_per_sm", 624),
                ("cooperativeLaunch", 688),
            )
        }
        found["arch"] = ctypes.string_at(ctypes.addressof(memory) + 1160).decode()
        return found

    def load_binary(self, name, data, shared, device):
        module, function = _u64(), _u64()
        self.check(
            self.lib.hipModuleLoadDataEx(ctypes.byref(module), ctypes.c_char_p(data), 0, None, None)
        )
        self.check(self.lib.hipModuleGetFunction(ctypes.byref(function), module, name.encode()))
        found = []
        for attribute in (4, 3, 0):  # registers, local bytes, threads per block
            value = ctypes.c_int()
            self.lib.hipFuncGetAttribute(ctypes.byref(value), attribute, function)
            found.append(value.value)
        return module.value, function.value, found[0], found[1] // 4, found[2]

    def unload_module(self, module):
        self.check(self.lib.hipModuleUnload(_u64(module)))

    def create_tdm_descriptor(self, *args):
        raise RuntimeError("Tensor descriptors need the compiled hip_utils")

    def launch(
        self,
        cooperative_grid,
        grid_x,
        grid_y,
        grid_z,
        stream,
        function,
        global_scratch,
        profile_scratch,
        kernel_metadata,
        launch_metadata,
        enter_hook,
        exit_hook,
        warp_size,
        annotations,
        signature,
        args,
    ):
        if enter_hook is not None:
            enter_hook(launch_metadata)
        parameters, _ = _parameters(
            annotations, signature, args, global_scratch, profile_scratch, look_up = self.pointer
        )
        if grid_x * grid_y * grid_z != 0:
            warps, ctas, shared = kernel_metadata
            if ctas > 1:
                raise RuntimeError("Clusters need the compiled hip_utils")
            start = (
                self.lib.hipModuleLaunchCooperativeKernel
                if cooperative_grid
                else self.lib.hipModuleLaunchKernel
            )
            code = start(
                function,
                grid_x,
                grid_y,
                grid_z,
                warp_size * warps,
                1,
                1,
                shared,
                stream,
                parameters,
                None,
            )
            if code:
                self.check(code)
        if exit_hook is not None:
            exit_hook(launch_metadata)


class PyTDMDescriptor:
    pass


_SHARED = "PyKernelArg ARG_CONSTEXPR ARG_KERNEL ARG_TUPLE build_signature_metadata".split()
_CUDA = (
    "PyCUtensorMap load_binary unload_module get_current_device set_current_device get_default_stream "
    "is_stream_capturing get_device_capability get_device_properties cuOccupancyMaxActiveClusters "
    "set_printf_fifo_size fill_tma_descriptor_tiled fill_tma_descriptor_im2col launch"
).split()
_HIP = "load_binary unload_module get_device_properties create_tdm_descriptor launch".split()


def _cuda_utils(driver):
    found = types.ModuleType("cuda_utils")
    vars(found).update({name: globals()[name] for name in (*_SHARED, *_CUDA)})
    return found


def _hip_utils(driver):
    found, hip = types.ModuleType("hip_utils"), _Hip(driver._get_path_to_hip_runtime_dylib())
    vars(found).update({name: globals()[name] for name in _SHARED})
    vars(found).update({name: getattr(hip, name) for name in _HIP}, PyTDMDescriptor = PyTDMDescriptor)
    return found


# The C launch() reads its arguments by these formats: another one is a Triton this file does not know.
_BACKENDS = {
    "cuda_utils": ("nvidia", '"iiiKKpp(iii)OOOOOOy*O"', {*_SHARED, *_CUDA}, _cuda_utils),
    "hip_utils": (
        "amd",
        '"piiiKKOO(iii)OOOiOy*O"',
        {*_SHARED, *_HIP, "PyTDMDescriptor"},
        _hip_utils,
    ),
}


def install(name):
    """``name`` (cuda_utils or hip_utils) comes from here instead of the C compiler. False: not for this Triton."""
    try:
        backend, launch_format, known, build = _BACKENDS[name]
        version = tuple(map(int, importlib.import_module("triton").__version__.split(".")[:2]))
        driver = importlib.import_module(f"triton.backends.{backend}.driver")
        with open(
            os.path.join(os.path.dirname(driver.__file__), "driver.c"), encoding = "utf-8"
        ) as file:
            source = file.read()
        with open(driver.__file__, encoding = "utf-8") as file:
            asked = set(re.findall(r"\bmod\.(\w+)", file.read()))
    except Exception:
        return False
    if not (3, 7) <= version <= (3, 9):
        return False
    if launch_format not in source or not asked or not asked <= known:
        return False
    installed = False
    for compiler in ("compile_module_from_file", "compile_module_from_src"):  # 3.7 passes the text
        original = getattr(driver, compiler, None)
        if original is None:
            continue

        def compile_or_take(
            *args,
            _original = original,
            **kwargs,
        ):
            wanted = kwargs["name"] if "name" in kwargs else args[1]
            return build(driver) if wanted == name else _original(*args, **kwargs)

        setattr(driver, compiler, compile_or_take)
        installed = True
    return installed


@contextlib.contextmanager
def without_waiting(refusals):
    """``refusals`` (_windows_refused_libraries.py) asks for a refused file once more, but not for up to 30 seconds."""
    before, refusals.WAITS = refusals.WAITS, (0.0,)
    try:
        yield
    finally:
        refusals.WAITS = before


def _active_driver():
    from triton.runtime import driver
    return driver.active


def start_driver(refusals, build = _active_driver):
    """Create Triton's driver. True: Windows refused the library Triton compiled, and this file does its work.

    Raises what Triton raises. A Triton this file does not know gets the usual waiting time for its library."""
    try:
        with without_waiting(refusals):
            build()
        return False
    except Exception as error:
        if not refusals.came_from_refusal(error):
            raise
    import torch

    replaced = install("hip_utils" if getattr(torch.version, "hip", None) else "cuda_utils")
    build()
    if replaced:
        refusals._say("Triton's kernels run without that file, at the same speed.")
    return replaced
