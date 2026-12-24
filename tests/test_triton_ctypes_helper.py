# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""unsloth/_triton_ctypes_helper.py against a driver that only writes down what it was given. No GPU."""

import ctypes
import importlib.util
import math
import os
import struct
import threading
import types

import pytest

_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "unsloth",
    "_triton_ctypes_helper.py",
)


@pytest.fixture
def helper():
    spec = importlib.util.spec_from_file_location("_helper_under_test", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    launches = []

    def launch(config, function, parameters, extra):
        fields = struct.unpack("=7I4xQQI4x", ctypes.string_at(config, 56))
        attributes = [
            struct.unpack("=I4x3I52x", ctypes.string_at(fields[8] + 72 * i, 72))
            for i in range(fields[9])
        ]
        launches.append((fields[:8], function, attributes, parameters))
        return module.code

    def pointer(found, attribute, address):
        ctypes.c_uint64.from_address(found).value = address + 1
        return 1 if address == 666 else 0

    def error_text(code, text):
        text._obj.value = b"invalid argument"

    module.code = 0
    module.launches = launches
    module._cuda = types.SimpleNamespace(
        cuLaunchKernelEx = launch,
        cuPointerGetAttribute = pointer,
        cuGetErrorString = error_text,
        cuFuncSetAttribute = lambda *a: 0,
    )
    module._ensure_context = lambda device = 0: None
    return module


def _launch(
    helper,
    signature,
    args,
    annotations = None,
    grid = (2, 3, 4),
    metadata = (4, 1, 64),
    pdl = False,
):
    if annotations is None:
        annotations = [helper.PyKernelArg(None, helper.ARG_KERNEL) for _ in signature]
    kinds = helper.build_signature_metadata(signature)
    hooks = []
    helper.launch(
        *grid,
        7,
        99,
        False,
        pdl,
        metadata,
        "m",
        hooks.append,
        hooks.append,
        None,
        5,
        annotations,
        kinds,
        args,
    )
    if helper.launches:
        assert hooks == ["m", "m"]
        parameters = helper.launches[-1][3]
        count = len(kinds) + 2
        return [
            ctypes.string_at(address, 8)
            for address in (ctypes.c_uint64 * count).from_address(parameters)
        ]


# (type, what Python passes, the C type the kernel reads, what it must read)
_SCALARS = [
    ("i1", True, "<i", 1),
    ("i8", -5, "<b", -5),
    ("i16", -300, "<h", -300),
    ("i32", -70000, "<i", -70000),
    ("i32", 2**32 - 1, "<i", -1),
    ("i64", -(2**62), "<q", -(2**62)),
    ("u8", 200, "<B", 200),
    ("u32", 2**32 - 1, "<I", 2**32 - 1),
    ("u64", 2**63 + 5, "<Q", 2**63 + 5),
    ("fp16", 0.1, "<e", struct.unpack("<e", struct.pack("<e", 0.1))[0]),
    ("fp32", 0.1, "<f", struct.unpack("<f", struct.pack("<f", 0.1))[0]),
    ("f32", 1e300, "<f", math.inf),
    ("fp64", 0.1, "<d", 0.1),
    ("*fp32", None, "<Q", 0),
    ("*fp32", 12345, "<Q", 12345),
]


def test_every_argument_type_arrives_as_the_compiled_helper_passes_it(helper):
    names, values, formats, expected = zip(*_SCALARS)
    got = _launch(helper, names, values)
    read = [struct.unpack_from(f, raw)[0] for f, raw in zip(formats, got)]
    assert read == list(expected)
    assert [struct.unpack("<Q", raw)[0] for raw in got[-2:]] == [0, 5]  # the two scratch buffers
    bf16 = _launch(helper, ["bf16"], [1.5])[0]
    assert struct.unpack("<f", b"\0\0" + bf16[:2])[0] == 1.5


def test_the_launch_shape_and_attributes(helper):
    _launch(helper, ["i32"], [1], metadata = (4, 1, 64))
    assert helper.launches[-1][:3] == ((2, 3, 4, 128, 1, 1, 64, 7), 99, [])
    _launch(helper, ["i32"], [1], metadata = (8, 2, 230 * 1024), pdl = True)
    fields, _, attributes, _ = helper.launches[-1]
    assert fields[:4] == (4, 3, 4, 256)
    assert attributes == [(18, 3, 0, 0), (6, 1, 0, 0), (4, 2, 1, 1), (5, 1, 0, 0)]


def test_tuples_and_constants(helper):
    arg, const = (helper.PyKernelArg(None, t) for t in (helper.ARG_KERNEL, helper.ARG_CONSTEXPR))
    annotations = [helper.PyKernelArg([arg, const, helper.PyKernelArg([arg], 2)], 2), const, arg]
    got = _launch(helper, ["i32"] * 3, ((1, "c", (2,)), "c", 3), annotations)
    assert [struct.unpack("<Q", raw)[0] for raw in got[:3]] == [1, 2, 3]


def test_pointers(helper):
    card = types.SimpleNamespace(data_ptr = lambda: 4096, is_cuda = True)
    pinned = types.SimpleNamespace(data_ptr = lambda: 8192, is_cuda = False)
    host = types.SimpleNamespace(data_ptr = lambda: 666, is_cuda = False)
    got = _launch(helper, ["*fp32"] * 2, [card, pinned])
    assert [struct.unpack("<Q", raw)[0] for raw in got[:2]] == [4096, 8193]
    with pytest.raises(ValueError, match = "cpu tensor"):
        _launch(helper, ["*fp32"], [host])
    with pytest.raises(TypeError, match = "data_ptr"):
        _launch(helper, ["*fp32"], ["text"])


def test_tensor_maps_are_aligned_and_read_in_place(helper):
    maps = [helper.PyCUtensorMap() for _ in range(3)]
    for i, tensor_map in enumerate(maps):
        assert tensor_map.address % 128 == 0
        tensor_map.words()[0] = i + 10
    got = _launch(helper, ["nvTmaDesc", "i32", "nvTmaDesc"], [maps[0], 5, maps[2]])
    assert [struct.unpack("<Q", raw)[0] for raw in got[:3]] == [10, 5, 12]
    with pytest.raises(TypeError, match = "PyCUtensorMap"):
        _launch(helper, ["nvTmaDesc"], [1])


def test_an_empty_grid_is_not_launched_and_an_error_is_raised(helper):
    _launch(helper, ["i32"], [1], grid = (0, 1, 1))
    assert helper.launches == []
    helper.code = 1
    with pytest.raises(RuntimeError, match = r"Triton Error \[CUDA\]: invalid argument"):
        _launch(helper, ["i32"], [1])


def test_threads_do_not_share_their_arguments(helper):
    annotations = [helper.PyKernelArg(None, helper.ARG_KERNEL)]
    kinds = helper.build_signature_metadata(["i64"])
    inside, wrong = threading.Barrier(4, timeout = 30), []

    def slow(config, function, parameters, extra):
        inside.wait()  # every thread has filled its arguments
        address = ctypes.c_uint64.from_address(parameters).value
        if ctypes.c_uint64.from_address(address).value != function:
            wrong.append(function)
        return 0

    helper._cuda.cuLaunchKernelEx = slow

    def work(i):
        helper.launch(
            1,
            1,
            1,
            0,
            i,
            False,
            False,
            (4, 1, 0),
            None,
            None,
            None,
            None,
            None,
            annotations,
            kinds,
            (i,),
        )

    threads = [threading.Thread(target = work, args = (i + 1,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert wrong == []


def test_the_installed_triton_takes_it(monkeypatch):
    pytest.importorskip("triton")
    from triton.backends.amd import driver as amd
    from triton.backends.nvidia import driver as nvidia

    spec = importlib.util.spec_from_file_location("_helper_for_triton", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Asked before the compiler; a machine without a driver has no libcuda.
    monkeypatch.setattr(nvidia, "library_dirs", lambda: [])
    names = ("compile_module_from_file", "compile_module_from_src")
    before = [(d, n, getattr(d, n)) for d in (nvidia, amd) for n in names if hasattr(d, n)]
    try:
        assert module.install("cuda_utils")
        utils = object.__new__(nvidia.CudaUtils)
        utils.__init__()
        assert utils.launch is module.launch and nvidia.PyKernelArg is module.PyKernelArg
        assert module.install("hip_utils")
    finally:
        for driver, name, original in before:
            setattr(driver, name, original)


def test_a_newer_triton_is_declined(monkeypatch, helper):
    triton = pytest.importorskip("triton")
    from triton.backends.nvidia import driver

    names = ("compile_module_from_file", "compile_module_from_src")
    before = {name: getattr(driver, name, None) for name in names}
    monkeypatch.setattr(triton, "__version__", "3.10.0+git1")
    assert helper.install("cuda_utils") is False
    assert {name: getattr(driver, name, None) for name in names} == before


def test_a_new_thread_has_a_context_before_its_pointers_are_looked_up(helper):
    asked = []
    helper._ensure_context = lambda device = 0: asked.append("context")
    look_up = helper._cuda.cuPointerGetAttribute
    helper._cuda.cuPointerGetAttribute = lambda *a: asked.append("pointer") or look_up(*a)
    pinned = types.SimpleNamespace(data_ptr = lambda: 8192, is_cuda = False)
    _launch(helper, ["*fp32"], [pinned])
    assert asked == ["context", "pointer"]


def test_the_signed_helper_is_still_taken_first(helper, monkeypatch, tmp_path):
    path = os.path.join(os.path.dirname(_PATH), "_windows_refused_libraries.py")
    spec = importlib.util.spec_from_file_location("_refusals_under_test", path)
    refusals = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(refusals)
    (tmp_path / "signed.py").write_text("signed = True\n")
    monkeypatch.setattr(refusals, "_signed_helper", lambda *a: str(tmp_path / "signed.py"))
    build = types.SimpleNamespace(_compile_so = lambda src, name: "built here")
    refusals._use_signed_triton_helper(build)
    taken = []
    helper.start_driver(refusals, lambda: taken.append(build._compile_so("", name = "cuda_utils")))
    assert taken[0] != "built here" and taken[0].signed
