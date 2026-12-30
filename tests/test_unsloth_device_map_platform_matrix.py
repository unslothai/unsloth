# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import functools
from pathlib import Path
import importlib.util
import itertools
import os
import sys
import types

import pytest


def _load_source_segments():
    """Loaded by path so collection works without tests/conftest.py."""
    name = "unsloth_tests_shared_source_segments"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).resolve().parent / "_shared" / "source_segments.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


cached_source_segment = _load_source_segments().cached_source_segment

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOADER_UTILS = os.path.join(HERE, "unsloth", "models", "loader_utils.py")
_SRC = open(LOADER_UTILS, encoding = "utf-8").read()


# _build stubs this; a later real import in the same xdist worker would get the stub.
@pytest.fixture(autouse = True)
def _restore_stubbed_planner():
    saved = sys.modules.get("unsloth_zoo.device_map_planner")
    yield
    if saved is None:
        sys.modules.pop("unsloth_zoo.device_map_planner", None)
    else:
        sys.modules["unsloth_zoo.device_map_planner"] = saved


@functools.lru_cache(maxsize = None)
def _segments(source, select):
    """Compiled once: parsing loader_utils.py for each of 3,000 cases took 8 minutes."""
    return tuple(
        compile(cached_source_segment(source, node), LOADER_UTILS, "exec", dont_inherit = True)
        for node in ast.parse(source).body
        if select(node)
    )


def _is_resolver_node(node):
    if isinstance(node, ast.FunctionDef):
        return node.name in (
            "requested_device_map",
            "resolve_unsloth_device_map",
            "_placement_report",
            "_as_bytes",
        )
    if isinstance(node, ast.ClassDef):
        return node.name == "_DefaultDeviceMap"
    return isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in (
        "UNSLOTH_DEVICE_MAP",
        "UNSLOTH_BALANCED_DEVICE_MAP",
        "_PLANNED_DEVICE_MAPS",
        "DEFAULT_DEVICE_MAP",
        "_SIZE_UNITS",
    )


def _is_quantization_kwargs_node(node):
    return isinstance(node, ast.FunctionDef) and node.name == "planner_quantization_kwargs"


# (label, sys.platform, os.name, /proc/version marker for WSL)
HOSTS = [
    ("linux", "linux", "posix", "Linux version 6.8.0-generic"),
    ("windows", "win32", "nt", None),
    ("wsl", "linux", "posix", "Linux version 5.15.0-microsoft-standard-WSL2"),
    ("macos", "darwin", "posix", None),
]

# (label, DEVICE_TYPE_TORCH); ROCm torch reports "cuda".
ACCELERATORS = [
    ("nvidia", "cuda"),
    ("amd", "cuda"),
    ("intel", "xpu"),
    ("apple", "mps"),
    ("cpu", "cpu"),
]

DEVICE_COUNTS = [0, 1, 2, 8]

# None included: FastDiffusionModel.from_pretrained lets the caller clear it.
UNTOUCHED_DEVICE_MAPS = [
    "sequential",
    "auto",
    "balanced",
    "balanced_low_0",
    "cuda:0",
    "cuda:1",
    "cpu",
    "mps",
    "xpu:0",
    None,
    0,
    {"": 0},
    {"": "cuda:0"},
    {"model.embed_tokens": 0, "lm_head": 1},
]


class _FakeCuda:
    def __init__(
        self,
        count,
        count_raises = None,
        mem_raises = None,
    ):
        self._count = count
        self._count_raises = count_raises
        self._mem_raises = mem_raises

    def device_count(self):
        if self._count_raises is not None:
            raise self._count_raises
        return self._count

    def mem_get_info(self, index):
        if self._mem_raises is not None:
            raise self._mem_raises
        return (8 * 2**30, 16 * 2**30)


class _Recorder:
    def __init__(
        self,
        plan = None,
        raises = None,
    ):
        self.calls = []
        self._plan = plan
        self._raises = raises

    def __call__(self, model_name, **kwargs):
        self.calls.append((model_name, kwargs))
        if self._raises is not None:
            raise self._raises
        return self._plan


class _Plan:
    device_map = {"model.embed_tokens": 0, "lm_head": 1}

    def describe(self):
        return "<plan>"


def _build(
    *,
    device_type,
    devices,
    distributed,
    planner,
    planner_available = True,
    count_raises = None,
    mem_raises = None,
):
    ns = {
        "os": os,
        "torch": types.SimpleNamespace(
            cuda = _FakeCuda(devices, count_raises = count_raises, mem_raises = mem_raises)
        ),
        "DEVICE_TYPE_TORCH": device_type,
        "is_distributed": lambda: distributed,
        "unsloth_logging_enabled": lambda: False,
    }
    for segment in _segments(_SRC, _is_resolver_node):
        exec(segment, ns)

    planner_module = types.ModuleType("unsloth_zoo.device_map_planner")
    if planner_available:
        planner_module.plan_device_map_for_pretrained = planner
    sys.modules["unsloth_zoo.device_map_planner"] = planner_module
    return ns


@pytest.fixture
def host(request, monkeypatch):
    label, platform_name, os_name, proc_version = request.param
    monkeypatch.setattr(sys, "platform", platform_name, raising = False)
    monkeypatch.setattr(os, "name", os_name, raising = False)
    monkeypatch.setenv("UNSLOTH_TEST_HOST", label)
    if proc_version is not None:
        monkeypatch.setenv("UNSLOTH_TEST_PROC_VERSION", proc_version)
    return label


_HOST_IDS = [h[0] for h in HOSTS]


@pytest.mark.parametrize("host", HOSTS, ids = _HOST_IDS, indirect = True)
@pytest.mark.parametrize("accelerator,device_type", ACCELERATORS, ids = [a[0] for a in ACCELERATORS])
@pytest.mark.parametrize("devices", DEVICE_COUNTS)
@pytest.mark.parametrize("device_map", UNTOUCHED_DEVICE_MAPS, ids = repr)
def test_an_existing_device_map_is_identical_on_every_host(
    host, accelerator, device_type, devices, device_map, monkeypatch
):
    monkeypatch.delenv("UNSLOTH_AUTO_DEVICE_MAP", raising = False)
    planner = _Recorder(plan = _Plan())
    ns = _build(device_type = device_type, devices = devices, distributed = False, planner = planner)
    resolved = ns["resolve_unsloth_device_map"](
        ns["requested_device_map"](device_map), "unsloth/Qwen3-0.6B"
    )
    assert resolved is device_map
    assert planner.calls == []


@pytest.mark.parametrize("host", HOSTS, ids = _HOST_IDS, indirect = True)
@pytest.mark.parametrize("accelerator,device_type", ACCELERATORS, ids = [a[0] for a in ACCELERATORS])
@pytest.mark.parametrize("devices", DEVICE_COUNTS)
@pytest.mark.parametrize("distributed", [False, True])
@pytest.mark.parametrize("fast_inference", [False, True])
@pytest.mark.parametrize("full_finetuning", [False, True])
@pytest.mark.parametrize("planner_available", [False, True])
def test_the_sentinel_never_reaches_transformers(
    host,
    accelerator,
    device_type,
    devices,
    distributed,
    fast_inference,
    full_finetuning,
    planner_available,
    monkeypatch,
):
    monkeypatch.delenv("UNSLOTH_AUTO_DEVICE_MAP", raising = False)
    planner = _Recorder(plan = _Plan())
    ns = _build(
        device_type = device_type,
        devices = devices,
        distributed = distributed,
        planner = planner,
        planner_available = planner_available,
    )
    resolved = ns["resolve_unsloth_device_map"](
        "unsloth",
        "unsloth/Qwen3-0.6B",
        fast_inference = fast_inference,
        full_finetuning = full_finetuning,
    )
    assert resolved != "unsloth"
    assert resolved == "sequential" or isinstance(resolved, dict)


@pytest.mark.parametrize("host", HOSTS, ids = _HOST_IDS, indirect = True)
@pytest.mark.parametrize("accelerator,device_type", ACCELERATORS, ids = [a[0] for a in ACCELERATORS])
@pytest.mark.parametrize("devices", DEVICE_COUNTS)
@pytest.mark.parametrize("distributed", [False, True])
def test_the_planner_runs_exactly_where_a_plan_can_apply(
    host, accelerator, device_type, devices, distributed, monkeypatch
):
    monkeypatch.delenv("UNSLOTH_AUTO_DEVICE_MAP", raising = False)
    planner = _Recorder(plan = _Plan())
    ns = _build(
        device_type = device_type,
        devices = devices,
        distributed = distributed,
        planner = planner,
    )
    resolved = ns["resolve_unsloth_device_map"]("unsloth", "unsloth/Qwen3-0.6B")

    should_plan = device_type == "cuda" and devices >= 2 and not distributed
    assert bool(planner.calls) is should_plan
    if should_plan:
        assert resolved == _Plan.device_map
    else:
        assert resolved == "sequential"


@pytest.mark.parametrize("host", HOSTS, ids = _HOST_IDS, indirect = True)
@pytest.mark.parametrize("accelerator,device_type", ACCELERATORS, ids = [a[0] for a in ACCELERATORS])
@pytest.mark.parametrize("devices", DEVICE_COUNTS)
@pytest.mark.parametrize("value", ["0", "", "false", "no", "true", "1"])
def test_the_env_var_opts_in_on_1_and_nothing_else(
    host, accelerator, device_type, devices, value, monkeypatch
):
    monkeypatch.setenv("UNSLOTH_AUTO_DEVICE_MAP", value)
    planner = _Recorder(plan = _Plan())
    ns = _build(device_type = device_type, devices = devices, distributed = False, planner = planner)
    requested = ns["requested_device_map"](ns["DEFAULT_DEVICE_MAP"])
    assert requested == ("unsloth" if value == "1" else "sequential")
    assert ns["resolve_unsloth_device_map"](requested, "unsloth/Qwen3-0.6B") != "unsloth"
    assert ns["requested_device_map"]("sequential") == "sequential"


@pytest.mark.parametrize("host", HOSTS, ids = _HOST_IDS, indirect = True)
def test_an_old_unsloth_zoo_without_a_planner_still_loads(host, monkeypatch):
    monkeypatch.delenv("UNSLOTH_AUTO_DEVICE_MAP", raising = False)

    ns = _build(
        device_type = "cuda", devices = 4, distributed = False, planner = None, planner_available = False
    )
    assert ns["resolve_unsloth_device_map"]("unsloth", "unsloth/Qwen3-0.6B") == "sequential"

    # Block the import; deleting from sys.modules would just reimport a real planner.
    class _Blocked:
        def find_module(
            self,
            name,
            path = None,
        ):
            return None

        def find_spec(
            self,
            name,
            path = None,
            target = None,
        ):
            if name == "unsloth_zoo.device_map_planner":
                raise ModuleNotFoundError(f"No module named {name!r}")
            return None

    ns = _build(device_type = "cuda", devices = 4, distributed = False, planner = None)
    sys.modules.pop("unsloth_zoo.device_map_planner", None)
    blocker = _Blocked()
    sys.meta_path.insert(0, blocker)
    try:
        assert ns["resolve_unsloth_device_map"]("unsloth", "unsloth/Qwen3-0.6B") == "sequential"
    finally:
        sys.meta_path.remove(blocker)
        sys.modules.pop("unsloth_zoo.device_map_planner", None)


@pytest.mark.parametrize("host", HOSTS, ids = _HOST_IDS, indirect = True)
@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("planner blew up"),
        ValueError("bad config"),
        OSError("no network"),
        KeyError("lm_head"),
    ],
    ids = ["runtime", "value", "os", "key"],
)
def test_a_planner_that_raises_anything_but_infeasible_falls_back(host, error, monkeypatch):
    monkeypatch.delenv("UNSLOTH_AUTO_DEVICE_MAP", raising = False)
    planner = _Recorder(raises = error)
    ns = _build(device_type = "cuda", devices = 2, distributed = False, planner = planner)
    assert ns["resolve_unsloth_device_map"]("unsloth", "unsloth/Qwen3-0.6B") == "sequential"


@pytest.mark.parametrize("host", HOSTS, ids = _HOST_IDS, indirect = True)
def test_the_deliberate_refusal_is_not_swallowed(host, monkeypatch):
    """Matched by name, because an old unsloth_zoo may not export DeviceMapInfeasible."""
    monkeypatch.delenv("UNSLOTH_AUTO_DEVICE_MAP", raising = False)

    class DeviceMapInfeasible(RuntimeError):
        pass

    planner = _Recorder(raises = DeviceMapInfeasible("2 x 8 GiB is not enough"))
    ns = _build(device_type = "cuda", devices = 2, distributed = False, planner = planner)
    with pytest.raises(DeviceMapInfeasible):
        ns["resolve_unsloth_device_map"]("unsloth", "unsloth/Qwen3-0.6B")


@pytest.mark.parametrize("host", HOSTS, ids = _HOST_IDS, indirect = True)
@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("CUDA error: uncorrectable ECC error encountered"),
        RuntimeError("CUDA error: all CUDA-capable devices are busy or unavailable"),
        RuntimeError("CUDA driver initialization failed"),
    ],
    ids = ["ecc", "exclusive-process", "driver"],
)
def test_a_card_that_refuses_to_report_memory_does_not_fail_the_load(host, error, monkeypatch):
    monkeypatch.delenv("UNSLOTH_AUTO_DEVICE_MAP", raising = False)
    planner = _Recorder(plan = _Plan())
    ns = _build(
        device_type = "cuda",
        devices = 4,
        distributed = False,
        planner = planner,
        mem_raises = error,
    )
    assert ns["resolve_unsloth_device_map"]("unsloth", "unsloth/Qwen3-0.6B") == "sequential"
    assert planner.calls == []


@pytest.mark.parametrize("host", HOSTS, ids = _HOST_IDS, indirect = True)
def test_a_device_count_that_raises_does_not_fail_the_load(host, monkeypatch):
    monkeypatch.delenv("UNSLOTH_AUTO_DEVICE_MAP", raising = False)
    planner = _Recorder(plan = _Plan())
    ns = _build(
        device_type = "cuda",
        devices = 4,
        distributed = False,
        planner = planner,
        count_raises = RuntimeError("CUDA unknown error"),
    )
    assert ns["resolve_unsloth_device_map"]("unsloth", "unsloth/Qwen3-0.6B") == "sequential"
    assert planner.calls == []


def _planner_quantization_kwargs():
    ns = {"os": os}
    for segment in _segments(_SRC, _is_quantization_kwargs_node):
        exec(segment, ns)
    return ns["planner_quantization_kwargs"]


@pytest.mark.parametrize("host", HOSTS, ids = _HOST_IDS, indirect = True)
@pytest.mark.parametrize("four_bit,eight_bit", [(True, False), (False, True)], ids = ["4bit", "8bit"])
def test_a_zoo_without_the_shared_skip_list_still_loads_in_4bit(host, four_bit, eight_bit):
    build = _planner_quantization_kwargs()

    peft_utils = types.ModuleType("unsloth_zoo.peft_utils")
    saved = sys.modules.get("unsloth_zoo.peft_utils")
    sys.modules["unsloth_zoo.peft_utils"] = peft_utils
    try:
        kwargs = build(load_in_4bit = four_bit, load_in_8bit = eight_bit)
    finally:
        if saved is None:
            sys.modules.pop("unsloth_zoo.peft_utils", None)
        else:
            sys.modules["unsloth_zoo.peft_utils"] = saved

    assert kwargs == {"load_in_4bit": four_bit, "load_in_8bit": eight_bit}


def test_the_matrix_is_actually_the_product_we_claim():
    assert len(list(itertools.product(HOSTS, ACCELERATORS, DEVICE_COUNTS))) == 80
    assert len(UNTOUCHED_DEVICE_MAPS) == 14
