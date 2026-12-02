# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""_nvlink_active counts only NVLinks between GPUs this process sees, read through a stubbed NVML."""

import ctypes
import importlib.util
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_auto():
    spec = importlib.util.spec_from_file_location(
        "_unsloth_parallel_auto_nvlink", os.path.join(_ROOT, "unsloth", "parallel_auto.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


GPU, SWITCH = 0, 2


class FakeNvml:
    """gpus: list of (uuid, (domain, bus, device)); links: {gpu index: [(remote (domain, bus, device), kind)]}."""

    def __init__(self, gpus, links):
        self.gpus, self.links = gpus, links
        self.inits = self.shutdowns = 0

    def _set(self, ref, value):
        ref._obj.value = value

    def _pci(self, ref, bdf):
        obj = ref._obj
        obj.domain, obj.bus, obj.device = bdf

    def nvmlInit_v2(self):
        self.inits += 1
        return 0

    def nvmlShutdown(self):
        self.shutdowns += 1
        return 0

    def nvmlDeviceGetCount_v2(self, ref):
        self._set(ref, len(self.gpus))
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, index, ref):
        self._set(ref, index + 1)
        return 0

    def nvmlDeviceGetHandleByUUID(self, uuid, ref):
        for index, (u, _) in enumerate(self.gpus):
            if u.encode() == uuid:
                self._set(ref, index + 1)
                return 0
        return 13  # NVML_ERROR_NOT_FOUND

    def _index(self, handle):
        return (handle.value if hasattr(handle, "value") else handle) - 1

    def nvmlDeviceGetPciInfo_v3(self, handle, ref):
        self._pci(ref, self.gpus[self._index(handle)][1])
        return 0

    def nvmlDeviceGetNvLinkState(self, handle, link, ref):
        links = self.links.get(self._index(handle), [])
        if link >= len(links):
            return 3  # NVML_ERROR_NOT_SUPPORTED
        self._set(ref, 1)
        return 0

    def nvmlDeviceGetNvLinkRemotePciInfo_v2(self, handle, link, ref):
        self._pci(ref, self.links[self._index(handle)][link][0])
        return 0

    def nvmlDeviceGetNvLinkRemoteDeviceType(self, handle, link, ref):
        self._set(ref, self.links[self._index(handle)][link][1])
        return 0


def _bdf(i):
    return (0, 0x10 + i, 0)


_GPUS = [(f"GPU-{i:08d}-0000-0000-0000-000000000000", _bdf(i)) for i in range(4)]
_SW = (0, 0xA0, 0)


def _probe(monkeypatch, lib, visible):
    auto = _load_auto()
    # Base reads NVML through ctypes.CDLL and walks every host GPU; head maps the visible GPUs by UUID.
    monkeypatch.setattr(ctypes, "CDLL", lambda name: lib)
    monkeypatch.setattr(auto, "_visible_cuda_uuids", lambda: visible, raising = False)
    return auto._nvlink_active()


@pytest.mark.parametrize(
    "links, visible, expected",
    [
        # 2 visible PCIe GPUs on a host whose other two GPUs share an NVLink: no NVLink for this job.
        ({2: [(_bdf(3), GPU)], 3: [(_bdf(2), GPU)]}, [0, 1], False),
        # The NVLinked pair is the visible pair.
        ({2: [(_bdf(3), GPU)], 3: [(_bdf(2), GPU)]}, [2, 3], True),
        # GPU 0 links to GPU 2 only; GPUs 0 and 1 are visible.
        ({0: [(_bdf(2), GPU)], 2: [(_bdf(0), GPU)]}, [0, 1], False),
        # NVSwitch fabric: two visible GPUs on the switch reach each other.
        ({i: [(_SW, SWITCH)] for i in range(4)}, [1, 3], True),
        # Only one visible GPU on the switch.
        ({0: [(_SW, SWITCH)]}, [0, 1], False),
        # One GPU per rank: any active link on it counts.
        ({1: [(_bdf(2), GPU)]}, [1], True),
        ({2: [(_bdf(3), GPU)]}, [1], False),
        ({}, [0, 1, 2, 3], False),
    ],
)
def test_nvlink_counts_only_visible_gpus(monkeypatch, links, visible, expected):
    lib = FakeNvml(_GPUS, links)
    got = _probe(monkeypatch, lib, [_GPUS[i][0] for i in visible])
    assert got is expected
    assert lib.inits == lib.shutdowns == 1


def test_unmapped_visible_gpu_cannot_tell(monkeypatch):
    lib = FakeNvml(_GPUS, {0: [(_bdf(1), GPU)]})
    assert _probe(monkeypatch, lib, ["GPU-unknown"]) is None
    assert _probe(monkeypatch, lib, None) is None


@pytest.mark.parametrize(
    "local_world, expected",
    [(None, 4), ("1", 4), ("2", 2), ("4", 4), ("8", 4)],
)
def test_visible_uuids_follow_local_ranks(monkeypatch, local_world, expected):
    import types

    props = [types.SimpleNamespace(uuid = f"{i:08d}-0000") for i in range(4)]
    cuda = types.SimpleNamespace(
        is_available = lambda: True,
        device_count = lambda: 4,
        get_device_properties = lambda i: props[i],
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda = cuda))
    if local_world is None:
        monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
    else:
        monkeypatch.setenv("LOCAL_WORLD_SIZE", local_world)
    got = _load_auto()._visible_cuda_uuids()
    assert got == [f"GPU-{i:08d}-0000" for i in range(expected)]
