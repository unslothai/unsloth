# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An enforcing cgroup memory limit caps the unified-memory fit check and the safetensors reader's host reading.
Seen on a gfx1152 APU in a 2 GiB container on a 44 GiB host: GTT and /proc/meminfo showed the whole host, so FLUX.2
klein passed the fit check and was OOM-killed during load. No limit, "max", or a limit above the host figure change
nothing. CPU only: fake cgroup v1 / v2 trees, fake meminfo, fake GTT snapshots."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from utils import host_memory  # noqa: E402
from core.inference import diffusion as diffusion_mod  # noqa: E402
from core.inference import diffusion_memory as dm  # noqa: E402
from core.inference import llama_cpp  # noqa: E402
from core.inference import safetensors_pread as sp  # noqa: E402
from core.inference.diffusion import DiffusionBackend  # noqa: E402
from core.inference.diffusion_device import DiffusionDeviceTarget  # noqa: E402
from core.inference.diffusion_memory import DeviceMemory  # noqa: E402

MIB = 1024 * 1024
GIB = 1024 * MIB
V1_UNLIMITED = 9223372036854771712
GTT_MIB = 22418  # gfx1152 laptop APU: GTT is about half of its 44 GiB RAM
HOST_TOTAL = 44 * GIB
HOST_AVAILABLE = 41 * GIB
# FLUX.2 klein 4B as declared on the Hub (about 16 GB): fits the 18 GB GTT budget, not a 2 GiB container
KLEIN_4B = [
    ("transformer/diffusion_pytorch_model.safetensors", 7_750 * MIB),
    ("text_encoder/model.safetensors", 7_670 * MIB),
    ("vae/diffusion_pytorch_model.safetensors", 160 * MIB),
]


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(text, encoding = "utf-8")


@pytest.fixture
def cgroup(tmp_path, monkeypatch):
    """Every cgroup reader (shared + llama.cpp's patch points) on a fake tree; nothing written = no cgroup."""
    root = tmp_path / "cgroup"
    root.mkdir()
    proc = tmp_path / "proc_self_cgroup"
    proc.write_text("0::/\n", encoding = "utf-8")
    monkeypatch.setattr(host_memory, "CGROUP_ROOT", str(root))
    monkeypatch.setattr(host_memory, "PROC_SELF_CGROUP", str(proc))
    monkeypatch.setattr(llama_cpp, "_CGROUP_ROOT", str(root))
    monkeypatch.setattr(llama_cpp, "_PROC_SELF_CGROUP", str(proc))

    def v2(limit, current = None):
        _write(root / "memory.max", str(limit))
        if current is not None:
            _write(root / "memory.current", str(current))
            _write(root / "memory.stat", "anon 1\ninactive_file 0\nactive_file 0\n")

    def v1(limit, usage = None):
        proc.write_text("4:memory:/\n", encoding = "utf-8")
        _write(root / "memory" / "memory.limit_in_bytes", str(limit))
        if usage is not None:
            _write(root / "memory" / "memory.usage_in_bytes", str(usage))
            _write(root / "memory" / "memory.stat", "total_inactive_file 0\ntotal_active_file 0\n")

    return types.SimpleNamespace(v2 = v2, v1 = v1)


# ---- the pre-download fit check ----------------------------------------------------------------


def _target(vendor = "amd"):
    return DiffusionDeviceTarget(
        device = "cuda",
        dtype = "bfloat16",
        backend = "cuda",
        vendor = vendor,
        supports_model_cpu_offload = True,
        supports_default_torch_compile = False,
        supports_pinned_transfer = True,
        ordinal = None,
    )


def _verdict(
    monkeypatch,
    snapshot,
    files = KLEIN_4B,
):
    backend = DiffusionBackend()
    monkeypatch.setattr(backend, "_target_for_ordinal", lambda *_a, **_k: _target())
    monkeypatch.setattr(diffusion_mod, "snapshot_device_memory", lambda _t: snapshot)
    monkeypatch.setattr(
        dm, "_system_memory_mib", lambda: (HOST_TOTAL // MIB, HOST_AVAILABLE // MIB)
    )
    return backend.declared_footprint_shortfall(
        types.SimpleNamespace(name = "flux.2-klein", base_repo = "black-forest-labs/FLUX.2-klein-4B"),
        "black-forest-labs/FLUX.2-klein-4B",
        "black-forest-labs/FLUX.2-klein-4B",
        kind = "pipeline",
        declared_files = files,
    )


ROCM_APU = DeviceMemory("rocm", "cuda", "unified_memory", GTT_MIB, GTT_MIB)
MAC_64 = DeviceMemory(
    "mps", "mps", "unified_memory", 48 * 1024, 48 * 1024, metal_working_set_mib = 48 * 1024
)


def test_rocm_apu_without_a_cgroup_fits_klein(cgroup, monkeypatch):
    assert _verdict(monkeypatch, ROCM_APU) is None


@pytest.mark.parametrize("layout", ["v2", "v1"])
def test_rocm_apu_in_a_2_gib_container_refuses_klein_before_download(cgroup, monkeypatch, layout):
    if layout == "v2":
        cgroup.v2(2 * GIB, current = int(1.2 * GIB))
    else:
        cgroup.v1(2 * GIB, usage = int(1.2 * GIB))
    message = _verdict(monkeypatch, ROCM_APU)
    assert message is not None and "flux.2-klein" in message
    assert "2 GB memory limit (cgroup)" in message


@pytest.mark.parametrize(
    "setup",
    [
        lambda c: c.v2("max"),
        lambda c: c.v1(V1_UNLIMITED),
        lambda c: c.v2(64 * GIB, current = GIB),  # above GTT and above RAM
        lambda c: c.v1(64 * GIB, usage = GIB),
    ],
    ids = ["v2-max", "v1-unlimited", "v2-above-ram", "v1-above-ram"],
)
def test_an_unlimited_or_larger_cgroup_changes_nothing(cgroup, monkeypatch, setup):
    setup(cgroup)
    assert _verdict(monkeypatch, ROCM_APU) is None
    assert dm.unified_capacity_memory(ROCM_APU) == dm.replace(ROCM_APU, free_mib = GTT_MIB)


def test_capacity_is_the_limit_not_the_remainder(cgroup, monkeypatch):
    # A resident model's usage must not shrink the capacity the pre-download check measures.
    cgroup.v2(8 * GIB, current = 7 * GIB)
    capacity = dm.unified_capacity_memory(ROCM_APU)
    assert capacity.total_mib == 8 * 1024 and capacity.free_mib == 8 * 1024


def test_a_discrete_card_in_a_container_is_never_judged(cgroup, monkeypatch):
    cgroup.v2(2 * GIB, current = GIB)
    discrete = DeviceMemory("cuda", "cuda", "discrete_vram", 24 * 1024, 24 * 1024)
    assert _verdict(monkeypatch, discrete) is None


def test_mac_without_a_cgroup_is_unchanged(cgroup, monkeypatch):
    monkeypatch.setattr(dm, "_system_memory_mib", lambda: (64 * 1024, 40 * 1024))
    before = (
        dm._unified_capacity_memory(MAC_64) if hasattr(dm, "_unified_capacity_memory") else None
    )
    after = dm.unified_capacity_memory(MAC_64)
    assert after.total_mib == 64 * 1024 and after.free_mib == 64 * 1024
    if before is not None:
        assert after == before


# ---- the safetensors reader's host reading -----------------------------------------------------


@pytest.fixture
def host(monkeypatch):
    """Host-wide 44 GiB / 41 GiB available through psutil (the non-Linux branch, on both trees)."""
    import psutil

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: types.SimpleNamespace(total = HOST_TOTAL, available = HOST_AVAILABLE, percent = 7.0),
    )


@pytest.mark.parametrize("layout", ["v2", "v1"])
def test_pread_host_memory_is_capped_by_the_cgroup(cgroup, host, layout):
    if layout == "v2":
        cgroup.v2(2 * GIB, current = int(1.2 * GIB))
    else:
        cgroup.v1(2 * GIB, usage = int(1.2 * GIB))
    available, total = sp.host_memory()
    assert total == 2 * GIB
    assert available == (2 * GIB - int(1.2 * GIB)) // MIB * MIB
    use_pread, reason = sp.pressure_decision(15 * GIB)
    assert use_pread, reason


@pytest.mark.parametrize(
    "setup",
    [
        lambda c: None,
        lambda c: c.v2("max"),
        lambda c: c.v1(V1_UNLIMITED),
        lambda c: c.v2(64 * GIB, current = GIB),
    ],
    ids = ["no-cgroup", "v2-max", "v1-unlimited", "v2-above-ram"],
)
def test_pread_host_memory_without_a_binding_cgroup_is_the_host_reading(cgroup, host, setup):
    setup(cgroup)
    assert sp.host_memory() == (HOST_AVAILABLE, HOST_TOTAL)
    use_pread, _reason = sp.pressure_decision(15 * GIB)
    assert not use_pread  # 41 - 15 = 26 GiB >= 16 GiB headroom: mmap, as before


def test_pread_reads_proc_meminfo_on_linux_and_caps_it(cgroup, tmp_path, monkeypatch):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        f"MemTotal: {HOST_TOTAL // 1024} kB\nMemFree: 1 kB\nMemAvailable: {HOST_AVAILABLE // 1024} kB\n",
        encoding = "ascii",
    )
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sp, "MEMINFO", str(meminfo), raising = False)
    cgroup.v2(2 * GIB, current = GIB)
    assert sp.host_memory() == (GIB, 2 * GIB)
