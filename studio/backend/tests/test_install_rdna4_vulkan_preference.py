# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

_studio = Path(__file__).resolve().parent.parent.parent
if str(_studio) not in sys.path:
    sys.path.insert(0, str(_studio))

ilp = importlib.import_module("install_llama_prebuilt")

FORK = ilp.DEFAULT_PUBLISHED_REPO
GIB = 1024**3


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "GGML_VK_VISIBLE_DEVICES",
        "HSA_OVERRIDE_GFX_VERSION",
        "UNSLOTH_LLAMA_CPP_BACKEND",
        "UNSLOTH_FORCE_VULKAN",
        "UNSLOTH_RDNA4_VULKAN",
        "UNSLOTH_ROCM_GFX_ARCH",
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(ilp, "_amd_vulkan_icd_present", lambda: True)
    monkeypatch.setattr(ilp, "_kfd_rdna4_min_vram_bytes", lambda: 32 * GIB)
    monkeypatch.setattr(ilp, "_kfd_usable", lambda: False)


def _host(
    *,
    windows = False,
    gfx = "gfx1201",
    targets = None,
    **overrides,
):
    base = dict(
        system = "Windows" if windows else "Linux",
        machine = "amd64" if windows else "x86_64",
        is_windows = windows,
        is_linux = not windows,
        is_macos = False,
        is_x86_64 = True,
        is_arm64 = False,
        nvidia_smi = None,
        driver_cuda_version = None,
        compute_caps = [],
        visible_cuda_devices = None,
        has_physical_nvidia = False,
        has_usable_nvidia = False,
        has_rocm = True,
        rocm_gfx_target = gfx,
        rocm_gfx_targets = list(targets if targets is not None else [gfx]),
    )
    base.update(overrides)
    return ilp.HostInfo(**base)


def _routes_to_vulkan(host, **kw):
    routed, repo, tag, persist = ilp._route_to_vulkan_prebuilt(
        host, FORK, "pin", force_cpu = kw.pop("force_cpu", False), **kw
    )
    assert (repo, tag) == (FORK, "pin")
    if routed is host:
        assert persist is None
        return False
    assert routed.has_rocm is False and routed.vulkan_routed is True
    assert persist == "auto"
    return True


@pytest.mark.parametrize("gfx", ["gfx1200", "gfx1201"])
def test_linux_rdna4_with_24gb_or_more_takes_vulkan(gfx):
    host = _host(gfx = gfx)
    assert ilp._should_prefer_vulkan_for_amd_rdna4_linux(host) is True
    assert ilp._should_prefer_vulkan_for_amd_igpu(host) is False
    assert _routes_to_vulkan(host) is True


def _one_card(
    monkeypatch,
    sizes = (32 * GIB,),
    usable = True,
):
    monkeypatch.setattr(ilp, "_kfd_rdna4_vram_sizes", lambda: list(sizes))
    monkeypatch.setattr(ilp, "_kfd_usable", lambda: usable)


@pytest.mark.parametrize("gfx", ["gfx1200", "gfx1201"])
def test_one_card_that_rocm_can_open_takes_rocm(gfx, monkeypatch):
    _one_card(monkeypatch)
    assert ilp._should_prefer_vulkan_for_amd_rdna4_linux(_host(gfx = gfx)) is False
    assert _routes_to_vulkan(_host(gfx = gfx)) is False


def test_one_card_beside_an_igpu_takes_rocm(monkeypatch):
    _one_card(monkeypatch)
    assert _routes_to_vulkan(_host(targets = ["gfx1036", "gfx1201"])) is False


def test_one_card_without_kfd_access_takes_vulkan(monkeypatch):
    _one_card(monkeypatch, usable = False)
    assert _routes_to_vulkan(_host()) is True


def test_two_large_cards_stay_on_vulkan(monkeypatch):
    _one_card(monkeypatch, sizes = (32 * GIB, 32 * GIB))
    assert _routes_to_vulkan(_host(targets = ["gfx1201", "gfx1201"])) is True


def test_the_switch_restores_vulkan_on_one_card(monkeypatch):
    _one_card(monkeypatch)
    monkeypatch.setenv("UNSLOTH_RDNA4_VULKAN", "1")
    assert _routes_to_vulkan(_host()) is True


def test_an_automatic_vulkan_install_moves_to_rocm_on_update(monkeypatch):
    # The Vulkan route recorded "auto", so the next update asks the router again.
    _one_card(monkeypatch)
    route = ilp.route_backend_request(
        backend = "auto", published_repo = FORK, published_release_tag = "pin", host = _host()
    )
    assert route.host.has_rocm is True and route.host.vulkan_routed is False
    assert route.rocm_fallback_host is None


def test_two_r9700_cards_take_vulkan():
    assert _routes_to_vulkan(_host(targets = ["gfx1201", "gfx1201"])) is True


@pytest.mark.parametrize("igpu", ["gfx1036", "gfx1103", "gfx1151", "gfx90c"])
def test_an_igpu_beside_the_card_does_not_block_vulkan(igpu):
    # llama.cpp's Vulkan backend skips integrated GPUs while a discrete one exists.
    assert _routes_to_vulkan(_host(targets = [igpu, "gfx1201"])) is True


@pytest.mark.parametrize("other", ["gfx1100", "gfx1101", "gfx1030", "gfx90a", "gfx908", "gfx942"])
def test_another_discrete_arch_keeps_the_host_on_rocm(other):
    # Vulkan honours no HIP mask, so it would take the other card too.
    assert _routes_to_vulkan(_host(targets = ["gfx1201", other])) is False


def test_16gb_rdna4_card_keeps_rocm(monkeypatch):
    # MoE models spill experts on 16 GB; ROCm won there and Studio's auto MoE cache is CUDA / ROCm only.
    monkeypatch.setattr(ilp, "_kfd_rdna4_min_vram_bytes", lambda: 16 * GIB)
    assert _routes_to_vulkan(_host(gfx = "gfx1200")) is False
    monkeypatch.setenv("UNSLOTH_RDNA4_VULKAN", "1")
    assert _routes_to_vulkan(_host(gfx = "gfx1200")) is True


def test_unreadable_vram_keeps_rocm(monkeypatch):
    monkeypatch.setattr(ilp, "_kfd_rdna4_min_vram_bytes", lambda: None)
    assert _routes_to_vulkan(_host()) is False


@pytest.mark.parametrize("value", ["0", "false", "no", "off", " OFF "])
def test_kill_switch_keeps_rocm(value, monkeypatch):
    monkeypatch.setenv("UNSLOTH_RDNA4_VULKAN", value)
    assert _routes_to_vulkan(_host()) is False


def test_kill_switch_does_not_touch_the_apu_route(monkeypatch):
    monkeypatch.setenv("UNSLOTH_RDNA4_VULKAN", "0")
    assert _routes_to_vulkan(_host(gfx = "gfx1151")) is True


@pytest.mark.parametrize("backend", ["rocm", "cpu", "cuda"])
def test_an_explicit_backend_wins(backend):
    assert _routes_to_vulkan(_host(), llama_backend = backend) is False


@pytest.mark.parametrize("backend", ["rocm", "cpu"])
def test_an_explicit_backend_env_wins(backend, monkeypatch):
    monkeypatch.setenv("UNSLOTH_LLAMA_CPP_BACKEND", backend)
    assert _routes_to_vulkan(_host()) is False


def test_explicit_vulkan_on_rdna4_stays_a_choice():
    # Unlike the APU route: no CPU crash replay, and the kill switch cannot undo it on update.
    routed, _repo, _tag, persist = ilp._route_to_vulkan_prebuilt(
        _host(), FORK, "pin", force_cpu = False, llama_backend = "vulkan"
    )
    assert routed.vulkan_routed is True
    assert persist == "vulkan"


def test_force_cpu_wins():
    assert _routes_to_vulkan(_host(), force_cpu = True) is False


@pytest.mark.parametrize("gfx", ["gfx1200", "gfx1201"])
def test_windows_rdna4_is_unchanged(gfx):
    host = _host(windows = True, gfx = gfx)
    assert ilp._should_prefer_vulkan_for_amd_rdna4_linux(host) is False
    assert _routes_to_vulkan(host) is False


@pytest.mark.parametrize("gfx", ["gfx1100", "gfx1101", "gfx1030", "gfx90a", "gfx908", "gfx942"])
def test_other_linux_arches_are_unchanged(gfx):
    assert _routes_to_vulkan(_host(gfx = gfx)) is False


def test_the_apu_route_is_unchanged():
    assert _routes_to_vulkan(_host(gfx = "gfx1151")) is True


@pytest.mark.parametrize(
    "env",
    [
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "GGML_VK_VISIBLE_DEVICES",
    ],
)
def test_a_device_mask_keeps_rocm(env, monkeypatch):
    monkeypatch.setenv(env, "0")
    assert _routes_to_vulkan(_host()) is False


def test_hsa_override_keeps_rocm(monkeypatch):
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "12.0.1")
    assert _routes_to_vulkan(_host()) is False


def test_physical_nvidia_keeps_rocm():
    assert _routes_to_vulkan(_host(has_physical_nvidia = True)) is False


def test_nvidia_hidden_by_rocm_torch_keeps_rocm(monkeypatch):
    """ROCm torch on a mixed host clears has_physical_nvidia; the card's traces must still keep ROCm."""
    monkeypatch.setattr(ilp, "_rocm_torch_preferred", lambda: True)
    host = _host(
        has_physical_nvidia = True,
        has_usable_nvidia = True,
        nvidia_smi = "/usr/bin/nvidia-smi",
        nvidia_gpu_seen = True,
        compute_caps = ["89"],
        physical_compute_caps = ["89"],
    )
    route = ilp.route_backend_request(
        backend = None, published_repo = FORK, published_release_tag = "", host = host
    )
    assert route.host.has_rocm is True


def test_an_nvidia_smi_that_lists_no_gpu_does_not_block_rdna4_vulkan():
    # The driver keeps nvidia-smi on PATH after the card is gone.
    host = _host(nvidia_smi = "/usr/bin/nvidia-smi")
    assert ilp._should_prefer_vulkan_for_amd_rdna4_linux(host) is True


def test_a_listed_nvidia_gpu_without_caps_keeps_rdna4_on_rocm():
    # ROCm torch cleared has_physical_nvidia and the driver reported no compute_cap.
    host = _host(nvidia_smi = "/usr/bin/nvidia-smi", nvidia_gpu_seen = True)
    assert ilp._should_prefer_vulkan_for_amd_rdna4_linux(host) is False


def test_no_amd_vulkan_driver_keeps_rocm(monkeypatch):
    monkeypatch.setattr(ilp, "_amd_vulkan_icd_present", lambda: False)
    assert _routes_to_vulkan(_host()) is False


def test_route_keeps_the_arch_and_a_rocm_fallback():
    route = ilp.route_backend_request(
        backend = None, published_repo = FORK, published_release_tag = "pin", host = _host()
    )
    assert route.host.has_rocm is False
    assert route.persist_llama_backend == "auto"
    assert route.persist_rocm_gfx == "gfx1201"
    assert route.rocm_fallback_host is not None
    assert route.rocm_fallback_host.rocm_gfx_target == "gfx1201"


def test_the_plan_tries_rocm_before_cpu(monkeypatch):
    def _plans(_tag, plan_host, _repo, _release, **_kw):
        kinds = ["linux-rocm"] if plan_host.has_rocm else ["linux-vulkan", "linux-cpu"]
        return "b1", [
            ilp.InstallReleasePlan(
                requested_tag = "b1",
                llama_tag = "b1",
                release_tag = "b1",
                attempts = [
                    ilp.AssetChoice(
                        repo = FORK,
                        tag = "b1",
                        name = k,
                        url = f"https://x/{k}",
                        source_label = "test",
                        install_kind = k,
                    )
                    for k in kinds
                ],
                approved_checksums = {},
            )
        ]

    monkeypatch.setattr(ilp, "resolve_simple_install_release_plans", _plans)
    selection = ilp.select_backend_install(
        backend = None, llama_tag = "b1", published_repo = FORK, published_release_tag = "pin", host = _host()
    )
    assert [a.install_kind for a in selection.release_plans[0].attempts] == [
        "linux-vulkan",
        "linux-rocm",
        "linux-cpu",
    ]


def _node(root: Path, index: int, version: int, banks: list[tuple[int, int]]) -> None:
    node = root / str(index)
    (node / "mem_banks").mkdir(parents = True)
    (node / "properties").write_text(
        f"cpu_cores_count 0\ngfx_target_version {version}\n", encoding = "utf-8"
    )
    for i, (heap, size) in enumerate(banks):
        bank = node / "mem_banks" / str(i)
        bank.mkdir()
        bank.joinpath("properties").write_text(
            f"heap_type {heap}\nsize_in_bytes {size}\nflags 0\n", encoding = "utf-8"
        )


def test_kfd_reader_sizes_rdna4_nodes_only(tmp_path, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(ilp, "_KFD_TOPOLOGY_NODES", tmp_path)
    _node(tmp_path, 0, 0, [(0, 128 * GIB)])  # CPU node: system memory only
    _node(tmp_path, 1, 120001, [(1, 30 * GIB), (2, 2 * GIB)])  # R9700
    _node(tmp_path, 2, 110000, [(1, 8 * GIB)])  # gfx1100 is not sized
    assert ilp._kfd_rdna4_min_vram_bytes() == 32 * GIB
    assert ilp._kfd_rdna4_vram_sizes() == [32 * GIB]
    _node(tmp_path, 3, 120000, [(1, 16 * GIB)])  # RX 9060 XT
    assert sorted(ilp._kfd_rdna4_vram_sizes()) == [16 * GIB, 32 * GIB]
    assert ilp._kfd_rdna4_min_vram_bytes() == 16 * GIB


def test_kfd_reader_without_topology_or_rdna4(tmp_path, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(ilp, "_KFD_TOPOLOGY_NODES", tmp_path / "missing")
    assert ilp._kfd_rdna4_min_vram_bytes() is None
    monkeypatch.setattr(ilp, "_KFD_TOPOLOGY_NODES", tmp_path)
    _node(tmp_path, 0, 90010, [(1, 64 * GIB)])
    assert ilp._kfd_rdna4_min_vram_bytes() is None
