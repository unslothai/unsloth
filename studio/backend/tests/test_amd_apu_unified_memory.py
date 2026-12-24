# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GGML_CUDA_ENABLE_UNIFIED_MEMORY must be set only for AMD unified-memory APUs
(gfx1150/gfx1151/gfx1152), never for discrete AMD, NVIDIA, CPU or macOS."""

from __future__ import annotations

import sys
import types

import pytest

from core.inference.llama_cpp import LlamaCppBackend

_VISIBLE_DEVICE_MASKS = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")


@pytest.fixture(autouse = True)
def _no_inherited_gpu_mask(monkeypatch):
    """Clear inherited GPU masks per test: a shell mask remaps ordinal 0 off the fake host."""
    for _m in _VISIBLE_DEVICE_MASKS:
        monkeypatch.delenv(_m, raising = False)


# Taken before the autouse pin replaces them, so the readers themselves stay testable.
_REAL_CARVE_OUT_READER = LlamaCppBackend._windows_apu_carve_out_free_mib
_REAL_LINUX_CARVE_OUT_READER = LlamaCppBackend._linux_apu_carve_out_free_mib


@pytest.fixture(autouse = True)
def _no_host_carve_out(monkeypatch):
    """Pin the carve-out: on a Windows runner the registry and WDDM counters, and on a Linux APU
    runner amdgpu sysfs, would move the cap."""
    for reader in ("_windows_apu_carve_out_free_mib", "_linux_apu_carve_out_free_mib"):
        monkeypatch.setattr(LlamaCppBackend, reader, staticmethod(lambda: None))


_APUS = ("gfx1036", "gfx1103", "gfx1151")


def _fake_torch(
    hip,
    archs,
    *,
    cuda_ok = True,
    integrated = (),
):
    t = types.ModuleType("torch")
    t.version = types.SimpleNamespace(hip = hip)
    t.cuda = types.SimpleNamespace(
        is_available = lambda: cuda_ok,
        device_count = lambda: len(archs),
        get_device_properties = lambda i: types.SimpleNamespace(
            gcnArchName = archs[i], **({"is_integrated": True} if archs[i] in integrated else {})
        ),
    )
    return t


def _host(
    monkeypatch,
    archs,
    targets,
    *,
    backends = ("hip", "cpu"),
    vulkan = False,
    hip = "7.2.0",
):
    """A backend whose torch sees ``archs`` and whose package covers ``targets`` (None: it does not say)."""
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(hip, archs, integrated = _APUS))
    for name, value in {
        "_installed_llama_gfx_archs": frozenset(targets) if targets else None,
        "_installed_ggml_backends": frozenset(backends),
        "_is_vulkan_backend": vulkan,
        "_is_sycl_only_backend": False,
        "_integrated_cuda_unified_memory": False,
    }.items():
        monkeypatch.setattr(LlamaCppBackend, name, staticmethod(lambda *_a, _v = value: _v))
    monkeypatch.setattr("core.inference.llama_cpp._metal_capable_host", lambda: False)
    return LlamaCppBackend.__new__(LlamaCppBackend)


@pytest.mark.parametrize(
    "hip,archs,expected",
    [
        ("6.2.0", ["gfx1151:xnack-"], True),  # Strix Halo APU (suffix stripped)
        ("6.2.0", ["gfx1150"], True),  # Strix Point APU
        ("6.2.0", ["gfx1152"], True),  # Krackan Point APU (Radeon 860M/840M)
        ("6.2.0", ["gfx1152:sramecc-:xnack-"], True),  # same, feature flags stripped
        ("6.2.0", ["gfx1100"], False),  # discrete RDNA3
        ("6.2.0", ["gfx1201"], False),  # discrete RDNA4
        ("6.2.0", ["gfx942"], False),  # MI300X (data center)
        (None, ["sm_90"], False),  # NVIDIA (no torch.version.hip)
        ("6.2.0", ["gfx1100", "gfx1151"], True),  # mixed dGPU + APU
    ],
)
def test_apu_unified_memory_gating(monkeypatch, hip, archs, expected):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(hip, archs))
    assert LlamaCppBackend._amd_apu_wants_unified_memory() is expected


_GFX110X = ("gfx1100", "gfx1101", "gfx1102", "gfx1103")
_GFX120X = ("gfx1200", "gfx1201")
_RYZEN_DESKTOP = [
    "gfx1201",
    "gfx1036",
]  # Radeon card in a Ryzen 7000 / 9000 with integrated graphics


@pytest.mark.parametrize(
    "archs,targets,mask,expected",
    [
        (_RYZEN_DESKTOP, _GFX120X, None, "rocm"),
        (_RYZEN_DESKTOP[::-1], _GFX120X, None, "rocm"),
        (_RYZEN_DESKTOP, None, None, "rocm"),  # source build: coverage unknown
        (["gfx1036"], _GFX120X, "1", "unified"),  # the user picked the integrated GPU
        (["gfx1036"], _GFX120X, None, "unified"),  # integrated GPU only
        (["gfx1151"], ("gfx1151",), None, "unified"),  # Strix Halo alone
        (["gfx1100", "gfx1151"], ("gfx1151",), None, "unified"),  # package for the APU only
        (["gfx1100", "gfx1151"], _GFX110X, None, "rocm"),  # package for the card only
        (
            ["gfx1102", "gfx1103"],
            _GFX110X,
            None,
            "rocm",
        ),  # both usable, the card has its own memory
        (["gfx1201"], _GFX120X, None, "rocm"),
    ],
)
def test_backend_family_counts_only_usable_gpus(monkeypatch, archs, targets, mask, expected):
    if mask is not None:
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", mask)
    backend = _host(monkeypatch, archs, targets)
    assert backend._mtp_draft_gpu_backend("/fake/llama-server") == expected
    # The expert cache and the micro-batch ask the same question without a selection.
    rows = [(i, 20000) for i, _ in enumerate(archs)]
    assert backend._discrete_gpu_for_expert_spill(None, rows) is (expected == "rocm")


def test_backend_family_beside_other_vendors(monkeypatch):
    # An NVIDIA card with a CUDA build, whose torch is the ROCm one because of the AMD integrated GPU.
    backend = _host(monkeypatch, ["gfx1036"], None, backends = ("cuda", "cpu"))
    assert backend._mtp_draft_gpu_backend("/fake/llama-server") != "unified"
    # The same card with its own torch: no ROCm device at all.
    backend = _host(monkeypatch, ["sm_120"], None, backends = ("cuda", "cpu"), hip = None)
    assert backend._mtp_draft_gpu_backend("/fake/llama-server") == "cuda"
    backend = _host(monkeypatch, _RYZEN_DESKTOP, None, backends = ("vulkan", "cpu"), vulkan = True)
    assert backend._mtp_draft_gpu_backend("/fake/llama-server") == "vulkan"


def test_backend_family_without_torch(monkeypatch):
    backend = _host(monkeypatch, [], _GFX120X)
    monkeypatch.setitem(sys.modules, "torch", None)
    assert backend._mtp_draft_gpu_backend("/fake/llama-server") == "rocm"


def test_host_wide_checks_skip_an_integrated_gpu_llama_cpp_cannot_use(monkeypatch):
    ask = lambda b: b._fit_trim_host_has_shared_memory_gpu(  # noqa: E731
        "/fake/llama-server", is_vulkan_backend = False, gpu_indices = [0]
    )
    monkeypatch.setattr(LlamaCppBackend, "_integrated_cuda_gpu_ids", staticmethod(lambda: set()))
    assert ask(_host(monkeypatch, _RYZEN_DESKTOP, _GFX120X)) is False
    assert ask(_host(monkeypatch, _RYZEN_DESKTOP, None)) is True
    assert ask(_host(monkeypatch, ["gfx1151"], ("gfx1151",))) is True


def test_apu_guard_scopes_to_selected_gpu(monkeypatch):
    # Mixed host: physical id 0 = discrete gfx1100, 1 = gfx1151 APU.
    for _m in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(_m, raising = False)
    monkeypatch.setitem(sys.modules, "torch", _fake_torch("6.2.0", ["gfx1100", "gfx1151"]))
    assert LlamaCppBackend._amd_apu_wants_unified_memory([0]) is False
    assert LlamaCppBackend._amd_apu_wants_unified_memory([]) is False
    assert LlamaCppBackend._amd_apu_wants_unified_memory([1]) is True
    assert LlamaCppBackend._amd_apu_wants_unified_memory() is True


def test_apu_guard_honors_hip_visible_devices_mask(monkeypatch):
    # HIP's mask shows the APU as ordinal 0 but physical id 1, so [1] must still match.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    monkeypatch.setitem(sys.modules, "torch", _fake_torch("6.2.0", ["gfx1151"]))
    assert LlamaCppBackend._amd_apu_wants_unified_memory([1]) is True
    assert LlamaCppBackend._amd_apu_wants_unified_memory([0]) is False


def test_cpu_no_cuda_returns_false(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch("6.2.0", [], cuda_ok = False))
    assert LlamaCppBackend._amd_apu_wants_unified_memory() is False


def test_missing_torch_returns_false(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert LlamaCppBackend._amd_apu_wants_unified_memory() is False


_GB = 1024**3
_MIB_PER_GB = 1024
# Module-level (not a class attr) so it stays a plain function, not a bound method.
_shortfall = LlamaCppBackend._apu_ram_shortfall_message


class TestApuRamShortfall:
    """On a unified-memory APU, weights load into RAM, so an oversized model must be refused early."""

    def test_field_case_wsl_cap_refuses(self, monkeypatch):
        import core.inference.llama_cpp as llama_cpp

        monkeypatch.setattr(llama_cpp, "_is_wsl", lambda: True)
        msg = _shortfall(int(64.6 * _GB), 46 * _MIB_PER_GB)
        assert msg is not None
        assert "65 GB" in msg and "46 GB" in msg
        assert ".wslconfig" in msg

    def test_native_linux_shortfall_has_no_wsl_hint(self, monkeypatch):
        # #21554: a Radeon 780M on native Linux was told to edit .wslconfig.
        import core.inference.llama_cpp as llama_cpp

        monkeypatch.setattr(llama_cpp, "_is_wsl", lambda: False)
        msg = _shortfall(int(64.6 * _GB), 46 * _MIB_PER_GB)
        assert msg is not None
        assert "65 GB" in msg and "46 GB" in msg
        assert ".wslconfig" not in msg
        assert "WSL" not in msg

    def test_bare_metal_fits_allows(self):
        assert _shortfall(int(64.6 * _GB), 92 * _MIB_PER_GB) is None

    def test_unknown_available_never_refuses(self):
        assert _shortfall(int(64.6 * _GB), None) is None

    def test_boundary_at_headroom(self):
        assert _shortfall(20 * _GB, 23 * _MIB_PER_GB) is None
        assert _shortfall(20 * _GB, 21 * _MIB_PER_GB) is not None

    def test_available_system_memory_is_int_or_none(self):
        v = LlamaCppBackend._available_system_memory_mib()
        assert v is None or (isinstance(v, int) and v > 0)


# Real B200 profile; the host reserve is an absolute 1 GiB off free, not a percent of total.
_B200_TOTAL_MIB = 183359
_B200_FREE_MIB = 181928
_MIB = 1024 * 1024


def _fake_torch_with_memory(
    hip,
    archs,
    free_mib,
    total_mib,
    *,
    cuda_ok = True,
):
    """_fake_torch plus mem_get_info, which the memory probe needs."""
    t = _fake_torch(hip, archs, cuda_ok = cuda_ok)
    t.cuda.mem_get_info = lambda i: (free_mib * _MIB, total_mib * _MIB)
    return t


def _probe(
    monkeypatch,
    hip,
    archs,
    free_mib = _B200_FREE_MIB,
    total_mib = _B200_TOTAL_MIB,
):
    for _m in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(_m, raising = False)
    monkeypatch.setitem(
        sys.modules, "torch", _fake_torch_with_memory(hip, archs, free_mib, total_mib)
    )
    monkeypatch.setattr(LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda b: False))
    monkeypatch.setattr(LlamaCppBackend, "_find_llama_server_binary", staticmethod(lambda: "x"))
    # Pin host RAM: the shared path caps by it.
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 1 << 30)
    )
    monkeypatch.setattr(
        "core.inference.llama_cpp.subprocess.run",
        lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("no nvidia-smi")),
    )
    return LlamaCppBackend._get_gpu_memory()


class TestTheRocmProbeReservesHostRamOnAnApu:
    """ROCm reports no iGPU flag, so APUs were sized as discrete; the Vulkan probe already handled this."""

    def test_an_apu_loses_the_host_reserve_and_reports_no_total(self, monkeypatch):
        assert _probe(monkeypatch, "6.2.0", ["gfx1151:xnack-"]) == [(0, _B200_FREE_MIB - 1024, 0)]

    def test_a_discrete_amd_card_is_untouched(self, monkeypatch):
        assert _probe(monkeypatch, "6.2.0", ["gfx1100"]) == [(0, _B200_FREE_MIB, _B200_TOTAL_MIB)]

    def test_nvidia_through_the_torch_fallback_is_untouched(self, monkeypatch):
        """The real local GPU: no HIP, so nothing here may apply."""
        assert _probe(monkeypatch, None, ["sm_100"]) == [(0, _B200_FREE_MIB, _B200_TOTAL_MIB)]

    def test_a_mixed_host_only_reserves_on_the_apu(self, monkeypatch):
        assert _probe(monkeypatch, "6.2.0", ["gfx1100", "gfx1151"]) == [
            (0, _B200_FREE_MIB, _B200_TOTAL_MIB),
            (1, _B200_FREE_MIB - 1024, 0),
        ]

    def test_the_reserve_cannot_go_negative(self, monkeypatch):
        assert _probe(monkeypatch, "6.2.0", ["gfx1151"], free_mib = 512, total_mib = 512) == [(0, 0, 0)]

    @pytest.mark.parametrize("arch", ["gfx1150", "gfx1151", "gfx1152"])
    def test_every_unified_arch_is_covered(self, monkeypatch, arch):
        assert _probe(monkeypatch, "6.2.0", [arch])[0][1] == _B200_FREE_MIB - 1024

    def test_the_probe_and_the_mlock_gate_agree(self, monkeypatch):
        """Both read one arch map, so they cannot disagree about a device."""
        for arch, shared in (("gfx1151", True), ("gfx1100", False)):
            rows = _probe(monkeypatch, "6.2.0", [arch])
            assert (rows[0][2] == 0) is shared
            assert LlamaCppBackend._amd_apu_wants_unified_memory([0]) is shared


class TestTheGateStillFailsOpen:
    """Load-path helpers answer False rather than raise, so a bad argument skips the optimisation."""

    @pytest.mark.parametrize("gpu_indices", [5, [[0]], "0", [None], object()])
    def test_a_bad_gpu_indices_answers_false(self, monkeypatch, gpu_indices):
        monkeypatch.setitem(sys.modules, "torch", _fake_torch("6.2.0", ["gfx1151"]))
        assert LlamaCppBackend._amd_apu_wants_unified_memory(gpu_indices) is False

    def test_a_good_one_still_works(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch", _fake_torch("6.2.0", ["gfx1151"]))
        assert LlamaCppBackend._amd_apu_wants_unified_memory([0]) is True


class TestAmdSdkWheelsCountAsRocm:
    """AMD SDK wheels leave torch.version.hip unset; the arch map must use the same predicate."""

    @staticmethod
    def _torch(
        hip,
        version,
        archs = ("gfx1151",),
    ):
        t = _fake_torch(hip, list(archs))
        t.__version__ = version
        return t

    @pytest.mark.parametrize(
        ("hip", "version", "expected"),
        [
            ("6.2.0", "2.5.0+rocm6.2", True),
            (None, "2.11.0+rocm7.13", True),
            (None, "2.5.0+ROCm7.0", True),
            (None, "2.5.0+cu124", False),
            (None, "2.5.0", False),
        ],
    )
    def test_the_arch_map_matches_the_id_resolver(self, monkeypatch, hip, version, expected):
        monkeypatch.setitem(sys.modules, "torch", self._torch(hip, version))
        assert bool(LlamaCppBackend._rocm_unified_memory_gpu_ids()) is expected
        assert LlamaCppBackend._amd_apu_wants_unified_memory([0]) is expected


class TestTheApuBudgetIsCappedByHostRam:
    """Windows HIP without the SDK reports free==total (#7072), so the ROCm free
    figure cannot be trusted on a shared pool. System RAM is the real ceiling."""

    @staticmethod
    def _probe(monkeypatch, arch, free_mib, avail_mib):
        t = _fake_torch("6.2.0", [arch])
        t.cuda.mem_get_info = lambda i: (free_mib * 1024 * 1024, free_mib * 1024 * 1024)
        monkeypatch.setitem(sys.modules, "torch", t)
        for _m in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            monkeypatch.delenv(_m, raising = False)
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: avail_mib)
        )
        monkeypatch.setattr(LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda b: False))
        monkeypatch.setattr(
            LlamaCppBackend, "_find_llama_server_binary", staticmethod(lambda: "llama-server")
        )
        monkeypatch.setattr(
            "core.inference.llama_cpp.subprocess.run",
            lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("no nvidia-smi")),
        )
        return LlamaCppBackend._get_gpu_memory()

    def test_the_sentinel_is_capped(self, monkeypatch):
        assert self._probe(monkeypatch, "gfx1151", 100_000, 12_000) == [(0, 12_000 - 1024, 0)]

    def test_an_honest_smaller_free_wins(self, monkeypatch):
        """The cap is a ceiling, never a floor."""
        assert self._probe(monkeypatch, "gfx1151", 8_000, 64_000) == [(0, 8_000 - 1024, 0)]

    def test_unreadable_system_ram_keeps_the_old_answer(self, monkeypatch):
        assert self._probe(monkeypatch, "gfx1151", 100_000, None) == [(0, 100_000 - 1024, 0)]

    def test_a_discrete_card_is_never_capped(self, monkeypatch):
        assert self._probe(monkeypatch, "gfx1100", 100_000, 12_000) == [(0, 100_000, 100_000)]


class TestALinuxCarveOutIsCountedAboveHostRam:
    """A Linux BIOS carve-out is not in MemAvailable, yet HIP allocates from it; the cap must add it
    back or a 32 GB RAM / 96 GB VRAM Strix Halo is sized at its RAM."""

    @staticmethod
    def _probe(monkeypatch, hip_free_mib, avail_mib, carve_out_free_mib):
        monkeypatch.setattr(
            LlamaCppBackend,
            "_linux_apu_carve_out_free_mib",
            staticmethod(lambda: carve_out_free_mib),
        )
        return TestTheApuBudgetIsCappedByHostRam._probe(
            monkeypatch, "gfx1151", hip_free_mib, avail_mib
        )

    def test_a_96_gib_carve_out_is_usable(self, monkeypatch):
        # 32/96 split: HIP sees ~95 GiB, the OS has ~28 GiB available.
        assert self._probe(monkeypatch, 97_280, 28_672, 98_304) == [(0, 97_280 - 1024, 0)]

    def test_a_512_mib_carve_out_is_unchanged(self, monkeypatch):
        # Measured on a DevLab gfx1151 (512 MiB carve-out, 100 GiB GTT): Studio counted 99 GiB.
        assert self._probe(monkeypatch, 102_400, 124_916, 512) == [(0, 102_400 - 1024, 0)]

    def test_no_carve_out_reading_keeps_the_host_ram_cap(self, monkeypatch):
        assert self._probe(monkeypatch, 97_280, 28_672, None) == [(0, 28_672 - 1024, 0)]

    def test_a_carve_out_in_use_credits_only_what_is_left(self, monkeypatch):
        assert self._probe(monkeypatch, 97_280, 28_672, 4_096) == [(0, 32_768 - 1024, 0)]

    def test_host_ram_the_larger_pool_never_reads_it(self, monkeypatch):
        # Managed memory can only auto-engage here (host > HIP total), and HIP free <= total < host
        # keeps the cap from running, so host-backed pages never get the credit.
        def boom():
            raise AssertionError("carve-out read with host RAM the larger pool")

        monkeypatch.setattr(LlamaCppBackend, "_linux_apu_carve_out_free_mib", staticmethod(boom))
        assert TestTheApuBudgetIsCappedByHostRam._probe(
            monkeypatch, "gfx1151", 102_400, 124_916
        ) == [(0, 102_400 - 1024, 0)]


class TestTheLinuxCarveOutReader:
    _GIB = 1024**3

    @pytest.fixture(autouse = True)
    def _no_managed_memory_env(self, monkeypatch):
        for k in (
            "GGML_CUDA_ENABLE_UNIFIED_MEMORY",
            "UNSLOTH_ENABLE_UNIFIED_MEMORY",
            "UNSLOTH_DISABLE_UNIFIED_MEMORY",
        ):
            monkeypatch.delenv(k, raising = False)

    @staticmethod
    def _card(
        root,
        name,
        vendor,
        total = None,
        used = None,
    ):
        device = root / name / "device"
        device.mkdir(parents = True)
        if vendor is not None:
            (device / "vendor").write_text(vendor + "\n")
        if total is not None:
            (device / "mem_info_vram_total").write_text(f"{total}\n")
        if used is not None:
            (device / "mem_info_vram_used").write_text(f"{used}\n")

    @staticmethod
    def _read(
        monkeypatch,
        root,
        *,
        platform = "linux",
        wsl = False,
    ):
        monkeypatch.setattr("core.inference.llama_cpp.sys.platform", platform)
        monkeypatch.setattr("core.inference.llama_cpp._is_wsl", lambda: wsl)
        return _REAL_LINUX_CARVE_OUT_READER(str(root))

    def test_one_amd_card_credits_what_is_unused(self, monkeypatch, tmp_path):
        self._card(tmp_path, "card1", "0x1002", 96 * self._GIB, 2 * self._GIB)
        assert self._read(monkeypatch, tmp_path) == 94 * 1024

    def test_other_vendors_and_connectors_are_ignored(self, monkeypatch, tmp_path):
        self._card(tmp_path, "card0", "0x8086")
        self._card(tmp_path, "card1", "0x1002", 512 * 1024**2, 0)
        self._card(tmp_path, "card1-eDP-1", "0x1002", 96 * self._GIB, 0)
        self._card(tmp_path, "card2", None)  # platform device, no PCI vendor
        assert self._read(monkeypatch, tmp_path) == 512

    def test_a_full_carve_out_credits_nothing(self, monkeypatch, tmp_path):
        self._card(tmp_path, "card1", "0x1002", 4 * self._GIB, 5 * self._GIB)
        assert self._read(monkeypatch, tmp_path) == 0

    def test_two_amd_cards_have_no_single_answer(self, monkeypatch, tmp_path):
        self._card(tmp_path, "card0", "0x1002", 512 * 1024**2, 0)
        self._card(tmp_path, "card1", "0x1002", 16 * self._GIB, 0)
        assert self._read(monkeypatch, tmp_path) is None

    @pytest.mark.parametrize(("total", "used"), [(None, 0), (96 * 1024**3, None), ("garbage", 0)])
    def test_an_unreadable_card_is_none(self, monkeypatch, tmp_path, total, used):
        self._card(tmp_path, "card1", "0x1002", total, used)
        assert self._read(monkeypatch, tmp_path) is None

    def test_no_drm_root_is_none(self, monkeypatch, tmp_path):
        assert self._read(monkeypatch, tmp_path / "missing") is None

    def test_no_amd_card_is_none(self, monkeypatch, tmp_path):
        self._card(tmp_path, "card0", "0x8086")
        assert self._read(monkeypatch, tmp_path) is None

    @pytest.mark.parametrize(
        ("platform", "wsl"), [("win32", False), ("darwin", False), ("linux", True)]
    )
    def test_off_bare_metal_linux_is_none(self, monkeypatch, tmp_path, platform, wsl):
        self._card(tmp_path, "card1", "0x1002", 96 * self._GIB, 0)
        assert self._read(monkeypatch, tmp_path, platform = platform, wsl = wsl) is None

    @pytest.mark.parametrize(
        "env",
        [{"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1"}, {"UNSLOTH_ENABLE_UNIFIED_MEMORY": "1"}],
    )
    def test_managed_memory_gets_no_credit(self, monkeypatch, tmp_path, env):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        self._card(tmp_path, "card1", "0x1002", 96 * self._GIB, 0)
        assert self._read(monkeypatch, tmp_path) is None

    def test_an_opt_out_keeps_the_credit(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "1")
        monkeypatch.setenv("UNSLOTH_DISABLE_UNIFIED_MEMORY", "1")
        self._card(tmp_path, "card1", "0x1002", 96 * self._GIB, 0)
        assert self._read(monkeypatch, tmp_path) == 96 * 1024


class TestAWindowsCarveOutIsCountedAboveHostRam:
    @staticmethod
    def _probe(monkeypatch, hip_free_mib, avail_mib, carve_out_free_mib):
        monkeypatch.setattr(
            LlamaCppBackend,
            "_windows_apu_carve_out_free_mib",
            staticmethod(lambda: carve_out_free_mib),
        )
        return TestTheApuBudgetIsCappedByHostRam._probe(
            monkeypatch, "gfx1151", hip_free_mib, avail_mib
        )

    def test_the_reported_strix_halo_gets_its_carve_out(self, monkeypatch):
        # #19768: 64 GB, 32 GB carve-out, HIP 44,765 MiB free, Windows 17,002 MiB available.
        assert self._probe(monkeypatch, 44_765, 17_002, 30_500) == [(0, 44_765 - 1024, 0)]

    def test_the_hip_reading_still_bounds_it(self, monkeypatch):
        assert self._probe(monkeypatch, 40_000, 17_002, 30_500) == [(0, 40_000 - 1024, 0)]

    def test_a_carve_out_in_use_credits_only_what_is_left(self, monkeypatch):
        assert self._probe(monkeypatch, 44_765, 17_002, 4_000) == [(0, 21_002 - 1024, 0)]

    def test_no_carve_out_reading_keeps_the_host_ram_cap(self, monkeypatch):
        assert self._probe(monkeypatch, 44_765, 17_002, None) == [(0, 17_002 - 1024, 0)]

    def test_hip_below_host_ram_never_asks(self, monkeypatch):
        def _boom():
            raise AssertionError("read although the RAM cap does not bind")

        monkeypatch.setattr(LlamaCppBackend, "_windows_apu_carve_out_free_mib", staticmethod(_boom))
        assert TestTheApuBudgetIsCappedByHostRam._probe(
            monkeypatch, "gfx1151", 78_471, 114_646
        ) == [(0, 78_471 - 1024, 0)]

    def test_a_discrete_card_never_asks(self, monkeypatch):
        def _boom():
            raise AssertionError("read for a discrete card")

        monkeypatch.setattr(LlamaCppBackend, "_windows_apu_carve_out_free_mib", staticmethod(_boom))
        assert TestTheApuBudgetIsCappedByHostRam._probe(
            monkeypatch, "gfx1100", 100_000, 12_000
        ) == [(0, 100_000, 100_000)]


class TestTheWindowsCarveOutReader:
    _GIB = 1024**3

    @pytest.fixture(autouse = True)
    def _no_managed_memory_env(self, monkeypatch):
        for k in (
            "GGML_CUDA_ENABLE_UNIFIED_MEMORY",
            "UNSLOTH_ENABLE_UNIFIED_MEMORY",
            "UNSLOTH_DISABLE_UNIFIED_MEMORY",
            "UNSLOTH_GPU_QUERY_CACHE",
        ):
            monkeypatch.delenv(k, raising = False)

    @staticmethod
    def _read(
        monkeypatch,
        carve_out,
        used,
        *,
        platform = "win32",
    ):
        calls = {"carve_out": 0, "used": 0}

        def _carve_out(*a, **k):
            calls["carve_out"] += 1
            assert k.get("rocm_fallback") is False  # the HIP total on Windows includes shared RAM
            return carve_out

        def _used():
            calls["used"] += 1
            return used

        monkeypatch.setattr("core.inference.llama_cpp.sys.platform", platform)
        monkeypatch.setattr(
            LlamaCppBackend, "_igpu_dedicated_memory_bytes", staticmethod(_carve_out)
        )
        monkeypatch.setattr(LlamaCppBackend, "_windows_apu_gpu_used_bytes", staticmethod(_used))
        monkeypatch.setattr(LlamaCppBackend, "_WINDOWS_APU_CARVE_OUT_FREE", None)
        return _REAL_CARVE_OUT_READER(), calls

    def test_unused_carve_out_is_returned(self, monkeypatch):
        answer, _calls = self._read(monkeypatch, 32 * self._GIB, 1.5 * self._GIB)
        assert answer == 30 * 1024 + 512

    def test_usage_past_the_carve_out_credits_nothing(self, monkeypatch):
        answer, _calls = self._read(monkeypatch, 32 * self._GIB, 40 * self._GIB)
        assert answer == 0

    def test_unreadable_usage_is_none(self, monkeypatch):
        answer, _calls = self._read(monkeypatch, 32 * self._GIB, None)
        assert answer is None

    @pytest.mark.parametrize("carve_out", [None, 0])
    def test_no_carve_out_skips_the_counters(self, monkeypatch, carve_out):
        answer, calls = self._read(monkeypatch, carve_out, 1.0 * self._GIB)
        assert answer is None
        assert calls["used"] == 0

    @pytest.mark.parametrize("platform", ["linux", "darwin"])
    def test_off_windows_is_none(self, monkeypatch, platform):
        answer, calls = self._read(monkeypatch, 32 * self._GIB, 0.0, platform = platform)
        assert answer is None
        assert calls == {"carve_out": 0, "used": 0}

    @pytest.mark.parametrize(
        "env",
        [{"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1"}, {"UNSLOTH_ENABLE_UNIFIED_MEMORY": "1"}],
    )
    def test_managed_memory_gets_no_credit(self, monkeypatch, env):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        answer, calls = self._read(monkeypatch, 32 * self._GIB, 1.0 * self._GIB)
        assert answer is None
        assert calls == {"carve_out": 0, "used": 0}

    def test_an_opt_out_keeps_the_credit(self, monkeypatch):
        monkeypatch.setenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "1")
        monkeypatch.setenv("UNSLOTH_DISABLE_UNIFIED_MEMORY", "1")
        answer, _calls = self._read(monkeypatch, 32 * self._GIB, 2.0 * self._GIB)
        assert answer == 30 * 1024

    def test_a_slow_read_is_still_reused(self, monkeypatch):
        import core.inference.llama_cpp as lc

        clock = [1000.0]
        monkeypatch.setattr(lc, "time", types.SimpleNamespace(monotonic = lambda: clock[0]))

        def _slow_used():
            clock[0] += lc._WINDOWS_APU_CARVE_OUT_TTL_S + 1.0
            return 2.0 * self._GIB

        self._read(monkeypatch, 32 * self._GIB, 2.0 * self._GIB)
        monkeypatch.setattr(
            LlamaCppBackend, "_windows_apu_gpu_used_bytes", staticmethod(_slow_used)
        )
        monkeypatch.setattr(LlamaCppBackend, "_WINDOWS_APU_CARVE_OUT_FREE", None)
        _REAL_CARVE_OUT_READER()
        clock[0] += 1.0
        monkeypatch.setattr(
            LlamaCppBackend,
            "_windows_apu_gpu_used_bytes",
            staticmethod(lambda: pytest.fail("re-read inside the TTL")),
        )
        assert _REAL_CARVE_OUT_READER() == 30 * 1024

    def test_a_failing_reader_is_none(self, monkeypatch):
        def _boom(*a, **k):
            raise OSError("registry")

        self._read(monkeypatch, 32 * self._GIB, 0.0)
        monkeypatch.setattr(LlamaCppBackend, "_igpu_dedicated_memory_bytes", staticmethod(_boom))
        monkeypatch.setattr(LlamaCppBackend, "_WINDOWS_APU_CARVE_OUT_FREE", None)
        assert _REAL_CARVE_OUT_READER() is None

    def test_the_reading_is_reused_until_residency_changes(self, monkeypatch):
        from utils import gpu_memory_events

        first, calls = self._read(monkeypatch, 32 * self._GIB, 2.0 * self._GIB)
        assert _REAL_CARVE_OUT_READER() == first
        assert calls == {"carve_out": 1, "used": 1}
        gpu_memory_events.invalidate_gpu_memory("test")
        assert _REAL_CARVE_OUT_READER() == first
        assert calls == {"carve_out": 2, "used": 2}

    def test_a_fresh_read_skips_the_cached_reading(self, monkeypatch):
        from utils.hardware import gpu_query

        _first, calls = self._read(monkeypatch, 32 * self._GIB, 1.0 * self._GIB)
        monkeypatch.setattr(
            LlamaCppBackend, "_windows_apu_gpu_used_bytes", staticmethod(lambda: 20.0 * self._GIB)
        )
        with gpu_query.fresh_reads():
            assert _REAL_CARVE_OUT_READER() == 12 * 1024
        assert _REAL_CARVE_OUT_READER() == 12 * 1024

    def test_a_disabled_query_cache_skips_the_cached_reading(self, monkeypatch):
        self._read(monkeypatch, 32 * self._GIB, 1.0 * self._GIB)
        monkeypatch.setenv("UNSLOTH_GPU_QUERY_CACHE", "0")
        monkeypatch.setattr(
            LlamaCppBackend, "_windows_apu_gpu_used_bytes", staticmethod(lambda: 20.0 * self._GIB)
        )
        assert _REAL_CARVE_OUT_READER() == 12 * 1024

    def test_the_reading_expires(self, monkeypatch):
        import core.inference.llama_cpp as lc

        clock = [1000.0]
        monkeypatch.setattr(lc, "time", types.SimpleNamespace(monotonic = lambda: clock[0]))
        _first, calls = self._read(monkeypatch, 32 * self._GIB, 2.0 * self._GIB)
        clock[0] += lc._WINDOWS_APU_CARVE_OUT_TTL_S - 0.1
        _REAL_CARVE_OUT_READER()
        assert calls["used"] == 1
        clock[0] += 0.2
        _REAL_CARVE_OUT_READER()
        assert calls["used"] == 2


class TestRadeonWheelsWithoutAnArchName:
    """Radeon wheels may expose no arch attribute, so this path shares the training worker's classifier."""

    @staticmethod
    def _torch(**props):
        t = _fake_torch("6.2.0", ["unused"])
        t.cuda.get_device_properties = lambda i: types.SimpleNamespace(**props)
        return t

    @pytest.mark.parametrize(
        ("props", "expected"),
        [
            ({"gcnArchName": "gfx1151"}, True),
            ({"gcn_arch_name": "gfx1150"}, True),
            ({"name": "AMD Radeon 8060S Graphics"}, True),
            ({"name": "AMD Radeon 860M"}, True),
            ({"is_integrated": True, "name": "AMD Radeon Graphics"}, True),
            ({"gcnArchName": "gfx1100"}, False),
            ({"name": "AMD Radeon RX 7900 XTX"}, False),
        ],
    )
    def test_the_probe_uses_every_fallback(self, monkeypatch, props, expected):
        monkeypatch.setitem(sys.modules, "torch", self._torch(**props))
        assert LlamaCppBackend._amd_apu_wants_unified_memory([0]) is expected
        assert bool(LlamaCppBackend._rocm_unified_memory_gpu_ids()) is expected


class TestTheProbeTestsDoNotDependOnHostRam:
    """The shared path caps by available RAM, so the spoofed profile must pin availability."""

    def test_the_helper_pins_availability(self, monkeypatch):
        """_probe must survive a runner smaller than the spoofed free figure."""
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 14_000)
        )
        assert _probe(monkeypatch, "6.2.0", ["gfx1151"]) == [(0, _B200_FREE_MIB - 1024, 0)]

    def test_without_the_pin_the_cap_really_would_bite(self, monkeypatch):
        """Proves the pin is load-bearing rather than decorative."""
        rows = _probe(monkeypatch, "6.2.0", ["gfx1151"])
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 14_000)
        )
        capped = LlamaCppBackend._get_gpu_memory()
        assert rows == [(0, _B200_FREE_MIB - 1024, 0)]
        assert capped == [(0, 14_000 - 1024, 0)]


class TestTheOptOutHelper:
    """Decides when to make the var absent: ggml tests presence of the variable, not its value."""

    @pytest.mark.parametrize(
        "env,expected",
        [
            ({}, False),
            ({"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1"}, False),
            ({"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "2"}, False),  # any value is ON to ggml
            ({"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "true"}, False),
            ({"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "0"}, True),  # the reported trap
            ({"GGML_CUDA_ENABLE_UNIFIED_MEMORY": ""}, True),
            ({"GGML_CUDA_ENABLE_UNIFIED_MEMORY": " Off "}, True),
            ({"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "no"}, True),
            ({"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "false"}, True),
            ({"UNSLOTH_DISABLE_UNIFIED_MEMORY": "1"}, True),
            ({"UNSLOTH_DISABLE_UNIFIED_MEMORY": "0"}, False),
            ({"UNSLOTH_DISABLE_UNIFIED_MEMORY": "yes"}, False),
            (
                {
                    "UNSLOTH_DISABLE_UNIFIED_MEMORY": "1",
                    "GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1",
                },
                True,
            ),
        ],
    )
    def test_opt_out_decisions(self, env, expected):
        assert LlamaCppBackend._unified_memory_opted_out(env) is expected

    def test_none_reads_the_process_env(self, monkeypatch):
        """The default arg is the process env, so a shell export is honoured."""
        monkeypatch.delenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY", raising = False)
        monkeypatch.setenv("UNSLOTH_DISABLE_UNIFIED_MEMORY", "1")
        assert LlamaCppBackend._unified_memory_opted_out() is True

    def test_a_hostile_env_fails_open(self):
        """Fails open: a bad env must not block a load. False is pre-#8651."""

        class _Exploding(dict):
            def get(self, *_args, **_kwargs):
                raise RuntimeError("no")

        assert LlamaCppBackend._unified_memory_opted_out(_Exploding()) is False


def _fake_torch_sized(specs, *, hip = "6.2.0"):
    """Build fake ROCm devices from ``(arch, total_bytes)`` specs."""
    t = types.ModuleType("torch")
    t.version = types.SimpleNamespace(hip = hip)
    t.cuda = types.SimpleNamespace(
        is_available = lambda: True,
        device_count = lambda: len(specs),
        get_device_properties = lambda i: types.SimpleNamespace(
            gcnArchName = specs[i][0], total_memory = specs[i][1]
        ),
    )
    return t


_GIB = 1024**3


class TestTheUnifiedMemorySwapIsOnlyTakenWhenItPays:
    """Managed allocation only when host RAM is the larger pool; the pools alone decide."""

    def _host(self, monkeypatch, specs, ram_mib):
        monkeypatch.setitem(sys.modules, "torch", _fake_torch_sized(specs))
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: ram_mib)
        )

    def test_a_small_carve_out_still_gets_it(self, monkeypatch):
        self._host(monkeypatch, [("gfx1151", 16 * _GIB)], 117_000)
        assert LlamaCppBackend._unified_memory_would_help(need_bytes = 100 * _GIB) is True

    def test_a_carve_out_larger_than_host_ram_does_not(self, monkeypatch):
        self._host(monkeypatch, [("gfx1151", 64 * _GIB)], 58_880)
        assert LlamaCppBackend._unified_memory_would_help(need_bytes = 100 * _GIB) is False

    def test_an_exact_tie_does_not(self, monkeypatch):
        self._host(monkeypatch, [("gfx1151", 32 * _GIB)], 32 * 1024)
        assert LlamaCppBackend._unified_memory_would_help(need_bytes = 100 * _GIB) is False

    def test_a_discrete_card_is_never_offered_it(self, monkeypatch):
        self._host(monkeypatch, [("gfx1100", 16 * _GIB)], 117_000)
        assert LlamaCppBackend._unified_memory_would_help(need_bytes = 100 * _GIB) is False

    def test_unreadable_host_ram_fails_closed(self, monkeypatch):
        self._host(monkeypatch, [("gfx1151", 16 * _GIB)], None)
        assert LlamaCppBackend._unified_memory_would_help(need_bytes = 100 * _GIB) is False

    def test_an_unreported_pool_size_fails_closed(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch", _fake_torch("6.2.0", ["gfx1151"]))
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 117_000)
        )
        assert LlamaCppBackend._rocm_selected_pool_mib() is None
        assert LlamaCppBackend._unified_memory_would_help(need_bytes = 100 * _GIB) is False

    def test_a_missing_torch_fails_closed(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch", None)
        assert LlamaCppBackend._rocm_selected_pool_mib() is None
        assert LlamaCppBackend._unified_memory_would_help(need_bytes = 100 * _GIB) is False

    def test_two_apus_are_weighed_together(self, monkeypatch):
        self._host(monkeypatch, [("gfx1151", 8 * _GIB), ("gfx1150", 24 * _GIB)], 40_000)
        assert LlamaCppBackend._rocm_selected_pool_mib() == 32 * 1024
        assert LlamaCppBackend._unified_memory_would_help(need_bytes = 100 * _GIB) is True
        self._host(monkeypatch, [("gfx1151", 8 * _GIB), ("gfx1150", 24 * _GIB)], 30_000)
        assert LlamaCppBackend._unified_memory_would_help(need_bytes = 100 * _GIB) is False

    def test_the_answer_is_scoped_to_the_selected_gpu(self, monkeypatch):
        self._host(monkeypatch, [("gfx1151", 8 * _GIB), ("gfx1150", 64 * _GIB)], 40_000)
        assert LlamaCppBackend._unified_memory_would_help([0], need_bytes = 100 * _GIB) is True
        assert LlamaCppBackend._unified_memory_would_help([1], need_bytes = 100 * _GIB) is False

    def test_a_discrete_card_in_the_selection_fails_closed(self, monkeypatch):
        self._host(monkeypatch, [("gfx1151", 8 * _GIB), ("gfx1100", 64 * _GIB)], 40_000)
        assert LlamaCppBackend._rocm_selected_pool_mib() is None
        assert LlamaCppBackend._unified_memory_would_help(need_bytes = 100 * _GIB) is False

    def test_the_same_mixed_host_pinned_to_the_apu_still_gains(self, monkeypatch):
        self._host(monkeypatch, [("gfx1151", 8 * _GIB), ("gfx1100", 64 * _GIB)], 40_000)
        assert LlamaCppBackend._rocm_selected_pool_mib([0]) == 8 * 1024
        assert LlamaCppBackend._unified_memory_would_help([0], need_bytes = 100 * _GIB) is True

    def test_an_id_this_host_does_not_enumerate_fails_closed(self, monkeypatch):
        self._host(monkeypatch, [("gfx1151", 8 * _GIB)], 117_000)
        assert LlamaCppBackend._rocm_selected_pool_mib([0, 3]) is None
        assert LlamaCppBackend._unified_memory_would_help([0, 3], need_bytes = 100 * _GIB) is False

    def test_an_empty_selection_fails_closed(self, monkeypatch):
        self._host(monkeypatch, [("gfx1151", 8 * _GIB)], 117_000)
        assert LlamaCppBackend._rocm_selected_pool_mib([]) is None
        assert LlamaCppBackend._unified_memory_would_help([], need_bytes = 100 * _GIB) is False


class TestManagedMemoryIsTakenOnlyWhenTheWeightsOutgrowTheCarveOut:
    """The second condition: managed pages fault in k_set_rows on Linux ROCm gfx1151
    (HF Qwen3.8-Flash-Next-GGUF discussion 30, #10330), so a fitting load never takes them."""

    def _strix_halo(
        self,
        monkeypatch,
        carve_out = 64 * _GIB,
        ram_mib = 117_000,
    ):
        monkeypatch.setitem(sys.modules, "torch", _fake_torch_sized([("gfx1151", carve_out)]))
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: ram_mib)
        )

    def test_weights_that_fit_the_carve_out_do_not_get_it(self, monkeypatch):
        self._strix_halo(monkeypatch)
        assert LlamaCppBackend._unified_memory_would_help(need_bytes = 45 * _GIB) is False

    def test_weights_that_outgrow_it_do(self, monkeypatch):
        self._strix_halo(monkeypatch)
        assert LlamaCppBackend._unified_memory_would_help(need_bytes = 100 * _GIB) is True

    def test_weights_exactly_the_carve_out_do_not(self, monkeypatch):
        self._strix_halo(monkeypatch)
        assert LlamaCppBackend._unified_memory_would_help(need_bytes = 64 * _GIB) is False

    def test_one_byte_over_does(self, monkeypatch):
        """Bytes against bytes: flooring the need to MiB hid a sub-MiB overrun."""
        self._strix_halo(monkeypatch)
        assert LlamaCppBackend._unified_memory_would_help(need_bytes = 64 * _GIB + 1) is True

    def test_unpriced_weights_fail_closed(self, monkeypatch):
        self._strix_halo(monkeypatch)
        assert LlamaCppBackend._unified_memory_would_help() is False
        assert LlamaCppBackend._unified_memory_would_help(need_bytes = None) is False

    def test_the_pool_comparison_still_comes_first(self, monkeypatch):
        self._strix_halo(monkeypatch, carve_out = 96 * _GIB, ram_mib = 30_000)
        assert LlamaCppBackend._unified_memory_would_help(need_bytes = 120 * _GIB) is False


class TestTheEnableSwitch:
    """UNSLOTH_ENABLE_UNIFIED_MEMORY=1 takes managed allocation even when weights fit."""

    @pytest.mark.parametrize(
        "env, expected",
        [
            ({"UNSLOTH_ENABLE_UNIFIED_MEMORY": "1"}, True),
            ({"UNSLOTH_ENABLE_UNIFIED_MEMORY": " 1 "}, True),
            ({"UNSLOTH_ENABLE_UNIFIED_MEMORY": "0"}, False),
            ({"UNSLOTH_ENABLE_UNIFIED_MEMORY": "yes"}, False),
            ({}, False),
        ],
    )
    def test_opt_in_decisions(self, env, expected):
        assert LlamaCppBackend._unified_memory_opted_in(env) is expected

    def test_none_reads_the_process_env(self, monkeypatch):
        monkeypatch.delenv("UNSLOTH_ENABLE_UNIFIED_MEMORY", raising = False)
        assert LlamaCppBackend._unified_memory_opted_in() is False
        monkeypatch.setenv("UNSLOTH_ENABLE_UNIFIED_MEMORY", "1")
        assert LlamaCppBackend._unified_memory_opted_in() is True

    def test_a_hostile_env_fails_closed(self):
        class _Exploding:
            def get(self, *_a, **_k):
                raise RuntimeError("no")

        assert LlamaCppBackend._unified_memory_opted_in(_Exploding()) is False

    def _strix_halo(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch", _fake_torch_sized([("gfx1151", 64 * _GIB)]))
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 117_000)
        )

    def test_the_switch_takes_it_for_weights_that_fit(self, monkeypatch):
        self._strix_halo(monkeypatch)
        assert LlamaCppBackend._unified_memory_for_launch([0], 45 * _GIB) is False
        assert LlamaCppBackend._unified_memory_for_launch([0], 45 * _GIB, opted_in = True) is True

    def test_the_switch_never_reaches_a_discrete_card(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch", _fake_torch_sized([("gfx1100", 16 * _GIB)]))
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 117_000)
        )
        assert LlamaCppBackend._unified_memory_for_launch([0], 45 * _GIB, opted_in = True) is False

    def test_the_switch_refuses_a_mixed_selection(self, monkeypatch):
        monkeypatch.setitem(
            sys.modules,
            "torch",
            _fake_torch_sized([("gfx1151", 64 * _GIB), ("gfx1100", 16 * _GIB)]),
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 117_000)
        )
        assert LlamaCppBackend._unified_memory_for_launch([0, 1], 45 * _GIB, opted_in = True) is False
        assert LlamaCppBackend._unified_memory_for_launch(None, 45 * _GIB, opted_in = True) is False
        assert LlamaCppBackend._unified_memory_for_launch([0], 45 * _GIB, opted_in = True) is True

    def test_without_the_switch_the_priced_gate_decides(self, monkeypatch):
        self._strix_halo(monkeypatch)
        monkeypatch.setattr(sys, "platform", "win32")
        assert LlamaCppBackend._unified_memory_for_launch([0], 100 * _GIB) is True
        assert LlamaCppBackend._unified_memory_for_launch([0], None) is False


class TestLinuxApusDoNotTakeManagedMemoryByDefault:
    def _apu(
        self,
        monkeypatch,
        *,
        arch = "gfx1151",
        carve_out = 512 * 1024**2,
        ram_mib = 120_000,
    ):
        monkeypatch.setitem(sys.modules, "torch", _fake_torch_sized([(arch, carve_out)]))
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: ram_mib)
        )
        monkeypatch.setattr(sys, "platform", "linux")

    @pytest.mark.parametrize("carve_out_gib", [0.5, 2, 4, 32])
    def test_weights_over_a_small_carve_out_do_not_get_it(self, monkeypatch, carve_out_gib):
        self._apu(monkeypatch, carve_out = int(carve_out_gib * _GIB))
        # The pricing alone would still take it: only the Linux default declines.
        assert LlamaCppBackend._unified_memory_would_help([0], need_bytes = 36 * _GIB) is True
        assert LlamaCppBackend._unified_memory_for_launch([0], 36 * _GIB) is False

    @pytest.mark.parametrize("arch", ["gfx1150", "gfx1152"])
    def test_other_linux_apus_decline_too(self, monkeypatch, arch):
        self._apu(monkeypatch, arch = arch)
        assert LlamaCppBackend._unified_memory_for_launch([0], 20 * _GIB) is False

    def test_the_opt_in_still_takes_it(self, monkeypatch):
        self._apu(monkeypatch)
        assert LlamaCppBackend._unified_memory_for_launch([0], 36 * _GIB, opted_in = True) is True
        assert LlamaCppBackend._unified_memory_for_launch([0], 1 * _GIB, opted_in = True) is True

    def test_the_opt_in_still_never_reaches_a_discrete_card(self, monkeypatch):
        self._apu(monkeypatch, arch = "gfx1100", carve_out = 16 * _GIB)
        assert LlamaCppBackend._unified_memory_for_launch([0], 36 * _GIB, opted_in = True) is False

    def test_windows_is_unchanged(self, monkeypatch):
        self._apu(monkeypatch)
        monkeypatch.setattr(sys, "platform", "win32")
        assert LlamaCppBackend._unified_memory_for_launch([0], 36 * _GIB) is True


class TestTheDirectIoGateNeedsEveryDeviceRead:
    """Every device must be read before DirectIO is chosen, or an unreadable APU reads as discrete."""

    @staticmethod
    def _torch(archs, *, raises_on = None):
        t = _fake_torch("6.2.0", list(archs))

        def props(i):
            if raises_on is not None and i == raises_on:
                raise RuntimeError("HIP error: invalid device ordinal")
            return types.SimpleNamespace(gcnArchName = archs[i])

        t.cuda.get_device_properties = props
        return t

    def test_every_device_readable_answers(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch", self._torch(["gfx1100", "gfx1201"]))
        assert LlamaCppBackend._rocm_classification_answered() is True

    def test_one_unreadable_device_declines(self, monkeypatch):
        """A discrete card beside an unreadable device empties the set and looks like two discrete
        cards, yet the unreadable one may be the APU."""
        monkeypatch.setitem(sys.modules, "torch", self._torch(["gfx1100", "gfx1151"], raises_on = 1))
        assert LlamaCppBackend._rocm_unified_memory_gpu_ids() == set()
        assert LlamaCppBackend._rocm_classification_answered() is False

    def test_the_only_device_being_unreadable_declines(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch", self._torch(["gfx1151"], raises_on = 0))
        assert LlamaCppBackend._rocm_classification_answered() is False

    def test_no_devices_declines(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch", self._torch([]))
        assert LlamaCppBackend._rocm_classification_answered() is False

    def test_non_rocm_torch_declines(self, monkeypatch):
        """No Windows ROCm wheel exists, so the DirectIO decision declines here."""
        monkeypatch.setitem(sys.modules, "torch", _fake_torch(None, ["sm_90"]))
        assert LlamaCppBackend._rocm_classification_answered() is False
