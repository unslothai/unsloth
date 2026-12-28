# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[3]

_STACK_PATH = PACKAGE_ROOT / "studio" / "install_python_stack.py"
_STACK_SPEC = importlib.util.spec_from_file_location(
    "studio_install_python_stack_9396", _STACK_PATH
)
assert _STACK_SPEC is not None and _STACK_SPEC.loader is not None
stack_mod = importlib.util.module_from_spec(_STACK_SPEC)
sys.modules[_STACK_SPEC.name] = stack_mod
_STACK_SPEC.loader.exec_module(stack_mod)

_CPU_TORCH = stack_mod._TORCH_PROBE_MARKER + "2.10.0+cpu||\n"
_ROCM_GENERIC_TORCH = stack_mod._TORCH_PROBE_MARKER + "2.10.0+rocm7.1|7.1|\n"
_ROCM_ARCH_TORCH = stack_mod._TORCH_PROBE_MARKER + "2.11.0+rocm7.13.0|7.13|\n"
_ROCM_GENERIC_TORCH_63 = stack_mod._TORCH_PROBE_MARKER + "2.9.1+rocm6.3|6.3|\n"
_ROCM_GENERIC_TORCH_72 = stack_mod._TORCH_PROBE_MARKER + "2.11.0+rocm7.2|7.2|\n"

_GENERIC = "download.pytorch.org/whl/rocm"
_AMD = "repo.amd.com/rocm/whl"
_RX9000 = "https://repo.amd.com/rocm/whl-multi-arch/"  # gfx1200 / gfx1201 on Linux


@pytest.fixture(autouse = True)
def _reset_torch_runtime_probe(monkeypatch):
    # A bitsandbytes at the floor is kept, so the runner's own must not count.
    monkeypatch.setattr(stack_mod, "_installed_bnb_provenance", lambda: None)
    stack_mod._invalidate_torch_runtime_probe()
    yield
    stack_mod._invalidate_torch_runtime_probe()


def _run_install(
    *,
    gfx_devices = ("gfx1103",),
    inferred = None,
    rocm_version = (7, 1),
    env = None,
    kfd = (),
    torch_probe = None,
    installed_family = None,
    rocm_gpu_visible = True,
    torch_owns_rocm = True,
    probe_source = "kfd",
    unmasked_gfx_devices = None,
):
    stack_mod._invalidate_torch_runtime_probe()
    probe = MagicMock()
    probe.returncode = 0
    probe.stdout = torch_probe or _CPU_TORCH

    probes = []

    def _fake_detect(
        dedup = True,
        ignore_hsa_override = False,
        ignore_visible_masks = False,
    ):
        probes.append(dedup)
        # rocminfo is mask-filtered, so only an unmasked re-probe sees the whole machine.
        codes = list(
            unmasked_gfx_devices
            if (ignore_visible_masks and unmasked_gfx_devices is not None)
            else gfx_devices
        )
        # Record the probe source, or ROCr/HIP-order decisions depend on test order.
        stack_mod._LAST_AMD_GFX_PROBE = probe_source if codes else None
        return list(dict.fromkeys(codes)) if dedup else codes

    _env = dict(env or {})
    if _env.get("UNSLOTH_ROCM_GFX_ARCH"):
        inferred = _env["UNSLOTH_ROCM_GFX_ARCH"]

    with (
        patch.object(stack_mod, "IS_WINDOWS", False),
        # Pin Linux x86_64: on macOS or aarch64 the repair is a no-op.
        patch.object(stack_mod, "IS_MACOS", False),
        patch("platform.machine", return_value = "x86_64"),
        patch.object(stack_mod, "pip_install_try", return_value = True) as pip_try,
        patch.object(stack_mod, "pip_install") as pip,
        patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = False),
        patch.object(stack_mod, "_has_rocm_gpu", return_value = rocm_gpu_visible),
        patch.object(stack_mod, "_infer_linux_amd_gfx_arch", return_value = inferred),
        patch.object(stack_mod, "_detect_amd_gfx_codes", side_effect = _fake_detect),
        patch.object(stack_mod, "_detect_rocm_version", return_value = rocm_version),
        patch.object(stack_mod, "_kfd_gfx_targets", return_value = list(kfd), create = True),
        patch.object(stack_mod, "_installed_rocm_wheel_family", return_value = installed_family),
        patch.object(stack_mod, "_torch_requires_rocm_sdk", return_value = torch_owns_rocm),
        patch.dict(os.environ, _env, clear = False),
    ):
        for _stale in (
            "UNSLOTH_ROCM_GFX_ARCH",
            "UNSLOTH_AMD_ROCM_MIRROR",
            "UNSLOTH_TORCH_INDEX_URL",
            "UNSLOTH_TORCH_INDEX_FAMILY",
            "HSA_OVERRIDE_GFX_VERSION",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
        ):
            if _stale not in _env:
                os.environ.pop(_stale, None)
        _out = io.StringIO()
        with patch("os.path.isdir", return_value = True):
            with patch("subprocess.run", return_value = probe):
                with contextlib.redirect_stdout(_out):
                    stack_mod._ensure_rocm_torch()
        _run_install.hsa_override_after = os.environ.get("HSA_OVERRIDE_GFX_VERSION")
    _run_install.probes = probes
    _run_install.printed = _out.getvalue()
    return str(pip.call_args_list) + str(pip_try.call_args_list)


@pytest.mark.parametrize(
    "gfx, leaf",
    [
        ("gfx1103", "gfx110X-all"),
        ("gfx1032", "gfx103X-all"),
        ("gfx1034", "gfx103X-all"),
    ],
)
def test_an_arch_with_no_generic_kernels_routes_to_the_amd_index(gfx, leaf):
    calls = _run_install(gfx_devices = (gfx,))
    assert f"{_AMD}/{leaf}/" in calls, calls
    assert _GENERIC not in calls, calls
    assert f"AMD per-gfx index, {leaf.lower()}" in calls, calls


def test_no_nameable_arch_is_left_without_kernels():
    nameable = {arch for _pat, arch in stack_mod._WIN_GPU_NAME_ARCH_TABLE}
    stranded = {
        arch
        for arch in nameable
        if arch not in stack_mod._GENERIC_ROCM_WHEEL_GFX
        and not stack_mod._generic_rocm_wheel_lacks_kernels(arch)
        # RDNA 1 routes on Windows only (#11755), by design.
        and arch not in stack_mod._WINDOWS_MULTIARCH_GFX
    }
    assert stranded == set(), stranded


def test_the_rule_covers_the_rdna2_arches_the_name_table_never_spells():
    for arch in ("gfx1031", "gfx1033", "gfx1035", "gfx1036"):
        assert stack_mod._generic_rocm_wheel_lacks_kernels(arch), arch
        assert stack_mod._GFX_TO_AMD_INDEX_ARCH[arch] == "gfx103X-all"


def test_the_leaf_comes_from_the_map_windows_already_routes_by():
    assert stack_mod._GFX_TO_AMD_INDEX_ARCH["gfx1103"] == "gfx110X-all"
    assert stack_mod._GFX_TO_AMD_INDEX_ARCH["gfx1032"] == "gfx103X-all"


@pytest.mark.parametrize("arch", ["gfx1030", "gfx1100", "gfx1151", "gfx942", "gfx1201"])
def test_an_arch_the_generic_wheel_carries_is_never_rerouted(arch):
    assert not stack_mod._generic_rocm_wheel_lacks_kernels(arch)


def test_an_arch_with_no_amd_leaf_keeps_todays_behaviour():
    assert not stack_mod._generic_rocm_wheel_lacks_kernels("gfx803")
    assert not stack_mod._generic_rocm_wheel_lacks_kernels("gfx1010")
    assert not stack_mod._generic_rocm_wheel_lacks_kernels(None)


def test_the_reroute_is_not_gated_on_the_rocm_version_floor():
    calls = _run_install(gfx_devices = ("gfx1103",), rocm_version = (7, 13))
    assert f"{_AMD}/gfx110X-all/" in calls, calls


def test_the_companion_pins_carry_the_211_floor_on_a_grouped_mm_leaf():
    """2.10 faults in _grouped_mm (unslothai/unsloth issue 11814)."""
    calls = _run_install(gfx_devices = ("gfx1103",))
    for spec in stack_mod._ROCM_TORCH_PKG_SPECS["rocm7.2"]:
        assert spec in calls, (spec, calls)
    assert "torch>=2.11.0" in calls, calls
    assert all("<" in spec for spec in stack_mod._ROCM_TORCH_PKG_SPECS["rocm7.2"])
    assert all("<" in spec for spec in stack_mod._ROCM_ARCH_INDEX_TORCH_PKG_SPEC)


def test_the_hardware_is_probed_once_for_both_reroutes():
    _run_install(gfx_devices = ("gfx1103",))
    per_device = [dedup for dedup in _run_install.probes if dedup is False]
    assert len(per_device) == 1, _run_install.probes


def test_the_mirror_override_is_honoured():
    calls = _run_install(
        gfx_devices = ("gfx1103",), env = {"UNSLOTH_AMD_ROCM_MIRROR": "https://mirror.test/whl"}
    )
    assert "https://mirror.test/whl/gfx110X-all/" in calls, calls


# RDNA 4 is left out: it is rerouted below 7.13.
@pytest.mark.parametrize("gfx", ["gfx1100", "gfx1102", "gfx1030", "gfx1101"])
def test_a_supported_arch_keeps_the_generic_index(gfx):
    calls = _run_install(gfx_devices = (gfx,))
    assert _GENERIC in calls, calls
    assert _AMD not in calls, calls


def test_strix_still_takes_its_own_reroute():
    calls = _run_install(gfx_devices = ("gfx1151",), inferred = "gfx1151")
    assert f"{_AMD}/gfx1151/" in calls, calls
    assert "torch>=2.11.0,<2.12.0" in calls, calls


def test_an_explicit_index_pin_wins():
    calls = _run_install(
        gfx_devices = ("gfx1103",),
        env = {"UNSLOTH_TORCH_INDEX_URL": "https://download.pytorch.org/whl/rocm6.4"},
    )
    assert _AMD not in calls, calls


def test_the_gfx906_arch_override_wins():
    calls = _run_install(gfx_devices = ("gfx1103", "gfx906"), env = {"UNSLOTH_ROCM_GFX_ARCH": "gfx906"})
    assert _AMD not in calls, calls


def test_a_mixed_host_whose_runtime_target_is_supported_keeps_the_generic_index():
    calls = _run_install(gfx_devices = ("gfx1100", "gfx1103"), env = {"HIP_VISIBLE_DEVICES": "0"})
    assert _GENERIC in calls, calls
    assert _AMD not in calls, calls


# amd-smi 26.2.2 shows gfx tokens only in `static --asic`, not in `list`.
_AMD_SMI_LIST = "GPU: 0\n    BDF: 0000:03:00.0\n    KFD_ID: 40251\n    NODE_ID: 1\n"


def _amd_smi_asic(arches):
    return "".join(
        f"GPU: {i}\n"
        f"    ASIC:\n"
        f"        MARKET_NAME: AMD Radeon Graphics\n"
        f"        DEVICE_ID: 0x1586\n"
        f"        TARGET_GRAPHICS_VERSION: {arch}\n"
        for i, arch in enumerate(arches)
    )


def _amd_smi_only_host(arches):
    def _which(name):
        return None if name == "rocminfo" else f"/usr/bin/{name}"

    def _run(cmd, **kwargs):
        out = MagicMock()
        out.returncode = 0
        out.stdout = (
            _AMD_SMI_LIST if list(cmd[:2]) == ["amd-smi", "list"] else _amd_smi_asic(arches)
        )
        return out

    return (
        patch("shutil.which", side_effect = _which),
        patch.object(stack_mod, "_amd_smi_allowed", return_value = True),
        patch("subprocess.run", side_effect = _run),
    )


def _detect_over_amd_smi(arches, dedup = False):
    _which_p, _allowed_p, _run_p = _amd_smi_only_host(arches)
    with _which_p, _allowed_p, _run_p:
        return stack_mod._detect_amd_gfx_codes(dedup = dedup)


def test_amd_smi_keeps_one_entry_per_device():
    assert _detect_over_amd_smi(("gfx1200", "gfx1200", "gfx1032")) == [
        "gfx1200",
        "gfx1200",
        "gfx1032",
    ]


def test_amd_smi_still_reports_arches_when_asked_to_dedup():
    assert _detect_over_amd_smi(("gfx1200", "gfx1200", "gfx1032"), dedup = True) == [
        "gfx1200",
        "gfx1032",
    ]


def test_a_repeated_arch_on_an_amd_smi_host_does_not_shift_the_mask():
    probe = MagicMock()
    probe.returncode = 0
    probe.stdout = _CPU_TORCH
    _which_p, _allowed_p, _run_p = _amd_smi_only_host(("gfx1200", "gfx1200", "gfx1032"))

    def _run(cmd, **kwargs):
        if str(cmd[0]) == sys.executable:
            return probe
        out = MagicMock()
        out.returncode = 0
        out.stdout = (
            _AMD_SMI_LIST
            if list(cmd[:2]) == ["amd-smi", "list"]
            else _amd_smi_asic(("gfx1200", "gfx1200", "gfx1032"))
        )
        return out

    with (
        patch.object(stack_mod, "IS_WINDOWS", False),
        patch.object(stack_mod, "IS_MACOS", False),
        patch("platform.machine", return_value = "x86_64"),
        patch.object(stack_mod, "pip_install_try", return_value = True) as pip_try,
        patch.object(stack_mod, "pip_install") as pip,
        patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = False),
        patch.object(stack_mod, "_has_rocm_gpu", return_value = True),
        patch.object(stack_mod, "_infer_linux_amd_gfx_arch", return_value = None),
        patch.object(stack_mod, "_detect_rocm_version", return_value = (7, 1)),
        patch.object(stack_mod, "_kfd_gfx_targets", return_value = []),
        patch.object(stack_mod, "_installed_rocm_wheel_family", return_value = None),
        patch.dict(os.environ, {"HIP_VISIBLE_DEVICES": "1"}, clear = False),
        _which_p,
        _allowed_p,
    ):
        with patch("os.path.isdir", return_value = True):
            with patch("subprocess.run", side_effect = _run):
                stack_mod._ensure_rocm_torch()
    calls = str(pip.call_args_list) + str(pip_try.call_args_list)
    assert _GENERIC in calls, calls
    assert _AMD not in calls, calls


def test_kfd_topology_answers_when_neither_userland_probe_is_installed():
    calls = _run_install(gfx_devices = (), kfd = ("gfx1103",))
    assert f"{_AMD}/gfx110X-all/" in calls, calls
    assert _GENERIC not in calls, calls


@pytest.mark.parametrize(
    "mask", ["HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"]
)
@pytest.mark.parametrize("value", ["", "-1"])
@pytest.mark.parametrize("probe", [(), ("gfx1103",)])
def test_a_mask_that_selects_no_gpu_takes_no_reroute(mask, value, probe):
    """No probe honours an empty or -1 device mask, so a probe hit proves nothing."""
    calls = _run_install(gfx_devices = probe, kfd = ("gfx1103",), env = {mask: value})
    assert f"{_AMD}/gfx110X-all/" not in calls, calls
    assert _GENERIC in calls, calls


def test_a_mask_naming_a_device_still_reroutes():
    calls = _run_install(gfx_devices = (), kfd = ("gfx1103",), env = {"HIP_VISIBLE_DEVICES": "0"})
    assert f"{_AMD}/gfx110X-all/" in calls, calls
    calls = _run_install(gfx_devices = ("gfx1103",), env = {"HIP_VISIBLE_DEVICES": "0"})
    assert f"{_AMD}/gfx110X-all/" in calls, calls


def test_a_live_probe_outranks_kfd_topology():
    """Only the userland probe is renumbered by a visible-device mask, so it leads."""
    calls = _run_install(gfx_devices = ("gfx1100",), kfd = ("gfx1103",))
    assert _GENERIC in calls, calls
    assert _AMD not in calls, calls


def test_the_named_arch_repairs_a_host_no_probe_can_see():
    calls = _run_install(
        gfx_devices = (),
        kfd = (),
        env = {"UNSLOTH_ROCM_GFX_ARCH": "gfx1103"},
        torch_probe = _ROCM_GENERIC_TORCH,
    )
    assert f"{_AMD}/gfx110X-all/" in calls, calls


def test_a_probed_arch_still_wins_over_the_inferred_one():
    calls = _run_install(
        gfx_devices = ("gfx1100",),
        inferred = "gfx1103",
        torch_probe = _ROCM_GENERIC_TORCH,
    )
    assert _AMD not in calls, calls


def test_an_explicit_arch_outranks_the_probe():
    calls = _run_install(
        gfx_devices = ("gfx1200",),
        env = {"UNSLOTH_ROCM_GFX_ARCH": "gfx1103"},
        torch_probe = _ROCM_GENERIC_TORCH,
    )
    assert f"{_AMD}/gfx110X-all/" in calls, calls
    assert _AMD not in _run_install(
        gfx_devices = ("gfx1200",),
        env = {"UNSLOTH_ROCM_GFX_ARCH": "gfx1103", "HIP_VISIBLE_DEVICES": ""},
        torch_probe = _ROCM_GENERIC_TORCH,
    )


def test_the_inferred_arch_install_is_not_repeated_by_the_reroute():
    calls = _run_install(
        gfx_devices = (),
        inferred = "gfx1151",
        rocm_gpu_visible = False,
    )
    assert calls.count("--index-url") == 1, calls
    assert f"{_AMD}/gfx1151/" in calls, calls


def test_torch_already_on_the_right_per_arch_wheels_is_not_reinstalled():
    calls = _run_install(
        gfx_devices = ("gfx1103",),
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx110x-all",
    )
    assert _AMD not in calls, calls
    assert _GENERIC not in calls, calls
    # Skipping torch must still set rocm_torch_ready, or AMD bitsandbytes repair stops.
    assert "bitsandbytes" in calls, calls


@pytest.mark.parametrize("family", [None, "gfx103x-all"])
def test_an_unknown_or_foreign_family_still_reinstalls(family):
    calls = _run_install(
        gfx_devices = ("gfx1103",),
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = family,
    )
    assert f"{_AMD}/gfx110X-all/" in calls, calls


def test_a_stale_runtime_beside_a_non_rocm_torch_does_not_veto_the_repair():
    calls = _run_install(gfx_devices = ("gfx1103",), installed_family = "gfx110x-all")
    assert f"{_AMD}/gfx110X-all/" in calls, calls


def test_a_leaf_that_needs_torch_211_keeps_its_floor():
    calls = _run_install(gfx_devices = ("gfx1152",), inferred = "gfx1152", rocm_version = None)
    assert f"{_AMD}/gfx1152/" in calls, calls
    assert "torch>=2.11.0,<2.12.0" in calls, calls
    assert "torch>=2.4,<2.12.0" not in calls, calls


def test_a_kfd_only_spoofed_host_clears_the_override_before_installing():
    calls = _run_install(
        gfx_devices = (),
        kfd = ("gfx1151",),
        inferred = "gfx1151",
        env = {"HSA_OVERRIDE_GFX_VERSION": "11.0.0"},
    )
    assert f"{_AMD}/gfx1151/" in calls, calls
    assert _run_install.hsa_override_after is None, _run_install.hsa_override_after


def test_an_override_naming_the_real_arch_is_left_alone_on_the_kfd_path():
    _run_install(
        gfx_devices = (),
        kfd = ("gfx1151",),
        inferred = "gfx1151",
        env = {"HSA_OVERRIDE_GFX_VERSION": "11.5.1"},
    )
    assert _run_install.hsa_override_after == "11.5.1"


def test_a_mixed_kernel_reading_never_clears_the_override():
    _run_install(
        gfx_devices = (),
        kfd = ("gfx1151", "gfx1100"),
        inferred = "gfx1151",
        env = {"HSA_OVERRIDE_GFX_VERSION": "11.0.0"},
    )
    assert _run_install.hsa_override_after == "11.0.0"


_SECRET_MIRROR = "https://user:s3cr3t-token@mirror.example/whl"


def test_the_missing_kernel_banner_redacts_mirror_credentials():
    calls = _run_install(gfx_devices = ("gfx1103",), env = {"UNSLOTH_AMD_ROCM_MIRROR": _SECRET_MIRROR})
    assert "mirror.example/whl/gfx110X-all/" in calls, calls
    assert "s3cr3t-token" not in _run_install.printed, _run_install.printed


def test_the_strix_banner_redacts_mirror_credentials():
    _run_install(
        gfx_devices = ("gfx1151",),
        inferred = "gfx1151",
        env = {"UNSLOTH_AMD_ROCM_MIRROR": _SECRET_MIRROR},
    )
    assert "s3cr3t-token" not in _run_install.printed, _run_install.printed


@pytest.mark.parametrize("apu", ["gfx1103", "gfx1036", "gfx1035", "gfx1033"])
def test_a_leading_integrated_gpu_does_not_pick_the_family(apu):
    calls = _run_install(gfx_devices = (apu, "gfx1100"))
    assert _GENERIC in calls, calls
    assert _AMD not in calls, calls


def test_the_discrete_card_still_decides_when_it_needs_the_amd_index():
    calls = _run_install(gfx_devices = ("gfx1103", "gfx1032"))
    assert f"{_AMD}/gfx103X-all/" in calls, calls


def test_a_visible_device_mask_still_wins_over_the_preference():
    calls = _run_install(gfx_devices = ("gfx1103", "gfx1200"), env = {"HIP_VISIBLE_DEVICES": "0"})
    assert f"{_AMD}/gfx110X-all/" in calls, calls


def test_a_lone_integrated_gpu_is_never_deposed():
    calls = _run_install(gfx_devices = ("gfx1103",))
    assert f"{_AMD}/gfx110X-all/" in calls, calls


def test_an_all_integrated_host_is_never_deposed():
    calls = _run_install(gfx_devices = ("gfx1103", "gfx1036"))
    assert f"{_AMD}/gfx110X-all/" in calls, calls


def test_the_leaf_lands_on_the_path_not_inside_a_mirror_token():
    assert (
        stack_mod._index_url_join("https://m.example/whl?token=x", "gfx110X-all")
        == "https://m.example/whl/gfx110X-all/?token=x"
    )
    assert (
        stack_mod._index_url_join("https://m.example/whl#frag", "gfx110X-all")
        == "https://m.example/whl/gfx110X-all/#frag"
    )
    assert (
        stack_mod._index_url_join("https://m.example/whl?a=1#f", "gfx1152")
        == "https://m.example/whl/gfx1152/?a=1#f"
    )


def test_the_split_lands_on_whichever_delimiter_comes_first():
    assert (
        stack_mod._index_url_join("https://m.example/whl#sha256=abc?download=1", "gfx110X-all")
        == "https://m.example/whl/gfx110X-all/#sha256=abc?download=1"
    )


def test_a_plain_mirror_is_joined_exactly_as_before():
    for base in ("https://repo.amd.com/rocm/whl", "https://repo.amd.com/rocm/whl/"):
        assert (
            stack_mod._index_url_join(base, "gfx103X-all")
            == "https://repo.amd.com/rocm/whl/gfx103X-all/"
        )


def test_a_query_mirror_reaches_the_arch_index_end_to_end():
    calls = _run_install(
        gfx_devices = ("gfx1103",),
        env = {"UNSLOTH_AMD_ROCM_MIRROR": "https://m.example/whl?token=x"},
    )
    assert "https://m.example/whl/gfx110X-all/?token=x" in calls, calls


def test_every_strix_arch_has_a_leaf_in_the_shared_map():
    for arch in ("gfx1150", "gfx1151", "gfx1152"):
        assert stack_mod._GFX_TO_AMD_INDEX_ARCH.get(arch) == arch, arch


def test_a_generic_torch_beside_a_stale_rocm_meta_package_is_still_repaired():
    calls = _run_install(
        gfx_devices = ("gfx1103",),
        torch_probe = _ROCM_GENERIC_TORCH,
        installed_family = "gfx110x-all",
        torch_owns_rocm = False,
    )
    assert f"{_AMD}/gfx110X-all/" in calls, calls


_AMD_TORCH_REQUIRES = [
    "filelock",
    "typing-extensions>=4.10.0",
    "setuptools<82",
    "sympy>=1.13.3",
    "networkx>=2.5.1",
    "jinja2",
    "fsspec>=0.8.5",
    "rocm[libraries]==7.13.0",
    "triton==3.6.0+rocm7.13.0",
]
_GENERIC_TORCH_REQUIRES = [
    "filelock",
    "typing-extensions>=4.10.0",
    'setuptools; python_version >= "3.12"',
    "sympy>=1.13.3",
    "networkx>=2.5.1",
    "jinja2",
    "fsspec>=0.8.5",
    'triton-rocm==3.6.0; platform_system == "Linux"',
]


@pytest.mark.parametrize(
    "requires, owns",
    [(_AMD_TORCH_REQUIRES, True), (_GENERIC_TORCH_REQUIRES, False), ([], False)],
)
def test_the_ownership_check_reads_torchs_own_requires(requires, owns):
    """triton-rocm and rocm-sdk-core must not match; only AMD's torch has `rocm[libraries]`."""
    with patch("importlib.metadata.requires", return_value = requires):
        assert stack_mod._torch_requires_rocm_sdk() is owns


def test_an_unroutable_discrete_card_does_not_depose_a_routable_apu():
    calls = _run_install(gfx_devices = ("gfx1103", "gfx1010"))
    assert f"{_AMD}/gfx110X-all/" in calls, calls


def test_an_all_unroutable_host_keeps_enumeration_order():
    calls = _run_install(gfx_devices = ("gfx1013", "gfx1010"))
    assert _GENERIC in calls, calls
    assert _AMD not in calls, calls


def test_a_stale_per_arch_family_is_replaced_when_the_target_goes_generic():
    calls = _run_install(
        gfx_devices = ("gfx1030",),
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx110x-all",
    )
    assert _GENERIC in calls, calls


def test_a_target_inside_the_installed_family_is_left_alone():
    calls = _run_install(
        gfx_devices = ("gfx1101",),
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx110x-all",
    )
    assert _GENERIC not in calls, calls
    assert _AMD not in calls, calls


def test_a_stale_family_is_replaced_by_the_right_per_arch_index_too():
    calls = _run_install(
        gfx_devices = ("gfx1032",),
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx110x-all",
    )
    assert f"{_AMD}/gfx103X-all/" in calls, calls


@pytest.mark.parametrize("family, owns", [(None, True), ("gfx110x-all", False)])
def test_an_unreadable_family_never_forces_a_reinstall(family, owns):
    calls = _run_install(
        gfx_devices = ("gfx1200",),
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = family,
        torch_owns_rocm = owns,
    )
    assert _GENERIC not in calls, calls
    assert _AMD not in calls, calls


_ROCM_ARCH_TORCH_210 = stack_mod._TORCH_PROBE_MARKER + "2.10.0+rocm7.13.0|7.13|\n"


def test_a_gfx906_dgpu_never_deposes_a_routable_apu():
    """On a mixed host, gfx906's rocm7.x wheel lacks BLAS kernels."""
    calls = _run_install(gfx_devices = ("gfx1103", "gfx906"))
    assert f"{_AMD}/gfx110X-all/" in calls, calls
    assert "rocm6.3" not in calls and _GENERIC not in calls, calls
    assert "rocm6.3" in _run_install(gfx_devices = ("gfx906",), rocm_version = (7, 1))


def test_a_sub_211_build_of_the_right_family_is_still_repaired():
    calls = _run_install(
        gfx_devices = ("gfx1152",),
        inferred = "gfx1152",
        rocm_version = None,
        torch_probe = _ROCM_ARCH_TORCH_210,
        installed_family = "gfx1152",
    )
    assert f"{_AMD}/gfx1152/" in calls and "torch>=2.11.0,<2.12.0" in calls, calls


def test_at_the_floor_the_matching_family_is_still_skipped():
    calls = _run_install(
        gfx_devices = ("gfx1152",),
        inferred = "gfx1152",
        rocm_version = None,
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx1152",
    )
    assert f"{_AMD}/gfx1152/" not in calls, calls
    assert "torch already runs on the gfx1152 wheels" in _run_install.printed


def test_a_stale_family_is_repaired_when_no_generic_tag_resolves():
    calls = _run_install(
        gfx_devices = ("gfx1200",),
        inferred = "gfx1200",
        rocm_version = None,
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx110x-all",
    )
    assert _RX9000 in calls and "torch[device-gfx1200,device-gfx1201]>=2.11" in calls, calls


@pytest.mark.parametrize("probe", [(), ("gfx1103",)])
def test_an_unreadable_rocm_version_still_routes_a_missing_kernel_arch(probe):
    calls = _run_install(
        gfx_devices = probe,
        kfd = ("gfx1103",),
        rocm_version = None,
        inferred = None,
    )
    assert f"{_AMD}/gfx110X-all/" in calls, calls


@pytest.mark.parametrize("mask", ["", "-1"])
def test_an_empty_rocr_mask_under_a_named_hip_mask_still_selects_no_gpu(mask):
    calls = _run_install(
        gfx_devices = ("gfx1103",),
        env = {"HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": mask},
    )
    assert _AMD not in calls, calls
    assert f"{_AMD}/gfx110X-all/" in _run_install(
        gfx_devices = ("gfx1103",),
        env = {"HIP_VISIBLE_DEVICES": "0"},
    )


def test_keeping_the_matching_wheels_also_clears_a_confirmed_spoof():
    calls = _run_install(
        gfx_devices = ("gfx1100",),
        inferred = "gfx1152",
        kfd = ("gfx1152",),
        rocm_version = None,
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx1152",
        env = {"HSA_OVERRIDE_GFX_VERSION": "11.0.0"},
    )
    assert f"{_AMD}/gfx1152/" not in calls, calls
    assert "torch already runs on the gfx1152 wheels" in _run_install.printed
    assert _run_install.hsa_override_after is None, _run_install.hsa_override_after


def test_the_rocr_layer_is_applied_before_the_hip_index_on_an_unfiltered_list():
    """HIP indexes ROCr survivors, but amd-smi and KFD lists are unfiltered."""
    calls = _run_install(
        gfx_devices = ("gfx1200", "gfx1103"),
        env = {"ROCR_VISIBLE_DEVICES": "1", "HIP_VISIBLE_DEVICES": "0"},
    )
    assert f"{_AMD}/gfx110X-all/" in calls, calls


def test_a_rocr_filtered_probe_is_not_filtered_a_second_time():
    """ROCr already renumbers rocminfo output, so the mask must not be applied again."""
    with (
        patch.object(stack_mod, "_detect_amd_gfx_codes", return_value = ["gfx1103"]),
        patch.object(stack_mod, "_kfd_gfx_targets", return_value = [], create = True),
        patch.object(stack_mod, "_LAST_AMD_GFX_PROBE", "rocminfo"),
        patch.dict(
            os.environ,
            {"ROCR_VISIBLE_DEVICES": "1", "HIP_VISIBLE_DEVICES": "0"},
            clear = False,
        ),
    ):
        assert stack_mod._runtime_gfx_target(None)[0] == "gfx1103"


def test_a_uuid_rocr_mask_on_one_architecture_still_routes():
    calls = _run_install(
        gfx_devices = ("gfx1103", "gfx1103"),
        env = {"ROCR_VISIBLE_DEVICES": "GPU-8d1f2e3a4b5c6d7e"},
    )
    assert f"{_AMD}/gfx110X-all/" in calls, calls


def test_an_unmappable_uuid_declines_the_reroute_on_a_mixed_host():
    calls = _run_install(
        gfx_devices = ("gfx1103", "gfx1200"),
        env = {"ROCR_VISIBLE_DEVICES": "GPU-8d1f2e3a4b5c6d7e"},
    )
    assert _AMD not in calls, calls
    assert "names a GPU by UUID" in _run_install.printed, _run_install.printed
    assert f"{_AMD}/gfx110X-all/" in _run_install(
        gfx_devices = ("gfx1103", "gfx1200"),
        env = {"ROCR_VISIBLE_DEVICES": "GPU-8d1f2e3a4b5c6d7e", "UNSLOTH_ROCM_GFX_ARCH": "gfx1103"},
    )


def test_a_stale_per_arch_family_is_repaired_even_when_the_rocm_version_is_unreadable():
    calls = _run_install(
        gfx_devices = ("gfx1200",),
        inferred = None,
        rocm_version = None,
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx110x-all",
    )
    assert _RX9000 in calls and "torch[device-gfx1200,device-gfx1201]>=2.11" in calls, calls
    _run_install(
        gfx_devices = ("gfx1200",),
        inferred = None,
        rocm_version = None,
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx120x-all",
    )
    assert "skipping torch reinstall" in _run_install.printed, _run_install.printed


def _target(
    gfx_devices,
    probe_source,
    env,
    kfd = (),
):
    with (
        patch.object(stack_mod, "_detect_amd_gfx_codes", return_value = list(gfx_devices)),
        patch.object(stack_mod, "_kfd_gfx_targets", return_value = list(kfd), create = True),
        patch.object(stack_mod, "_LAST_AMD_GFX_PROBE", probe_source),
        patch.dict(os.environ, env, clear = False),
    ):
        for _stale in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            if _stale not in env:
                os.environ.pop(_stale, None)
        return stack_mod._runtime_gfx_target(None)[0]


def test_a_mask_mixing_an_index_and_a_uuid_keeps_the_host_ambiguous():
    """Judge ambiguity on the original list, or index filtering can hide what a UUID left open."""
    assert (
        _target(
            ["gfx1103", "gfx1200"],
            "amd-smi",
            {"ROCR_VISIBLE_DEVICES": "0,GPU-8d1f2e3a4b5c6d7e", "HIP_VISIBLE_DEVICES": "1"},
        )
        is None
    )
    assert (
        _target(
            ["gfx1103", "gfx1103"],
            "kfd",
            {"ROCR_VISIBLE_DEVICES": "0,GPU-8d1f2e3a4b5c6d7e"},
        )
        == "gfx1103"
    )


def test_amd_smi_discovery_order_is_not_indexed_as_hip_order():
    assert _target(["gfx1103", "gfx1200"], "amd-smi", {"HIP_VISIBLE_DEVICES": "1"}) is None
    # rocminfo and KFD sysfs are already in mask order.
    assert _target(["gfx1103", "gfx1200"], "kfd", {"HIP_VISIBLE_DEVICES": "1"}) == "gfx1200"
    assert _target(["gfx1200", "gfx1200"], "amd-smi", {"HIP_VISIBLE_DEVICES": "1"}) == "gfx1200"
    # An unset mask still opens HIP ordinal 0, which may be the other card.
    assert _target(["gfx1103", "gfx1200"], "amd-smi", {}) is None


def test_kfd_order_resolves_a_mask_amd_smi_order_cannot():
    assert (
        _target(
            ["gfx1200", "gfx1103"],
            "amd-smi",
            {"HIP_VISIBLE_DEVICES": "0"},
            kfd = ["gfx1103", "gfx1200"],
        )
        == "gfx1103"
    )
    # A KFD list of another length is a different view, not a translation.
    assert (
        _target(
            ["gfx1200", "gfx1103"],
            "amd-smi",
            {"HIP_VISIBLE_DEVICES": "0"},
            kfd = ["gfx1103", "gfx1200", "gfx1200"],
        )
        is None
    )
    assert (
        _target(
            ["gfx1200", "gfx1103"],
            "amd-smi",
            {"ROCR_VISIBLE_DEVICES": "GPU-8d1f2e3a4b5c6d7e"},
            kfd = ["gfx1103", "gfx1200"],
        )
        is None
    )


def test_an_explicit_arch_is_authoritative_for_the_repair_gate_too():
    calls = _run_install(
        gfx_devices = ("gfx1200", "gfx1103"),
        probe_source = "amd-smi",
        env = {
            "ROCR_VISIBLE_DEVICES": "0",
            "HIP_VISIBLE_DEVICES": "0",
            "UNSLOTH_ROCM_GFX_ARCH": "gfx1103",
        },
    )
    assert f"{_AMD}/gfx110X-all/" in calls, calls


def test_a_generic_wheel_is_judged_by_its_own_rocm_tag():
    calls = _run_install(
        gfx_devices = ("gfx1200",),
        rocm_version = (7, 2),
        torch_probe = _ROCM_GENERIC_TORCH_63,
        torch_owns_rocm = False,
    )
    assert _RX9000 in calls and "torch[device-gfx1200,device-gfx1201]>=2.11" in calls, calls
    assert _AMD not in _run_install(
        gfx_devices = ("gfx1102",),
        rocm_version = (6, 3),
        torch_probe = _ROCM_GENERIC_TORCH_72,
        torch_owns_rocm = False,
    )


def test_a_named_arch_resolves_an_ordering_no_probe_can():
    assert (
        _target(
            ["gfx1103", "gfx1200"],
            "amd-smi",
            {"HIP_VISIBLE_DEVICES": "1", "UNSLOTH_ROCM_GFX_ARCH": "gfx1103"},
        )
        == "gfx1103"
    )
    assert _target(["gfx1103", "gfx1200"], "amd-smi", {"HIP_VISIBLE_DEVICES": "1"}) is None


@pytest.mark.parametrize(
    "gfx, leaf",
    [
        ("gfx1200", "gfx120X-all"),
        ("gfx1151", "gfx1151"),
    ],
)
def test_the_torch_floor_applies_to_the_family_not_to_the_missing_kernel_gate(gfx, leaf):
    calls = _run_install(
        gfx_devices = (gfx,),
        inferred = None,
        rocm_version = None,
        torch_probe = _ROCM_ARCH_TORCH_210,
        installed_family = leaf.lower(),
    )
    index = _RX9000 if gfx == "gfx1200" else f"{_AMD}/{leaf}/"
    assert index in calls, calls
    assert ">=2.11.0,<2.12.0" in calls, calls
    assert index not in _run_install(
        gfx_devices = (gfx,),
        inferred = None,
        rocm_version = None,
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = leaf.lower(),
    )


@pytest.mark.parametrize("gfx", ["gfx942", "gfx950"])
def test_a_generic_only_replacement_gpu_still_gets_a_wheel(gfx):
    calls = _run_install(
        gfx_devices = (gfx,),
        inferred = None,
        rocm_version = None,
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx110x-all",
    )
    assert _GENERIC in calls, calls
    assert "carries no" in _run_install.printed, _run_install.printed


def test_a_rocr_mask_index_out_of_range_keeps_todays_fallback():
    """An out-of-range ROCr index falls back to GPU 0, like setup.ps1's Resolve-VisibleGpuIndex."""
    assert _target(["gfx1103"], "kfd", {"ROCR_VISIBLE_DEVICES": "1"}) == "gfx1103"
    assert _target(["gfx1103"], "kfd", {"ROCR_VISIBLE_DEVICES": "0,9"}) == "gfx1103"
    assert _target(["gfx1103", "gfx1200"], "kfd", {"ROCR_VISIBLE_DEVICES": "1"}) == "gfx1200"


def test_a_target_no_index_can_serve_is_not_worth_a_reinstall():
    """gfx1010 is in neither the generic wheel nor the AMD leaf map."""
    calls = _run_install(
        gfx_devices = ("gfx1010",),
        inferred = None,
        rocm_version = None,
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx110x-all",
    )
    assert _GENERIC not in calls and _AMD not in calls, calls
    assert _GENERIC in _run_install(
        gfx_devices = ("gfx942",),
        inferred = None,
        rocm_version = None,
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx110x-all",
    )


@pytest.mark.parametrize(
    "rocm_version, rerouted",
    [((6, 0), True), ((6, 2), True), ((6, 3), False), ((7, 1), False)],
)
def test_generic_kernel_support_is_keyed_by_the_tag_the_version_selects(rocm_version, rerouted):
    calls = _run_install(gfx_devices = ("gfx1102",), rocm_version = rocm_version)
    if rerouted:
        assert f"{_AMD}/gfx110X-all/" in calls, calls
    else:
        assert _AMD not in calls and _GENERIC in calls, calls


@pytest.mark.parametrize("gfx", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize("rocm_version", [(6, 0), (6, 3), (6, 4), (7, 1)])
def test_rdna4_takes_the_amd_index_at_every_generic_tag(gfx, rocm_version):
    calls = _run_install(gfx_devices = (gfx,), rocm_version = rocm_version)
    assert _RX9000 in calls and "torch[device-gfx1200,device-gfx1201]>=2.11" in calls, calls


@pytest.mark.parametrize("rocm_version", [(6, 0), (7, 1)])
def test_an_arch_with_no_recorded_minimum_is_unaffected_by_the_version(rocm_version):
    calls = _run_install(gfx_devices = ("gfx1100",), rocm_version = rocm_version)
    assert _AMD not in calls and _GENERIC in calls, calls


@pytest.mark.parametrize("gfx", ["gfx1150", "gfx1151"])
def test_strix_on_an_old_generic_wheel_is_rerouted_without_a_host_version(gfx):
    """An unreadable ROCm version reads 0.0."""
    calls = _run_install(
        gfx_devices = (gfx,),
        rocm_version = None,
        torch_probe = _ROCM_GENERIC_TORCH_63,
        torch_owns_rocm = False,
    )
    assert f"{_AMD}/{gfx}/" in calls, calls
    assert _AMD not in _run_install(
        gfx_devices = (gfx,),
        rocm_version = None,
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = gfx,
    )


def test_a_masked_gfx906_on_a_mixed_host_is_not_demoted_to_another_dead_wheel():
    calls = _run_install(
        gfx_devices = ("gfx1100", "gfx906"),
        env = {"HIP_VISIBLE_DEVICES": "1"},
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx110x-all",
    )
    assert "reinstalling for this GPU" not in _run_install.printed, _run_install.printed
    assert _GENERIC not in calls, calls
    _run_install(
        gfx_devices = ("gfx1100", "gfx1030"),
        env = {"HIP_VISIBLE_DEVICES": "1"},
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx110x-all",
    )
    assert "reinstalling for this GPU" in _run_install.printed, _run_install.printed


@pytest.mark.parametrize(
    "env",
    [
        {"HIP_VISIBLE_DEVICES": "1"},
        {"CUDA_VISIBLE_DEVICES": "2"},
    ],
)
def test_an_ordinal_past_an_inferred_arch_resolves_nothing(env):
    calls = _run_install(
        gfx_devices = (),
        kfd = (),
        inferred = "gfx1103",
        rocm_gpu_visible = False,
        env = env,
    )
    assert _AMD not in calls, calls
    assert "past the only architecture" in _run_install.printed, _run_install.printed


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"HIP_VISIBLE_DEVICES": "0"},
        {"ROCR_VISIBLE_DEVICES": "1"},
    ],
)
def test_an_inferred_arch_still_installs_where_no_ordinal_contradicts_it(env):
    calls = _run_install(
        gfx_devices = (),
        kfd = (),
        inferred = "gfx1103",
        rocm_gpu_visible = False,
        env = env,
    )
    assert f"{_AMD}/gfx110X-all/" in calls, calls


def test_a_named_arch_outranks_an_ordinal_the_inference_cannot_place():
    calls = _run_install(
        gfx_devices = (),
        kfd = (),
        inferred = "gfx1103",
        rocm_gpu_visible = False,
        env = {"HIP_VISIBLE_DEVICES": "1", "UNSLOTH_ROCM_GFX_ARCH": "gfx1103"},
    )
    assert f"{_AMD}/gfx110X-all/" in calls, calls


@pytest.mark.parametrize(
    "env",
    [
        {"ROCR_VISIBLE_DEVICES": "1"},
        {"HIP_VISIBLE_DEVICES": "1"},
    ],
)
def test_a_masked_gfx906_is_judged_by_the_host_the_legacy_route_probes(env):
    calls = _run_install(
        gfx_devices = ("gfx1100", "gfx906"),
        env = env,
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx110x-all",
    )
    assert "reinstalling for this GPU" not in _run_install.printed, _run_install.printed
    assert _GENERIC not in calls, calls


@pytest.mark.parametrize("gfx", ["gfx1150", "gfx1151"])
def test_a_strix_host_with_no_readable_version_still_gets_rocm_torch(gfx):
    calls = _run_install(
        gfx_devices = (gfx,),
        rocm_version = None,
        torch_owns_rocm = False,
    )
    assert f"{_AMD}/{gfx}/" in calls, calls


def test_the_strix_reroute_keeps_the_wheels_it_would_have_fetched():
    """_ensure_rocm_torch runs twice per install, and a reroute refetches a multi-GB stack."""
    calls = _run_install(
        gfx_devices = ("gfx1151",),
        rocm_version = (7, 2),
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx1151",
    )
    assert _AMD not in calls, calls
    assert "keeping it" in _run_install.printed, _run_install.printed


def test_an_explicit_arch_keeps_its_feature_suffix_out_of_the_target():
    assert _target([], "rocminfo", {"UNSLOTH_ROCM_GFX_ARCH": "gfx1151:sramecc-:xnack-"}) == (
        "gfx1151"
    )
    calls = _run_install(
        gfx_devices = (),
        rocm_version = (7, 2),
        env = {"UNSLOTH_ROCM_GFX_ARCH": "gfx1151:xnack-"},
        torch_probe = _ROCM_GENERIC_TORCH,
        torch_owns_rocm = False,
    )
    assert f"{_AMD}/gfx1151/" in calls, calls


def test_a_version_below_every_index_is_not_read_as_support():
    assert stack_mod._generic_rocm_wheel_lacks_kernels("gfx1200", (5, 7))
    assert stack_mod._generic_rocm_wheel_lacks_kernels("gfx1200", (6, 3))
    assert not stack_mod._generic_rocm_wheel_lacks_kernels("gfx1200", (6, 4))


def test_a_stale_host_version_does_not_pick_a_generic_tag_without_the_target():
    """A stale /opt/rocm may offer rocm6.3, which predates gfx950."""
    calls = _run_install(
        gfx_devices = ("gfx950",),
        rocm_version = (6, 3),
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx110x-all",
    )
    assert f"{_GENERIC}7.2" in calls, calls
    assert f"{_GENERIC}7.0" in _run_install(
        gfx_devices = ("gfx950",),
        rocm_version = (7, 0),
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx110x-all",
    )


@pytest.mark.parametrize(
    "mask", ["HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"]
)
@pytest.mark.parametrize("value", ["", "-1"])
def test_a_mask_that_selects_no_gpu_takes_no_gfx906_reroute_either(mask, value):
    calls = _run_install(gfx_devices = ("gfx906",), rocm_version = (7, 2), env = {mask: value})
    assert "rocm6.3" not in calls, calls
    assert f"{_GENERIC}7.2" in calls, calls
    assert "bitsandbytes" in calls, calls
    _named = _run_install(gfx_devices = ("gfx906",), rocm_version = (7, 2), env = {mask: "0"})
    assert f"{_GENERIC}6.3" in _named, _named
    _pinned = _run_install(
        gfx_devices = (),
        rocm_version = (7, 2),
        env = {mask: value, "UNSLOTH_ROCM_GFX_ARCH": "gfx906"},
    )
    assert "rocm6.3" not in _pinned, _pinned


def test_an_explicit_arch_still_reconciles_a_contradicting_spoof():
    calls = _run_install(
        gfx_devices = (),
        kfd = ("gfx1151",),
        inferred = "gfx1151",
        env = {"UNSLOTH_ROCM_GFX_ARCH": "gfx1151", "HSA_OVERRIDE_GFX_VERSION": "11.0.0"},
    )
    assert f"{_AMD}/gfx1151/" in calls, calls
    assert _run_install.hsa_override_after is None, _run_install.hsa_override_after


def test_an_explicit_arch_reconciles_the_spoof_on_the_reroute_path_too():
    calls = _run_install(
        gfx_devices = (),
        kfd = ("gfx1151",),
        inferred = "gfx1151",
        rocm_version = (7, 2),
        torch_probe = _ROCM_GENERIC_TORCH,
        torch_owns_rocm = False,
        env = {"UNSLOTH_ROCM_GFX_ARCH": "gfx1151", "HSA_OVERRIDE_GFX_VERSION": "11.0.0"},
    )
    assert f"{_AMD}/gfx1151/" in calls, calls
    assert _run_install.hsa_override_after is None, _run_install.hsa_override_after


def test_an_arch_naming_what_the_override_spoofs_to_keeps_the_spoof():
    """A spoof to gfx1100 named by both variables is deliberate, not a leftover."""
    _run_install(
        gfx_devices = (),
        kfd = ("gfx1103",),
        inferred = "gfx1103",
        env = {"UNSLOTH_ROCM_GFX_ARCH": "gfx1100", "HSA_OVERRIDE_GFX_VERSION": "11.0.0"},
    )
    assert _run_install.hsa_override_after == "11.0.0"


def test_a_repin_between_per_arch_leaves_is_applied():
    """Per-arch leaves share version strings, so a repinned index is compared by leaf."""
    calls = _run_install(
        gfx_devices = ("gfx1200",),
        rocm_version = (7, 2),
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx110x-all",
        env = {"UNSLOTH_TORCH_INDEX_URL": f"https://{_AMD}/gfx120X-all/"},
    )
    assert f"{_AMD}/gfx120X-all" in calls, calls
    assert _AMD not in _run_install(
        gfx_devices = ("gfx1200",),
        rocm_version = (7, 2),
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx120x-all",
        env = {"UNSLOTH_TORCH_INDEX_URL": f"https://{_AMD}/gfx120X-all/"},
    )


def test_a_pin_at_a_non_floor_leaf_keeps_the_build_from_that_leaf():
    """The 2.11 version heuristic misreads leaf builds."""
    assert _AMD not in _run_install(
        gfx_devices = ("gfx1100",),
        rocm_version = (7, 2),
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx110x-all",
        env = {"UNSLOTH_TORCH_INDEX_URL": f"https://{_AMD}/gfx110X-all/"},
    )
    assert f"{_AMD}/gfx110X-all" in _run_install(
        gfx_devices = ("gfx1100",),
        rocm_version = (7, 2),
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx120x-all",
        env = {"UNSLOTH_TORCH_INDEX_URL": f"https://{_AMD}/gfx110X-all/"},
    )


def test_a_floor_leaf_still_repairs_a_sub_211_build_of_its_own_family():
    assert f"{_AMD}/gfx1151" in _run_install(
        gfx_devices = ("gfx1151",),
        rocm_version = (7, 2),
        torch_probe = _ROCM_ARCH_TORCH_210,
        installed_family = "gfx1151",
        env = {"UNSLOTH_TORCH_INDEX_URL": f"https://{_AMD}/gfx1151/"},
    )


def test_a_generic_only_target_gets_its_tag_floor_on_a_fresh_install_too():
    for _probe in (_CPU_TORCH, None):
        calls = _run_install(
            gfx_devices = ("gfx950",),
            rocm_version = (6, 3),
            torch_probe = _probe,
            torch_owns_rocm = False,
        )
        assert f"{_GENERIC}7.2" in calls, calls
    assert f"{_GENERIC}7.0" in _run_install(
        gfx_devices = ("gfx950",),
        rocm_version = (7, 0),
        torch_probe = _CPU_TORCH,
        torch_owns_rocm = False,
    )
    assert f"{_GENERIC}6.4" in _run_install(
        gfx_devices = ("gfx1100",),
        rocm_version = (6, 3),
        torch_probe = _CPU_TORCH,
        torch_owns_rocm = False,
    )


def test_matching_per_arch_wheels_clear_a_confirmed_spoof_with_nothing_to_reroute():
    calls = _run_install(
        gfx_devices = ("gfx1100",),
        rocm_version = (7, 2),
        torch_probe = _ROCM_ARCH_TORCH,
        installed_family = "gfx110x-all",
        env = {"UNSLOTH_ROCM_GFX_ARCH": "gfx1100", "HSA_OVERRIDE_GFX_VERSION": "10.3.0"},
    )
    assert _run_install.hsa_override_after is None, _run_install.hsa_override_after
    assert "torch" not in calls, calls


def test_a_spoof_survives_wheels_that_are_not_the_targets_family():
    _run_install(
        gfx_devices = ("gfx1100",),
        rocm_version = (7, 2),
        torch_probe = _ROCM_GENERIC_TORCH,
        installed_family = None,
        torch_owns_rocm = False,
        env = {"UNSLOTH_ROCM_GFX_ARCH": "gfx1100", "HSA_OVERRIDE_GFX_VERSION": "10.3.0"},
    )
    assert _run_install.hsa_override_after == "10.3.0", _run_install.hsa_override_after


def test_a_rocr_masked_mi50_beside_a_dgpu_keeps_the_generic_wheels():
    """The rocm6.3 downgrade persists, so a ROCr-masked MI50 keeps generic wheels."""
    calls = _run_install(
        gfx_devices = ("gfx906",),
        unmasked_gfx_devices = ("gfx1100", "gfx906"),
        rocm_version = (7, 2),
        probe_source = "rocminfo",
        env = {"ROCR_VISIBLE_DEVICES": "1"},
    )
    assert "rocm6.3" not in calls, calls
    assert f"{_GENERIC}7.2" in calls, calls
    assert "bitsandbytes" in calls, calls
    for _ordinal in ("0", "1"):
        _sole = _run_install(
            gfx_devices = ("gfx906",),
            unmasked_gfx_devices = ("gfx906",),
            rocm_version = (7, 2),
            probe_source = "rocminfo",
            env = {"ROCR_VISIBLE_DEVICES": _ordinal},
        )
        assert f"{_GENERIC}6.3" in _sole, (_ordinal, _sole)


def test_a_generic_only_target_on_a_stale_tag_is_repaired_on_update_too():
    for _tag, _hip, _repair in (
        ("2.9.1+rocm6.3", "6.3.0", True),
        ("2.11.0+rocm7.2", "7.2.0", False),
    ):
        with (
            patch.object(
                stack_mod, "_probe_torch_runtime", return_value = (True, True, _tag, _hip, "")
            ),
            patch.object(stack_mod, "_torch_requires_rocm_sdk", return_value = False),
            patch.object(stack_mod, "_installed_rocm_wheel_family", return_value = None),
        ):
            assert (
                stack_mod._rocm_torch_family_needs_repair("gfx950", (7, 2), ["gfx950"]) is _repair
            ), _tag
    with (
        patch.object(
            stack_mod,
            "_probe_torch_runtime",
            return_value = (True, True, "2.11.0+rocm7.2", "7.2.0", ""),
        ),
        patch.object(stack_mod, "_torch_requires_rocm_sdk", return_value = False),
        patch.object(stack_mod, "_installed_rocm_wheel_family", return_value = None),
    ):
        assert stack_mod._rocm_torch_family_needs_repair("gfx1103", (7, 2), ["gfx1103"]) is True


def test_a_generic_only_target_installs_when_the_rocm_version_is_unreadable():
    assert f"{_GENERIC}7.2" in _run_install(
        gfx_devices = ("gfx950",),
        rocm_version = None,
        torch_probe = _CPU_TORCH,
        torch_owns_rocm = False,
    )
    _served = _run_install(
        gfx_devices = ("gfx1100",),
        rocm_version = None,
        torch_probe = _CPU_TORCH,
        torch_owns_rocm = False,
    )
    assert "torch" not in _served, _served


def test_a_generic_only_target_pinned_to_a_stale_tag_is_reinstalled():
    for _ver in ((7, 2), None):
        assert f"{_GENERIC}7.2" in _run_install(
            gfx_devices = ("gfx950",),
            rocm_version = _ver,
            torch_probe = _ROCM_GENERIC_TORCH_63,
            torch_owns_rocm = False,
        ), _ver
    for _ver in ((7, 2), None):
        _kept = _run_install(
            gfx_devices = ("gfx950",),
            rocm_version = _ver,
            torch_probe = _ROCM_GENERIC_TORCH,
            torch_owns_rocm = False,
        )
        assert "torch" not in _kept, (_ver, _kept)
    _served = _run_install(
        gfx_devices = ("gfx1100",),
        rocm_version = (7, 2),
        torch_probe = _ROCM_GENERIC_TORCH_63,
        torch_owns_rocm = False,
    )
    assert f"{_GENERIC}7.2" in _served, _served
