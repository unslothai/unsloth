# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Linux ROCm arch when rocminfo is off PATH: `amd-smi static --asic` or HIP_PATH/bin supply it."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

_MODULE_PATH = Path(__file__).resolve().parents[3] / "studio" / "install_llama_prebuilt.py"
_SPEC = importlib.util.spec_from_file_location("studio_ilp_rocm_off_path", _MODULE_PATH)
prebuilt_mod = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = prebuilt_mod
_SPEC.loader.exec_module(prebuilt_mod)

# ROCm 7.x `amd-smi list`: no gfx token.
AMD_SMI_LIST = """GPU: 0
    BDF: 0000:03:00.0
    UUID: ccff7551-0000-1000-80bb-0615b5d0ac54
    KFD_ID: 44423

GPU: 1
    BDF: 0000:7c:00.0
    UUID: 00ff13c0-0000-1000-8000-000000000000
    KFD_ID: 35124
"""

AMD_SMI_STATIC_ASIC = """GPU: 0
    ASIC:
        MARKET_NAME: AMD Radeon AI PRO R9700
        TARGET_GRAPHICS_VERSION: gfx1201

GPU: 1
    ASIC:
        MARKET_NAME: AMD Radeon Graphics
        TARGET_GRAPHICS_VERSION: gfx1036
"""

AMD_SMI_STATIC_ONE = "GPU: 0\n    ASIC:\n        TARGET_GRAPHICS_VERSION: gfx1201\n"

ROCMINFO_OUT = """
Agent 2
  Name:                    gfx1201
  Marketing Name:          Radeon AI PRO R9700
"""

_MASKS = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")


def _detect(
    *,
    which = None,
    routes = None,
    access_ok = (),
    env = None,
):
    which = which or {}
    routes = routes or {}

    def fake_run_capture(cmd, *args, **kwargs):
        key = " ".join(str(part) for part in cmd)
        for needle, stdout in sorted(routes.items(), key = lambda kv: -len(kv[0])):
            if key.endswith(needle):
                return MagicMock(returncode = 0, stdout = stdout, stderr = "")
        return MagicMock(returncode = 1, stdout = "", stderr = "")

    real_isdir, real_listdir = prebuilt_mod.os.path.isdir, prebuilt_mod.os.listdir
    clean_env = {k: v for k, v in prebuilt_mod.os.environ.items() if k not in _MASKS}
    clean_env.pop("HIP_PATH", None)
    clean_env.pop("ROCM_PATH", None)
    clean_env.update(env or {})
    with (
        patch.object(prebuilt_mod.platform, "system", return_value = "Linux"),
        patch.object(prebuilt_mod.platform, "machine", return_value = "x86_64"),
        patch.object(prebuilt_mod.platform, "mac_ver", return_value = ("", ("", "", ""), "")),
        patch.object(prebuilt_mod.shutil, "which", side_effect = lambda n: which.get(n)),
        patch.object(prebuilt_mod, "run_capture", side_effect = fake_run_capture),
        patch.object(
            prebuilt_mod.os.path,
            "isdir",
            side_effect = lambda p: False if "nvidia" in str(p) else real_isdir(p),
        ),
        patch.object(
            prebuilt_mod.os,
            "listdir",
            side_effect = lambda p: [] if "nvidia" in str(p) else real_listdir(p),
        ),
        patch.object(
            prebuilt_mod.os,
            "access",
            side_effect = lambda p, mode = 0: str(p).replace("\\", "/") in access_ok,
        ),
        patch.dict(prebuilt_mod.os.environ, clean_env, clear = True),
    ):
        return prebuilt_mod.detect_host()


def test_amd_smi_static_supplies_the_arch_when_list_has_none():
    host = _detect(
        which = {"amd-smi": "/usr/bin/amd-smi"},
        routes = {"amd-smi list": AMD_SMI_LIST, "amd-smi static --asic": AMD_SMI_STATIC_ASIC},
    )
    assert host.has_rocm is True
    assert host.rocm_gfx_target == "gfx1201"
    assert host.rocm_gfx_targets == ["gfx1201", "gfx1036"]


def test_rocminfo_resolved_from_hip_path_when_off_path():
    host = _detect(
        routes = {"rocminfo": ROCMINFO_OUT},
        access_ok = {"/opt/fake-rocm/bin/rocminfo"},
        env = {"HIP_PATH": "/opt/fake-rocm"},
    )
    assert host.has_rocm is True
    assert host.rocm_gfx_target == "gfx1201"


@pytest.mark.parametrize("mask", _MASKS)
def test_masked_unlike_amd_smi_adapters_keep_presence_without_a_guessed_arch(mask):
    host = _detect(
        which = {"amd-smi": "/usr/bin/amd-smi"},
        routes = {"amd-smi list": AMD_SMI_LIST, "amd-smi static --asic": AMD_SMI_STATIC_ASIC},
        env = {mask: "1"},
    )
    assert host.has_rocm is True
    assert host.rocm_gfx_target is None


def test_amd_smi_without_arch_keeps_presence_only():
    host = _detect(which = {"amd-smi": "/usr/bin/amd-smi"}, routes = {"amd-smi list": AMD_SMI_LIST})
    assert host.has_rocm is True
    assert host.rocm_gfx_target is None


def test_no_amd_tooling_reports_no_rocm():
    host = _detect()
    assert host.has_rocm is False
    assert host.rocm_gfx_target is None


def test_a_masked_out_rocminfo_is_not_overridden_by_amd_smi():
    host = _detect(
        which = {"rocminfo": "/usr/bin/rocminfo", "amd-smi": "/usr/bin/amd-smi"},
        routes = {
            "rocminfo": ROCMINFO_OUT,
            "amd-smi list": AMD_SMI_LIST,
            "amd-smi static --asic": AMD_SMI_STATIC_ONE,
        },
        env = {"ROCR_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "-1"},
    )
    assert host.has_rocm is True
    assert host.rocm_gfx_target is None
    assert host.rocm_gfx_targets == ["gfx1201"]


@pytest.mark.parametrize(
    "env",
    [
        {"ROCR_VISIBLE_DEVICES": "-1", "HIP_VISIBLE_DEVICES": "0"},
        {"ROCR_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": ""},
    ],
)
def test_an_all_hiding_mask_keeps_amd_smi_from_naming_an_arch(env):
    host = _detect(
        which = {"amd-smi": "/usr/bin/amd-smi"},
        routes = {"amd-smi list": AMD_SMI_LIST, "amd-smi static --asic": AMD_SMI_STATIC_ONE},
        env = env,
    )
    assert host.has_rocm is True
    assert host.rocm_gfx_target is None


def test_a_hip_mask_shadows_an_all_hiding_cuda_mask():
    host = _detect(
        which = {"amd-smi": "/usr/bin/amd-smi"},
        routes = {"amd-smi list": AMD_SMI_LIST, "amd-smi static --asic": AMD_SMI_STATIC_ONE},
        env = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "0"},
    )
    assert host.rocm_gfx_target == "gfx1201"


@pytest.mark.parametrize("other", ["gfx1100", "gfx906"])
def test_unlike_discrete_amd_smi_adapters_leave_the_arch_unset(other):
    two_dgpus = AMD_SMI_STATIC_ASIC.replace("gfx1036", other)
    host = _detect(
        which = {"amd-smi": "/usr/bin/amd-smi"},
        routes = {"amd-smi list": AMD_SMI_LIST, "amd-smi static --asic": two_dgpus},
    )
    assert host.has_rocm is True
    assert host.rocm_gfx_target is None
    assert host.rocm_gfx_targets == ["gfx1201", other]
