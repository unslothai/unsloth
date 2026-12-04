"""ROCm arch detection on hosts where the ROCm prefix is off-PATH and `amd-smi list` has no arch.

Reproduces the ROCm 7.x + user-local prefix layout: `amd-smi list` prints BDF/UUID/KFD_ID only
(no gfx token), `amd-smi static` carries TARGET_GRAPHICS_VERSION, and `rocminfo` sits in
$HIP_PATH/bin rather than on a GUI-launched app's PATH. Before the fix the arch came back None,
no published ROCm bundle could match, and the host fell through to Vulkan/CPU.
"""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

PACKAGE_ROOT = Path(__file__).resolve().parents[3]

_MODULE_PATH = PACKAGE_ROOT / "studio" / "install_llama_prebuilt.py"
_SPEC = importlib.util.spec_from_file_location(
    "studio_install_llama_prebuilt_rocm_offpath", _MODULE_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
prebuilt_mod = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = prebuilt_mod
_SPEC.loader.exec_module(prebuilt_mod)

detect_host = prebuilt_mod.detect_host

# Verbatim shape of `amd-smi list` on ROCm 7.14: no gfx token anywhere.
AMD_SMI_LIST_NO_ARCH = """
GPU: 0
    BDF: 0000:03:00.0
    UUID: ccff7551-0000-1000-80bb-0615b5d0ac54
    KFD_ID: 44423
    NODE_ID: 1
    PARTITION_ID: 0

GPU: 1
    BDF: 0000:7c:00.0
    UUID: 00ff13c0-0000-1000-8000-000000000000
    KFD_ID: 35124
    NODE_ID: 2
    PARTITION_ID: 0
"""

# `amd-smi static`: the only amd-smi subcommand that names the arch.
AMD_SMI_STATIC_WITH_ARCH = """
    ASIC:
        ASIC_SERIAL: 0xCCBB0615B5D0AC54
        TARGET_GRAPHICS_VERSION: gfx1201
    ASIC:
        ASIC_SERIAL: 0x0000000000000000
        TARGET_GRAPHICS_VERSION: gfx1036
"""

ROCMINFO_OUT = """
Agent 2
  Name:                    gfx1201
  Marketing Name:          Radeon AI PRO R9700
  Uuid:                    GPU-ccff7551
"""


def _result(stdout: str, returncode: int = 0) -> MagicMock:
    m = MagicMock()
    m.returncode = returncode
    m.stdout = stdout
    m.stderr = ""
    return m


def _run_detect_host(
    *,
    which_map = None,
    routes = None,
    access_ok = (),
    env = None,
):
    """Drive detect_host() against a synthetic host with no NVIDIA and scripted AMD tooling."""
    which_map = which_map or {}
    routes = routes or {}
    access_ok = set(access_ok)
    real_isdir = prebuilt_mod.os.path.isdir
    real_listdir = prebuilt_mod.os.listdir

    def fake_run_capture(cmd, *args, **kwargs):
        key = " ".join(str(part) for part in cmd)
        # Longest needle first: "amd-smi static --vram" must win over "amd-smi static".
        for needle, stdout in sorted(routes.items(), key = lambda item: -len(item[0])):
            if key.endswith(needle):
                return _result(stdout)
        return _result("", returncode = 1)

    patches = [
        patch.object(prebuilt_mod.platform, "system", return_value = "Linux"),
        patch.object(prebuilt_mod.platform, "machine", return_value = "x86_64"),
        patch.object(prebuilt_mod.platform, "mac_ver", return_value = ("", ("", "", ""), "")),
        patch.object(prebuilt_mod.shutil, "which", side_effect = lambda n: which_map.get(n)),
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
        patch.object(prebuilt_mod.os, "access", side_effect = lambda p, mode = 0: str(p) in access_ok),
        patch.dict(prebuilt_mod.os.environ, env or {}, clear = False),
    ]
    for p in patches:
        p.start()
    try:
        prebuilt_mod.os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        return detect_host()
    finally:
        for p in patches:
            p.stop()


def test_amd_smi_static_supplies_the_arch_when_list_omits_it():
    """`amd-smi list` proves the GPU is there but carries no arch; `static` finishes the job."""
    host = _run_detect_host(
        which_map = {"amd-smi": "/usr/bin/amd-smi"},
        routes = {"amd-smi list": AMD_SMI_LIST_NO_ARCH, "amd-smi static": AMD_SMI_STATIC_WITH_ARCH},
    )
    assert host.has_rocm is True
    assert host.rocm_gfx_target == "gfx1201"
    assert "gfx1201" in host.rocm_gfx_targets


def test_rocminfo_resolved_from_hip_path_when_off_path():
    """A user-local ROCm (not on PATH) still yields the arch through HIP_PATH/bin."""
    host = _run_detect_host(
        which_map = {},
        routes = {"rocminfo": ROCMINFO_OUT},
        access_ok = {"/opt/fake-rocm/bin/rocminfo"},
        env = {"HIP_PATH": "/opt/fake-rocm"},
    )
    assert host.has_rocm is True
    assert host.rocm_gfx_target == "gfx1201"


def test_no_amd_tooling_reports_no_rocm():
    """Nothing resolvable: the host must stay non-ROCm instead of guessing."""
    host = _run_detect_host(which_map = {})
    assert host.has_rocm is False
    assert host.rocm_gfx_target is None


AMD_SMI_STATIC_VRAM = """
GPU: 0
    VRAM:
        TYPE: GDDR6
        VENDOR: SAMSUNG
        SIZE: 32624 MB
        BIT_WIDTH: 256
        MAX_BANDWIDTH: N/A

GPU: 1
    VRAM:
        TYPE: DDR5
        VENDOR: UNKNOWN
        SIZE: 512 MB
"""

AMD_SMI_STATIC_VRAM_APU_ONLY = """
GPU: 0
    VRAM:
        TYPE: LPDDR5
        VENDOR: UNKNOWN
        SIZE: 16384 MB
"""


def test_dedicated_vram_ignores_apu_shared_memory():
    """The iGPU's DDR carve-out must never out-rank a discrete card."""
    parse = prebuilt_mod._amd_dedicated_vram_mib
    assert parse(AMD_SMI_STATIC_VRAM) == 32624
    assert parse(AMD_SMI_STATIC_VRAM_APU_ONLY) is None
    assert parse("") is None


def test_detect_host_reports_rocm_dedicated_vram():
    """The capacity the picker compares comes from `amd-smi static --vram`, APU excluded."""
    host = _run_detect_host(
        which_map = {"amd-smi": "/usr/bin/amd-smi"},
        routes = {
            "amd-smi list": AMD_SMI_LIST_NO_ARCH,
            "amd-smi static": AMD_SMI_STATIC_WITH_ARCH,
            "amd-smi static --vram": AMD_SMI_STATIC_VRAM,
        },
    )
    assert host.rocm_gfx_target == "gfx1201"
    assert host.rocm_vram_mib == 32624
