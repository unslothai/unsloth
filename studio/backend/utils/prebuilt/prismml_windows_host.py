# SPDX-License-Identifier: AGPL-3.0-only
"""Read-only candidate host evidence for PrismML Windows Vulkan.

This module is deliberately not wired into managed admission. A sole Vulkan
device with an exact PCI vendor/device ID and matching Windows driver can
establish a narrow platform candidate, but does not establish a physical PCI
bus address, mixed-runtime residency, a package's dependency licenses, or
authority to install or run it.

AMD PCI ID mapping source:
https://github.com/ROCm/rocminfo/blob/37edc9c61e0acec80d4028bdc181613314948a02/rocm_agent_enumerator
"""

from typing import Optional
from dataclasses import dataclass
import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
import sys


@dataclass(frozen = True)
class HostCandidate:
    vendor_id: int
    device_id: int
    family: str
    driver_version: str
    vulkan_driver_version: str


# Exact measured Windows package/host combination only, not a family table.
_EXPECTED = {
    "vendorID": "0x1002",
    "deviceID": "0x747e",
    "deviceType": "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU",
    "driverID": "DRIVER_ID_AMD_PROPRIETARY",
    "driverVersion": "2.0.416",
    "driverInfo": "26.12.1 (LLPC)",
}
_OS_DRIVER = "32.0.32031.5009"
_SIGNER = "CN=Microsoft Windows Hardware Compatibility Publisher, O=Microsoft Corporation, L=Redmond, S=Washington, C=US"
_PNP = re.compile(r"^PCI\\VEN_1002&DEV_747E(?:&[^\\]+)?(?:\\[^\\]+)?$", re.I)
_DEVICE_HEADER = re.compile(r"^\s*GPU(\d+):\s*$", re.M)


def _has_override(environment):
    return any(
        (
            name.upper().startswith(("VK_", "GGML_VK_"))
            or name.upper()
            in {
                "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
                "CUDA_VISIBLE_DEVICES",
                "GPU_DEVICE_ORDINAL",
                "GGML_BACKEND_PATH",
                "GGML_BACKEND_DL",
            }
        )
        and value
        for name, value in environment.items()
    )


def identify_host(summary: str, os_rows: list[dict], environment: dict) -> Optional[HostCandidate]:
    """Reject unknown, duplicate and changed evidence. Never infer a PCI bus."""
    if _has_override(environment) or not isinstance(summary, str) or len(summary) > 512 * 1024:
        return None
    headers = list(_DEVICE_HEADER.finditer(summary))
    if len(headers) != 1 or headers[0].group(1) != "0":
        return None
    tail = summary[headers[0].end() :]
    fields = {}
    for line in tail.splitlines():
        match = re.fullmatch(r"\s*([A-Za-z][A-Za-z0-9_]*)\s*=\s*(.*?)\s*", line)
        if match and match.group(1) in _EXPECTED:
            key, value = match.groups()
            if key in fields:
                return None
            fields[key] = value
    if fields != _EXPECTED or not isinstance(os_rows, list):
        return None
    matches = []
    for row in os_rows:
        if not isinstance(row, dict):
            return None
        pnp = row.get("PNPDeviceID")
        if isinstance(pnp, str) and _PNP.fullmatch(pnp):
            matches.append(row)
    if len(matches) != 1 or matches[0].get("DriverVersion") != _OS_DRIVER:
        return None
    return HostCandidate(0x1002, 0x747E, "gfx1101", _OS_DRIVER, _EXPECTED["driverVersion"])


def _windows_system_directory():
    buf = ctypes.create_unicode_buffer(32768)
    copied = ctypes.windll.kernel32.GetSystemDirectoryW(buf, len(buf))
    if copied == 0 or copied >= len(buf):
        raise OSError("System directory unavailable")
    return Path(buf.value).resolve(strict = True)


def _bounded(args, cwd, environment):
    result = subprocess.run(
        args,
        cwd = str(cwd),
        env = environment,
        shell = False,
        capture_output = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 15,
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode or len(result.stdout) > 512 * 1024:
        raise RuntimeError("Metadata probe unavailable")
    return result.stdout


def probe_candidate_host() -> Optional[HostCandidate]:
    """Read-only signed system Vulkan tool plus CIM; no model or compute submission.

    Not invoked by GET or any production route while managed rollout is closed.
    A successful result is a candidate observation, not install admission.
    """
    if sys.platform != "win32" or _has_override(os.environ):
        return None
    try:
        system = _windows_system_directory()
        vulkan = system / "vulkaninfo.exe"
        powershell = system / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        if not vulkan.is_file() or vulkan.is_symlink() or not powershell.is_file():
            return None
        # Don't use PATH to resolve binaries or pass arbitrary VK overrides.
        env = {
            key: value
            for key, value in os.environ.items()
            if key.upper()
            in {
                "SYSTEMROOT",
                "WINDIR",
                "SYSTEMDRIVE",
                "COMSPEC",
                "TEMP",
                "TMP",
                "USERPROFILE",
                "PROGRAMDATA",
                "PROGRAMFILES",
                "PROGRAMFILES(X86)",
                "OS",
            }
        }
        env["PATH"] = str(system)
        # Fixed trusted path; PowerShell single-quote escaping remains literal.
        literal = str(vulkan).replace("'", "''")
        script = (
            "$ErrorActionPreference='Stop';"
            f"$s=Get-AuthenticodeSignature -LiteralPath '{literal}';"
            "$r=@(Get-CimInstance Win32_VideoController | Select-Object PNPDeviceID,DriverVersion);"
            "[pscustomobject]@{status=[string]$s.Status;signer=$s.SignerCertificate.Subject;rows=$r}"
            "|ConvertTo-Json -Depth 4 -Compress"
        )
        observed = json.loads(
            _bounded(
                [str(powershell), "-NoProfile", "-NonInteractive", "-Command", script], system, env
            )
        )
        if observed["status"] != "Valid" or observed["signer"] != _SIGNER:
            return None
        summary = _bounded([str(vulkan), "--summary"], system, env)
        return identify_host(summary, observed["rows"], os.environ)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError):
        return None
