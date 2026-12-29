# SPDX-License-Identifier: AGPL-3.0-only
"""Read-only Windows host adapters for separately reviewed Vulkan and HIP releases.

No device name is used to establish PCI identity. Vulkan uses the signed OS
metadata utility plus unique matching PNP vendor/device. HIP uses the signed
system driver's PCI bus/function plus Windows PNP bus/address. Neither is a
cross-runtime physical placement or memory guarantee.
"""

from __future__ import annotations
import ctypes
import json
import os
from pathlib import Path
import platform
import re
import sys

from utils.prebuilt.runtime_catalog import NativeDependency
from utils.prebuilt.runtime_host_evidence import DeviceObservation, HostObservation


_PNP = re.compile(r"^PCI\\VEN_([0-9a-f]{4})&DEV_([0-9a-f]{4})(?:&[^\\]+)?\\.+$", re.I)
_GPU_HEADER = re.compile(r"^\s*GPU(\d+):\s*$", re.M)
_VK_FIELDS = {
    "vendorID",
    "deviceID",
    "deviceName",
    "deviceType",
    "driverID",
    "driverVersion",
    "driverInfo",
}
_DRIVER_SIGNER = "CN=Microsoft Windows Hardware Compatibility Publisher, O=Microsoft Corporation, L=Redmond, S=Washington, C=US"


def _pnp_rows(rows):
    if not isinstance(rows, list):
        return None
    result = []
    for row in rows:
        if not isinstance(row, dict):
            return None
        ident = row.get("PNPDeviceID")
        if not isinstance(ident, str):
            return None
        match = _PNP.fullmatch(ident)
        if match is None:
            # Non-PCI display adapters cannot establish a GPU identity.
            if ident.upper().startswith("PCI\\"):
                return None
            continue
        driver = row.get("DriverVersion")
        if not isinstance(driver, str) or not driver.strip():
            return None
        result.append(
            (
                match.group(1).lower(),
                match.group(2).lower(),
                driver,
                row.get("BusNumber"),
                row.get("Address"),
            )
        )
    return result


def parse_vulkan(summary, rows, dependencies):
    if not isinstance(summary, str) or len(summary) > 512 * 1024:
        return None
    headers = list(_GPU_HEADER.finditer(summary))
    if len(headers) != 1 or headers[0].group(1) != "0":
        return None
    fields = {}
    for line in summary[headers[0].end() :].splitlines():
        match = re.fullmatch(r"\s*([A-Za-z][A-Za-z0-9_]*)\s*=\s*(.*?)\s*", line)
        if match and match.group(1) in _VK_FIELDS:
            key, value = match.groups()
            if key in fields:
                return None
            fields[key] = value
    if set(fields) != _VK_FIELDS or fields["deviceType"] != "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU":
        return None
    if not re.fullmatch(r"0x[0-9a-fA-F]{4}", fields["vendorID"]) or not re.fullmatch(
        r"0x[0-9a-fA-F]{4}", fields["deviceID"]
    ):
        return None
    if any(not fields[key] or not fields[key].isprintable() for key in _VK_FIELDS):
        return None
    vendor, device = fields["vendorID"][2:].lower(), fields["deviceID"][2:].lower()
    pnp = _pnp_rows(rows)
    if pnp is None:
        return None
    matches = [row for row in pnp if row[:2] == (vendor, device)]
    if len(matches) != 1:
        return None
    backend = "|".join(fields[key] for key in ("driverID", "driverVersion", "driverInfo"))
    return (
        DeviceObservation(
            "vulkan", vendor, device, matches[0][2], backend, 0, fields["deviceName"], dependencies
        ),
    )


def parse_hip(probe, rows, dependencies):
    if not isinstance(probe, dict) or set(probe) != {"driver", "runtime", "devices"}:
        return None
    if any(type(probe[k]) is not int or not 0 < probe[k] < 2**31 for k in ("driver", "runtime")):
        return None
    devices = probe["devices"]
    if not isinstance(devices, list) or len(devices) != 1 or not isinstance(devices[0], dict):
        return None
    info = devices[0]
    if (
        set(info) != {"ordinal", "bus", "name"}
        or type(info["ordinal"]) is not int
        or info["ordinal"] != 0
    ):
        return None
    if (
        not isinstance(info["bus"], str)
        or not isinstance(info["name"], str)
        or not info["name"]
        or not info["name"].isprintable()
    ):
        return None
    # Windows PNP BusNumber/Address lacks segment identity; reject nonzero domain.
    match = re.fullmatch(r"0000:([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])", info["bus"])
    if not match:
        return None
    bus, device, function = (int(x, 16) for x in match.groups())
    address = (device << 16) | function
    pnp = _pnp_rows(rows)
    if pnp is None:
        return None
    matches = [
        row
        for row in pnp
        if type(row[3]) is int and type(row[4]) is int and row[3:] == (bus, address)
    ]
    if len(matches) != 1:
        return None
    vendor, pci, driver, _, _ = matches[0]
    return (
        DeviceObservation(
            "hip",
            vendor,
            pci,
            driver,
            f"hip-driver:{probe['driver']};runtime:{probe['runtime']}",
            0,
            info["name"],
            dependencies,
        ),
    )


def has_visibility_override(environment):
    return any(
        value
        and (
            name.upper().startswith(("VK_", "GGML_VK_", "HSA_"))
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
        for name, value in environment.items()
    )


def _system_directory():
    buf = ctypes.create_unicode_buffer(32768)
    copied = ctypes.windll.kernel32.GetSystemDirectoryW(buf, len(buf))
    if copied == 0 or copied >= len(buf):
        raise OSError("System directory unavailable")
    return Path(buf.value).resolve(strict = True)


def _system_file(system, name):
    path = system / name
    if not path.is_file() or path.is_symlink() or path.resolve(strict = True) != path:
        raise OSError("Required system file unavailable")
    return path


def _bounded(args, system, env):
    from utils.llama_runtime_probe import _bounded_command

    result = _bounded_command(args, env, system, timeout = 20, limit = 512 * 1024)
    if result.returncode:
        raise RuntimeError("Host metadata unavailable")
    return result.stdout


def _literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def _read_os_metadata(system, env, files):
    powershell = _system_file(system, Path("WindowsPowerShell/v1.0/powershell.exe"))
    paths = ",".join(_literal(path) for path in files)
    script = (
        "$ErrorActionPreference='Stop';"
        "$rows=@(Get-CimInstance Win32_VideoController | ForEach-Object {$id=$_.PNPDeviceID;"
        "$bus=Get-PnpDeviceProperty -InstanceId $id -KeyName DEVPKEY_Device_BusNumber -ErrorAction SilentlyContinue;"
        "$addr=Get-PnpDeviceProperty -InstanceId $id -KeyName DEVPKEY_Device_Address -ErrorAction SilentlyContinue;"
        "[pscustomobject]@{PNPDeviceID=$id;DriverVersion=$_.DriverVersion;BusNumber=$bus.Data;Address=$addr.Data}});"
        f"$files=@(@({paths}) | ForEach-Object {{$f=Get-Item -LiteralPath $_;$s=Get-AuthenticodeSignature -LiteralPath $_;"
        "[pscustomobject]@{filename=$f.Name;version=$f.VersionInfo.FileVersion;sha256=(Get-FileHash -LiteralPath $_ -Algorithm SHA256).Hash.ToLower();status=[string]$s.Status;signer=$s.SignerCertificate.Subject}});"
        "[pscustomobject]@{rows=$rows;files=$files}|ConvertTo-Json -Depth 4 -Compress"
    )
    return json.loads(
        _bounded(
            [str(powershell), "-NoProfile", "-NonInteractive", "-Command", script], system, env
        )
    )


def _dependency_observations(metadata, names):
    if not isinstance(metadata, dict) or not isinstance(metadata.get("files"), list):
        return None
    result = []
    for row in metadata["files"]:
        if not isinstance(row, dict) or row.get("status") != "Valid":
            return None
        if not all(
            isinstance(row.get(k), str) and row[k]
            for k in ("filename", "version", "sha256", "signer")
        ):
            return None
        if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            return None
        if row["filename"].casefold() in names:
            result.append(
                NativeDependency(
                    row["filename"], row["version"].strip(), row["sha256"], row["signer"]
                )
            )
    if {d.filename.casefold() for d in result} != names or len(result) != len(names):
        return None
    return tuple(result)


def observe_release(release):
    """Fresh trusted system observation, no package/runtime execution or GPU model.

    The release dictates the exact system dependency filenames. Missing or
    unverifiable metadata returns unknown; approval never trusts unknown.
    """
    architecture = {"amd64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(
        platform.machine().lower(), "unknown"
    )
    system_name = (
        "windows"
        if sys.platform == "win32"
        else "darwin"
        if sys.platform == "darwin"
        else "linux"
        if sys.platform.startswith("linux")
        else "unknown"
    )
    unknown = HostObservation(system_name, architecture, None)
    native = release.qualification.native
    if (
        (system_name, architecture) != (release.platform, release.architecture)
        or system_name != "windows"
        or native is None
        or has_visibility_override(os.environ)
    ):
        return unknown
    try:
        system = _system_directory()
        # Every alternative device witness for one release must agree on its
        # dependency filenames; actual bytes are observed independently.
        name_sets = {
            frozenset(x.filename.casefold() for x in dev.dependencies) for dev in native.devices
        }
        if len(name_sets) != 1:
            return unknown
        names = next(iter(name_sets))
        needed = {"vulkan": "vulkan-1.dll", "hip": "amdhip64_7.dll"}.get(release.accelerator)
        if not needed or needed not in names:
            return unknown
        paths = [_system_file(system, name) for name in sorted(names)]
        tool = None
        if release.accelerator == "vulkan":
            tool = _system_file(system, "vulkaninfo.exe")
            paths.append(tool)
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
        metadata = _read_os_metadata(system, env, paths)
        deps = _dependency_observations(metadata, names)
        if deps is None:
            return unknown
        # Never run system metadata APIs using a driver DLL not reviewed for
        # the release. Subsequent matcher also checks device/driver identity.
        from utils.prebuilt.runtime_host_evidence import _dependency_set

        if not any(
            _dependency_set(deps) == _dependency_set(device.dependencies)
            for device in native.devices
        ):
            return HostObservation(
                system_name, architecture, ()
            )  # Observed exact dependency mismatch.
        if tool is not None:
            signed = [
                row for row in metadata["files"] if row["filename"].casefold() == "vulkaninfo.exe"
            ]
            if (
                len(signed) != 1
                or signed[0].get("status") != "Valid"
                or signed[0].get("signer") != _DRIVER_SIGNER
            ):
                return unknown
            # Controlled probe only; do not load user-installed implicit layers.
            vk_env = {**env, "VK_LOADER_LAYERS_DISABLE": "~implicit~"}
            devices = parse_vulkan(
                _bounded([str(tool), "--summary"], system, vk_env), metadata["rows"], deps
            )
        else:
            driver = next(x for x in deps if x.filename.casefold() == needed)
            worker = Path(__file__).with_name("runtime_hip_host_worker.py").resolve(strict = True)
            python = getattr(sys, "_base_executable", None) or sys.executable
            result = json.loads(
                _bounded([python, "-I", "-S", str(worker), driver.sha256], system, env)
            )
            devices = parse_hip(result, metadata["rows"], deps)
        return HostObservation(system_name, architecture, devices)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return unknown
