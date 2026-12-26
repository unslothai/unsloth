# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""On native Windows, engines run in a private WSL2 distro; the user's distros are never touched."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess

import sys
import threading
import time
from pathlib import Path, PureWindowsPath

# Pinned to a dated release, not "current", so the bytes match the hash.
ROOTFS = {
    "url": "https://cloud-images.ubuntu.com/wsl/releases/24.04/20240423/ubuntu-noble-wsl-amd64-wsl.rootfs.tar.gz",
    "sha256": "8251e27ffff381a4af5f41dcb94d867de3e0d9774a9241908ab34555d99315ea",
    "size": 356739129,
}
UV = {
    "url": "https://github.com/astral-sh/uv/releases/download/0.13.5/uv-x86_64-unknown-linux-gnu.tar.gz",
    "sha256": "f68d291c75783122dad58ab77def0e13f3233f358731db5d6d7e8715603b928f",
    "size": 16682639,
    "version": "0.13.5",
}
# Key ships with Studio: repo.radeon.com serves it at a mutable URL, which breaks a pinned download.
ROCM_APT_KEY = Path(__file__).resolve().parents[2] / "requirements" / "engines" / "rocm.gpg.key"
ROCM_APT_KEY_SHA256 = "2de99e2354646a90d9903e2a669fc4e36b02c1bbff7075c481e12d7edab2c88b"
ROCDXG = {
    "url": "https://github.com/ROCm/librocdxg/releases/download/v1.2.2/rocdxg-roct_1.2.2_amd64.deb",
    "sha256": "28ded1254811192ebace1f76c0227580184af7b27ab2475fb9728295a702d541",
    "size": 185130,
}
# vLLM finds ROCm through amd-smi, whose Linux build fails without /dev/kfd, so this is the WSL build.
ROCDXG_SMI = {
    "url": "https://github.com/ROCm/librocdxg/releases/download/v1.2.2/rocdxg-amd-smi-lib_1.2.2_amd64.deb",
    "sha256": "f9b601457ea513a223c7dd2cc281fb0aef1d11f21f38ce6108dc76e665ad6cc5",
    "size": 548282,
}
ROCM_RELEASE = "7.2.1"
ROCM_APT_BYTES = 5_437_000_000
# Runs as root in the distro: $1 is the apt key, $2 and $3 the rocdxg packages.
ROCM_SETUP = """#!/bin/sh
set -eu
export DEBIAN_FRONTEND=noninteractive
if [ ! -e /dev/dxg ]; then
  echo "WSL cannot see the AMD GPU. Update the AMD Adrenalin driver, restart Windows, then click Install again." >&2
  exit 3
fi
case "$(cat /opt/rocm/.info/version 2>/dev/null)" in
  {release}|{release}-*) installed=1 ;;
  *) installed=0 ;;
esac
if [ "$installed" = 0 ] || [ ! -e /opt/rocm/lib/librocdxg.so.1 ] || [ ! -e /opt/rocm-wsl/lib/libamd_smi.so ]; then
  install -d -m 755 /etc/apt/keyrings
  cp "$1" /etc/apt/keyrings/rocm.asc
  echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.asc] https://repo.radeon.com/rocm/apt/{release} noble main" > /etc/apt/sources.list.d/rocm.list
  printf 'Package: *\\nPin: release o=repo.radeon.com\\nPin-Priority: 600\\n' > /etc/apt/preferences.d/rocm-pin-600
  # A cancelled install can leave dpkg interrupted, which fails every later apt-get.
  dpkg --configure -a
  apt-get update
  # rocm-libs is what PyTorch links (rocBLAS, MIOpen, RCCL, ...); vLLM's PyTorch also links
  # OpenMPI and the ROCm profiler libraries, and Triton compiles its HIP driver with gcc.
  apt-get install -y rocm-libs rocminfo hip-runtime-amd rocprofiler-sdk hsa-amd-aqlprofile libopenmpi3t64 gcc
  apt-get install -y "$2" "$3"
  ldconfig
fi
HSA_ENABLE_DXG_DETECTION=1 /opt/rocm/bin/rocminfo | grep -E "Name:[[:space:]]+gfx[1-9]" || {
  echo "ROCm cannot reach the AMD GPU through WSL. Update the AMD Adrenalin driver, restart Windows, then click Install again." >&2
  exit 3
}
""".replace("{release}", ROCM_RELEASE)
# HIP aborts without KFD sysfs if the profiler SDK registers.
ROCM_ENVIRONMENT = {
    "HSA_ENABLE_DXG_DETECTION": "1",
    "LD_LIBRARY_PATH": "/opt/rocm-wsl/lib",
    "ROCPROFILER_REGISTER_ENABLED": "0",
}


def rocm_environment() -> dict[str, str]:
    """The guest must see the same overridden GFX target Studio's torch reported."""
    override = os.environ.get("HSA_OVERRIDE_GFX_VERSION", "").strip()
    return {**ROCM_ENVIRONMENT, **({"HSA_OVERRIDE_GFX_VERSION": override} if override else {})}


_PREPARE_LOCK = threading.Lock()
MIN_BUILD = 19044  # Windows 10 21H2: first build with CUDA in WSL2.
GUEST_ROOT = "/opt/unsloth"
_CREATE_NO_WINDOW = 0x08000000

WSL_CONF = """[boot]
systemd=false
[interop]
appendWindowsPath=false
[automount]
root=/mnt/
"""

# Stdin closing ends the engine's process group; fd 3 copies stdin as background jobs get /dev/null.
RUNNER = """#!/bin/sh
exec 3<&0
setsid "$@" </dev/null &
child=$!
trap 'kill -TERM -$child 2>/dev/null' TERM INT HUP
(cat <&3 >/dev/null; kill -TERM -$child 2>/dev/null; sleep 10; kill -KILL -$child 2>/dev/null) &
watcher=$!
exec 3<&-
wait $child
status=$?
kill $watcher 2>/dev/null
# Workers the engine forked outlive a crashed leader and would hold GPU memory.
if kill -0 -$child 2>/dev/null; then
  kill -TERM -$child 2>/dev/null; sleep 5; kill -KILL -$child 2>/dev/null
fi
exit $status
"""

_BLOCKERS = (
    (
        # Codes from learn.microsoft.com/windows/wsl/troubleshooting
        ("0x80370102", "0x80070003", "HCS_E_HYPERV_NOT_INSTALLED"),
        "Turn on virtualization (Intel VT-x or AMD-V) in the BIOS/UEFI settings and make sure the "
        "Virtual Machine Platform Windows feature is on, then click Install again.",
    ),
    (
        ("0x800701bc",),
        "WSL needs a kernel update. Run 'wsl --update' in a terminal, then click Install again.",
    ),
    (
        ("Group Policy", "blocked by policy", "0x80070005"),
        "WSL is blocked on this computer by an administrator policy.",
    ),
)


class Waiting(Exception):
    """A step only the user can finish: a UAC prompt or a Windows restart."""


def active() -> bool:
    return sys.platform == "win32"


def host_dir() -> Path:
    from .engine_install import engine_root
    return engine_root() / "wsl"


def distro_name() -> str:
    from utils.paths.storage_roots import studio_root

    # One distro per Studio home, so two installs never drive the same guest.
    return "Unsloth-Engines-" + hashlib.sha256(str(studio_root()).encode()).hexdigest()[:8]


def wsl_exe() -> str | None:
    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "wsl.exe"
    return str(system) if system.is_file() else shutil.which("wsl.exe")


def native_machine() -> str:
    """The OS architecture, not the interpreter's: an x64 Python under ARM64 emulation reports AMD64."""
    try:
        import ctypes
        from ctypes import wintypes

        # Untyped, the pseudo-handle is truncated under x64-on-ARM64 emulation and AMD64 is reported.
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.IsWow64Process2.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.USHORT),
            ctypes.POINTER(wintypes.USHORT),
        ]
        kernel32.IsWow64Process2.restype = wintypes.BOOL
        process, native = wintypes.USHORT(), wintypes.USHORT()
        if kernel32.IsWow64Process2(
            kernel32.GetCurrentProcess(), ctypes.byref(process), ctypes.byref(native)
        ):
            return {0x8664: "x86_64", 0xAA64: "arm64", 0x14C: "x86"}.get(native.value, "unknown")
    except (AttributeError, OSError):
        pass
    arch = os.environ.get("PROCESSOR_ARCHITEW6432") or os.environ.get("PROCESSOR_ARCHITECTURE", "")
    if not arch:
        import platform
        arch = platform.machine()
    return {"AMD64": "x86_64", "X86_64": "x86_64", "ARM64": "arm64", "AARCH64": "arm64"}.get(
        arch.upper(), arch.lower()
    )


def windows_build() -> int:
    try:
        return sys.getwindowsversion().build
    except AttributeError:
        return 0


def support_reason() -> str | None:
    if native_machine() != "x86_64":
        return "Managed engines on Windows need an x64 PC; the engine packages are x86_64 only."
    if windows_build() < MIN_BUILD:
        return "Managed engines need Windows 10 21H2 (build 19044) or newer for GPU access in WSL."
    return None


def boot_id() -> int:
    """Boot time in minutes since the epoch."""
    try:
        import ctypes

        tick = ctypes.windll.kernel32.GetTickCount64
        tick.restype = ctypes.c_ulonglong
        return int(time.time() - tick() / 1000) // 60
    except (AttributeError, OSError):
        return 0


def decode(raw: bytes) -> str:
    """wsl.exe writes its own messages as UTF-16LE; guest programs write UTF-8."""
    # UTF-8 text has no NULs, and CJK UTF-16 is rarely valid UTF-8.
    if raw[:2] == b"\xff\xfe" or b"\x00" in raw:
        return raw.decode("utf-16-le", errors = "replace").lstrip("\ufeff")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        if len(raw) % 2 == 0:
            return raw.decode("utf-16-le", errors = "replace")
        return raw.decode("utf-8", errors = "replace")


def run(
    args: list[str],
    *,
    timeout: float = 120,
    input: bytes | None = None,
    env = None,
):
    exe = wsl_exe()
    if exe is None:
        raise RuntimeError("WSL is not installed.")
    result = subprocess.run(
        [exe, *args],
        input = input,
        capture_output = True,
        timeout = timeout,
        env = env,
        creationflags = _CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    return result.returncode, decode(result.stdout + result.stderr)


def blocker(output: str) -> str | None:
    for needles, message in _BLOCKERS:
        if any(needle.lower() in output.lower() for needle in needles):
            return message
    return None


def _state_file() -> Path:
    return host_dir() / "state.json"


def read_state() -> dict:
    try:
        return json.loads(_state_file().read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return {}


def write_state(**values) -> None:
    from .engine_install import _atomic_json
    host_dir().mkdir(parents = True, exist_ok = True)
    _atomic_json(_state_file(), {**read_state(), **values})


def wsl_state() -> str:
    """Returns ready, missing, restart_required or "blocked: <message>". Never elevates or boots a distro."""
    if wsl_exe() is None:
        return "missing"
    code, output = run(["--status"], timeout = 60)
    if code == 0:
        write_state(state = "ready")
        return "ready"
    state = read_state()
    if state.get("state") == "restart_required":
        if state.get("boot") == boot_id():
            return "restart_required"
        return "blocked: " + (blocker(output) or output.strip()[-300:] or "WSL did not start.")
    return "missing"


def enable_wsl() -> str:
    """Only this fixed argv is elevated: an elevated import could register the distro under an admin's profile."""
    import ctypes
    from ctypes import wintypes

    class ShellExecuteInfo(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("fMask", ctypes.c_ulong),
            ("hwnd", wintypes.HWND),
            ("lpVerb", wintypes.LPCWSTR),
            ("lpFile", wintypes.LPCWSTR),
            ("lpParameters", wintypes.LPCWSTR),
            ("lpDirectory", wintypes.LPCWSTR),
            ("nShow", ctypes.c_int),
            ("hInstApp", wintypes.HINSTANCE),
            ("lpIDList", ctypes.c_void_p),
            ("lpClass", wintypes.LPCWSTR),
            ("hkeyClass", wintypes.HKEY),
            ("dwHotKey", wintypes.DWORD),
            ("hIcon", wintypes.HANDLE),
            ("hProcess", wintypes.HANDLE),
        ]

    info = ShellExecuteInfo()
    info.cbSize = ctypes.sizeof(info)
    info.fMask = 0x00000040  # SEE_MASK_NOCLOSEPROCESS
    info.lpVerb = "runas"
    info.lpFile = str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "wsl.exe")
    info.lpParameters = "--install --no-distribution"
    info.nShow = 0
    if not ctypes.windll.shell32.ShellExecuteExW(ctypes.byref(info)):
        if ctypes.GetLastError() == 1223:  # ERROR_CANCELLED
            raise Waiting(
                "Windows asked for permission to install WSL and it was declined. Click Install to ask again."
            )
        raise RuntimeError("Windows could not start the WSL installer.")
    kernel32 = ctypes.windll.kernel32
    kernel32.WaitForSingleObject(info.hProcess, 30 * 60 * 1000)
    code = wintypes.DWORD()
    kernel32.GetExitCodeProcess(info.hProcess, ctypes.byref(code))
    kernel32.CloseHandle(info.hProcess)
    state = wsl_state()
    if state == "ready":
        return state
    write_state(state = "restart_required", boot = boot_id(), installer_exit = code.value)
    raise Waiting("Restart Windows to finish installing WSL, then click Install again.")


def to_guest_path(path: str | os.PathLike) -> str:
    windows = PureWindowsPath(path)
    if not re.fullmatch(r"[A-Za-z]:", windows.drive):
        raise ValueError(f"Engines inside WSL can only read local drive paths, not {path}")
    rest = "/".join(windows.parts[1:])
    return f"/mnt/{windows.drive[0].lower()}/{rest}".rstrip("/")


def guest_command(
    argv: list[str],
    *,
    env: dict[str, str] | None = None,
    secrets: dict[str, str] | None = None,
    withhold: tuple[str, ...] = (),
) -> tuple[list[str], dict[str, str]]:
    """Secrets cross via WSLENV, never argv, so they stay out of the Windows process list."""
    exe = wsl_exe()
    if exe is None:
        raise RuntimeError("WSL is not installed.")
    secrets = secrets or {}
    # Withheld keys must not ride in via the user's WSLENV.
    windows_env = {key: value for key, value in os.environ.items() if key.upper() not in withhold}
    windows_env.update(secrets)
    shared = [item for item in windows_env.get("WSLENV", "").split(":") if item]
    shared = [
        item
        for item in shared
        if item.split("/")[0] not in secrets and item.split("/")[0].upper() not in withhold
    ]
    windows_env["WSLENV"] = ":".join([*shared, *(f"{key}/u" for key in secrets)])
    # Bypass the default shell so it cannot expand $0/$1 in scripts such as put().
    command = [exe, "-d", distro_name(), "-u", "root", "--cd", "/root", "--exec", "/usr/bin/env"]
    command += [f"{key}={value}" for key, value in (env or {}).items()]
    return command + list(argv), windows_env


def guest(
    argv: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: float = 600,
    input: bytes | None = None,
) -> str:
    command, windows_env = guest_command(argv, env = env)
    code, output = run(command[1:], timeout = timeout, input = input, env = windows_env)
    if code:
        raise RuntimeError(output.strip()[-2000:] or f"{argv[0]} failed in WSL.")
    return output


def put(
    path: str,
    text: str,
    mode: str = "644",
) -> None:
    """Uses stdin: multi-line argv does not survive Windows quoting intact."""
    guest(["sh", "-c", f'cat > "$0" && chmod {mode} "$0"', path], input = text.encode())


def distro_ready() -> bool:
    try:
        command, windows_env = guest_command(["test", "-f", f"{GUEST_ROOT}/owner.json"])
        code, _ = run(command[1:], timeout = 120, env = windows_env)
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return False
    return code == 0


def download(
    spec: dict,
    name: str,
    progress = None,
    cancel = None,
) -> Path:
    import httpx

    folder = host_dir() / "downloads"
    folder.mkdir(parents = True, exist_ok = True)
    target = folder / f"{spec['sha256'][:16]}-{name}"
    if target.is_file() and _sha256(target) == spec["sha256"]:
        return target
    partial = target.with_suffix(target.suffix + ".part")
    digest = hashlib.sha256()
    done = 0
    with httpx.stream("GET", spec["url"], follow_redirects = True, timeout = 60) as response:
        response.raise_for_status()
        with partial.open("wb") as handle:
            for chunk in response.iter_bytes(1 << 20):
                if cancel is not None and cancel.is_set():
                    break
                handle.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress:
                    progress(f"Downloading {name}: {done >> 20} / {spec['size'] >> 20} MiB")
    if cancel is not None and cancel.is_set():
        partial.unlink(missing_ok = True)
        raise RuntimeError("Installation cancelled.")
    if digest.hexdigest() != spec["sha256"]:
        partial.unlink(missing_ok = True)
        raise RuntimeError(f"{name} did not match its pinned checksum. Retry the installation.")
    os.replace(partial, target)
    return target


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_build_tools(run_guest, progress = None) -> None:
    state = (
        run_guest(
            [
                "sh",
                "-c",
                "if command -v cc >/dev/null && command -v c++ >/dev/null "
                "&& command -v make >/dev/null && test -f /usr/include/stdio.h; "
                "then echo UNSLOTH_BUILD_TOOLS_READY; else echo UNSLOTH_BUILD_TOOLS_MISSING; fi",
            ]
        )
        .strip()
        .splitlines()
    )
    if state and state[-1] == "UNSLOTH_BUILD_TOOLS_READY":
        return
    if not state or state[-1] != "UNSLOTH_BUILD_TOOLS_MISSING":
        raise RuntimeError("Could not check WSL build tools. Retry the installation.")
    if progress:
        progress("Installing WSL build tools")
    # Cancel can leave packages unpacked but unconfigured; dpkg is repaired before retrying.
    run_guest(["dpkg", "--configure", "-a"])
    run_guest(["apt-get", "update"])
    run_guest(["apt-get", "install", "-y", "--no-install-recommends", "build-essential"])


# platform: (path the Windows driver exposes in the distro, error when absent)
_GPU_PASSTHROUGH = {
    "cuda": (
        "/usr/lib/wsl/lib/libcuda.so",
        "WSL cannot see the NVIDIA GPU. Update the NVIDIA Windows driver, then click Install again.",
    ),
    "rocm": (
        "/dev/dxg",
        "WSL cannot see the AMD GPU. Update the AMD Adrenalin driver, restart Windows, then click Install again.",
    ),
}


def ensure_distro(
    progress = None,
    cancel = None,
    platform = "cuda",
) -> None:
    from utils.paths.storage_roots import studio_root

    if not distro_ready():
        rootfs = download(ROOTFS, "ubuntu-24.04-wsl.rootfs.tar.gz", progress, cancel)
        if progress:
            progress("Creating the Unsloth WSL environment")
        # A half-imported distro from an interrupted run would make --import fail.
        code, output = run(["--unregister", distro_name()], timeout = 300)
        # Its VHD lives in the target: never delete it under a distro that is still registered.
        if code and distro_name() in registered_distros():
            raise RuntimeError("Could not reset the WSL environment. " + output.strip()[-500:])
        target = host_dir() / "distro"
        # An import interrupted before registration leaves its VHD behind and --import refuses it.
        shutil.rmtree(target, ignore_errors = True)
        target.mkdir(parents = True, exist_ok = True)
        code, output = run(
            ["--import", distro_name(), str(target), str(rootfs), "--version", "2"], timeout = 1800
        )
        if code:
            raise RuntimeError(
                blocker(output) or "Could not create the WSL environment. " + output.strip()[-500:]
            )
        put("/etc/wsl.conf", WSL_CONF)
        run(["--terminate", distro_name()], timeout = 120)
        device, missing = _GPU_PASSTHROUGH[platform]
        try:
            guest(["test", "-e", device])
        except RuntimeError:
            raise RuntimeError(missing) from None
        owner = json.dumps({"studio_home": str(studio_root()), "distro": distro_name()})
        guest(["mkdir", "-p", f"{GUEST_ROOT}/bin"])
        put(f"{GUEST_ROOT}/owner.json", owner)
    put(f"{GUEST_ROOT}/bin/run-engine", RUNNER, "755")
    # uv 0.12.x still trusts the emSign roots, so require the pinned version.
    try:
        installed = re.search(
            r"^uv (\S+)", guest([f"{GUEST_ROOT}/bin/uv", "--version"], timeout = 60), re.M
        )
    except (RuntimeError, subprocess.TimeoutExpired):
        installed = None
    if not installed or installed.group(1) != UV["version"]:
        archive = download(UV, "uv-x86_64-unknown-linux-gnu.tar.gz", progress, cancel)
        guest(
            [
                "tar",
                "-xzf",
                to_guest_path(archive),
                "-C",
                f"{GUEST_ROOT}/bin",
                "--strip-components=1",
            ]
        )
    write_state(state = "ready", distro = distro_name())


def prepare(
    progress = None,
    cancel = None,
    platform = "cuda",
) -> None:
    with _PREPARE_LOCK:
        _prepare(progress, cancel, platform)


def _prepare(progress, cancel, platform) -> None:
    state = wsl_state()
    if state.startswith("blocked"):
        raise RuntimeError(state.partition(": ")[2])
    if state == "restart_required":
        raise Waiting("Restart Windows to finish installing WSL, then click Install again.")
    if state == "missing":
        if progress:
            progress("Approve the Windows prompt to install WSL")
        enable_wsl()
    ensure_distro(progress, cancel, platform)


def _uuid_table(output: str) -> dict[int, str]:
    uuids = {}
    for line in output.splitlines():
        index, _, uuid = (part.strip() for part in line.partition(","))
        if index.isdigit() and uuid.startswith("GPU-"):
            uuids[int(index)] = uuid
    return uuids


def gpu_uuids(gpu_ids: list[int]) -> list[str]:
    result = subprocess.run(
        [_nvidia_smi(), "--query-gpu=index,uuid", "--format=csv,noheader"],
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 60,
        creationflags = _CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    uuids = _uuid_table(result.stdout)
    missing = [gpu_id for gpu_id in gpu_ids if gpu_id not in uuids]
    if result.returncode or missing:
        raise RuntimeError("Could not identify the selected GPUs for WSL. Check the NVIDIA driver.")
    return [uuids[gpu_id] for gpu_id in gpu_ids]


def guest_gpu_indices(gpu_ids: list[int]) -> list[int]:
    """Maps host GPU ids to guest indices by UUID; use them with CUDA_DEVICE_ORDER=PCI_BUS_ID."""
    wanted = gpu_uuids(gpu_ids)
    table = _uuid_table(
        guest(
            [
                "sh",
                "-c",
                'PATH="$PATH:/usr/lib/wsl/lib" nvidia-smi --query-gpu=index,uuid --format=csv,noheader',
            ],
            timeout = 120,
        )
    )
    by_uuid = {uuid: index for index, uuid in table.items()}
    if any(uuid not in by_uuid for uuid in wanted):
        raise RuntimeError("WSL cannot see the selected GPU. Update the NVIDIA Windows driver.")
    return [by_uuid[uuid] for uuid in wanted]


def kill_environment(environment: str) -> None:
    try:
        guest(["pkill", "-KILL", "-f", f"^{environment}/bin/python"], timeout = 60)
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        pass


def unregister() -> None:
    if distro_ready():
        owner = json.loads(guest(["cat", f"{GUEST_ROOT}/owner.json"]))
        if owner.get("distro") != distro_name():
            raise RuntimeError("The WSL environment belongs to another Unsloth installation.")
    code, output = run(["--unregister", distro_name()], timeout = 300)
    if code and distro_name() in registered_distros():
        raise RuntimeError("Could not remove the WSL environment. " + output.strip()[-500:])
    shutil.rmtree(host_dir() / "distro", ignore_errors = True)
    write_state(state = "removed", rocm = None)


def registered_distros() -> set[str]:
    code, output = run(["--list", "--quiet"], timeout = 120)
    if code:
        raise RuntimeError("Could not list WSL distributions. " + output.strip()[-500:])
    return {line.strip() for line in output.splitlines() if line.strip()}


def _nvidia_smi() -> str:
    from utils.hardware.nvidia import _nvidia_smi_executable
    return _nvidia_smi_executable()


def summary() -> dict:
    """Reads the state file only, so polling never boots WSL."""
    state = read_state()
    return {"state": state.get("state"), "distro": state.get("distro"), "rocm": state.get("rocm")}
