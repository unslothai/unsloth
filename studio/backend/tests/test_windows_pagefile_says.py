# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Every step of the page file reading on a real Windows."""

import ctypes, logging, os, platform, shutil, subprocess, sys, traceback


def tried(name, f):
    try:
        v = f()
    except OSError as e:
        v = f"FAILED {type(e).__name__} errno {e.errno} winerror {getattr(e, 'winerror', None)} {e.strerror}"
    except Exception as e:
        v = f"FAILED {type(e).__name__} {e}"
    print("STEP", name, "=", v, flush = True)
    return v


def says(reading, commit_mib):
    import winreg

    print(
        "PC",
        platform.platform(),
        platform.machine(),
        "python",
        sys.version.split()[0],
        "elevated",
        tried("elevated", lambda: bool(ctypes.windll.shell32.IsUserAnAdmin())),
    )
    key = tried(
        "registry key",
        lambda: winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, reading._MEMORY_MANAGEMENT_KEY),
    )
    values = {
        n: tried(f"registry {n}", lambda n = n: winreg.QueryValueEx(key, n))
        for n in ("PagingFiles", "ExistingPageFiles", "AutomaticManagedPagefile")
    }
    lines = values["PagingFiles"][0] if isinstance(values["PagingFiles"], tuple) else []
    tried(
        "Studio _parse_paging_files",
        lambda: reading._parse_paging_files([lines] if isinstance(lines, str) else lines),
    )
    used = values["ExistingPageFiles"][0] if isinstance(values["ExistingPageFiles"], tuple) else []
    files = tried(
        "Studio _page_files_in_use",
        lambda: reading._page_files_in_use([used] if isinstance(used, str) else used),
    )
    files = files if isinstance(files, list) else []
    for path in dict.fromkeys([*files, "C:\\pagefile.sys", "D:\\pagefile.sys"]):
        drive = path[:2]
        tried(f"os.stat size MiB {path}", lambda: os.stat(path).st_size >> 20)
        tried(
            f"folder entry size MiB {path}",
            lambda: [
                e.stat(follow_symlinks = False).st_size >> 20
                for e in os.scandir(drive + "\\")
                if e.name.lower() == os.path.basename(path).lower()
            ],
        )
        tried(
            f"drive total, used, free MiB {drive}",
            lambda: [x >> 20 for x in shutil.disk_usage(drive + "\\")],
        )
        tried(
            f"drive type {drive} (3 = fixed disk)",
            lambda: ctypes.windll.kernel32.GetDriveTypeW(drive + "\\"),
        )
        tried(
            f"Studio _windows_pagefile_disk {path}",
            lambda: reading._windows_pagefile_disk(path, drive),
        )
    ram = tried("Studio _windows_total_ram_mib", reading._windows_total_ram_mib)
    commit = tried("Studio windows_commit_mib (free, limit)", commit_mib)
    tried("page file MiB from GlobalMemoryStatusEx alone (limit - RAM)", lambda: commit[1] - ram)
    state = tried("Studio _windows_pagefile_state", reading._windows_pagefile_state)
    for what in (
        "Win32_PageFileUsage | Select Name,AllocatedBaseSize,CurrentUsage,PeakUsage,TempPageFile",
        "Win32_PageFileSetting | Select Name,InitialSize,MaximumSize",
        "Win32_ComputerSystem | Select AutomaticManagedPagefile,TotalPhysicalMemory",
        "Win32_PerfRawData_PerfOS_Memory | Select CommitLimit,CommittedBytes",
    ):
        tried(
            "CIM " + what.split(" |")[0],
            lambda: " ".join(
                subprocess.run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-Command",
                        f"Get-CimInstance {what} | ConvertTo-Json -Compress",
                    ],
                    capture_output = True,
                    text = True,
                    timeout = 40,
                ).stdout.split()
            )
            or "nothing",
        )
    read = state is not None and not isinstance(state, str) and not state.partly_unread
    print(
        "VERDICT page file",
        "READ" if read else "NOT READ",
        "| commit limit",
        "READ" if isinstance(commit, tuple) else "NOT READ",
        flush = True,
    )
    return read, commit


import pytest


@pytest.mark.skipif(sys.platform != "win32", reason = "a real Windows")
def test_every_step(capsys):
    from core.inference import llama_cpp
    from utils import host_memory

    said = []
    try:
        read, commit = says(llama_cpp, host_memory.windows_commit_mib)
        assert read and commit
    finally:
        said.append(capsys.readouterr().out)
        with open(os.path.join(os.environ.get("RUNNER_TEMP", "."), "said.txt"), "w") as f:
            f.write(said[0])
        if "NOT READ" in said[0]:
            raise AssertionError(said[0])
