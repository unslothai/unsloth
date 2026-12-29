# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded isolated worker for signed system HIP device metadata only."""

import ctypes
import hashlib
import json
from pathlib import Path
import re
import sys


def main():
    if (
        sys.platform != "win32"
        or len(sys.argv) != 2
        or not re.fullmatch(r"[0-9a-f]{64}", sys.argv[1])
    ):
        raise RuntimeError("Invalid HIP metadata request")
    buf = ctypes.create_unicode_buffer(32768)
    size = ctypes.windll.kernel32.GetSystemDirectoryW(buf, len(buf))
    if not size or size >= len(buf):
        raise RuntimeError("System directory unavailable")
    system = Path(buf.value).resolve(strict = True)
    driver = system / "amdhip64_7.dll"
    if driver.is_symlink() or driver.resolve(strict = True) != driver:
        raise RuntimeError("Invalid system driver path")
    with driver.open("rb") as f:
        sha = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
        if sha.hexdigest() != sys.argv[1]:
            raise RuntimeError("System driver changed")
    # Only the parent-verified exact signed system dependency, no package DLL.
    hip = ctypes.WinDLL(str(driver), winmode = 0x800)

    def integer(name):
        fn = getattr(hip, name)
        fn.restype = ctypes.c_int
        out = ctypes.c_int()
        if fn(ctypes.byref(out)) != 0:
            raise RuntimeError("HIP metadata unavailable")
        return out.value

    count = integer("hipGetDeviceCount")
    if not 0 <= count <= 256:
        raise RuntimeError("Invalid HIP device count")
    rows = []
    for ordinal in range(count):
        bus = ctypes.create_string_buffer(64)
        name = ctypes.create_string_buffer(256)
        if (
            hip.hipDeviceGetPCIBusId(bus, len(bus), ordinal) != 0
            or hip.hipDeviceGetName(name, len(name), ordinal) != 0
        ):
            raise RuntimeError("HIP device metadata unavailable")
        rows.append(
            dict(ordinal = ordinal, bus = bus.value.decode("ascii"), name = name.value.decode("utf8"))
        )
    print(
        json.dumps(
            dict(
                driver = integer("hipDriverGetVersion"),
                runtime = integer("hipRuntimeGetVersion"),
                devices = rows,
            )
        )
    )


if __name__ == "__main__":
    main()
