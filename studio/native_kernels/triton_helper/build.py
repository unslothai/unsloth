#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Triton's C helper (cuda_utils, hip_utils) for Windows, built ahead of time so that it can be signed.

Triton compiles it on every PC, and Smart App Control refuses that new, unsigned file. The sources come unchanged from
the published triton-windows wheels. One py3-none wheel per platform holds every Triton and Python version:
``unsloth_triton_helper/<sha256 of the source, 16 digits>/<name><EXT_SUFFIX>``; unsloth/_windows_refused_libraries.py
picks the file and falls back to Triton's own build.

pip install ziglang==0.17.1; python build.py --out dist   (any OS)
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import re
import struct
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

VERSION = "1.0.0"
NAME = "unsloth_triton_helper"
LIBHIP_ENV = "UNSLOTH_TRITON_LIBHIP"

# triton-windows wheels the sources are taken from. 3.8.0.post28 and the ARM64 wheels have the same sources.
TRITON = {
    "3.7.0.post26": "74f82c6b7c6a26d6c5bbdf93ce9204e972af34cc1d3b23173108cc0c2126be58",
    "3.7.1.post27": "e8ed215c02afc85a81f0097196f8bebdf6f68085f1bc0fe8771b9a74783f15ab",
    "3.8.0.post29": "afb9bdbfae16fd9ac1450d2250f25c2ef0511384bf5354eb32e23e706978bf1e",
    "3.9.0.post30": "a3d0034649de95a8bb19bd805b33d230c87af5a031fa26bddbb56b490acc2436",
}
# Headers and import library: nuget.org packages "python" (x64) and "pythonarm64".
PYTHON = {
    "3.11.9": (
        "9283876d58c017e0e846f95b490da3bca0fc0a6ee1134b2870677cfb7eec3c67",
        "2f5b3bee38850fdde1b44227a23b8130d329839558376d2eb11099ce2b2cc33c",
    ),
    "3.12.10": (
        "0eb85c2dfccccf1b17352de4c397f69194035b7d37149eacc16f1147d93de3b8",
        "e397423b13b1f1db294cd822b13a695b9f95193f2dc4572ff30dd5cd83b99c37",
    ),
    "3.13.17": (
        "dce409744b088f94c6e37ba41f8100c384c27e029e843237364c602d30d475e5",
        "aaa8c60c0adffde214ebd13e19bd79289aedb6452b4883eb08a59592c008456b",
    ),
    "3.14.11": (
        "8a4fa1ea5416120d30b6488ac4757cd0ccca3f132e3b7da22d696ccad30090ae",
        "489926ee800e40f04a1f1193c781747cc6d19e226a97c7ad41f1fd1d247676f4",
    ),
}
PLATFORMS = {
    "win_amd64": ("python", "x86_64-windows-gnu", "i386:x86-64", 0x8664),
    "win_arm64": ("pythonarm64", "aarch64-windows-gnu", "arm64", 0xAA64),
}
HELPERS = {"cuda_utils": "nvidia", "hip_utils": "amd"}
LIBHIP = '"/*py_libhip_search_path*/"'
SYSTEM_DLLS = re.compile(
    r"(?i)^(nvcuda|kernel32|vcruntime140|python3\d+|api-ms-win-crt-[a-z0-9-]+)\.dll$"
)


def _get(url, digest, cache):
    path = cache / url.rsplit("/", 1)[-1]
    if not path.exists():
        path.write_bytes(urllib.request.urlopen(url, timeout = 300).read())
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"{path.name}: wrong checksum {hashlib.sha256(data).hexdigest()}")
    return zipfile.ZipFile(io.BytesIO(data))


def key(source):
    """What the loader computes from the source Triton passes to its compiler (AMD: with the path taken out)."""
    return hashlib.sha256(source.replace(b"\r\n", b"\n")).hexdigest()[:16]


def sources(cache, work):
    """{(helper, key): (source file, include folder)} of every pinned Triton."""
    found = {}
    index = json.load(
        urllib.request.urlopen("https://pypi.org/pypi/triton-windows/json", timeout = 60)
    )
    for version, digest in TRITON.items():
        (url,) = [f["url"] for f in index["releases"][version] if f["digests"]["sha256"] == digest]
        wheel = _get(url, digest, cache)
        (licence,) = [n for n in wheel.namelist() if n.endswith(".dist-info/licenses/LICENSE")]
        (work / "LICENSE").write_bytes(wheel.read(licence))
        for helper, backend in HELPERS.items():
            folder = f"triton/backends/{backend}/"
            source = wheel.read(folder + "driver.c")
            if (helper, key(source)) in found:
                continue
            for name in wheel.namelist():
                if name.startswith(folder + "include/"):
                    wheel.extract(name, work / version)
            text = source.decode()
            if backend == "amd":
                # Triton writes this PC's path of the HIP library into the source; ours is asked for when it loads.
                if LIBHIP not in text or text.count("dlopen(hipLibSearchPaths[i],") != 1:
                    raise SystemExit(f"triton {version}: unknown hip driver.c")
                text = text.replace(
                    "dlopen(hipLibSearchPaths[i],", f'dlopen(getenv("{LIBHIP_ENV}"),'
                )
            path = work / version / f"{helper}.c"
            path.parent.mkdir(parents = True, exist_ok = True)
            path.write_text(text, encoding = "utf-8")
            found[helper, key(source)] = path, work / version / folder / "include"
    return found


def _zig(*args):
    done = subprocess.run(
        [sys.executable, "-m", "ziglang", *map(str, args)], capture_output = True, text = True
    )
    if done.returncode:
        raise SystemExit(f"zig {args[0]}: {done.stderr[-2000:]}")


def _imports_and_exports(data):
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    machine, sections = struct.unpack_from("<HH", data, pe + 4)
    table = pe + 24 + struct.unpack_from("<H", data, pe + 20)[0]
    rows = [struct.unpack_from("<8sIIII", data, table + 40 * i) for i in range(sections)]

    def at(rva):
        return next(rva - r[2] + r[4] for r in rows if r[2] <= rva < r[2] + max(r[1], r[3]))

    def text(rva):
        return data[at(rva) : data.index(0, at(rva))].decode()

    export, _, imports = struct.unpack_from("<III", data, pe + 24 + 112)
    names, position = [], at(imports)
    while struct.unpack_from("<I", data, position + 12)[0]:
        names.append(text(struct.unpack_from("<I", data, position + 12)[0]))
        position += 20
    count, _, table = struct.unpack_from("<III", data, at(export) + 24)
    return (
        machine,
        names,
        [text(struct.unpack_from("<I", data, at(table) + 4 * i)[0]) for i in range(count)],
    )


def compile_all(platform, found, cache, work):
    package, target, dlltool, machine = PLATFORMS[platform]
    built = {}
    for number, digests in PYTHON.items():
        folder = work / f"{package}-{number}"
        url = f"https://api.nuget.org/v3-flatcontainer/{package}/{number}/{package}.{number}.nupkg"
        nuget = _get(url, digests[list(PLATFORMS).index(platform)], cache)
        nuget.extractall(
            folder, [n for n in nuget.namelist() if n.startswith(("tools/include/", "tools/libs/"))]
        )
        short = "".join(number.split(".")[:2])
        for (helper, digest), (source, include) in found.items():
            stem = folder / f"{helper}-{digest}"
            _zig(
                "cc",
                "-target",
                target,
                "-O2",
                "-c",
                "-o",
                f"{stem}.o",
                source,
                "-I",
                include,
                "-I",
                folder / "tools/include",
            )
            link = []
            if helper == "cuda_utils":
                # The driver functions the source calls, imported from the driver's own nvcuda.dll.
                calls = re.findall(
                    rb"(?<=\0)cu[A-Z]\w+(?=\0)",
                    Path(f"{stem}.o").read_bytes().replace(b"\0", b"\0\0"),
                )
                listed = "\n".join(sorted({c.decode() for c in calls}))
                Path(f"{stem}.def").write_text(f"LIBRARY nvcuda.dll\nEXPORTS\n{listed}\n")
                _zig("dlltool", "-m", dlltool, "-d", f"{stem}.def", "-l", f"{stem}.a")
                link = [f"{stem}.a"]
            out = f"{stem}.pyd"
            _zig(
                "cc",
                "-target",
                target,
                "-shared",
                "-s",
                "-o",
                out,
                f"{stem}.o",
                *link,
                "-L",
                folder / "tools/libs",
                f"-lpython{short}",
            )
            data = Path(out).read_bytes()
            got, imports, exports = _imports_and_exports(data)
            strange = [d for d in imports if not SYSTEM_DLLS.match(d)]
            if got != machine or strange or f"PyInit_{helper}" not in exports:
                raise SystemExit(f"{out}: machine {got:#x}, imports {imports}, exports {exports}")
            built[f"{digest}/{helper}.cp{short}-{platform}.pyd"] = data
    return built


def pack(platform, built, out, licence):
    info = f"{NAME}-{VERSION}.dist-info"
    files = {
        f"{NAME}/__init__.py": b'"""Triton\'s C helper for Windows, built and signed by Unsloth (studio/native_kernels/triton_helper)."""\n',
        **{f"{NAME}/{path}": data for path, data in sorted(built.items())},
        f"{info}/METADATA": (
            f"Metadata-Version: 2.1\nName: {NAME.replace('_', '-')}\nVersion: {VERSION}\n"
            "Summary: Triton's C helper for Windows, prebuilt and signed for Smart App Control\n"
            "License: MIT\nRequires-Python: >=3.11\n"
        ).encode(),
        f"{info}/LICENSE": licence,
        f"{info}/WHEEL": f"Wheel-Version: 1.0\nGenerator: unsloth\nRoot-Is-Purelib: false\nTag: py3-none-{platform}\n".encode(),
    }
    record = "".join(
        f"{p},sha256={base64.urlsafe_b64encode(hashlib.sha256(d).digest()).rstrip(b'=').decode()},{len(d)}\n"
        for p, d in files.items()
    )
    files[f"{info}/RECORD"] = f"{record}{info}/RECORD,,\n".encode()
    out.mkdir(parents = True, exist_ok = True)
    path = out / f"{NAME}-{VERSION}-py3-none-{platform}.whl"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel = 9) as z:
        for name, data in files.items():
            entry = zipfile.ZipInfo(name, date_time = (2026, 1, 1, 0, 0, 0))
            entry.external_attr, entry.compress_type = 0o644 << 16, zipfile.ZIP_DEFLATED
            z.writestr(entry, data)
    return path


def main():
    parser = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    parser.add_argument("--out", type = Path, default = Path("dist"))
    parser.add_argument("--work", type = Path, default = Path("build"))
    args = parser.parse_args()
    cache = args.work / "downloads"
    cache.mkdir(parents = True, exist_ok = True)
    found = sources(cache, args.work)
    for platform in PLATFORMS:
        # Triton has ARM64 wheels from 3.8 on, for NVIDIA only.
        built = compile_all(
            platform,
            found
            if platform == "win_amd64"
            else {
                k: v
                for k, v in found.items()
                if k[0] == "cuda_utils" and "3.7" not in str(v[0].parent.name)
            },
            cache,
            args.work,
        )
        path = pack(platform, built, args.out, (args.work / "LICENSE").read_bytes())
        print(path, len(built), "files", path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
