# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""PyPI's win_arm64 pandas as VERSION.post1, for woa-wheelhouse.yml to sign.

Smart App Control refuses the unsigned files on new installs, and then nothing trains. The version must differ:
install.ps1 takes a wheel that PyPI has too from PyPI.
"""

import base64
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

VERSION = "3.1.2"
FILES = "https://files.pythonhosted.org/packages/"
WHEELS = {
    "cp311": "d3/17/adf5d0625a7504f2b9b1f3af4de74956be2cf7f982d438b5bd33842f7b92 bf7141faf7e7eb45c63eee54e159d145a655b8cf2996fb08fa0cd6189e713141",
    "cp312": "90/4e/334f3b8031f75ec56dea863d156619744326e1a2b3e2a9248a3ad6d63a48 948d13a9a54861004797f0137ef2018df7a0283440e24b5f5ca8429a8b27b811",
    "cp313": "87/f6/33144cd14719c2660daca86abb081549c9992a15e1e8fc966804f0294704 a3c26bee2650d283ac3ddca61a8f19c6c810bcff596b27af5bceac91b8faa555",
    "cp314": "72/ed/078d824e3a9b2679e8be4a88b1dc107379d1fe0d9dcf2f38c84df491195f 0a8f34d9f1222561c4d51845aafd4cc427bf25a1ddf88ef5e36548725b67da79",
}


def as_post1(wheel: bytes, version: str) -> bytes:
    """The same wheel under VERSION.post1: only its .dist-info changes."""
    old, new = f"pandas-{version}.dist-info/", f"pandas-{version}.post1.dist-info/"
    out, rows = io.BytesIO(), []
    with (
        zipfile.ZipFile(io.BytesIO(wheel)) as source,
        zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as target,
    ):
        for name in source.namelist():
            if name.endswith("/") or name == f"{old}RECORD":
                continue
            data = source.read(name)
            if name == f"{old}METADATA":
                line = f"\nVersion: {version}\n".encode()
                if data.count(line) != 1:
                    raise SystemExit(f"METADATA does not say Version: {version} once")
                data = data.replace(line, f"\nVersion: {version}.post1\n".encode())
            name = name.replace(old, new, 1)
            target.writestr(name, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            rows.append(f"{name},sha256={digest},{len(data)}")
        target.writestr(f"{new}RECORD", "\n".join([*rows, f"{new}RECORD,,"]) + "\n")
    return out.getvalue()


def main(out: Path) -> None:
    out.mkdir(parents = True, exist_ok = True)
    for tag, entry in WHEELS.items():
        folder, digest = entry.split()
        name = f"pandas-{VERSION}-{tag}-{tag}-win_arm64.whl"
        with urllib.request.urlopen(f"{FILES}{folder}/{name}", timeout = 300) as answer:
            data = answer.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"{name}: wrong checksum")
        (out / name.replace(VERSION, f"{VERSION}.post1", 1)).write_bytes(as_post1(data, VERSION))
        print(name)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
