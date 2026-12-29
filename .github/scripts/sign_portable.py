# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Signs every program and library in the folders of a portable build that has no signature yet.

    python .github/scripts/sign_portable.py <folder>...                      Windows
    python .github/scripts/sign_portable.py <folder>... --identity <name>    macOS

A file that is in several archives is signed once. On macOS all files are signed again, because Apple
wants its hardened runtime and a timestamp on each, except the desktop app, which comes signed.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from sign_wheel_binaries import is_signed, pe_machine

REPO = Path(__file__).resolve().parents[2]
SIGN_WINDOWS = REPO / "studio" / "src-tauri" / "windows" / "sign-with-trusted-signing.ps1"
ENTITLEMENTS = REPO / "studio" / "portable" / "Entitlements.plist"
# trusted-signing-cli takes 99 files.
BATCH = 90
MACH_O_64 = b"\xcf\xfa\xed\xfe"
MACH_O_UNIVERSAL = b"\xca\xfe\xba\xbe"
MACH_O_PROGRAM, MACH_O_LIBRARY, MACH_O_BUNDLE = 2, 6, 8


def files(folders: list[Path]) -> list[Path]:
    found = (path for folder in folders for path in sorted(folder.rglob("*")))
    return [path for path in found if path.is_file() and not path.is_symlink()]


def batches(paths: list[Path]) -> list[list[Path]]:
    return [paths[start : start + BATCH] for start in range(0, len(paths), BATCH)]


def powershell(script: str, paths: list[Path]) -> None:
    """The names go through a file, since a command line has no room for them."""
    with tempfile.TemporaryDirectory() as folder:
        listed = Path(folder) / "files.txt"
        listed.write_text("\n".join(map(str, paths)), encoding = "utf-8")
        env = {**os.environ, "FILES": str(listed), "SIGN": str(SIGN_WINDOWS)}
        subprocess.run(["pwsh", "-NoProfile", "-Command", script], env = env, check = True)


def sign_windows(folders: list[Path]) -> int:
    same: dict[str, list[Path]] = defaultdict(list)
    programs = []
    for path in files(folders):
        with open(path, "rb") as handle:
            if handle.read(2) != b"MZ":
                continue
        blob = path.read_bytes()
        if pe_machine(blob) is None:
            continue
        programs.append(path)
        if not is_signed(blob):
            same[hashlib.sha256(blob).hexdigest()].append(path)
    for batch in batches([paths[0] for paths in same.values()]):
        powershell("& $env:SIGN -Path (Get-Content $env:FILES); exit $LASTEXITCODE", batch)
    for first, *others in same.values():
        for other in others:
            shutil.copyfile(first, other)
    powershell(
        """$bad = Get-Content $env:FILES | Where-Object { (Get-AuthenticodeSignature -LiteralPath $_).Status -ne 'Valid' }
        $bad | ForEach-Object { Write-Output "::error::not signed: $_" }
        exit [int][bool]$bad""",
        programs,
    )
    return len(same)


def mach_o_kind(path: Path) -> int | None:
    """The type of a Mach-O file. A Java class starts like a universal one, with a version instead."""
    with open(path, "rb") as handle:
        head = handle.read(20)
        if head[:4] == MACH_O_UNIVERSAL and 0 < struct.unpack(">I", head[4:8])[0] < 20:
            handle.seek(struct.unpack(">I", head[16:20])[0])
            head = handle.read(20)
    if len(head) < 16 or head[:4] != MACH_O_64:
        return None
    return struct.unpack("<I", head[12:16])[0]


def sign_macos(folders: list[Path], identity: str) -> int:
    kinds: dict[bool, list[Path]] = {True: [], False: []}
    for path in files(folders):
        # An app is signed as a whole.
        if any(parent.suffix == ".app" for parent in path.parents):
            continue
        kind = mach_o_kind(path)
        if kind in (MACH_O_PROGRAM, MACH_O_LIBRARY, MACH_O_BUNDLE):
            kinds[kind == MACH_O_PROGRAM].append(path)
    apps = [path for folder in folders for path in folder.glob("*/Unsloth.app")]
    # "-" is a signature without a certificate, for tests.
    sign = ["codesign", "--force", "--options", "runtime", "--sign", identity]
    sign.append("--timestamp=none" if identity == "-" else "--timestamp")
    for paths, extra in (
        (kinds[False], []),
        (kinds[True], ["--entitlements", ENTITLEMENTS]),
        (apps, []),
    ):
        for batch in batches(paths):
            subprocess.run([*sign, *extra, *batch], check = True)
            subprocess.run(["codesign", "--verify", "--strict", *batch], check = True)
    return sum(map(len, kinds.values())) + len(apps)


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    parser.add_argument("folders", nargs = "+", type = Path)
    parser.add_argument("--identity", help = "macOS: name of the certificate")
    args = parser.parse_args()
    folders = [folder.resolve(strict = True) for folder in args.folders]
    if sys.platform == "darwin":
        if not args.identity:
            parser.error("--identity is empty")
        count = sign_macos(folders, args.identity)
    else:
        count = sign_windows(folders)
    print(f"Signed {count} files")


if __name__ == "__main__":
    main()
