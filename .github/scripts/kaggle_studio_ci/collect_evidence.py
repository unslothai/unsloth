# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Unpack the Playwright evidence the payload prints in chunks, as the launcher fetches only notebooks."""

from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import re
import tarfile
from pathlib import Path

EVIDENCE_PREFIX = "STUDIO_GPU_EVIDENCE_B64 "
_CHUNK_RE = re.compile(r"^(\d+)/(\d+)\s+(\S+)$")

# Members with absolute paths or `..` are refused, not sanitised.
MAX_MEMBER_BYTES = 20_000_000


def iter_text(path: Path):
    """Recursive: the launcher collects each kernel into its own subdirectory."""
    if path.is_file():
        yield path.read_text(encoding = "utf-8", errors = "replace")
        return
    for nb_path in sorted(path.rglob("*_output.ipynb")):
        try:
            nb = json.loads(nb_path.read_text(encoding = "utf-8", errors = "replace"))
        except Exception:  # noqa: BLE001
            continue
        # Valid JSON may not be a notebook; raising here would fail the job after the verdict posted.
        if not isinstance(nb, dict):
            continue
        for cell in nb.get("cells") or []:
            if not isinstance(cell, dict):
                continue
            for output in cell.get("outputs") or []:
                if not isinstance(output, dict):
                    continue
                text = output.get("text") or ""
                if isinstance(text, list):
                    text = "".join(str(t) for t in text)
                yield text
    for log_path in sorted(path.rglob("kernel.log")):
        raw = log_path.read_text(encoding = "utf-8", errors = "replace")
        try:
            records = json.loads(raw)
        except json.JSONDecodeError:
            yield raw
        else:
            if isinstance(records, list):
                yield "".join(r.get("data", "") for r in records if isinstance(r, dict))
            else:
                yield raw


def collect_chunks(streams) -> tuple[dict[int, str], int]:
    """A repeated chunk replaces the held one only when it extends it: a cut copy is a prefix of the whole."""
    chunks: dict[int, str] = {}
    total = 0
    for text in streams:
        for line in text.splitlines():
            if not line.startswith(EVIDENCE_PREFIX):
                continue
            match = _CHUNK_RE.match(line[len(EVIDENCE_PREFIX) :].strip())
            if not match:
                continue
            index, declared, payload = int(match.group(1)), int(match.group(2)), match.group(3)
            total = max(total, declared)
            held = chunks.get(index)
            if held is None or (len(payload) > len(held) and payload.startswith(held)):
                chunks[index] = payload
    return chunks, total


def is_safe_member(name: str) -> bool:
    if name.startswith("/") or name.startswith("\\"):
        return False
    parts = Path(name).parts
    return ".." not in parts and not any(p.startswith("/") for p in parts)


def extract(blob: bytes, outdir: Path) -> list[str]:
    outdir.mkdir(parents = True, exist_ok = True)
    written: list[str] = []
    with tarfile.open(fileobj = io.BytesIO(blob), mode = "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            if not is_safe_member(member.name):
                print(f"[evidence] refusing member {member.name!r}", flush = True)
                continue
            if member.size > MAX_MEMBER_BYTES:
                print(f"[evidence] refusing oversized member {member.name!r}", flush = True)
                continue
            dest = outdir / member.name
            dest.parent.mkdir(parents = True, exist_ok = True)
            handle = tar.extractfile(member)
            if handle is None:
                continue
            dest.write_bytes(handle.read())
            written.append(member.name)
    return written


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", required = True, help = "directory the launcher collected into")
    ap.add_argument("--outdir", required = True, help = "where to unpack the bundle")
    args = ap.parse_args()

    source = Path(args.evidence)
    if not source.exists():
        print("[evidence] nothing was collected, so there is nothing to unpack", flush = True)
        return 0

    chunks, total = collect_chunks(iter_text(source))
    if not chunks:
        print("[evidence] the payload emitted no evidence bundle", flush = True)
        return 0

    missing = [i for i in range(1, total + 1) if i not in chunks]
    if missing:
        print(
            f"[evidence] {len(missing)} of {total} chunks are missing "
            f"(first: {missing[0]}), so the bundle is incomplete and is not "
            f"being unpacked",
            flush = True,
        )
        return 0

    encoded = "".join(chunks[i] for i in range(1, total + 1))
    try:
        blob = base64.b64decode(encoded, validate = True)
    except (binascii.Error, ValueError) as exc:
        print(f"[evidence] the bundle did not decode: {exc}", flush = True)
        return 0

    try:
        written = extract(blob, Path(args.outdir))
    except tarfile.TarError as exc:
        print(f"[evidence] the bundle is not a readable archive: {exc}", flush = True)
        return 0

    print(f"[evidence] unpacked {len(written)} file(s) into {args.outdir}", flush = True)
    for name in written:
        print(f"  {name}", flush = True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
