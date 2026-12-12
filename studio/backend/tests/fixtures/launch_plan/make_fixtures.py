# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Regenerate the header-only GGUF fixtures behind test_launch_plan_guard.py.

For each pinned repo revision this reads the start of every GGUF the launch planner can open (the chosen
quant's shards, the mmproj files and the MTP / DFlash companions) with HTTP range requests, keeps the
metadata and the tensor directory, and drops the weights. To keep the checked-in archive small the
vocabulary strings are blanked except for markup-shaped tokens (the planner reads the token count and the
sentinel tokens, nothing else), the merges are dropped and the scores are zeroed. Tensor names, shapes,
types and offsets are byte-for-byte the originals, and the manifest records each file's true size, so
the test can rebuild a sparse file the planner sizes exactly like the real download.

    python studio/backend/tests/fixtures/launch_plan/make_fixtures.py

Needs network access, never runs in CI. Writes headers.tar.gz and manifest.json next to this file.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import struct
import sys
import tarfile
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

# key -> (repo, revision, files). Every path is relative to the repo root and keeps the repo layout,
# so the planner's sibling lookups (mmproj next to the weights, MTP/ at the repo root) see the real tree.
MODELS = {
    "qwen4_35b_a3b_iq3xxs": (
        "unsloth/Qwen4-35B-A3B-GGUF",
        "3260a77d",
        [
            "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
            "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
        ],
    ),
    "qwen4_35b_a3b_q4kxl": (
        "unsloth/Qwen4-35B-A3B-GGUF",
        "3260a77d",
        [
            "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
        ],
    ),
    "gemma4_26b_a4b_q4kxl": (
        "unsloth/gemma-4-26B-A4B-it-GGUF",
        "c099eb48",
        ["gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"],
    ),
    "qwen36_35b_a3b_q4kxl": (
        "unsloth/Qwen3.6-35B-A3B-GGUF",
        "a483e9e6",
        ["Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"],
    ),
    "inkling2_mini_q4kxl": (
        "unsloth/Inkling-2-Mini-GGUF",
        "8078d149",
        ["Inkling-2-Mini-UD-Q4_K_XL.gguf"],
    ),
    "qwen38_27b_q4kxl": (
        "unsloth/Qwen3.8-27B-GGUF",
        "4af51b35",
        ["Qwen3.8-27B-UD-Q4_K_XL.gguf"],
    ),
}
# Companions present in each repo at the pinned revision (picked up by the planner from the same tree).
COMPANION_PREFIXES = ("mmproj-F16.gguf", "mmproj-BF16.gguf", "MTP/", "mtp-")

_SCALAR = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_MARKUP = set("<>|[]")


class _Short(Exception):
    pass


def _parse(buf: bytes, tensors: bool = False):
    """(version, n_tensors, kvs, tensor infos, alignment) from a GGUF prefix, or raise _Short.

    The tensor infos come back as raw bytes, or as (name, dims, type) tuples with ``tensors``.
    """
    if buf[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    pos = [8]

    def take(n):
        o = pos[0]
        if o + n > len(buf):
            raise _Short
        pos[0] = o + n
        return buf[o : o + n]

    def u(fmt):
        return struct.unpack(fmt, take(struct.calcsize(fmt)))[0]

    def string():
        return take(u("<Q")).decode("utf-8", "surrogateescape")

    def value(t):
        if t == 8:
            return string()
        if t == 9:
            et, n = u("<I"), u("<Q")
            return (et, [value(et) for _ in range(n)])
        return u(_SCALAR[t])

    version = struct.unpack_from("<I", buf, 4)[0]
    n_tensors, n_kv = u("<Q"), u("<Q")
    kvs, alignment = [], 32
    for _ in range(n_kv):
        k = string()
        t = u("<I")
        v = value(t)
        kvs.append((k, t, v))
        if k == "general.alignment":
            alignment = int(v)
    start = pos[0]
    infos = []
    for _ in range(n_tensors):
        name = string()
        nd = u("<I")
        dims = struct.unpack(f"<{nd}Q", take(8 * nd))
        ttype = u("<I")
        take(8)
        infos.append((name, dims, ttype))
    return version, n_tensors, kvs, infos if tensors else buf[start : pos[0]], alignment


def _compact(kvs):
    out = []
    for k, t, v in kvs:
        if k == "tokenizer.ggml.merges":
            continue
        if k == "tokenizer.ggml.tokens":
            et, items = v
            v = (et, [s if len(s) <= 64 and _MARKUP & set(s) else "" for s in items])
        elif k == "tokenizer.ggml.scores":
            et, items = v
            v = (et, [0.0] * len(items))
        out.append((k, t, v))
    return out


def _encode(version, n_tensors, kvs, tensor_infos, alignment) -> bytes:
    b = io.BytesIO()

    def string(s):
        raw = s.encode("utf-8", "surrogateescape")
        b.write(struct.pack("<Q", len(raw)) + raw)

    def value(t, v):
        if t == 8:
            string(v)
        elif t == 9:
            et, items = v
            b.write(struct.pack("<IQ", et, len(items)))
            for x in items:
                value(et, x)
        else:
            b.write(struct.pack(_SCALAR[t], v))

    b.write(b"GGUF" + struct.pack("<IQQ", version, n_tensors, len(kvs)))
    for k, t, v in kvs:
        string(k)
        b.write(struct.pack("<I", t))
        value(t, v)
    b.write(tensor_infos)
    n = b.tell()
    b.write(b"\0" * ((-n) % alignment))
    return b.getvalue()


def _get(repo, rev, path, a, b):
    req = urllib.request.Request(
        f"https://huggingface.co/{repo}/resolve/{rev}/{path}", headers = {"Range": f"bytes={a}-{b}"}
    )
    tok = os.environ.get("HF_TOKEN")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    with urllib.request.urlopen(req, timeout = 300) as r:
        return r.read()


def _header(repo, rev, path, size):
    n = min(size, 8 << 20)
    while True:
        buf = _get(repo, rev, path, 0, n - 1)
        try:
            return _parse(buf)
        except _Short:
            if n >= size:
                raise
            n = min(size, n * 4)


def main() -> int:
    from huggingface_hub import HfApi

    api = HfApi()
    manifest = {
        "note": "Header-only GGUF fixtures; regenerate with make_fixtures.py",
        "models": {},
        "files": {},
    }
    blobs = {}
    for key, (repo, rev, files) in MODELS.items():
        info = api.model_info(repo, revision = rev, files_metadata = True)
        sizes = {s.rfilename: s.size for s in info.siblings}
        companions = sorted(
            f for f in sizes if f.endswith(".gguf") and f.startswith(COMPANION_PREFIXES)
        )
        root = repo.replace("/", "__")
        weights = []
        for path in list(files) + companions:
            rel = f"{root}/{path}"
            if path in files:
                weights.append(rel)
            if rel in manifest["files"]:
                continue
            version, n_tensors, kvs, tinfo, align = _header(repo, rev, path, sizes[path])
            hdr = _encode(version, n_tensors, _compact(kvs), tinfo, align)
            blobs[rel] = hdr
            manifest["files"][rel] = {"size": sizes[path], "header_bytes": len(hdr)}
            print(f"{rel}: {sizes[path] / 2**30:.2f} GiB, header {len(hdr)} B", flush = True)
        manifest["models"][key] = {"repo": repo, "revision": info.sha, "weights": weights}
    buf = io.BytesIO()
    with tarfile.open(fileobj = buf, mode = "w") as tar:
        for rel in sorted(blobs):
            ti = tarfile.TarInfo(rel)
            ti.size, ti.mtime = len(blobs[rel]), 0
            tar.addfile(ti, io.BytesIO(blobs[rel]))
    with open(os.path.join(HERE, "headers.tar.gz"), "wb") as f:
        f.write(gzip.compress(buf.getvalue(), compresslevel = 9, mtime = 0))
    with open(os.path.join(HERE, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent = 1, sort_keys = True)
        f.write("\n")
    print("headers.tar.gz", os.path.getsize(os.path.join(HERE, "headers.tar.gz")), "bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
