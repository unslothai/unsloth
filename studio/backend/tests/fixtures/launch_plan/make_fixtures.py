# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Regenerate the header-only GGUF fixtures (needs network). CI runs only ``--newest``, daily."""

from __future__ import annotations

import gzip
import http.client
import io
import json
import os
import struct
import sys
import tarfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

# Paths keep the repo layout so sibling lookups (mmproj, MTP/) resolve.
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
    "qwen4_35b_a3b_q8kxl": (
        "unsloth/Qwen4-35B-A3B-GGUF",
        "3260a77d",
        [
            "UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf",
            "UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf",
        ],
    ),
    "gemma4_26b_a4b_q4kxl": (
        "unsloth/gemma-4-26B-A4B-it-GGUF",
        "c099eb48",
        ["gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"],
    ),
    "gemma4_26b_a4b_iq3xxs": (
        "unsloth/gemma-4-26B-A4B-it-GGUF",
        "c099eb48",
        ["gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf"],
    ),
    "qwen36_35b_a3b_q4kxl": (
        "unsloth/Qwen3.6-35B-A3B-GGUF",
        "a483e9e6",
        ["Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"],
    ),
    # The same model with its MTP head in the file: Studio's own suggestion.
    "qwen36_35b_a3b_mtp_q4kxl": (
        "unsloth/Qwen3.6-35B-A3B-MTP-GGUF",
        "5bc3e238",
        ["Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"],
    ),
    "inkling2_mini_q4kxl": (
        "unsloth/Inkling-2-Mini-GGUF",
        "8078d149",
        ["Inkling-2-Mini-UD-Q4_K_XL.gguf"],
    ),
    "inkling2_mini_iq2xxs": (
        "unsloth/Inkling-2-Mini-GGUF",
        "8078d149",
        ["Inkling-2-Mini-UD-IQ2_XXS.gguf"],
    ),
    "inkling2_mini_q3kxl": (
        "unsloth/Inkling-2-Mini-GGUF",
        "8078d149",
        ["Inkling-2-Mini-UD-Q3_K_XL.gguf"],
    ),
    "qwen38_27b_q4kxl": (
        "unsloth/Qwen3.8-27B-GGUF",
        "4af51b35",
        ["Qwen3.8-27B-UD-Q4_K_XL.gguf"],
    ),
    "muse_glimmer_q4kxl": (
        "unsloth/Muse-Glimmer-1.5-30B-GGUF",
        "29b3d2c3",
        ["Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"],
    ),
    "gemma4_12b_q4kxl": (
        "unsloth/gemma-4-12b-it-GGUF",
        "fc034cff",
        ["gemma-4-12b-it-UD-Q4_K_XL.gguf"],
    ),
    "gemma4_e4b_q4kxl": (
        "unsloth/gemma-4-E4B-it-GGUF",
        "bfc15c38",
        ["gemma-4-E4B-it-UD-Q4_K_XL.gguf"],
    ),
    "qwen35_9b_q4kxl": (
        "unsloth/Qwen3.5-9B-GGUF",
        "3885219b",
        ["Qwen3.5-9B-UD-Q4_K_XL.gguf"],
    ),
    "qwen35_2b_mtp_q4kxl": (
        "unsloth/Qwen3.5-2B-MTP-GGUF",
        "e05864f8",
        ["Qwen3.5-2B-UD-Q4_K_XL.gguf"],
    ),
    "qwen35_35b_a3b_q4kxl": (
        "unsloth/Qwen3.5-35B-A3B-GGUF",
        "bc014a17",
        ["Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf"],
    ),
    "qwen36_27b_q4kxl": (
        "unsloth/Qwen3.6-27B-GGUF",
        "82d411ac",
        ["Qwen3.6-27B-UD-Q4_K_XL.gguf"],
    ),
    "nemochonk_95b_a7b_q4kxl": (
        "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
        "25d0e957",
        [
            "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
            "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf",
        ],
    ),
    "qwen38_flash_next_q4kxl": (
        "unsloth/Qwen3.8-Flash-Next-GGUF",
        "f5d175de",
        [f"UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000{i}-of-00004.gguf" for i in (1, 2, 3, 4)],
    ),
}
COMPANION_PREFIXES = (
    "mmproj-F16.gguf",
    "mmproj-BF16.gguf",
    "MTP/",
    "mtp-",
    "mmproj-Muse-",
    "dflash-",
    "dflash/",
)
# Copies of a model in their own folder that also carry these sidecars; the plain folder keeps
# none, so cells without the sidecars stay as they are. key -> (base key, folder suffix, extra files).
SIDECAR_VARIANTS = {
    "inkling2_mini_q4kxl_dspark": (
        "inkling2_mini_q4kxl",
        "__dspark",
        ["dspark-Inkling-2-Mini-Q8_0.gguf", "dspark-Inkling-2-Mini-Q8_0_Old.gguf"],
    ),
}

# Re-uploaded files: users keep the older ones, so the tables hold both, each in its own folder.
NEWER_FILES = {
    "qwen4_35b_a3b_iq3xxs_v35": ("qwen4_35b_a3b_iq3xxs", "b068eecc", "__v35"),
    "qwen4_35b_a3b_q4kxl_v35": ("qwen4_35b_a3b_q4kxl", "b068eecc", "__v35"),
    "qwen4_35b_a3b_q8kxl_v35": ("qwen4_35b_a3b_q8kxl", "b068eecc", "__v35"),
}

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
            v = (et, [0 if et in (0, 1, 2, 3, 4, 5, 10, 11) else 0.0] * len(items))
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


class _HubAway(Exception):
    """The Hub did not answer properly, which says nothing about the files."""


# Anonymous rate limits last up to 5 minutes; the job stops after 40.
_WAITS = (5, 15, 45, 90, 180)
_GIVE_UP_AFTER = 900
_NOT_A_HICCUP = {400, 401, 404, 410}


def _fetch(
    url,
    headers = None,
    until = None,
):
    until = until or time.monotonic() + _GIVE_UP_AFTER
    req = urllib.request.Request(url, headers = headers or {})
    tok = os.environ.get("HF_TOKEN")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    for wait in (*_WAITS, None):
        try:
            with urllib.request.urlopen(req, timeout = 60) as r:
                if req.has_header("Range") and r.status != 206:
                    raise OSError(f"status {r.status} instead of the range asked for")
                want, body = r.headers.get("Content-Length"), bytearray()
                while chunk := r.read1(1 << 20):
                    body += chunk
                    if time.monotonic() > until:
                        raise OSError("too slow")
                if want and len(body) != int(want):
                    raise OSError(f"{len(body)} of {want} bytes")
                return bytes(body)
        except (OSError, http.client.HTTPException) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code in _NOT_A_HICCUP:
                raise
            if wait is None or time.monotonic() + wait > until:
                raise _HubAway(f"{url}: {e}") from e
            print(f"{url}: {e}, again in {wait} s", flush = True)
            time.sleep(wait)


def _get(
    repo,
    rev,
    path,
    a,
    b,
    until = None,
):
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{path}"
    return _fetch(url, {"Range": f"bytes={a}-{b}"}, until)


def _header(
    repo,
    rev,
    path,
    size,
    until = None,
):
    n = min(size, 8 << 20)
    while True:
        buf = _get(repo, rev, path, 0, n - 1, until)
        try:
            return _parse(buf)
        except _Short:
            if n >= size:
                raise
            n = min(size, n * 4)


def _entries():
    for key, (repo, rev, files) in MODELS.items():
        yield key, repo, rev, files, repo.replace("/", "__"), ()
    for key, (base, suffix, extra) in SIDECAR_VARIANTS.items():
        repo, rev, files = MODELS[base]
        yield key, repo, rev, files, repo.replace("/", "__") + suffix, tuple(extra)
    for key, (base, rev, suffix) in NEWER_FILES.items():
        repo, _, files = MODELS[base]
        yield key, repo, rev, files, repo.replace("/", "__") + suffix, ()


def _committed():
    with open(os.path.join(HERE, "manifest.json"), encoding = "utf-8") as f:
        manifest = json.load(f)
    with gzip.open(os.path.join(HERE, "headers.tar.gz")) as gz:
        with tarfile.open(fileobj = io.BytesIO(gz.read())) as tar:
            return manifest, {m.name: tar.extractfile(m).read() for m in tar.getmembers()}


def _save(manifest, blobs):
    buf = io.BytesIO()
    with tarfile.open(fileobj = buf, mode = "w") as tar:
        for rel in sorted(blobs):
            ti = tarfile.TarInfo(rel)
            ti.size, ti.mtime = len(blobs[rel]), 0
            tar.addfile(ti, io.BytesIO(blobs[rel]))
    with open(os.path.join(HERE, "headers.tar.gz"), "wb") as f:
        f.write(gzip.compress(buf.getvalue(), compresslevel = 9, mtime = 0))
    with open(os.path.join(HERE, "manifest.json"), "w", encoding = "utf-8") as f:
        json.dump(manifest, f, indent = 1, sort_keys = True)
        f.write("\n")
    print("headers.tar.gz", os.path.getsize(os.path.join(HERE, "headers.tar.gz")), "bytes")


def _swap_newest(manifest, blobs):
    until = time.monotonic() + _GIVE_UP_AFTER
    older = {base for base, _, _ in NEWER_FILES.values()}
    keep = {rel for base in older for rel in manifest["models"][base]["weights"]}
    listing, swapped = {}, set()

    def files_at(repo, rev):
        if (repo, rev) not in listing:
            url = f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"
            try:
                info = json.loads(_fetch(url, until = until))
            except ValueError as e:
                raise _HubAway(f"{url}: {e}") from e
            listing[repo, rev] = (
                info["sha"],
                {
                    s["rfilename"]: (s["size"], (s.get("lfs") or {}).get("sha256") or s["blobId"])
                    for s in info["siblings"]
                },
            )
        return listing[repo, rev]

    for key, repo, _, _, root, _ in _entries():
        if key in older:
            continue
        _, then = files_at(repo, manifest["models"][key]["revision"])
        sha, now = files_at(repo, "main")
        for rel in sorted(manifest["files"]):
            folder, path = rel.split("/", 1)
            if folder != root or rel in keep or rel in swapped:
                continue
            if path not in now:
                swapped.add(rel)
                print(f"::warning::{key}: {path} is no longer on the Hub, not compared", flush = True)
            elif now[path] != then.get(path):
                size = now[path][0]
                version, n_tensors, kvs, tinfo, align = _header(repo, sha, path, size, until)
                blobs[rel] = _encode(version, n_tensors, _compact(kvs), tinfo, align)
                manifest["files"][rel] = {"size": size, "header_bytes": len(blobs[rel])}
                swapped.add(rel)
                print(f"{key}: {path} changed on the Hub", flush = True)


def newest() -> int:
    manifest, blobs = _committed()
    try:
        _swap_newest(manifest, blobs)
    except _HubAway as e:
        print(f"::warning::Hugging Face could not be read, nothing compared today. {e}", flush = True)
        return 0
    _save(manifest, blobs)
    return 0


def main() -> int:
    if "--newest" in sys.argv[1:]:
        return newest()
    from huggingface_hub import HfApi

    api = HfApi()
    add = "--add" in sys.argv[1:]
    manifest = {
        "note": "Header-only GGUF fixtures; regenerate with make_fixtures.py",
        "models": {},
        "files": {},
    }
    blobs = {}
    if add:
        manifest, blobs = _committed()
    for key, repo, rev, files, root, extra in _entries():
        if add and key in manifest["models"]:
            continue
        info = api.model_info(repo, revision = rev, files_metadata = True)
        sizes = {s.rfilename: s.size for s in info.siblings}
        companions = sorted(
            f
            for f in sizes
            if f.endswith(".gguf") and (f.startswith(COMPANION_PREFIXES) or f in extra)
        )
        weights = []
        for path in list(files) + companions:
            rel = f"{root}/{path}"
            if path in files:
                weights.append(rel)
            if rel in manifest["files"]:
                continue
            version, n_tensors, kvs, tinfo, align = _header(repo, info.sha, path, sizes[path])
            hdr = _encode(version, n_tensors, _compact(kvs), tinfo, align)
            blobs[rel] = hdr
            manifest["files"][rel] = {"size": sizes[path], "header_bytes": len(hdr)}
            print(f"{rel}: {sizes[path] / 2**30:.2f} GiB, header {len(hdr)} B", flush = True)
        manifest["models"][key] = {"repo": repo, "revision": info.sha, "weights": weights}
    _save(manifest, blobs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
