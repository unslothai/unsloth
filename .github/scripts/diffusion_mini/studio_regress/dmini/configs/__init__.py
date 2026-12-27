# SPDX-License-Identifier: AGPL-3.0-only
"""Vendored config / scheduler / tokenizer files of every family's real repo (never weights), so a tiny build needs no
Hub call and no HF_TOKEN (CI, Kaggle, a fork PR).

Layout: ``<repo with / -> __>/<path>`` holds each small file verbatim (readable, diffable); files over BLOB_MIN bytes
(tokenizer.json, vocab / merges, spiece.model: the same few tokenizers recur across a dozen repos) live once under
``blobs/<sha256>.xz``. ``manifest.json`` lists every file of every repo (sha256, size, blob or not) with the repo's
licence and its redistribution class (see vendor.py). ``materialize(repo, dst)`` writes the exact snapshot tree, every
byte checked against the manifest; tiny.fetch_cfg reads it instead of the Hub.

A copy may also carry the manifest alone (``vendor.py export``, the CI copy): every repo entry names the public Hub
revision its files were checked against, and ``fetch()`` downloads each needed file anonymously over HTTPS from
``https://huggingface.co/<repo>/resolve/<revision>/<path>`` into a content-addressed cache ($DMINI_CFG_CACHE, default
$DMINI_ROOT/cfg_cache), checking every byte against the manifest's sha256. Gated repos cannot be fetched this way.

Refresh: ``python studio_regress/dmini/configs/vendor.py snapshot`` then ``vendor.py pin`` (needs HF_TOKEN for the gated
repos).
"""

from __future__ import annotations

import hashlib
import json
import lzma
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.json"
BLOBS = HERE / "blobs"
BLOB_MIN = 256 * 1024
_CACHE: dict = {}


def manifest() -> dict:
    if "m" not in _CACHE:
        _CACHE["m"] = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"repos": {}}
    return _CACHE["m"]


def repo_dir(repo: str) -> Path:
    return HERE / repo.replace("/", "__")


def cache_dir() -> Path:
    c = os.environ.get("DMINI_CFG_CACHE")
    if c:
        return Path(c)
    root = os.environ.get("DMINI_ROOT")
    return Path(root) / "cfg_cache" if root else Path.home() / ".cache" / "dmini_cfg"


def _local(repo: str, e: dict) -> bool:
    """The bytes ride in this copy (plain files + blobs), not only the manifest."""
    if any(f.get("blob") for f in e["files"].values()) and not BLOBS.is_dir():
        return False
    return repo_dir(repo).is_dir()


def entry(repo: str) -> Optional[dict]:
    """The manifest entry of ``repo`` when this copy can produce its files: carried here, or fetchable from its public
    Hub revision (an export may carry a subset; a repo exported without files has an empty file list)."""
    e = manifest()["repos"].get(repo)
    if not e or not e.get("files"):
        return None
    return e if (_local(repo, e) or e.get("revision")) else None


def has(repo: str) -> bool:
    return entry(repo) is not None


def fingerprint(repo: str) -> str:
    e = entry(repo) or {}
    return hashlib.sha256(json.dumps(e.get("files") or {}, sort_keys = True).encode()).hexdigest()[:16]


def _read(repo: str, rel: str, f: dict) -> bytes:
    cached = cache_dir() / f["sha256"]
    if f.get("blob") and (BLOBS / f"{f['sha256']}.xz").exists():
        data = lzma.decompress((BLOBS / f"{f['sha256']}.xz").read_bytes())
    elif not f.get("blob") and (repo_dir(repo) / rel).exists():
        data = (repo_dir(repo) / rel).read_bytes()
    elif cached.exists():
        data = cached.read_bytes()
    else:
        raise FileNotFoundError(f"vendored config {repo}/{rel} is neither in this copy nor fetched into {cache_dir()}: "
                                f"run fetch() (ci_shard.py fetch-configs) first")
    if len(data) != f["size"] or hashlib.sha256(data).hexdigest() != f["sha256"]:
        raise RuntimeError(f"vendored config {repo}/{rel}: content does not match manifest.json (edited by hand?)")
    return data


def materialize(repo: str, dst: Path) -> Path:
    """Write the vendored snapshot of ``repo`` to ``dst`` (atomic; skipped when ``dst`` already holds this
    snapshot). Raises KeyError when ``repo`` is not vendored in this copy."""
    e = entry(repo)
    if e is None:
        raise KeyError(repo)
    dst = Path(dst)
    marker = dst / ".cfg_complete"
    fp = fingerprint(repo)
    if marker.exists() and marker.read_text().strip() == f"vendored {fp}":
        return dst
    tmp = dst.with_name(f"{dst.name}.tmp{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors = True)
    for rel, f in sorted(e["files"].items()):
        p = tmp / rel
        p.parent.mkdir(parents = True, exist_ok = True)
        p.write_bytes(_read(repo, rel, f))
    (tmp / ".cfg_complete").write_text(f"vendored {fp}\n")
    old = dst.with_name(f"{dst.name}.old{os.getpid()}")
    if dst.exists():
        dst.rename(old)
    try:
        tmp.rename(dst)
    except OSError:   # another process materialized it first: keep theirs if it is this snapshot
        shutil.rmtree(tmp, ignore_errors = True)
        if not (marker.exists() and marker.read_text().strip() == f"vendored {fp}"):
            raise
    shutil.rmtree(old, ignore_errors = True)
    return dst


def _url(repo: str, rev: str, rel: str) -> str:
    import urllib.parse
    return f"https://huggingface.co/{repo}/resolve/{rev}/{urllib.parse.quote(rel)}"


def fetch(repos: list, workers: int = 8, retries: int = 4, log = print) -> dict:
    """Download every file of ``repos`` that this copy does not carry, anonymously over HTTPS from the pinned public
    revision, into cache_dir() by sha256 (each file checked; a mismatch is never written). {repo: [errors]} for the
    repos with a failure (empty dict: all good). No token is sent even when HF_TOKEN is set."""
    import concurrent.futures as cf
    import urllib.request
    cache = cache_dir()
    cache.mkdir(parents = True, exist_ok = True)
    jobs, errs = {}, {}
    for repo in repos:
        e = manifest()["repos"].get(repo)
        if not e or not e.get("files"):
            errs.setdefault(repo, []).append("not in this copy's manifest")
            continue
        if _local(repo, e):
            continue
        if not e.get("revision"):
            errs.setdefault(repo, []).append("no pinned revision (gated or never pinned): cannot fetch")
            continue
        for rel, f in e["files"].items():
            if not (cache / f["sha256"]).exists():
                jobs.setdefault(f["sha256"], (repo, e["revision"], rel, f))

    def get(job):
        repo, rev, rel, f = job
        err = None
        for attempt in range(retries):
            try:
                req = urllib.request.Request(_url(repo, rev, rel), headers = {"User-Agent": "dmini-ci"})
                with urllib.request.urlopen(req, timeout = 60) as r:
                    data = r.read()
                if len(data) != f["size"] or hashlib.sha256(data).hexdigest() != f["sha256"]:
                    raise ValueError(f"sha256 mismatch ({len(data)} bytes)")
                tmp = cache / f".{f['sha256']}.tmp{os.getpid()}"
                tmp.write_bytes(data)
                tmp.rename(cache / f["sha256"])
                return repo, None, len(data)
            except Exception as e:  # noqa: BLE001
                err = f"{rel}@{rev[:10]}: {type(e).__name__}: {str(e)[:160]}"
                time.sleep(2 * (attempt + 1))
        return repo, err, 0

    t0 = time.time()
    nbytes = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        for repo, err, n in ex.map(get, jobs.values()):
            nbytes += n
            if err:
                errs.setdefault(repo, []).append(err)
    log(f"[configs] {len(jobs)} file(s) fetched ({nbytes / 2**20:.1f} MiB) in {time.time() - t0:.1f} s for "
        f"{len(repos)} repo(s) into {cache}; failures: {sum(len(v) for v in errs.values())}")
    return errs
