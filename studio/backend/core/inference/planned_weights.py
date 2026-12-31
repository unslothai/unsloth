# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A load's own checks read a folder of weights. This gives them one before the download: headers without the data."""

from __future__ import annotations

import contextlib
import os
import re
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Iterator, NamedTuple, Optional

from . import diffusion_component_sizes as sizes, diffusion_prequant_cache as quant_cache

READ_SECONDS = 20.0
_WORKERS = 32
_KEPT = 256
_LOCK = threading.Lock()
_READ: OrderedDict[tuple, bytes] = OrderedDict()


# These names become paths here: one folder deep, as from_pretrained reads them, and none that leaves the folder.
_NAME = re.compile(r"\w[\w.-]*(/\w[\w.-]*)?", re.ASCII)
_SHA256 = re.compile(r"[0-9a-f]{64}")


class PlannedFile(NamedTuple):
    name: str
    size: int
    sha256: Optional[str] = None


def _wanted(files: Iterable[PlannedFile]) -> list[PlannedFile]:
    """The configs, and what tells the size of each part with weights."""
    files = [f for f in files if _NAME.fullmatch(f.name)]
    folders = {f.name.split("/")[0] for f in files if "/" in f.name and _is_weight(f.name)}
    return [
        f
        for f in files
        if f.name == "model_index.json"
        or f.name.endswith("/config.json")
        or (f.name.split("/")[0] in folders and f.name.endswith((".safetensors", ".index.json")))
    ]


def _is_weight(name: str) -> bool:
    return name.endswith(".safetensors")


def _read(
    repo: str,
    revision: str,
    file: PlannedFile,
    token: Any,
    cache_dir: Optional[str],
    deadline: float,
) -> bytes:
    local = quant_cache._local_file(repo, file.name, cache_dir, revision)
    if local is not None:
        data = (
            quant_cache.read_header_bytes(local)
            if _is_weight(file.name)
            else Path(local).read_bytes()
        )
    elif _is_weight(file.name):
        data = sizes.hub_header_bytes(repo, file.name, revision, token, file.size, deadline)
    else:
        from huggingface_hub import hf_hub_url
        from huggingface_hub.utils import build_hf_headers, get_session
        data = sizes._fetch_capped_text(
            get_session(),
            hf_hub_url(repo, file.name, revision = revision),
            dict(build_hf_headers(token = token)),
            max(1.0, deadline - time.monotonic()),
            deadline,
        ).encode("utf-8")
    if data is None:
        raise OSError(f"{file.name} has no readable header")
    return data


def _contents(
    repo: str, revision: str, files: list[PlannedFile], token: Any, cache_dir: Optional[str]
) -> dict[str, bytes]:
    deadline = time.monotonic() + READ_SECONDS

    def one(file: PlannedFile) -> bytes:
        key = (repo.lower(), revision, file.name)
        with _LOCK:
            if key in _READ:
                _READ.move_to_end(key)
                return _READ[key]
        data = _read(repo, revision, file, token, cache_dir, deadline)
        with _LOCK:
            _READ[key] = data
            while len(_READ) > _KEPT:
                _READ.popitem(last = False)
        return data

    with ThreadPoolExecutor(_WORKERS, thread_name_prefix = "planned-weights") as pool:
        return dict(zip([f.name for f in files], pool.map(one, files)))


def _write(root: Path, file: PlannedFile, data: bytes, here: bool) -> None:
    path = root / "files" / file.name
    path.parent.mkdir(parents = True, exist_ok = True)
    if _is_weight(file.name) and _SHA256.fullmatch(file.sha256 or ""):
        # As in the Hub cache: the cast cache knows a file by the name of its blob.
        blob = root / "blobs" / file.sha256
        blob.parent.mkdir(exist_ok = True)
        blob.write_bytes(data)
        try:
            os.symlink(blob, path)
            return
        except OSError:
            # Windows without symlinks: there a cast knows its file by date, so only a file that is here can have one.
            if here:
                raise
    path.write_bytes(data)


@contextlib.contextmanager
def header_folder(
    repo: str,
    revision: Optional[str],
    files: Iterable[PlannedFile],
    *,
    token: Any = None,
    cache_dir: Optional[str] = None,
) -> Iterator[str]:
    """Raises when a file cannot be read, or where a cast of these weights could be here unseen."""
    if not revision:
        raise ValueError("no commit to read")
    files = _wanted(files)
    contents = _contents(repo, revision, files, token, cache_dir)
    with tempfile.TemporaryDirectory(prefix = "unsloth-headers-") as tmp:
        for file in files:
            here = quant_cache._local_file(repo, file.name, cache_dir, revision) is not None
            _write(Path(tmp), file, contents[file.name], here)
        yield str(Path(tmp) / "files")
