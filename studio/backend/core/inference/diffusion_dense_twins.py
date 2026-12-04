# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Dense component folders that hold the same tensors in two repos, so a load reads the cached copy instead of
downloading the second one.

Qwen-Image-2.1 and Qwen-Image-2.1-Turbo ship the same Qwen3-VL 8B text encoder: 750 tensors, 17,534,247,392 bytes,
as four shards in one repo and one file in the other (only the shard layout and ``config.json``'s
``transformers_version`` differ). A load whose own ``text_encoder/`` weights are not cached reads the twin's cached
files, with its own ``config.json``. The twin's files are only taken when they are exactly the listed ones: each file's
size, plus its LFS sha256 when the cache keeps blobs (else the safetensors headers' tensor digest). Nothing is linked
or copied, so offline loads and Windows caches without symlinks behave the same.
``UNSLOTH_DIFFUSION_DENSE_TWINS=0`` turns it off.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

DENSE_TWINS_ENV = "UNSLOTH_DIFFUSION_DENSE_TWINS"


@dataclass(frozen = True)
class TwinCopy:
    """One stored copy: the repos that hold it byte-identically (upstream and mirror) and its weight files."""

    repos: tuple[str, ...]
    # (name inside the component folder, size, LFS sha256, Xet file hash): huggingface_hub names a cached blob by
    # the first before 1.x and by the second from 1.x (``<cache>/blobs/<2 hex>/<hash>``)
    files: tuple[tuple[str, int, str, str], ...]
    index: Optional[str] = None


@dataclass(frozen = True)
class TwinGroup:
    component: str
    # sha256 over the sorted (name, dtype, shape, nbytes) rows of every tensor, equal for every copy
    tensor_digest: str
    copies: tuple[TwinCopy, ...]


_QWEN21_TE = TwinGroup(
    component = "text_encoder",
    tensor_digest = "7aff342e6de5fe99697e4f885c694042ef145ebf40c270086d4e0d30ed79554e",
    copies = (
        TwinCopy(
            repos = ("Qwen/Qwen-Image-2.1", "unsloth/Qwen-Image-2.1"),
            files = (
                (
                    "model-00001-of-00004.safetensors",
                    4998056552,
                    "dde00291b5f7fb92013895310a3da0ddba78674df9f10d505d375243dc01fc6f",
                    "b084d33909ab635a3d94810bb7076bce2f9ac4e1d763df6a53ac8034c31fc930",
                ),
                (
                    "model-00002-of-00004.safetensors",
                    4915962464,
                    "9047faccc0a6d98496a52d55f27be1c94a9c259d1e283fbea0128d054a948d42",
                    "5f45ed80ac4d9d5bff9f9fce29fcc05fdfb859bc701180c97a1b1a12768883cd",
                ),
                (
                    "model-00003-of-00004.safetensors",
                    4915962496,
                    "8c54187654c0176b73ae73785bf791dc9a14c9df7fb4310083a09d42048cb57e",
                    "3e72c3c4e3880fb535950ba95c61ca175ff6771aeddedb5a039a200bd7671240",
                ),
                (
                    "model-00004-of-00004.safetensors",
                    2704357976,
                    "5311532aaaeae3259eb6a7b2c600636be1159adf7ded35f53579f7d0e7d43cdd",
                    "3dfa9e4d464463af2f67570930c1bdceefaa9a3e2a846d4226a278668f086608",
                ),
            ),
            index = "model.safetensors.index.json",
        ),
        TwinCopy(
            repos = ("Qwen/Qwen-Image-2.1-Turbo", "unsloth/Qwen-Image-2.1-Turbo-FP8"),
            files = (
                (
                    "model.safetensors",
                    17534340584,
                    "a1eee8233f3063466dd3b06e857b0a2cf13a77c543908374771d51a546beb2e0",
                    "7ea4519839c2c16e21cb0fe44b45e93ff858bfdf84fdf0e0e99137712534e875",
                ),
            ),
        ),
    ),
)

TWIN_GROUPS: tuple[TwinGroup, ...] = (_QWEN21_TE,)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SNAPSHOT_RE = re.compile(r"models--(?P<repo>[^/\\]+)[/\\]snapshots[/\\][^/\\]+[/\\]?$")


def dense_twins_enabled() -> bool:
    return os.environ.get(DENSE_TWINS_ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def _repo_of(source: Any) -> Optional[str]:
    """The repo id of a Hub id or of a Hub cache snapshot folder; None for any other local folder."""
    text = str(source or "")
    if not text:
        return None
    match = _SNAPSHOT_RE.search(text.replace("\\", "/") + "/") if os.path.isdir(text) else None
    if match:
        return match.group("repo").replace("--", "/")
    if os.path.isdir(text) or text.count("/") != 1:
        return None
    return text


def _find(repo: Optional[str], component: str) -> Optional[tuple[TwinGroup, TwinCopy]]:
    if not repo:
        return None
    key = repo.lower()
    for group in TWIN_GROUPS:
        if group.component != component:
            continue
        for copy in group.copies:
            if key in (r.lower() for r in copy.repos):
                return group, copy
    return None


def _cache_roots() -> tuple[Optional[str], ...]:
    roots: list[Optional[str]] = []
    try:
        from utils.hf_cache_settings import active_hf_hub_cache
        roots.append(active_hf_hub_cache())
    except Exception:  # noqa: BLE001 - outside Studio: huggingface_hub's own root only
        pass
    roots.append(None)
    return tuple(dict.fromkeys(roots))


def _cached_file(repo: str, rfilename: str, root: Optional[str]) -> Optional[str]:
    """``rfilename`` of ``repo`` in the cache at ``root``: the snapshot ``refs/main`` names, else any snapshot that
    holds it (newest first; a load pinned to a commit leaves no ``refs/main``)."""
    try:
        from huggingface_hub import try_to_load_from_cache
        hit = try_to_load_from_cache(repo, rfilename, cache_dir = root)
    except Exception:  # noqa: BLE001 - not cached there
        hit = None
    if isinstance(hit, str) and os.path.isfile(hit):
        return hit
    try:
        if root is None:
            from huggingface_hub import constants
            root = constants.HF_HUB_CACHE
        snapshots = Path(str(root)) / f"models--{repo.replace('/', '--')}" / "snapshots"
        found = [s / rfilename for s in snapshots.iterdir() if (s / rfilename).is_file()]
    except OSError:
        return None
    if not found:
        return None
    return str(max(found, key = lambda p: p.stat().st_mtime))


def tensor_digest(paths: Iterable[Any]) -> Optional[str]:
    """sha256 over the sorted (name, dtype, shape, nbytes) rows of every tensor in ``paths``; None if unreadable."""
    from .diffusion_component_sizes import read_safetensors_header, tensor_entries

    rows: list[list[Any]] = []
    for path in paths:
        header = read_safetensors_header(path)
        if header is None:
            return None
        for name, meta in tensor_entries(header):
            start, end = (meta.get("data_offsets") or (0, 0))[:2]
            rows.append(
                [name, meta.get("dtype"), list(meta.get("shape") or []), int(end) - int(start)]
            )
    rows.sort()
    return hashlib.sha256(json.dumps(rows, separators = (",", ":")).encode()).hexdigest()


def _verified(group: TwinGroup, copy: TwinCopy, paths: list[str]) -> bool:
    """Sizes always; the blob name where the cache keeps blobs (LFS sha256 or Xet hash), else the tensor digest."""
    unhashed = False
    for path, (_name, size, sha, xet) in zip(paths, copy.files):
        try:
            if os.path.getsize(path) != size:
                return False
            blob = os.path.basename(os.path.realpath(path))
        except OSError:
            return False
        if _SHA256_RE.match(blob):
            if blob not in (sha, xet):
                return False
        else:
            # A cache without symlinks keeps the file under its own name.
            unhashed = True
    return not unhashed or tensor_digest(paths) == group.tensor_digest


def _cached_copy_folder(group: TwinGroup, copy: TwinCopy) -> Optional[str]:
    names = [f"{group.component}/{name}" for name, _s, _h, _x in copy.files]
    if copy.index:
        names.append(f"{group.component}/{copy.index}")
    for repo in copy.repos:
        for root in _cache_roots():
            paths = [_cached_file(repo, name, root) for name in names]
            if any(p is None for p in paths):
                continue
            weights = [str(p) for p in paths[: len(copy.files)]]
            # One snapshot folder (a half-updated ref could mix revisions).
            if len({os.path.dirname(p) for p in paths}) != 1:
                continue
            if _verified(group, copy, weights):
                return os.path.dirname(weights[0])
    return None


def _own_weights_present(source: Any, repo: str, component: str) -> bool:
    """Whether the load's own folder holds any weight file of ``component`` (whatever the repo ships now)."""
    folders: list[Path] = []
    if os.path.isdir(str(source)):
        folders.append(Path(str(source)) / component)
    else:
        for root in _cache_roots():
            hit = _cached_file(repo, "model_index.json", root)
            if hit is not None:
                folders.append(Path(hit).parent / component)
    for folder in folders:
        try:
            if any(p.suffix in (".safetensors", ".bin") for p in folder.iterdir() if p.is_file()):
                return True
        except OSError:
            continue
    return False


def dense_twin_folder(source: Any, component: str) -> Optional[str]:
    """The cached twin ``component`` folder ``source`` (a Hub id or its cache snapshot) can read instead of its own,
    or None: not a twin, its own weights are on disk, or no verified twin is cached."""
    if not dense_twins_enabled():
        return None
    repo = _repo_of(source)
    found = _find(repo, component)
    if found is None:
        return None
    group, own = found
    if _own_weights_present(source, str(repo), component):
        return None
    for copy in group.copies:
        if copy is own:
            continue
        folder = _cached_copy_folder(group, copy)
        if folder is not None:
            return folder
    return None


def twin_plan_drop(
    repo: str, listed: dict[str, tuple[int, Optional[str]]], components: Iterable[str]
) -> tuple[dict[str, str], list[str]]:
    """``listed`` maps the files a load would fetch from ``repo`` to (size, blob key). For each component whose listed
    weight files are exactly the pinned copy for ``repo`` (names, sizes and sha256) and whose twin is cached and
    verified, returns ``({component: twin folder}, [files to leave out])``. Config files stay listed."""
    if not dense_twins_enabled():
        return {}, []
    folders: dict[str, str] = {}
    dropped: list[str] = []
    for component in components:
        found = _find(repo, component)
        if found is None:
            continue
        group, own = found
        prefix = f"{component}/"
        weights = {
            name[len(prefix) :]: meta
            for name, meta in listed.items()
            if name.startswith(prefix) and name.endswith((".safetensors", ".bin"))
        }
        pinned = {name: (size, sha) for name, size, sha, _xet in own.files}
        if set(weights) != set(pinned):
            continue
        if any(
            int(weights[n][0] or 0) != pinned[n][0]
            or (weights[n][1] or pinned[n][1]) != pinned[n][1]
            for n in pinned
        ):
            continue
        # Already cached: nothing to save.
        if _cached_copy_folder(group, own) is not None:
            continue
        twin = None
        for copy in group.copies:
            if copy is not own:
                twin = _cached_copy_folder(group, copy)
                if twin is not None:
                    break
        if twin is None:
            continue
        folders[component] = twin
        dropped.extend(prefix + n for n in pinned)
        if own.index and prefix + own.index in listed:
            dropped.append(prefix + own.index)
    return folders, dropped


def load_twin_component(
    folder: str, component: str, *, config_dir: Optional[str], class_spec: Any, dtype: Any
) -> Any:
    """Load ``component`` from the twin's weight ``folder`` with the load's own config (``config_dir``) when it has
    one, the way diffusers loads a transformers component."""
    import importlib

    library, class_name = class_spec[0], class_spec[1]
    cls = getattr(importlib.import_module(str(library)), str(class_name))
    kwargs: dict[str, Any] = {
        "low_cpu_mem_usage": True,
        "use_safetensors": True,
        "local_files_only": True,
    }
    if config_dir and os.path.isfile(os.path.join(config_dir, "config.json")):
        config_cls = getattr(cls, "config_class", None)
        if config_cls is not None:
            kwargs["config"] = config_cls.from_pretrained(config_dir)
    if str(library) == "transformers":
        import transformers
        from packaging import version
        key = (
            "dtype"
            if version.parse(transformers.__version__) >= version.parse("4.56.0")
            else "torch_dtype"
        )
    else:
        key = "torch_dtype"
    kwargs[key] = dtype
    return cls.from_pretrained(folder, **kwargs)


def dense_twin_pipe_kwargs(
    source: Any,
    *,
    dtype: Any,
    components: Iterable[str] = ("text_encoder",),
    supplied: Iterable[str] = (),
    logger: Any = None,
) -> dict[str, Any]:
    """``{component: module}`` read from a cached twin for each component of ``source`` whose own weights are not on
    disk; empty otherwise. A failure leaves the component to the normal load (which downloads it)."""
    out: dict[str, Any] = {}
    skip = set(supplied)
    for component in components:
        if component in skip:
            continue
        try:
            folder = dense_twin_folder(source, component)
            if folder is None:
                continue
            spec = _class_spec(source, folder, component)
            if spec is None:
                continue
            own_dir = _source_dir(source)
            config_dir = os.path.join(own_dir, component) if own_dir else None
            out[component] = load_twin_component(
                folder, component, config_dir = config_dir, class_spec = spec, dtype = dtype
            )
            if logger is not None:
                logger.info(
                    "diffusion.dense_twins: %s for %s read from the identical cached copy %s (no second download)",
                    component,
                    source,
                    folder,
                )
        except Exception as exc:  # noqa: BLE001 - an optimisation: the normal load still runs
            if logger is not None:
                logger.warning(
                    "diffusion.dense_twins: could not read %s for %s from its cached twin (%r); loading it normally",
                    component,
                    source,
                    exc,
                )
    return out


def _class_spec(source: Any, folder: str, component: str) -> Optional[tuple[str, str]]:
    candidates = []
    own_dir = _source_dir(source)
    if own_dir:
        candidates.append(os.path.join(own_dir, "model_index.json"))
    # The twin's snapshot root: <snapshot>/<component>/
    candidates.append(os.path.join(os.path.dirname(folder), "model_index.json"))
    for path in candidates:
        try:
            with open(path, encoding = "utf-8") as fh:
                spec = json.load(fh).get(component)
        except (OSError, ValueError):
            continue
        if isinstance(spec, list) and len(spec) >= 2 and all(isinstance(s, str) for s in spec[:2]):
            return spec[0], spec[1]
    return None


def _source_dir(source: Any) -> Optional[str]:
    """``source`` itself when it is a folder, else its cached snapshot (the one holding ``model_index.json``)."""
    if os.path.isdir(str(source)):
        return str(source)
    repo = _repo_of(source)
    for root in _cache_roots() if repo else ():
        hit = _cached_file(str(repo), "model_index.json", root)
        if hit is not None:
            return os.path.dirname(hit)
    return None
