# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Hardlinks weights by real name for audio.cpp's extension check; real-file caches skip this except on Windows."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Optional

from core.inference.audio_cpp_models import AudioCppModel, RepoFile, snapshot_dirs
from core.inference.audio_cpp_voices import SPEAKER_FILE_SUFFIX
from loggers import get_logger

logger = get_logger(__name__)

_LINK_FARM_DIRNAME = "unsloth-audiocpp-links"
# Records which repo files a farm entry mirrors, so pruning needs no catalog.
_SOURCE_MARKER = ".unsloth-source.json"
# The Windows audiocpp_server cannot open longer model paths, even with the long-path prefix.
_WINDOWS_MAX_MODEL_PATH = 259


def _hub_cache() -> Path:
    from utils.hf_cache_settings import active_hf_hub_cache
    return Path(active_hf_hub_cache())


def _file_complete(path: Path, size: int = 0) -> bool:
    try:
        if not path.is_file():
            return False
        actual = path.stat().st_size
        return actual > 0 and (size <= 0 or actual == size)
    except OSError:
        return False


def is_voice(path: str) -> bool:
    return path.endswith(SPEAKER_FILE_SUFFIX)


def _needed(model: AudioCppModel) -> list[RepoFile]:
    return [f for f in model.variant.files if not is_voice(f.path)]


def _voice_path(f: RepoFile, snapshots: list[Path]) -> Optional[Path]:
    return next((s / f.path for s in snapshots if _file_complete(s / f.path, f.size)), None)


def _find(model: AudioCppModel, hub_cache: Path) -> Optional[tuple[Path, dict[str, Path]]]:
    if model.local_path:
        path = Path(model.local_path)
        return (path.parent, {model.local_path: path}) if _file_complete(path) else None
    snapshots = snapshot_dirs(model.repo_id, hub_cache)
    for snapshot in snapshots:
        found = {f.path: snapshot / f.path for f in _needed(model)}
        if not all(_file_complete(found[f.path], f.size) for f in _needed(model)):
            continue
        for f in model.variant.files:
            if is_voice(f.path) and (path := _voice_path(f, [snapshot, *snapshots])):
                found[f.path] = path
        return snapshot, found
    return None


def cached_files(model: AudioCppModel, *, hub_cache: Optional[Path] = None) -> Optional[list[Path]]:
    root = hub_cache if hub_cache is not None else _hub_cache()
    try:
        found = _find(model, root)
    except OSError:
        return None
    return list(found[1].values()) if found else None


def with_voices_here(model: AudioCppModel) -> AudioCppModel:
    absent = {path for path, _size in missing_files(model) if is_voice(path)}
    if sys.platform == "win32" and not model.local_path:
        # The runtime opens a voice by path too: one too long to open is left out, not the model.
        farm = _link_farm_root(_hub_cache()) / model.key
        absent |= {
            f.path
            for f in model.variant.files
            if is_voice(f.path)
            and len(str(farm / _relative(model, f.path))) > _WINDOWS_MAX_MODEL_PATH
        }
    if not absent:
        return model
    files = tuple(f for f in model.variant.files if f.path not in absent)
    return model.with_variant(replace(model.variant, files = files))


def is_downloaded(model: AudioCppModel) -> bool:
    try:
        return cached_files(model) is not None
    except Exception:  # noqa: BLE001 - a probe never fails its caller
        return False


def file_for(model: AudioCppModel, workflow: str) -> AudioCppModel:
    """The downloaded file of the model's repo that runs the workflow, or the model itself."""
    if workflow in model.workflows:
        return model
    files = (model.with_variant(variant) for variant in model.variants)
    return next((m for m in files if workflow in m.workflows and is_downloaded(m)), model)


def downloaded_tools(model: AudioCppModel) -> dict[str, str]:
    from core.inference.audio_cpp_models import resolve
    def ready(row):
        if not is_downloaded(row):
            return ()
        for companion in row.companions:
            codec = resolve(companion.id, companion.variant, network = False)
            if codec is None or not is_downloaded(codec):
                return ()
        return with_voices_here(row).tools if row.voice_files else row.tools

    return model.tools_among(ready)


def missing_files(
    model: AudioCppModel, *, hub_cache: Optional[Path] = None
) -> list[tuple[str, int]]:
    if model.local_path:
        return []
    root = hub_cache if hub_cache is not None else _hub_cache()
    snapshots = snapshot_dirs(model.repo_id, root)
    voices = [
        (f.path, f.size)
        for f in model.variant.files
        if is_voice(f.path) and _voice_path(f, snapshots) is None
    ]
    first: Optional[list[tuple[str, int]]] = None
    for snapshot in snapshots:
        missing = [
            (f.path, f.size)
            for f in _needed(model)
            if not _file_complete(snapshot / f.path, f.size)
        ]
        if not missing:
            return voices
        if first is None:
            first = missing
    # Measured on refs/main, where unpinned downloads land, not the snapshot with fewest misses.
    return (first if first is not None else [(f.path, f.size) for f in _needed(model)]) + voices


def _relative(model: AudioCppModel, repo_path: str) -> Path:
    path = repo_path.replace("\\", "/")
    root = model.variant.root.strip("/")
    prefix = f"{root}/" if root else (f"{model.folder}/" if model.folder else "")
    if prefix and path.startswith(prefix):
        path = path[len(prefix) :]
    elif root:
        # The runtime reads a package's files beside its primary GGUF, so none may sit outside the root.
        from core.inference.audio_cpp_server import AudioCppUnavailableError
        raise AudioCppUnavailableError(f"Refusing the model file path {repo_path!r}.")
    parts = path.split("/")
    # Repo file names are untrusted: "embeddings/..\\..\\x" would land outside the farm.
    if any(p in ("", ".", "..") or ":" in p for p in parts):
        from core.inference.audio_cpp_server import AudioCppUnavailableError
        raise AudioCppUnavailableError(f"Refusing the model file path {repo_path!r}.")
    return Path(*parts)


def _served_path(model: AudioCppModel, farm: Path) -> Path:
    return farm if model.is_package else farm / _relative(model, model.variant.primary)


def materialize(model: AudioCppModel, *, hub_cache: Optional[Path] = None) -> str:
    root = hub_cache if hub_cache is not None else _hub_cache()
    found = _find(model, root)
    if found is None:
        raise FileNotFoundError(f"{model.display_name} ({model.variant.key}) is not downloaded.")
    snapshot, files = found
    windows = sys.platform == "win32"
    if model.local_path:
        problem = served_path_problem(model, hub_cache = root)
        if problem:
            from core.inference.audio_cpp_server import AudioCppUnavailableError
            raise AudioCppUnavailableError(problem)
        return str(files[model.local_path])
    beside = all(path == snapshot / name for name, path in files.items())
    if not windows and beside and not any(p.is_symlink() for p in files.values()):
        root = model.variant.root or model.folder
        base = snapshot / root if root else snapshot
        return str(base if model.is_package else snapshot / model.variant.primary)
    prune_link_farm(root)
    # Files keep their layout: PocketTTS reads embeddings/ beside its GGUF.
    farm_root = _link_farm_root(root)
    if _is_link(farm_root):
        _unlink_link(farm_root)
    farm = farm_root / model.key
    problem = served_path_problem(model, hub_cache = root)
    if problem:
        from core.inference.audio_cpp_server import AudioCppUnavailableError
        raise AudioCppUnavailableError(problem)
    for name, src in files.items():
        rel = _relative(model, name)
        dst = farm / rel
        blob = Path(os.path.realpath(src))
        # A link planted anywhere between the farm and the file would take the write elsewhere.
        for parent in [dst.parent, *dst.parent.parents]:
            if parent == farm_root.parent:
                break
            if _is_link(parent):
                _unlink_link(parent)
        if _already_materialized(dst, blob):
            continue
        try:
            dst.parent.mkdir(parents = True, exist_ok = True)
        except OSError as exc:
            from core.inference.audio_cpp_server import AudioCppUnavailableError
            raise AudioCppUnavailableError(
                f"The audio runtime needs a writable folder beside the Hugging Face cache ({farm_root}): "
                f"{exc}. Move the Hugging Face cache in Settings."
            ) from exc
        # Unique per call: concurrent first loads must not unlink each other's file.
        tmp = dst.with_name(f"{dst.name}.unsloth-tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
        try:
            try:
                os.link(blob, tmp)
            except OSError as exc:
                logger.info("audio.cpp: hardlink failed for %s (%s); copying", rel, exc)
                shutil.copyfile(blob, tmp)
                shutil.copystat(blob, tmp)
            os.replace(tmp, dst)
        finally:
            tmp.unlink(missing_ok = True)
    try:
        (farm / _SOURCE_MARKER).write_text(
            json.dumps(
                {
                    "repo_id": model.repo_id,
                    "files": [[f.path, f.size] for f in _needed(model)],
                }
            ),
            encoding = "utf-8",
        )
    except OSError as exc:
        logger.debug("audio.cpp: could not record the farm entry's source: %s", exc)
    return str(_served_path(model, farm))


def served_path_problem(model: AudioCppModel, *, hub_cache: Optional[Path] = None) -> Optional[str]:
    if sys.platform != "win32":
        return None
    if model.local_path:
        longest = Path(model.local_path)
    else:
        root = hub_cache if hub_cache is not None else _hub_cache()
        farm = _link_farm_root(root) / model.key
        longest = max(
            (farm / _relative(model, f.path) for f in _needed(model)),
            key = lambda p: len(str(p)),
            default = _served_path(model, farm),
        )
    if len(str(longest)) <= _WINDOWS_MAX_MODEL_PATH:
        return None
    return (
        f"The path the audio runtime would load {model.display_name} from is {len(str(longest))} "
        f"characters, over the {_WINDOWS_MAX_MODEL_PATH} Windows allows. Move the Hugging Face cache "
        "to a shorter path in Settings and download the model again."
    )


def _link_farm_root(hub_cache: Path) -> Path:
    return hub_cache.parent / _LINK_FARM_DIRNAME


def _already_materialized(dst: Path, blob: Path) -> bool:
    try:
        if not dst.is_file():
            return False
        if os.path.samefile(dst, blob):
            return True
        a, b = dst.stat(), blob.stat()
        return a.st_size == b.st_size and int(a.st_mtime) == int(b.st_mtime)
    except OSError:
        return False


def _source_still_cached(model_dir: Path, hub_cache: Path) -> bool:
    try:
        source = json.loads((model_dir / _SOURCE_MARKER).read_text(encoding = "utf-8"))
        repo_id = str(source["repo_id"])
        files = [(str(path), int(size)) for path, size in source["files"]]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    if not files:
        return False
    for snapshot in snapshot_dirs(repo_id, hub_cache):
        if all(_file_complete(snapshot / path, size) for path, size in files):
            return True
    return False


def prune_link_farm(hub_cache: Optional[Path] = None) -> int:
    """Drops entries with no source record or whose model left the cache (hardlinks hold disk). Never raises."""
    removed = 0
    try:
        root = hub_cache if hub_cache is not None else _hub_cache()
        farm = _link_farm_root(root)
        if _is_link(farm) or not farm.is_dir():
            return 0
        for model_dir in list(farm.iterdir()):
            if _is_link(model_dir):
                _unlink_link(model_dir)
                continue
            if not model_dir.is_dir():
                continue
            keep = _source_still_cached(model_dir, root)
            if not keep and not (model_dir / _SOURCE_MARKER).exists():
                # A materialize in flight writes its marker last.
                try:
                    if time.time() - model_dir.stat().st_mtime < 3600:
                        keep = True
                except OSError:
                    pass
            files, dirs = _walk_no_links(model_dir)
            for path in files:
                try:
                    stale_tmp = (
                        ".unsloth-tmp" in path.name and time.time() - path.stat().st_mtime > 3600
                    )
                    if not keep or stale_tmp:
                        path.unlink()
                        removed += 1
                except OSError:
                    continue
            if keep:
                # A kept model's empty folders may be ones a concurrent materialize has just made.
                continue
            for directory in sorted([*dirs, model_dir], key = lambda p: -len(p.parts)):
                try:
                    directory.rmdir()
                except OSError:
                    pass
    except Exception as exc:  # noqa: BLE001 - housekeeping never fails a load or delete
        logger.debug("audio.cpp: link farm prune failed: %s", exc)
    return removed


def _is_link(path: Path) -> bool:
    """A symlink or Windows junction, which the farm must never traverse or write through."""
    try:
        if path.is_symlink():
            return True
        attrs = getattr(os.lstat(path), "st_file_attributes", 0)
        return bool(attrs & getattr(os, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)) if attrs else False
    except OSError:
        return False


def _unlink_link(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        try:
            os.rmdir(path)
        except OSError:
            pass


def _walk_no_links(top: Path) -> tuple[list[Path], list[Path]]:
    files: list[Path] = []
    dirs: list[Path] = []
    pending = [top]
    while pending:
        try:
            entries = list(pending.pop().iterdir())
        except OSError:
            continue
        for entry in entries:
            if _is_link(entry):
                _unlink_link(entry)
            elif entry.is_dir():
                dirs.append(entry)
                pending.append(entry)
            elif entry.is_file():
                files.append(entry)
    return files, dirs
