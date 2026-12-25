# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Resolve the model and its dependencies before changing any files."""

from __future__ import annotations

import filecmp
import json
import os
import stat
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Optional

from fastapi import HTTPException
from hub.schemas.inventory import LocalModelInfo
from hub.services.models import move_cache
from hub.services.models.move_storage import (
    _identity,
    _is_dir_if_present,
    _is_reparse_link,
    _raise_walk_error,
    _reject_protected_or_invalid_target,
)
from utils.models.model_config import (
    _detect_split_quant_root_mmproj,
    _is_mmproj,
    _local_gguf_companion_search_root,
    colocated_split_shards,
    detect_gguf_model,
    detect_mmproj_file,
)


@dataclass(frozen = True)
class MovePlan:
    kind: Literal["hf_cache", "dir", "files"]
    primary_source: Path
    transfers: tuple[tuple[Path, Path], ...]
    same_device: bool
    # Shared dependencies stay at the source. Retired entries reuse identical files.
    companion_copies: tuple[tuple[Path, Path], ...] = ()
    retired: tuple[tuple[Path, Path], ...] = ()
    reused: tuple[tuple[Path, Path], ...] = ()

    @property
    def primary_destination(self) -> Path:
        return dict(self.transfers)[self.primary_source]

    @property
    def sources(self) -> tuple[Path, ...]:
        return tuple(src for src, _ in self.transfers)

    @property
    def reserved_paths(self) -> tuple[Path, ...]:
        return tuple(
            path
            for pair in (*self.transfers, *self.companion_copies, *self.retired, *self.reused)
            for path in pair
        )


def _files_identical(path_a: Path, path_b: Path) -> bool:
    try:
        if _is_reparse_link(path_a) or _is_reparse_link(path_b):
            return False
        st_a = path_a.stat()
        st_b = path_b.stat()
    except OSError:
        return False
    if not stat.S_ISREG(st_a.st_mode) or not stat.S_ISREG(st_b.st_mode):
        return False
    if st_a.st_dev == st_b.st_dev and st_a.st_ino == st_b.st_ino:
        return True
    if st_a.st_size != st_b.st_size:
        return False
    try:
        return filecmp.cmp(str(path_a), str(path_b), shallow = False)
    except OSError:
        return False


def _companion_used_by_sibling_gguf(companion: Path, moving_sources: tuple[Path, ...]) -> bool:
    moving_ids = {_identity(src) for src in moving_sources}
    comp_id = _identity(companion)
    try:
        entries = list(companion.parent.iterdir())
    except OSError:
        return True
    for entry in entries:
        try:
            if _is_dir_if_present(entry):
                weight = detect_gguf_model(str(entry))
                if weight:
                    detected = _projector_entry(entry, weight)
                    if detected and _identity(detected) == comp_id:
                        return True
                continue
            if entry.suffix.lower() != ".gguf":
                continue
        except OSError:
            return True
        if _identity(entry) in moving_ids or _is_mmproj(entry.name):
            continue
        try:
            detected = detect_mmproj_file(str(entry))
        except Exception:  # noqa: BLE001 -- fail closed when sibling inspection errors
            return True
        if detected and _identity(detected) == comp_id:
            return True
    return False


def _projector_entry(selected: Path, weight: str) -> Optional[str]:
    root = _local_gguf_companion_search_root(str(selected), weight)
    return detect_mmproj_file(
        weight, search_root = root, preserve_entry = True
    ) or _detect_split_quant_root_mmproj(weight, preserve_entry = True)


def _discover_gguf_companions(
    source_target: Path, moving_shards: tuple[Path, ...], dst_parent: Path
) -> tuple[list[Path], list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    extra_move_sources: list[Path] = []
    companion_copies: list[tuple[Path, Path]] = []
    retired: list[tuple[Path, Path]] = []
    if source_target.suffix.lower() != ".gguf" or _is_mmproj(source_target.name):
        return extra_move_sources, companion_copies, retired

    try:
        found = _projector_entry(source_target, str(source_target))
    except Exception:  # noqa: BLE001 -- do not fail weight move if optional companion probe errors
        found = None
    if not found:
        return extra_move_sources, companion_copies, retired

    comp = Path(found)
    if not comp.is_file():
        return extra_move_sources, companion_copies, retired
    moving_ids = {_identity(src) for src in moving_shards}
    if _identity(comp) in moving_ids:
        return extra_move_sources, companion_copies, retired

    dst_comp = dst_parent / comp.name
    same_parent = _identity(comp.parent) == _identity(
        source_target.parent
    ) and not _is_reparse_link(comp)
    shared = (not same_parent) or _companion_used_by_sibling_gguf(comp, moving_shards)

    if shared:
        companion_copies.append((comp, dst_comp))
    elif dst_comp.exists() or _is_reparse_link(dst_comp):
        if not _files_identical(comp, dst_comp):
            raise HTTPException(
                status_code = 409,
                detail = f"A file named '{dst_comp.name}' already exists in the destination",
            )
        retired.append((comp, dst_comp))
    else:
        extra_move_sources.append(comp)
    return extra_move_sources, companion_copies, retired


def _shared_companion_copies(
    selected: Path, weight: str, dst_parent: Path, *, directory: bool
) -> list[tuple[Path, Path]]:
    from utils.models.model_config import detect_dflash_file, detect_dspark_file, detect_mtp_file

    # A sibling quant can use the same drafter. Keep the original and publish a copy.
    root = _local_gguf_companion_search_root(str(selected), weight)
    companions: list[Path] = []
    if directory:
        projector = _projector_entry(selected, weight)
        if projector and Path(projector).parent == selected.parent.resolve():
            companions.append(Path(projector))
    if not directory:
        from core.export.drafter_export import (
            DRAFTER_MANIFEST,
            eagle3_sidecar_path,
            gguf_drafter_sidecar,
        )
        if gguf_drafter_sidecar(weight):
            companions.append(Path(weight).parent / DRAFTER_MANIFEST)
            eagle = eagle3_sidecar_path(weight)
            if eagle:
                companions.extend(colocated_split_shards(Path(eagle))[0])
    for detect in (detect_mtp_file, detect_dspark_file, detect_dflash_file):
        found = detect(weight, search_root = root, preserve_entry = True)
        if not found:
            continue
        drafter = Path(found)
        if directory and Path(os.path.realpath(drafter.parent)).is_relative_to(selected.resolve()):
            continue
        shards, complete = colocated_split_shards(drafter)
        if (
            not complete
            or drafter.suffix.lower() != ".gguf"
            or (drafter.parent.name.lower() == "mtp" and drafter.stem.lower().endswith("-mtp"))
        ):
            raise HTTPException(
                status_code = 409,
                detail = "Move the model folder together with its speculative drafter.",
            )
        companions.extend(shards)

    return [(src, dst_parent / src.name) for src in dict.fromkeys(companions)]


def _directory_companion_copies(src: Path, dst_parent: Path) -> tuple[tuple[Path, Path], ...]:
    weight = detect_gguf_model(str(src))
    if not weight:
        return ()
    return tuple(_shared_companion_copies(src, weight, dst_parent, directory = True))


def _check_audio_package(weight: Path) -> None:
    from core.inference import audio_cpp_models, audio_cpp_spec_packages

    header = audio_cpp_models.read_local_header(weight)
    specs = list(audio_cpp_models.runtime_specs().values())
    if header and header.spec:
        specs.append(header.spec)
    for spec in specs:
        for package in audio_cpp_spec_packages.spec_packages(spec):
            if len(package.files) < 2:
                continue
            paths = [
                Path(audio_cpp_spec_packages._local(package.strip_prefix, name))
                for name in package.files
            ]
            for member in paths:
                if member.name.lower() != weight.name.lower() or len(member.parts) > len(
                    weight.parents
                ):
                    continue
                root = weight.parents[len(member.parts) - 1]
                if root / member == weight and all((root / part).is_file() for part in paths):
                    raise HTTPException(
                        status_code = 409,
                        detail = "Move the complete audio model folder to keep its package files together.",
                    )


def _base_points_into_source(base: object, src: Path, src_real: Path) -> bool:
    if not isinstance(base, str):
        return False
    cleaned = base.strip()
    if not cleaned or not os.path.isabs(cleaned):
        return False
    candidate = Path(cleaned)
    if candidate.is_relative_to(src) or candidate.is_relative_to(src_real):
        return True
    try:
        if Path(os.path.realpath(cleaned)).is_relative_to(src_real):
            return True
        return Path(os.path.realpath(candidate.parent)).is_relative_to(src_real)
    except OSError:
        return False


def _is_inside_source(path: Path, src: Path, src_real: Path) -> bool:
    if path == src or path.is_relative_to(src):
        return True
    try:
        resolved = Path(os.path.realpath(path))
    except OSError:
        return False
    return resolved == src_real or resolved.is_relative_to(src_real)


def _path_in_sources(path: Path, sources: tuple[Path, ...], source_reals: tuple[Path, ...]) -> bool:
    return any(
        _is_inside_source(path, src, src_real) for src, src_real in zip(sources, source_reals)
    )


def _base_matches_sources(
    base: object, sources: tuple[Path, ...], source_reals: tuple[Path, ...], source_ids: set[str]
) -> bool:
    if not isinstance(base, str):
        return False
    cleaned = base.strip()
    if not cleaned:
        return False
    try:
        if _identity(cleaned) in source_ids:
            return True
    except OSError:
        pass
    return any(
        _base_points_into_source(cleaned, src, src_real)
        for src, src_real in zip(sources, source_reals)
    )


def _iter_external_search_dirs(
    sources: tuple[Path, ...],
    source_reals: tuple[Path, ...],
    *,
    scan_folders: tuple[Path, ...] = (),
    candidate_paths: tuple[Path, ...] = (),
):
    from utils.paths.path_utils import is_move_staging_name

    seen_dirs: set[str] = set()

    def _admit(directory: Path) -> bool:
        try:
            if not directory.is_dir() or _is_reparse_link(directory):
                return False
            dir_id = _identity(directory)
        except OSError:
            return False
        if dir_id in seen_dirs or _path_in_sources(directory, sources, source_reals):
            return False
        seen_dirs.add(dir_id)
        return True

    for candidate in candidate_paths:
        if _admit(candidate):
            yield candidate
        try:
            if candidate.is_dir() and not _is_reparse_link(candidate):
                for child in candidate.iterdir():
                    if _admit(child):
                        yield child
            elif candidate.is_file() and _admit(candidate.parent):
                yield candidate.parent
        except OSError:
            continue

    scan_ids: set[str] = set()
    roots_with_depth: list[tuple[Path, int]] = []
    for folder in scan_folders:
        try:
            fid = _identity(folder)
        except OSError:
            continue
        if fid not in scan_ids:
            scan_ids.add(fid)
            roots_with_depth.append((folder, 4))
    for src in sources:
        try:
            parent_id = _identity(src.parent)
        except OSError:
            continue
        if parent_id not in scan_ids:
            scan_ids.add(parent_id)
            roots_with_depth.append((src.parent, 2))

    for scan_root, max_depth in roots_with_depth:
        try:
            if not scan_root.is_dir():
                continue
        except OSError:
            continue
        base_depth = len(scan_root.parts)
        for root, dirs, _files in os.walk(scan_root, onerror = lambda _err: None):
            root_path = Path(root)
            if _path_in_sources(root_path, sources, source_reals):
                dirs[:] = []
                continue
            if _admit(root_path):
                yield root_path
            if len(root_path.parts) - base_depth >= max_depth:
                dirs[:] = []
                continue
            dirs[:] = [
                name
                for name in dirs
                if not name.startswith(".")
                and not is_move_staging_name(name)
                and not _is_reparse_link(root_path / name)
                and not _path_in_sources(root_path / name, sources, source_reals)
            ]


def _is_active_hf_cache_destination(destination: Path) -> bool:
    try:
        from utils.hf_cache_settings import get_hf_cache_paths
        return _identity(destination) == _identity(get_hf_cache_paths().hub_cache)
    except Exception:  # noqa: BLE001 -- fail closed if active HF cache path is unreadable
        return False


def _gguf_manifest_survives_hf_cache_move(
    manifest_dir: Path,
    adapter,
    *,
    src_repo: Path,
    destination_is_active_hf_cache: bool,
) -> bool:
    if not destination_is_active_hf_cache or not src_repo.name.startswith("models--"):
        return False
    from utils.models.gguf_lora import (
        _STAMP_KEY,
        GGUF_LORA_MANIFEST,
        _size_matches,
        read_gguf_lora_keys,
    )
    try:
        data = json.loads((manifest_dir / GGUF_LORA_MANIFEST).read_text(encoding = "utf-8-sig"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    keys = read_gguf_lora_keys(adapter.lora_gguf)
    raw_size = keys.get(f"{_STAMP_KEY}.size")
    size = int(raw_size) if isinstance(raw_size, int) and raw_size > 0 else None
    snapshots_dir = src_repo / "snapshots"
    if not _is_dir_if_present(snapshots_dir):
        return False
    try:
        snapshots = [snap for snap in snapshots_dir.iterdir() if _is_dir_if_present(snap)]
    except OSError:
        return False

    def _repo_matches(repo: object) -> bool:
        return (
            isinstance(repo, str)
            and repo.count("/") == 1
            and src_repo.name.lower() == f"models--{repo.replace('/', '--')}".lower()
        )

    base_repo = data.get("base_repo")
    base_filename = data.get("base_filename")
    if _repo_matches(base_repo) and isinstance(base_filename, str) and base_filename:
        rel = Path(base_filename)
        if not rel.is_absolute() and ".." not in rel.parts:
            if any(_size_matches(snap / rel, size) for snap in snapshots):
                return True

    stamp_repo = keys.get(f"{_STAMP_KEY}.repo") or base_repo
    stamp_name = keys.get(_STAMP_KEY)
    if (
        _repo_matches(stamp_repo)
        and isinstance(stamp_name, str)
        and stamp_name
        and Path(stamp_name).name == stamp_name
    ):
        for snap in snapshots:
            if any(
                cand.name == stamp_name and _size_matches(cand, size)
                for cand in snap.rglob("*.gguf")
            ):
                return True
    return False


def _check_local_adapter_paths(
    src: Path,
    *,
    scan_folders: tuple[Path, ...] = (),
    candidate_paths: tuple[Path, ...] = (),
    destination_is_active_hf_cache: bool = False,
) -> None:
    from utils.models.gguf_lora import (
        _STAMP_KEY,
        GGUF_LORA_MANIFEST,
        is_adapter_gguf,
        read_gguf_lora_keys,
        resolve_gguf_lora,
    )
    from utils.models.model_config import get_base_model_from_lora

    src_real = Path(os.path.realpath(src))
    internal_detail = (
        "An adapter refers to a base model inside this folder. "
        "Leave a symlink in the original folder to preserve the reference."
    )
    for root, dirs, files in os.walk(src, onerror = _raise_walk_error):
        root_path = Path(root)
        dirs[:] = [name for name in dirs if not _is_reparse_link(root_path / name)]
        if "adapter_config.json" in files:
            base = get_base_model_from_lora(root)
            if _base_points_into_source(base, src, src_real):
                raise HTTPException(status_code = 409, detail = internal_detail)
        if GGUF_LORA_MANIFEST in files:
            adapter = resolve_gguf_lora(root_path)
            if adapter and _base_points_into_source(adapter.base_gguf, src, src_real):
                base_parent = Path(os.path.realpath(Path(adapter.base_gguf).parent))
                lora_parent = Path(os.path.realpath(Path(adapter.lora_gguf).parent))
                if (
                    base_parent != lora_parent
                    or not read_gguf_lora_keys(adapter.lora_gguf).get(_STAMP_KEY)
                ) and not _gguf_manifest_survives_hf_cache_move(
                    root_path,
                    adapter,
                    src_repo = src,
                    destination_is_active_hf_cache = destination_is_active_hf_cache,
                ):
                    raise HTTPException(status_code = 409, detail = internal_detail)
        if "export_metadata.json" in files:
            search_dirs = [root_path, *(root_path / name for name in dirs)]
            for search_dir in search_dirs:
                try:
                    entries = list(search_dir.iterdir())
                except OSError:
                    continue
                for entry in entries:
                    if entry.suffix.lower() != ".gguf" or not entry.is_file():
                        continue
                    if not is_adapter_gguf(entry):
                        continue
                    adapter = resolve_gguf_lora(entry)
                    if adapter and _base_points_into_source(adapter.base_gguf, src, src_real):
                        base_parent = Path(os.path.realpath(Path(adapter.base_gguf).parent))
                        lora_parent = Path(os.path.realpath(Path(adapter.lora_gguf).parent))
                        if base_parent != lora_parent:
                            raise HTTPException(status_code = 409, detail = internal_detail)

    for directory in _iter_external_search_dirs(
        (src,), (src_real,), scan_folders = scan_folders, candidate_paths = candidate_paths
    ):
        try:
            if not (directory / "adapter_config.json").is_file():
                continue
            base = get_base_model_from_lora(str(directory))
        except OSError:
            continue
        if _base_points_into_source(base, src, src_real):
            raise HTTPException(
                status_code = 409,
                detail = "An external LoRA adapter refers to this base model path. Leave a symlink in the original folder to preserve the reference.",
            )


def _check_dependent_adapters(
    sources: tuple[Path, ...],
    *,
    scan_folders: tuple[Path, ...] = (),
    candidate_paths: tuple[Path, ...] = (),
    destination_is_active_hf_cache: bool = False,
) -> None:
    from utils.models.gguf_lora import GGUF_LORA_MANIFEST, is_adapter_gguf, resolve_gguf_lora

    source_reals = tuple(Path(os.path.realpath(path)) for path in sources)
    source_ids = {_identity(path) for path in sources}
    seen_ggufs: set[str] = set()
    detail = (
        "A LoRA adapter needs this base model. Move the folder together or leave a symbolic link."
    )

    def _check_gguf_file(gguf_path: Path) -> None:
        if gguf_path.suffix.lower() != ".gguf":
            return
        if _path_in_sources(gguf_path, sources, source_reals):
            return
        try:
            if not gguf_path.is_file():
                return
            gid = _identity(gguf_path)
        except OSError:
            return
        if gid in seen_ggufs:
            return
        seen_ggufs.add(gid)
        if not is_adapter_gguf(gguf_path):
            return
        adapter = resolve_gguf_lora(gguf_path)
        if adapter and _base_matches_sources(adapter.base_gguf, sources, source_reals, source_ids):
            raise HTTPException(status_code = 409, detail = detail)

    # Check direct sibling GGUF adapters in each moving source's parent folder.
    seen_parents: set[str] = set()
    for src in sources:
        try:
            pid = _identity(src.parent)
            if pid in seen_parents:
                continue
            seen_parents.add(pid)
            entries = list(src.parent.iterdir())
        except OSError:
            continue
        for sibling in entries:
            if sibling.suffix.lower() == ".gguf":
                _check_gguf_file(sibling)

    # Check direct GGUF files listed in inventory candidates.
    for candidate in candidate_paths:
        if candidate.suffix.lower() == ".gguf":
            _check_gguf_file(candidate)

    # Check external adapter manifests and export metadata across scan roots and candidates.
    for directory in _iter_external_search_dirs(
        sources, source_reals, scan_folders = scan_folders, candidate_paths = candidate_paths
    ):
        try:
            if (directory / GGUF_LORA_MANIFEST).is_file():
                adapter = resolve_gguf_lora(directory)
                if adapter and _base_matches_sources(
                    adapter.base_gguf, sources, source_reals, source_ids
                ):
                    if not (
                        len(sources) == 1
                        and _gguf_manifest_survives_hf_cache_move(
                            directory,
                            adapter,
                            src_repo = sources[0],
                            destination_is_active_hf_cache = destination_is_active_hf_cache,
                        )
                    ):
                        raise HTTPException(status_code = 409, detail = detail)
        except HTTPException:
            raise
        except OSError:
            pass

        try:
            has_export_meta = (directory / "export_metadata.json").is_file()
        except OSError:
            has_export_meta = False
        if not has_export_meta:
            continue
        search_dirs = [directory]
        try:
            for child in directory.iterdir():
                if (
                    child.is_dir()
                    and not _is_reparse_link(child)
                    and not _path_in_sources(child, sources, source_reals)
                ):
                    search_dirs.append(child)
        except OSError:
            pass
        for search_dir in search_dirs:
            try:
                entries = list(search_dir.iterdir())
            except OSError:
                continue
            for entry in entries:
                if entry.suffix.lower() == ".gguf":
                    _check_gguf_file(entry)


def _prepare_move_plan(
    row: LocalModelInfo, source_target: Path, dst_parent: Path, protected: set[str]
) -> MovePlan:
    if not source_target.exists() and not _is_reparse_link(source_target):
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    _reject_protected_or_invalid_target(source_target, dst_parent, protected)

    if row.source == "hf_cache":
        if not source_target.is_dir():
            raise HTTPException(
                status_code = 400, detail = "Hugging Face model path is not a directory"
            )
        dst_repo = dst_parent / source_target.name
        if dst_repo.exists() or _is_reparse_link(dst_repo):
            raise HTTPException(
                status_code = 409,
                detail = f"A model folder named '{source_target.name}' already exists in the destination",
            )
        return MovePlan(
            kind = "hf_cache",
            primary_source = source_target,
            transfers = ((source_target, dst_repo),),
            same_device = False,
        )

    if source_target.is_dir():
        dst_dir = dst_parent / source_target.name
        if dst_dir.exists() or _is_reparse_link(dst_dir):
            raise HTTPException(
                status_code = 409,
                detail = f"A model folder named '{source_target.name}' already exists in the destination",
            )
        try:
            same_device = os.stat(source_target).st_dev == os.stat(dst_parent).st_dev
        except OSError:
            same_device = False
        return MovePlan(
            kind = "dir",
            primary_source = source_target,
            transfers = ((source_target, dst_dir),),
            companion_copies = _directory_companion_copies(source_target, dst_parent),
            same_device = same_device,
        )

    if source_target.is_file():
        if source_target.suffix.lower() == ".gguf":
            from utils.models.gguf_lora import (
                _base_from_stamp,
                read_gguf_lora_keys,
                resolve_gguf_lora,
            )

            _check_audio_package(source_target)
            adapter = resolve_gguf_lora(source_target)
            if adapter and adapter.base_gguf:
                destination_base = _base_from_stamp(
                    dst_parent / source_target.name, read_gguf_lora_keys(source_target)
                )
                if not destination_base or _identity(destination_base) != _identity(
                    adapter.base_gguf
                ):
                    raise HTTPException(
                        status_code = 409,
                        detail = "Moving this LoRA adapter alone would disconnect it from its base model. Move the folder containing both files instead.",
                    )
        shards, _complete = colocated_split_shards(source_target)
        moving_shards = tuple(shards or [source_target])
        if source_target.suffix.lower() == ".gguf":
            from core.inference.video_moe_pair import moe_partner_filename
            partner_name = moe_partner_filename(source_target.name)
            if partner_name and (partner := source_target.with_name(partner_name)).is_file():
                partner_shards, _ = colocated_split_shards(partner)
                moving_shards += tuple(partner_shards or [partner])
        extra_move_sources, companion_copies, retired = _discover_gguf_companions(
            source_target, moving_shards, dst_parent
        )
        if source_target.suffix.lower() == ".gguf":
            companion_copies.extend(
                _shared_companion_copies(
                    source_target, str(moving_shards[0]), dst_parent, directory = False
                )
            )
        sources = (*moving_shards, *extra_move_sources)
        transfers = tuple((src, dst_parent / src.name) for src in sources)
        for _, dst_file in transfers:
            if dst_file.exists() or _is_reparse_link(dst_file):
                raise HTTPException(
                    status_code = 409,
                    detail = f"A file named '{dst_file.name}' already exists in the destination",
                )
        try:
            # Staging materializes linked shards whose relative targets would break on rename.
            same_device = os.stat(source_target.parent).st_dev == os.stat(
                dst_parent
            ).st_dev and not any(_is_reparse_link(shard) for shard in moving_shards)
        except OSError:
            same_device = False
        return MovePlan(
            kind = "files",
            primary_source = source_target,
            transfers = transfers,
            same_device = same_device,
            companion_copies = tuple(companion_copies),
            retired = tuple(retired),
        )

    raise HTTPException(status_code = 404, detail = "Model not found on device")


def _check_comfy_encoder_association(
    source: Path, destination: Path, scan_folders: tuple[Path, ...]
) -> None:
    from hub.utils.comfy_models import comfy_text_encoder_files

    src_encoders = comfy_text_encoder_files(source, scan_folders)
    if not src_encoders:
        return
    dst_encoders = comfy_text_encoder_files(destination, scan_folders)
    dst_ids = {_identity(path) for path in dst_encoders}
    dst_by_name: dict[str, list[Path]] = {}
    for path in dst_encoders:
        dst_by_name.setdefault(path.name.casefold(), []).append(path)
    for src_enc in src_encoders:
        if _identity(src_enc) in dst_ids:
            continue
        candidates = dst_by_name.get(src_enc.name.casefold(), [])
        src_real = Path(os.path.realpath(src_enc))
        if not candidates or not all(
            _files_identical(src_real, Path(os.path.realpath(dst_enc))) for dst_enc in candidates
        ):
            raise HTTPException(
                status_code = 409,
                detail = "This ComfyUI checkpoint relies on text encoders in its ComfyUI folder. Move it into a ComfyUI diffusion models folder or select 'Leave a symlink in the original folder'.",
            )


def resolve_move(
    row: LocalModelInfo,
    source: Path,
    destination: Path,
    protected: set[str],
    leave_symlink: bool,
    scan_folders: tuple[Path, ...] = (),
    candidate_paths: tuple[Path, ...] = (),
) -> MovePlan:
    plan = _prepare_move_plan(row, source, destination, protected)
    outputs = [dst for _, dst in (*plan.transfers, *plan.companion_copies, *plan.retired)]
    if len(set(outputs)) != len(outputs):
        raise HTTPException(
            status_code = 409, detail = "Two model components need the same destination."
        )
    if not leave_symlink:
        if plan.kind == "dir":
            _check_local_adapter_paths(
                source, scan_folders = scan_folders, candidate_paths = candidate_paths
            )
            _check_dependent_adapters(
                plan.sources, scan_folders = scan_folders, candidate_paths = candidate_paths
            )
        elif plan.kind == "hf_cache":
            if row.model_id:
                move_cache._check_cache_destination(row, source, destination)
            dst_is_active_cache = _is_active_hf_cache_destination(destination)
            _check_local_adapter_paths(
                source,
                scan_folders = scan_folders,
                candidate_paths = candidate_paths,
                destination_is_active_hf_cache = dst_is_active_cache,
            )
            _check_dependent_adapters(
                plan.sources,
                scan_folders = scan_folders,
                candidate_paths = candidate_paths,
                destination_is_active_hf_cache = dst_is_active_cache,
            )
        elif plan.kind == "files":
            _check_comfy_encoder_association(source, plan.primary_destination, scan_folders)
            if source.suffix.lower() == ".gguf":
                _check_dependent_adapters(
                    plan.sources, scan_folders = scan_folders, candidate_paths = candidate_paths
                )
    # Existing shared dependencies still need reservations and commit-time checks.
    copies, reused = [], []
    for src, dst in plan.companion_copies:
        if not os.path.lexists(dst):
            copies.append((src, dst))
        elif _files_identical(src, dst):
            reused.append((src, dst))
        else:
            raise HTTPException(
                status_code = 409,
                detail = f"A file named '{dst.name}' already exists in the destination",
            )
    return replace(plan, companion_copies = tuple(copies), reused = tuple(reused))
