# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Optional, Sequence

from hub.utils.download_manifest import ExpectedFile
from hub.utils.gguf import (
    bare_quant_alias,
    drop_shadowed_appledouble_siblings,
    extract_quant_label,
    extract_quant_token,
    gguf_shard_set,
    gguf_variant_family,
    gguf_variant_key,
    is_big_endian_gguf_path,
    is_gguf_filename,
    is_imatrix_filename,
    is_mmproj_filename,
    is_mtp_drafter_path,
)


@dataclass(frozen = True)
class GgufVariantPlan:
    main_filenames: frozenset[str]
    target_filenames: tuple[str, ...]
    main_hashes: frozenset[str]
    required_hashes: frozenset[str]
    companion_hashes: frozenset[str]
    mmproj_filenames: frozenset[str]
    mmproj_hashes: frozenset[str]
    expected_files: tuple[ExpectedFile, ...]
    main_size_bytes: int
    download_size_bytes: int
    # The repo's standalone Engram tables, and the split shard holding this quant's own one.
    engram_tables: tuple[ExpectedFile, ...] = ()
    engram_shard: Optional[ExpectedFile] = None
    # Precision of the table this quant ships in engram_shard.
    engram_precision: Optional[str] = None

    def engram_table(self, precision: Optional[str]) -> Optional[ExpectedFile]:
        from core.inference.engram_tables import engram_tables, find_engram_table
        found = find_engram_table(
            engram_tables((t.path, t.size) for t in self.engram_tables), precision
        )
        return next((t for t in self.engram_tables if found and t.path == found.filename), None)

    def with_engram(self, precision: Optional[str]) -> "GgufVariantPlan":
        """Swaps the table shard, or adds the table to a single-file quant; no-op if same size, absent or unknown."""
        table = self.engram_table(precision)
        shard = self.engram_shard
        if table is None or (shard is not None and table.size == shard.size):
            return self
        if shard is None and len(self.main_filenames) != 1:
            return self
        dropped = {*(t.path for t in self.engram_tables), *((shard.path,) if shard else ())}
        expected = tuple(f for f in self.expected_files if f.path not in dropped) + (table,)
        return replace(
            self,
            target_filenames = tuple(f.path for f in expected),
            # Table hash joins main_hashes to purge partials; keep shard hash or reclaim sees a cached table as foreign.
            main_hashes = self.main_hashes | ({table.sha256} if table.sha256 else set()),
            required_hashes = frozenset(f.sha256 for f in expected if f.sha256),
            expected_files = expected,
            download_size_bytes = sum(max(0, int(f.size or 0)) for f in expected),
        )

    def without_engram_tables(self) -> "GgufVariantPlan":
        dropped = {t.path for t in self.engram_tables}
        expected = tuple(f for f in self.expected_files if f.path not in dropped)
        if len(expected) == len(self.expected_files):
            return self
        return replace(
            self,
            target_filenames = tuple(f.path for f in expected),
            required_hashes = frozenset(f.sha256 for f in expected if f.sha256),
            expected_files = expected,
            download_size_bytes = sum(max(0, int(f.size or 0)) for f in expected),
        )


def engram_table_files(siblings: Sequence) -> tuple[ExpectedFile, ...]:
    """Matches engram/*-engram-<PRECISION>.gguf_file."""
    from core.inference.engram_tables import engram_table_precision
    return tuple(
        file
        for sibling in siblings
        if engram_table_precision(getattr(sibling, "rfilename", "") or "")
        and (file := expected_file_from_sibling(sibling)) is not None
        and file.size
    )


def _with_engram_tables(plan: GgufVariantPlan, tables: tuple[ExpectedFile, ...]) -> GgufVariantPlan:
    if not tables:
        return plan
    from core.inference.engram_tables import bundled_table, engram_tables

    known = engram_tables((t.path, t.size) for t in tables)
    main = [f for f in plan.expected_files if f.path in plan.main_filenames]
    bundled = bundled_table(((f.path, f.size) for f in main), known)
    shard = next((f for f in main if bundled and f.path == bundled[0]), None)
    return replace(
        plan,
        engram_tables = tables,
        engram_shard = shard,
        engram_precision = bundled[1].precision if shard is not None else None,
    )


def sibling_sha256(sibling) -> Optional[str]:
    lfs = getattr(sibling, "lfs", None)
    if isinstance(lfs, dict):
        value = lfs.get("sha256")
    else:
        value = getattr(lfs, "sha256", None)
    if isinstance(value, str) and value:
        return value
    blob_id = getattr(sibling, "blob_id", None)
    return blob_id if isinstance(blob_id, str) and blob_id else None


def sibling_size(sibling) -> int:
    size = getattr(sibling, "size", 0) or 0
    try:
        return int(size)
    except (TypeError, ValueError):
        return 0


def expected_file_from_sibling(sibling) -> Optional[ExpectedFile]:
    name = getattr(sibling, "rfilename", None)
    if not isinstance(name, str):
        return None
    return ExpectedFile(
        path = name,
        size = sibling_size(sibling),
        sha256 = sibling_sha256(sibling),
    )


def is_companion_gguf_path(path: str) -> bool:
    return is_gguf_filename(path) and (is_mmproj_filename(path) or is_mtp_drafter_path(path))


def is_main_gguf_variant_path(path: str, variant: str) -> bool:
    """Must key like the listers, or a shown variant can't be downloaded."""
    return (
        is_gguf_filename(path)
        and not is_mmproj_filename(path)
        and not is_mtp_drafter_path(path)
        and not is_imatrix_filename(path)
        # Pass the quant label: a qualified key hides a parent-only quant and drops the file.
        and not is_big_endian_gguf_path(path, extract_quant_label(path))
        and variant.lower() in (gguf_variant_key(path).lower(), gguf_variant_family(path).lower())
    )


def _gguf_rfilename(sibling) -> Optional[str]:
    name = getattr(sibling, "rfilename", None)
    if isinstance(name, str) and is_gguf_filename(name):
        return name
    return None


def mmproj_siblings(siblings: Sequence) -> list:
    return [s for s in siblings if (name := _gguf_rfilename(s)) and is_mmproj_filename(name)]


def preferred_mmproj_sibling(siblings: Sequence) -> Optional[object]:
    candidates = mmproj_siblings(siblings)
    if not candidates:
        return None
    from utils.models.model_config import mmproj_order, mmproj_order_rank

    order = mmproj_order(*(_gguf_rfilename(s) for s in siblings))
    if order:
        return max(candidates, key = lambda s: mmproj_order_rank(getattr(s, "rfilename"), order))
    return next(
        (s for s in candidates if extract_quant_label(getattr(s, "rfilename")).upper() == "F16"),
        candidates[0],
    )


def preferred_mtp_sibling(siblings: Sequence) -> Optional[object]:
    """Root MTP drafter, or the nested sidecar Qwen3.8 Flash Next requires."""
    from utils.models.drafters import (
        is_published_drafter_filename,
        split_listing_is_complete,
    )

    gguf_names = [name for sibling in siblings if (name := _gguf_rfilename(sibling))]

    def _complete(name: str) -> bool:
        # Match detect_mtp_file: a half-published shard family steps aside before ranking.
        return split_listing_is_complete(gguf_names, name)

    # Root-level only: the MTP/ subdir copies share the mtp- prefix too.
    candidates = sorted(
        (
            s
            for s in siblings
            if (name := _gguf_rfilename(s))
            and "/" not in name
            and is_published_drafter_filename(name, kind = "mtp", allow_legacy_suffix = False)
            and _complete(name)
        ),
        key = lambda s: getattr(s, "rfilename"),
    )
    if candidates:
        return candidates[0]

    # The planner can't read the GGUF header to prove qwen4exp, so match the family name.
    flash_next = any(
        re.search(r"(?:^|[/_-])qwen3\.8-flash-next(?:$|[/_.-])", name, re.IGNORECASE)
        for sibling in siblings
        if (name := _gguf_rfilename(sibling)) and not is_mtp_drafter_path(name)
    )
    if not flash_next:
        return None

    from utils.models.drafters.preference import mtp_preference_key

    nested = [
        sibling
        for sibling in siblings
        if (name := _gguf_rfilename(sibling))
        and "/" in name.replace("\\", "/")
        and is_mtp_drafter_path(name)
        and is_published_drafter_filename(name.replace("\\", "/").rsplit("/", 1)[-1], kind = "mtp")
        and _complete(name)
    ]
    return (
        min(nested, key = lambda sibling: mtp_preference_key(sibling.rfilename)) if nested else None
    )


def mtp_plan_files(siblings: Sequence) -> tuple[ExpectedFile, ...]:
    from utils.models.drafters import (
        is_published_drafter_filename,
        split_listing_is_complete,
    )

    selected = preferred_mtp_sibling(siblings)
    selected_name = _gguf_rfilename(selected) if selected is not None else None
    if selected_name is None:
        return ()
    family = gguf_variant_family(selected_name)
    nested = "/" in selected_name.replace("\\", "/")
    files = tuple(
        sorted(
            (
                file
                for sibling in siblings
                if (name := _gguf_rfilename(sibling))
                and gguf_variant_family(name) == family
                and is_mtp_drafter_path(name)
                and is_published_drafter_filename(
                    name.replace("\\", "/").rsplit("/", 1)[-1],
                    kind = "mtp",
                    allow_legacy_suffix = nested,
                )
                and (file := expected_file_from_sibling(sibling)) is not None
            ),
            key = lambda file: file.path,
        )
    )
    if not files or not split_listing_is_complete([file.path for file in files], selected_name):
        return ()
    return files


def separate_drafter_kinds(names: Sequence[str], repo_id: Optional[str] = None) -> list[str]:
    from utils.gguf_names import drafter_path_kind, is_dflash_sidecar_path
    from utils.models.drafters import split_listing_is_complete
    from utils.models.drafters.common import is_qwen4_dflash_target

    qwen4 = is_qwen4_dflash_target(repo_id, *names)
    kinds = []
    if any(drafter_path_kind(name) == "dspark" for name in names):
        kinds.append("dspark")
    if any(
        is_dflash_sidecar_path(name, qwen4 = qwen4) and split_listing_is_complete(names, name)
        for name in names
    ):
        kinds.append("dflash")
    return kinds


def _dflash_sidecar_rank(
    name: str,
    weight_name: Optional[str],
    other_weight_names: Sequence[str],
    qwen4: bool = False,
) -> tuple:
    from utils.gguf_names import dflash_sidecar_depth
    from utils.models.drafters import dflash_repo_preference_key

    depth = dflash_sidecar_depth(name, qwen4 = qwen4)
    return (
        2 if depth is None else depth,
        *dflash_repo_preference_key(name.rsplit("/", 1)[-1], weight_name, other_weight_names),
    )


def dflash_plan_files(
    siblings: Sequence,
    weight_name: Optional[str] = None,
    other_weight_names: Sequence[str] = (),
    *,
    max_bytes: int = 0,
    model_names: Sequence[Optional[str]] = (),
) -> tuple[ExpectedFile, ...]:
    """Whole DFlash shard family; with max_bytes, unknown sizes stay out. MTP/ only for Qwen4 targets."""
    from utils.gguf_names import is_dflash_sidecar_path
    from utils.models.drafters.common import is_qwen4_dflash_target
    from utils.models.drafters import split_listing_is_complete

    qwen4 = is_qwen4_dflash_target(*model_names, weight_name)
    families: dict[str, list[ExpectedFile]] = {}
    for sibling in siblings:
        name = _gguf_rfilename(sibling)
        if not name or not is_dflash_sidecar_path(name, qwen4 = qwen4):
            continue
        file = expected_file_from_sibling(sibling)
        if file is not None:
            families.setdefault(gguf_variant_family(name), []).append(file)

    eligible: dict[str, tuple[ExpectedFile, ...]] = {}
    for family, files in families.items():
        shards = tuple(sorted(files, key = lambda file: file.path))
        if not split_listing_is_complete([f.path for f in shards], shards[0].path):
            continue
        total = sum(max(0, int(file.size or 0)) for file in shards)
        if not total or max_bytes <= 0 or total >= max_bytes:
            continue
        eligible[family] = shards
    if not eligible:
        return ()
    best = min(
        eligible,
        key = lambda family: _dflash_sidecar_rank(
            eligible[family][0].path, weight_name, other_weight_names, qwen4
        ),
    )
    return eligible[best]


def _audio_cpp_package_plans(siblings: Sequence) -> Optional[dict[str, GgufVariantPlan]]:
    """Shared files of every mix are companions, so deleting one mix never counts them as its weights."""
    try:
        from core.inference.audio_cpp_models import package_variant_files
    except Exception:
        return None
    by_name = {
        name: sibling
        for sibling in siblings
        if isinstance(name := getattr(sibling, "rfilename", None), str)
    }
    packages = package_variant_files(by_name)
    if not packages:
        return None
    mixes = [set(files) for files in packages.values()]
    joined = [m for m in mixes if len(mixes) == 1 or any(m & o for o in mixes if o is not m)]
    shared = set.intersection(*joined) if joined else set()
    return {
        key.lower(): _audio_cpp_package_plan(
            tuple(
                file
                for name in files
                if (file := expected_file_from_sibling(by_name[name])) is not None
            ),
            shared,
        )
        for key, files in packages.items()
    }


def _audio_cpp_package_plan(expected: tuple[ExpectedFile, ...], shared: set) -> GgufVariantPlan:
    ggufs = tuple(file for file in expected if is_gguf_filename(file.path))
    # A package inside another (Zonos3's base) keeps its GGUFs as weights, or resumes are refused.
    main_files = tuple(file for file in ggufs if file.path not in shared) or ggufs
    companions = tuple(file for file in expected if file.path in shared and file not in main_files)
    return GgufVariantPlan(
        main_filenames = frozenset(file.path for file in main_files),
        target_filenames = tuple(file.path for file in expected),
        main_hashes = frozenset(file.sha256 for file in main_files if file.sha256),
        required_hashes = frozenset(file.sha256 for file in expected if file.sha256),
        companion_hashes = frozenset(file.sha256 for file in companions if file.sha256),
        mmproj_filenames = frozenset(),
        mmproj_hashes = frozenset(),
        expected_files = expected,
        main_size_bytes = sum(max(0, int(file.size or 0)) for file in main_files),
        download_size_bytes = sum(max(0, int(file.size or 0)) for file in expected),
    )


def _spec_package_plan(
    variant: str, expected: tuple[ExpectedFile, ...]
) -> Optional[GgufVariantPlan]:
    """Plans a manifest holding one whole runtime-spec package; its same-quant GGUFs are members, not rivals."""
    try:
        from core.inference.audio_cpp_models import spec_package_files
    except Exception:
        return None
    names = {file.path for file in expected}
    packages = spec_package_files(names) or {}
    wanted = (variant or "").strip().lower()
    files = next((f for key, f in packages.items() if key.lower() == wanted), None)
    if files is None or set(files) != names:
        return None
    return _audio_cpp_package_plan(expected, set())


def _with_audio_cpp_extras(plan: GgufVariantPlan, siblings: Sequence) -> GgufVariantPlan:
    dirs = {name.rpartition("/")[0] for name in plan.main_filenames}
    if len(dirs) != 1:
        return plan
    prefix = f"{next(iter(dirs))}/embeddings/".lstrip("/")
    by_name = {
        name: sibling
        for sibling in siblings
        if isinstance(name := getattr(sibling, "rfilename", None), str)
    }
    wanted = {
        name
        for name in by_name
        if name.startswith(prefix) and name.lower().endswith(".safetensors")
    }
    try:
        from core.inference.audio_cpp_models import companion_files
    except Exception:
        companion_files = None
    if companion_files is not None:
        wanted.update(companion_files(min(plan.main_filenames), by_name))
    extras = tuple(
        file
        for name, sibling in by_name.items()
        if name in wanted and (file := expected_file_from_sibling(sibling)) is not None
    )
    if not extras:
        return plan
    hashes = frozenset(file.sha256 for file in extras if file.sha256)
    from dataclasses import replace

    return replace(
        plan,
        target_filenames = (*plan.target_filenames, *(file.path for file in extras)),
        required_hashes = plan.required_hashes | hashes,
        companion_hashes = plan.companion_hashes | hashes,
        expected_files = (*plan.expected_files, *extras),
        download_size_bytes = plan.download_size_bytes
        + sum(max(0, int(file.size or 0)) for file in extras),
    )


def _projectors_for(main: str, projectors: Sequence, model_folders: set[str]) -> list:
    def serves(projector: str) -> bool:
        folder = projector.rpartition("/")[0]
        own = folder in model_folders and not extract_quant_token(folder.rsplit("/", 1)[-1])
        return not (folder and own) or main.startswith(f"{folder}/")

    return [s for s in projectors if serves(getattr(s, "rfilename"))]


def build_gguf_variant_plans(
    siblings: Sequence,
    repo_id: Optional[str] = None,
    *,
    only: Optional[str] = None,
) -> dict[str, GgufVariantPlan]:
    """repo_id helps the Qwen4 test for MTP/ DFlash sidecars, as in _download_dflash."""
    # AppleDouble "._" files sort first and would win family grouping, leaving no main GGUF.
    siblings = drop_shadowed_appledouble_siblings(list(siblings))
    package_plans = _audio_cpp_package_plans(siblings)
    if package_plans is not None:
        return package_plans
    main: dict[str, list] = {}
    all_mmproj = mmproj_siblings(siblings)
    preferred_mmproj = preferred_mmproj_sibling(siblings)
    model_folders: set[str] = set()
    mtp_expected = mtp_plan_files(siblings)
    engram_expected = engram_table_files(siblings)

    for sibling in siblings:
        name = _gguf_rfilename(sibling)
        if name is None:
            continue
        # Companions stay out of quant grouping (root mtp-*.gguf has a quant label); imatrix is never fetched.
        if is_mmproj_filename(name) or is_mtp_drafter_path(name) or is_imatrix_filename(name):
            continue
        quant = gguf_variant_key(name).lower()
        # The endian predicate needs a quant token; a qualified key would drop the file.
        if is_big_endian_gguf_path(name, extract_quant_label(name)):
            continue
        model_folders.add(name.rpartition("/")[0])
        if only is not None:
            if gguf_variant_family(name).lower() != only:
                continue
            quant = only
        main.setdefault(quant, []).append(sibling)

    plans: dict[str, GgufVariantPlan] = {}
    all_weight_names = [
        name.rsplit("/", 1)[-1]
        for quant_siblings in main.values()
        for sibling in quant_siblings
        if (name := _gguf_rfilename(sibling))
    ]
    for quant, target_main_siblings in main.items():
        main_expected = tuple(
            file
            for sibling in target_main_siblings
            if (file := expected_file_from_sibling(sibling)) is not None
        )
        # Rank DFlash per variant against the shard family plan_from_expected_files keeps.
        kept_main = _one_shard_family(main_expected)
        target_weight_name = (
            min(file.path for file in kept_main).rsplit("/", 1)[-1] if kept_main else None
        )
        dflash_expected = dflash_plan_files(
            siblings,
            target_weight_name,
            [n for n in all_weight_names if n != target_weight_name],
            max_bytes = sum(max(0, int(file.size or 0)) for file in kept_main),
            model_names = (repo_id,),
        )
        mmproj = _projectors_for(
            min((file.path for file in kept_main), default = ""), all_mmproj, model_folders
        )
        companion = (
            preferred_mmproj
            if preferred_mmproj in mmproj or not mmproj
            else preferred_mmproj_sibling([*target_main_siblings, *mmproj])
        )
        companion_expected = expected_file_from_sibling(companion) if companion and mmproj else None
        from hub.utils.prismml_qualification import verified_packed_projector

        qualified_projector = verified_packed_projector(
            repo_id,
            main_expected,
            tuple(
                file
                for sibling in mmproj
                if (file := expected_file_from_sibling(sibling)) is not None
            ),
        )
        variant_companions = (
            (qualified_projector,)
            if qualified_projector
            else ((companion_expected,) if companion_expected is not None else ())
        )
        variant_mmproj_filenames = (
            frozenset({qualified_projector.path})
            if qualified_projector
            else frozenset(getattr(s, "rfilename") for s in mmproj)
        )
        variant_mmproj_hashes = (
            frozenset({qualified_projector.sha256})
            if qualified_projector
            else frozenset(h for s in mmproj if (h := sibling_sha256(s)))
        )
        expected_files = (
            *main_expected,
            *variant_companions,
            *mtp_expected,
            *dflash_expected,
        )
        plans[quant] = _with_engram_tables(
            _with_audio_cpp_extras(
                plan_from_expected_files(
                    quant,
                    expected_files,
                    all_mmproj_filenames = variant_mmproj_filenames,
                    all_mmproj_hashes = variant_mmproj_hashes,
                ),
                siblings,
            ),
            engram_expected,
        )
    return plans


def plan_for_variant(plans: dict[str, GgufVariantPlan], variant: str) -> Optional[GgufVariantPlan]:
    wanted = (variant or "").strip().lower()
    if not wanted:
        return None
    exact = plans.get(wanted)
    if exact is not None:
        return exact
    # Path-qualified keys only: an H3 root stem's bare quant names two partitions with different tasks.
    matches = [key for key in plans if "/" in key and bare_quant_alias(key).lower() == wanted]
    return plans[matches[0]] if len(matches) == 1 else None


def precision_folder_plans(siblings: Sequence) -> dict[str, GgufVariantPlan]:
    from hub.utils.snapshot_filters import precision_variant_subfolders
    by_name = {getattr(s, "rfilename", ""): s for s in siblings}
    return {
        folder.lower(): _precision_folder_plan(
            tuple(expected_file_from_sibling(by_name[name]) for name in sorted(names))
        )
        for folder, names in precision_variant_subfolders(by_name).items()
    }


def _precision_folder_plan(expected: tuple[ExpectedFile, ...]) -> GgufVariantPlan:
    hashes = frozenset(file.sha256 for file in expected if file.sha256)
    size = sum(max(0, int(file.size or 0)) for file in expected)
    return GgufVariantPlan(
        main_filenames = frozenset(file.path for file in expected),
        target_filenames = tuple(file.path for file in expected),
        main_hashes = hashes,
        required_hashes = hashes,
        companion_hashes = frozenset(),
        mmproj_filenames = frozenset(),
        mmproj_hashes = frozenset(),
        expected_files = expected,
        main_size_bytes = size,
        download_size_bytes = size,
    )


def resolve_variant_plan(
    siblings: Sequence,
    variant: str,
    repo_id: Optional[str] = None,
) -> Optional[GgufVariantPlan]:
    siblings = list(siblings)
    plan = plan_for_variant(build_gguf_variant_plans(siblings, repo_id), variant)
    if plan is not None:
        return plan
    wanted = (variant or "").strip().lower()
    return precision_folder_plans(siblings).get(wanted) or build_gguf_variant_plans(
        siblings, repo_id, only = wanted
    ).get(wanted)


def _one_shard_family(main_files: Sequence[ExpectedFile]) -> tuple[ExpectedFile, ...]:
    """Keep only the one shard set the loader opens (see group_gguf_variant_files)."""
    if len(main_files) < 2:
        return tuple(main_files)
    families: dict[tuple[str, int], list[ExpectedFile]] = {}
    for file in main_files:
        families.setdefault(gguf_shard_set(file.path), []).append(file)
    if len(families) < 2:
        return tuple(main_files)
    chosen = min(families.values(), key = lambda group: min(file.path for file in group))
    return tuple(chosen)


def plan_from_expected_files(
    variant: str,
    expected_files: Sequence[ExpectedFile],
    *,
    all_mmproj_filenames: frozenset[str] | None = None,
    all_mmproj_hashes: frozenset[str] | None = None,
) -> GgufVariantPlan:
    expected = tuple(expected_files)
    package = _spec_package_plan(variant, expected)
    if package is not None:
        return package
    all_main = tuple(file for file in expected if is_main_gguf_variant_path(file.path, variant))
    from hub.utils.snapshot_filters import PRECISION_FOLDER_RE

    folder = (variant or "").strip()
    if (
        not all_main
        and expected
        and PRECISION_FOLDER_RE.fullmatch(folder)
        and all(file.path.lower().startswith(f"{folder.lower()}/") for file in expected)
    ):
        return _precision_folder_plan(expected)
    main_files = _one_shard_family(all_main)
    # Remove discarded families entirely, or they're downloaded, reclaimed as foreign, and refetched.
    kept = {file.path for file in main_files}
    expected = tuple(file for file in expected if file not in all_main or file.path in kept)
    companion_files = tuple(file for file in expected if is_companion_gguf_path(file.path))
    # companion_files includes the MTP drafter; keep mmproj-only for the manifest-resume fallback.
    mmproj_files = tuple(file for file in companion_files if is_mmproj_filename(file.path))
    from core.inference.engram_tables import engram_table_precision

    # A standalone Engram table in a resumed --ple plan is one of its weights, as in with_engram.
    main_hashes = frozenset(
        file.sha256
        for file in expected
        if file.sha256 and (file in main_files or engram_table_precision(file.path))
    )
    companion_hashes = frozenset(file.sha256 for file in companion_files if file.sha256)
    required_hashes = frozenset(file.sha256 for file in expected if file.sha256)
    main_size = sum(max(0, int(file.size or 0)) for file in main_files)
    download_size = sum(max(0, int(file.size or 0)) for file in expected)
    return GgufVariantPlan(
        main_filenames = frozenset(file.path for file in main_files),
        target_filenames = tuple(file.path for file in expected),
        main_hashes = main_hashes,
        required_hashes = required_hashes,
        companion_hashes = companion_hashes,
        mmproj_filenames = (
            all_mmproj_filenames
            if all_mmproj_filenames is not None
            else frozenset(file.path for file in mmproj_files)
        ),
        mmproj_hashes = (
            all_mmproj_hashes
            if all_mmproj_hashes is not None
            else frozenset(file.sha256 for file in mmproj_files if file.sha256)
        ),
        expected_files = expected,
        main_size_bytes = main_size,
        download_size_bytes = download_size,
    )
