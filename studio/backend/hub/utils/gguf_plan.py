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
    gguf_shard_set,
    gguf_variant_family,
    gguf_variant_key,
    is_big_endian_gguf_path,
    is_gguf_filename,
    is_imatrix_filename,
    is_main_strata_filename,
    is_mmproj_filename,
    is_mtp_drafter_path,
    is_ple_table_filename,
    is_strata_companion_filename,
    is_strata_engram_filename,
    is_strata_filename,
    is_strata_mtp_filename,
    is_strata_vision_filename,
    strata_variant_keys,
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
    # Precision of the table this quant ships in ``engram_shard``.
    engram_precision: Optional[str] = None

    def engram_table(self, precision: Optional[str]) -> Optional[ExpectedFile]:
        from core.inference.engram_tables import engram_tables, find_engram_table
        found = find_engram_table(
            engram_tables((t.path, t.size) for t in self.engram_tables), precision
        )
        return next((t for t in self.engram_tables if found and t.path == found.filename), None)

    def with_engram(self, precision: Optional[str]) -> "GgufVariantPlan":
        """Swap the quant's table shard for the standalone file, or add the file to a single-file
        quant, which carries its table; unchanged if same size, absent or unknown."""
        table = self.engram_table(precision)
        shard = self.engram_shard
        if table is None or (shard is not None and table.size == shard.size):
            return self
        if shard is None and len(self.main_filenames) != 1:
            return self
        # Any standalone table already swapped in goes too, so a plan never fetches two.
        dropped = {*(t.path for t in self.engram_tables), *((shard.path,) if shard else ())}
        expected = tuple(f for f in self.expected_files if f.path not in dropped) + (table,)
        return replace(
            self,
            target_filenames = tuple(f.path for f in expected),
            # The table is one of this download's own weights, so a partial of it is purged like the
            # shards' before a transport resumes. The shard's hash stays: dropping it would let a
            # stale-copy reclaim treat a cached built-in table as foreign.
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
    """The repo's standalone Engram tables (``engram/*-engram-<PRECISION>.gguf_file``)."""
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


_STRATA_TOKENIZER_FILENAMES = frozenset(
    {
        "chat_template.jinja",
        "config.json",
        "generation_config.json",
        "special_tokens_map.json",
        "tiktoken.model",
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "vocab.json",
        "merges.txt",
    }
)


def _is_strata_tokenizer_path(path: str) -> bool:
    normalized = path.replace("\\", "/")
    name = normalized.rsplit("/", 1)[-1].lower()
    if name.startswith("sha256sums"):
        return False
    if normalized.lower().startswith("tokenizer/"):
        return name in _STRATA_TOKENIZER_FILENAMES or name.endswith(
            (".json", ".jinja", ".model", ".txt")
        )
    return "/" not in normalized and name in _STRATA_TOKENIZER_FILENAMES


_STRATA_SIDE_PREFIX_RE = re.compile(
    r"^(?P<prefix>.+?)[-_](?:ple[-_]|mtp(?:[-_.]|$)|vision(?:[-_.]|$)|engram(?:[-_.]|$))",
    re.IGNORECASE,
)


def _strata_dir(path: str) -> str:
    normalized = path.replace("\\", "/")
    return normalized.rpartition("/")[0].lower() if "/" in normalized else ""


def _strata_main_prefix(path: str) -> str:
    from utils.gguf_names import extract_strata_variant_label

    name = path.replace("\\", "/").rsplit("/", 1)[-1]
    stem = name[: -len(".strata")] if name.lower().endswith(".strata") else name
    label = extract_strata_variant_label(path)
    if label and stem.lower().endswith(label.lower()) and len(stem) > len(label):
        head = stem[: -len(label)].rstrip("-_")
        if head:
            return head.lower()
    return stem.lower()


def _strata_companion_prefix(path: str) -> str:
    name = path.replace("\\", "/").rsplit("/", 1)[-1]
    match = _STRATA_SIDE_PREFIX_RE.match(name)
    return match.group("prefix").rstrip("-_").lower() if match else ""


def strata_family_match(target_prefix: str, companion_prefix: str) -> int:
    """How specifically a sidecar's family prefix names the pack's (-1: another family). Derived packs keep the
    base sidecar names (nokeepai/Qwen4-35B-A3B-Unbound-Strata ships Qwen4-35B-A3B-PLE-Q4.gguf), so a prefix of the
    pack's own prefix matches too; the longest wins."""
    if not companion_prefix or not target_prefix:
        return 0
    if target_prefix == companion_prefix or target_prefix.startswith(
        (f"{companion_prefix}-", f"{companion_prefix}_")
    ):
        return len(companion_prefix)
    return -1


def _scope_strata_candidates(candidates: list, target_dir: str, target_prefix: str) -> list:
    if not candidates:
        return []
    # Prefer companions in the pack's own directory; fall back to repo root if none in subdir.
    in_dir = [s for s in candidates if _strata_dir(getattr(s, "rfilename", "")) == target_dir]
    if in_dir:
        scoped = in_dir
    elif target_dir:
        scoped = [s for s in candidates if _strata_dir(getattr(s, "rfilename", "")) == ""]
    else:
        scoped = candidates
    if not scoped or not target_prefix:
        return scoped
    ranked = [
        (
            strata_family_match(
                target_prefix, _strata_companion_prefix(getattr(s, "rfilename", ""))
            ),
            s,
        )
        for s in scoped
    ]
    best = max((rank for rank, _s in ranked), default = -1)
    return [s for rank, s in ranked if rank >= 0 and rank == best]


def _is_strata_tokenizer_for_dir(path: str, target_dir: str) -> bool:
    normalized = path.replace("\\", "/")
    lower = normalized.lower()
    if target_dir:
        prefix = f"{target_dir}/"
        if lower.startswith(prefix):
            return _is_strata_tokenizer_path(normalized[len(prefix) :])
    return _is_strata_tokenizer_path(normalized)


def _strata_companion_files(
    siblings: Sequence, target_main_path: Optional[str] = None
) -> tuple[ExpectedFile, ...]:
    """Companions a .strata pack needs or benefits from, scoped to its directory and model family."""
    target_dir = _strata_dir(target_main_path) if target_main_path else ""
    target_prefix = _strata_main_prefix(target_main_path) if target_main_path else ""

    ple_candidates = []
    mtp_candidates = []
    vision_candidates = []
    engram_candidates = []
    dir_tokenizer_files: list[ExpectedFile] = []
    root_tokenizer_files: list[ExpectedFile] = []
    for sibling in siblings:
        name = getattr(sibling, "rfilename", None)
        if not isinstance(name, str):
            continue
        if is_ple_table_filename(name):
            ple_candidates.append(sibling)
        elif is_strata_engram_filename(name):
            engram_candidates.append(sibling)
        elif is_strata_mtp_filename(name):
            mtp_candidates.append(sibling)
        elif is_strata_vision_filename(name):
            vision_candidates.append(sibling)
        elif (
            target_dir
            and name.replace("\\", "/").lower().startswith(f"{target_dir}/")
            and _is_strata_tokenizer_for_dir(name, target_dir)
        ):
            ef = expected_file_from_sibling(sibling)
            if ef is not None:
                dir_tokenizer_files.append(ef)
        elif _is_strata_tokenizer_path(name):
            ef = expected_file_from_sibling(sibling)
            if ef is not None:
                root_tokenizer_files.append(ef)

    ple_candidates = _scope_strata_candidates(ple_candidates, target_dir, target_prefix)
    engram_candidates = _scope_strata_candidates(engram_candidates, target_dir, target_prefix)
    mtp_candidates = _scope_strata_candidates(mtp_candidates, target_dir, target_prefix)
    vision_candidates = _scope_strata_candidates(vision_candidates, target_dir, target_prefix)

    companions: list[ExpectedFile] = []
    if ple_candidates:
        # Prefer Q4 PLE (the default required lookup table), else smallest PLE table.
        chosen_ple = min(
            ple_candidates,
            key = lambda s: (
                0 if "q4" in getattr(s, "rfilename", "").lower() else 1,
                sibling_size(s) or (1 << 60),
                getattr(s, "rfilename", ""),
            ),
        )
        ef = expected_file_from_sibling(chosen_ple)
        if ef is not None:
            companions.append(ef)
    for engram in sorted(engram_candidates, key = lambda s: getattr(s, "rfilename", "")):
        ef = expected_file_from_sibling(engram)
        if ef is not None:
            companions.append(ef)
    if mtp_candidates:
        # Prefer the canonical *-MTP.strata over hashed/experimental *-MTP-ptq-*.strata.
        chosen_mtp = min(
            mtp_candidates,
            key = lambda s: (
                0 if getattr(s, "rfilename", "").lower().endswith("-mtp.strata") else 1,
                len(getattr(s, "rfilename", "")),
                getattr(s, "rfilename", ""),
            ),
        )
        ef = expected_file_from_sibling(chosen_mtp)
        if ef is not None:
            companions.append(ef)
    if vision_candidates:
        # Prefer newest versioned vision sidecar (e.g. -Vision-v2.strata) or canonical -Vision.strata.
        chosen_vision = min(
            vision_candidates,
            key = lambda s: (
                0 if "-v2" in getattr(s, "rfilename", "").lower() else 1,
                0 if getattr(s, "rfilename", "").lower().endswith("-vision.strata") else 1,
                getattr(s, "rfilename", ""),
            ),
        )
        ef = expected_file_from_sibling(chosen_vision)
        if ef is not None:
            companions.append(ef)
    tokenizer_files = dir_tokenizer_files or root_tokenizer_files
    companions.extend(sorted(tokenizer_files, key = lambda f: f.path))
    return tuple(companions)


def is_companion_gguf_path(path: str) -> bool:
    """Companion (non-main) GGUF or Strata sidecar downloaded alongside a variant."""
    if is_strata_companion_filename(path) or _is_strata_tokenizer_path(path):
        return True
    return is_gguf_filename(path) and (
        is_mmproj_filename(path) or is_mtp_drafter_path(path) or is_ple_table_filename(path)
    )


def is_main_gguf_variant_path(path: str, variant: str) -> bool:
    """Whether *path* is one of *variant*'s own weight files. Keyed on :func:`gguf_variant_key`, in lockstep with the listers: a row built under one identity and matched under another produces a variant that can be shown but not downloaded."""
    if is_main_strata_filename(path):
        wanted = variant.lower()
        return (
            gguf_variant_key(path).lower() == wanted
            or gguf_variant_family(path).lower() == wanted
            or path.lower() == wanted
        )
    return (
        is_gguf_filename(path)
        and not is_mmproj_filename(path)
        and not is_mtp_drafter_path(path)
        and not is_imatrix_filename(path)
        and not is_ple_table_filename(path)
        # The endian predicate reads a quant TOKEN, so hand it the label: given the qualified key it cannot see a parent-only quant and drops the file, leaving the plan with no main files.
        and not is_big_endian_gguf_path(path, extract_quant_label(path))
        and gguf_variant_key(path).lower() == variant.lower()
    )


def _gguf_rfilename(sibling) -> Optional[str]:
    """The sibling's rfilename when it is a GGUF, else None."""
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
    """Choose the root MTP drafter used by normal llama.cpp discovery, or the loader-compatible nested sidecar required by Qwen3.8 Flash Next."""
    from utils.models.drafters import (
        is_published_drafter_filename,
        split_listing_is_complete,
    )

    gguf_names = [name for sibling in siblings if (name := _gguf_rfilename(sibling))]

    def _complete(name: str) -> bool:
        # Match detect_mtp_file launchability gate; a half-published family must step aside before ranking.
        return split_listing_is_complete(gguf_names, name)

    # Root-level only: the MTP/ subdir copies now share the mtp- prefix too.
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

    # Remote planner cannot read the GGUF header to prove qwen4exp; match the family token.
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
    """Every shard of the MTP sidecar selected by the loader-compatible preference rule."""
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


def preferred_dflash_sibling(
    siblings: Sequence,
    weight_name: Optional[str] = None,
    other_weight_names: Sequence[str] = (),
    model_names: Sequence[Optional[str]] = (),
) -> Optional[object]:
    """The DFlash sidecar to fetch alongside ``weight_name``. Root, or MTP/ for a Qwen4 target (``weight_name`` / ``model_names``), like detect_dflash_file: a nested ``quants/dflash-*.gguf`` is an ordinary weight, and a listing cannot read a header, so matching the basename would plan a whole weight nothing could reject in time. Root first, then dflash_repo_preference_key, as the download, snapshot reuse and offline cache are, so the manifest promises the file the loader launches."""
    from utils.gguf_names import is_dflash_sidecar_path
    from utils.models.drafters.common import is_qwen4_dflash_target

    qwen4 = is_qwen4_dflash_target(*model_names, weight_name)
    candidates = [
        s
        for s in siblings
        if (name := _gguf_rfilename(s)) and is_dflash_sidecar_path(name, qwen4 = qwen4)
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key = lambda s: _dflash_sidecar_rank(
            getattr(s, "rfilename"), weight_name, other_weight_names, qwen4
        ),
    )


def _dflash_sidecar_rank(
    name: str,
    weight_name: Optional[str],
    other_weight_names: Sequence[str],
    qwen4: bool = False,
) -> tuple:
    """Root before MTP/, then the shared basename ranking."""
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
    """Whole DFlash shard family; bounded by max_bytes, and an unknown size stays out. MTP/ copies only for a Qwen4 target."""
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
    shared = set.intersection(*(set(files) for files in packages.values()))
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
    """A recorded manifest holding one whole runtime-spec package, planned as that package: its
    same-quant GGUFs (LFM2.5's vocoder, tokenizer) are members, not competing shard families."""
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
    """*plan* plus what audio.cpp reads beside its GGUF: the voice embeddings in ``<dir>/embeddings/``
    (PocketTTS) and a companion model in the same repo (MioTTS's MioCodec). Otherwise unchanged."""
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


def build_gguf_variant_plans(
    siblings: Sequence, repo_id: Optional[str] = None
) -> dict[str, GgufVariantPlan]:
    """``repo_id`` joins the weight name in the Qwen4 test for MTP/ DFlash sidecars, as _download_dflash decides."""
    # Family grouping keeps the family holding the lexicographically first name, which is the "._" one, so the plan fetched the sidecar and marked the variant complete, leaving header-based local discovery no main GGUF to load.
    siblings = drop_shadowed_appledouble_siblings(list(siblings))
    package_plans = _audio_cpp_package_plans(siblings)
    if package_plans is not None:
        return package_plans
    main: dict[str, list] = {}
    all_mmproj = mmproj_siblings(siblings)
    all_mmproj_filenames = frozenset(
        getattr(s, "rfilename")
        for s in all_mmproj
        if isinstance(getattr(s, "rfilename", None), str)
    )
    all_mmproj_hashes = frozenset(h for h in (sibling_sha256(s) for s in all_mmproj) if h)
    companion = preferred_mmproj_sibling(siblings)
    companion_expected = expected_file_from_sibling(companion) if companion is not None else None
    mtp_expected = mtp_plan_files(siblings)
    common_companions_expected = (companion_expected,) if companion_expected is not None else ()
    engram_expected = engram_table_files(siblings)

    for sibling in siblings:
        name = _gguf_rfilename(sibling)
        if name is None:
            continue
        # Keep companions out of the quant grouping so a drafter never lands in a variant's main files: the root mtp-*.gguf carries a quant label. An imatrix leaves entirely rather than joining companions_expected, since no variant needs llama-quantize's calibration data downloaded.
        if (
            is_mmproj_filename(name)
            or is_mtp_drafter_path(name)
            or is_imatrix_filename(name)
            or is_ple_table_filename(name)
        ):
            continue
        quant = gguf_variant_key(name).lower()
        # The endian predicate reads a quant TOKEN, so a qualified key would make it misread the path and drop the file from every plan.
        if is_big_endian_gguf_path(name, extract_quant_label(name)):
            continue
        main.setdefault(quant, []).append(sibling)

    plans: dict[str, GgufVariantPlan] = {}
    # Every weight in the listing, so the ranking can tell a sidecar naming a neighbouring family from one naming this variant's.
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
        # Per variant, unlike mmproj and the MTP drafter: ranked against the weight being fetched, and against the family plan_from_expected_files KEEPS, or a two-family variant key pairs the wrong sidecar.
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
        expected_files = (
            *main_expected,
            *common_companions_expected,
            *mtp_expected,
            *dflash_expected,
        )
        plans[quant] = _with_engram_tables(
            _with_audio_cpp_extras(
                plan_from_expected_files(
                    quant,
                    expected_files,
                    all_mmproj_filenames = all_mmproj_filenames,
                    all_mmproj_hashes = all_mmproj_hashes,
                ),
                siblings,
            ),
            engram_expected,
        )
    strata_siblings = [
        sibling
        for sibling in siblings
        if isinstance(getattr(sibling, "rfilename", None), str)
        and is_main_strata_filename(getattr(sibling, "rfilename"))
    ]
    strata_key_map = strata_variant_keys(
        (getattr(s, "rfilename") for s in strata_siblings),
        existing_keys = plans.keys(),
    )
    strata_main: dict[str, list] = {}
    for sibling in strata_siblings:
        name = getattr(sibling, "rfilename")
        key = (strata_key_map.get(name) or gguf_variant_key(name)).lower()
        strata_main.setdefault(key, []).append(sibling)

    if strata_main:
        for key, target_siblings in strata_main.items():
            if key in plans:
                continue
            main_expected = tuple(
                file
                for sibling in target_siblings
                if (file := expected_file_from_sibling(sibling)) is not None
            )
            if not main_expected:
                continue
            target_main_path = min(file.path for file in main_expected)
            strata_companions = _strata_companion_files(siblings, target_main_path)
            plans[key] = plan_from_expected_files(
                key,
                (*main_expected, *strata_companions),
                all_mmproj_filenames = all_mmproj_filenames,
                all_mmproj_hashes = all_mmproj_hashes,
            )

    return plans


def plan_for_variant(plans: dict[str, GgufVariantPlan], variant: str) -> Optional[GgufVariantPlan]:
    """A bare quant matches at lookup only when exactly one plan carries it; map keys stay path-based."""
    wanted = (variant or "").strip().lower()
    if not wanted:
        return None
    exact = plans.get(wanted)
    if exact is not None:
        return exact
    # PATH-qualified keys only, not is_qualified_gguf_variant_key: an H3 root stem's bare quant names both partitions, and picking either would load a different task.
    matches = [key for key in plans if "/" in key and bare_quant_alias(key).lower() == wanted]
    return plans[matches[0]] if len(matches) == 1 else None


def precision_folder_plans(siblings: Sequence) -> dict[str, GgufVariantPlan]:
    """Each MLX precision folder (``6-bit/``) as a variant plan over every file in the folder."""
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
    """A GGUF variant's plan, else the MLX precision folder of that name."""
    siblings = list(siblings)
    plan = plan_for_variant(build_gguf_variant_plans(siblings, repo_id), variant)
    if plan is not None:
        return plan
    return precision_folder_plans(siblings).get((variant or "").strip().lower())


def _one_shard_family(main_files: Sequence[ExpectedFile]) -> tuple[ExpectedFile, ...]:
    """Narrow a variant's weight files to the one shard set the loader opens (see ``group_gguf_variant_files``); a genuine split keeps every shard."""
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
    # A discarded family has to leave the plan ENTIRELY: target_filenames, required_hashes and download_size_bytes are what the worker fetches, so leaving the copy there downloaded it, then reclaim deleted it as not-ours (absent from main_hashes) and the job fetched it again.
    kept = {file.path for file in main_files}
    expected = tuple(file for file in expected if file not in all_main or file.path in kept)
    companion_files = tuple(file for file in expected if is_companion_gguf_path(file.path))
    # companion_files also holds the MTP drafter, so keep an mmproj-only view for the manifest-resume fallback.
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
