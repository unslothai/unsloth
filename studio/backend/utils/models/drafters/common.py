# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Primitives shared by every speculative drafter kind. MTP, DSpark and DFlash all pair a sidecar with a main weight by name, resolve a launch path through a split set, and answer whether that set is complete; those rules live here, once, so a change to the pairing rule cannot reach one kind and miss another. Nothing here is DFlash specific."""

import os
import re
import sys
from pathlib import Path
from typing import Iterable, Optional


# Imported per call: model_config imports this module.
def is_published_drafter_filename(
    name: str,
    *,
    kind: str,
    allow_legacy_suffix: bool = True,
) -> bool:
    lower = Path(name).name.lower()
    if not lower.endswith(".gguf"):
        return False
    stem = re.sub(r"-[0-9]{5}-of-[0-9]{5}$", "", Path(lower).stem)
    return lower.startswith(f"{kind}-") or (allow_legacy_suffix and stem.endswith(f"-{kind}"))


def _drafter_pairing_stem(name: str, *, kind: str) -> str:
    stem = Path(name).stem.lower()
    if stem.startswith(f"{kind}-"):
        stem = stem[len(kind) + 1 :]
    stem = re.sub(r"-[0-9]{5}-of-[0-9]{5}$", "", stem)
    stem = re.sub(r"_old$", "", stem)
    if stem.endswith(f"-{kind}"):
        stem = stem[: -(len(kind) + 1)]
    from utils.models.model_config import _GGUF_KNOWN_QUANT_RE

    stem = re.sub(
        rf"-(?:{_GGUF_KNOWN_QUANT_RE.pattern})(?:-[0-9]+(?:\.[0-9]+)?bpw)?$",
        "",
        stem,
        flags = re.IGNORECASE,
    )
    # MTP only: -shared marks a borrowed head's form, not the family.
    if kind == "mtp":
        stem = re.sub(r"-shared$", "", stem)
    return stem


def _drafter_matches_weight(candidate_name: str, weight_name: Optional[str], *, kind: str) -> bool:
    if weight_name is None:
        return True
    stem = _drafter_pairing_stem(candidate_name, kind = kind)
    weight = weight_name.lower()
    return (
        bool(stem)
        and weight.startswith(stem)
        and (len(weight) == len(stem) or not weight[len(stem)].isalnum())
    )


def _drafter_stem_rank(candidate_name: str, *, kind: str) -> int:
    return -len(_drafter_pairing_stem(candidate_name, kind = kind) or "")


def _drafter_launch_path(candidate: Path) -> str:
    """Split copies keep the snapshot path: the blob target lacks sibling shard names."""
    from utils.models.model_config import _GGUF_SPLIT_FILE_RE, _local_gguf_load_path

    loadable = _local_gguf_load_path(candidate)
    if _GGUF_SPLIT_FILE_RE.match(loadable.name):
        return str(loadable)
    return str(loadable.resolve())


def _drafter_split_is_complete(candidate: Path) -> bool:
    from utils.models.model_config import colocated_split_shards
    try:
        _, complete = colocated_split_shards(candidate)
    except OSError:
        return False
    return complete


def _drafter_total_size(candidate: Path) -> int:
    """Sum all shards, or a split copy outranks a smaller single file."""
    from utils.models.model_config import colocated_split_shards
    try:
        shards, _ = colocated_split_shards(candidate)
        return sum(shard.stat().st_size for shard in shards)
    except OSError:
        return sys.maxsize


def _drafter_names_other_weight(
    candidate_name: str,
    weight_name: Optional[str],
    other_weight_names: Iterable[str],
    *,
    kind: str = "dflash",
) -> bool:
    """A sidecar naming no family stays eligible."""
    if weight_name is None:
        return False
    if _drafter_matches_weight(candidate_name, weight_name, kind = kind):
        return False
    return any(
        _drafter_matches_weight(candidate_name, other, kind = kind) for other in other_weight_names
    )


_LISTED_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def split_listing_is_complete(names: Iterable[str], name: str) -> bool:
    match = _LISTED_SHARD_RE.match(Path(name).name)
    if not match:
        return True
    stem, total = match.group(1), int(match.group(3))
    parent = Path(name).parent
    sibling = re.compile(
        r"^" + re.escape(stem) + r"-(\d{5})-of-" + re.escape(match.group(3)) + r"\.gguf$",
        re.IGNORECASE,
    )
    # A stray 00003-of-00002 must not complete a split set.
    seen = set()
    for other in names:
        if Path(other).parent != parent:
            continue
        found = sibling.match(Path(other).name)
        if not found:
            continue
        index = int(found.group(1))
        if 1 <= index <= total:
            seen.add(index)
    return len(seen) == total


def is_qwen4_dflash_target(*names: Optional[str]) -> bool:
    """Never match by architecture: Flash-Next shares qwen4exp."""
    try:
        from core.inference.llama_cpp import _is_qwen4_family
    except Exception:
        return False
    return _is_qwen4_family(names)
