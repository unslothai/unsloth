# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import logging
import os
from pathlib import Path
from typing import Callable, Optional

from utils.gguf_names import DFLASH_SIDECAR_DIR
from utils.models.gguf_metadata import read_gguf_architecture
from utils.models.drafters.common import (
    is_qwen4_dflash_target,
    _drafter_launch_path,
    _drafter_matches_weight,
    _drafter_names_other_weight,
    _drafter_split_is_complete,
    _drafter_stem_rank,
    _drafter_total_size,
)
from utils.models.drafters.preference import (
    dflash_precision_rank,
    dflash_preference_key,
    dflash_repo_preference_key,
)

logger = logging.getLogger(__name__)


def is_dflash_architecture(path: str) -> bool:
    """Downloads trust only the header: a dflash- filename can name a real weight."""
    return (read_gguf_architecture(str(path)) or "").lower() == "dflash"


def detect_dflash_file(
    path: str,
    search_root: Optional[str] = None,
    accept: Optional[Callable[[str], bool]] = None,
    qwen4: Optional[bool] = None,
) -> Optional[str]:
    """Searches the root, plus MTP/ for Qwen4 targets; never dflash/, a family name for real weights."""
    from utils.models.model_config import _local_gguf_load_path

    def _rank(candidate: Path) -> tuple[int, int, int, int, int, str]:
        paired = _drafter_matches_weight(candidate.name, weight_name, kind = "dflash")
        return (
            1 if candidate in in_mtp_dir else 0,
            0 if paired else 1,
            _drafter_stem_rank(candidate.name, kind = "dflash") if paired else 0,
            dflash_precision_rank(candidate.name),
            _drafter_total_size(candidate),
            candidate.name.lower(),
        )

    p = Path(path)
    weight_name = p.name if p.suffix.lower() == ".gguf" else None
    if qwen4 is None:
        qwen4 = is_qwen4_dflash_target(str(path), search_root)
    start_dir = p.parent if p.is_file() else p
    # Not assets/: the sidecar names no family, so it is ambiguous in Hermes' shared pool.
    dirs = [start_dir]
    if search_root is not None:
        dirs.append(Path(search_root))

    candidates: list[Path] = []
    in_mtp_dir: set[Path] = set()
    other_weights: list[str] = []
    seen: set[Path] = set()
    for root in dict.fromkeys(dirs):
        try:
            entries = list(root.iterdir())
        except OSError:
            continue
        nested: list[Path] = []
        for entry in entries if qwen4 else ():
            if entry.name.lower() == DFLASH_SIDECAR_DIR:
                try:
                    if entry.is_dir():
                        nested.extend(
                            p for p in entry.iterdir() if p.name.lower().startswith("dflash-")
                        )
                except OSError:
                    continue
        for candidate in [*entries, *nested]:
            lower = candidate.name.lower()
            if not lower.endswith(".gguf"):
                continue
            # Prefix only: a -dflash suffix file would also be a selectable main model (#7811).
            if not lower.startswith("dflash-"):
                other_weights.append(candidate.name)
                continue
            try:
                launch = _local_gguf_load_path(candidate)
                # is_file() rejects dangling symlinks and directories.
                if not (launch.is_file() and _drafter_split_is_complete(launch)):
                    continue
                resolved = launch.resolve()
            except OSError:
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            candidates.append(launch)
            if candidate in nested:
                in_mtp_dir.add(launch)

    # A neighbour weight's drafter passes the architecture check.
    if weight_name is not None and other_weights:
        kept: list[Path] = []
        for candidate in candidates:
            if _drafter_names_other_weight(candidate.name, weight_name, other_weights):
                logger.info(
                    "detect_dflash_file: dropped %s (names another weight in this folder)",
                    candidate.name,
                )
                continue
            kept.append(candidate)
        candidates = kept

    for candidate in sorted(candidates, key = _rank):
        # Check before reading: under a native grant a symlink may leave the lease.
        try:
            launch = _drafter_launch_path(candidate)
        except OSError:
            continue
        if accept is not None and not accept(launch):
            logger.info(
                "detect_dflash_file: dropped %s (outside the granted directory)",
                candidate.name,
            )
            continue
        if not is_dflash_architecture(launch):
            logger.info(
                "detect_dflash_file: dropped %s (architecture %r is not dflash)",
                candidate.name,
                read_gguf_architecture(launch),
            )
            continue
        logger.info("Detected DFlash drafter: %s", launch)
        return launch
    return None
