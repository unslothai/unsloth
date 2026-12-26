# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Hub, snapshot and offline lookup rank speed-first; detect_mtp_file ranks size-first."""

import os
from pathlib import Path
from typing import Iterable, Optional

from utils.models.drafters.common import (
    _drafter_matches_weight,
    _drafter_names_other_weight,
    _drafter_stem_rank,
)


def dspark_precision_rank(name: str) -> int:
    """Q8_0 first per DSpark's model card; hub download and VRAM budget must match."""
    base = Path(name).name.lower()
    if "-q8_0" in base:
        return 0
    if "-q4_0" in base:
        return 1
    if "-bf16" in base or "-f16" in base:
        return 2
    return 3


_INKLING_DSPARK_MAINLINE_ENV = "UNSLOTH_INKLING_DSPARK_MAINLINE"
_INKLING_DSPARK_ROOT = "dspark-inkling-2-mini-q8_0.gguf"
PREFERRED_DSPARK_FILENAMES = frozenset({"dspark-inkling-2-mini-q8_0_old.gguf"})


def dspark_preferred_first(name: str) -> int:
    base = Path(name).name.lower()
    if (
        base == _INKLING_DSPARK_ROOT
        and os.environ.get(_INKLING_DSPARK_MAINLINE_ENV, "").strip() != "0"
    ):
        return -1
    return 0 if base in PREFERRED_DSPARK_FILENAMES else 1


def dspark_preference_key(name: str) -> tuple[int, int, str]:
    return dspark_preferred_first(name), dspark_precision_rank(name), Path(name).name.lower()


def mtp_precision_rank(name: str) -> int:
    base = Path(name).name.lower()
    if "-q8_0" in base:
        return 0
    if "-q6_k" in base:
        return 1
    if "-q5_k" in base:
        return 2
    if "-q4_k" in base or "-q4_0" in base:
        return 3
    if "-bf16" in base or "-f16" in base:
        return 4
    return 5


def mtp_preference_key(name: str) -> tuple[int, int, str]:
    """A -shared- MTP head cannot load alone for --fit."""
    borrows = 1 if "shared" in Path(name).name.lower() else 0
    return mtp_precision_rank(name), borrows, Path(name).name.lower()


dflash_precision_rank = dspark_precision_rank


def dflash_preference_key(name: str) -> tuple[int, str]:
    return dflash_precision_rank(name), Path(name).name.lower()


def dflash_is_small(name: str) -> bool:
    return "-q4_k_m" in Path(name).name.lower()


def dflash_repo_preference_key(
    name: str,
    weight_name: Optional[str] = None,
    other_weight_names: Iterable[str] = (),
) -> tuple[int, int, int, str]:
    precision, sort_name = dflash_preference_key(name)
    if weight_name is not None and _drafter_matches_weight(name, weight_name, kind = "dflash"):
        return 0, _drafter_stem_rank(name, kind = "dflash"), precision, sort_name
    foreign = _drafter_names_other_weight(name, weight_name, other_weight_names)
    return 2 if foreign else 1, 0, precision, sort_name
