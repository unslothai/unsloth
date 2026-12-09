# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Standard-library-only GGUF filename rules shared by discovery and loading."""

from __future__ import annotations

import re
from typing import Optional

# NVFP is the quant only last in the name (Model-NVFP4.gguf, NVFP4/); mid-name it is part of a
# community model name (Qwen3.8-27B-NVFP4-MTP-HIGH). MXFP predates NVFP, so it matches anywhere.
GGUF_QUANT_RE = re.compile(
    r"(UD-)?"
    r"(MXFP[0-9]+(?:_[A-Z0-9]+)*"
    r"|NVFP[0-9]+(?:_[A-Z0-9]+)*"
    r"(?=(?:-[0-9]+(?:[.][0-9]+)?bpw)?(?:-[0-9]{3,}-of-[0-9]{3,})?(?:[.]gguf)?$)"
    r"|IQ[0-9]+_[A-Z]+(?:_[A-Z0-9]+)?"
    r"|P?TQ[0-9]+_[0-9]+"
    r"|Q[0-9]+_K_[A-Z]+"
    r"|P?Q[0-9]+_(?:[0-9]+(?:_G[0-9]+)?|G[0-9]+)"
    r"|Q[0-9]+_K"
    r"|BF16|F16|F32)",
    re.IGNORECASE,
)


def is_mmproj_filename(filename: str) -> bool:
    return "mmproj" in filename.lower()


IMATRIX_TOKEN_RE = re.compile(r"^imatrix(?:[._\-]|$)|[._\-]imatrix$", re.IGNORECASE)
# Quant label then imatrix marks weights; float labels and .imatrix (calibration files) do not.
IMATRIX_WEIGHTED_RE = re.compile(
    r"[._\-](?:I?Q[0-9]+_|P?TQ[0-9]+_|(?:MX|NV)FP[0-9])[^/]*[_\-]imatrix$", re.IGNORECASE
)


def is_imatrix_filename(path: str) -> bool:
    name = path.replace("\\", "/").rsplit("/", 1)[-1]
    stem = name.rsplit(".", 1)[0] if "." in name else name
    if IMATRIX_TOKEN_RE.search(stem) and not IMATRIX_WEIGHTED_RE.search(stem):
        return True
    return name.lower().endswith(".imatrix")


DRAFTER_KINDS = ("mtp", "dspark", "dflash", "eagle3", "lilicorr")

# mtp/ and dspark/ are always a companion folder; dflash/ is a family name users pick for weights.
DRAFTER_DIR_KINDS = ("mtp", "dspark")

# Names continuing beyond the quant may identify real models.
DSPARK_BEFORE_QUANT_RE = re.compile(
    rf"-dspark-(?:{GGUF_QUANT_RE.pattern})(?:-[0-9]{{5}}-of-[0-9]{{5}})?\.gguf$",
    re.IGNORECASE,
)


def drafter_path_kind(path: str) -> Optional[str]:
    """Match exact directories or basename prefixes, never family-name substrings."""
    p = path.replace("\\", "/").lower()
    if not p.endswith(".gguf"):
        return None
    parts = [segment for segment in p.split("/") if segment]
    name, parents = parts[-1], parts[:-1]
    for kind in DRAFTER_KINDS:
        if name.startswith(f"{kind}-"):
            return kind
    for kind in DRAFTER_DIR_KINDS:
        if kind in parents:
            return kind
    return None


# Folder a DFlash sidecar may ship in beside the MTP drafters (MTP/dflash-<model>-Q8_0.gguf). Qwen4 only for now.
DFLASH_SIDECAR_DIR = "mtp"


def dflash_sidecar_depth(path: str, *, qwen4: bool = False) -> Optional[int]:
    """0 for a root dflash- GGUF, 1 for one directly under MTP/ when the target is Qwen4, None otherwise: a dflash- file in any other folder (or under MTP/ of another model) is a weight."""
    parts = [segment for segment in path.replace("\\", "/").split("/") if segment]
    if not parts or drafter_path_kind(parts[-1]) != "dflash":
        return None
    if len(parts) == 1:
        return 0
    if qwen4 and len(parts) == 2 and parts[0].lower() == DFLASH_SIDECAR_DIR:
        return 1
    return None


def is_dflash_sidecar_path(path: str, *, qwen4: bool = False) -> bool:
    return dflash_sidecar_depth(path, qwen4 = qwen4) is not None


def is_mtp_drafter_path(path: str) -> bool:
    if drafter_path_kind(path) is not None:
        return True
    p = path.replace("\\", "/").lower()
    return p.endswith(".gguf") and DSPARK_BEFORE_QUANT_RE.search(p.rsplit("/", 1)[-1]) is not None


# Standalone per-layer embeddings (PLE) lookup tables (e.g. Qwen4-35B-A3B-PLE-Q4.gguf)
# are Strata sidecars, not launchable GGUF models.
PLE_TABLE_GGUF_RE = re.compile(r"(?:^|[-_/])ple[-_][a-z0-9_]+\.gguf$", re.IGNORECASE)


def is_ple_table_filename(path: str) -> bool:
    p = path.replace("\\", "/")
    return p.lower().endswith(".gguf") and PLE_TABLE_GGUF_RE.search(p) is not None


STRATA_SPLIT_RE = re.compile(r"\.strata\.part-[a-z0-9]+$", re.IGNORECASE)
_STRATA_COMPANION_TOKEN_RE = re.compile(r"(?:^|[-_])(mtp|vision|engram)(?:[-_]|$)", re.IGNORECASE)
_STRATA_LOOP_RE = re.compile(r"(?:^|[-_])loop\.safetensors$", re.IGNORECASE)
_STRATA_SQ_RE = re.compile(r"(?:^|[-_])(SQ(?:v[0-9]+)?-[0-9]+(?:[A-Za-z0-9._-]*)?)$", re.IGNORECASE)
_STRATA_PACK_RE = re.compile(
    r"(?:^|[-_])(compact|balanced|ultra|fast|quality|mini|small|medium|large|max|lite|pro|full)$",
    re.IGNORECASE,
)


def is_strata_filename(path: str) -> bool:
    p = path.replace("\\", "/").lower()
    return p.endswith(".strata") or STRATA_SPLIT_RE.search(p) is not None


def strata_base_filename(path: str) -> str:
    """Collapse split ``.strata.part-aa`` names to their shared ``.strata`` base path."""
    return STRATA_SPLIT_RE.sub(".strata", path)


def _strata_stem(path: str) -> str:
    name = strata_base_filename(path.replace("\\", "/")).rsplit("/", 1)[-1]
    if name.lower().endswith(".strata"):
        return name[: -len(".strata")]
    return name


def _strata_companion_kind(path: str) -> Optional[str]:
    if not is_strata_filename(path):
        return None
    match = _STRATA_COMPANION_TOKEN_RE.search(_strata_stem(path))
    return match.group(1).lower() if match else None


def is_strata_companion_filename(path: str) -> bool:
    return _strata_companion_kind(path) is not None


def is_strata_vision_filename(path: str) -> bool:
    return _strata_companion_kind(path) == "vision"


def is_strata_mtp_filename(path: str) -> bool:
    return _strata_companion_kind(path) == "mtp"


def is_strata_engram_filename(path: str) -> bool:
    return _strata_companion_kind(path) == "engram"


def is_main_strata_filename(path: str) -> bool:
    return is_strata_filename(path) and not is_strata_companion_filename(path)


def is_strata_loop_filename(path: str) -> bool:
    name = path.replace("\\", "/").rsplit("/", 1)[-1]
    return _STRATA_LOOP_RE.search(name) is not None


def extract_strata_variant_label(path: str) -> str:
    """Extract a concise variant label from a .strata filename (e.g. Balanced, Compact, SQ-64)."""
    stem = _strata_stem(path)
    sq = _STRATA_SQ_RE.search(stem)
    if sq:
        return sq.group(1)
    pack = _STRATA_PACK_RE.search(stem)
    if pack:
        return pack.group(1)
    quant = GGUF_QUANT_RE.search(stem)
    if quant:
        return quant.group(0)
    return stem
