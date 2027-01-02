# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
from typing import Optional

# NVFP is a quant only at the end of a name; mid-name it is part of a model name.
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
# A quant label before imatrix marks weights, not calibration files.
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

# dflash/ is left out: users name weight folders after that family.
DRAFTER_DIR_KINDS = ("mtp", "dspark")

DSPARK_BEFORE_QUANT_RE = re.compile(
    rf"-dspark-(?:{GGUF_QUANT_RE.pattern})(?:-[0-9]{{5}}-of-[0-9]{{5}})?\.gguf$",
    re.IGNORECASE,
)


def drafter_path_kind(path: str) -> Optional[str]:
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


DFLASH_SIDECAR_DIR = "mtp"


def dflash_sidecar_depth(path: str, *, qwen4: bool = False) -> Optional[int]:
    """0: root dflash- GGUF; 1: under MTP/ (Qwen4 only); else None."""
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


# Publishers write minimax_h3_fl2va_pruned-Q4_K, MiniMax-H3-FL2VA-Pruned-Q4_K_M or NAME-MiniMax-H3-Ref2VA. The task must
# follow H3 at once: MiniMax-H3-Prompt-Rewriter-Qwen3.8-27B-FL2VA is a chat model.
_H3_PARTITION_RE = re.compile(
    r"(?:^|[-_. ])(?:minimax[-_. ]?)?h3[-_. ]+(fl2va|ref2va)(?![a-z0-9])", re.IGNORECASE
)
_H3_TASK_RE = re.compile(r"(?:^|[-_. ])(fl2v|ref2v)a?(?![a-z0-9])", re.IGNORECASE)
_H3_PRUNED_RE = re.compile(r"(?:^|[-_. ])pruned(?![a-z0-9])", re.IGNORECASE)


def _h3_leaf(name: Optional[str]) -> str:
    return str(name or "").strip().replace("\\", "/").rsplit("/", 1)[-1]


def h3_named_task(name: Optional[str]) -> Optional[str]:
    """The mode that a file already known as MiniMax-H3 names; None for no mode, or both (a merge of the two)."""
    found = {m.group(1).lower() + "a" for m in _H3_TASK_RE.finditer(_h3_leaf(name))}
    return found.pop() if len(found) == 1 else None


def h3_partition(name: Optional[str]) -> Optional[str]:
    """ "fl2va" or "ref2va" when a file name or variant key names a MiniMax-H3 video transformer."""
    return h3_named_task(name) if _H3_PARTITION_RE.search(_h3_leaf(name)) else None


def is_h3_gguf(name: Optional[str]) -> bool:
    leaf = _h3_leaf(name)
    return leaf.lower().endswith(".gguf") and _H3_PARTITION_RE.search(leaf) is not None


def h3_name_is_pruned(name: Optional[str]) -> bool:
    return _H3_PRUNED_RE.search(_h3_leaf(name)) is not None
