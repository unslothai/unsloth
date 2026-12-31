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


BPW_SUFFIX_RE = re.compile(r"-[0-9]+(?:\.[0-9]+)?bpw", re.IGNORECASE)
_FILE_ENDING_RE = re.compile(r"(?:-[0-9]+-of-[0-9]+)?(?:\.gguf)?$", re.IGNORECASE)


def in_tagged_quant_folder(path: str) -> bool:
    """Takes a file path or a path-qualified variant key."""
    *folders, name = path.replace("\\", "/").lower().split("/")
    # `in` first: this runs for every file of every listing.
    return any(
        folder in name and is_tagged_quant_folder(folder, _FILE_ENDING_RE.sub("", name, count = 1))
        for folder in folders
    )


def is_tagged_quant_folder(folder: str, stem: str) -> bool:
    """Q4_K_M-Paired/model-Q4_K_M-Paired is another build than Q4_K_M/model-Q4_K_M; so is RCO-Q4_K_M/.

    Judged on one path: a cache holding only one of the two must name it as the Hub listing does.
    """
    if not folder or not stem.lower().endswith(folder.lower()):
        return False
    quant = GGUF_QUANT_RE.search(folder)
    if quant is None:
        return False
    if quant.start():
        # In model-Q4_K_M/model-Q4_K_M.gguf the prefix is the model's name, not a tag.
        before = stem[: -len(folder)]
        return folder[quant.start() - 1] in "-_" and before.endswith(("-", "_", "."))
    return BPW_SUFFIX_RE.sub("", folder[quant.end() :], count = 1)[:1] in ("-", "_")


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
