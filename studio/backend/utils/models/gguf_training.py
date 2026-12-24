# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LoRA training on a GGUF file (Unsloth's ``gguf_packed = True``): which GGUFs can be trained, which file a
selection trains on, and the record a finished run leaves so chat can run the adapter on that GGUF in llama.cpp.

Nothing here imports torch or transformers: the listing and the start check run in the server process, which has
neither the training stack nor the transformers version packed GGUF loading needs."""

from __future__ import annotations

import json
import re
import os
import sys
from pathlib import Path
from typing import Optional

from loggers import get_logger

logger = get_logger(__name__)

# `general.architecture` values Unsloth's packed GGUF loader maps: transformers' own packed GGUF mappings
# (qwen35, qwen35moe) plus `EXTRA_GGUF_ARCHS` in unsloth/models/gguf_packed_archs.py. A test keeps the two in step.
GGUF_TRAINABLE_ARCHITECTURES = frozenset(
    {
        "qwen35",
        "qwen35moe",
        "llama",
        "mistral",
        "qwen2",
        "qwen3",
        "qwen2moe",
        "qwen3moe",
        "gemma2",
        "gemma3",
        "gemma4",
        "glm5-next",
        "inkling2",
        "inkling2_loop",
        "deepseek41",
        "qwen4exp",
        "lfm2moe",
        "gpt-oss",
        "muse-glimmer",
        "nemochonk",
    }
)

# Written into a GGUF run's output folder; chat reads it to run the LoRA GGUF on the GGUF it was trained on.
GGUF_LORA_RECORD = "unsloth_gguf_lora.json"

# LoRA GGUF type written after a GGUF run. q8_0 halves an f16 adapter and llama.cpp applies it on every backend
# (the adapter matmuls are plain ggml_mul_mat), with no measurable perplexity change over f16 / bf16.
DEFAULT_GGUF_LORA_OUTTYPE = "q8_0"


def gguf_training_platform_block() -> Optional[str]:
    """Why this machine cannot train on a GGUF at all, else None."""
    if sys.platform == "darwin":
        return (
            "Training on a GGUF needs an NVIDIA or AMD GPU. On a Mac, train the safetensors "
            "version of this model instead."
        )
    return None


def gguf_training_block_reason(gguf_path: str | os.PathLike) -> Optional[str]:
    """None when this GGUF file can be LoRA-trained with gguf_packed, else a short reason for the picker."""
    from utils.models.gguf_metadata import read_gguf_general_metadata

    meta = read_gguf_general_metadata(os.fspath(gguf_path))
    if meta is None:
        return "This GGUF file could not be read."
    kind = (meta.get("general.type") or "model").strip().lower()
    if kind == "adapter":
        return "This GGUF is a LoRA adapter, not a model."
    if kind not in ("model", ""):
        return f"This GGUF is a {kind} file, not a model."
    architecture = (meta.get("general.architecture") or "").strip()
    if not architecture:
        return "This GGUF does not name its architecture."
    if architecture not in GGUF_TRAINABLE_ARCHITECTURES:
        return f"Training on '{architecture}' GGUFs is not supported yet."
    return gguf_training_platform_block()


def gguf_architecture(gguf_path: str | os.PathLike) -> Optional[str]:
    from utils.models.gguf_metadata import read_gguf_architecture
    return read_gguf_architecture(os.fspath(gguf_path))


def resolve_training_gguf(
    model_name: str,
    gguf_variant: Optional[str] = None,
    model_local_path: Optional[str] = None,
) -> Optional[str]:
    """The .gguf file (first shard of a split) a training selection loads: a local file, a local folder (its
    `gguf_variant`, else the file chat would load), or a GGUF repo already in the Hugging Face cache. Never
    downloads; None when nothing local matches."""
    from utils.models.model_config import (
        _detect_gguf_from_hf_cache,
        _find_local_gguf_by_variant,
        _iter_hf_cache_snapshots,
        detect_gguf_model,
    )
    from utils.paths import is_local_path, normalize_path

    candidates = []
    if model_local_path:
        candidates.append(normalize_path(model_local_path))
    if is_local_path(model_name):
        candidates.append(normalize_path(model_name))
    for candidate in candidates:
        path = Path(candidate).expanduser()
        try:
            is_dir = path.is_dir()
        except OSError:
            continue
        if is_dir and gguf_variant:
            found = _find_local_gguf_by_variant(str(path), gguf_variant)
        else:
            found = detect_gguf_model(str(path))
        if found:
            return found
    if is_local_path(model_name):
        return None
    snapshots = list(_iter_hf_cache_snapshots(model_name))
    if gguf_variant:
        for snapshot in snapshots:
            found = _find_local_gguf_by_variant(str(snapshot), gguf_variant)
            if found:
                return found
        return None
    best = _detect_gguf_from_hf_cache(model_name)
    for snapshot in snapshots if best else ():
        if (Path(snapshot) / best).exists():
            return detect_gguf_model(str(Path(snapshot) / best))
    return None


def hf_cache_origin(path: str | os.PathLike) -> Optional[dict]:
    """``{"repo", "filename", "revision"}`` for ``.../models--ORG--NAME/snapshots/REV/FILE``, else None. Path only:
    the snapshot symlink points into ``blobs/``."""
    parts = Path(os.path.abspath(os.fspath(path))).parts
    for i in range(len(parts) - 3, 0, -1):
        if parts[i] != "snapshots" or not parts[i - 1].startswith("models--"):
            continue
        org, sep, name = parts[i - 1][len("models--") :].partition("--")
        filename = "/".join(parts[i + 2 :])
        if not (org and sep and name and filename):
            return None
        return {"repo": f"{org}/{name}", "filename": filename, "revision": parts[i + 1]}
    return None


def find_in_hf_cache(
    repo: object,
    filename: object,
    revision: object = None,
    *,
    size: Optional[int] = None,
    sha256: Optional[str] = None,
    exact: bool = False,
) -> Optional[str]:
    """``filename`` of ``repo`` in the current local HF cache (never downloads): blob ``sha256`` first, then
    ``revision``, then newest; another ``size`` never matches. ``exact``: only the ``sha256`` blob (else the
    ``revision``), never another revision."""
    if (
        not isinstance(repo, str)
        or repo.count("/") != 1
        or not isinstance(filename, str)
        or not filename
    ):
        return None
    rel = Path(filename)
    if rel.is_absolute() or ".." in rel.parts:
        return None
    from utils.models.model_config import _iter_hf_cache_snapshots

    from utils.models.gguf_lora import _size_matches

    matches = [Path(s) / rel for s in _iter_hf_cache_snapshots(repo) or ()]
    matches = [m for m in matches if _size_matches(m, size)]
    if not matches:
        return None
    if sha256:
        for candidate in matches:
            try:
                if candidate.resolve().name.lower() == sha256.lower():
                    return str(candidate.absolute())
            except OSError:
                continue
        if exact:
            return None
    for candidate in matches:
        if (
            isinstance(revision, str)
            and revision
            and candidate.parents[len(rel.parts) - 1].name == revision
        ):
            return str(candidate.absolute())
    return None if exact else str(matches[0].absolute())


def record_base_in_hf_cache(
    record: dict,
    *,
    size: Optional[int] = None,
    sha256: Optional[str] = None,
    exact: bool = False,
) -> Optional[str]:
    return find_in_hf_cache(
        record.get("base_repo"),
        record.get("base_filename"),
        record.get("base_revision"),
        size = size,
        sha256 = sha256,
        exact = exact,
    )


def write_gguf_lora_record(
    output_dir: str | os.PathLike,
    *,
    base_gguf: str,
    lora_gguf: str,
    outtype: str,
    architecture: Optional[str] = None,
    base_repo: Optional[str] = None,
    base_variant: Optional[str] = None,
) -> Path:
    # Repo + filename + revision of an HF cache base let chat find it after the cache moves.
    origin = hf_cache_origin(base_gguf) or {}
    if base_repo is not None and origin.get("repo", "").lower() != base_repo.lower():
        origin = {}
    record = {
        "base_gguf": os.path.abspath(base_gguf),
        "lora_gguf": os.path.basename(lora_gguf),
        "outtype": outtype,
        "architecture": architecture,
        "base_repo": base_repo or origin.get("repo"),
        "base_variant": base_variant,
        "base_filename": origin.get("filename"),
        "base_revision": origin.get("revision"),
    }
    path = Path(output_dir) / GGUF_LORA_RECORD
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent = 2), encoding = "utf-8")
    os.replace(tmp, path)
    return path


def read_gguf_lora_record(folder: str | os.PathLike) -> Optional[dict]:
    """The record a GGUF run wrote, with `lora_gguf` resolved to a path inside `folder`; None if absent/invalid."""
    path = Path(folder) / GGUF_LORA_RECORD
    try:
        record = json.loads(path.read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict):
        return None
    base, lora = record.get("base_gguf"), record.get("lora_gguf")
    if not isinstance(base, str) or not isinstance(lora, str) or os.path.basename(lora) != lora:
        return None
    record["lora_gguf_path"] = str(Path(folder) / lora)
    return record


def gguf_training_base(checkpoint_path: str | os.PathLike) -> Optional[str]:
    """The base .gguf a GGUF run's adapter (its output folder or a checkpoint-N inside it) was trained on, when it
    still exists; None for every other folder. Read from adapter_config.json (`unsloth_gguf_file`) or the record."""
    try:
        folder = Path(checkpoint_path).expanduser()
        if not folder.is_dir():
            return None
    except (OSError, ValueError, TypeError):
        return None
    for candidate in (folder, folder.parent):
        base = None
        try:
            config = json.loads((candidate / "adapter_config.json").read_text(encoding = "utf-8"))
            base = config.get("unsloth_gguf_file") if isinstance(config, dict) else None
        except (OSError, ValueError):
            pass
        record = None
        if not isinstance(base, str):
            record = read_gguf_lora_record(candidate)
            base = record.get("base_gguf") if record else None
        if not isinstance(base, str) or not base.lower().endswith(".gguf"):
            continue
        if os.path.isfile(base):
            return os.path.abspath(base)
        # Export loads these weights: only the trained-on blob / revision, never a newer one.
        from utils.models.gguf_lora import lora_stamp_identity

        size, sha256 = lora_stamp_identity(candidate, record)
        moved = (
            record_base_in_hf_cache(record, size = size, sha256 = sha256, exact = True)
            if record
            else None
        )
        if moved is None:
            origin = hf_cache_origin(base)
            if origin:
                moved = find_in_hf_cache(
                    origin["repo"],
                    origin["filename"],
                    origin["revision"],
                    size = size,
                    sha256 = sha256,
                    exact = True,
                )
        if moved is not None:
            return moved
    return None


def gguf_training_origin(checkpoint_path: str | os.PathLike) -> Optional[dict]:
    """``{"repo", "filename", "revision", "architecture"}`` of the Hub GGUF a GGUF run's adapter (its output folder or a checkpoint-N
    inside it) was trained on, from its record or the HF cache path it stored; None for a local GGUF or any other
    folder. Lets export fetch the base again once the cache it was trained from is gone."""
    try:
        folder = Path(checkpoint_path).expanduser()
        if not folder.is_dir():
            return None
    except (OSError, ValueError, TypeError):
        return None
    for candidate in (folder, folder.parent):
        base = None
        try:
            config = json.loads((candidate / "adapter_config.json").read_text(encoding = "utf-8"))
            base = config.get("unsloth_gguf_file") if isinstance(config, dict) else None
        except (OSError, ValueError):
            pass
        record = read_gguf_lora_record(candidate) or {}
        if not isinstance(base, str):
            base = record.get("base_gguf")
        if not isinstance(base, str) or not base.lower().endswith(".gguf"):
            continue
        repo, filename = record.get("base_repo"), record.get("base_filename")
        if (
            isinstance(repo, str)
            and isinstance(filename, str)
            and repo.count("/") == 1
            and filename
        ):
            revision = record.get("base_revision")
            origin = {
                "repo": repo,
                "filename": filename,
                "revision": revision if isinstance(revision, str) and revision else None,
            }
        else:
            origin = hf_cache_origin(base)
        if origin is not None:
            architecture = record.get("architecture")
            if not isinstance(architecture, str) and candidate == folder:
                # A checkpoint-N stores only the base path; its run's record holds the architecture.
                parent = read_gguf_lora_record(folder.parent) or {}
                if os.path.basename(str(parent.get("base_gguf"))) == os.path.basename(base):
                    architecture = parent.get("architecture")
            origin["architecture"] = architecture if isinstance(architecture, str) else None
        return origin
    return None


def gguf_run_base(folder: str | os.PathLike) -> Optional[dict]:
    from utils.models.model_config import _quant_token_with_bpw

    folder = Path(folder)

    def _read(name: str) -> dict:
        try:
            value = json.loads((folder / name).read_text(encoding = "utf-8-sig"))
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    record, config = _read(GGUF_LORA_RECORD), _read("adapter_config.json")
    for base in (
        config.get("unsloth_gguf_file"),
        _read("unsloth_gguf.json").get("gguf_file"),
        record.get("base_gguf"),
    ):
        if isinstance(base, str) and base.lower().endswith(".gguf"):
            break
    else:
        return None
    folder_base = config.get("base_model_name_or_path")
    if not os.path.isabs(base) and isinstance(folder_base, str) and os.path.isabs(folder_base):
        base = os.path.join(folder_base, base)
    origin = hf_cache_origin(base)
    if origin:
        repo, filename = origin["repo"], origin["filename"]
    else:
        repo = record.get("base_repo") if isinstance(record.get("base_repo"), str) else None
        filename = base.replace("\\", "/").rsplit("/", 1)[-1]
    return {"repo": repo, "filename": filename, "quant": _quant_token_with_bpw(filename)}


def name_lora_gguf_after_base(lora_gguf: str | os.PathLike, base_gguf: str, outtype: str) -> Path:
    """Rename `<folder>-lora-<type>.gguf` (the converter names it after the base's folder, a Hub snapshot hash for a
    cached GGUF) to `<base GGUF stem>-lora-<type>.gguf`, unless that name is taken. Returns the final path."""
    path = Path(lora_gguf)
    stem = Path(base_gguf).name
    stem = stem[: -len(".gguf")] if stem.lower().endswith(".gguf") else stem
    stem = re.sub(r"-0*1-of-\d+$", "", stem)
    target = path.with_name(f"{stem}-lora-{outtype}.gguf")
    if target == path or target.exists():
        return path
    try:
        os.replace(path, target)
    except OSError:
        return path
    return target


def record_exported_gguf_lora(
    directory: str | os.PathLike, lora_ggufs: list, base_gguf: str, outtype: str
) -> list:
    """Name an exported LoRA GGUF after its base and write the record chat reads to run it on that base."""
    final = [str(name_lora_gguf_after_base(p, base_gguf, outtype)) for p in lora_ggufs]
    if final:
        write_gguf_lora_record(
            directory,
            base_gguf = base_gguf,
            lora_gguf = final[0],
            outtype = outtype,
            architecture = gguf_architecture(base_gguf),
        )
    return final
