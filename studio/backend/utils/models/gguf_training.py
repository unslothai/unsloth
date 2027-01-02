# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keep torch and transformers imports out: the server process has no training stack."""

from __future__ import annotations

import json
import re
import os
import sys
from pathlib import Path
from typing import Optional

from loggers import get_logger

logger = get_logger(__name__)

# Mirrors transformers' qwen35 mappings plus EXTRA_GGUF_ARCHS in unsloth/models/gguf_packed_archs.py.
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

GGUF_LORA_RECORD = "unsloth_gguf_lora.json"

# q8_0 halves an f16 adapter and llama.cpp applies it on every backend.
DEFAULT_GGUF_LORA_OUTTYPE = "q8_0"


def gguf_training_platform_block() -> Optional[str]:
    if sys.platform == "darwin":
        return (
            "Training on a GGUF needs an NVIDIA or AMD GPU. On a Mac, train the safetensors "
            "version of this model instead."
        )
    return None


def gguf_training_block_reason(gguf_path: str | os.PathLike) -> Optional[str]:
    from utils.models.gguf_metadata import read_gguf_general_metadata

    meta = read_gguf_general_metadata(
        os.fspath(gguf_path), keys = frozenset({"general.architecture", "general.type"})
    )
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
    """Never downloads; returns the first shard of a split, or None when nothing local matches."""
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
    """Parses the path without resolving it: the snapshot symlink points into blobs/."""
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
    """Never downloads. exact: only the sha256 blob (else the revision), never another revision."""
    if (
        not isinstance(repo, str)
        or repo.count("/") != 1
        or not isinstance(filename, str)
        or not filename
    ):
        return None
    from utils.paths.path_utils import names_own_place

    rel = Path(filename)
    if names_own_place(rel) or ".." in rel.parts:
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
    """Base .gguf behind a GGUF run's output or checkpoint-N folder; None if it is gone or for other folders."""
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
    """Hub base of a GGUF run, so export can refetch it once uncached; None for a local GGUF or other folders."""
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
    """Rename the LoRA GGUF after the base file, not its folder (a hash in HF cache), unless that name is taken."""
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
