# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One of Unsloth's own quantized transformer files, picked from a local folder: loads as its base pipeline
does at that precision, with this file in place of the download. Torch-free at import."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional


class OwnPrequantFile(str):
    """The resolved path of a picked file. Only ``own_prequant_file`` makes one: a request, recipe or tool can
    send text but not this type, so a ``transformer_prequant_path`` it names still meets the operator allowlist."""

    scheme: str
    base: str
    # The pick as the user made it: the loaded model goes by these, so a request, a reload and an account
    # check name the file and not the pipeline under it.
    folder: str
    filename: str
    # What the prequant sources call this container: the rotated INT8 layout is told by its name.
    hosted_name: str
    display_repo_id: Optional[str] = None


def _official_base(base: Any) -> bool:
    """The header is the file's own word: it may name a Hub repo Studio trusts as a pipeline, never a path."""
    from .diffusion import _is_trusted_diffusion_repo
    from .diffusion_families import _is_local_path
    from .diffusion_prequant import _HUB_REPO_ID

    return (
        isinstance(base, str)
        and bool(_HUB_REPO_ID.fullmatch(base))
        and not _is_local_path(base)
        and _is_trusted_diffusion_repo(base)
    )


def own_prequant_file(folder: Optional[str], filename: Optional[str]) -> Optional[OwnPrequantFile]:
    """The caller has passed the checks of a local single-file pick. Reads the header alone; never a pickle."""
    if not folder or not str(filename or "").lower().endswith(".safetensors"):
        return None
    from .diffusion_families import canonical_base, resolve_local_gguf_child
    from .diffusion_prequant import (
        DEFAULT_PREQUANT_COMPONENT,
        PREQUANT_FORMAT_ROTATED,
        PREQUANT_FORMATS,
    )
    from .prequant_safetensors import read_prequant_header

    try:
        root = Path(folder).expanduser()
        if not root.is_dir():
            return None
        path = resolve_local_gguf_child(root, str(filename))
    except (OSError, RuntimeError, ValueError):
        return None
    if path.suffix.lower() != ".safetensors":
        return None
    header = read_prequant_header(str(path))
    if not header or header["format"] not in PREQUANT_FORMATS:
        return None
    stated = header["metadata"]
    scheme, base = stated.get("scheme"), stated.get("base_model_id")
    if not isinstance(scheme, str) or not scheme or not _official_base(base):
        return None
    if (stated.get("component") or DEFAULT_PREQUANT_COMPONENT) != DEFAULT_PREQUANT_COMPONENT:
        return None
    from .diffusion_transformer_quant import normalize_transformer_quant

    try:
        if normalize_transformer_quant(scheme) != scheme:
            return None
    except ValueError:
        return None
    own = OwnPrequantFile(path)
    own.scheme, own.base = scheme, canonical_base(base)
    own.folder, own.filename = str(folder), str(filename)
    stem = path.stem
    if header["format"] == PREQUANT_FORMAT_ROTATED and not stem.lower().endswith("-convrot"):
        stem += "-ConvRot"
    own.hosted_name = f"{stem}.safetensors"
    return own


def own_file_on_disk(own: OwnPrequantFile) -> str:
    """Looked up again when it is opened: the load may start minutes after the pick was checked, and a link put
    there since must not lead anywhere else."""
    from .diffusion_families import resolve_local_gguf_child

    try:
        if str(resolve_local_gguf_child(Path(own.folder).expanduser(), own.filename)) == str(own):
            return str(own)
    except (OSError, RuntimeError, ValueError):
        pass
    raise FileNotFoundError(f"{Path(own.filename).name} is no longer the file that was picked")


def own_file_base(own: OwnPrequantFile, base_repo: Optional[str]) -> str:
    """The pipeline the file is loaded into: the base it was made for, or the caller's own copy of it."""
    from .diffusion_families import companion_base
    from .diffusion_prequant import _same_base_model

    asked, made_for = (base_repo or "").strip(), own.base
    # A companion base stands in for a file whose own repo is gated; the pipeline itself is the file's.
    if not asked or asked.lower() == str(companion_base(made_for) or "").lower():
        return made_for
    if _same_base_model(asked, made_for):
        return asked
    raise ValueError(
        f"{Path(own.filename).name} holds the {own.scheme.upper()} transformer of {made_for}, so it cannot run with "
        f"{asked} as the base model. Clear the base model, or set it to {made_for}."
    )


def check_own_file_request(
    own: OwnPrequantFile,
    fam: Any,
    *,
    transformer_quant: Optional[str] = None,
    has_lora: bool = False,
    component_files: bool = False,
) -> None:
    from .diffusion_denoiser_prequant import hosted_int8_takes_loras
    from .diffusion_transformer_quant import TQ_AUTO, TQ_INT8, normalize_transformer_quant

    name, scheme = Path(own.filename).name, own.scheme.upper()
    pinned = normalize_transformer_quant(transformer_quant)
    if pinned not in (None, TQ_AUTO, own.scheme):
        raise ValueError(
            f"{name} already holds {scheme} weights, so it cannot run in {pinned.upper()}. Set Precision to Auto, "
            f"or pick {own.base} for another precision."
        )
    if component_files:
        raise ValueError(
            f"{name} loads with the text encoder and VAE of {own.base}; separate text encoder or VAE files cannot "
            "be used with it."
        )
    if has_lora and not (own.scheme == TQ_INT8 and hosted_int8_takes_loras(fam)):
        raise ValueError(
            f"LoRAs cannot be loaded onto {name}: its weights are already quantized. Pick {own.base} to use them."
        )
    # The checks a downloaded file passes; there a refusal quantizes the full weights instead, here it is said.
    from .diffusion_prequant import (
        _planning_min_features,
        hosted_prequant_refusal,
        resolve_prequant_source,
    )

    source = resolve_prequant_source(fam, own.scheme, path_override = own)
    if source is None or hosted_prequant_refusal(
        source, own.scheme, base = own.base, min_features = _planning_min_features(None)
    ):
        raise ValueError(
            f"{name} was made for another version of Unsloth and does not fit this one. Pick {own.base} and set "
            f"Precision to {scheme} instead."
        )


def own_file_load(own: OwnPrequantFile, fam: Any, base_repo: Optional[str]) -> dict[str, Any]:
    """The load arguments that replace the pick: its base pipeline at the file's precision, reading this file."""
    return dict(
        repo_id = own_file_base(own, base_repo),
        display_repo_id = None,
        gguf_filename = None,
        base_repo = None,
        family_override = fam.name,
        transformer_quant = own.scheme,
        transformer_prequant_path = own,
        model_kind = "pipeline",
    )


def own_file_unusable(own: OwnPrequantFile) -> str:
    return (
        f"{Path(own.filename).name} cannot run on this PC with these settings: its {own.scheme.upper()} weights need "
        f"a supported GPU, and Memory and Speed on Auto. Or pick {own.base}, which loads in the precision that fits."
    )


def own_file_unreadable(own: OwnPrequantFile) -> str:
    from .diffusion_prequant import last_prequant_failure
    from utils.native_path_leases import redact_native_paths

    why = redact_native_paths(last_prequant_failure() or "")
    return (
        f"{Path(own.filename).name} could not be loaded{f' ({why})' if why else ''}. Download it again, or pick "
        f"{own.base} and set Precision to {own.scheme.upper()}."
    )


def own_file_for(
    fam: Any, folder: Optional[str], filename: Optional[str]
) -> Optional[OwnPrequantFile]:
    """The picked file, when this family's pipeline can take a ready-made transformer."""
    from .diffusion_denoiser_prequant import pipeline_seed_supported
    from .diffusion_families import MINIMAX_H3_IMAGE_FAMILY_NAME, detect_family

    if fam is None or getattr(fam, "name", None) == MINIMAX_H3_IMAGE_FAMILY_NAME:
        return None
    own = own_prequant_file(folder, filename) if pipeline_seed_supported(fam) else None
    # A folder or file named after another family: its pipeline cannot take these weights.
    if own is None or getattr(detect_family(own.base), "name", None) != fam.name:
        return None
    return own


def is_own_file(path: Any) -> bool:
    return isinstance(path, OwnPrequantFile)


def own_file_size(path: Any) -> int:
    try:
        return os.path.getsize(path) if is_own_file(path) else 0
    except OSError:
        return 0
