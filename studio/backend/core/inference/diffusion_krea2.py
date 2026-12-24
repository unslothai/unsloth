# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Krea2Pipeline built through its constructor, forwarding is_distilled, text_encoder_select_layers
and patch_size (Turbo shift rides on is_distilled); both workarounds self-disable on transformers
5.x."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional

from loggers import get_logger

logger = get_logger(__name__)

KREA2_FAMILY_NAME = "krea-2"

# load_krea2_pipeline opens these folders even if the manifest omits their entries.
KREA2_COMPONENT_FOLDERS = {
    "tokenizer": ("tokenizer", "transformers", "AutoTokenizer"),
    "scheduler": ("scheduler", "diffusers", "FlowMatchEulerDiscreteScheduler"),
    "text_encoder": ("text_encoder", "transformers", "Qwen3VLModel"),
    "vae": ("vae", "diffusers", "AutoencoderKLQwenImage"),
    "transformer": ("transformer", "diffusers", "Krea2Transformer2DModel"),
}


def _live_cache_dir() -> str:
    """Live hub root, since the import-time constant goes stale after a cache-folder change."""
    from utils.hf_cache_settings import active_hf_hub_cache
    return active_hf_hub_cache()


def krea2_hub_patterns() -> list[str]:
    """The Hub files ``load_krea2_pipeline`` reads (non-variant component weights, nothing at the repo root)."""
    patterns = ["model_index.json", "scheduler/*", "tokenizer/*"]
    for sub, stem in (
        ("text_encoder", "model"),
        ("vae", "diffusion_pytorch_model"),
        ("transformer", "diffusion_pytorch_model"),
    ):
        patterns += [
            f"{sub}/config.json",
            f"{sub}/{stem}.safetensors",
            f"{sub}/{stem}.safetensors.index.json",
            f"{sub}/{stem}-*-of-*.safetensors",
        ]
    return patterns


def load_krea2_tokenizer(
    repo_id: str,
    hf_token: Optional[str] = None,
    local_files_only: bool = False,
    check_cancelled: Optional[Callable[[], None]] = None,
):
    """The Krea 2 tokenizer, tolerating the repo's transformers-5.x tokenizer config."""
    if check_cancelled is not None:
        check_cancelled()
    from transformers import AutoTokenizer

    from .diffusion_offline_source import tokenizer_snapshot_source

    cache_dir = _live_cache_dir()
    kwargs: dict[str, Any] = {
        "subfolder": "tokenizer",
        "local_files_only": local_files_only,
        "cache_dir": cache_dir,
    }
    if hf_token:
        kwargs["token"] = hf_token
    # By repo id, transformers 5.x breaks offline and drops the token on gated repos.
    source = tokenizer_snapshot_source(
        repo_id,
        "tokenizer",
        local_files_only = local_files_only,
        token = hf_token,
        cache_dir = cache_dir,
    )
    try:
        return AutoTokenizer.from_pretrained(source, **kwargs)
    except Exception as exc:  # noqa: BLE001 -- 4.x config-parse failure, retry with override
        if check_cancelled is not None:
            check_cancelled()
        logger.info("diffusion.krea2 tokenizer compat fallback: %s", exc)
        return AutoTokenizer.from_pretrained(source, extra_special_tokens = {}, **kwargs)


def remap_rope_parameters(text_config) -> None:
    """Copy 5.x ``rope_parameters`` onto the 4.x ``rope_scaling`` / ``rope_theta`` slots in place.
    No-op on a 5.x runtime (rope_scaling already non-None) or when there is no ``rope_parameters``."""
    rope_parameters = getattr(text_config, "rope_parameters", None)
    if getattr(text_config, "rope_scaling", None) is None and isinstance(rope_parameters, dict):
        text_config.rope_scaling = {k: v for k, v in rope_parameters.items() if k != "rope_theta"}
        if "rope_theta" in rope_parameters:
            text_config.rope_theta = rope_parameters["rope_theta"]


def load_krea2_text_encoder(
    repo_id: str,
    dtype,
    hf_token: Optional[str] = None,
    local_files_only: bool = False,
    check_cancelled: Optional[Callable[[], None]] = None,
):
    """The Qwen3-VL text encoder, remapping 5.x ``rope_parameters`` for a 4.x runtime."""
    if check_cancelled is not None:
        check_cancelled()
    from transformers import AutoConfig, Qwen3VLModel

    kwargs: dict[str, Any] = {
        "subfolder": "text_encoder",
        "local_files_only": local_files_only,
        "cache_dir": _live_cache_dir(),
    }
    if hf_token:
        kwargs["token"] = hf_token
    config = AutoConfig.from_pretrained(repo_id, **kwargs)
    if check_cancelled is not None:
        check_cancelled()
    remap_rope_parameters(getattr(config, "text_config", config))
    return Qwen3VLModel.from_pretrained(repo_id, config = config, dtype = dtype, **kwargs)


def _read_model_index(path: Path, source: str) -> dict[str, Any]:
    try:
        model_index = json.loads(path.read_text(encoding = "utf-8-sig"))
    # RecursionError (nesting bomb) is not a ValueError.
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(
            f"Unable to read valid model_index.json from {source} at {path}: {exc}"
        ) from exc
    if not isinstance(model_index, dict):
        raise ValueError(f"model_index.json from {source} at {path} must contain a JSON object")
    return model_index


def _load_model_index(
    repo_id: str,
    hf_token: Optional[str] = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """model_index.json as a dict, from a local path or the Hub cache."""
    is_local_dir = False
    try:
        root = Path(repo_id).expanduser()
        is_local_dir = root.is_dir()
        local = root / "model_index.json"
        if local.is_file():
            return _read_model_index(local, f"local model directory {root}")
    except OSError:
        pass
    if is_local_dir:
        # A local checkpoint dir without the file must fail clearly here, else hf_hub_download dies with an opaque
        # HFValidationError.
        raise FileNotFoundError(f"model_index.json not found in local model dir {repo_id}")
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id,
        "model_index.json",
        token = hf_token or None,
        local_files_only = local_files_only,
        cache_dir = _live_cache_dir(),
    )
    return _read_model_index(Path(path), f"Hub/cache for {repo_id}")


def load_krea2_pipeline(
    repo_id: str,
    dtype,
    hf_token: Optional[str] = None,
    transformer = None,
    with_transformer: bool = True,
    text_encoder = None,
    local_files_only: bool = False,
    check_cancelled: Optional[Callable[[], None]] = None,
    vae = None,
    storage_dtypes: Optional[dict] = None,
):
    """local_files_only raises rather than fetching a component after the resident pipeline was evicted.
    ``storage_dtypes`` loads those components at their stored dtype so they stay memory-mapped."""
    check_cancelled = check_cancelled or (lambda: None)
    check_cancelled()
    import diffusers
    import torch

    # Krea2Pipeline needs diffusers 0.39+; older installs hit a bare AttributeError below.
    if not hasattr(diffusers, "Krea2Pipeline"):
        from .diffusion_families import DIFFUSERS_UPDATE_REMEDY
        raise RuntimeError(
            f"Krea 2 needs diffusers >= 0.39.0 (Krea2Pipeline); this environment has "
            f"diffusers {getattr(diffusers, '__version__', 'unknown')}. "
            f"{DIFFUSERS_UPDATE_REMEDY} On a plain pip install: pip install -U diffusers"
        )

    token = hf_token or None
    cache_dir = _live_cache_dir()
    # Read first so a corrupt index fails before the encoder, VAE and 26 GB transformer are built.
    model_index = _load_model_index(repo_id, hf_token = token, local_files_only = local_files_only)
    check_cancelled()
    tokenizer = load_krea2_tokenizer(
        repo_id,
        hf_token = token,
        local_files_only = local_files_only,
        check_cancelled = check_cancelled,
    )
    check_cancelled()
    stored = {
        name: getattr(torch, str(dt).replace("torch.", ""))
        for name, dt in (storage_dtypes or {}).items()
    }
    from .diffusion_te_vision import (
        drop_vision_tower,
        family_drops_vision_tower,
        vision_tower_skipped,
    )

    # Krea-2 conditions on text only: the encoder's vision tower is never read, so it is never loaded.
    drop_vision = family_drops_vision_tower(KREA2_FAMILY_NAME)
    if text_encoder is None:
        with vision_tower_skipped(drop_vision):
            text_encoder = load_krea2_text_encoder(
                repo_id,
                stored.get("text_encoder", dtype),
                hf_token = token,
                local_files_only = local_files_only,
                check_cancelled = check_cancelled,
            )
        check_cancelled()
    if drop_vision and drop_vision_tower(text_encoder):
        logger.info("diffusion.krea2: the text encoder's unused vision tower is not loaded")
    scheduler = diffusers.FlowMatchEulerDiscreteScheduler.from_pretrained(
        repo_id,
        subfolder = "scheduler",
        token = token,
        local_files_only = local_files_only,
        cache_dir = cache_dir,
    )
    check_cancelled()
    if vae is None:
        vae = diffusers.AutoencoderKLQwenImage.from_pretrained(
            repo_id,
            subfolder = "vae",
            torch_dtype = stored.get("vae", dtype),
            token = token,
            local_files_only = local_files_only,
            cache_dir = cache_dir,
        )
        check_cancelled()
    if transformer is None and with_transformer:
        transformer = diffusers.Krea2Transformer2DModel.from_pretrained(
            repo_id,
            subfolder = "transformer",
            torch_dtype = stored.get("transformer", dtype),
            token = token,
            local_files_only = local_files_only,
            cache_dir = cache_dir,
        )
        check_cancelled()
    pipe = diffusers.Krea2Pipeline(
        scheduler = scheduler,
        vae = vae,
        text_encoder = text_encoder,
        tokenizer = tokenizer,
        transformer = transformer,
        text_encoder_select_layers = model_index.get("text_encoder_select_layers"),
        is_distilled = bool(model_index.get("is_distilled", False)),
        patch_size = int(model_index.get("patch_size", 2)),
    )
    if transformer is not None:
        # before the attention backend / INT8 route, which read the block processors
        from .diffusion_krea2_prefix_kv import install as install_prefix_kv

        install_prefix_kv(transformer, logger)
        from .diffusion_krea2_text_cache import install as install_text_cache

        install_text_cache(transformer, logger)
    return pipe
