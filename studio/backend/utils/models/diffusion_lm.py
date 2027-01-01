# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Torch-free mirror of diffusion_profiles.py; keep LLaDA-MoE before LLaDA."""

from pathlib import Path
from typing import Mapping, Optional

from loggers import get_logger

logger = get_logger(__name__)

# (profile name, model_types, architectures), in core registry order.
DIFFUSION_LM_PROFILES: tuple = (
    ("llada2", ("llada2_moe",), ("LLaDA2MoeModelLM",)),
    ("sdar", ("sdar",), ("SDARForCausalLM",)),
    (
        "diffusion_gemma",
        ("diffusion_gemma", "diffusion_gemma4"),
        (
            "DiffusionGemmaForBlockDiffusion",
            "DiffusionGemma4ModelForBlockDiffusion",
            "DiffusionGemma4ForBlockDiffusion",
        ),
    ),
    ("llada_moe", (), ("LLaDAMoEModel", "LLaDAMoEModelLM")),
    ("llada", ("llada",), ("LLaDAModelLM",)),
    ("dream", ("Dream", "dream"), ("DreamModel",)),
    ("nemotron_labs_diffusion", ("nemotron_labs_diffusion",), ("NemotronLabsDiffusionModel",)),
)

# Tied base weights with separate adapters: merging would add both deltas to both.
NO_MERGE_PROFILES = frozenset({"diffusion_gemma"})

# Rough training-memory factor over an autoregressive model of the same size.
ACTIVATION_FACTOR = {"llada2": 2.0, "sdar": 2.0, "diffusion_gemma": 2.0}


def diffusion_lm_profile(config: Optional[Mapping]) -> Optional[str]:
    if not isinstance(config, Mapping):
        return None
    model_type = config.get("model_type")
    architectures = config.get("architectures") or ()
    if isinstance(architectures, str):
        architectures = (architectures,)
    for name, model_types, archs in DIFFUSION_LM_PROFILES:
        if model_type in model_types or any(a in archs for a in architectures):
            return name
    return None


def _local_adapter_base(model_name: str) -> Optional[str]:
    try:
        import json

        path = Path(model_name).expanduser() / "adapter_config.json"
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding = "utf-8-sig")).get("base_model_name_or_path")
    except Exception:
        return None


def _hub_adapter_base(
    model_name: str,
    hf_token = None,
    revision: Optional[str] = None,
) -> Optional[str]:
    try:
        from utils.paths import is_local_path

        if is_local_path(model_name):
            return None
        import json
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(model_name, "adapter_config.json", token = hf_token, revision = revision)
        return json.loads(Path(path).read_text(encoding = "utf-8-sig")).get("base_model_name_or_path")
    except Exception:
        return None


def diffusion_lm_profile_for_model(
    model_name: str,
    hf_token: Optional[str] = None,
    local_files_only: bool = False,
    revision: Optional[str] = None,
    _depth: int = 0,
) -> Optional[str]:
    try:
        from utils.models.model_config import _read_raw_config_json
        from utils.paths import is_local_path, normalize_path

        if is_local_path(model_name):
            local = Path(normalize_path(model_name)).expanduser()
            if not (local / "config.json").is_file():
                base = _local_adapter_base(str(local))
                if not base or _depth >= 2 or base == model_name:
                    return None
                return diffusion_lm_profile_for_model(
                    base, hf_token, local_files_only, None, _depth = _depth + 1
                )
        return diffusion_lm_profile(
            _read_raw_config_json(model_name, hf_token, local_files_only, revision)
        )
    except Exception as exc:
        logger.debug("Diffusion LM detection skipped for '%s': %s", model_name, exc)
        return None


def mlx_refusal(
    model_name: str,
    hf_token = None,
    revision: Optional[str] = None,
) -> Optional[str]:
    profile = diffusion_lm_profile_for_model(model_name, hf_token, revision = revision)
    if not profile:
        # A Hub LoRA has no config.json; off MLX a post-load check catches it, but on MLX nothing loads first.
        base = _hub_adapter_base(model_name, hf_token, revision)
        profile = base and diffusion_lm_profile_for_model(base, hf_token)
    if not profile:
        return None
    return (
        f"Text-diffusion models ({profile}) are not supported by the MLX backend on Apple Silicon yet: "
        "it has no denoising objective or sampler. Use an NVIDIA or AMD GPU for this model."
    )


def loaded_diffusion_profile(model) -> Optional[str]:
    if model is None or not getattr(model, "_unsloth_slow_diffusion", False):
        return None
    config = getattr(model, "config", None)
    try:
        from unsloth.models.diffusion_profiles import resolve_diffusion_profile
        profile = resolve_diffusion_profile(config)
        if profile is not None:
            return profile.name
    except Exception as exc:
        logger.debug("Core diffusion profile lookup failed: %s", exc)
    return diffusion_lm_profile(_config_dict(config)) or "unknown"


def _config_dict(config) -> Optional[dict]:
    if config is None:
        return None
    return {
        "model_type": getattr(config, "model_type", None),
        "architectures": getattr(config, "architectures", None),
    }


GGUF_REFUSAL = (
    "GGUF export is not available for text-diffusion models ({profile}): llama.cpp would serve them as "
    "ordinary left-to-right models. Export the LoRA adapter instead."
)
MERGE_REFUSAL = (
    "Merged export is not available for DiffusionGemma: its encoder and decoder share base weights but "
    "train separate adapters, so merging would add both deltas to both. Export the LoRA adapter instead."
)
# The diffusion loader's plain transformers model has no Unsloth merged-save path.
MERGE_REFUSAL_GENERIC = (
    "Merged export is not available for text-diffusion models ({profile}) yet. Export the LoRA adapter "
    "instead; it loads on top of the base model with Unsloth or PEFT."
)


def export_refusal(profile: Optional[str], method: str) -> Optional[str]:
    if not profile:
        return None
    if method == "gguf":
        return GGUF_REFUSAL.format(profile = profile)
    if method == "merged":
        if profile in NO_MERGE_PROFILES:
            return MERGE_REFUSAL
        return MERGE_REFUSAL_GENERIC.format(profile = profile)
    return None


def diffusion_lm_export_limits(checkpoint_path: str, hf_token = None) -> Optional[dict]:
    """Cache-only: a picker probe must not reach the network. hf_token False denies ambient credentials."""
    profile = diffusion_lm_profile_for_model(checkpoint_path, hf_token, local_files_only = True)
    if not profile:
        return None
    disabled = [m for m in ("merged", "gguf") if export_refusal(profile, m)]
    return {
        "profile": profile,
        "disabled_methods": disabled,
        "reason": " ".join(export_refusal(profile, m) for m in disabled),
    }


def require_diffusion_api(name: str):
    import unsloth

    obj = getattr(unsloth, name, None)
    if obj is None:
        try:
            from unsloth.models import diffusion as _diffusion
            obj = getattr(_diffusion, name, None)
        except Exception:
            obj = None
    if obj is None:
        raise RuntimeError(
            f"Unsloth: this Unsloth Studio build trains text-diffusion models but the installed Unsloth has no "
            f"`{name}`. Update with `unsloth studio update` (or `pip install -U unsloth unsloth_zoo`)."
        )
    return obj
