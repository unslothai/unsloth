# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Any, Optional

from loggers import get_logger

from .diffusion_load_stop import raise_if_load_stopped

logger = get_logger(__name__)

HIDREAM_FAMILY_NAME = "hidream-i1"

# Open mirror of the gated meta-llama/Meta-Llama-3.1-8B-Instruct the pipeline expects.
HIDREAM_LLAMA_REPO = "unsloth/Meta-Llama-3.1-8B-Instruct"
HIDREAM_LLAMA_BF16_BYTES = 16_060_556_376


def hidream_te4_plan_files(
    api: Any,
    hf_token: Optional[str] = None,
    *,
    dense: bool,
) -> tuple[Optional[str], dict[str, int]]:
    """Commit and files that ``hidream_te4_kwargs`` reads from the Llama repository; without ``dense`` no weights."""
    from . import hub_reachability

    info = hub_reachability.model_info(api, HIDREAM_LLAMA_REPO, files_metadata = True, token = hf_token)
    kinds = (".json", ".safetensors") if dense else (".json",)
    files = {
        s.rfilename: int(s.size or 0)
        for s in info.siblings or []
        if "/" not in s.rfilename and s.rfilename.endswith(kinds)
    }
    return getattr(info, "sha", None), files


def hidream_te4_kwargs(
    dtype: Any,
    hf_token: Optional[str] = None,
    *,
    fam: Any = None,
    te_quant_mode: Optional[str] = None,
    target: Any = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    import torch  # noqa: F401 -- dtype values are torch dtypes; import keeps parity with callers
    from transformers import AutoTokenizer, LlamaForCausalLM

    # An unpinned lookup after a cache-folder change misses the cached encoder.
    from utils.hf_cache_settings import active_hf_hub_cache

    cache_dir = active_hf_hub_cache()

    tokenizer_4 = AutoTokenizer.from_pretrained(
        HIDREAM_LLAMA_REPO,
        token = hf_token,
        local_files_only = local_files_only,
        cache_dir = cache_dir,
    )

    fp8_engages = False
    hosted_int8 = False
    if target is not None:
        try:
            from . import diffusion_precision as precision
            from .diffusion_precision import (
                TE_QUANT_FP8,
                normalize_te_quant,
                te_quant_supported,
            )
            from .diffusion_te_prequant import int8_convrot_te_runs_on

            mode = normalize_te_quant(te_quant_mode)
            denied = getattr(precision, "_te_family_denied", None)
            allowed = not (callable(denied) and denied(getattr(fam, "name", None), mode))
            # The int8 ConvRot file runs as plain tensors on Apple Silicon.
            fp8_engages = (
                mode in (TE_QUANT_FP8, "int8")
                and te_quant_supported(target, TE_QUANT_FP8)
                and allowed
            )
            hosted_int8 = mode == "int8" and allowed and int8_convrot_te_runs_on(target)
        except Exception:  # noqa: BLE001 -- quant probe failure keeps the dense bf16 path
            fp8_engages = hosted_int8 = False

    if (fp8_engages or hosted_int8) and fam is not None:
        import functools

        from .diffusion_te_prequant import (
            load_prequant_text_encoder,
            te_prequant_sources_for_base,
            unless_full_size_cached,
        )

        source = te_prequant_sources_for_base(
            fam,
            HIDREAM_LLAMA_REPO,
            te_quant_mode = te_quant_mode,
            target = target,
            components = ("text_encoder_4",),
            standalone_component_bases = {"text_encoder_4": HIDREAM_LLAMA_REPO},
        ).get("text_encoder_4")
        if source is not None:
            scheme = "int8" if normalize_te_quant(te_quant_mode) == "int8" else "fp8"
            encoder = load_prequant_text_encoder(
                HIDREAM_LLAMA_REPO,
                "text_encoder_4",
                source,
                dtype = dtype,
                hf_token = hf_token,
                scheme = scheme,
                logger = logger,
                trim_lm_head = scheme == "int8",
                config_subfolder = "",
                config_overrides = {
                    "output_hidden_states": True,
                    "output_attentions": True,
                },
                local_files_only = local_files_only,
                on_host_memory_error = functools.partial(
                    unless_full_size_cached, fam, "text encoder", HIDREAM_LLAMA_REPO, ""
                ),
            )
            if encoder is not None:
                return {"text_encoder_4": encoder, "tokenizer_4": tokenizer_4}
        if hosted_int8 and not fp8_engages:
            from .diffusion_precision import te_quant_picked_automatically
            if not te_quant_picked_automatically(te_quant_mode):
                # Apple Silicon: the memory check sized the int8 TE4, so the dense Llama must not replace it.
                raise RuntimeError(
                    f"The pre-quantized text_encoder_4 for {HIDREAM_LLAMA_REPO} could not be loaded "
                    f"({'not available' if source is None else 'see the server log'}). The memory check sized "
                    "this load for it, so the larger dense encoder is not loaded in its place. Set Text encoder "
                    "precision to Dense (bf16) to load the dense encoder instead."
                )

    logger.info("diffusion.hidream: loading Llama TE4 from %s", HIDREAM_LLAMA_REPO)
    from .host_pinning import cuda_is_integrated, rocm_is_integrated
    from .safetensors_pread import pread_safetensors

    # This 16 GB load precedes the pipeline's pread scope, so it needs its own (Windows conversion).
    device = getattr(target, "torch_device", None)
    with pread_safetensors(
        convert_to = dtype,
        integrated_cuda = device is not None and cuda_is_integrated(device),
        integrated_rocm = device is not None and rocm_is_integrated(device),
    ):
        text_encoder_4 = LlamaForCausalLM.from_pretrained(
            HIDREAM_LLAMA_REPO,
            output_hidden_states = True,
            output_attentions = True,
            torch_dtype = dtype,
            token = hf_token,
            local_files_only = local_files_only,
            cache_dir = cache_dir,
        )
    if fp8_engages:
        try:
            from .diffusion_precision import _cast_fp8

            class _Target:
                pass

            cast_target = _Target()
            cast_target.dtype = dtype
            _cast_fp8(text_encoder_4, cast_target)
            from .diffusion_precision import TE_RUNTIME_SCHEME_ATTR

            setattr(text_encoder_4, TE_RUNTIME_SCHEME_ATTR, "fp8")
            logger.info("diffusion.hidream: TE4 layerwise fp8 cast engaged")
        except Exception as exc:  # noqa: BLE001 -- best-effort like the generic TE pass
            raise_if_load_stopped()
            # A half-cast encoder cannot run dense.
            logger.warning("diffusion.hidream: TE4 fp8 cast failed, reloading dense: %s", exc)
            text_encoder_4 = LlamaForCausalLM.from_pretrained(
                HIDREAM_LLAMA_REPO,
                output_hidden_states = True,
                output_attentions = True,
                torch_dtype = dtype,
                local_files_only = local_files_only,
                token = hf_token,
                cache_dir = cache_dir,
            )
    return {"text_encoder_4": text_encoder_4, "tokenizer_4": tokenizer_4}
