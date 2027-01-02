# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Any, NamedTuple, Optional

from .diffusion_auto_policy import (
    RESOLVED_APPLIED,
    RESOLVED_FELL_BACK,
    RESOLVED_UNSUPPORTED,
)

# torch, diffusers and torchao stay lazily imported.
from functools import lru_cache

from core._torchao_stub import is_stubbed, torch_is_rocm

from .diffusion_nvfp4_flag import nvfp4_blocked, nvfp4_disabled_message
from .diffusion_load_stop import raise_if_load_stopped
from .family_profile import profile_table as _profile_table
from .diffusion_compiling import is_compiling as _thread_compiling

TE_QUANT_FP8 = "fp8"
TE_QUANT_NVFP4 = "nvfp4"
TE_QUANT_INT8 = "int8"
TE_QUANT_FP8_DYNAMIC = "fp8_dynamic"
TE_QUANT_MODES = (TE_QUANT_FP8, TE_QUANT_NVFP4, TE_QUANT_INT8, TE_QUANT_FP8_DYNAMIC)
_TE_TORCHAO_MODES = frozenset({TE_QUANT_INT8, TE_QUANT_FP8_DYNAMIC, TE_QUANT_NVFP4})

_TEXT_ENCODER_ATTRS = ("text_encoder", "text_encoder_2", "text_encoder_3")

# int8 needs some decoder blocks kept bf16; unlisted families fall back to fp8.
_TE_INT8_SKIP: dict[str, tuple[int, int]] = _profile_table("te_int8_skip")


def normalize_te_quant(value: Optional[str]) -> Optional[str]:
    """none, off and auto all collapse to None; read the raw request first where they differ."""
    if value is None:
        return None
    normalized = str(value).strip().lower().replace("-", "_")
    if not normalized or normalized in ("none", "off", "auto"):
        return None
    if normalized not in TE_QUANT_MODES:
        raise ValueError(
            f"Unsupported text_encoder_quant '{value}'. Use one of: {', '.join(TE_QUANT_MODES)}."
        )
    if nvfp4_blocked(normalized):
        raise ValueError(nvfp4_disabled_message("text_encoder_quant"))
    return normalized


def te_quant_is_auto(value: Optional[str]) -> bool:
    """Unset, empty or auto mean "choose for me"; none and off pin bf16."""
    if value is None:
        return True
    normalized = str(value).strip().lower().replace("-", "_")
    return not normalized or normalized == "auto"


class AutoTeQuant(str):
    __slots__ = ()


def te_quant_picked_automatically(mode: Any) -> bool:
    if isinstance(mode, AutoTeQuant):
        return True
    try:
        from .diffusion_te_prequant import te_request_is_auto
        return te_request_is_auto()
    except Exception:  # noqa: BLE001
        return False


def resolve_te_quant_request(
    value: Optional[str], auto_scheme: Optional[str]
) -> tuple[Optional[str], bool]:
    """The bool marks an automatic pick: a miss falls back to dense instead of refusing."""
    if not te_quant_is_auto(value):
        return normalize_te_quant(value), False
    if auto_scheme is None or nvfp4_blocked(auto_scheme):
        return None, False
    # Otherwise a family field typo would reach quantize_text_encoders as an unknown mode.
    scheme = normalize_te_quant(auto_scheme)
    return (AutoTeQuant(scheme) if scheme is not None else None), True


TE_BF16_AUTO_ENV = "UNSLOTH_DIFFUSION_TE_BF16_AUTO"
TE_BF16_AUTO_REASON = (
    "bf16 text encoder kept automatically: the denoiser stays resident with room for it"
)


def te_bf16_auto_enabled() -> bool:
    import os
    return os.environ.get(TE_BF16_AUTO_ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def te_bf16_auto_wanted(
    raw_request: Optional[str],
    family: Optional[str],
    auto_scheme: Optional[str],
    kind: Optional[str],
) -> bool:
    if not te_bf16_auto_enabled() or not te_quant_is_auto(raw_request):
        return False
    if kind != "pipeline":
        return False
    return normalize_te_quant(auto_scheme) == TE_QUANT_INT8


def te_bf16_auto_can_fetch(local_files_only: bool) -> bool:
    from .diffusion_prequant import _LOCAL_FILES_ONLY, hub_offline
    return not local_files_only and not hub_offline() and not _LOCAL_FILES_ONLY.get()


def te_bf16_auto_margin_mib(required_mib: int) -> int:
    return max(512, int(required_mib) // 10)


def te_bf16_auto_fits(plan: Any) -> tuple[bool, str]:
    """plan must be priced with the bf16 encoder on this card's free memory."""
    if plan is None:
        return False, "no plan"
    from .diffusion_memory import OFFLOAD_NONE

    if getattr(plan, "offload_policy", None) != OFFLOAD_NONE:
        return False, f"plan offloads ({getattr(plan, 'offload_policy', None)})"
    if (
        getattr(plan, "stream_text_encoders", False)
        or getattr(plan, "secondary_ordinal", None) is not None
    ):
        return False, "plan streams or splits"
    memory = getattr(plan, "device_memory", None)
    if getattr(memory, "memory_kind", None) != "discrete_vram":
        return False, f"memory kind {getattr(memory, 'memory_kind', None)}"
    estimates = getattr(plan, "estimates", None) or {}
    required = estimates.get("resident_required_mib")
    budget = estimates.get("safe_device_budget_mib")
    if required is None or budget is None:
        return False, "unsized plan"
    margin = te_bf16_auto_margin_mib(required)
    if int(required) + margin > int(budget):
        return False, f"needs {int(required)} + {margin} MiB, budget {int(budget)} MiB"
    return True, f"needs {int(required)} + {margin} MiB, budget {int(budget)} MiB"


def effective_te_quant(mode: Optional[str], family: Optional[str]) -> Optional[str]:
    """An explicit int8 on a family with no keep-bf16 schedule becomes fp8 before support is checked."""
    normalized = normalize_te_quant(mode)
    if normalized == TE_QUANT_INT8 and (
        _TE_INT8_SKIP.get((family or "").lower()) is None or _family_hosts_te_int8(family)
    ):
        return TE_QUANT_FP8
    return normalized


def int8_te_becomes_fp8(family: Optional[str]) -> bool:
    return _TE_INT8_SKIP.get((family or "").lower()) is None and not _family_hosts_te_int8(family)


def preflight_te_quant(
    mode: Optional[str],
    fam: Any,
    base: Optional[str],
    target: Any,
    *,
    supplied: Any = (),
    local_files_only: Optional[bool] = None,
) -> Optional[str]:
    """Mode to gate an explicit request on; None if the hosted int8 file loads without torchao."""
    normalized = normalize_te_quant(mode)
    family = getattr(fam, "name", None)
    if normalized != TE_QUANT_INT8:
        return effective_te_quant(normalized, family)
    from .diffusion_te_prequant import (
        TE_INT8_CONVROT_FILES,
        explicit_int8_hosted_components,
        explicit_int8_takes_hosted_file,
    )

    if explicit_int8_takes_hosted_file(
        fam, base, target, supplied = supplied or (), local_files_only = local_files_only
    ):
        return None
    takes = explicit_int8_hosted_components(
        fam, base, target, supplied = supplied or (), local_files_only = local_files_only
    )
    missing = [c for c, ok in takes.items() if not ok]
    supplied_hosted = [c for c in missing if c in set(supplied or ())]
    if supplied_hosted and len(missing) < len(takes):
        raise RuntimeError(
            f"Text encoder precision int8 would load the hosted int8 ConvRot file for some {family} text encoders, "
            f"but the supplied {', '.join(supplied_hosted)} is not int8, so the encoders would load at mixed "
            "precisions. Choose fp8 or Dense (bf16), or supply every text encoder."
        )
    if missing and len(missing) < len(takes):
        # quantize_text_encoders would refuse the mixed build only after download and eviction.
        files = TE_INT8_CONVROT_FILES.get((family or "").strip().lower(), {})
        named = ", ".join(
            f"{c} ({files[c][1]})" if c in files and len(files[c]) > 1 else c for c in missing
        )
        raise RuntimeError(
            f"Text encoder precision int8 needs the hosted int8 ConvRot file for every {family} text encoder, but "
            f"{named} is not available here while the others are, so the encoders would load at mixed precisions. "
            "Choose fp8 for all of them, or Dense (bf16)."
        )
    if _family_hosts_te_int8(family):
        if _TE_INT8_SKIP.get((family or "").lower()) is not None and torchao_quantize_importable():
            return TE_QUANT_INT8
        return TE_QUANT_FP8
    return effective_te_quant(normalized, family)


def te_quant_needs_resident_weights(mode: Optional[str]) -> bool:
    """torchao casts use subclasses that Module.to() cannot move."""
    return mode in _TE_TORCHAO_MODES


@lru_cache(maxsize = 1)
def torchao_quantize_importable() -> bool:
    """Rejects the Windows ROCm stub, whose quantize_ is a no-op."""
    try:
        from utils.torch_warmup import gate_torchao_import
        gate_torchao_import()
        from torchao.quantization import quantize_  # noqa: F401
    except Exception:  # noqa: BLE001 -- absent, broken build, missing native symbol
        return False
    return not is_stubbed("torchao")


_TE_QUANT_REQUIREMENTS = {
    TE_QUANT_FP8: "an NVIDIA or AMD GPU that runs bf16 (NVIDIA Ampere sm_80 or newer)",
    TE_QUANT_FP8_DYNAMIC: "an NVIDIA GPU with fp8 tensor cores (Ada sm_89 or newer)",
    TE_QUANT_INT8: "an NVIDIA GPU that runs bf16 (Ampere sm_80 or newer)",
    TE_QUANT_NVFP4: (
        "an NVIDIA GPU that runs bf16 (Ampere sm_80 or newer) and torchao 0.15 or newer on "
        "torch 2.8 or newer"
    ),
}


def te_quant_unsupported_reason(mode: str) -> str:
    return f"text-encoder '{mode}' needs {_TE_QUANT_REQUIREMENTS[mode]}, which this host does not provide"


@lru_cache(maxsize = 1)
def nvfp4_weight_only_importable() -> bool:
    try:
        from utils.torch_warmup import gate_torchao_import

        gate_torchao_import()
        from torchao.prototype.mx_formats import NVFP4WeightOnlyConfig
        from .diffusion_transformer_quant import _quiet_config

        _quiet_config(NVFP4WeightOnlyConfig)
    except Exception:  # noqa: BLE001
        return False
    return True


def _torchao_missing(needed: Any, probe: bool) -> bool:
    """Without ``probe`` nothing is imported: an install found broken earlier, or none at all, counts as missing."""
    if probe or getattr(needed, "cache_info", lambda: (1,))()[-1]:
        return not needed()
    import importlib.util

    return importlib.util.find_spec("torchao") is None


def rocm_fp16_target(target: Any) -> bool:
    if getattr(target, "device", None) != "cuda" or getattr(target, "backend", None) != "rocm":
        return False
    try:
        import torch
        return getattr(target, "dtype", None) is torch.float16 and hasattr(torch, "float8_e4m3fn")
    except Exception:  # noqa: BLE001
        return False


def fp8_te_on_request(target: Any, requested: Optional[str]) -> bool:
    """ROCm without bf16: fp8 is storage only, widened to fp16 per layer. Auto and int8 never turn into it."""
    return (
        not te_quant_picked_automatically(requested)
        and normalize_te_quant(requested) == TE_QUANT_FP8
        and rocm_fp16_target(target)
    )


def te_quant_supported(
    target: Any,
    mode: str,
    *,
    probe: bool = True,
) -> bool:
    if getattr(target, "device", None) != "cuda":
        return False
    if nvfp4_blocked(mode):
        return False
    # Torchao modes fail on the stub or ROCm, whose capability numbers are not CUDA SM.
    if mode in _TE_TORCHAO_MODES and (is_stubbed("torchao") or torch_is_rocm()):
        return False
    try:
        import torch

        if getattr(target, "dtype", None) is not torch.bfloat16:
            return False
        if mode == TE_QUANT_FP8:
            return hasattr(torch, "float8_e4m3fn")
        if not probe and _torchao_missing(torchao_quantize_importable, probe):
            return False
        if mode == TE_QUANT_FP8_DYNAMIC:
            # fp8 GEMM needs Ada sm_89+.
            return hasattr(torch, "float8_e4m3fn") and torch.cuda.get_device_capability() >= (8, 9)
        if mode == TE_QUANT_INT8:
            return torch.cuda.get_device_capability()[0] >= 8  # int8 cores: Ampere sm_80+
        if mode == TE_QUANT_NVFP4:
            # Weight-only: dequantised to bf16 for a plain gemm, so no FP4 cores are needed.
            return hasattr(torch, "float8_e4m3fn") and not _torchao_missing(
                nvfp4_weight_only_importable, probe
            )
    except Exception:
        return False
    return False


class TEQuantOutcome(NamedTuple):
    """mode None means dense bf16; partial means only some encoders took the cast."""

    mode: Optional[str]
    reason: str = ""
    status: str = RESOLVED_APPLIED
    partial: bool = False


# Set on an encoder cast in place outside this pass (HiDream's text_encoder_4).
TE_RUNTIME_SCHEME_ATTR = "_unsloth_te_runtime_scheme"


def quantize_text_encoders(
    pipe: Any,
    target: Any,
    *,
    mode: Optional[str],
    family: Optional[str] = None,
    offload_active: bool = False,
    logger: Any = None,
    encoders: Optional[tuple[str, ...]] = None,
) -> TEQuantOutcome:
    outcome = _quantize_text_encoders(
        pipe,
        target,
        mode = mode,
        family = family,
        offload_active = offload_active,
        logger = logger,
        encoders = encoders,
    )
    te4 = getattr(pipe, "text_encoder_4", None)
    if te4 is None or outcome.mode is None:
        return outcome
    te4_scheme = _hosted_te_scheme(te4) or getattr(te4, TE_RUNTIME_SCHEME_ATTR, None)
    if te4_scheme == outcome.mode:
        return outcome
    held = f"text_encoder_4 is {te4_scheme}" if te4_scheme else "text_encoder_4 stayed dense bf16"
    reason = f"{outcome.reason}; {held}" if outcome.reason else held
    # A mixed build, which an explicit request refuses.
    return outcome._replace(reason = reason, status = RESOLVED_FELL_BACK, partial = True)


def _quantize_text_encoders(
    pipe: Any,
    target: Any,
    *,
    mode: Optional[str],
    family: Optional[str] = None,
    offload_active: bool = False,
    logger: Any = None,
    encoders: Optional[tuple[str, ...]] = None,
) -> TEQuantOutcome:
    picked_automatically = te_quant_picked_automatically(mode)
    on_request = fp8_te_on_request(target, mode)
    mode = normalize_te_quant(mode)
    attrs = tuple(a for a in _TEXT_ENCODER_ATTRS if encoders is None or a in encoders)
    if mode is None:
        present = [a for a in _TEXT_ENCODER_ATTRS if getattr(pipe, a, None) is not None]
        stored_int8 = [a for a in present if _hosted_te_scheme(getattr(pipe, a)) == TE_QUANT_INT8]
        if stored_int8:
            return TEQuantOutcome(
                TE_QUANT_INT8,
                "int8 ConvRot weight-only text encoder, as stored in the supplied file"
                + ("" if len(stored_int8) == len(present) else f" ({', '.join(stored_int8)} only)"),
                RESOLVED_APPLIED,
            )
        return TEQuantOutcome(None)
    present = [a for a in attrs if getattr(pipe, a, None) is not None]
    hosted_int8 = [a for a in present if _hosted_te_scheme(getattr(pipe, a)) == TE_QUANT_INT8]
    if mode == TE_QUANT_INT8 and hosted_int8 and len(hosted_int8) == len(present):
        return TEQuantOutcome(
            TE_QUANT_INT8,
            "hosted int8 ConvRot weight-only text encoder",
            RESOLVED_APPLIED,
        )
    if (
        mode == TE_QUANT_INT8
        and hosted_int8
        and _hosts_te_int8_for_all_but_small(family, hosted_int8, present)
    ):
        # FLUX.1 CLIP-L and HunyuanImage ByT5 have no hosted file and stay bf16.
        dense = [a for a in present if a not in hosted_int8]
        return TEQuantOutcome(
            TE_QUANT_INT8,
            f"hosted int8 ConvRot weight-only {', '.join(hosted_int8)}; {', '.join(dense)} kept bf16",
            RESOLVED_APPLIED,
        )
    if (
        picked_automatically
        and mode == TE_QUANT_INT8
        and family == "qwen-image-2.1"
        and present == ["text_encoder"]
        and _hosted_te_scheme(pipe.text_encoder) == TE_QUANT_FP8
    ):
        return TEQuantOutcome(
            TE_QUANT_FP8,
            "reused the cached fp8 text encoder to avoid downloading int8 ConvRot",
            RESOLVED_APPLIED,
        )
    if picked_automatically and not any(
        _hosted_te_scheme(getattr(pipe, a)) == mode for a in present
    ):
        # Auto uses only the hosted file: a runtime cast would peak at dense bf16.
        label = "int8 ConvRot" if mode == TE_QUANT_INT8 else mode
        why = "is not available (not published yet, offline, or refused, see the server log)"
        if mode == TE_QUANT_INT8 and _family_hosts_te_int8(family):
            from .diffusion_text_encoder_trim import KEEP_LM_HEAD_ENV, family_trims_lm_head
            if not family_trims_lm_head(family):
                why = f"carries no lm_head, which {KEEP_LM_HEAD_ENV} keeps"
        _note(logger, f"automatic {label} text encoder not used; keeping the dense bf16 encoder")
        return TEQuantOutcome(
            None,
            f"the hosted {label} text encoder {why}, so the automatic default kept the dense bf16 encoder",
            RESOLVED_FELL_BACK,
        )
    if picked_automatically:
        # Encoders without a hosted file stay bf16: their runtime casts are unmeasured.
        hosted = [a for a in present if _hosted_te_scheme(getattr(pipe, a)) == mode]
        dense = [a for a in present if a not in hosted]
        return TEQuantOutcome(
            mode,
            f"hosted {mode} {', '.join(hosted)}"
            + (f"; {', '.join(dense)} kept bf16" if dense else ""),
            RESOLVED_APPLIED,
        )
    downgrade_reason = ""
    skip: Optional[tuple[int, int]] = None
    if mode == TE_QUANT_INT8:
        skip = _TE_INT8_SKIP.get((family or "").lower())
        pre_cast = [a for a in present if _hosted_te_scheme(getattr(pipe, a)) is not None]
        if (
            skip is not None
            and _family_hosts_te_int8(family)
            and (pre_cast or not torchao_quantize_importable())
        ):
            skip = None
        if skip is None:
            _note(
                logger,
                f"the hosted int8 ConvRot text encoder for '{family}' did not load; using fp8"
                if _family_hosts_te_int8(family)
                else f"int8 has no keep-bf16 schedule for family '{family}'; using fp8",
            )
            mode = TE_QUANT_FP8
            downgrade_reason = (
                f"int8 has no measured keep-bf16 schedule for family '{family}' "
                "(it degrades large encoders without one), so fp8 was used instead"
            )
            if _family_hosts_te_int8(family):
                from .diffusion_te_prequant import _TE_INT8_HEADLESS_FAMILIES
                from .diffusion_text_encoder_trim import KEEP_LM_HEAD_ENV, family_trims_lm_head
                downgrade_reason = (
                    f"{KEEP_LM_HEAD_ENV} keeps lm_head, which the int8 ConvRot text encoder does not carry, "
                    "so fp8 was used instead"
                    if not family_trims_lm_head(family)
                    and (family or "").strip().lower() not in _TE_INT8_HEADLESS_FAMILIES
                    else "the hosted int8 ConvRot text encoder is not available (not published yet, offline, "
                    "or refused, see the server log), so fp8 was used instead"
                )
    if offload_active and mode in (TE_QUANT_INT8, TE_QUANT_FP8_DYNAMIC, TE_QUANT_NVFP4):
        _note(
            logger,
            f"text-encoder '{mode}' skipped under offload (torchao tensors reject Module.to()); "
            "pin a resident memory mode or use fp8",
        )
        return TEQuantOutcome(
            None,
            f"text-encoder '{mode}' cannot run under offload (torchao tensors reject "
            "Module.to()); pin a resident memory mode, or use fp8",
            RESOLVED_UNSUPPORTED,
        )
    if (
        mode == TE_QUANT_FP8
        and present
        and all(_hosted_te_scheme(getattr(pipe, a)) == TE_QUANT_FP8 for a in present)
        and not te_quant_supported(target, mode)
    ):
        return TEQuantOutcome(TE_QUANT_FP8, "hosted fp8 text encoder", RESOLVED_APPLIED)
    if not on_request and not te_quant_supported(target, mode):
        _note(logger, f"text-encoder '{mode}' is not supported on this device; left dense")
        return TEQuantOutcome(
            None,
            f"{te_quant_unsupported_reason(mode)}, so the dense bf16 encoder was kept",
            RESOLVED_UNSUPPORTED,
        )
    if mode == TE_QUANT_INT8:
        first, last = skip  # type: ignore[misc]

        def caster(enc: Any, tgt: Any) -> None:
            _cast_int8_selective(enc, tgt, first, last)
    elif mode == TE_QUANT_FP8_DYNAMIC:
        caster = _cast_fp8_dynamic
    elif mode == TE_QUANT_NVFP4:
        caster = _cast_nvfp4
    else:
        caster = _cast_fp8
    cast: list[str] = []
    failed: list[str] = []
    for attr in attrs:
        encoder = getattr(pipe, attr, None)
        if encoder is None:
            continue
        if attr in hosted_int8:
            continue
        try:
            caster(encoder, target)
            cast.append(attr)
        except Exception as exc:  # noqa: BLE001 - leave this encoder dense
            raise_if_load_stopped()
            failed.append(attr)
            _warn(logger, f"{mode}:{attr}", exc)
    if not cast:
        return TEQuantOutcome(
            None,
            f"no text encoder on this pipeline could be cast to '{mode}' (see the server log)",
            RESOLVED_FELL_BACK,
        )
    if failed:
        return TEQuantOutcome(
            mode,
            f"'{mode}' engaged on {', '.join(cast)} but {', '.join(failed)} could not be cast and "
            "stayed dense bf16 (see the server log), so conditioning is a mixture",
            RESOLVED_FELL_BACK,
            True,
        )
    if downgrade_reason:
        return TEQuantOutcome(mode, downgrade_reason, RESOLVED_FELL_BACK)
    return TEQuantOutcome(mode, "dense text encoder(s) quantised in place", RESOLVED_APPLIED)


def _hosted_te_scheme(encoder: Any) -> Optional[str]:
    from .diffusion_te_prequant import TE_PREQUANT_SCHEME_ATTR
    value = getattr(encoder, TE_PREQUANT_SCHEME_ATTR, None)
    return value if isinstance(value, str) else None


def _hosts_te_int8_for_all_but_small(family: Optional[str], hosted: list, present: list) -> bool:
    try:
        from .diffusion_te_prequant import TE_INT8_CONVROT_FILES

        # HiDream's text_encoder_4 is assembled outside the attributes this pass walks.
        listed = set(TE_INT8_CONVROT_FILES.get((family or "").strip().lower(), {})) & set(
            _TEXT_ENCODER_ATTRS
        )
    except Exception:  # noqa: BLE001
        return False
    return bool(listed) and listed <= set(hosted) and set(hosted) < set(present)


def _family_hosts_te_int8(family: Optional[str]) -> bool:
    try:
        from .diffusion_te_prequant import TE_INT8_CONVROT_FILES
        return (family or "").strip().lower() in TE_INT8_CONVROT_FILES
    except Exception:  # noqa: BLE001
        return False


def _te_exclude_tokens(encoder: Any) -> tuple[str, ...]:
    """Name tokens kept bf16, including the encoder's fp32-kept ones (T5 wo explodes in low precision)."""
    tokens = ["visual", "vision_tower", "lm_head"]
    tokens += [str(m).lower() for m in (getattr(encoder, "_keep_in_fp32_modules", None) or ())]
    return tuple(dict.fromkeys(tokens))


def _keep_bf16_block_fqns(encoder: Any, skip_first: int, skip_last: int) -> set[str]:
    import torch

    from .diffusion_te_truncate import live_slots

    keep: set[str] = set()
    for name, module in encoder.named_modules():
        if not isinstance(module, torch.nn.ModuleList):
            continue
        live = live_slots(module)
        n = len(live)
        if n <= skip_first + skip_last:
            continue
        for i in live[:skip_first] + live[n - skip_last :]:
            keep.add(f"{name}.{i}" if name else str(i))
    return keep


def _cast_int8_selective(encoder: Any, target: Any, skip_first: int, skip_last: int) -> None:
    from torchao.quantization import quantize_
    from .diffusion_transformer_quant import (
        TQ_INT8,
        DEFAULT_MIN_LINEAR_FEATURES,
        _make_quant_config,
        make_filter_fn,
        exclude_tokens_for_scheme,
    )

    base = make_filter_fn(
        DEFAULT_MIN_LINEAR_FEATURES,
        exclude_tokens_for_scheme(TQ_INT8) + _te_exclude_tokens(encoder),
    )
    keep = _keep_bf16_block_fqns(encoder, skip_first, skip_last)

    def filter_fn(module: Any, fqn: str = "") -> bool:
        if not base(module, fqn):
            return False
        return not any(fqn == k or fqn.startswith(k + ".") for k in keep)

    quantize_(encoder, _make_quant_config(TQ_INT8), filter_fn = filter_fn)


def _weight_has_zero_output_row(module: Any) -> bool:
    """A zero output row gives fp8 scale 0 and NaN."""
    try:
        weight = getattr(module, "weight", None)
        if weight is None or weight.ndim != 2:
            return False
        return bool((weight.abs().amax(dim = -1) == 0).any().item())
    except Exception:  # noqa: BLE001 -- unreadable weight: let quantize_ decide
        return False


def _cast_fp8_dynamic(encoder: Any, target: Any) -> None:
    from torchao.quantization import quantize_
    from .diffusion_transformer_quant import (
        TQ_FP8,
        DEFAULT_MIN_LINEAR_FEATURES,
        _make_quant_config,
        make_filter_fn,
    )

    # scaled_mm asserts a bf16 weight, so skip a stray non-bf16 Linear.
    base = make_filter_fn(
        DEFAULT_MIN_LINEAR_FEATURES, _te_exclude_tokens(encoder), require_bf16 = True
    )

    def filter_fn(module: Any, fqn: str = "") -> bool:
        return base(module, fqn) and not _weight_has_zero_output_row(module)

    quantize_(encoder, _make_quant_config(TQ_FP8), filter_fn = filter_fn)


def _cast_fp8(encoder: Any, target: Any) -> None:
    import re
    import torch
    from diffusers.hooks import apply_layerwise_casting
    from diffusers.hooks.layerwise_casting import DEFAULT_SKIP_MODULES_PATTERN

    # Check the marker too: a pre-cast encoder has hooks, and re-registering one raises.
    if getattr(encoder, "_unsloth_te_cast_complete", False) and _has_layerwise_hooks(encoder):
        return

    class _AskPerLayer(tuple):
        """diffusers reads patterns once per module: the only place to stop its walk."""

        def __iter__(self):
            raise_if_load_stopped()
            return super().__iter__()

    skip = tuple(DEFAULT_SKIP_MODULES_PATTERN)

    # T5's gated FF casts activations to the wo weight dtype, racing the upcast hook.
    skip += tuple(re.escape(m) for m in (getattr(encoder, "_keep_in_fp32_modules", None) or ()))

    # Casting an lm_head tied to embed_tokens drags the embedding to fp8, crashing the first RMSNorm.
    get_out, get_in = (
        getattr(encoder, "get_output_embeddings", None),
        getattr(encoder, "get_input_embeddings", None),
    )
    out_emb = get_out() if callable(get_out) else None
    in_emb = get_in() if callable(get_in) else None
    if (
        out_emb is not None
        and in_emb is not None
        and getattr(out_emb, "weight", None) is getattr(in_emb, "weight", object())
    ):
        tied_name = next((n for n, m in encoder.named_modules() if m is out_emb), None)
        if tied_name:
            skip += (rf"^{re.escape(tied_name)}$",)

    # Gated-delta layers read conv1d.weight without calling the module, so no upcast hook runs.
    skip += (r"(^|\.)linear_attn\.conv1d$",)

    apply_layerwise_casting(
        encoder,
        storage_dtype = torch.float8_e4m3fn,
        compute_dtype = target.dtype,
        skip_modules_pattern = _AskPerLayer(skip),
        # fp8 embeddings would put every prompt token on the coarse grid.
        skip_modules_classes = (torch.nn.Embedding,),
    )
    _install_storage_restore(encoder)

    # randn_tensor cannot take fp8 from Module.dtype; a __class__ swap breaks output recording.
    compute_dtype = getattr(target, "dtype", None)
    try:
        if compute_dtype is not None:
            _install_dtype_override(type(encoder))
            encoder._unsloth_te_compute_dtype = compute_dtype
        encoder._unsloth_te_cast_complete = True
    except Exception:  # noqa: BLE001 - real HF encoders are heap-type nn.Modules; only doubles fail
        pass


TE_FP8_RESTORE_ENV = "UNSLOTH_TE_FP8_RESTORE_STORAGE"


def te_fp8_restore_enabled() -> bool:
    import os
    return (os.environ.get(TE_FP8_RESTORE_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _floating_slots(module: Any) -> list:
    out = []
    for sub in module.modules():
        for table in (sub._parameters, sub._buffers):
            for name, value in table.items():
                if value is not None and value.is_floating_point():
                    out.append((table, name, value))
    return out


def _is_compiling() -> bool:
    return _thread_compiling()


def _slot_version(value: Any) -> Any:
    try:
        return value._version
    except Exception:  # noqa: BLE001
        return None


def _restoring_hooks(hook: Any, stock_pre: Any, stock_post: Any) -> tuple:
    """Restores kept fp8 tensors after forward; replaced or modified slots and traced forwards are downcast."""
    import torch

    kept: dict = {}

    # Traced forwards inline diffusers' stock body: calling stock_pre breaks the graph.
    def pre_forward(module: Any, *args: Any, **kwargs: Any) -> Any:
        if _is_compiling():
            module.to(dtype = hook.compute_dtype, non_blocking = hook.non_blocking)
            return args, kwargs
        if not te_fp8_restore_enabled() or module.training:
            kept.pop(id(module), None)
            return stock_pre(module, *args, **kwargs)
        # module.to swaps a parameter's .data but replaces a buffer entry.
        stored = [
            (table, name, value.data if isinstance(value, torch.nn.Parameter) else value)
            for table, name, value in _floating_slots(module)
            if value.dtype == hook.storage_dtype
        ]
        # Outside inference_mode so compute copies keep a version counter for the in-place check.
        with torch.inference_mode(False), torch.no_grad():
            result = stock_pre(module, *args, **kwargs)
        entries = []
        for table, name, old in stored:
            new = table.get(name)
            if new is None:
                continue
            entries.append((table, name, old, new.data_ptr(), new.dtype, _slot_version(new)))
        kept[id(module)] = entries
        return result

    def post_forward(module: Any, output: Any) -> Any:
        if _is_compiling():
            module.to(dtype = hook.storage_dtype, non_blocking = hook.non_blocking)
            return output
        entries = kept.pop(id(module), None)
        if not entries or not te_fp8_restore_enabled():
            return stock_post(module, output)
        for table, name, old, ptr, dtype, version in entries:
            current = table.get(name)
            if (
                current is None
                or version is None
                or current.data_ptr() != ptr
                or current.dtype != dtype
                or _slot_version(current) != version
            ):
                return stock_post(module, output)
        for table, name, old, *_ in entries:
            current = table[name]
            if isinstance(current, torch.nn.Parameter):
                current.data = old
            else:
                table[name] = old
        if any(v.dtype == hook.compute_dtype for _t, _n, v in _floating_slots(module)):
            return stock_post(module, output)
        return output

    return pre_forward, post_forward


def _install_storage_restore(encoder: Any) -> int:
    if not te_fp8_restore_enabled():
        return 0
    try:
        from diffusers.hooks.layerwise_casting import LayerwiseCastingHook
    except Exception:  # noqa: BLE001 - diffusers without layerwise casting: nothing to change
        return 0
    import torch

    # The traced path inlines these bodies; any other keeps the stock hooks.
    if LayerwiseCastingHook.pre_forward.__code__.co_names != (
        "to",
        "compute_dtype",
        "non_blocking",
    ) or LayerwiseCastingHook.post_forward.__code__.co_names != (
        "to",
        "storage_dtype",
        "non_blocking",
    ):
        return 0
    changed = 0
    for module in encoder.modules():
        registry = getattr(module, "_diffusers_hook", None)
        for ref in getattr(registry, "_fn_refs", None) or ():
            hook = getattr(getattr(ref, "pre_forward", None), "__self__", None)
            if (
                type(hook) is not LayerwiseCastingHook
                or getattr(ref, "_unsloth_fp8_restore", False)
                or hook.storage_dtype not in (torch.float8_e4m3fn, torch.float8_e5m2)
            ):
                continue
            ref.pre_forward, ref.post_forward = _restoring_hooks(
                hook, ref.pre_forward, ref.post_forward
            )
            ref._unsloth_fp8_restore = True
            changed += 1
    return changed


def _install_dtype_override(cls: type) -> None:
    existing = cls.__dict__.get("dtype")
    if getattr(getattr(existing, "fget", None), "_unsloth_te_dtype_override", False):
        return
    original_fget = getattr(getattr(cls, "dtype", None), "fget", None)

    def _dtype(self):
        override = self.__dict__.get("_unsloth_te_compute_dtype")
        if override is not None:
            return override
        if original_fget is not None:
            return original_fget(self)
        raise AttributeError("dtype")

    _dtype._unsloth_te_dtype_override = True
    cls.dtype = property(_dtype)


def _has_layerwise_hooks(encoder: Any) -> bool:
    modules = getattr(encoder, "modules", None)
    if not callable(modules):
        return False
    for module in modules():
        registry = getattr(module, "_diffusers_hook", None)
        get_hook = getattr(registry, "get_hook", None)
        if callable(get_hook) and get_hook("layerwise_casting") is not None:
            return True
    return False


def _cast_nvfp4(encoder: Any, target: Any) -> None:
    from torchao.quantization import quantize_
    from torchao.prototype.mx_formats import NVFP4WeightOnlyConfig
    from .diffusion_transformer_quant import (
        DEFAULT_MIN_LINEAR_FEATURES,
        _quiet_config,
        make_filter_fn,
    )

    filter_fn = make_filter_fn(
        DEFAULT_MIN_LINEAR_FEATURES, _te_exclude_tokens(encoder), require_bf16 = True
    )
    quantize_(encoder, _quiet_config(NVFP4WeightOnlyConfig), filter_fn = filter_fn)


def _warn(logger: Any, what: str, exc: Exception) -> None:
    if logger is not None:
        logger.warning("diffusion.precision: text-encoder quant (%s) failed: %s", what, exc)


def _note(logger: Any, msg: str) -> None:
    if logger is not None:
        logger.info("diffusion.precision: %s", msg)
