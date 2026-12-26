# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Opt-in dynamic-activation torchao DiT quant; needs torch.compile (eager ~30x slower); torch and
torchao imported lazily; probes best-effort, GGUF fallback"""

from __future__ import annotations

import contextlib as _contextlib
import contextvars as _contextvars
import inspect as _inspect
import os as _os
import re as _re
import sys as _sys
import threading as _threading
from typing import Any, Callable, Optional

# stdlib-only module (no torch), so this stays inside the "imported lazily" promise above.
from core._torchao_stub import is_stubbed, torch_is_rocm
from .diffusion_native_quant import (
    int8_act_disabled,
    int8_act_requested,
    is_native_linear,
    rocm_rdna_w8a8_ready,
)
from .diffusion_nvfp4_flag import (
    nvfp4_blocked,
    nvfp4_diffusion_enabled,
    nvfp4_disabled_message,
    without_nvfp4,
)
from .diffusion_torchao_patches import install_torchao_int_mm_patch
from .family_profile import AutoPrefer as _AutoPrefer
from .family_profile import profile_table as _profile_table

# Also runs in the spawned smoke-probe child, which imports this module and nothing else of the backend.
install_torchao_int_mm_patch()

TQ_INT8 = "int8"
TQ_FP8 = "fp8"
TQ_NVFP4 = "nvfp4"
TQ_MXFP8 = "mxfp8"
TQ_AUTO = "auto"
TQ_SCHEMES = (TQ_INT8, TQ_FP8, TQ_NVFP4, TQ_MXFP8)
TQ_MODES = (TQ_AUTO,) + TQ_SCHEMES

# Schemes whose torchao path asserts bf16 weights: skip non-bf16 Linears.
_REQUIRE_BF16_SCHEMES = (TQ_FP8, TQ_MXFP8)

# Per-ROW fp8 is REQUIRED on outlier-heavy DiTs; stamped into prequant metadata.
FP8_GRANULARITY = "per_row"

# torchao ``activation_value_lb``: keeps an all-zero activation row off scale 0 (NaN, black frames); not calibrated.
FP8_ACTIVATION_VALUE_LB = 1e-12

# Skip linears below this feature size: a small FLOP share, so leaving them bf16 costs ~nothing.
DEFAULT_MIN_LINEAR_FEATURES = 512

# int8-only exclusions: _int_mm needs M > 16; AdaLN/timestep/pooled embedders run at M = 1.
_INT8_EXCLUDE_NAME_TOKENS = (
    "norm",  # AdaLN modulation .linear
    "_mod",  # Qwen img_mod / txt_mod
    "modulation",  # Flux.2 double/single_stream_modulation
    "timestep_embed",
    "guidance_embed",
    "time_text_embed",  # pooled-text + timestep; NOT context_embedder
    "pooled",
    # Krea 2 time_embed.linear_2 (M = batch); time_mod_proj is caught by "_mod", and the rest fall under min_features.
    "time_embed",
)


# int8 PER-FAMILY exclusions, on top of _INT8_EXCLUDE_NAME_TOKENS: ``FamilyProfile.int8_exclude_tokens`` on the
# registry rows (small-M text / audio streams, measured quality levers; the reasons sit next to the data). Baked into
# published int8 artifacts and validated at load, so tests/test_diffusion_family_data_freeze.py pins every value.
_INT8_FAMILY_EXCLUDE_NAME_TOKENS: dict[str, tuple[str, ...]] = _profile_table(
    "int8_exclude_tokens", quant = True
)
_QWENIMAGE_INT8_EXCLUDES = _INT8_FAMILY_EXCLUDE_NAME_TOKENS["qwen-image"]

# Applied ONLY inside ``int8_text_stream_scope(True)`` (streamed builds); hosted artifacts still validate since their
# exclusions are a superset. The scope is part of the prequant-cache key.
_INT8_FAMILY_RUNTIME_QUANT_TOKENS: dict[str, tuple[str, ...]] = _profile_table(
    "int8_runtime_quant_tokens", quant = True
)
INT8_TEXT_STREAM_ENV = "UNSLOTH_DIFFUSION_INT8_TEXT_STREAM"
_TEXT_STREAM_SCOPE: "_contextvars.ContextVar[bool]" = _contextvars.ContextVar(
    "unsloth_int8_text_stream", default = False
)


@_contextlib.contextmanager
def int8_text_stream_scope(streamed: bool):
    token = _TEXT_STREAM_SCOPE.set(bool(streamed))
    try:
        yield
    finally:
        _TEXT_STREAM_SCOPE.reset(token)


def int8_text_stream_enabled() -> bool:
    return (_os.environ.get(INT8_TEXT_STREAM_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def runtime_quant_tokens_for_scheme(scheme: str, family: Optional[str] = None) -> tuple[str, ...]:
    """Baked int8 exclusions quantised anyway; () outside ``int8_text_stream_scope(True)``."""
    if scheme != TQ_INT8 or not _TEXT_STREAM_SCOPE.get() or not int8_text_stream_enabled():
        return ()
    return _INT8_FAMILY_RUNTIME_QUANT_TOKENS.get(str(family or "").strip().lower(), ())


_INT8_FAMILY_STREAMED_WO_TOKENS: dict[str, tuple[str, ...]] = _profile_table(
    "int8_streamed_weight_only_tokens", quant = True
)
# Kill switches (=0): UNSLOTH_DIFFUSION_INT8_MODULATION keeps modulations bf16, UNSLOTH_DIFFUSION_INT8_GEMV uses
# torchao's forward, UNSLOTH_DIFFUSION_INT8_MOD_OUTLIERS keeps no dense outlier columns.
INT8_MODULATION_ENV = "UNSLOTH_DIFFUSION_INT8_MODULATION"


INT8_MOD_OUTLIERS_ENV = "UNSLOTH_DIFFUSION_INT8_MOD_OUTLIERS"
DEFAULT_MOD_OUTLIERS = 8


def int8_modulation_mode() -> str:
    """``wo`` (default) int8 weight-only; ``w8a8`` dynamic int8 activations, row-padded; ``w8a8rot`` the same behind a
    ConvRot rotation (both diagnostic); ``off``."""
    raw = (_os.environ.get(INT8_MODULATION_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no", "none"):
        return "off"
    return raw if raw in ("w8a8", "w8a8rot") else "wo"


def int8_mod_outliers() -> int:
    """Timestep-embedding outlier channels the weight-only modulations keep dense (0 = none)."""
    raw = (_os.environ.get(INT8_MOD_OUTLIERS_ENV) or "").strip()
    try:
        return max(0, min(16, int(raw))) if raw else DEFAULT_MOD_OUTLIERS
    except ValueError:
        return DEFAULT_MOD_OUTLIERS


def streamed_weight_only_tokens_for_scheme(
    scheme: str, family: Optional[str] = None
) -> tuple[str, ...]:
    """Name tokens a streamed int8 build stores weight-only; () outside ``int8_text_stream_scope(True)``."""
    if scheme != TQ_INT8 or not _TEXT_STREAM_SCOPE.get() or int8_modulation_mode() == "off":
        return ()
    return _INT8_FAMILY_STREAMED_WO_TOKENS.get(str(family or "").strip().lower(), ())


def _weight_only_config() -> Any:
    """torchao int8 weight-only (Int8Tensor, per-row weight scale, no activation quant) or None on an old torchao."""
    from torchao.quantization import Int8WeightOnlyConfig

    if "version" not in _inspect.signature(Int8WeightOnlyConfig).parameters:
        return None
    from torchao.quantization import Int8Tensor  # noqa: F401 - 0.14 has the config but no Int8Tensor

    return _quiet_config(Int8WeightOnlyConfig, version = 2)


def streamed_weight_only_layout(scheme: str, family: Optional[str] = None) -> dict:
    """Weight-only layout: {} out of scope, else name tokens, mode and dense outlier count."""
    tokens = streamed_weight_only_tokens_for_scheme(scheme, family)
    if not tokens:
        return {}
    mode = int8_modulation_mode()
    return {
        "weight_only_name_tokens": sorted(tokens),
        "weight_only_mode": mode,
        "weight_only_outliers": int8_mod_outliers() if mode == "wo" else 0,
    }


def _modulation_fqns(
    transformer: Any, tokens: tuple, min_features: int, *, quantized: bool
) -> list:
    import torch

    from .diffusion_int8_gemv import weight_only_parts
    from .diffusion_quant_pad import is_quantized_linear

    out = []
    for name, module in transformer.named_modules():
        lname = name.lower()
        if (
            not isinstance(module, torch.nn.Linear)
            or "lora_" in lname
            or not any(t in lname for t in tokens)
        ):
            continue
        if module.in_features < min_features or module.out_features < min_features:
            continue
        if quantized:
            if weight_only_parts(module.weight) is not None:
                out.append(name)
        elif getattr(module.weight, "dtype", None) == torch.bfloat16 and not is_quantized_linear(
            module
        ):
            out.append(name)
    return out


def quantize_streamed_weight_only(
    transformer: Any,
    scheme: str,
    family: Optional[str],
    *,
    min_features: int = DEFAULT_MIN_LINEAR_FEATURES,
    device: Any = None,
    logger: Any = None,
) -> tuple[str, ...]:
    """Quantise the still-dense Linears named by ``streamed_weight_only_tokens_for_scheme``; returns their fqns.
    Host-placed Linears are quantised on CUDA ``device`` and moved back.
    Weight-only (default): the timestep-embedding outlier channels stay dense beside the int8 codes and the fused GEMV
    runs them (``diffusion_int8_gemv``). An artifact loaded with them already weight-only only gets the GEMV forward.
    Best effort: any failure leaves them dense (the build is still valid, only bigger)."""
    layout = streamed_weight_only_layout(scheme, family)
    if not layout:
        return ()
    tokens = tuple(layout["weight_only_name_tokens"])
    mode = layout["weight_only_mode"]
    used = 0
    try:
        from torchao.quantization import quantize_

        from .diffusion_int8_gemv import install, split_outliers_, timestep_outlier_channels
        from .diffusion_quant_pad import wrap_small_m_linears

        names = _modulation_fqns(transformer, tokens, min_features, quantized = False)
        if not names:
            if mode == "wo":
                install(
                    transformer,
                    _modulation_fqns(transformer, tokens, min_features, quantized = True),
                    logger = logger,
                )
            return ()
        config = _weight_only_config() if mode == "wo" else _make_quant_config(scheme)
        if config is None:
            return ()
        wanted = frozenset(names)
        outliers = (
            timestep_outlier_channels(transformer, layout["weight_only_outliers"])
            if mode == "wo"
            else ()
        )
        if mode == "w8a8rot":
            from .diffusion_convrot import DEFAULT_CONVROT_GROUPSIZE, rotate_linears_
            rotate_linears_(
                transformer,
                [
                    n
                    for n in names
                    if transformer.get_submodule(n).in_features % DEFAULT_CONVROT_GROUPSIZE == 0
                ],
            )
        modules = dict(transformer.named_modules())
        splits: list = []

        def _split_and_quantize(module: Any) -> None:
            if outliers:
                splits.append(split_outliers_(module, outliers))
            quantize_(module, config)

        _hop_each(
            [modules[name] for name in names if name in wanted],
            _hop_device(device),
            _split_and_quantize,
        )
        if outliers:
            used = min(splits)
        if mode == "wo":
            install(transformer, names, logger = logger)
        else:
            wrap_small_m_linears(transformer, names)
    except Exception as exc:  # noqa: BLE001 - optimisation only: the rest of the build stands
        _warn(logger, f"{scheme}:streamed weight-only", exc)
        return ()
    try:
        transformer._unsloth_weight_only_layout = {**layout, "weight_only_outliers": used}
    except Exception:  # noqa: BLE001 - marker is best-effort
        pass
    if logger is not None:
        logger.info(
            "diffusion.transformer_quant: %s %d streamed modulation Linear(s) (%s; %d dense outlier channels)",
            {
                "wo": "int8 weight-only",
                "w8a8": "int8 W8A8 padded",
                "w8a8rot": "int8 W8A8 ConvRot padded",
            }[mode],
            len(names),
            ", ".join(tokens),
            used,
        )
    return tuple(names)


# ALL-scheme PER-FAMILY exclusions (``FamilyProfile.quant_exclude_tokens``): unlike the int8 table above, these also
# apply to fp8 / mxfp8 / nvfp4, whose scaled_mm paths otherwise quantise every eligible Linear.
_FAMILY_QUANT_EXCLUDE_NAME_TOKENS: dict[str, tuple[str, ...]] = _profile_table(
    "quant_exclude_tokens", quant = True
)

# fp8-only PER-FAMILY exclusions (``FamilyProfile.fp8_exclude_tokens``), on top of the all-scheme table above.
_FP8_FAMILY_EXCLUDE_NAME_TOKENS: dict[str, tuple[str, ...]] = _profile_table(
    "fp8_exclude_tokens", quant = True
)

_FP8_FAMILY_WEIGHT_ONLY_NAME_TOKENS: dict[str, tuple[str, ...]] = _profile_table(
    "fp8_weight_only_tokens", quant = True
)


def apply_fp8_weight_only(
    transformer: Any,
    scheme: str,
    family: Optional[str] = None,
    *,
    logger: Any = None,
) -> tuple[str, ...]:
    """Dequantise the family's fp8 weight-only Linears to dense bf16 (hosted and runtime builds stay bitwise equal)."""
    if scheme != TQ_FP8:
        return ()
    tokens = _FP8_FAMILY_WEIGHT_ONLY_NAME_TOKENS.get(str(family or "").strip().lower(), ())
    if not tokens:
        return ()
    import torch

    done = []
    for fqn, module in transformer.named_modules():
        weight = getattr(module, "weight", None)
        if (
            not isinstance(module, torch.nn.Linear)
            or type(weight).__name__ != "Float8Tensor"
            or not any(token in fqn for token in tokens)
        ):
            continue
        with torch.no_grad():
            dense = weight.dequantize().contiguous()
        module.weight = torch.nn.Parameter(dense, requires_grad = False)
        done.append(fqn)
    if done and logger is not None:
        logger.info(
            "diffusion.transformer_quant: %d fp8 linears weight-only on %s (%s)",
            len(done),
            family,
            ", ".join(done),
        )
    return tuple(done)


# Int8 PER-FAMILY row PADDING (``FamilyProfile.int8_pad_tokens``), the alternative to excluding a small-M Linear.
# ``_int_mm``'s floor is a GEMM shape constraint, not a numerical one: padding the activation up to 32 rows, running
# the matmul and slicing the result back returns the caller's rows BITWISE unchanged (torchao's int8 dynamic path
# scales activations per row, so the pad rows cannot reach them -- see diffusion_quant_pad for why that is asserted
# rather than assumed). A family with a PUBLISHED int8 checkpoint moves from exclude to pad only with a rebuild and
# republish, since _validate_checkpoint compares the baked exclusion set against exclude_tokens_for_scheme.
_INT8_FAMILY_PAD_NAME_TOKENS: dict[str, tuple[str, ...]] = _profile_table(
    "int8_pad_tokens", quant = True
)


def pad_tokens_for_scheme(scheme: str, family: Optional[str] = None) -> tuple[str, ...]:
    """int8 only, disjoint from the exclude tokens; includes a streamed build's runtime-quantised text stream."""
    if scheme != TQ_INT8:
        return ()
    key = str(family or "").strip().lower()
    tokens = _INT8_FAMILY_PAD_NAME_TOKENS.get(key, ())
    runtime = tuple(t for t in runtime_quant_tokens_for_scheme(scheme, key) if t not in tokens)
    return tokens + runtime


def apply_small_m_padding(
    transformer: Any,
    scheme: str,
    family: Optional[str] = None,
    *,
    logger: Any = None,
) -> tuple[str, ...]:
    """Call after quantising in place, since padding reparents Linears; raises on any unsafe one."""
    tokens = pad_tokens_for_scheme(scheme, family)
    if not tokens:
        return ()
    from .diffusion_quant_pad import matching_linear_fqns, wrap_small_m_linears

    wrapped = wrap_small_m_linears(transformer, matching_linear_fqns(transformer, tokens))
    if wrapped and logger is not None:
        logger.info(
            "diffusion.transformer_quant: padded %d small-M %s linears on %s",
            len(wrapped),
            scheme,
            family,
        )
    return wrapped


# Per-family int8 ConvRot (``FamilyProfile.int8_convrot``): (group, rotated fqn suffixes); not an exclusion, so plain
# artifacts still validate.
_INT8_FAMILY_CONVROT_SPECS = _profile_table("int8_convrot", quant = True)
# A spec with group 0 (ltx-2.5) only names a HOSTED rotated build: no runtime rotation, so no entry here.
_INT8_FAMILY_CONVROT: dict[str, tuple[int, tuple[str, ...]]] = {
    name: (spec.group, spec.suffixes)
    for name, spec in _INT8_FAMILY_CONVROT_SPECS.items()
    if spec.group
}
_INT8_FAMILY_CONVROT_FILENAME: dict[str, str] = {
    name: spec.filename for name, spec in _INT8_FAMILY_CONVROT_SPECS.items() if spec.filename
}
# Only this repo gets the rotated name prepended: a same-named file elsewhere is not this build.
_INT8_FAMILY_CONVROT_REPO: dict[str, str] = {
    name: spec.repo for name, spec in _INT8_FAMILY_CONVROT_SPECS.items() if spec.repo
}
# Variant repos that also host a rotated build (``<Model>-INT8-ConvRot.safetensors``), listed for the same reason.
_INT8_FAMILY_CONVROT_VARIANT_REPOS: dict[str, tuple[str, ...]] = {
    name: spec.variant_repos
    for name, spec in _INT8_FAMILY_CONVROT_SPECS.items()
    if spec.variant_repos
}
# Families whose int8 runs ConvRot unless the env turns it off; the rest stay opt-in (``=1``).
_INT8_FAMILY_CONVROT_DEFAULT_ON: frozenset[str] = frozenset(
    name for name, spec in _INT8_FAMILY_CONVROT_SPECS.items() if spec.default_on
)

_INT8_FAMILY_CONVROT_HOSTED_PLAIN: frozenset[str] = frozenset(
    name for name, spec in _INT8_FAMILY_CONVROT_SPECS.items() if spec.hosted_plain
)

INT8_CONVROT_ENV = "UNSLOTH_DIFFUSION_INT8_CONVROT"


def int8_convrot_enabled(family: Optional[str] = None) -> bool:
    """``UNSLOTH_DIFFUSION_INT8_CONVROT``: ``1`` turns ConvRot on for every family with a table entry, ``0`` turns it
    off everywhere (the kill switch); unset follows the family default."""
    raw = (_os.environ.get(INT8_CONVROT_ENV) or "").strip().lower()
    if raw in ("1", "on", "true", "yes"):
        return True
    if raw in ("0", "off", "false", "no"):
        return False
    return str(family or "").strip().lower() in _INT8_FAMILY_CONVROT_DEFAULT_ON


def convrot_drops_plain_hosted(scheme: str, family: Optional[str] = None) -> bool:
    """True when an int8 load must skip the family's unrotated hosted files (``ConvRotSpec.hosted_plain``)."""
    if scheme != TQ_INT8:
        return False
    key = str(family or "").strip().lower()
    return key in _INT8_FAMILY_CONVROT_HOSTED_PLAIN and int8_convrot_enabled(key)


def convrot_spec_for_scheme(
    scheme: str, family: Optional[str] = None
) -> tuple[int, tuple[str, ...]]:
    """The family's int8 ConvRot table entry, regardless of the opt-in flag."""
    if scheme != TQ_INT8:
        return 0, ()
    return _INT8_FAMILY_CONVROT.get(str(family or "").strip().lower(), (0, ()))


def convrot_prequant_filename(scheme: str, family: Optional[str] = None) -> Optional[str]:
    if scheme != TQ_INT8:
        return None
    return _INT8_FAMILY_CONVROT_FILENAME.get(str(family or "").strip().lower())


def convrot_prequant_repo(scheme: str, family: Optional[str] = None) -> Optional[str]:
    """The repo the family's rotated int8 artifact is published to, or None."""
    if scheme != TQ_INT8:
        return None
    return _INT8_FAMILY_CONVROT_REPO.get(str(family or "").strip().lower())


def convrot_prequant_variant_repo(
    scheme: str, family: Optional[str], repo_id: Optional[str]
) -> bool:
    """Whether ``repo_id`` is a variant repo that hosts the family's rotated int8 build under its own name."""
    if scheme != TQ_INT8 or not repo_id:
        return False
    key = str(repo_id).strip().lower()
    repos = _INT8_FAMILY_CONVROT_VARIANT_REPOS.get(str(family or "").strip().lower(), ())
    return any(key == r.lower() for r in repos)


def convrot_fqns(
    transformer: Any, filter_fn: Any, group: int, suffixes: tuple[str, ...]
) -> tuple[str, ...]:
    """Quantized Linears matching ``suffixes`` with width divisible by ``group`` (LoRA ``base_layer`` stays exact)."""
    from .diffusion_convrot import rotatable_fqns

    rotatable, _ = rotatable_fqns(transformer, filter_fn, group)
    names = tuple(n for s in suffixes for n in (s, s + ".base_layer"))
    return tuple(f for f in rotatable if any(f == n or f.endswith("." + n) for n in names))


def apply_runtime_convrot(
    transformer: Any,
    scheme: str,
    family: Optional[str],
    filter_fn: Any,
    *,
    target: Any = None,
    logger: Any = None,
) -> tuple[str, ...]:
    """Rotate BEFORE quantize_; a later failure leaves an exact dense model, so fallback stays correct."""
    group, suffixes = convrot_spec_for_scheme(scheme, family)
    if not group or not int8_convrot_enabled(family):
        return ()
    from .diffusion_convrot import CONVROT_ATTR, CONVROT_KIND, rotate_linears_, warm_rotation_cache

    rotated = rotate_linears_(
        transformer, convrot_fqns(transformer, filter_fn, group, suffixes), group
    )
    if rotated:
        # forward device, not the weights' (CPU-first quantize)
        weight = transformer.get_submodule(rotated[0]).weight
        device = getattr(target, "torch_device", None) or getattr(target, "device", None)
        dtype = getattr(target, "dtype", None)
        try:
            warm_rotation_cache(
                transformer,
                device or weight.device,
                dtype if dtype is not None and not isinstance(dtype, str) else weight.dtype,
            )
        except Exception:  # noqa: BLE001 - only saves one recompile
            pass
    try:
        setattr(
            transformer,
            CONVROT_ATTR,
            {"kind": CONVROT_KIND, "group": group, "linears": len(rotated)},
        )
    except Exception:  # noqa: BLE001 - diagnostic marker only
        pass
    if logger is not None:
        logger.info(
            "diffusion.transformer_quant: ConvRot group %d on %d %s linears (%s)",
            group,
            len(rotated),
            scheme,
            family,
        )
    return rotated


# nvfp4 raises on an empty activation (``FamilyProfile.nvfp4_zero_row_tokens``); HunyuanVideo-1.5's attention trim
# hits it every t2v render.
_NVFP4_FAMILY_ZERO_ROW_NAME_TOKENS: dict[str, tuple[str, ...]] = _profile_table(
    "nvfp4_zero_row_tokens", quant = True
)


def zero_row_tokens_for_scheme(scheme: str, family: Optional[str] = None) -> tuple[str, ...]:
    if scheme != TQ_NVFP4:
        return ()
    return _NVFP4_FAMILY_ZERO_ROW_NAME_TOKENS.get(str(family or "").strip().lower(), ())


# Weight subclasses whose activation quantiser asserts a contiguous input (torchao ``to_mx`` "unsupported",
# ``nvfp4_quantize`` "Only support contiguous data for now"), and whose dispatch has no op for a stride-0 view.
_CONTIGUOUS_INPUT_WEIGHTS = frozenset({"MXTensor", "NVFP4Tensor"})


def _contiguous_input_pre_hook(module: Any, args: tuple) -> Optional[tuple]:
    if args and hasattr(args[0], "is_contiguous") and not args[0].is_contiguous():
        return (args[0].contiguous(), *args[1:])
    return None


def guard_contiguous_activations(module: Any, *, logger: Any = None) -> int:
    """Hand MX / NVFP4 Linears a contiguous activation. A broadcast input such as ``temb.expand(B, S, D)`` (FLUX.3's
    per-token modulation, any adaLN fed an expanded embedding) is a stride-0 view; torchao's MX and NVFP4 activation
    quantisers assert contiguity and crash at the first denoise step. ``contiguous()`` is a no-op for the contiguous
    inputs every other call passes, and dynamo traces the pre-hook into the compiled graph. Idempotent; returns how
    many Linears it hooked."""
    named = getattr(module, "named_modules", None)
    if not callable(named):
        return 0
    hooked = 0
    for _name, sub in named():
        if callable(getattr(type(sub), "dequantized_weight", None)):
            # Packed / stored Linears rebuild ``weight`` on each read (not MX / NVFP4); reading it decodes the layer.
            continue
        weight = getattr(sub, "weight", None)
        if type(weight).__name__ not in _CONTIGUOUS_INPUT_WEIGHTS or getattr(
            sub, "_unsloth_contig_hook", False
        ):
            continue
        try:
            sub.register_forward_pre_hook(_contiguous_input_pre_hook)
            sub._unsloth_contig_hook = True
            hooked += 1
        except Exception:  # noqa: BLE001 - a module refusing hooks keeps its old behaviour
            continue
    if hooked and logger is not None:
        logger.info(
            "diffusion.transformer_quant: contiguous-input guard on %d MX/NVFP4 linears", hooked
        )
    return hooked


def apply_zero_row_guard(
    transformer: Any,
    scheme: str,
    family: Optional[str] = None,
    *,
    logger: Any = None,
) -> tuple[str, ...]:
    """Guard zero-row-reachable quantized Linears; call AFTER quantization (else the first t2v render crashes). Every
    post-quantisation site calls this, so it also installs the contiguous-input guard for MX / NVFP4 weights and the
    family's fp8 weight-only Linears."""
    guard_contiguous_activations(transformer, logger = logger)
    apply_fp8_weight_only(transformer, scheme, family, logger = logger)
    tokens = zero_row_tokens_for_scheme(scheme, family)
    if not tokens:
        return ()
    from .diffusion_quant_pad import matching_linear_fqns, wrap_zero_row_linears

    wrapped = wrap_zero_row_linears(transformer, matching_linear_fqns(transformer, tokens))
    if wrapped and logger is not None:
        logger.info(
            "diffusion.transformer_quant: zero-row guarded %d %s linears on %s",
            len(wrapped),
            scheme,
            family,
        )
    return wrapped


def exclude_tokens_for_scheme(
    scheme: str,
    family: Optional[str] = None,
    *,
    baked: bool = False,
) -> tuple[str, ...]:
    """Name tokens to exclude from quantisation for ``scheme`` (optionally family-specific). int8
    (M>16) skips the M=1 modulation / conditioning-embedder projections
    (_INT8_EXCLUDE_NAME_TOKENS) plus per-family small-M text streams
    (_INT8_FAMILY_EXCLUDE_NAME_TOKENS); other schemes (scaled_mm) exclude nothing.
    ``family=None`` preserves the historical behaviour. Shared by the runtime path and the
    offline prequant builder so they never drift (else an int8 checkpoint bakes the small-M
    projections and crashes at the first denoise on Flux / Qwen). ``FamilyProfile.quant_exclude_tokens`` applies
    to every scheme, ``FamilyProfile.fp8_exclude_tokens`` to fp8 only. Streamed builds drop runtime tokens; ``baked`` keeps the published-artifact list."""
    key = str(family or "").strip().lower()
    every_scheme = _FAMILY_QUANT_EXCLUDE_NAME_TOKENS.get(key, ())
    if scheme == TQ_INT8:
        family_tokens = _INT8_FAMILY_EXCLUDE_NAME_TOKENS.get(key, ())
        runtime = () if baked else runtime_quant_tokens_for_scheme(scheme, key)
        if runtime:
            family_tokens = tuple(t for t in family_tokens if t not in runtime)
        return _INT8_EXCLUDE_NAME_TOKENS + family_tokens + every_scheme
    if scheme == TQ_FP8:
        return every_scheme + fp8_accuracy_exclude_tokens(family)
    return every_scheme


def fp8_accuracy_exclude_tokens(family: Optional[str]) -> tuple[str, ...]:
    """The family's fp8-only keep-list: accuracy, not crash safety, so a file quantising them still runs."""
    return _FP8_FAMILY_EXCLUDE_NAME_TOKENS.get(str(family or "").strip().lower(), ())


_SCHEME_DIVISIBLE: dict[str, int] = {TQ_FP8: 16, TQ_NVFP4: 16, TQ_MXFP8: 32}


def divisible_for_scheme(scheme: str) -> int:
    """The in/out feature alignment ``scheme``'s GEMM requires, 0 when it has none."""
    return _SCHEME_DIVISIBLE.get(scheme, 0)


# int8 leads: full-rate on consumer cards (which halve fp8 FP32 accumulate).
# nvfp4 reaches auto only via ``_FAMILY_AUTO_PREFER``. sm_103 reorders its rung: ``_sm103_order``.
_AUTO_LADDER: tuple[tuple[tuple[int, int], tuple[str, ...]], ...] = (
    (
        (10, 0),
        (TQ_INT8, TQ_FP8, TQ_MXFP8),
    ),  # Blackwell sm_100+
    ((8, 9), (TQ_INT8, TQ_FP8)),  # Ada sm_89 / Hopper sm_90
    ((8, 0), (TQ_INT8,)),  # Ampere sm_80 / sm_86
)
# Blackwell Ultra (B300 / GB300) only, matched exactly: its tensor cores drop nearly all dense INT8 throughput
# (datasheet 307 TOPS INT8 vs 9 PFLOPS FP8, sparse). Other caps (sm_101 / sm_107 / sm_110 / sm_12x) keep the ladder.
_SM103_CAP = (10, 3)
# FP8 first changes the output, so it applies only where fp8 passed the accuracy gate against bf16 (B200, LPIPS mean
# <= 0.25 with the SSIM / CLIP bars; outputs/prequant_gate): flux.1 schnell / dev / krea-dev, both FLUX.2s, Z-Image,
# Krea 2, Lumina 2, Qwen-Image with the activation floor (28/28), FLUX.3 Klein 0.033 (keep-list, 11 cases),
# Wan2.2-TI2V-5B 0.17. Every other family (unmeasured, or fp8 over the bar) keeps the sm_100 int8-first order.
_SM103_FP8_FIRST_FAMILIES = frozenset(
    {
        "flux.1",
        "flux.2-klein",
        "flux.2-dev",
        "flux.3-klein",
        "flux.3-klein-base",
        "z-image",
        "krea-2",
        "lumina-2",
        "qwen-image",
        "wan2.2-ti2v-5b",
    }
)
# Of those, the families with an MXFP8 row on record (same gate): flux.1 schnell 0.160, FLUX.2 Klein 0.091,
# FLUX.2-dev 0.106, Z-Image 0.149, Krea 2 0.170, FLUX.3 Klein 0.024. Only they try mxfp8 before int8 when fp8 fails.
_SM103_MXFP8_BEFORE_INT8_FAMILIES = frozenset(
    {
        "flux.1",
        "flux.2-klein",
        "flux.2-dev",
        "flux.3-klein",
        "flux.3-klein-base",
        "z-image",
        "krea-2",
    }
)


def _sm103_order(order: list[str], family_key: str) -> list[str]:
    """``order`` for an FP8-first family on sm_103: fp8, then nvfp4 (a gated head), then int8 and mxfp8, with mxfp8
    ahead of int8 only for a family whose mxfp8 output is on record. Anything else keeps its place after them."""
    mxfp8_first = family_key in _SM103_MXFP8_BEFORE_INT8_FAMILIES
    rank = {
        TQ_FP8: 0,
        TQ_NVFP4: 1,
        TQ_MXFP8: 2 if mxfp8_first else 3,
        TQ_INT8: 3 if mxfp8_first else 2,
    }
    return sorted(order, key = lambda scheme: rank.get(scheme, 4))


# Families whose activation ranges break specific schemes at the MODEL level (``FamilyProfile.scheme_deny``; the smoke
# probe only proves the GEMM runs). The deny also applies to an EXPLICIT request; a passing NVFP4 gate record lifts an
# nvfp4 deny per base. Measurements next to the data (qwen-image).
_FAMILY_SCHEME_DENY: dict[str, frozenset[str]] = _profile_table("scheme_deny", quant = True)


# ``FamilyProfile.auto_prefer``: a family's head of the ``auto`` order, ahead of ``_AUTO_LADDER``.
_FAMILY_AUTO_PREFER: dict[str, _AutoPrefer] = _profile_table("auto_prefer", quant = True)

_FAMILY_AUTO_SKIP: dict[str, frozenset[str]] = _profile_table("auto_scheme_skip", quant = True)


# AUTO keeps bf16 while it fits (image AUTO rule in diffusion_families); INT8 when bf16 would offload.
_FAMILY_AUTO_BF16_WHEN_RESIDENT: dict[str, str] = _profile_table(
    "auto_bf16_when_resident", quant = True
)


def auto_bf16_when_resident_reason(family: Optional[str]) -> Optional[str]:
    return _FAMILY_AUTO_BF16_WHEN_RESIDENT.get(str(family or "").strip().lower())


def auto_bf16_when_resident_cap_reason(
    family: Optional[str], capability: Optional[tuple[int, int]]
) -> Optional[str]:
    if capability is None:
        return None
    return _CAP_AUTO_BF16_WHEN_RESIDENT.get((str(family or "").strip().lower(), tuple(capability)))


# Measured on B200 (sm_100); qwen-image-2.1 is deliberately absent because int8 wins there.
_SM100_INT8_SLOWER = "bf16 kept: int8 and fp8 measured slower than bf16 on this GPU (sm_100)"
_CAP_AUTO_BF16_WHEN_RESIDENT: dict[tuple[str, tuple[int, int]], str] = {
    ("flux.3-klein", (10, 0)): _SM100_INT8_SLOWER,
    ("minimax-h3-image", (10, 0)): _SM100_INT8_SLOWER,
    ("ltx-2.5", (10, 0)): _SM100_INT8_SLOWER,
}


# Hosted-checkpoint auto order: int8 from Turing up (``torch._int_mm`` has no capability gate), then fp8, then bf16.
_HOSTED_AUTO_FLOORS: tuple[tuple[str, tuple[int, int]], ...] = (
    (TQ_INT8, (7, 5)),
    (TQ_FP8, (8, 9)),
)


def hosted_auto_scheme_order(
    family: Optional[str], cap: Optional[tuple[int, int]]
) -> tuple[str, ...]:
    """Hosted schemes auto tries for ``family`` at ``cap``, best first; () means bf16. Deny / auto-skip tables apply."""
    if cap is None:
        return ()
    skip = _FAMILY_AUTO_SKIP.get(str(family or "").strip().lower(), frozenset())
    return tuple(
        scheme
        for scheme, floor in _HOSTED_AUTO_FLOORS
        if tuple(cap) >= floor and scheme not in skip and not _family_denied(family, scheme)
    )


# Schemes denied for TRAINING on top of the inference table (``FamilyProfile.train_scheme_deny``): the inference
# evidence is rendering evidence, not evidence that a LoRA converges on those frozen linears.
_FAMILY_TRAIN_SCHEME_DENY: dict[str, frozenset[str]] = _profile_table(
    "train_scheme_deny", quant = True
)


def _nvfp4_gate_passed(family, base_repo) -> bool:
    """Lazy import: the stdlib-only smoke-probe child imports this module whole."""
    if not nvfp4_diffusion_enabled():
        return False
    try:
        from .diffusion_nvfp4_gate import nvfp4_gate_passed
        return bool(nvfp4_gate_passed(family, base_repo))
    except Exception:  # noqa: BLE001 -- see the docstring: an unanswerable gate keeps the deny
        return False


def _nvfp4_gate_backend_ok(family, base_repo, device: Any) -> bool:
    """Whether a passing gate record was measured on the backend this device selects; failure keeps the deny."""
    if not nvfp4_diffusion_enabled():
        return False
    try:
        from .diffusion_nvfp4_gate import nvfp4_gate_backends, nvfp4_gate_flashinfer_mismatch
        from .diffusion_nvfp4_ops import select_nvfp4_backend

        backend = str(select_nvfp4_backend(device)).strip().lower()
        if backend not in nvfp4_gate_backends(family, base_repo):
            return False
        # Auto takes a gated head only on a flashinfer whose kernels the record covers; an unreadable version is not
        # covered. Silent: auto then runs another scheme, and the warning belongs to a load that runs those kernels.
        return (
            backend != "flashinfer"
            or nvfp4_gate_flashinfer_mismatch(family, base_repo, backend_active = True) is None
        )
    except Exception:  # noqa: BLE001 -- see the docstring: an unanswerable probe keeps the deny
        return False


def _nvfp4_backend_is(device: Any, name: str) -> bool:
    """Whether ``select_nvfp4_backend`` picks ``name`` for ``device``; failure drops the head."""
    if not nvfp4_diffusion_enabled():
        return False
    try:
        from .diffusion_nvfp4_ops import select_nvfp4_backend
        return str(select_nvfp4_backend(device)) == str(name)
    except Exception:  # noqa: BLE001 -- see the docstring: an unanswerable probe drops the head
        return False


def _family_denied(
    family,
    scheme: str,
    base_repo: Optional[str] = None,
) -> bool:
    """Whether the deny table rules ``scheme`` out; a gate record lifts nvfp4 per BASE, not per family."""
    if scheme not in _FAMILY_SCHEME_DENY.get(str(family or "").strip().lower(), ()):
        return False
    if scheme == TQ_NVFP4 and _nvfp4_gate_passed(family, base_repo):
        return False
    return True


def _nvfp4_gate_failure(family) -> Optional[str]:
    """The measured gate failure behind a family's nvfp4 deny, or None; lazy, the video registry imports late."""
    try:
        from .video_families import nvfp4_gate_failure
        return nvfp4_gate_failure(family)
    except Exception:  # noqa: BLE001 -- no reason on file falls back to the generic deny text
        return None


def _family_train_denied(
    family,
    scheme: str,
    base_repo: Optional[str] = None,
) -> bool:
    """``_family_denied`` plus training-only denies (always a superset); nvfp4 is denied for every family."""
    if scheme == TQ_NVFP4:
        return True
    key = str(family or "").strip().lower()
    return _family_denied(family, scheme, base_repo) or scheme in _FAMILY_TRAIN_SCHEME_DENY.get(
        key, ()
    )


def nvfp4_gated_base(family: Optional[str]) -> Optional[str]:
    """Base of family whose passing NVFP4 gate record lifts the family deny, else None; judged
    network-free as the loader will, for GGUF picks whose base is unknown until load."""
    if not family:
        return None
    try:
        from .diffusion_nvfp4_gate import load_gate_records
        records = load_gate_records()
    except Exception:  # noqa: BLE001 -- no readable record means nothing is lifted
        return None
    name = str(family).strip().lower()
    for record in records:
        base = record.get("base_repo")
        if (
            str(record.get("family", "")).strip().lower() == name
            and base
            and _nvfp4_gate_passed(name, base)
        ):
            return str(base)
    return None


def family_denies_scheme(
    family: Optional[str],
    scheme: str,
    base_repo: Optional[str] = None,
) -> bool:
    """Whether the deny list rules ``scheme`` out for ``family``, so a refusal can tell it from a missing kernel."""
    return _family_denied(family, scheme, base_repo)


def explain_unusable_scheme(
    family: Optional[str],
    scheme: str,
    base_repo: Optional[str] = None,
    *,
    prequant_missing: bool = False,
) -> str:
    """Why an EXPLICIT ``scheme`` got None: family deny, unusable torchao, or a GPU without the kernels."""
    if nvfp4_blocked(scheme):
        return nvfp4_disabled_message()
    if family_denies_scheme(family, scheme, base_repo):
        if scheme == TQ_NVFP4:
            failure = _nvfp4_gate_failure(family)
            if failure is not None:
                return (
                    f"'{scheme}' is ruled out for family '{family}'"
                    + (f" on base '{base_repo}'" if base_repo else "")
                    + f": it was measured and failed the NVFP4 accuracy gate ({failure})"
                )
            return (
                f"'{scheme}' is ruled out for family '{family}'"
                + (f" on base '{base_repo}'" if base_repo else "")
                + ": no reviewed NVFP4 accuracy-gate record (core/inference/"
                "nvfp4_gate_record.json) covers this base at the policy this build resolves, so "
                "nothing has measured what those per-layer precisions do to the render"
            )
        return (
            f"'{scheme}' is ruled out for family '{family}' by the measured accuracy gate (it "
            "renders black frames or fails the quality bar on this DiT), whatever the GPU"
        )
    if prequant_missing:
        return (
            f"'{scheme}' needs a pre-quantized checkpoint for family '{family}' and none is "
            "available for this model (no hosted repo for this base and no transformer_prequant_path)"
        )
    unavailable = torchao_unavailable_reason()
    if unavailable is not None:
        return (
            f"the torchao in this install cannot run any dense quant scheme ({unavailable}); this "
            "is a package/version problem, not a limit of the GPU"
        )
    return f"'{scheme}' is not usable for family '{family}' on this GPU"


def _precision_card_key(device: Any, ordinal: Optional[int]) -> Optional[str]:
    """The smoke-cache card key for ``device`` WITHOUT initialising CUDA; None when it cannot be told."""
    if device is None:
        return None
    device = str(device)
    if device != "cuda":
        return device
    if ordinal is not None:
        return f"cuda:{ordinal}"
    torch = _sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_initialized():
            return f"cuda:{torch.cuda.current_device()}"
    except Exception:  # noqa: BLE001 -- an unreadable index reads no probe verdict
        pass
    return None


_PRECISION_PERSISTED_TABLES: dict[str, Optional[dict[str, bool]]] = {}


def _probed_unusable(scheme: str, card: Optional[str]) -> bool:
    """A recorded smoke-probe failure for ``scheme`` on ``card`` (this process, else the persisted table)."""
    if card is None:
        return False
    cached = _SMOKE_CACHE.get((scheme, card))
    if cached is not None:
        return cached is False
    # Read once per card: status polls this, and a later probe lands in ``_SMOKE_CACHE``, which wins above.
    if card not in _PRECISION_PERSISTED_TABLES:
        _PRECISION_PERSISTED_TABLES[card] = _persisted_probe_table(card)
    table = _PRECISION_PERSISTED_TABLES[card]
    return isinstance(table, dict) and table.get(scheme) is False


def _denied_precision_reason(family: Optional[str], scheme: str, base_repo: Optional[str]) -> str:
    """``explain_unusable_scheme``'s family-deny text, short enough for a dropdown, measured numbers kept."""
    if scheme == TQ_NVFP4:
        failure = _nvfp4_gate_failure(family)
        if failure is not None:
            return f"Measured and failed the NVFP4 accuracy gate for this model: {failure}"
        return "No NVFP4 accuracy-gate record covers this model yet, so NVFP4 is not offered for it"
    return (
        f"{scheme.upper()} is ruled out for this model by the measured accuracy gate (black frames or "
        "below the quality bar), whatever the GPU"
    )


def torchao_probe_governs(
    scheme: str,
    target: Any,
    *,
    model_kind: Optional[str] = "pipeline",
    offload: Optional[bool] = None,
    modular: bool = False,
    family: Optional[str] = None,
) -> bool:
    """Whether an explicit ``scheme`` on ``target`` stands or falls on the torchao smoke probe. False when the load
    could take a native path that skips the probe, mirroring the image and video precision checks: a ROCm / stubbed
    torchao / MPS host, the fp16 Turing linears, or native INT8 under offload (``offload`` None = not known, counted
    as possible). No target, or an unanswerable host check, also reads False, so a probe verdict is never applied to a
    load that would not run the probed kernels."""
    if target is None:
        return False
    try:
        if model_kind != "pipeline":
            return True  # a GGUF pick reaches dense quant only through torchao
        if scheme in NATIVE_QUANT_SCHEMES and not modular and native_quant_host(target):
            return False
        if fp16_card_native_host(target, scheme):
            return False
        if (
            offload is not False
            and scheme in NATIVE_OFFLOAD_SCHEMES
            and native_offload_host(target)
        ):
            return False
        if scheme == TQ_FP8 and str(family or "").strip().lower() == "minimax-h3":
            # MiniMax-H3 runs its hosted fp8 codes stored where torchao's fp8 GEMM fails (the video precision check).
            from .video_minimax_h3_native_quant import h3_hosted_fp8_storage_host
            if h3_hosted_fp8_storage_host(target):
                return False
        return True
    except Exception:  # noqa: BLE001 -- see the docstring
        return False


def precision_target(device: Any, dtype: Any, ordinal: Optional[int]) -> Any:
    """A device target for ``precision_options`` from a load's recorded device, dtype and card, or None. No allocation;
    the dtype may be a ``torch.dtype`` or its name."""
    try:
        import torch

        from .diffusion_device import diffusion_device_target_from_torch_device

        if not isinstance(dtype, torch.dtype):
            dtype = getattr(torch, str(dtype or "").replace("torch.", ""), None)
        if not isinstance(dtype, torch.dtype) or device is None:
            return None
        device = str(device)
        if device == "cuda" and ordinal is not None:
            device = f"cuda:{int(ordinal)}"
        return diffusion_device_target_from_torch_device(device, dtype)
    except Exception:  # noqa: BLE001 -- no target, no probe verdicts
        return None


def plan_precision_options(
    family: Optional[str],
    *,
    model_kind: Optional[str],
    repo_id: Optional[str],
    base_repo: Optional[str],
    gpu_ordinal: Optional[int],
    target: Any = None,
    offload: Optional[bool] = None,
    modular: bool = False,
) -> Optional[dict[str, Optional[str]]]:
    """``precision_options`` for a download plan, judged on the base the load check uses: a pipeline is its own base;
    a GGUF without one is judged on a gate-lifted base, as ``assert_precision_available`` does. None without a family.
    Probe verdicts need the planned ``target``; without one only the family table answers."""
    if not family:
        return None
    try:
        if model_kind == "pipeline":
            base = repo_id or base_repo
        else:
            base = base_repo or nvfp4_gated_base(family)
        return precision_options(
            family,
            base,
            "cuda" if gpu_ordinal is not None else None,
            ordinal = gpu_ordinal,
            target = target,
            model_kind = model_kind,
            offload = offload,
            modular = modular,
        )
    except Exception:  # noqa: BLE001 -- a plan never fails over its precision hints
        return None


def precision_options(
    family: Optional[str],
    base_repo: Optional[str] = None,
    device: Any = None,
    *,
    ordinal: Optional[int] = None,
    target: Any = None,
    model_kind: Optional[str] = "pipeline",
    offload: Optional[bool] = None,
    modular: bool = False,
) -> dict[str, Optional[str]]:
    """Each explicit dense scheme -> why an explicit request for it would be refused, or None when nothing known rules
    it out. Sources: the family deny table (with the NVFP4 gate failures) and a recorded probe failure on this card,
    applied only when ``torchao_probe_governs`` says the load would run the probed torchao kernels (so never without
    a ``target``). Network-free and GPU-free: never spawns the smoke probe or initialises CUDA, and never raises (status
    reads it). The global NVFP4 switch is left to the caller, so an nvfp4 that is only switched off reads None."""
    options: dict[str, Optional[str]] = {scheme: None for scheme in TQ_SCHEMES}
    try:
        if target is not None:
            card = _precision_card_key(
                getattr(target, "device", None), getattr(target, "ordinal", None)
            )
        else:
            card = _precision_card_key(device, ordinal)
    except Exception:  # noqa: BLE001 -- no card, no probe verdicts
        card = None
    for scheme in TQ_SCHEMES:
        try:
            if nvfp4_blocked(scheme):
                # Switched off, the gate lift is unreadable: only a measured failure outlives the switch.
                if (
                    family
                    and family_denies_scheme(family, scheme, base_repo)
                    and _nvfp4_gate_failure(family)
                ):
                    options[scheme] = _denied_precision_reason(family, scheme, base_repo)
            elif family and family_denies_scheme(family, scheme, base_repo):
                options[scheme] = _denied_precision_reason(family, scheme, base_repo)
            elif _probed_unusable(scheme, card) and torchao_probe_governs(
                scheme,
                target,
                model_kind = model_kind,
                offload = offload,
                modular = modular,
                family = family,
            ):
                options[scheme] = (
                    f"{scheme.upper()} failed this GPU's kernel probe: the GEMM this scheme needs did not run here"
                )
        except Exception:  # noqa: BLE001 -- an unanswerable lookup rules nothing out
            options[scheme] = None
    return options


# The reason torchao cannot be used AT ALL, resolved once. None means it imports.
_TORCHAO_UNAVAILABLE: Optional[tuple[Optional[str]]] = None


def torchao_unavailable_reason() -> Optional[str]:
    """An import failure must not read as a GPU lacking kernels; the smoke probe swallows it."""
    global _TORCHAO_UNAVAILABLE
    if _TORCHAO_UNAVAILABLE is not None:
        return _TORCHAO_UNAVAILABLE[0]
    reason: Optional[str] = None
    if is_stubbed("torchao"):
        # the Windows-ROCm stub imports fine and quantises nothing, so the import test below passes
        reason = "this platform ships a torchao stub whose quantize_ is a no-op"
    else:
        try:
            from torchao.quantization import quantize_  # noqa: F401
        except Exception as exc:  # noqa: BLE001 - any import failure means the same thing here
            import logging

            # Full text to server log; client gets paths stripped (it is returned as the 409 detail).
            logging.getLogger(__name__).warning(
                "torchao is unusable: %s: %s", type(exc).__name__, exc
            )
            reason = _strip_paths(f"{type(exc).__name__}: {exc}")
    _TORCHAO_UNAVAILABLE = (reason,)
    return reason


# Requires a directory separator so dotted module names survive.
_ABS_PATH_RE = _re.compile(r"(?:[A-Za-z]:)?[\\/](?:[^\s'\"()<>|]*[\\/])+[^\s'\"()<>|]*")


def _strip_paths(text: str) -> str:
    """``text`` with server filesystem paths replaced by ``<path>``. Refusal reasons reach an
    authenticated caller as a 409 body: the reason a load was refused is the caller's business,
    where this machine keeps its site-packages is not."""
    return _ABS_PATH_RE.sub("<path>", text)


# Cache of (scheme, device) -> bool so the quantise+matmul smoke test runs once.
_SMOKE_CACHE: dict[tuple[str, str], bool] = {}


def _smoke_cache_device_key(device: str, ordinal: Optional[int] = None) -> str:
    """``device`` qualified with the current CUDA index, or ``ordinal`` when given."""
    if device != "cuda":
        return device
    if ordinal is not None:
        return f"cuda:{ordinal}"
    try:
        import torch
        return f"cuda:{torch.cuda.current_device()}"
    except Exception:  # noqa: BLE001 -- an unreadable index falls back to the un-indexed key
        return device


# Data-center GPU tokens, matched as whole tokens so "A4000" is not "A40".
_DATACENTER_GPU_TOKENS = frozenset(
    {
        "B200",
        "B100",
        "B300",
        "GB200",
        "GB300",
        "GB10",
        "H200",
        "H100",
        "H800",
        "H20",
        "GH200",  # Grace-Hopper superchip
        "A100",
        "A800",
        "A30",
        "A40",
        "A16",
        "A10",
        "A2",
        "L40",
        "L40S",
        "L4",
        "L20",
        "L2",
        "V100",
        "P100",
        "P40",
        "T4",  # legacy data center
    }
)


# professional parts the backend treats as datacenter-class, matched as phrases since the marker spans tokens
_PROFESSIONAL_GPU_MARKERS = ("RTX PRO 6000", "RTX 6000 ADA")


def _is_consumer_gpu(device: Any = None) -> bool:
    """Heuristic on the device name; defaults to consumer, which costs nothing on data-center parts."""
    try:
        import re

        import torch
        name = torch.cuda.get_device_name(device).upper()
    except Exception:  # noqa: BLE001 - no torch / no device -> assume consumer
        return True
    if "GEFORCE" in name or "TITAN" in name:
        return True
    if any(marker in name for marker in _PROFESSIONAL_GPU_MARKERS):
        return False
    tokens = set(re.split(r"[^A-Z0-9]+", name))
    return not (tokens & _DATACENTER_GPU_TOKENS)


def normalize_transformer_quant(value: Optional[str]) -> Optional[str]:
    """Lower/strip a requested transformer quant; None / "" / "none" / "off" -> None. Raises
    ValueError for an unsupported value so a bad request is rejected cheaply."""
    if value is None:
        return None
    normalized = str(value).strip().lower().replace("-", "_")
    if not normalized or normalized in ("none", "off"):
        return None
    if normalized not in TQ_MODES:
        raise ValueError(
            f"Unsupported transformer_quant '{value}'. Use one of: {', '.join(TQ_MODES)}."
        )
    if nvfp4_blocked(normalized):
        raise ValueError(nvfp4_disabled_message("transformer_quant"))
    return normalized


# GGUF substitutes dense base weights; pipeline rewrites in place; single-file keeps stored precision.
DENSE_QUANT_KINDS: tuple[str, ...] = ("gguf", "pipeline")


def dense_quant_supported_kind(model_kind: Optional[str]) -> bool:
    """Whether ``model_kind`` can reach the dense transformer-quant path at all."""
    return (model_kind or "").strip().lower() in DENSE_QUANT_KINDS


def dense_quant_unsupported_kind_reason(model_kind: Optional[str]) -> str:
    return (
        f"the dense transformer-quant path applies to GGUF and pipeline picks, and this is a "
        f"'{model_kind}' load, which runs the precision its checkpoint carries"
    )


# Both Ideogram branches must use the same precision.
DENOISER_ATTRS: tuple[str, ...] = ("transformer", "unconditional_transformer")

# Some dense DiTs retain norms or embedders in fp32. Other parameter dtypes are not dense sources.
_DENSE_PARAM_DTYPE_NAMES = ("bfloat16", "float32")


class DenoiserView:
    """Expose ``pipe.<attr>`` as ``pipe.transformer`` for the quantisation helpers."""

    def __init__(self, pipe: Any, attr: str) -> None:
        object.__setattr__(self, "_pipe", pipe)
        object.__setattr__(self, "_attr", attr)

    @property
    def transformer(self) -> Any:
        return getattr(
            object.__getattribute__(self, "_pipe"), object.__getattribute__(self, "_attr")
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_pipe"), name)


def denoiser_modules(pipe: Any) -> tuple[tuple[str, Any], ...]:
    """The ``(attribute, module)`` denoisers present on ``pipe``, in conversion order."""
    found = []
    for attr in DENOISER_ATTRS:
        module = getattr(pipe, attr, None)
        if module is not None:
            found.append((attr, module))
    return tuple(found)


# Records a quantised source that a loader widened to a dense dtype.
SOURCE_PRECISION_ATTR = "_unsloth_source_precision"


def mark_source_precision(module: Any, precision: str) -> Any:
    """Record the precision from which a loader dequantised ``module``."""
    try:
        setattr(module, SOURCE_PRECISION_ATTR, precision)
    except Exception:  # noqa: BLE001 -- a marker must never fail the load it describes
        pass
    return module


# safetensors header dtype strings (read before anything is instantiated).
_NARROW_STORED_DTYPES: dict[str, str] = {
    "F8_E4M3": "fp8",
    "F8_E5M2": "fp8",
    "F8_E8M0": "fp8",
    "I8": "int8",
    "U8": "uint8",
    "I4": "int4",
    "U4": "uint4",
    "F4": "fp4",
}


def _cached_snapshot_dir(repo_id: str) -> Any:
    """``repo_id``'s already-cached snapshot, Studio's live cache first (the loaders pass it as ``cache_dir``)."""
    from pathlib import Path

    from huggingface_hub import snapshot_download

    try:
        from utils.hf_cache_settings import active_hf_hub_cache
        roots = (active_hf_hub_cache(), None)
    except Exception:  # noqa: BLE001 -- the smoke-probe child has no Studio settings
        roots = (None,)
    for cache_dir in roots:
        try:
            return Path(snapshot_download(repo_id, cache_dir = cache_dir, local_files_only = True))
        except Exception:  # noqa: BLE001 -- not cached there
            continue
    return None


def stored_denoiser_precision(local_dir: Optional[str]) -> Optional[str]:
    """Reads shard headers under a local snapshot only, since from_pretrained widens fp8 to bf16 on load."""
    if not local_dir:
        return None
    try:
        from pathlib import Path

        import safetensors

        root = Path(local_dir).expanduser()
        if not root.is_dir():
            root = _cached_snapshot_dir(str(local_dir))
            if root is None:
                return None
        for attr in DENOISER_ATTRS:
            sub = root / attr
            if not sub.is_dir():
                continue
            # EVERY shard: shards are cut by size, so a later one may hold the fp8 linears.
            for shard in sorted(sub.glob("*.safetensors")):
                with safetensors.safe_open(str(shard), "pt") as handle:
                    for key in handle.keys():
                        dtype = str(handle.get_slice(key).get_dtype()).upper()
                        narrow = _NARROW_STORED_DTYPES.get(dtype)
                        if narrow is not None:
                            return narrow
    except Exception:  # noqa: BLE001 -- an unreadable header is not evidence of anything
        return None
    return None


def _module_quantised_marker(module: Any, *, allow_float16: bool = False) -> Optional[str]:
    """Explain why ``module`` is not a dense bf16 source, or return None. ``allow_float16``: an fp16 pipeline on an
    fp16-only card (``fp16_card_int8_host``), whose dense weights were cast to float16 on load."""
    if getattr(module, "_unsloth_runtime_quant", None):
        return "it is already quantised by this loader"
    source = getattr(module, SOURCE_PRECISION_ATTR, None)
    if source:
        return (
            f"its published weights are {source} and were widened to bf16 on load, so quantising "
            "them again would compound that loss"
        )
    for flag, what in (("is_loaded_in_4bit", "4-bit"), ("is_loaded_in_8bit", "8-bit")):
        if getattr(module, flag, False):
            return f"it was loaded {what} (bitsandbytes)"
    config = getattr(module, "config", None)
    if getattr(config, "quantization_config", None) is not None:
        return "its checkpoint declares a quantization_config"
    try:
        for param in module.parameters(recurse = True):
            name = str(getattr(param, "dtype", "")).rsplit(".", 1)[-1]
            if name not in _DENSE_PARAM_DTYPE_NAMES and not (allow_float16 and name == "float16"):
                return f"its weights are stored as {name}, not dense bfloat16"
    except Exception:  # noqa: BLE001 -- an unwalkable module is not evidence of anything
        return None
    return None


def dense_quant_blocker(pipe: Any, *, allow_float16: bool = False) -> Optional[str]:
    """Explain why a pipeline cannot be quantised in place, or return None."""
    denoisers = denoiser_modules(pipe)
    if not denoisers:
        return (
            "this pipeline has no transformer to quantise (its denoiser is a UNet, which the "
            "dense torchao schemes do not cover)"
        )
    for attr, module in denoisers:
        marker = _module_quantised_marker(module, allow_float16 = allow_float16)
        if marker is not None:
            where = "its transformer" if attr == "transformer" else f"its {attr}"
            return f"{where} is not a dense bf16 source: {marker}"
    return None


def transformer_is_quantised(module: Any) -> bool:
    """Whether any Linear weight has been replaced by a torchao tensor subclass, or any Linear by a
    torchao-free weight-only twin (``diffusion_native_quant``)."""
    try:
        import torch
        for sub in module.modules():
            if is_native_linear(sub):
                return True
            if not isinstance(sub, torch.nn.Linear):
                continue
            weight = getattr(sub, "weight", None)
            data = getattr(weight, "data", None)
            if data is not None and type(data) is not torch.Tensor:
                return True
            if weight is not None and type(weight) not in (torch.nn.Parameter, torch.Tensor):
                return True
    except Exception:  # noqa: BLE001 -- a probe must never replace the failure it is describing
        return False
    return False


def dense_transformer_supported(target: Any) -> bool:
    """Cheap pre-check: CUDA with bf16, the only config torchao dynamic schemes accelerate."""
    if getattr(target, "device", None) != "cuda":
        return False
    # The Windows-ROCm torchao stub's quantize_ is a no-op: the probe would pass falsely.
    if is_stubbed("torchao"):
        return False
    # ROCm reports gfx versions via CUDA capability APIs; keep ROCm on GGUF.
    if torch_is_rocm():
        return False
    try:
        import torch
        return getattr(target, "dtype", None) is torch.bfloat16
    except Exception:
        return False


def dense_transformer_unsupported_reason(target: Any) -> str:
    """Why ``dense_transformer_supported`` rejected the target."""
    if getattr(target, "device", None) == "cuda" and torch_is_rocm():
        return (
            "the dense torchao quant schemes are NVIDIA tensor-core paths (int8 sm_80+, fp8 "
            "sm_89+, fp4/mx sm_100+) and this is a ROCm/AMD GPU, so the checkpoint runs at the "
            "precision it ships with"
        )
    if is_stubbed("torchao"):
        return "this platform ships a torchao stub whose quantize_ is a no-op"
    return "this device cannot run a dense torchao quant (it needs a CUDA GPU in bf16)"


# ``auto`` never lands here: weight-only measured no speed win on gfx1151, only memory.
NATIVE_QUANT_SCHEMES = (TQ_INT8, TQ_FP8)


def _mps_bf16(target: Any) -> bool:
    if getattr(target, "device", None) != "mps":
        return False
    try:
        import torch
        return getattr(target, "dtype", None) is torch.bfloat16
    except Exception:
        return False


def native_quant_host(target: Any) -> bool:
    """Whether ``target`` is a bf16 GPU whose torchao path is closed for a platform reason: a ROCm torch
    (the NVIDIA-shaped capability ladder misclassifies it, and gfx1151 refuses fp8 ``_scaled_mm``), the
    Windows-ROCm torchao stub, or Apple Silicon MPS (no ``_int_mm`` and no fp8; int8 weight-only runs on the
    Metal ``_weight_int8pack_mm`` kernel). False on every NVIDIA, XPU and CPU host, which keep the torchao path."""
    if _mps_bf16(target):
        return True
    if getattr(target, "device", None) != "cuda":
        return False
    if not (torch_is_rocm() or is_stubbed("torchao")):
        return False
    try:
        import torch
        return getattr(target, "dtype", None) is torch.bfloat16
    except Exception:
        return False


NATIVE_OFFLOAD_SCHEMES = (TQ_INT8,)


def native_offload_host(target: Any) -> bool:
    if getattr(target, "device", None) != "cuda":
        return False
    if torch_is_rocm() or is_stubbed("torchao"):
        return False
    try:
        import torch
        return getattr(target, "dtype", None) is torch.bfloat16
    except Exception:
        return False


def native_quant_scheme(
    target: Any,
    requested: Optional[str],
    family: Optional[str] = None,
    *,
    offload: bool = False,
) -> Optional[str]:
    """Not ``select_transformer_quant_scheme``: that also feeds hosted prequant planners (torchao checkpoints)."""
    scheme = normalize_transformer_quant(requested)
    if scheme not in NATIVE_QUANT_SCHEMES:
        return None
    if not native_quant_host(target) and not (
        offload and scheme in NATIVE_OFFLOAD_SCHEMES and native_offload_host(target)
    ):
        return None
    # MPS cannot cast to fp8 before torch 2.15; checkpoint fp8 codes take ``comfy_fp8_storage`` instead.
    if _mps_bf16(target) and scheme != TQ_INT8:
        return None
    if _family_denied(family, scheme):
        return None
    return scheme


FP16_CARD_INT8_ENV = "UNSLOTH_DIFFUSION_FP16_CARD_INT8"
# sm70 has no int8 tensor cores; Ampere+ runs bf16 through torchao.
_FP16_CARD_INT8_CAPS = ((7, 5), (8, 0))


def fp16_card_int8_enabled() -> bool:
    raw = (_os.environ.get(FP16_CARD_INT8_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def fp16_card_int8_host(target: Any) -> bool:
    """A Turing NVIDIA card running the pipeline in fp16 or fp32 (no bf16): torchao refuses it, but the torchao-free
    int8 linear runs there (``torch._int_mm`` is cuBLASLt int8 with no capability gate). False on every bf16 GPU."""
    if getattr(target, "device", None) != "cuda" or not fp16_card_int8_enabled():
        return False
    if torch_is_rocm() or is_stubbed("torchao"):
        return False
    try:
        import torch
        if getattr(target, "dtype", None) not in (torch.float16, torch.float32):
            return False
    except Exception:
        return False
    cap = _capability(getattr(target, "ordinal", None))
    return cap is not None and _FP16_CARD_INT8_CAPS[0] <= cap < _FP16_CARD_INT8_CAPS[1]


def fp16_card_int8_scheme(
    target: Any,
    requested: Optional[str],
    family: Optional[str] = None,
) -> Optional[str]:
    """``int8`` for an explicit int8 request on an ``fp16_card_int8_host``, else None (AUTO is unchanged)."""
    if normalize_transformer_quant(requested) != TQ_INT8 or not fp16_card_int8_host(target):
        return None
    if _family_denied(family, TQ_INT8):
        return None
    return TQ_INT8


FP16_CARD_FP8_ENV = "UNSLOTH_DIFFUSION_FP16_CARD_FP8"


def fp16_card_fp8_enabled() -> bool:
    raw = (_os.environ.get(FP16_CARD_FP8_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def fp16_card_fp8_scheme(
    target: Any,
    requested: Optional[str],
    family: Optional[str] = None,
) -> Optional[str]:
    """``fp8`` for an explicit fp8 request on an ``fp16_card_int8_host``, else None. Weight-only (no fp8 matmul
    below sm_89); ``UNSLOTH_DIFFUSION_FP16_CARD_FP8=0`` restores the refusal."""
    if normalize_transformer_quant(requested) != TQ_FP8 or not fp16_card_fp8_enabled():
        return None
    if not fp16_card_int8_host(target) or _family_denied(family, TQ_FP8):
        return None
    try:
        import torch
        if not hasattr(torch, "float8_e4m3fn"):
            return None
    except Exception:  # noqa: BLE001
        return None
    return TQ_FP8


_FAMILY_TURING_AUTO_INT8: dict[str, str] = _profile_table("turing_auto_int8", quant = True)
_FAMILY_TURING_AUTO_INT8_VARIANTS: dict[str, tuple[tuple[str, str], ...]] = _profile_table(
    "turing_auto_int8_variants", quant = True
)


_FAMILY_TURING_INT8_AUTO_EAGER: dict[str, tuple[tuple[str, str], ...]] = _profile_table(
    "turing_int8_auto_eager", quant = True
)


def _variant_reason(variants: tuple[tuple[str, str], ...], base: Optional[str]) -> Optional[str]:
    tail = str(base or "").replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].strip().lower()
    if not tail:
        return None
    for variant, reason in variants:
        if variant.rsplit("/", 1)[-1].strip().lower() == tail:
            return reason
    return None


# The variants match by name alone; these need the released repo or Studio's mirror, as a fine-tune can keep the name.
_TURING_AUTO_INT8_RELEASE_ONLY = frozenset({"qwen/qwen-image-2.1"})


def _only_named_like_a_release(base: Optional[str]) -> bool:
    from .diffusion_families import canonical_base

    path = str(base or "").replace("\\", "/").strip().rstrip("/").lower()
    names = {repo.rsplit("/", 1)[-1] for repo in _TURING_AUTO_INT8_RELEASE_ONLY}
    return (
        path.rsplit("/", 1)[-1] in names
        and canonical_base(path).lower() not in _TURING_AUTO_INT8_RELEASE_ONLY
    )


def turing_auto_int8_reason(
    target: Any,
    family: Optional[str],
    base: Optional[str] = None,
) -> Optional[str]:
    key = str(family or "").strip().lower()
    reason = _FAMILY_TURING_AUTO_INT8.get(key) or _variant_reason(
        _FAMILY_TURING_AUTO_INT8_VARIANTS.get(key, ()), base
    )
    if reason is None or fp16_card_int8_scheme(target, TQ_INT8, family) != TQ_INT8:
        return None
    if _only_named_like_a_release(base):
        return None
    return reason


def turing_int8_auto_eager_reason(
    target: Any, family: Optional[str], base: Optional[str], engaged: Optional[str]
) -> Optional[str]:
    """Why an int8 load whose speed is unset runs at `eager` on a Turing card, else None (it stays at `off`)."""
    if engaged != TQ_INT8 or fp16_card_int8_scheme(target, TQ_INT8, family) != TQ_INT8:
        return None
    key = str(family or "").strip().lower()
    return _variant_reason(_FAMILY_TURING_INT8_AUTO_EAGER.get(key, ()), base)


def fp16_card_native_host(target: Any, requested: Optional[str]) -> bool:
    scheme = normalize_transformer_quant(requested)
    if scheme == TQ_FP8 and not fp16_card_fp8_enabled():
        return False
    return scheme in (TQ_INT8, TQ_FP8) and fp16_card_int8_host(target)


def fp16_card_native_scheme(
    target: Any,
    requested: Optional[str],
    family: Optional[str] = None,
) -> Optional[str]:
    return fp16_card_int8_scheme(target, requested, family) or fp16_card_fp8_scheme(
        target, requested, family
    )


def fp16_card_int8_act(target: Any) -> bool:
    """W8A8 for the explicit-int8 Turing build; ``int8_storage_host`` (also true there) answers only for checkpoint
    int8 storage, which stays weight-only."""
    return fp16_card_int8_host(target) and not int8_act_disabled()


# Checkpoint int8 codes on a GPU with no Studio int8 runtime (pre-Ampere fp16, XPU) stay int8, widened per layer.
# Unset: offloaded plans only (resident, the expanded DiT is faster); 1: resident too; 0: always expand.
# A float32 CPU target stores them unless 0: the expanded copy is 4 bytes a weight, the per-layer widen inside step noise.
INT8_STORAGE_ENV = "UNSLOTH_DIFFUSION_INT8_STORAGE"


def _int8_storage_setting() -> str:
    return (_os.environ.get(INT8_STORAGE_ENV) or "").strip().lower()


def int8_storage_host(target: Any) -> bool:
    """Whether ``target`` keeps checkpoint int8 codes as weight-only storage (no int8 GEMM)."""
    if _int8_storage_setting() in ("0", "off", "false", "no"):
        return False
    device = getattr(target, "device", None)
    try:
        import torch

        dtype = getattr(target, "dtype", None)
        if device == "cpu":
            return dtype is torch.float32
        if device == "xpu":
            return dtype in (torch.bfloat16, torch.float16)
        if device != "cuda" or torch_is_rocm() or is_stubbed("torchao"):
            return False
        return dtype is torch.float16
    except Exception:
        return False


def int8_storage_scheme(
    target: Any,
    family: Optional[str] = None,
    *,
    offload: bool = False,
) -> Optional[str]:
    cpu = getattr(target, "device", None) == "cpu"
    if not (offload or cpu or _int8_storage_setting() in ("1", "on", "true", "yes")):
        return None
    if not int8_storage_host(target) or _family_denied(family, TQ_INT8):
        return None
    return TQ_INT8


def native_int8_act(target: Any) -> bool:
    # MPS has no ``_int_mm``: W8A8 would only add the activation quant.
    if _mps_bf16(target):
        return False
    # storage only (int8_storage_scheme): never an int8 GEMM, unless the host also runs a native W8A8 path
    if int8_storage_host(target) and not (native_quant_host(target) or native_offload_host(target)):
        return False
    if native_quant_host(target):
        return int8_act_requested()
    return not int8_act_disabled()


def _rocm_cuda(target: Any) -> bool:
    return getattr(target, "device", None) == "cuda" and torch_is_rocm()


_FAMILY_RDNA_AUTO_W8A8: dict[str, str] = _profile_table("rdna_auto_w8a8", quant = True)
# AUTO W8A8 rows for measured archs only (gfx1151; FLUX.3 Klein also gfx1200 and small gfx1201 cards): others keep bf16
# (Qwen rows are arch-free).
# These read the hosted int8 ConvRot file, never a quantise at load.
RDNA_AUTO_W8A8_MEASURED_ARCH_ONLY = frozenset(
    {"flux.3-klein", "moss-image", "moss-image-base", "z-image"}
)
# =0 keeps that family's AUTO on bf16.
RDNA_AUTO_W8A8_ROW_SWITCHES = {"z-image": "UNSLOTH_DIFFUSION_RDNA_AUTO_ZIMAGE_W8A8"}
# No hosted int8 file: the load-time build loses the cold start unless the resident build cache serves it back.
RDNA_AUTO_W8A8_CACHED_BUILD = frozenset({"krea-2"})
RDNA_AUTO_CACHED_BUILD_ENV = "UNSLOTH_DIFFUSION_RDNA_AUTO_CACHED_BUILD"


def _rdna_auto_cached_build_ok() -> bool:
    """Whether AUTO may take a cached-build W8A8 row: its switch is on and the resident build cache can serve it."""
    if (_os.environ.get(RDNA_AUTO_CACHED_BUILD_ENV) or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    ):
        return False
    try:
        from . import diffusion_prequant_cache
        from .diffusion_native_cache import resident_cache_enabled
        return bool(resident_cache_enabled() and diffusion_prequant_cache.enabled())
    except Exception:  # noqa: BLE001 - an unreadable cache state keeps bf16
        return False


def _rdna_auto_row_switched_off(name: str) -> bool:
    env = RDNA_AUTO_W8A8_ROW_SWITCHES.get(name)
    return bool(env) and (_os.environ.get(env) or "").strip().lower() in ("0", "off", "false", "no")


def _rdna_compile_tier_proven(target: Any) -> bool:
    """Whether the compiled RDNA int8 tier may be chosen on this host. Linux: yes (measured there; the regional compile
    probe still runs when the tier engages). Elsewhere (Windows ROCm) only once that probe has passed on this card,
    so a failed or unanswerable probe keeps the eager weight-only path. Kill switch UNSLOTH_DIFFUSION_ROCM_COMPILE=0."""
    if _sys.platform.startswith("linux"):
        return True
    try:
        from .diffusion_rocm_compile import rocm_block_compile_works
        return bool(rocm_block_compile_works(getattr(target, "ordinal", None)))
    except Exception:  # noqa: BLE001 - an unanswerable probe keeps the eager path
        return False


def rdna_auto_w8a8_row(target: Any, family: Optional[str]) -> Optional[str]:
    """``rdna_auto_w8a8_reason`` before its compile probe."""
    name = str(family or "").strip().lower()
    reason = _FAMILY_RDNA_AUTO_W8A8.get(name)
    if reason is None or not _rocm_cuda(target) or not native_quant_host(target):
        return None
    if _rdna_auto_row_switched_off(name):
        return None
    if name in RDNA_AUTO_W8A8_CACHED_BUILD and not _rdna_auto_cached_build_ok():
        return None
    if (
        name in RDNA_AUTO_W8A8_MEASURED_ARCH_ONLY or name in RDNA_AUTO_W8A8_CACHED_BUILD
    ) and not _rdna_explicit_w8a8_arch_measured(target, name, picked = False):
        return None
    if int8_act_disabled() or not rocm_rdna_w8a8_ready(getattr(target, "ordinal", None)):
        return None
    if native_quant_scheme(target, TQ_INT8, family = family) != TQ_INT8:
        return None
    return reason


def rdna_auto_w8a8_reason(target: Any, family: Optional[str]) -> Optional[str]:
    """Measured reason AUTO picks W8A8 for ``family`` on ROCm RDNA, else None. Kill switch UNSLOTH_NATIVE_INT8_ACT=0."""
    reason = rdna_auto_w8a8_row(target, family)
    return reason if reason is not None and _rdna_compile_tier_proven(target) else None


_FAMILY_RDNA_EXPLICIT_W8A8: dict[str, str] = _profile_table("rdna_explicit_w8a8", quant = True)

# Only archs with measured W8A8 rows (kernels accept all gfx11/12); others stay weight-only. Widen per measurement.
RDNA_EXPLICIT_W8A8_ARCHS = frozenset({"gfx1151"})
# Built at load, no hosted file: families measured on more archs. AUTO takes them through ``ROCM_DISCRETE_ARCH_FAMILIES``.
RDNA_EXPLICIT_W8A8_FAMILY_ARCHS = {"krea-2": frozenset({"gfx1201"})}
# Explicit W8A8 rows measured on the compiled tier only; the eager tier (no compile) keeps them weight-only.
RDNA_EXPLICIT_W8A8_COMPILED_ONLY = frozenset({"krea-2", "z-image"})
# W8A8 built from host-resident dense shards (Krea-2 always, Z-Image without its hosted ConvRot file): the fp32
# rotation ran 137 s on the host for Krea-2's 258 Linears (gfx1151 Windows); built on the card one Linear at a time it
# takes 18-25 s.
RDNA_W8A8_QUANT_ON_CARD = frozenset({"krea-2", "z-image"})


def rdna_w8a8_host_quant_device(target: Any, family: Optional[str], act_int8: Any) -> Any:
    """The card a host-resident W8A8 build of ``family`` quantises on, else None (built where it lies).
    Kill switch UNSLOTH_NATIVE_QUANT_ON_DEVICE=0."""
    if not act_int8 or str(family or "").strip().lower() not in RDNA_W8A8_QUANT_ON_CARD:
        return None
    if not _rocm_cuda(target) or not _rdna_explicit_w8a8_arch_measured(target, family):
        return None
    try:
        import torch

        from .diffusion_native_quant import native_quant_on_device_enabled

        if not torch.cuda.is_available() or not native_quant_on_device_enabled():
            return None
        return torch.device(getattr(target, "torch_device", None) or "cuda")
    except Exception:  # noqa: BLE001 - the host build is slower, never wrong
        return None


CUDA_W8A8_HOST_QUANT_ON_CARD_ENV = "UNSLOTH_CUDA_W8A8_HOST_QUANT_ON_CARD"


def cuda_w8a8_host_quant_device(target: Any, scheme: Optional[str], act_int8: Any) -> Any:
    """CUDA device for NVIDIA BF16 W8A8 host quant, else None. Opt-in: on-card rounding moves pixels."""
    if not act_int8 or normalize_transformer_quant(scheme) != TQ_INT8:
        return None
    if not native_offload_host(target):
        return None
    raw = (_os.environ.get(CUDA_W8A8_HOST_QUANT_ON_CARD_ENV) or "").strip().lower()
    if raw not in ("1", "true", "yes", "on"):
        return None
    try:
        import torch

        from .diffusion_native_quant import native_quant_on_device_enabled

        if not torch.cuda.is_available() or not native_quant_on_device_enabled():
            return None
        return torch.device(getattr(target, "torch_device", None) or "cuda")
    except Exception:  # noqa: BLE001 - the host build is slower, never wrong
        return None


# Measured on-card builds only (Qwen-Image-2.1-Turbo on a T4: the host build was ~40 s of a cold load).
FP16_CARD_W8A8_QUANT_ON_CARD = frozenset({"qwen-image-2.1"})
# "0" keeps the on-card build to FP16_CARD_W8A8_QUANT_ON_CARD instead of every Turing Auto int8 family.
FP16_CARD_W8A8_ON_CARD_AUTO_FAMILIES_ENV = "UNSLOTH_FP16_CARD_W8A8_ON_CARD_AUTO_FAMILIES"


def _fp16_card_on_card_family(family: Optional[str]) -> bool:
    key = str(family or "").strip().lower()
    if key in FP16_CARD_W8A8_QUANT_ON_CARD:
        return True
    raw = (_os.environ.get(FP16_CARD_W8A8_ON_CARD_AUTO_FAMILIES_ENV) or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    return bool(key) and (
        key in _FAMILY_TURING_AUTO_INT8 or key in _FAMILY_TURING_AUTO_INT8_VARIANTS
    )


def fp16_card_w8a8_host_quant_device(
    target: Any, family: Optional[str], scheme: Optional[str]
) -> Any:
    """Device for a host-resident fp16-card W8A8 build, else None. Not gated on native_int8_act (False on Turing)."""
    if normalize_transformer_quant(scheme) != TQ_INT8:
        return None
    if not _fp16_card_on_card_family(family):
        return None
    if fp16_card_int8_scheme(target, TQ_INT8, family) != TQ_INT8 or not fp16_card_int8_act(target):
        return None
    try:
        import torch

        from .diffusion_native_quant import native_quant_on_device_enabled

        if not torch.cuda.is_available() or not native_quant_on_device_enabled():
            return None
        return torch.device(getattr(target, "torch_device", None) or "cuda")
    except Exception:  # noqa: BLE001 - the host build is slower, never wrong
        return None


def _rdna_explicit_w8a8_arch_measured(
    target: Any,
    family: Optional[str] = None,
    *,
    picked: bool = True,
) -> bool:
    """Whether ``target``'s own card (its ordinal, not the current device) is a measured arch. ``family`` adds the
    archs measured with its hosted file, while that route is on. ``picked`` False: for an AUTO row, without the cards
    measured only for an int8 the user or the discrete-card rule picked. Never raises."""
    try:
        import torch

        from .diffusion_rocm_hosted_int8 import (
            rocm_hosted_int8_card_measured,
            rocm_image_hosted_int8_enabled,
        )
        from .rocm_bf16 import _device_gfx_arch

        ordinal = getattr(target, "ordinal", None)
        arch = _device_gfx_arch(torch, ordinal)
        if arch in RDNA_EXPLICIT_W8A8_ARCHS:
            return True
        name = str(family or "").strip().lower()
        if picked and arch in RDNA_EXPLICIT_W8A8_FAMILY_ARCHS.get(name, frozenset()):
            return True
        return bool(
            name
            and rocm_image_hosted_int8_enabled()
            and rocm_hosted_int8_card_measured(torch, arch, ordinal, name, picked = picked)
        )
    except Exception:  # noqa: BLE001 - an unreadable arch keeps the weight-only build
        return False


# Cards where int8 compiles at load, not in its first image. Widen per measurement.
RDNA_COMPILE_AFTER_LOAD_ARCHS = frozenset({"gfx1151"})


def rdna_compiles_after_load(target: Any, engaged: Optional[str]) -> bool:
    if engaged != TQ_INT8 or not _rocm_cuda(target):
        return False
    try:
        import torch

        from .rocm_bf16 import _device_gfx_arch

        arch = _device_gfx_arch(torch, getattr(target, "ordinal", None))
        return arch in RDNA_COMPILE_AFTER_LOAD_ARCHS
    except Exception:  # noqa: BLE001 - the first image compiles, as before
        return False


def rdna_explicit_w8a8_reason(
    target: Any,
    family: Optional[str],
    *,
    picked: bool = True,
) -> Optional[str]:
    """Measured reason an explicit int8 request runs W8A8 for ``family`` on ROCm RDNA, else None (weight-only).
    Only on the measured archs (``RDNA_EXPLICIT_W8A8_ARCHS``, plus the family's own cards in
    ``rocm_hosted_int8_card_measured``). ``picked`` False: int8 is AUTO's own choice, so a card measured only for
    the hosted file a user's pick reads keeps the weight-only build."""
    name = str(family or "").strip().lower()
    reason = _FAMILY_RDNA_EXPLICIT_W8A8.get(name)
    if reason is None or rdna_explicit_int8_reason(target, family) is None:
        return None
    picked = picked or name in RDNA_EXPLICIT_W8A8_FAMILY_ARCHS
    if not _rdna_explicit_w8a8_arch_measured(target, family, picked = picked):
        return None
    return reason


def rdna_explicit_int8_reason(target: Any, family: Optional[str]) -> Optional[str]:
    """Why an explicit int8 request on this ROCm RDNA card compiles its denoiser from render 1, else None (eager).
    Weight-only int8 stays the scheme unless the family's AUTO table measured W8A8 faster (``rdna_auto_w8a8_reason``,
    or ``rdna_explicit_w8a8_reason`` for explicit requests only);
    eager int8 is slower than bf16 on gfx1151 for every measured family. Kill switch UNSLOTH_NATIVE_INT8_ACT=0."""
    if not _rocm_cuda(target) or not native_quant_host(target):
        return None
    if int8_act_disabled() or not rocm_rdna_w8a8_ready(getattr(target, "ordinal", None)):
        return None
    if native_quant_scheme(target, TQ_INT8, family = family) != TQ_INT8:
        return None
    if not _rdna_compile_tier_proven(target):
        return None
    return "an explicit int8 request on RDNA is measured compiled"


RDNA_EAGER_W8A8_REASON = "eager int8 W8A8 on the RDNA Triton kernels measured faster than eager weight-only int8 on gfx1151 Windows"


def _rdna_triton_w8a8_ready(target: Any) -> bool:
    """Whether the RDNA W8A8 Triton kernels (rotate + act quant, int8 GEMM) passed their eager probe on ``target``'s
    card. Pure Triton: no Inductor, no compile probe. Kill switch UNSLOTH_NATIVE_INT8_RDNA_TRITON=0. Never raises."""
    try:
        import torch

        from . import diffusion_native_w8a8_rdna as rdna

        ordinal = getattr(target, "ordinal", None)
        device = torch.device("cuda", int(ordinal)) if isinstance(ordinal, int) else None
        return bool(rdna.prepare(device))
    except Exception:  # noqa: BLE001 - an unanswerable probe keeps the weight-only build
        return False


def rdna_eager_w8a8_reason(target: Any, family: Optional[str]) -> Optional[str]:
    """Why an explicit int8 request that takes no compiled RDNA tier (``rdna_explicit_int8_reason`` None: a failed or
    switched-off compile probe, ``speed_mode`` eager, no Inductor) may read the family's hosted int8 ConvRot DiT
    (``rocm_image_hosted_int8_reason``) and run it W8A8 on the eager RDNA Triton kernels, else None. Never a W8A8
    quantise at load: without the hosted file the load keeps its weight-only build. Only families whose AUTO or
    explicit table measured W8A8, on the measured archs, off Linux (measured on Windows; Linux keeps its tiers). Kill
    switches UNSLOTH_NATIVE_INT8_ACT=0, UNSLOTH_NATIVE_INT8_RDNA_TRITON=0, UNSLOTH_ROCM_IMAGE_HOSTED_INT8=0."""
    if _sys.platform.startswith("linux"):
        return None
    name = str(family or "").strip().lower()
    if name not in _FAMILY_RDNA_EXPLICIT_W8A8 and name not in _FAMILY_RDNA_AUTO_W8A8:
        return None
    if name in RDNA_EXPLICIT_W8A8_COMPILED_ONLY:
        return None
    if not _rocm_cuda(target) or not native_quant_host(target) or int8_act_disabled():
        return None
    if native_quant_scheme(target, TQ_INT8, family = family) != TQ_INT8:
        return None
    if not _rdna_explicit_w8a8_arch_measured(target):
        return None
    # last: the only gate that touches the card (a one-off kernel probe, cached per card)
    if not _rdna_triton_w8a8_ready(target):
        return None
    return RDNA_EAGER_W8A8_REASON


# "0" keeps an explicit int8 video DiT on ROCm weight-only and quantised from the dense shards at load.
ROCM_VIDEO_HOSTED_INT8_ENV = "UNSLOTH_ROCM_VIDEO_HOSTED_INT8"
# "0" restricts ROCm video hosted W8A8 back to RDNA_EXPLICIT_W8A8_ARCHS (gfx1151 only).
ROCM_VIDEO_DISCRETE_W8A8_ENV = "UNSLOTH_ROCM_VIDEO_DISCRETE_W8A8"
# "0" keeps an offloaded AUTO video load on ROCm on the dense shards / weight-only runtime build.
ROCM_VIDEO_OFFLOAD_HOSTED_AUTO_ENV = "UNSLOTH_ROCM_VIDEO_OFFLOAD_HOSTED_AUTO"
# Discrete RDNA4 with 32 GB (R9700). A 16 GB RX 9060 XT made every later LTX-2.5 clip slower with the hosted file.
ROCM_VIDEO_DISCRETE_W8A8_ARCHS = frozenset({"gfx1201"})
ROCM_VIDEO_DISCRETE_W8A8_MIN_VRAM_GIB = 28


def rocm_video_hosted_int8_enabled() -> bool:
    raw = (_os.environ.get(ROCM_VIDEO_HOSTED_INT8_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def rocm_video_discrete_w8a8_enabled() -> bool:
    raw = (_os.environ.get(ROCM_VIDEO_DISCRETE_W8A8_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def rocm_video_offload_hosted_auto_enabled() -> bool:
    raw = (_os.environ.get(ROCM_VIDEO_OFFLOAD_HOSTED_AUTO_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def _rdna_video_w8a8_arch_measured(target: Any) -> bool:
    """Whether ``target``'s own card (by its ordinal) is a measured ROCm RDNA video W8A8 card. Never raises."""
    try:
        import torch

        from .rocm_bf16 import _device_gfx_arch

        ordinal = getattr(target, "ordinal", None)
        arch = _device_gfx_arch(torch, ordinal)
        if arch in RDNA_EXPLICIT_W8A8_ARCHS:
            return True
        if arch not in ROCM_VIDEO_DISCRETE_W8A8_ARCHS or not rocm_video_discrete_w8a8_enabled():
            return False
        total = torch.cuda.get_device_properties(ordinal).total_memory
        return total >= ROCM_VIDEO_DISCRETE_W8A8_MIN_VRAM_GIB * 2**30
    except Exception:  # noqa: BLE001 - an unreadable card keeps the weight-only build
        return False


def rdna_video_w8a8_reason(
    target: Any,
    family: Optional[str],
    requested: Optional[str],
    *,
    offload_auto: bool = False,
) -> Optional[str]:
    """Why a video request reads the hosted int8 file as W8A8 on this ROCm RDNA card (explicit int8, or AUTO when the
    bf16 DiT offloads), else None. Kill switches UNSLOTH_ROCM_VIDEO_HOSTED_INT8=0, UNSLOTH_ROCM_VIDEO_DISCRETE_W8A8=0,
    UNSLOTH_ROCM_VIDEO_OFFLOAD_HOSTED_AUTO=0, UNSLOTH_NATIVE_INT8_ACT=0."""
    norm = normalize_transformer_quant(requested)
    if norm != TQ_INT8 and not (
        offload_auto and norm == TQ_AUTO and rocm_video_offload_hosted_auto_enabled()
    ):
        return None
    if not rocm_video_hosted_int8_enabled() or not _rocm_cuda(target):
        return None
    reason = _FAMILY_RDNA_EXPLICIT_W8A8.get(str(family or "").strip().lower())
    if reason is None or rdna_explicit_int8_reason(target, family) is None:
        return None
    if not _rdna_video_w8a8_arch_measured(target):
        return None
    return reason


def rdna_video_explicit_w8a8_reason(
    target: Any, family: Optional[str], requested: Optional[str]
) -> Optional[str]:
    """Why an EXPLICIT int8 video request runs W8A8 on this ROCm RDNA card (the family's ``rdna_explicit_w8a8``),
    else None. AUTO is never changed. Kill switches UNSLOTH_ROCM_VIDEO_HOSTED_INT8=0, UNSLOTH_NATIVE_INT8_ACT=0."""
    if normalize_transformer_quant(requested) != TQ_INT8 or not rocm_video_hosted_int8_enabled():
        return None
    if not _rocm_cuda(target):
        return None
    return rdna_explicit_w8a8_reason(target, family)


def select_transformer_quant_scheme(
    target: Any,
    requested: Optional[str],
    family: Optional[str] = None,
    *,
    unproven_ok: bool = False,
    base_repo: Optional[str] = None,
    require_prequant: frozenset[str] = frozenset({TQ_NVFP4}),
    has_prequant: Optional[Callable[[str], bool]] = None,
) -> Optional[str]:
    """Auto walks the ladder past failing smoke tests; an explicit scheme is honored or None."""
    requested = normalize_transformer_quant(requested)
    if requested is None or not dense_transformer_supported(target):
        return None
    device = str(getattr(target, "device", "cuda"))
    if requested != TQ_AUTO:
        if _family_denied(family, requested, base_repo):
            return None
        if not _scheme_supported(requested, device, unproven_ok = unproven_ok):
            return None
        return requested
    cap = _target_capability(target)
    if cap is None:
        return None
    for scheme in _auto_scheme_order(family, device, cap, base_repo):
        if not _auto_offers_scheme(scheme, family, base_repo, require_prequant, has_prequant):
            continue
        if _scheme_supported(scheme, device):
            return scheme
    return None


def explicit_scheme_cached_ok(
    target: Any,
    requested: Optional[str],
    family: Optional[str] = None,
) -> bool:
    """``select_transformer_quant_scheme(...) == requested`` for an explicit scheme, read from ``_SMOKE_CACHE`` only:
    never spawns the smoke probe, so a caller that must not touch the GPU (training active) can ask. Unprobed counts
    as supported, like ``unproven_ok``; a probed failure does not."""
    requested = normalize_transformer_quant(requested)
    if requested in (None, TQ_AUTO) or not dense_transformer_supported(target):
        return False
    if nvfp4_blocked(requested) or _family_denied(family, requested, None):
        return False
    card = _smoke_cache_device_key(str(getattr(target, "device", "cuda")))
    return _SMOKE_CACHE.get((requested, card), True)


def dense_quant_host_capable(target: Any) -> bool:
    """Non-allocating: reads only the smoke cache, so an unprobed scheme counts as usable."""
    if not dense_transformer_supported(target):
        return False
    # No inductor means no fast path to advertise (host-level only).
    from .diffusion_speed import compile_eligible

    if not compile_eligible(target, is_gguf = False, family = None, probe = False):
        return False
    # Not redundant: a torchao import failure (ABI skew) rejects every scheme.
    if torchao_unavailable_reason() is not None:
        return False
    ordinal = getattr(target, "ordinal", None)
    cap = _capability(ordinal)
    if cap is None:
        return False
    card = _smoke_cache_device_key(str(getattr(target, "device", "cuda")), ordinal)
    for floor, schemes in _AUTO_LADDER:
        if cap >= floor:
            return any(_SMOKE_CACHE.get((scheme, card), True) for scheme in without_nvfp4(schemes))
    return False


def _auto_offers_scheme(
    scheme: str,
    family: Optional[str],
    base_repo: Optional[str],
    require_prequant: frozenset[str],
    has_prequant: Optional[Callable[[str], bool]],
) -> bool:
    if _family_denied(family, scheme, base_repo):
        return False
    if scheme in (require_prequant or ()):
        if has_prequant is None:
            return False
        try:
            return bool(has_prequant(scheme))
        except Exception:  # noqa: BLE001 -- see the docstring: unanswerable means not offered
            return False
    return True


def auto_scheme_candidates(
    target: Any,
    family: Optional[str] = None,
    *,
    base_repo: Optional[str] = None,
    require_prequant: frozenset[str] = frozenset({TQ_NVFP4}),
    has_prequant: Optional[Callable[[str], bool]] = None,
) -> tuple[str, ...]:
    """Every scheme auto would accept, best first, so a caller can reach one with a hosted checkpoint."""
    if not dense_transformer_supported(target):
        return ()
    device = str(getattr(target, "device", "cuda"))
    cap = _target_capability(target)
    if cap is None:
        return ()
    return tuple(
        scheme
        for scheme in _auto_scheme_order(family, device, cap, base_repo)
        if _auto_offers_scheme(scheme, family, base_repo, require_prequant, has_prequant)
        and _scheme_supported(scheme, device)
    )


def _auto_scheme_order(
    family: Optional[str],
    device: Any,
    cap: tuple[int, int],
    base_repo: Optional[str] = None,
) -> tuple[str, ...]:
    """Schemes ``auto`` would try here, best first, before deny list and smoke probe; empty below every tier."""
    tier: tuple[str, ...] = ()
    for floor, schemes in _AUTO_LADDER:
        if cap >= floor:
            tier = schemes
            break
    if not tier:
        return ()
    key = str(family or "").strip().lower()
    prefer = _FAMILY_AUTO_PREFER.get(str(family or "").strip().lower())
    if prefer is not None and (prefer.gated or prefer.backend) and not nvfp4_diffusion_enabled():
        # Switch off: drop gated/backend rows before their gate record or backend probe (imports flashinfer).
        prefer = None
    head: tuple[str, ...] = ()
    if prefer is not None and cap >= prefer.floor:
        if prefer.consumer_ok or not _is_consumer_gpu(device):
            if not prefer.gated or (
                _nvfp4_gate_passed(family, base_repo)
                and _nvfp4_gate_backend_ok(family, base_repo, device)
            ):
                if prefer.backend is None or _nvfp4_backend_is(device, prefer.backend):
                    head = prefer.schemes
    order: list[str] = []
    skip = _FAMILY_AUTO_SKIP.get(str(family or "").strip().lower(), frozenset())
    # Filtered here so the NVFP4 switch reaches every reader of the order.
    for scheme in without_nvfp4(head + tier):
        if scheme not in order and scheme not in skip:
            order.append(scheme)
    if tuple(cap) == _SM103_CAP and key in _SM103_FP8_FIRST_FAMILIES:
        order = _sm103_order(order, key)
    return tuple(order)


def auto_scheme_candidates_cached(target: Any, family: Optional[str] = None) -> tuple[str, ...]:
    """Answers from _SMOKE_CACHE alone, with no probe, since probing can spawn a child or allocate VRAM."""
    if not dense_transformer_supported(target):
        return ()
    ordinal = getattr(target, "ordinal", None)
    cap = _capability(ordinal)
    if cap is None:
        return ()
    device = str(getattr(target, "device", "cuda"))
    card = _smoke_cache_device_key(device, ordinal)
    return tuple(
        scheme
        for scheme in _auto_scheme_order(family, device, cap)
        if _auto_offers_scheme(scheme, family, None, frozenset({TQ_NVFP4}), None)
        and _SMOKE_CACHE.get((scheme, card), True)
    )


def _target_capability(target: Any) -> Optional[tuple[int, int]]:
    """The capability of ``target``'s card (its ordinal), else the current device's, as the cached readers use."""
    ordinal = getattr(target, "ordinal", None)
    return _capability() if ordinal is None else _capability(ordinal)


def _capability(ordinal: Optional[int] = None) -> Optional[tuple[int, int]]:
    try:
        import torch
        major, minor = torch.cuda.get_device_capability(ordinal)
        return (int(major), int(minor))
    except Exception:
        return None


def _scheme_supported(
    scheme: str,
    device: str,
    *,
    unproven_ok: bool = False,
) -> bool:
    """CUDA + (for fp8) the fp8 dtype + a cached quantise+matmul smoke test for ``scheme``."""
    if nvfp4_blocked(scheme):
        return False
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        if scheme == TQ_FP8 and not hasattr(torch, "float8_e4m3fn"):
            return False
    except Exception:
        return False
    # Resolve in a throwaway child: the first CUDA allocation costs ~700 MiB never returned.
    # Key is card-qualified; a spawn starts on ordinal 0, so pass the card explicitly.
    card = _smoke_cache_device_key(device)
    if (scheme, card) not in _SMOKE_CACHE:
        with _CHILD_PROBE_LOCK:
            # Re-checked under the lock: concurrent plans must not each spawn a child.
            if (scheme, card) not in _SMOKE_CACHE:
                table = _persisted_probe_table(card)
                # The load's early kick already ran this child (None: it gave no table, so probe in-process).
                early_ran = card in _PREWARMED_TABLES
                prewarmed = _PREWARMED_TABLES.pop(card, None)
                if table is None or scheme not in table:
                    table = prewarmed if early_ran else _child_probe_table(card)
                if table is not None:
                    for name, child_verdict in table.items():
                        # None is the child's out-of-memory: not a verdict, so not cached.
                        if child_verdict is not None:
                            _SMOKE_CACHE[(name, card)] = child_verdict
                    if scheme in table:
                        if table[scheme] is None:
                            return unproven_ok
                        # The child ran the same probe. Missing entries still fall through below.
                        return table[scheme]
    return _smoke_probe(scheme, device, unproven_ok = unproven_ok)


# Bounded so a wedged child cannot hang the route; a timeout is no verdict (fall back in-process).
_CHILD_PROBE_TIMEOUT = 180.0

# Latched once spawn is shown not to work here, so the fallback is paid once.
_CHILD_PROBE_UNAVAILABLE = False

# Consecutive spawn OSErrors (transient, retried); reset by the first spawn that works.
_CHILD_PROBE_SPAWN_ERROR_LIMIT = 3
_CHILD_PROBE_SPAWN_ERRORS = 0

_CHILD_PROBE_LOCK = _threading.Lock()


def _child_probe_table(device: str) -> Optional[dict[str, Optional[bool]]]:
    """One child probes every scheme so its CUDA context dies with it; None if no child ran."""
    global _CHILD_PROBE_UNAVAILABLE, _CHILD_PROBE_SPAWN_ERRORS
    if _CHILD_PROBE_UNAVAILABLE:
        return None
    import time

    proc = None
    queue = None
    try:
        import multiprocessing as mp

        from utils.native_path_leases import (
            native_path_secret_removed_for_child_start,
            run_without_native_path_secret,
        )

        # spawn, never fork: the backend is threaded, and Windows has no fork.
        ctx = mp.get_context("spawn")
        with native_path_secret_removed_for_child_start():
            # Inside the scrub: the resource tracker outlives children and would keep the lease secret.
            queue = ctx.Queue()
            # Same entrypoint as the inference worker: scrubs the lease secret and binds lifetime.
            proc = ctx.Process(
                target = run_without_native_path_secret,
                args = (
                    __name__,
                    "_child_probe_entry",
                    {},
                    device,
                    without_nvfp4(TQ_SCHEMES),
                    queue,
                ),
                daemon = True,
            )
            proc.start()
        # PDEATHSIG is Linux-only and the Windows job object can fail; this record is the backup.
        _adopt_probe_pid(proc.pid)
        _CHILD_PROBE_SPAWN_ERRORS = 0
    except Exception as exc:  # noqa: BLE001 - no child here: probe in-process instead
        import logging

        # OSError is transient: latching would pin the ~800 MiB in-process probe until restart.
        transient = isinstance(exc, OSError)
        if transient:
            _CHILD_PROBE_SPAWN_ERRORS += 1
        if not transient or _CHILD_PROBE_SPAWN_ERRORS >= _CHILD_PROBE_SPAWN_ERROR_LIMIT:
            _CHILD_PROBE_UNAVAILABLE = True
        logging.getLogger(__name__).info(
            "diffusion.transformer_quant: out-of-process probe unavailable (%s: %s); "
            "probing in-process%s",
            type(exc).__name__,
            exc,
            "" if _CHILD_PROBE_UNAVAILABLE else " and retrying the child on the next miss",
        )
        _close_probe_child(proc, queue)
        return None

    table: Optional[dict[str, Optional[bool]]] = None
    deadline = time.monotonic() + _CHILD_PROBE_TIMEOUT
    try:
        while True:
            try:
                table = queue.get(timeout = 0.5)
                break
            except Exception:  # noqa: BLE001 - Empty, or a queue torn down under us
                pass
            if not proc.is_alive():
                # A put lands via a feeder thread: one blocking look before calling it a loss.
                try:
                    table = queue.get(timeout = 1.0)
                except Exception:  # noqa: BLE001 - the child really did die empty
                    table = None
                break
            if time.monotonic() >= deadline:
                break
    finally:
        _close_probe_child(proc, queue)
    if isinstance(table, dict):
        try:
            from . import diffusion_probe_cache
            diffusion_probe_cache.store(device, table)
        except Exception:  # noqa: BLE001 - persistence is best-effort
            pass
        return table
    return _crashed_child_verdict(proc, device)


def prewarm_probe_table(device: str = "cuda") -> bool:
    """Resolves the card's probe table at boot; UNSLOTH_DIFFUSION_PROBE_PREWARM=0 disables it."""
    if (_os.environ.get("UNSLOTH_DIFFUSION_PROBE_PREWARM") or "").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    try:
        from . import diffusion_probe_cache

        if not diffusion_probe_cache.enabled():
            return False
        import torch

        if not torch.cuda.is_available():
            return False
    except Exception:  # noqa: BLE001
        return False
    card = _smoke_cache_device_key(device)
    schemes = without_nvfp4(TQ_SCHEMES)
    if any((scheme, card) in _SMOKE_CACHE for scheme in schemes):
        return False
    if _persisted_probe_table(card) is not None:
        return False
    with _CHILD_PROBE_LOCK:
        if any((scheme, card) in _SMOKE_CACHE for scheme in schemes):
            return False
        table = _child_probe_table(card)
        if table is None:
            return False
        for name, verdict in table.items():
            if verdict is not None:
                _SMOKE_CACHE[(name, card)] = verdict
    return True


PROBE_OVERLAP_ENV = "UNSLOTH_DIFFUSION_PROBE_OVERLAP"
# card -> the early kick's child table (None: no table); consumed by _scheme_supported, dropped by the load's join.
_PREWARMED_TABLES: dict[str, Optional[dict[str, Optional[bool]]]] = {}


def start_probe_table_prewarm(device: str) -> Optional[tuple]:
    """Start the scheme probe's child on a daemon thread so it overlaps the load's imports (~4-5 s cold), only when
    ``_scheme_supported`` would spawn it anyway (no cached or persisted verdict). Returns a handle for
    ``join_probe_table_prewarm``, or None. ``UNSLOTH_DIFFUSION_PROBE_OVERLAP=0`` keeps the serial probe."""
    if (_os.environ.get(PROBE_OVERLAP_ENV) or "").strip().lower() in ("0", "false", "no", "off"):
        return None
    try:
        if not str(device).startswith("cuda"):
            return None
        import torch

        if not torch.cuda.is_available():
            return None
        # Keyed in the caller's thread, under its device scope, exactly as _scheme_supported keys it.
        card = _smoke_cache_device_key(str(device))
    except Exception:  # noqa: BLE001 - no early probe; the load probes as before
        return None
    schemes = without_nvfp4(TQ_SCHEMES)
    if any((scheme, card) in _SMOKE_CACHE for scheme in schemes):
        return None

    def _run() -> None:
        # Never queue behind another probe: the join must bound this thread by one child's own deadline, so a held
        # lock means the load's serial probe runs instead.
        if not _CHILD_PROBE_LOCK.acquire(blocking = False):
            return
        try:
            if any((scheme, card) in _SMOKE_CACHE for scheme in schemes):
                return
            if _persisted_probe_table(card) is not None:
                return
            import logging
            import time

            started = time.monotonic()
            table = _child_probe_table(card)
            # Kept when None too: the load must not spawn a second child after a failed one.
            _PREWARMED_TABLES[card] = table
            if table is not None:
                # Cached as the serial probe would, so the boot warm and later plans spawn no second child.
                for name, verdict in table.items():
                    if verdict is not None:
                        _SMOKE_CACHE[(name, card)] = verdict
                logging.getLogger(__name__).info(
                    "diffusion.transformer_quant: scheme probe ran beside the load (%.1f s, %s)",
                    time.monotonic() - started,
                    card,
                )
        except Exception:  # noqa: BLE001 - the load's own probe runs instead
            pass
        finally:
            _CHILD_PROBE_LOCK.release()

    thread = _threading.Thread(target = _run, name = "quant-probe-overlap", daemon = True)
    thread.start()
    return (thread, card)


def join_probe_table_prewarm(handle: Optional[tuple], *, discard: bool = False) -> None:
    """Wait for an early probe (its child, and so its CUDA context, is gone after this); ``discard`` drops a table
    the load never consumed so it cannot outlive the load that started it. Untimed: the thread never waits on the
    probe lock and ``_child_probe_table`` closes its child at ``_CHILD_PROBE_TIMEOUT``, so it always ends."""
    if not handle:
        return
    thread, card = handle
    thread.join()
    if discard:
        with _CHILD_PROBE_LOCK:
            _PREWARMED_TABLES.pop(card, None)


def _persisted_probe_table(card: str) -> Optional[dict[str, bool]]:
    """A previous process's clean child table for this card and stack, or None."""
    try:
        from . import diffusion_probe_cache
        return diffusion_probe_cache.load(card)
    except Exception:  # noqa: BLE001 - a miss, never an error
        return None


# SIGKILL may be OOM and SIGTERM is timeout cleanup, so neither is a scheme verdict.
_PROBE_CRASH_SIGNALS = frozenset({4, 6, 7, 8, 11})  # ILL, ABRT, BUS, FPE, SEGV

# Windows returns the raw NTSTATUS, not -SIGSEGV; only TERMINATE is negative.
_NTSTATUS_ERROR_FLOOR = 0xC0000000


def _crashed_child_verdict(proc: Any, device: str) -> Optional[dict[str, Optional[bool]]]:
    """All-false table after a fatal probe crash, else None: the child may die before naming a
    scheme, and all schemes share quantize_, so the table is disabled, not re-probed."""
    try:
        exitcode = proc.exitcode if proc is not None else None
    except Exception:  # noqa: BLE001 -- no handle left: nothing proven, fall back as before
        return None
    if exitcode is None:
        return None
    if exitcode < 0:
        if -exitcode not in _PROBE_CRASH_SIGNALS:
            return None
        cause = f"signal {-exitcode}"
    elif _sys.platform == "win32" and exitcode >= _NTSTATUS_ERROR_FLOOR:
        cause = f"status 0x{exitcode:08X}"
    else:
        return None
    import logging

    logging.getLogger(__name__).warning(
        "diffusion.transformer_quant: probe child died on %s quantising on %s; treating "
        "every dense quant scheme as unusable here rather than re-running the same probe in this "
        "process, which would take the server down the same way",
        cause,
        device,
    )
    return {scheme: False for scheme in TQ_SCHEMES}


def _adopt_probe_pid(pid: Optional[int]) -> None:
    """Record the probe child against this process's lifetime, so the shutdown sweep and the next
    startup can both reach it. Best-effort: a probe must not fail over its bookkeeping."""
    try:
        from utils.process_lifetime import adopt_pid
        adopt_pid(pid)
    except Exception:  # noqa: BLE001
        pass


def _forget_probe_pid(pid: Optional[int]) -> None:
    try:
        from utils.process_lifetime import forget_pid
        forget_pid(pid)
    except Exception:  # noqa: BLE001
        pass


def _probe_child_alive(proc: Any) -> bool:
    """True only if the child is known alive; a missing or unstarted handle is not a survivor."""
    try:
        return bool(proc is not None and proc.is_alive())
    except Exception:  # noqa: BLE001
        return False


def _close_probe_child(proc: Any, queue: Any) -> bool:
    """Keeps the lifetime record unless death is confirmed, as it is the only handle on held VRAM."""
    try:
        pid = proc.pid if proc is not None else None
    except Exception:  # noqa: BLE001
        pid = None

    for stop, wait in ((lambda: proc.terminate(), 5.0), (lambda: proc.kill(), 3.0)):
        if not _probe_child_alive(proc):
            break
        for step in (stop, lambda: proc.join(timeout = wait)):
            try:
                step()
            except Exception:  # noqa: BLE001
                pass
    for step in (
        lambda: queue.close() if queue is not None else None,
        lambda: queue.join_thread() if queue is not None else None,
    ):
        try:
            step()
        except Exception:  # noqa: BLE001
            pass

    if _probe_child_alive(proc):
        import logging
        logging.getLogger(__name__).error(
            "diffusion.transformer_quant: probe child pid=%s survived terminate and kill; "
            "keeping its lifetime record so the shutdown sweep can still reach it",
            pid,
        )
        return False
    _forget_probe_pid(pid)
    return True


def _select_probe_card(device: str) -> None:
    """Makes the ordinal current so argument-less CUDA calls act on the card the tensors live on."""
    ordinal = device.partition(":")[2]
    if not ordinal.isdigit():
        return
    try:
        import torch
        torch.cuda.set_device(int(ordinal))
    except Exception:  # noqa: BLE001 -- an unselectable index still probes, on the default card
        pass


def _child_probe_entry(device: str, schemes: tuple[str, ...], out: Any) -> None:
    """Probes every scheme even after one fails: verdicts are independent, and CUDA setup is paid once."""
    try:
        from . import diffusion_fp8_unit_scale
        diffusion_fp8_unit_scale._PROBE_CHILD = True
    except Exception:  # noqa: BLE001
        pass
    _select_probe_card(device)
    try:
        import torch

        from utils.rocm_blas_env import protect_torch_matmuls
        protect_torch_matmuls(torch)
    except Exception:  # noqa: BLE001 - the probes answer for a torch that does not load
        pass
    table: dict[str, Optional[bool]] = {}
    for scheme in schemes:
        try:
            table[scheme] = _run_smoke_probe(scheme, device)
        except Exception:  # noqa: BLE001 - _run_smoke_probe already swallows; keep the table whole
            table[scheme] = False
    try:
        out.put(table)
    except Exception:  # noqa: BLE001 - parent gave up; nothing left to say
        pass


def _smoke_probe(
    scheme: str,
    device: str,
    *,
    unproven_ok: bool = False,
) -> bool:
    """Half the input is zero rows: fp8 scale 0 gives NaN there unless activation_value_lb floors it."""
    # Keyed by CARD: on a heterogeneous host one GPU's verdict must not stand for another.
    key = (scheme, _smoke_cache_device_key(device))
    if key in _SMOKE_CACHE:
        return _SMOKE_CACHE[key]
    ok = _run_smoke_probe(scheme, device)
    if ok is None:
        # OOM is NOT cached nor a verdict: the probe runs before the arbiter evicts the chat model.
        return unproven_ok
    _SMOKE_CACHE[key] = ok
    return ok


def _run_smoke_probe(scheme: str, device: str) -> Optional[bool]:
    """Uncached probe body: True, False, or None for an allocator failure (not a verdict); the
    out-of-process child runs it too, so verdicts cannot drift."""
    try:
        import torch
        from torchao.quantization import quantize_

        lin = torch.nn.Linear(512, 512, bias = False).to(device = device, dtype = torch.bfloat16)
        quantize_(lin, _make_quant_config(scheme), filter_fn = make_filter_fn(0))
        # M stays 32 (scaled_mm wants 16-aligned dims); the zero rows go inside it, not after it.
        x = torch.randn(32, 512, device = device, dtype = torch.bfloat16)
        x[16:] = 0
        with torch.no_grad():
            out = lin(x)
        torch.cuda.synchronize()
        return bool(torch.isfinite(out).all().item())
    except Exception as exc:  # noqa: BLE001
        return None if _is_out_of_memory(exc) else False


def _is_out_of_memory(exc: BaseException) -> bool:
    """torch.OutOfMemoryError is a RuntimeError, not MemoryError; the message text is the backstop."""
    try:
        import torch
        named = tuple(
            t
            for t in (
                getattr(torch, "OutOfMemoryError", None),
                getattr(torch.cuda, "OutOfMemoryError", None),
            )
            if isinstance(t, type)
        )
        if named and isinstance(exc, named):
            return True
    except Exception:  # noqa: BLE001 - no torch: the message test below still applies
        pass
    return isinstance(exc, MemoryError) or "out of memory" in str(exc).lower()


def _resolve_fast_accum(fast_accum: Optional[bool]) -> bool:
    """Auto (None) is fast accumulate: a large win on RTX 6000 Ada, free on B200."""
    return True if fast_accum is None else bool(fast_accum)


# Disable torchao's process-wide inductor config: it changes results, not just speed.
# UNSLOTH_TORCHAO_INDUCTOR_CONFIG=1 restores it for A/B benchmarking.
_TORCHAO_INDUCTOR_CONFIG_ENV = "UNSLOTH_TORCHAO_INDUCTOR_CONFIG"


def _torchao_may_set_inductor_config() -> bool:
    return (_os.environ.get(_TORCHAO_INDUCTOR_CONFIG_ENV) or "").strip().lower() in (
        "1",
        "on",
        "true",
        "yes",
    )


def _quiet_config(cls: Any, **kwargs: Any) -> Any:
    """Build a torchao config with ``set_inductor_config = False`` when the class accepts it. Guarded by
    signature, not version: the mx_formats configs lack the kwarg and never call the setter anyway."""
    if not _torchao_may_set_inductor_config():
        try:
            if "set_inductor_config" in _inspect.signature(cls).parameters:
                kwargs = {**kwargs, "set_inductor_config": False}
        except (
            TypeError,
            ValueError,
        ):  # C-implemented or otherwise unintrospectable: leave it alone
            pass
    return cls(**kwargs)


def _install_fp8_unit_scale(fast_accum: Optional[bool] = None) -> None:
    try:
        import logging

        from .diffusion_fp8_unit_scale import install
        install(logger = logging.getLogger(__name__), fast_accum = fast_accum)
    except Exception:  # noqa: BLE001 - never block a load on a speed path
        pass


def _make_quant_config(scheme: str, fast_accum: Optional[bool] = None) -> Any:
    """The torchao dynamic-activation config for ``scheme`` (lazy imports per branch).
    ``fast_accum`` applies to fp8 only: None auto-detects by GPU class, True/False force it."""
    from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        Int8DynamicActivationInt8WeightConfig,
    )

    if scheme == TQ_INT8:
        return _quiet_config(Int8DynamicActivationInt8WeightConfig)
    if scheme == TQ_FP8:
        # Per-ROW granularity is REQUIRED: per-tensor scale collapses on outliers (Z-Image).
        # activation_value_lb floors the scale: an all-zero row otherwise gives NaN.
        from torchao.quantization import PerRow

        _install_fp8_unit_scale(fast_accum = _resolve_fast_accum(fast_accum))
        fp8_kwargs: dict = {"granularity": PerRow()}
        config_params = _inspect.signature(Float8DynamicActivationFloat8WeightConfig).parameters
        if "activation_value_lb" in config_params:
            fp8_kwargs["activation_value_lb"] = FP8_ACTIVATION_VALUE_LB
        # Pin the plain-torch quantize kernel: MSLK changes fp8 rounding, breaking prequant identity.
        if "kernel_preference" in config_params:
            try:
                from torchao.quantization.quantize_.common.kernel_preference import (
                    KernelPreference,
                )
                fp8_kwargs["kernel_preference"] = KernelPreference.TORCH
            except Exception:  # noqa: BLE001 - enum moved: keep the library default
                pass
        try:
            from torchao.float8 import Float8MMConfig
            return _quiet_config(
                Float8DynamicActivationFloat8WeightConfig,
                mm_config = Float8MMConfig(use_fast_accum = _resolve_fast_accum(fast_accum)),
                **fp8_kwargs,
            )
        except Exception:  # noqa: BLE001 - older torchao without the explicit mm knob
            return _quiet_config(Float8DynamicActivationFloat8WeightConfig, **fp8_kwargs)
    if scheme == TQ_NVFP4:
        from torchao.prototype.mx_formats import NVFP4DynamicActivationNVFP4WeightConfig

        from .diffusion_nvfp4_act_quant import install_nvfp4_act_quant_patch

        from .diffusion_nvfp4_weight_quant import install_nvfp4_weight_quant_patch

        # Before quantize_: the load-time weight pass stays on torchao (eager); compiled activations use the kernel.
        install_nvfp4_act_quant_patch()
        # Weight scales per UNSLOTH_NVFP4_WEIGHT_QUANT.
        install_nvfp4_weight_quant_patch()

        # Select the CUTLASS FP4 path, not the default Triton kernel (which needs MSLK): on a Blackwell box with
        # CUTLASS FP4 but no MSLK the default fails the smoke probe and falls back to GGUF.
        try:
            return _quiet_config(NVFP4DynamicActivationNVFP4WeightConfig, use_triton_kernel = False)
        except TypeError:  # older torchao without the knob
            return _quiet_config(NVFP4DynamicActivationNVFP4WeightConfig)
    if scheme == TQ_MXFP8:
        import torch
        from torchao.prototype.mx_formats import MXDynamicActivationMXWeightConfig
        try:
            return _quiet_config(
                MXDynamicActivationMXWeightConfig,
                activation_dtype = torch.float8_e4m3fn,
                weight_dtype = torch.float8_e4m3fn,
            )
        except (TypeError, AttributeError):
            # TypeError: older torchao; AttributeError: torch without float8_e4m3fn.
            return _quiet_config(MXDynamicActivationMXWeightConfig)
    raise ValueError(f"unknown transformer quant scheme '{scheme}'")


def linear_compute_dtype(module: Any) -> Any:
    """Manual-cast ``_unsloth_compute_dtype`` if set, else the weight dtype."""
    import torch

    cast = getattr(module, "_unsloth_compute_dtype", None)
    if isinstance(cast, torch.dtype):
        return cast
    weight = getattr(module, "weight", None)
    return getattr(weight, "dtype", None)


FP16_CARD_QUANT_STORAGE_ENV = "UNSLOTH_DIFFUSION_FP16_CARD_QUANT_STORAGE"


def fp16_card_quant_storage_enabled() -> bool:
    """fp16-card native quant reads bf16 as stored instead of widening to float32; env ``=0`` widens."""
    raw = (_os.environ.get(FP16_CARD_QUANT_STORAGE_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def make_filter_fn(
    min_features: int,
    exclude_name_tokens: tuple[str, ...] = (),
    *,
    require_bf16: bool = False,
    require_divisible: int = 0,
    require_dtype: Any = None,
):
    """A non-bf16 Linear aborts the whole quantise pass; an unaligned one crashes the first matmul later.
    ``require_dtype``: keep only Linears computing in that dtype (by compute dtype, not stored bf16 weight)."""

    def filter_fn(module: Any, fqn: str = "") -> bool:
        try:
            import torch
            if not isinstance(module, torch.nn.Linear):
                return False
        except Exception:
            return False
        in_features = getattr(module, "in_features", None)
        out_features = getattr(module, "out_features", None)
        if in_features is None or out_features is None:
            return False
        if in_features < min_features or out_features < min_features:
            return False
        if require_divisible and (
            in_features % require_divisible or out_features % require_divisible
        ):
            return False
        if exclude_name_tokens:
            name = fqn.lower() if fqn else ""
            if any(tok in name for tok in exclude_name_tokens):
                return False
        if require_bf16:
            import torch
            weight = getattr(module, "weight", None)
            if weight is None or weight.dtype != torch.bfloat16:
                return False
        if require_dtype is not None:
            weight = getattr(module, "weight", None)
            if weight is None or linear_compute_dtype(module) != require_dtype:
                return False
        return True

    return filter_fn


def quantize_transformer(
    pipe: Any,
    target: Any,
    *,
    mode: Optional[str],
    family: Optional[str] = None,
    base_repo: Optional[str] = None,
    min_features: int = DEFAULT_MIN_LINEAR_FEATURES,
    fast_accum: Optional[bool] = None,
    logger: Any = None,
    offload: bool = False,
    act_int8: Optional[bool] = None,
) -> Optional[str]:
    """Quantise ``pipe.transformer`` in place, returning the scheme or None (GGUF); ``base_repo`` picks the NVFP4 policy."""
    native = native_quant_scheme(target, mode, family = family, offload = offload)
    fp16_card_scheme = fp16_card_native_scheme(target, mode, family) if native is None else None
    fp16_card = fp16_card_scheme is not None
    if fp16_card:
        native = fp16_card_scheme
        # native_int8_act is False on fp16 CUDA targets; int8 here is W8A8, fp8 weight-only.
        act_int8 = fp16_card_int8_act(target) if native == TQ_INT8 else False
    if native is not None:
        mps = _mps_bf16(target)
        if act_int8 is None or mps:
            act_int8 = native_int8_act(target)
        return _quantize_native(
            pipe,
            native,
            family = family,
            min_features = min_features,
            act_int8 = bool(act_int8) and native == TQ_INT8,
            logger = logger,
            scale_dtype = getattr(target, "dtype", None) if mps else None,
            compute_dtype = getattr(target, "dtype", None) if fp16_card else None,
        )
    scheme = select_transformer_quant_scheme(target, mode, family = family, base_repo = base_repo)
    if scheme is None:
        return None
    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        return None
    try:
        from torchao.quantization import quantize_

        policy = None
        if scheme == TQ_NVFP4:
            from .diffusion_nvfp4_policy import quantize_with_policy, resolve_policy
            policy = resolve_policy(family, base_repo)
        if policy is not None:
            quantize_with_policy(
                transformer,
                policy,
                min_features = min_features,
                fast_accum = fast_accum,
                logger = logger,
            )
            apply_small_m_padding(transformer, scheme, family, logger = logger)
            apply_zero_row_guard(transformer, scheme, family, logger = logger)
            for attr, value in (
                ("_unsloth_runtime_quant", scheme),
                ("_unsloth_nvfp4_policy", policy.policy_id),
            ):
                try:
                    setattr(transformer, attr, value)
                except Exception:  # noqa: BLE001 - markers are best-effort
                    pass
            return scheme

        # Runtime only: NOT part of exclude_tokens_for_scheme (baked into prequant metadata).
        exclude = exclude_tokens_for_scheme(scheme, family) + ("lora_",)
        divisible = divisible_for_scheme(scheme)
        filter_fn = make_filter_fn(
            min_features,
            exclude_name_tokens = exclude,
            require_bf16 = scheme in _REQUIRE_BF16_SCHEMES,
            require_divisible = divisible,
        )
        from .diffusion_int8_text_input import without_float_inputs

        filter_fn = without_float_inputs(filter_fn, scheme, family)
        rotated = apply_runtime_convrot(
            transformer, scheme, family, filter_fn, target = target, logger = logger
        )
        quantize_(
            transformer,
            _make_quant_config(scheme, fast_accum = fast_accum),
            filter_fn = filter_fn,
        )
        weight_only = quantize_streamed_weight_only(
            transformer, scheme, family, min_features = min_features, logger = logger
        )
        # Not best-effort: a raise means quantized but not compilable, so the caller loads GGUF.
        apply_small_m_padding(transformer, scheme, family, logger = logger)
        apply_zero_row_guard(transformer, scheme, family, logger = logger)
        try:
            transformer._unsloth_runtime_quant = scheme
            # What diffusion_prequant_cache needs to persist this exact build.
            transformer._unsloth_runtime_quant_info = {
                "scheme": scheme,
                "family": family,
                "min_features": int(min_features),
                "exclude_name_tokens": list(exclude),
                "require_bf16": scheme in _REQUIRE_BF16_SCHEMES,
                "require_divisible": divisible,
                "fast_accum": fast_accum,
                "convrot_group": convrot_spec_for_scheme(scheme, family)[0] if rotated else None,
                "convrot_fqns": list(rotated or ()),
                "dtype": str(getattr(target, "dtype", None) or _first_weight_dtype(transformer)),
            }
            if weight_only:
                transformer._unsloth_runtime_quant_info.update(
                    getattr(transformer, "_unsloth_weight_only_layout", None) or {}
                )
            if scheme == TQ_NVFP4:
                from .diffusion_nvfp4_weight_quant import resolve_method

                # The quantiser that wrote these weights, so the cache never files them under another method.
                transformer._unsloth_runtime_quant_info["nvfp4_weight_quant"] = resolve_method()
                # And where: 4over6 compares fp32 reductions, so a CPU build and a CUDA build differ in a few blocks.
                transformer._unsloth_runtime_quant_info["nvfp4_quant_device"] = _nvfp4_quant_device(
                    transformer
                )
        except Exception:  # noqa: BLE001 - marker is best-effort
            pass
        return scheme
    except Exception as exc:  # noqa: BLE001 - leave the transformer dense -> GGUF fallback
        _warn(logger, scheme, exc)
        return None


def _nvfp4_quant_device(transformer: Any) -> Optional[str]:
    """``"cuda"`` / ``"cpu"`` when every NVFP4 weight sits on that device type, else None (mixed or none)."""
    kinds = set()
    for module in transformer.modules():
        weight = getattr(module, "weight", None)
        if type(weight).__name__ == "NVFP4Tensor":
            qdata = getattr(weight, "qdata", None)
            kinds.add(getattr(getattr(qdata, "device", None), "type", None))
    return kinds.pop() if len(kinds) == 1 else None


def _quantize_native(
    pipe: Any,
    scheme: str,
    *,
    family: Optional[str],
    min_features: int,
    act_int8: bool,
    logger: Any,
    scale_dtype: Any = None,
    compute_dtype: Any = None,
) -> Optional[str]:
    """``compute_dtype``: the pipeline dtype on an fp16-only card (fp16 / fp32); None keeps the bf16 filter."""
    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        return None
    try:
        from .diffusion_native_quant import apply_native_weight_quant

        # require_bf16 keeps deliberate fp32 linears (Wan, Hunyuan). Baked list: W8A8's small-M branch would recompile.
        filter_fn = make_filter_fn(
            min_features,
            exclude_name_tokens = exclude_tokens_for_scheme(scheme, family, baked = True) + ("lora_",),
            require_bf16 = compute_dtype is None,
            require_dtype = compute_dtype,
        )
        if act_int8:
            from .diffusion_int8_text_input import without_float_inputs
            filter_fn = without_float_inputs(filter_fn, scheme, family)
        if not apply_native_weight_quant(
            transformer,
            scheme,
            filter_fn = filter_fn,
            act_int8 = act_int8,
            logger = logger,
            scale_dtype = scale_dtype,
        ):
            return None
        if compute_dtype is not None:
            from .diffusion_manual_cast import undo_same_width_manual_cast_

            # The Linears left dense (bf16 read as stored for a float16 build) become what a float16 load holds.
            undone = undo_same_width_manual_cast_(transformer)
            if undone and logger is not None:
                logger.info(
                    "diffusion.transformer_quant: %.2f GiB of unquantised stored weights converted to %s",
                    undone / (1 << 30),
                    str(compute_dtype).replace("torch.", ""),
                )
        if scale_dtype is not None:
            from .diffusion_native_quant import probe_mps_int8pack

            # Timed on this chip, not assumed from the device type.
            probe_mps_int8pack(transformer, scale_dtype, logger = logger)
        try:
            transformer._unsloth_runtime_quant = scheme
            transformer._unsloth_runtime_quant_info = {"scheme": scheme, "native": True}
        except Exception:  # noqa: BLE001 - marker is best-effort
            pass
        return scheme
    except Exception as exc:  # noqa: BLE001 - a partial swap is reported by transformer_is_quantised
        _warn(logger, f"{scheme} (weight-only)", exc)
        return None


def _hop_device(device: Any) -> Any:
    """CUDA ``torch.device`` to quantise host-placed Linears on, else None. An unindexed "cuda" resolves to this
    thread's current card here: the upload thread does not inherit it and would default to cuda:0."""
    if device is None:
        return None
    try:
        import torch

        work = torch.device(device)
        if work.type != "cuda":
            return None
        if work.index is None and torch.cuda.is_available():
            work = torch.device("cuda", torch.cuda.current_device())
    except Exception:  # noqa: BLE001 - an unparsable device quantises in place
        return None
    return work


def _hop_each(modules: list, work: Any, fn: Callable[[Any], None]) -> None:
    """``fn`` on each module, host-placed ones on ``work``; a raise leaves every module on its home device."""
    if work is None:
        for module in modules:
            fn(module)
        return

    def _home(module: Any) -> Any:
        weight = getattr(module, "weight", None)
        return getattr(weight, "device", None)

    from .host_pinning import host_pinning_allowed

    staged = host_pinning_allowed(work)

    def _up(module: Any) -> Any:
        home = _home(module)
        if home is None or home.type != "cpu":
            return None
        if not (staged and _upload_staged(module, work)):
            module.to(work)
        return home

    try:
        _hop_loop(modules, fn, _up)
    finally:
        if staged:
            from .diffusion_memory import release_pinned_host_memory
            release_pinned_host_memory()


def _upload_staged(module: Any, work: Any) -> bool:
    """``module.to(work)`` via pinned copies (pageable H2D is 1-2 GB/s on cloud hosts); False = nothing moved."""
    import torch

    try:
        tensors = list(module._parameters.items()) + list(module._buffers.items())
    except AttributeError:  # not an nn.Module
        return False
    if any(
        t is not None and (type(t.data) is not torch.Tensor or not t.data.is_contiguous())
        for _n, t in tensors
    ):
        return False
    try:
        moved = {
            name: t.data.pin_memory().to(work, non_blocking = True)
            for name, t in tensors
            if t is not None and t.device.type == "cpu"
        }
        torch.cuda.current_stream(work).synchronize()
    except Exception:  # noqa: BLE001 - pinning refused: the pageable copy still works
        return False
    for name, value in moved.items():
        if name in module._parameters:
            module._parameters[name].data = value
        else:
            module._buffers[name] = value
    return True


def _hop_loop(modules: list, fn: Callable[[Any], None], _up: Callable[[Any], Any]) -> None:
    """Upload module i + 1 on a helper thread while ``fn`` runs on module i."""
    from concurrent.futures import ThreadPoolExecutor

    pending = None
    with ThreadPoolExecutor(max_workers = 1, thread_name_prefix = "quant-hop") as pool:
        try:
            pending = (modules[0], pool.submit(_up, modules[0])) if modules else None
            for i, module in enumerate(modules):
                home = pending[1].result()
                pending = (
                    (modules[i + 1], pool.submit(_up, modules[i + 1]))
                    if i + 1 < len(modules)
                    else None
                )
                try:
                    fn(module)
                finally:
                    if home is not None:
                        module.to(home)
        finally:
            if pending is not None:
                try:
                    home = pending[1].result()
                except Exception:  # noqa: BLE001 - its upload failed: still home
                    home = None
                if home is not None:
                    pending[0].to(home)


def quantize_runtime_leftovers(
    transformer: Any,
    scheme: str,
    family: Optional[str],
    baked_excludes: Any,
    *,
    min_features: int = DEFAULT_MIN_LINEAR_FEATURES,
    device: Any = None,
    logger: Any = None,
) -> int:
    """Quantise the dense Linears an artifact baked under ``baked_excludes`` that this runtime quantises
    (``runtime_quant_tokens_for_scheme``); host-placed Linears are quantised on ``device`` and moved back. Returns the
    count."""
    runtime = runtime_quant_tokens_for_scheme(scheme, family)
    if not runtime or not isinstance(baked_excludes, (list, tuple)):
        return 0
    tokens = tuple(t for t in runtime if t in baked_excludes)
    if not tokens:
        return 0
    import time

    import torch
    from torchao.quantization import quantize_

    from .diffusion_quant_pad import is_quantized_linear

    keep = make_filter_fn(
        min_features,
        exclude_name_tokens = exclude_tokens_for_scheme(scheme, family) + ("lora_",),
        require_bf16 = True,
    )
    targets = [
        (name, module)
        for name, module in transformer.named_modules()
        if isinstance(module, torch.nn.Linear)
        and any(tok in name.lower() for tok in tokens)
        and not is_quantized_linear(module)
        and keep(module, name)
    ]
    if not targets:
        return 0
    config = _make_quant_config(scheme)
    t0 = time.perf_counter()
    _hop_each(
        [module for _name, module in targets],
        _hop_device(device),
        lambda module: quantize_(module, config),
    )
    if logger is not None:
        logger.info(
            "diffusion.transformer_quant: quantised %d %s Linear(s) the artifact kept dense (%s) in %.1f s",
            len(targets),
            scheme,
            ", ".join(tokens),
            time.perf_counter() - t0,
        )
    return len(targets)


def _first_weight_dtype(module: Any) -> Any:
    """The dtype the dense model was loaded in: a parameter left high precision by the quant filter (norms, embeds)."""
    try:
        import torch
        for param in module.parameters():
            if (
                type(param.data) in (torch.Tensor, torch.nn.Parameter)
                and param.dtype.is_floating_point
            ):
                return param.dtype
    except Exception:  # noqa: BLE001
        pass
    return None


def _warn(logger: Any, what: str, exc: Exception) -> None:
    if logger is not None:
        logger.warning("diffusion.transformer_quant: %s failed: %s", what, exc)
