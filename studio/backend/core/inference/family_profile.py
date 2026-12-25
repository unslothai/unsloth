# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Stdlib only; quant fields are baked into published artifacts, so changing them on a family with a
hosted checkpoint needs rebuild and republish"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen = True)
class AutoPrefer:
    """A family's head of the transformer-quant ``auto`` order, ahead of the arch ladder; off below ``floor`` or on
    consumer GPUs (unless ``consumer_ok``), and ``gated`` / ``backend`` need a passing NVFP4 gate record / backend for
    THIS device."""

    floor: tuple[int, int]
    schemes: tuple[str, ...]
    consumer_ok: bool = False
    gated: bool = False
    backend: Optional[str] = None


@dataclass(frozen = True)
class ConvRotSpec:
    """int8 ConvRot: ``group`` Hadamard size and the rotated Linear fqn ``suffixes``. Not an exclusion, so plain int8
    artifacts still validate. ``filename`` / ``repo`` name the hosted rotated build (only ``repo`` gets the rotated
    name prepended), ``variant_repos`` the variant repos that host one under their own name, ``default_on`` whether
    int8 rotates unless ``UNSLOTH_DIFFUSION_INT8_CONVROT`` turns it off (the rest are opt-in with ``=1``). ``group`` 0
    means no runtime rotation: the entry only names a hosted build whose rotation is baked into the file.
    ``hosted_plain``: older hosted int8 files are unrotated, so with ConvRot on only ``filename`` is read."""

    group: int
    suffixes: tuple[str, ...]
    filename: Optional[str] = None
    repo: Optional[str] = None
    variant_repos: tuple[str, ...] = ()
    default_on: bool = False
    hosted_plain: bool = False


@dataclass(frozen = True)
class UntiledVae:
    """Untiled video VAE decode peak model (video_vae_untiled). Either per latent pixel with an RGB output term
    (``bytes_per_latent_pixel`` + ``output_scale`` = (spatial, temporal)), for a causal decoder that decodes one latent
    frame at a time, or per output frame x latent pixel (``bytes_per_frame_latent_pixel`` + ``temporal_scale``) for a
    decoder holding every frame. Bytes are fp16-decoder bytes; the caller scales by element size."""

    bytes_per_latent_pixel: Optional[float] = None
    output_scale: Optional[tuple[int, int]] = None
    bytes_per_frame_latent_pixel: Optional[float] = None
    temporal_scale: Optional[int] = None
    # (factor, MiB) on top of the estimate, from the measured peak of an untiled 16-bit decode on an NVIDIA RTX card;
    # None: the generic allowance
    measured_margin: Optional[tuple[float, int]] = None
    # largest measured (latent frames, latent pixels); a clip past either keeps the generic allowance
    measured_up_to: tuple[int, int] = (0, 0)


@dataclass(frozen = True)
class FamilyProfile:
    # Int8 tokens dense beyond generic M=1 (_int_mm needs M > 16, or quality lever); baked in.
    int8_exclude_tokens: tuple[str, ...] = ()
    # Subset of ``int8_exclude_tokens`` a STREAMED build quantises anyway (``int8_text_stream_scope``).
    int8_runtime_quant_tokens: tuple[str, ...] = ()
    # Generic-excluded Linears a STREAMED build stores int8 weight-only.
    int8_streamed_weight_only_tokens: tuple[str, ...] = ()
    # Name tokens left dense for EVERY transformer-quant scheme (int8 / fp8 / mxfp8 / nvfp4), on top of the int8
    # tokens above. For layers whose quantisation error is measured to dominate the image delta regardless of the
    # scheme (FLUX.3: per-token modulations, the 20480-wide text projection, the text-stream per-mode blocks).
    quant_exclude_tokens: tuple[str, ...] = ()
    # Name tokens left dense for the fp8 scheme only (int8 keeps its own table above, so hosted int8 files still
    # validate). Baked into fp8 artifacts like the rest: a hosted fp8 file built without them is refused online, used offline.
    fp8_exclude_tokens: tuple[str, ...] = ()
    # fp8 Linears dequantised to bf16 at load (no act quant); not an exclusion, so hosted fp8 files still validate.
    fp8_weight_only_tokens: tuple[str, ...] = ()
    # int8 name tokens whose small-M Linears get activation rows PADDED to the ``_int_mm`` floor instead of excluded.
    int8_pad_tokens: tuple[str, ...] = ()
    int8_convrot: Optional[ConvRotSpec] = None
    int8_rotate_hosted: tuple[str, ...] = ()
    # Prefixes whose Linears keep int8 weights but take unquantised inputs.
    int8_hosted_weight_only: tuple[str, ...] = ()
    # (Linear, input width) an int8 build keeps in floating point, hosted files included (``diffusion_int8_text_input``)
    int8_float_input: tuple[tuple[str, int], ...] = ()
    # nvfp4 Linears reachable with an EMPTY activation (zero-row guard after quantization).
    nvfp4_zero_row_tokens: tuple[str, ...] = ()
    # Schemes denied per model (even explicit); a passing NVFP4 gate lifts nvfp4 deny per base.
    scheme_deny: frozenset[str] = frozenset()
    # Extra schemes denied for TRAINING on top of ``scheme_deny`` (nvfp4 is denied for training everywhere).
    train_scheme_deny: frozenset[str] = frozenset()
    auto_prefer: Optional[AutoPrefer] = None
    # Schemes ``auto`` skips for this family (explicit requests still allowed).
    auto_scheme_skip: frozenset[str] = frozenset()
    # Reason auto keeps bf16 while bf16 fits (INT8 still picked once bf16 would offload); None = not this family.
    auto_bf16_when_resident: Optional[str] = None
    # ROCm RDNA AUTO W8A8 evidence (gfx1151); None = bf16. Kill switch UNSLOTH_NATIVE_INT8_ACT=0.
    rdna_auto_w8a8: Optional[str] = None
    # ROCm RDNA evidence that W8A8 beats weight-only int8 for an EXPLICIT int8 request (gfx1151; AUTO still keeps
    # bf16 unless ``rdna_auto_w8a8``); None = weight-only. Kill switch UNSLOTH_NATIVE_INT8_ACT=0.
    rdna_explicit_w8a8: Optional[str] = None
    # Turing (sm_75, fp16-only) AUTO int8 evidence; None = fp16. Kill switch UNSLOTH_DIFFUSION_FP16_CARD_INT8=0.
    turing_auto_int8: Optional[str] = None
    turing_auto_int8_variants: tuple[tuple[str, str], ...] = ()
    # (repo, evidence): an int8 load of it with speed unset runs better at `eager` than at `off` on such a card.
    # Kill switch UNSLOTH_DIFFUSION_FP16_CARD_AUTO_EAGER=0.
    turing_int8_auto_eager: tuple[tuple[str, str], ...] = ()
    # Video: prequant DiT schemes AUTO seeds even where bf16 fits resident (else auto keeps resident bf16).
    auto_prequant_when_resident: frozenset[str] = frozenset()
    # Text-encoder int8 keep-bf16 schedule (skip_first, skip_last) decoder blocks; None = int8 falls back to fp8.
    te_int8_skip: Optional[tuple[int, int]] = None
    untiled_vae: Optional[UntiledVae] = None
    # diffusion_preview_factors.FACTORS key for the live latent preview; None = no preview.
    preview_factors: Optional[str] = None
    # Measured auto static step skip, keyed by the lowercased UPSTREAM repo id so unmeasured siblings never match:
    # (repo, ((tier or "steps", value), ...)). See diffusion_cache.AUTO_STATIC_SKIP.
    auto_static_skip: tuple[tuple[str, tuple[tuple[str, int], ...]], ...] = ()
    # Measured per-step compute masks for the auto static skip ("1" compute, "0" skip; length = the step count it
    # was measured at, other step counts keep the interval): (repo, ((tier, mask), ...)), same repo keys as
    # ``auto_static_skip``. See diffusion_cache.AUTO_STATIC_SKIP_MASKS.
    auto_static_skip_masks: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = ()
    # Lowercased vendor repos trusted for a full (non-GGUF) load on top of the ones the registry row already names
    # (base_repo, named_variant_bases, train_base_repos, prequant_variant_repos bases). Exact match, safetensors-only,
    # no remote code.
    trusted_repos: tuple[str, ...] = ()
    # Extra exact family strings the transformer-quant tables answer to besides name (e.g. ltx-2.3);
    # not general alias matching, which would hand every alias substring the family's policy.
    quant_names: tuple[str, ...] = ()
    # Static-shape compile, one recompile per shape, ~1.3x faster; read by ltx_static_compile.
    compile_static: bool = False
    # Install the LTX-2 STG compile adapter after a successful compile (``ltx_stg_compile_adapter`` family hook).
    stg_compile_adapter: bool = False
    # Measured reason a dense (unquantized) denoiser with speed unset compiles from render 1 instead of the deferred
    # profile's two exact eager images; None = deferred. Only for an eager path measured far slower than compiled.
    compile_from_render_one: Optional[str] = None


DEFAULT_PROFILE = FamilyProfile()


def _families() -> tuple[Any, ...]:
    from .diffusion_families import _FAMILIES as image
    from .video_families import _FAMILIES as video
    return (*image, *video)


def profile_table(attr: str, *, quant: bool = False) -> dict[str, Any]:
    """Family name to profile.<attr> (both registries, if set); quant also keys by quant_names."""
    table: dict[str, Any] = {}
    for fam in _families():
        profile = getattr(fam, "profile", DEFAULT_PROFILE)
        value = getattr(profile, attr)
        if value is None or value == () or value == frozenset():
            continue
        table[fam.name] = value
        if quant:
            for name in profile.quant_names:
                table.setdefault(name, value)
    return table


def compile_from_render_one_reason(family: Any) -> Optional[str]:
    if family is None:
        return None
    return profile_for(family).compile_from_render_one


def profile_for(family: Any) -> FamilyProfile:
    profile = getattr(family, "profile", None)
    if isinstance(profile, FamilyProfile):
        return profile
    name = getattr(family, "name", None)
    if name:
        for fam in _families():
            if fam.name == name:
                return fam.profile
    return DEFAULT_PROFILE


def trusted_repo_ids(families: Any) -> frozenset[str]:
    """Lowercased non-unsloth/ family bases and trusted_repos; unsloth/ ids are prefix-trusted."""
    ids: set[str] = set()
    for fam in families:
        named = [fam.base_repo]
        named += list(getattr(fam, "named_variant_bases", ()) or ())
        named += list(getattr(fam, "train_base_repos", ()) or ())
        named += [row[0] for row in getattr(fam, "prequant_variant_repos", ()) or ()]
        named += list(getattr(fam, "profile", DEFAULT_PROFILE).trusted_repos)
        ids.update(r.strip().lower() for r in named if r)
    return frozenset(r for r in ids if not r.startswith("unsloth/"))
