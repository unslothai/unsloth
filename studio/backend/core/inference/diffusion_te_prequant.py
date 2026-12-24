# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Load a *pre-cast* text encoder instead of downloading the dense one and casting it.

The runtime ``text_encoder_quant=fp8`` path (``diffusion_precision._cast_fp8``) downloads
the full bf16 text encoder and layerwise-casts it in place on every load. For the
heavyweight encoders (LTX's Gemma3-12B ~49 GB fp32, FLUX.2-dev's Mistral-24B ~48 GB,
Qwen-Image's Qwen2.5-VL ~16.6 GB) that download dominates a fresh machine's load. When the
encoder was already cast and saved (``scripts/build_te_prequant_checkpoint.py``), this loads
the ~half-size fp8-storage state dict directly: meta-init the encoder skeleton,
``load_state_dict(assign=True)``, then install the SAME layerwise upcast hooks the runtime
cast uses. The layerwise cast is a deterministic storage transform, so the loaded encoder is
bit-identical to dense-load-then-cast by construction.

v1 covers the layerwise ``fp8`` STORAGE scheme only: its state dict is plain tensors
(``torch.load(weights_only = True)``, no pickle execution), and cast-on-load equals
load-of-cast exactly. The dynamic-compute schemes (fp8_dynamic / int8 / nvfp4) build
torchao subclass wrappers at runtime and int8 keys off per-family keep-bf16 schedules, so
their artifacts are deliberately NOT hosted; the metadata layout leaves room to add them.

Best-effort and lazily imported: a missing / mismatched / unreadable checkpoint returns
None and the caller falls back to the dense download + cast. Inert with nothing configured.
"""

from __future__ import annotations

import functools
import re
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, Iterable, Optional

# Reuse the DiT module's operator allowlist for local paths: one env var, one policy.
from .diffusion_batched import HostMemoryLoadError, is_host_memory_error, host_memory_load_error
from .diffusion_prequant import (
    ALLOW_LOCAL_PREQUANT_PATH_ENV,
    _local_prequant_path_allowed,
    _same_base_model,
)

# torch.save dict layout tag; bump on an on-disk change so old/foreign artifacts are rejected.
TE_PREQUANT_FORMAT = "unsloth_prequant_text_encoder_state_dict_v1"

# fp8: layerwise storage cast (families with te_prequant_repos). int8: ConvRot weight-only, TE_INT8_CONVROT_FILES only.
TE_PREQUANT_SCHEMES = ("fp8", "int8")

# Distinct from TE_PREQUANT_FORMAT so an fp8-only build refuses the file instead of loading int8 into bf16 Linears.
TE_PREQUANT_FORMAT_INT8_CONVROT = "unsloth_prequant_text_encoder_int8_convrot_v1"

# family -> {component: (repo_id, filename)}. ComfyUI's qwen3vl_8b_int8_convrot scheme: decoder projections int8 in the
# group-256 Hadamard basis + fp32 per-row scale; vision tower, embedding, norms bf16; no lm_head. Built by
# scripts/build_te_int8_convrot_checkpoint.py.
_T5_INT8 = ("unsloth/FLUX.1-schnell-FP8", "FLUX.1-schnell-text_encoder_2-INT8-ConvRot.safetensors")
_QWEN25VL_INT8 = ("unsloth/Qwen-Image-FP8", "Qwen-Image-text_encoder-INT8-ConvRot.safetensors")

TE_INT8_CONVROT_FILES: dict[str, dict[str, tuple[str, ...]]] = {
    "qwen-image-2.1": {
        "text_encoder": (
            "unsloth/Qwen-Image-2.1-FP8",
            "Qwen-Image-2.1-text_encoder-INT8-ConvRot.safetensors",
        ),
    },
    # Ideogram 4.6 dev's bf16 encoder is Qwen-Image-2.1's, byte for byte (_TE_EQUIVALENT_BASES): the same file, run
    # as its Qwen3VLModel (diffusion_ideogram4_6.unwrap_text_encoder).
    "ideogram-4.6": {
        "text_encoder": (
            "unsloth/Qwen-Image-2.1-FP8",
            "Qwen-Image-2.1-text_encoder-INT8-ConvRot.safetensors",
        ),
    },
    # Qwen3-4B (Qwen3ForCausalLM, ``model.layers``), stock weights: the same build as above on a text-only Qwen3. The
    # distilled and base 4B repos ship identical bytes, so one file serves both.
    "flux.2-klein": {
        "text_encoder": (
            "unsloth/FLUX.2-klein-4B-FP8",
            "FLUX.2-klein-4B-text_encoder-INT8-ConvRot.safetensors",
        ),
    },
    # The rest are built with ``--load transformers`` from the class the pipeline instantiates, so their keys are that
    # class's runtime state dict. One file per distinct encoder; byte-identical encoders share it through
    # ``_TE_EQUIVALENT_BASES``. T5-XXL (FLUX.1 schnell / dev / Krea / Kontext): all seven projections per block int8.
    "flux.1": {"text_encoder_2": _T5_INT8},
    "flux.1-kontext": {"text_encoder_2": _T5_INT8},
    # Mistral-Small-3.2-24B (the Mistral3 conditional-generation class): the Pixtral vision tower and projector stay bf16.
    "flux.2-dev": {
        "text_encoder": (
            "unsloth/FLUX.2-dev-FP8",
            "FLUX.2-dev-text_encoder-INT8-ConvRot.safetensors",
        ),
    },
    # Qwen2.5-VL-7B (all Qwen-Image, HunyuanImage-2.1); vision tower stays bf16 (edit runs it).
    "qwen-image": {"text_encoder": _QWEN25VL_INT8},
    "qwen-image-edit": {"text_encoder": _QWEN25VL_INT8},
    "qwen-image-layered": {"text_encoder": _QWEN25VL_INT8},
    "hunyuanimage-2.1": {"text_encoder": _QWEN25VL_INT8},
    # Z-Image's own Qwen3-4B, as the bare Qwen3Model the pipeline builds
    "z-image": {
        "text_encoder": (
            "unsloth/Z-Image-Turbo-FP8",
            "Z-Image-Turbo-text_encoder-INT8-ConvRot.safetensors",
        ),
    },
    # Krea's Qwen3-VL-4B, as Qwen3VLModel
    "krea-2": {
        "text_encoder": (
            "unsloth/Krea-2-Turbo-FP8",
            "Krea-2-Turbo-text_encoder-INT8-ConvRot.safetensors",
        ),
    },
    # HiDream-I1: text_encoder_3 is FLUX.1's T5-XXL (the third element names the component the file was built as), and
    # text_encoder_4 the Llama-3.1-8B-Instruct mirror, assembled by diffusion_hidream.hidream_te4_kwargs.
    "hidream-i1": {
        "text_encoder_3": (*_T5_INT8, "text_encoder_2"),
        "text_encoder_4": (
            "unsloth/HiDream-I1-Full-FP8",
            "HiDream-I1-Full-text_encoder_4-INT8-ConvRot.safetensors",
        ),
    },
    # Ideogram 4's Qwen3-VL-8B (Qwen3VLModel), from the vendor fp8 shards dequantized the way the dense load does
    "ideogram-4": {
        "text_encoder": (
            "unsloth/ideogram-4-FP8",
            "ideogram-4-text_encoder-INT8-ConvRot.safetensors",
        ),
    },
    # Gemma-2-2B (Gemma2Model), stored fp32 on the Hub
    "lumina-2": {
        "text_encoder": (
            "unsloth/Lumina-Image-2.0-FP8",
            "Lumina-Image-2.0-text_encoder-INT8-ConvRot.safetensors",
        ),
    },
    # UMT5-XXL, one file for all four Wan bases (an equivalence group below): every self-attention and gated-FFN
    # projection of encoder.block int8 in the group-256 Hadamard basis, the shared embedding and norms dense. Opt-in
    # (text_encoder_quant=int8); the family default is the fp8 file beside it, as ComfyUI's Wan templates.
    **{
        name: {
            "text_encoder": (
                "unsloth/Wan2.2-TI2V-5B-FP8",
                "Wan2.2-TI2V-5B-text_encoder-INT8-ConvRot.safetensors",
            ),
        }
        for name in ("wan2.2-ti2v-5b", "wan2.2-t2v-a14b", "wan2.1-t2v-1.3b", "wan2.1-t2v-14b")
    },
    # Qwen3-VL-4B, the same build as BFL's qwen3vl_4b_int8_convrot except that embed_tokens stays bf16: every int8
    # projection matches BFL's byte for byte. The base and distilled repos carry the same bytes (one encoder).
    "flux.3-klein": {
        "text_encoder": (
            "unsloth/flux-3-image-klein-FP8",
            "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
        ),
    },
    "flux.3-klein-base": {
        "text_encoder": (
            "unsloth/flux-3-image-klein-base-FP8",
            "flux-3-image-klein-base-text_encoder-INT8-ConvRot.safetensors",
        ),
    },
    # MOSS-Image Qwen3.5-9B: MLP + full-attention Linears int8; gated-delta, embeddings, vision stay bf16.
    "moss-image": {
        "text_encoder": (
            "unsloth/MOSS-Image-SFT-FP8",
            "MOSS-Image-SFT-text_encoder-INT8-ConvRot.safetensors",
        ),
    },
}

# family -> lowercased variant base -> {component: (repo_id, filename)}, for a variant whose encoder is a different
# model from the family base's (FLUX.2 klein 9B: Qwen3-8B, not Qwen3-4B). Looked up by the base the family view
# carries (``te_prequant_sources_for_base`` swaps it in), so the family base keeps the table above.
TE_INT8_CONVROT_VARIANT_FILES: dict[str, dict[str, dict[str, tuple[str, str]]]] = {
    # The 4.6 fp8 repo's encoder is Ideogram 4 fp8's, byte for byte (_TE_EQUIVALENT_BASES).
    "ideogram-4.6": {
        "ideogram-ai/ideogram-4.6-dev-fp8": {
            "text_encoder": (
                "unsloth/ideogram-4-FP8",
                "ideogram-4-text_encoder-INT8-ConvRot.safetensors",
            ),
        },
    },
    "flux.2-klein": {
        "black-forest-labs/flux.2-klein-9b": {
            "text_encoder": (
                "unsloth/FLUX.2-klein-9B-FP8",
                "FLUX.2-klein-9B-text_encoder-INT8-ConvRot.safetensors",
            ),
        },
    },
}

# Pending rows: used once local or listed (else int8 takes the fp8 file); kept for uploads.
TE_INT8_CONVROT_PUBLISHED: frozenset[tuple[str, str]] = frozenset(
    {
        ("unsloth/flux.2-dev-fp8", "FLUX.2-dev-text_encoder-INT8-ConvRot.safetensors"),
        ("unsloth/krea-2-turbo-fp8", "Krea-2-Turbo-text_encoder-INT8-ConvRot.safetensors"),
        ("unsloth/moss-image-sft-fp8", "MOSS-Image-SFT-text_encoder-INT8-ConvRot.safetensors"),
        ("unsloth/qwen-image-2.1-fp8", "Qwen-Image-2.1-text_encoder-INT8-ConvRot.safetensors"),
        ("unsloth/qwen-image-fp8", "Qwen-Image-text_encoder-INT8-ConvRot.safetensors"),
        (
            "unsloth/flux-3-image-klein-fp8",
            "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
        ),
        (
            "unsloth/flux-3-image-klein-base-fp8",
            "flux-3-image-klein-base-text_encoder-INT8-ConvRot.safetensors",
        ),
    }
)

# Set to return table rows even when pending, so error reasons can name the missing file.
_TE_INT8_INCLUDE_PENDING: ContextVar[bool] = ContextVar(
    "unsloth_te_int8_include_pending", default = False
)

_pending_logged: set[tuple[str, str]] = set()


def te_int8_convrot_published(repo_id: Optional[str], filename: Optional[str]) -> bool:
    """Whether the hosted int8 ConvRot file exists (published list, else local / Hub-listed). Never raises."""
    if not repo_id or not filename:
        return False
    key = (str(repo_id).strip().lower(), str(filename))
    if key in TE_INT8_CONVROT_PUBLISHED:
        return True
    try:
        source = TePrequantSource(kind = "repo", location = str(repo_id), filename = str(filename))
        listed = bool(te_prequant_sources_confirmed({"text_encoder": source}))
    except Exception:  # noqa: BLE001 - unanswerable: not published
        listed = False
    if not listed and key not in _pending_logged:
        _pending_logged.add(key)
        logger = _module_logger()
        if logger is not None:
            logger.info(
                "diffusion.te_prequant: int8 ConvRot text encoder %s/%s is not published yet; an int8 request "
                "uses the fp8 text encoder file in that repo instead",
                repo_id,
                filename,
            )
    return listed


@contextmanager
def _cache_only_scope(local_files_only: Optional[bool]):
    if not local_files_only:
        yield
        return
    from .diffusion_prequant import _LOCAL_FILES_ONLY

    token = _LOCAL_FILES_ONLY.set(True)
    try:
        yield
    finally:
        _LOCAL_FILES_ONLY.reset(token)


# Module names of the Linears an int8 ConvRot file stores int8: decoder q/k/v/o + gate/up/down of a Qwen / Llama /
# Mistral / Gemma stack (``...layers.N.``; vision towers name their blocks ``blocks`` / ``attention`` and stay bf16)
# and T5's SelfAttention q/k/v/o + DenseReluDense wi_0/wi_1/wo. The builder quantizes exactly these and the loader
# refuses a file that leaves one of them dense.
TE_INT8_CONVROT_LINEAR = re.compile(
    r"(?:^|\.)layers\.\d+\.(?:self_attn\.[qkvo]_proj|mlp\.(?:gate|up|down)_proj)$"
    r"|(?:^|\.)block\.\d+\.layer\.\d+\.(?:SelfAttention\.[qkvo]|DenseReluDense\.(?:wi_0|wi_1|wo))$"
)

# True while a load runs whose text-encoder scheme was picked automatically (unset / "auto"). Nobody asked for that
# scheme, so a hosted file that cannot be loaded never fails the load: the dense encoder is loaded instead (logged). An
# explicit request keeps the strict refusal. Set by the image loader around each load (``auto_te_request``).
_AUTO_TE_REQUEST: ContextVar[bool] = ContextVar("unsloth_auto_te_request", default = False)


@contextmanager
def auto_te_request(auto: bool):
    token = _AUTO_TE_REQUEST.set(bool(auto))
    try:
        yield
    finally:
        _AUTO_TE_REQUEST.reset(token)


def te_request_is_auto() -> bool:
    return _AUTO_TE_REQUEST.get()


def _picked_automatically(mode: Any) -> bool:
    from .diffusion_precision import te_quant_picked_automatically
    return te_quant_picked_automatically(mode)


# Families whose encoder class has no lm_head at all (UMT5EncoderModel), so the int8 file needs no lm_head trim and the
# UNSLOTH_TE_KEEP_LM_HEAD kill switch has nothing to keep.
_TE_INT8_HEADLESS_FAMILIES = frozenset(
    {"wan2.2-ti2v-5b", "wan2.2-t2v-a14b", "wan2.1-t2v-1.3b", "wan2.1-t2v-14b"}
)

# The scheme the loaded FILE carried ("fp8" / "int8"), so quantize_text_encoders never re-casts an int8 encoder.
TE_PREQUANT_SCHEME_ATTR = "_unsloth_te_prequant_scheme"

# ``<root>/<owner>/<repo>/<filename>`` used before the Hub (os.pathsep-separated roots), as for the DiT pre-quants.
TE_PREQUANT_MIRROR_ENV = "UNSLOTH_DIFFUSION_PREQUANT_MIRROR"


def quantize_int8_convrot_weight(weight: Any, group_size: int = 256) -> tuple[Any, Any]:
    """``(int8 weight, float32 [out, 1] scale)`` of a Linear weight in the ConvRot basis: ``W_rot = W @ blockdiag(H).T``
    in float32, then symmetric per-output-channel absmax / 127 with round-half-to-even. The builder's quantizer, here so
    the artifact and its tests share one definition; ``Int8ConvRotLinear`` is its inverse."""
    import torch

    from .diffusion_convrot import build_convrot_hadamard

    out_features, in_features = weight.shape
    if in_features % group_size:
        raise ValueError(
            f"in_features {in_features} is not divisible by the ConvRot group {group_size}"
        )
    h = build_convrot_hadamard(group_size, device = weight.device, dtype = torch.float32)
    rotated = (
        weight.float().reshape(out_features, in_features // group_size, group_size) @ h.T
    ).reshape(out_features, in_features)
    scale = (rotated.abs().amax(dim = 1, keepdim = True) / 127.0).clamp_min(1e-12)
    return torch.round(rotated / scale).clamp(-127, 127).to(torch.int8), scale


def family_te_int8_convrot(
    fam: Any,
    component: str,
    *,
    include_pending: Optional[bool] = None,
) -> Optional[tuple[str, ...]]:
    """``(repo_id, filename)`` of the family's hosted int8 ConvRot encoder for ``component``, or None (also when
    unpublished, unless ``include_pending``)."""
    name = str(getattr(fam, "name", fam) or "").strip().lower()
    base = str(getattr(fam, "base_repo", "") or "").strip().lower()
    variant = TE_INT8_CONVROT_VARIANT_FILES.get(name, {}).get(base)
    entry = (
        variant.get(component)
        if variant is not None
        else TE_INT8_CONVROT_FILES.get(name, {}).get(component)
    )
    if entry is None:
        return None
    if include_pending is None:
        include_pending = _TE_INT8_INCLUDE_PENDING.get()
    if include_pending or te_int8_convrot_published(entry[0], entry[1]):
        return entry
    return None


def te_prequant_mirror_path(repo_id: Optional[str], name: Optional[str]) -> Optional[str]:
    """``<mirror>/<repo_id>/<name>`` when a configured mirror holds that file, else None. Never raises."""
    import os

    raw = (os.environ.get(TE_PREQUANT_MIRROR_ENV) or "").strip()
    if not raw or not repo_id or not name:
        return None
    parts = [*str(repo_id).split("/"), *str(name).split("/")]
    if any(p in ("", ".", "..") or "\\" in p for p in parts):
        return None
    for root in raw.split(os.pathsep):
        root = root.strip()
        if not root:
            continue
        try:
            base = os.path.realpath(os.path.expanduser(root))
            candidate = os.path.realpath(os.path.join(base, *parts))
        except Exception:  # noqa: BLE001 - a bad root is simply not a mirror
            continue
        if candidate.startswith(base.rstrip(os.sep) + os.sep) and os.path.isfile(candidate):
            return candidate
    return None


# Components the pipeline-assembly injection covers; text_encoder_4 lives in diffusion_hidream.py.
TE_PREQUANT_COMPONENTS = ("text_encoder", "text_encoder_2", "text_encoder_3")

# Fp8 size is above 0.5 of bf16 (dense embeddings/norms); 0.65 is the measured max, rounded up.
TE_PREQUANT_BUDGET_SCALE = 0.65
# The int8 ConvRot encoder alone (no fp8 fallback to cover): Qwen-Image-2.1's is 9,349,769,248 bytes against
# 17,534,339,488 for the dense encoder, 0.533, rounded up.
TE_INT8_CONVROT_BUDGET_SCALE = 0.56
# Per-family int8 ConvRot scales: default understates for large bf16 embedding tables; measured,
# rounded up: Lumina-2 0.613, Krea-2 0.591, FLUX.3 0.591, Wan UMT5 0.593, HunyuanImage-2.1 0.579.
_TE_INT8_CONVROT_BUDGET_SCALES = {
    "hunyuanimage-2.1": 0.60,
    "lumina-2": 0.62,
    "krea-2": 0.60,
    "flux.3-klein": 0.60,
    "flux.3-klein-base": 0.60,
    # MOSS-Image's 11,488,171,720-byte file against its 15.9 GB table price (0.723), rounded up.
    "moss-image": 0.73,
    **{
        name: 0.62
        for name in ("wan2.2-ti2v-5b", "wan2.2-t2v-a14b", "wan2.1-t2v-1.3b", "wan2.1-t2v-14b")
    },
}


def te_int8_convrot_budget_scale(fam: Any) -> float:
    """Fraction of the bf16 encoder the family's int8 ConvRot file occupies, for memory budgeting."""
    name = str(getattr(fam, "name", fam) or "").strip().lower()
    return _TE_INT8_CONVROT_BUDGET_SCALES.get(name, TE_INT8_CONVROT_BUDGET_SCALE)


def te_prequant_budget_scale(
    fam: Any, *, te_quant_mode: Optional[str], target: Any, base: str
) -> float:
    """Scale to apply to a family's bf16 text-encoder size when budgeting memory for this pick:
    ``TE_PREQUANT_BUDGET_SCALE`` when the load takes its encoder PRE-CAST from a hosted fp8
    checkpoint, else 1.0.

    Keyed on ``te_prequant_sources`` -- the same pure resolver the download plan and the load
    itself use, so a budget can never disagree with them about what gets loaded -- and NOT on
    ``text_encoder_quant`` alone. That distinction is the conservative one: the runtime cast
    (``quantize_text_encoders``) runs *after* pipeline assembly has already materialised the
    dense encoder, so its steady state is fp8 but its peak is bf16, and the peak is what a
    budget has to cover. Only the pre-cast path is fp8-sized end to end.

    Best-effort like the rest of this module: anything unresolvable returns 1.0, i.e. today's
    bf16 budget."""
    if getattr(fam, "name", None) == "ltx-2.5":
        from .video_ltx25 import ltx25_te_budget_scale, ltx25_te_prequant_sources

        # Only the hosted file is int8-sized end to end: the at-load fallback materializes the dense encoder first.
        if not ltx25_te_prequant_sources(te_quant_mode, base):
            return 1.0
        components = getattr(fam, "bf16_components_gb", None) or (0.0, 0.0)
        return ltx25_te_budget_scale(te_quant_mode, components[1])
    try:
        sources = te_prequant_sources_for_base(
            fam,
            base,
            te_quant_mode = te_quant_mode,
            target = target,
        )
    except Exception:  # noqa: BLE001 -- an unresolvable pre-cast just means the dense encoder
        return 1.0
    if not sources:
        return 1.0
    if _auto_pick(te_quant_mode) and not te_prequant_sources_confirmed(sources):
        # An automatic default whose hosted file is not confirmed loads the DENSE encoder, so budget that.
        return 1.0
    scale = (
        te_int8_convrot_budget_scale(fam)
        if _int8_convrot_only(te_quant_mode, target)
        or auto_int8_takes_file_only(te_quant_mode, sources)
        else TE_PREQUANT_BUDGET_SCALE
    )
    return _with_dense_siblings(fam, base, te_quant_mode, scale)


# GB of each family's bf16 text-encoder term (diffusion_auto_policy._FAMILY_BF16_GB) held by companions no hosted file
# replaces: FLUX.1's CLIP-L, HunyuanImage-2.1's ByT5, HiDream's CLIP-L + CLIP-G. They stay bf16 under a hosted int8
# file and under an automatic pick (an explicit fp8 still casts them, as before), so the scale must not shrink them.
_TE_DENSE_SIBLING_GB = {
    "flux.1": 0.25,
    "flux.1-kontext": 0.25,
    "hunyuanimage-2.1": 0.8,
    "hidream-i1": 3.3,
}


def te_dense_sibling_gb(fam: Any, te_quant_mode: Any) -> float:
    """GB of the family's text-encoder term that stays dense bf16 beside a hosted pre-cast file for this pick."""
    try:
        from .diffusion_precision import TE_QUANT_INT8, normalize_te_quant
        if normalize_te_quant(te_quant_mode) != TE_QUANT_INT8 and not _auto_pick(te_quant_mode):
            return 0.0
    except Exception:  # noqa: BLE001
        return 0.0
    return _TE_DENSE_SIBLING_GB.get(str(getattr(fam, "name", "") or "").strip().lower(), 0.0)


def _with_dense_siblings(fam: Any, base: Optional[str], te_quant_mode: Any, scale: float) -> float:
    """``scale`` applied to the hosted share of the encoder term only; the dense siblings keep their full size."""
    sibling = te_dense_sibling_gb(fam, te_quant_mode)
    if sibling <= 0.0:
        return scale
    try:
        from .diffusion_auto_policy import family_bf16_components_gb
        table = family_bf16_components_gb(fam, base)
        total = float(table[1]) if table else 0.0
    except Exception:  # noqa: BLE001
        total = 0.0
    if total <= sibling:
        return scale
    return (sibling + (total - sibling) * scale) / total


def explicit_int8_hosted_components(
    fam: Any,
    base: Optional[str],
    target: Any,
    *,
    supplied: Iterable[str] = (),
    local_files_only: Optional[bool] = None,
) -> dict[str, bool]:
    """``{component: takes its hosted int8 ConvRot file}`` for every encoder ``fam`` hosts one for that no supplied
    encoder replaces (HiDream's text_encoder_4 included): the device runs the file, the lm_head trim is on (else the
    resolver puts fp8 first), the base matches the file's, and the file is confirmed (on disk, or listed by the
    Hub)."""
    name = str(getattr(fam, "name", "") or "").strip().lower()
    out: dict[str, bool] = {}
    for component in TE_INT8_CONVROT_FILES.get(name, {}):
        if component in set(supplied or ()):
            # A supplied encoder replaces the hosted file in this slot, so the slot does not take int8.
            out[component] = False
            continue
        try:
            standalone: dict[str, str] = {}
            if component == "text_encoder_4":
                from .diffusion_hidream import HIDREAM_LLAMA_REPO
                standalone = {"text_encoder_4": HIDREAM_LLAMA_REPO}
            component_base = standalone.get(component) or base or getattr(fam, "base_repo", "")
            with _cache_only_scope(local_files_only):
                got = te_prequant_sources_for_base(
                    fam,
                    str(component_base or ""),
                    te_quant_mode = "int8",
                    target = target,
                    components = (component,),
                    **({"standalone_component_bases": standalone} if standalone else {}),
                ).get(component)
            out[component] = bool(
                got is not None
                and not (got.kind == "repo" and _is_fp8_te_name(got.filename))
                and te_prequant_sources_confirmed(
                    {component: replace(got, fallback_filenames = ())},
                    local_files_only = local_files_only,
                )
            )
        except Exception:  # noqa: BLE001 - unanswerable: not granted
            out[component] = False
    return out


def explicit_int8_takes_hosted_file(
    fam: Any,
    base: Optional[str],
    target: Any,
    *,
    supplied: Iterable[str] = (),
    local_files_only: Optional[bool] = None,
) -> bool:
    """Whether an explicit int8 request on ``fam`` / ``base`` will load the hosted int8 ConvRot file for EVERY
    encoder the family hosts one for (see ``explicit_int8_hosted_components``), with none replaced by a supplied
    encoder. Preflight, precision and the HiDream TE4 gate all ask this, so none of them grants the plain-tensor int8
    path to a load that will not take it."""
    name = str(getattr(fam, "name", "") or "").strip().lower()
    if not TE_INT8_CONVROT_FILES.get(name):
        return False
    takes = explicit_int8_hosted_components(
        fam, base, target, supplied = supplied, local_files_only = local_files_only
    )
    return len(takes) == len(TE_INT8_CONVROT_FILES[name]) and all(takes.values())


def explicit_int8_unavailable_reason(
    fam: Any,
    base: Optional[str],
    target: Any,
    *,
    supplied: Iterable[str] = (),
    local_files_only: Optional[bool] = None,
) -> Optional[str]:
    """Why int8 can't use fam's files (unconfirmed ones named), or None; never raises."""
    token = _TE_INT8_INCLUDE_PENDING.set(True)
    try:
        name = str(getattr(fam, "name", "") or "").strip().lower()
        named = []
        for component in TE_INT8_CONVROT_FILES.get(name, {}):
            if component in set(supplied or ()):
                continue
            standalone: dict[str, str] = {}
            if component == "text_encoder_4":
                from .diffusion_hidream import HIDREAM_LLAMA_REPO
                standalone = {"text_encoder_4": HIDREAM_LLAMA_REPO}
            component_base = standalone.get(component) or base or getattr(fam, "base_repo", "")
            got = te_prequant_sources_for_base(
                fam,
                str(component_base or ""),
                te_quant_mode = "int8",
                target = target,
                components = (component,),
                **({"standalone_component_bases": standalone} if standalone else {}),
            ).get(component)
            # Only a missing int8 FILE; other refusals carry their own reasons.
            if got is None or got.kind != "repo" or _is_fp8_te_name(got.filename):
                continue
            if not te_prequant_sources_confirmed(
                {component: replace(got, fallback_filenames = ())},
                local_files_only = local_files_only,
            ):
                named.append(f"{got.location}/{got.filename}")
        if not named:
            return None
        offline = bool(local_files_only) or _hub_offline()
        where = (
            "is not in the local cache (offline load)" if offline else "is not published on the Hub"
        )
        return f"the hosted int8 ConvRot text encoder {', '.join(named)} for {getattr(fam, 'name', fam)} {where}"
    except Exception:  # noqa: BLE001 - unanswerable: no reason to add
        return None
    finally:
        _TE_INT8_INCLUDE_PENDING.reset(token)


def _auto_pick(te_quant_mode: Any) -> bool:
    try:
        from .diffusion_precision import te_quant_picked_automatically
        return te_quant_picked_automatically(te_quant_mode)
    except Exception:  # noqa: BLE001
        return False


# How long a Hub-listing verdict is reused, so the several budget calls of one load ask the Hub once.
_CONFIRMED_TTL_S = 300.0
_confirmed_cache: dict[tuple, tuple[float, bool]] = {}


def _hub_offline() -> bool:
    try:
        from huggingface_hub import constants
        return bool(constants.HF_HUB_OFFLINE)
    except Exception:  # noqa: BLE001
        return False


def te_prequant_sources_confirmed(
    sources: dict[str, "TePrequantSource"], *, local_files_only: Optional[bool] = None
) -> bool:
    """Whether every hosted pre-cast file in ``sources`` is confirmed on disk or Hub-listed; offline
    or unanswered, only disk counts; an auto pick budgets the dense encoder otherwise."""
    import os
    import time

    pending: dict[str, "TePrequantSource"] = {}
    for component, source in sources.items():
        kind = getattr(source, "kind", None)
        if kind == "path":
            if not os.path.isfile(os.path.expanduser(str(source.location))):
                return False
            continue
        if kind != "repo" or not getattr(source, "filename", None):
            return False
        if getattr(source, "cached_bytes", 0):
            if not te_candidate_is_readable(source.filename) or _cached_pick_path(source) is None:
                return False
            continue
        names = [n for n in te_candidate_filenames(source) if te_candidate_is_readable(n)]
        if not any(_held_locally(source.location, n, None) for n in names):
            pending[component] = source
    if not pending:
        return True
    if local_files_only is None:
        # Inside a load the prequant layer records the load's own local_files_only.
        try:
            from .diffusion_prequant import _LOCAL_FILES_ONLY
            local_files_only = bool(_LOCAL_FILES_ONLY.get())
        except Exception:  # noqa: BLE001
            local_files_only = False
    if local_files_only or _hub_offline():
        return False
    key = tuple(
        sorted((c, s.location, tuple(te_candidate_filenames(s))) for c, s in pending.items())
    )
    now = time.monotonic()
    hit = _confirmed_cache.get(key)
    if hit is not None and now - hit[0] < _CONFIRMED_TTL_S:
        return hit[1]
    try:
        from huggingface_hub import HfApi
        found = te_prequant_hub_files(pending, HfApi())
        confirmed = all(c in found for c in pending)
    except Exception:  # noqa: BLE001 - an unanswerable Hub confirms nothing
        confirmed = False
    _confirmed_cache[key] = (now, confirmed)
    return confirmed


def auto_int8_takes_file_only(te_quant_mode: Any, sources: dict) -> bool:
    """Only use the smaller INT8 budget when the automatic pick will actually load INT8."""
    if any(
        getattr(source, "cached_bytes", 0) and _is_fp8_te_name(getattr(source, "filename", None))
        for source in sources.values()
    ):
        return False
    try:
        from .diffusion_precision import TE_QUANT_INT8, normalize_te_quant
        return normalize_te_quant(te_quant_mode) == TE_QUANT_INT8 and _auto_pick(te_quant_mode)
    except Exception:  # noqa: BLE001
        return False


def _int8_convrot_only(te_quant_mode: Optional[str], target: Any) -> bool:
    """Whether this pick can ONLY take the int8 ConvRot file (no fp8 fallback): Apple Silicon and NVIDIA cards
    without bf16."""
    try:
        from .diffusion_precision import TE_QUANT_FP8, normalize_te_quant, te_quant_supported
        return (
            normalize_te_quant(te_quant_mode) == "int8"
            and not te_quant_supported(target, TE_QUANT_FP8)
            and (int8_convrot_te_runs_on(target) or _no_bf16_card_tested(target))
        )
    except Exception:  # noqa: BLE001
        return False


# Bases with VERIFIED byte-identical encoder weights share one artifact; any other base is refused.
_TE_EQUIVALENT_BASES: tuple[frozenset[str], ...] = (
    # Qwen-Image-2512 shares Qwen2.5-VL-7B's byte-identical shards; refusing it pulls 16.6 GB unused.
    frozenset(
        {
            "qwen/qwen-image",
            "qwen/qwen-image-2512",
            # The edit and layered releases republish the same four shards (sha256 compared 2026-10-16).
            "qwen/qwen-image-edit",
            "qwen/qwen-image-edit-2509",
            "qwen/qwen-image-edit-2511",
            "qwen/qwen-image-layered",
            "hunyuanvideo-community/hunyuanimage-2.1-diffusers",
        }
    ),
    # Ideogram 4 fp8 and Ideogram 4.6 dev fp8 ship the same per-row fp8 Qwen3-VL-8B encoder: all 1117 tensors
    # byte-identical (compared 2026-12-14). The 4.6 bf16 / nf4 repos carry other bytes and stay out.
    frozenset(
        {
            "ideogram-ai/ideogram-4-fp8",
            "ideogram-ai/ideogram-4.6-dev-fp8",
        }
    ),
    # Qwen3-VL-8B: one file vs four shards, but all 750 tensors byte-identical (compared 2026-10-09).
    frozenset(
        {
            "qwen/qwen-image-2.1",
            "qwen/qwen-image-2.1-turbo",
            # Ideogram 4.6 dev's text_encoder/: the same 749 Qwen3VLModel tensors byte for byte (Qwen-Image-2.1 adds
            # lm_head; compared on Colab 2026-12-14). Its fp8 / nf4 repos carry other bytes and stay out.
            "ideogram-ai/ideogram-4.6-dev",
        }
    ),
    # UMT5-XXL: Wan2.2 and Wan2.1 shards are byte-identical per pair; Wan2.1 fp32 rounds to Wan2.2
    # bf16 bit for bit, so bf16 loads give bit-identical prompt embeddings.
    frozenset(
        {
            "wan-ai/wan2.2-ti2v-5b-diffusers",
            "wan-ai/wan2.2-t2v-a14b-diffusers",
            "wan-ai/wan2.1-t2v-1.3b-diffusers",
            "wan-ai/wan2.1-t2v-14b-diffusers",
        }
    ),
    # Qwen2.5-VL-7B text tower (Qwen2_5_VLTextModel): the HunyuanVideo-1.5 480p and 720p repacks ship identical
    # text_encoder/ sha256 (compared 2026-10-16). Kept apart from the Qwen-Image group, whose file is the full VLM.
    frozenset(
        {
            "hunyuanvideo-community/hunyuanvideo-1.5-diffusers-480p_t2v",
            "hunyuanvideo-community/hunyuanvideo-1.5-diffusers-720p_t2v",
        }
    ),
    # Qwen3-VL-4B: the FLUX.3 Klein distilled and base text_encoder/ shards carry identical sha256 (2026-10-16)
    frozenset(
        {
            "black-forest-labs/flux-3-image-klein",
            "black-forest-labs/flux-3-image-klein-base",
        }
    ),
    # Krea-2 pair: identical sha256. Tensors are Qwen3-VL-4B-Instruct's, packed without the
    # ``model.`` prefix, so sha256 differs from FLUX.3 Klein's and the pair is its own group.
    frozenset(
        {
            "krea/krea-2-turbo",
            "krea/krea-2-raw",
        }
    ),
    # T5-XXL: 2 shards, 9,524,648,584 bytes, identical sha256 across every FLUX.1 release (text_encoder_2; Kontext
    # re-verified 2026-10-16) and HiDream-I1 Full / Dev / Fast, which ship the same bytes as text_encoder_3 (the
    # family's te_prequant_repos row names the hosted file's component). The CLIP-L files differ between the two, which
    # is safe only because no CLIP is hosted: a group vouches for the components that have hosted files.
    frozenset(
        {
            "black-forest-labs/flux.1-schnell",
            "black-forest-labs/flux.1-dev",
            "black-forest-labs/flux.1-krea-dev",
            "black-forest-labs/flux.1-kontext-dev",
            "hidream-ai/hidream-i1-full",
            "hidream-ai/hidream-i1-dev",
            "hidream-ai/hidream-i1-fast",
        }
    ),
    # Z-Image's own Qwen3-4B (not stock, unlike FLUX.2 klein 4B's): identical sha256 across Turbo and base
    frozenset(
        {
            "tongyi-mai/z-image-turbo",
            "tongyi-mai/z-image",
        }
    ),
    # Stock Qwen3-4B (= unsloth/Qwen3-4B): the distilled and base FLUX.2 klein 4B repos ship identical shards
    frozenset(
        {
            "black-forest-labs/flux.2-klein-4b",
            "black-forest-labs/flux.2-klein-base-4b",
        }
    ),
    # Stock Qwen3-8B (= unsloth/Qwen3-8B), 9B pair and 9B KV checkpoint share identical shards.
    frozenset(
        {
            "black-forest-labs/flux.2-klein-9b",
            "black-forest-labs/flux.2-klein-base-9b",
            "black-forest-labs/flux.2-klein-9b-kv",
        }
    ),
    # MOSS-Image SFT and Base share identical text_encoder shards (LFS sha256).
    frozenset(
        {
            "openmoss-team/moss-image-sft",
            "openmoss-team/moss-image-base",
        }
    ),
)


def te_base_equivalent(ckpt_base: str, base: str) -> bool:
    """True when the checkpoint's baked base and the loading base carry byte-identical
    weights for the component: the same repo (``_same_base_model``) or a verified
    equivalence group above."""
    if _same_base_model(ckpt_base, base):
        return True
    # Groups hold upstream ids: normalise mirrors and retired full copies as ``_same_base_model`` does.
    from .diffusion_families import canonical_base, retired_full_copy_base

    def _upstream(repo_id: str) -> str:
        upstream = canonical_base(repo_id)
        return (retired_full_copy_base(upstream) or upstream).lower()

    a, b = _upstream(ckpt_base), _upstream(base)
    return any(a in group and b in group for group in _TE_EQUIVALENT_BASES)


@dataclass(frozen = True)
class TePrequantSource:
    """Where a pre-cast text-encoder checkpoint lives. ``kind`` is "path" (a local file) or
    "repo" (Hub repo id in ``location`` + ``filename``)."""

    kind: str
    location: str
    filename: Optional[str] = None
    # Ordered fallback names after ``filename`` if the repo lacks it; only the "repo" kind uses them.
    fallback_filenames: tuple = ()
    # The component the hosted FILE was built as, when another family loads the same bytes under a different slot
    # (HiDream's text_encoder_3 is FLUX.1's text_encoder_2). None = the component it is loaded into.
    component: Optional[str] = None
    # A nonzero size pins this exact file locally, without fetching or trying a different container.
    cached_bytes: int = 0
    # Keep the validated snapshot entry, including its filename, if the denoiser advances refs/main.
    cached_snapshot_path: Optional[str] = None


def int8_convrot_te_runs_on(target: Any) -> bool:
    """MPS runs the int8 ConvRot encoder without fp8: plain tensors, a Hadamard matmul and ``F.linear``."""
    return getattr(target, "device", None) == "mps"


TE_INT8_FP16_ENV = "UNSLOTH_TE_INT8_FP16"
TE_INT8_FP32_ENV = "UNSLOTH_TE_INT8_FP32"
# Families whose hosted int8 ConvRot encoder was validated in float16 compute.
_TE_INT8_FP16_FAMILIES = frozenset({"qwen-image-2.1"})
# Families that a card without bf16 computes in float32 (``fp16_promotes_to_fp32``): no float16 range to exceed. T4,
# 8 prompts, int8 against the dense encoder: MOSS-Image LPIPS 0.031, Krea-2 0.029, Qwen-Image-2512 0.056. HunyuanImage-2.1
# and Qwen-Image-Edit stay dense: the same file, but one reads another layer and the other also a picture, and neither was
# rendered on a T4.
_TE_INT8_FP32_FAMILIES = frozenset(
    {
        "moss-image",
        "krea-2",
        "qwen-image",
        "qwen-image-layered",
    }
)

TE_FP8_NO_BF16_ENV = "UNSLOTH_TE_FP8_NO_BF16"
# Families whose hosted fp8 encoder was compared with the full one on a T4 (LTX-2.3: Gemma 3, a 15 GB file against
# 49 GB, clips 14 to 18% faster). Wan stays out: its small encoder renders no faster there and changes the pictures.
_TE_FP8_NO_BF16_FAMILIES = frozenset({"ltx-2"})


# One encoder pick per load on a card without bf16: ``_run_load`` decides it before staging (the planner then skips the
# dense shards only when it picked int8) and hands it to ``load_pipeline``, which runs under the same pick, so
# assembly never re-reads host RAM. A direct ``load_pipeline`` call decides on first use and keeps that answer. State:
# {"pick": Optional[bool], "supplied": tuple of components the load takes from elsewhere}.
_FP16_TE_PICK: ContextVar[Optional[dict]] = ContextVar("unsloth_fp16_te_pick", default = None)


@contextmanager
def fp16_te_pick_scope(pick: Optional[bool] = None, supplied: Iterable[str] = ()):
    token = _FP16_TE_PICK.set({"pick": pick, "supplied": tuple(supplied)})
    try:
        yield
    finally:
        _FP16_TE_PICK.reset(token)


def fp16_te_pick_applies(fam: Any, target: Any, te_quant_mode: Any) -> bool:
    """Host-RAM rule applies to automatic int8 on a listed family, CUDA without bf16, switch unset."""
    try:
        from .diffusion_precision import normalize_te_quant, te_quant_picked_automatically
        if normalize_te_quant(te_quant_mode) != "int8" or not te_quant_picked_automatically(
            te_quant_mode
        ):
            return False
    except Exception:  # noqa: BLE001
        return False
    return _te_int8_switch(fam) is None and _fp16_family_target(fam, target)


def fp8_te_runs_without_bf16(fam: Any, target: Any) -> bool:
    """Whether ``fam``'s hosted fp8 encoder runs on this NVIDIA card without bf16. Its weights are only stored in fp8;
    they widen on the card, per call, to the float32 or float16 the family computes in there."""
    import os

    if (os.environ.get(TE_FP8_NO_BF16_ENV) or "").strip().lower() in ("0", "false", "no", "off"):
        return False
    if str(getattr(fam, "name", fam) or "").strip().lower() not in _TE_FP8_NO_BF16_FAMILIES:
        return False
    try:
        import torch
        return (
            hasattr(torch, "float8_e4m3fn")
            and _no_bf16_compute_dtype(fam, target) is not None
            and _no_bf16_card_tested(target)
        )
    except Exception:  # noqa: BLE001 - no torch: the dense encoder
        return False


def _te_int8_env(fam: Any) -> str:
    name = str(getattr(fam, "name", fam) or "").strip().lower()
    return TE_INT8_FP32_ENV if name in _TE_INT8_FP32_FAMILIES else TE_INT8_FP16_ENV


def _te_int8_switch(fam: Any) -> Optional[bool]:
    """The user's switch for the hosted int8 encoder on a card without bf16: True forces it, False turns it off."""
    import os

    raw = (os.environ.get(_te_int8_env(fam)) or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    return True if raw in ("1", "true", "yes", "on") else None


def _no_bf16_card_tested(target: Any) -> bool:
    """An NVIDIA card other than a GTX 16: AMD cards without bf16 and GTX 16 keep the dense float32 encoder."""
    if getattr(target, "device", None) != "cuda" or getattr(target, "backend", "cuda") != "cuda":
        return False
    try:
        import torch
        return "GTX 16" not in torch.cuda.get_device_name(getattr(target, "ordinal", None))
    except Exception:  # noqa: BLE001 - no readable name
        return True


def _no_bf16_compute_dtype(fam: Any, target: Any) -> Any:
    """float16 or float32, whichever ``fam`` computes in on a CUDA card without bf16; None on any other target. The
    download plan asks with the card's own float16 and the loader with the family's dtype: both get one answer."""
    if getattr(target, "device", None) != "cuda":
        return None
    import torch

    dtype = getattr(target, "dtype", None)
    if dtype not in (torch.float16, torch.float32):
        return None
    from .diffusion_fp16_guard import fp16_promotes_to_fp32

    return torch.float32 if fp16_promotes_to_fp32(fam) else dtype


def _fp16_family_target(fam: Any, target: Any) -> bool:
    """Whether ``fam``'s hosted int8 encoder was validated in the dtype this card without bf16 computes it in."""
    name = str(getattr(fam, "name", fam) or "").strip().lower()
    try:
        import torch
        dtype = _no_bf16_compute_dtype(fam, target)
    except Exception:  # noqa: BLE001
        return False
    if dtype is None:
        return False
    if dtype is torch.float32:
        return name in _TE_INT8_FP32_FAMILIES and _no_bf16_card_tested(target)
    return name in _TE_INT8_FP16_FAMILIES


def _base_components(
    fam: Any,
    base: Optional[str],
    supplied: Iterable[str] = (),
) -> tuple[dict, str]:
    """The components the dense load reads from the base, chosen as the loader chooses them
    (``diffusion_small_host.small_host_components``: the snapshot minus what the load supplies from elsewhere), with
    the source that priced them. A snapshot that is not complete for those components (an interrupted or partial
    download: the loader downloads before it decides) is priced from the family's bf16 table instead, minus the same
    supplied components."""
    from .diffusion_small_host import (
        StoredComponent,
        resolve_snapshot_dir,
        small_host_components,
        snapshot_weights_complete,
        stored_components,
    )

    supplied = tuple(supplied)
    repo = base or str(getattr(fam, "base_repo", "") or "")
    if repo:
        try:
            from utils.hf_cache_settings import active_hf_hub_cache
            cache = active_hf_hub_cache()
        except Exception:  # noqa: BLE001
            cache = None
        snapshot = resolve_snapshot_dir(repo, cache)
        if snapshot is not None and snapshot_weights_complete(snapshot, skip = supplied):
            comps = small_host_components(stored_components(snapshot), supplied)
            if "text_encoder" in comps:
                return comps, "snapshot"
    from .diffusion_auto_policy import family_bf16_components_gb

    table = family_bf16_components_gb(fam, repo or None)
    if table is None:
        return {}, "none"
    mib_per_gb = 1000.0**3 / (1024.0 * 1024.0)
    return {
        name: StoredComponent(name, int(gb * mib_per_gb), "bfloat16")
        for name, gb in zip(("transformer", "text_encoder", "vae"), table)
        if gb and name not in supplied
    }, "family table"


def dense_fp16_encoder_fits_host(
    fam: Any,
    base: Optional[str] = None,
    supplied: Iterable[str] = (),
) -> tuple[Optional[bool], str]:
    """Whether the dense load (dense encoder plus every other component the load reads from the base, in the float16 or
    float32 ``fam`` computes in) fits host RAM, priced by the small-host route's own resolver
    (``diffusion_small_host.dense_load_fits``) on the loader's own component selection: (fits, why). fits
    is None when the components or host RAM cannot be read."""
    try:
        import torch

        from .diffusion_fp16_guard import fp16_promotes_to_fp32
        from .diffusion_small_host import dense_load_fits, host_commit_mib, host_ram_mib
        from .gpu_residency import outgoing_host_mib
        from .safetensors_pread import pread_available

        comps, source = _base_components(fam, base, supplied)
        if "text_encoder" not in comps:
            return None, "text encoder size unknown"
        total, available = host_ram_mib()
        commit = host_commit_mib()
        outgoing = outgoing_host_mib()
        available = None if available is None else available + outgoing
        commit = None if commit is None else commit + outgoing
        dtype = torch.float32 if fp16_promotes_to_fp32(fam) else torch.float16
        fits, dense = dense_load_fits(
            comps,
            dtype,
            host_total_mib = total,
            host_available_mib = available,
            host_commit_mib = commit,
            pread_libraries = ("transformers",) if pread_available() else (),
        )
        return fits, (
            f"dense {str(dtype).replace('torch.', '')} load ~{dense} MiB ({', '.join(sorted(comps))}; {source}), "
            f"{available} MiB available host RAM"
        )
    except Exception as exc:  # noqa: BLE001
        return None, f"host RAM check failed: {exc}"


def decide_fp16_te_int8(
    fam: Any,
    base: Optional[str] = None,
    supplied: Iterable[str] = (),
) -> bool:
    """The automatic pick on a card without bf16: int8 only when the dense load does not fit host RAM (or cannot be
    priced, the memory-safe side). Reads host RAM once; callers carry the answer (``fp16_te_pick_scope``)."""
    fits, why = dense_fp16_encoder_fits_host(fam, base, supplied)
    use_int8 = fits is not True
    name = str(getattr(fam, "name", fam) or "").strip().lower()
    log = _module_logger()
    if log is not None:
        log.info(
            "diffusion.te_prequant: card without bf16, automatic %s text encoder for %s (%s)",
            "int8 ConvRot" if use_int8 else "dense",
            name,
            why if fits is not None else f"{why}; dense fit unknown",
        )
    return use_int8


def int8_convrot_te_runs_fp16(
    fam: Any,
    target: Any,
    *,
    auto: bool = False,
    base: Optional[str] = None,
) -> bool:
    """CUDA without bf16 (so without fp8) may run the hosted int8 ConvRot encoder. An explicit int8 request takes it;
    an automatic pick takes it only when the dense encoder cannot be held in host RAM (the load would otherwise
    take the low-RAM route and re-read the encoder from disk per prompt), and keeps the dense encoder when it fits:
    the int8 encoder is 0.045 relative L2 from an fp32 encode against 0.009 for the dense fp16 one (Qwen-Image-2.1-Turbo,
    T4, renders +0.027 LPIPS). ``UNSLOTH_TE_INT8_FP16=1`` always takes the int8 encoder, ``=0`` never does
    (``UNSLOTH_TE_INT8_FP32`` for the families computed in float32). Inside a load the automatic pick is decided once
    and reused (``fp16_te_pick_scope``)."""
    switch = _te_int8_switch(fam)
    if switch is False or not _fp16_family_target(fam, target):
        return False
    if switch or not auto:
        return True
    state = _FP16_TE_PICK.get()
    if state is not None and state.get("pick") is not None:
        return bool(state["pick"])
    use_int8 = decide_fp16_te_int8(
        fam, base, state.get("supplied", ()) if state is not None else ()
    )
    if state is not None:
        state["pick"] = use_int8
    return use_int8


def explicit_int8_fp8_fallback_reason(fam: Any, target: Any, fp8_reason: str) -> str:
    """Refusal for an explicit int8 encoder whose fp8 fallback cannot run on ``target``: names int8, not fp8."""
    name = str(getattr(fam, "name", fam) or "").strip().lower()
    hosts_file = bool(TE_INT8_CONVROT_FILES.get(name))
    no_bf16_cuda = False
    cap = ""
    try:
        import torch
        no_bf16_cuda = (
            getattr(target, "device", None) == "cuda"
            and getattr(target, "dtype", None) is not torch.bfloat16
        )
        if no_bf16_cuda and torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(getattr(target, "index", None) or 0)
            cap = f" (sm_{major}{minor})"
    except Exception:  # noqa: BLE001
        cap = ""
    if hosts_file and no_bf16_cuda:
        if _fp16_family_target(fam, target) and _te_int8_switch(fam) is False:
            why = f"{_te_int8_env(fam)}=0 turns off the hosted int8 ConvRot text encoder on GPUs without bf16"
        else:
            why = (
                f"the hosted int8 ConvRot text encoder for {name} is enabled only on GPUs that compute in bf16 "
                "(NVIDIA Ampere sm_80 or newer) and on Apple Silicon, not in float16 compute, which this GPU"
                f"{cap} uses (it has no bf16)"
            )
        return f"{why}; int8's fp8 fallback needs bf16 as well"
    if hosts_file:
        why = f"the hosted int8 ConvRot text encoder for {name} does not run on this device"
    else:
        why = f"int8 has no measured keep-bf16 schedule for {name}"
    return f"{why}, so int8 would run as fp8, and {fp8_reason}"


def hosted_int8_convrot_te_runs_on(fam: Any, target: Any) -> bool:
    """Whether an explicit int8 encoder request on ``fam`` loads the hosted int8 ConvRot file on ``target`` without the
    fp8 fallback: the family hosts the file (and the lm_head trim it needs is on) and the device runs it as plain
    tensors. No IO for a published file; a pending one is asked of the Hub once (``te_int8_convrot_published``)."""
    try:
        if not int8_convrot_te_runs_on(target):
            return False
        hosted = family_te_int8_convrot(fam, "text_encoder")
        source = resolve_te_prequant_source(fam, "text_encoder", "int8")
        return (
            hosted is not None
            and source is not None
            and source.kind == "repo"
            and source.filename == hosted[1]
        )
    except Exception:  # noqa: BLE001 -- unresolvable means the runtime-cast rules apply
        return False


def _is_fp8_te_name(name: Optional[str]) -> bool:
    return bool(name) and "fp8" in str(name).lower()


def te_prequant_repo_stem(repo_id: str, component: str, scheme: str) -> str:
    """The extensionless checkpoint name for ``(component, scheme)`` in ``repo_id``: hosted repos
    are named <Model>-FP8 (or -INT8 / -quantized) and carry <Model>-<component>-<SCHEME> files,
    e.g. unsloth/LTX-2-FP8 -> LTX-2-text_encoder-FP8."""
    model = repo_id.rsplit("/", 1)[-1]
    for suffix in ("-fp8", "-int8", "-quantized"):
        if model.lower().endswith(suffix):
            model = model[: -len(suffix)]
            break
    return f"{model}-{component}-{scheme.upper()}"


def te_prequant_repo_filenames(repo_id: str, component: str, scheme: str) -> tuple:
    """Both .safetensors and .pt are live and the name must be requested; safetensors is tried first."""
    # Lazy import: prequant_safetensors pulls torchao, which some hosts lack.
    from .prequant_safetensors import SAFETENSORS_SUFFIX

    stem = te_prequant_repo_stem(repo_id, component, scheme)
    return (f"{stem}{SAFETENSORS_SUFFIX}", f"{stem}.pt")


def te_prequant_companion_names(repo_id: str, families: Iterable[Any]) -> set[str]:
    """Lowercased root file names a pre-cast text encoder can take in ``repo_id``: every ``te_prequant_repos`` row
    (three fields, or four with the component the file was built as), every variant row, and the concrete int8
    ConvRot files. Cache cleanup reads these as companions, not as an installed checkpoint."""
    pairs: set[tuple[str, str]] = set()
    for fam in families:
        for row in getattr(fam, "te_prequant_repos", ()) or ():
            if len(row) >= 3:
                pairs.add((str(row[3] if len(row) > 3 else row[1]), str(row[0])))
        for row in getattr(fam, "te_prequant_variant_repos", ()) or ():
            if len(row) >= 4:
                pairs.add((str(row[2]), str(row[1])))
    pairs |= {(c, s) for c, _s in pairs for s in ("fp8", "int8")}
    names = {n.lower() for c, s in pairs for n in te_prequant_repo_filenames(repo_id, c, s)}
    key = str(repo_id or "").strip().lower()
    entries = [e for comps in TE_INT8_CONVROT_FILES.values() for e in comps.values()]
    entries += [
        e
        for bases in TE_INT8_CONVROT_VARIANT_FILES.values()
        for comps in bases.values()
        for e in comps.values()
    ]
    for entry in entries:
        if len(entry) >= 2 and str(entry[0]).strip().lower() == key:
            names.add(str(entry[1]).lower())
    return names


def te_prequant_repo_filename(repo_id: str, component: str, scheme: str) -> str:
    """The preferred checkpoint filename for ``(component, scheme)`` in ``repo_id``."""
    return te_prequant_repo_filenames(repo_id, component, scheme)[0]


def te_candidate_filenames(source: Any) -> tuple:
    """Shared by the plan and resolver so they cannot disagree on which artifact a source means."""
    names = (
        getattr(source, "filename", None),
        *(getattr(source, "fallback_filenames", None) or ()),
    )
    return tuple(n for n in names if n)


def te_candidate_is_readable(name: Optional[str]) -> bool:
    """Not the DiT's torchao check: a plain-tensor .pt always reads; safetensors needs no torchao."""
    if not name:
        return False
    from .prequant_safetensors import is_safetensors_checkpoint, plain_safetensors_supported

    return plain_safetensors_supported() if is_safetensors_checkpoint(name) else True


def family_te_prequant_repo(fam: Any, scheme: str, component: str) -> Optional[str]:
    """The hosted pre-cast encoder repo for ``(scheme, component)`` in this family, or None.

    Reads the family's ``te_prequant_repos`` (scheme, component, repo_id) triples; the field
    is optional on both DiffusionFamily and VideoFamily, so one resolver serves both loaders.
    """
    entry = _family_te_prequant_entry(fam, scheme, component)
    return entry[0] if entry else None


def _family_te_prequant_entry(fam: Any, scheme: str, component: str) -> Optional[tuple[str, str]]:
    """``(repo_id, hosted_component)`` of the row for ``(scheme, component)``. A row may carry a fourth element naming
    the component the hosted file was built as (another family's slot for the same bytes)."""
    from .diffusion_nvfp4_flag import nvfp4_blocked

    if nvfp4_blocked(scheme):
        return None
    for entry in getattr(fam, "te_prequant_repos", ()) or ():
        try:
            entry_scheme, entry_component, repo_id, *rest = entry
        except Exception:  # noqa: BLE001 - a malformed entry must not break the load
            continue
        if len(rest) > 1 or not isinstance(repo_id, str):
            continue
        if entry_scheme == scheme and entry_component == component:
            return repo_id, (rest[0] if rest else component)
    return None


def resolve_te_prequant_source(
    fam: Any,
    component: str,
    scheme: str,
    *,
    path_override: Optional[str] = None,
) -> Optional[TePrequantSource]:
    """Order: local path_override, then the family's hosted repo, else None (download dense and cast)."""
    if scheme not in TE_PREQUANT_SCHEMES:
        return None
    override = (path_override or "").strip()
    if override:
        return TePrequantSource(kind = "path", location = override, filename = None)
    if scheme == "int8":
        # int8 file first, then the fp8 names in the same repo, so a miss takes fp8 rather than the dense shards.
        hosted = family_te_int8_convrot(fam, component)
        if hosted is None:
            if family_te_int8_convrot(
                fam, component, include_pending = True
            ) is not None and not _family_has_torchao_int8(fam):
                # Unpublished: fp8 beside it serves, unless the family has a torchao int8 schedule.
                return resolve_te_prequant_source(fam, component, "fp8")
            return None
        repo_id, filename, *hosted_component = hosted
        fp8 = resolve_te_prequant_source(fam, component, "fp8")
        from .diffusion_text_encoder_trim import family_trims_lm_head

        family = str(getattr(fam, "name", "") or "").strip().lower()
        if family not in _TE_INT8_HEADLESS_FAMILIES and not family_trims_lm_head(family):
            # The int8 file has no lm_head; with the head kept (UNSLOTH_TE_KEEP_LM_HEAD) only the fp8 one can serve.
            return fp8
        fallback = ()
        if (
            fp8 is not None
            and fp8.kind == "repo"
            and fp8.location.lower() == repo_id.lower()
            and not _family_has_torchao_int8(fam)
        ):
            # Keep-bf16 families: on-the-fly torchao int8 for a missing file first, then fp8.
            fallback = te_candidate_filenames(fp8)
        return TePrequantSource(
            kind = "repo",
            location = repo_id,
            filename = filename,
            fallback_filenames = tuple(n for n in fallback if n != filename),
            component = hosted_component[0] if hosted_component else None,
        )
    entry = _family_te_prequant_entry(fam, scheme, component)
    if entry:
        repo_id, hosted_component = entry
        names = te_prequant_repo_filenames(repo_id, hosted_component, scheme)
        return TePrequantSource(
            kind = "repo",
            location = repo_id,
            filename = names[0],
            fallback_filenames = names[1:],
            component = hosted_component if hosted_component != component else None,
        )
    return None


def _family_has_torchao_int8(fam: Any) -> bool:
    try:
        from .diffusion_precision import _TE_INT8_SKIP
        return _TE_INT8_SKIP.get(str(getattr(fam, "name", "") or "").lower()) is not None
    except Exception:  # noqa: BLE001
        return False


def te_prequant_sources(
    fam: Any,
    *,
    te_quant_mode: Optional[str],
    target: Any,
    components: Iterable[str] = TE_PREQUANT_COMPONENTS,
    base: Optional[str] = None,
) -> dict[str, TePrequantSource]:
    """Shares the download plan's resolver, so the plan and load agree on which dense encoders to fetch."""
    try:
        from . import diffusion_precision as precision
        from .diffusion_precision import (
            TE_QUANT_FP8,
            normalize_te_quant,
            te_quant_supported,
        )

        from .diffusion_precision import te_quant_picked_automatically

        auto = te_quant_picked_automatically(te_quant_mode)
        mode = normalize_te_quant(te_quant_mode)
        if mode not in TE_PREQUANT_SCHEMES:
            return {}
        family = getattr(fam, "name", None)
        # TE deny table lives on the video branch precision module; resolve lazily.
        denied = getattr(precision, "_te_family_denied", None)
        if callable(denied) and denied(family, mode):
            return {}
        # int8 falls back to the fp8 file, so it needs fp8; MPS runs the int8 file alone and drops the fp8 names.
        fp8_runs = te_quant_supported(target, TE_QUANT_FP8) or (
            mode == TE_QUANT_FP8 and fp8_te_runs_without_bf16(fam, target)
        )
        if not fp8_runs and not (
            mode == "int8"
            and (
                int8_convrot_te_runs_on(target)
                or int8_convrot_te_runs_fp16(fam, target, auto = auto, base = base)
            )
        ):
            return {}
        sources: dict[str, TePrequantSource] = {}
        for component in components:
            source = resolve_te_prequant_source(fam, component, mode)
            if source is not None and auto and mode == "int8":
                # Auto never downloads a fallback. Only after base validation can a cached encoder qualify.
                if source.kind == "repo" and _is_fp8_te_name(source.filename):
                    continue
                source = replace(source, fallback_filenames = ())
            if source is not None and not fp8_runs:
                if source.kind == "repo" and _is_fp8_te_name(source.filename):
                    continue
                source = replace(source, fallback_filenames = ())
            if source is not None:
                sources[component] = source
        return sources
    except Exception:  # noqa: BLE001 -- fall back to the dense encoder
        return {}


def te_prequant_sources_for_base(
    fam: Any,
    base: str,
    *,
    te_quant_mode: Optional[str],
    target: Any,
    components: Iterable[str] = TE_PREQUANT_COMPONENTS,
    standalone_component_bases: Optional[dict[str, str]] = None,
) -> dict[str, TePrequantSource]:
    """Pre-cast sources whose registered encoder base matches the selected base.

    A family match alone is insufficient for a custom pipeline. The hosted checkpoint was
    built from the family's registered base, so selecting it for another base would download
    the artifact before checkpoint metadata could reject it. Components loaded from their own
    standalone repos may map both sides of this comparison through
    ``standalone_component_bases``.

    A variant base whose encoder is a different model (``te_prequant_variant_repos``) resolves
    against that variant's rows and files only, never the family base's.

    An automatic pick (unset request) never swaps a hosted encoder into a load from a local folder: the folder name
    matching the upstream repo says nothing about the weights inside it, which may be a fine-tune. That load keeps
    the folder's own encoder, as it did before the family had an automatic default. An explicit scheme is unchanged.
    """
    auto_local = _auto_pick(te_quant_mode) and _is_local_base(base)
    fam = te_variant_family_view(fam, base)
    sources = te_prequant_sources(
        fam,
        te_quant_mode = te_quant_mode,
        target = target,
        components = components,
        base = base,
    )
    registered_base = str(getattr(fam, "base_repo", "") or "")
    standalone = standalone_component_bases or {}
    compatible: dict[str, TePrequantSource] = {}
    for component, source in sources.items():
        checkpoint_base = standalone.get(component) or registered_base
        selected_base = standalone.get(component) or base
        if auto_local and component not in standalone:
            continue
        if checkpoint_base and selected_base and te_base_equivalent(checkpoint_base, selected_base):
            if (
                getattr(fam, "name", None) == "qwen-image-2.1"
                and component == "text_encoder"
                and te_quant_mode == "int8"
                and _auto_pick(te_quant_mode)
            ):
                source = _prefer_cached_fp8(fam, base, target, source)
            compatible[component] = source
    staged = _CACHED_TE_PICK.get()
    if staged and "required" in staged and te_quant_mode:
        required = staged["required"]
        current = compatible.get("text_encoder")
        if (
            current is None
            or current.location != required.location
            or current.filename != required.filename
        ):
            raise _CachedEncoderUnavailable(
                "The cached text encoder no longer matches this load. Review the download options."
            )
        compatible["text_encoder"] = required
    return compatible


# Keep the staged file through assembly, even if the cache changes during the load.
_CACHED_TE_PICK: ContextVar[Optional[dict]] = ContextVar("unsloth_cached_te_pick", default = None)


@contextmanager
def cached_te_pick_scope():
    token = _CACHED_TE_PICK.set({})
    try:
        yield
    finally:
        _CACHED_TE_PICK.reset(token)


def _te_snapshot_pin_enabled() -> bool:
    import os
    return (os.environ.get("UNSLOTH_QWEN_CACHED_TE_SNAPSHOT") or "1").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _prefer_cached_fp8(
    fam: Any, base: str, target: Any, preferred: TePrequantSource
) -> TePrequantSource:
    """Qwen-Image-2.1 renders lettering better with INT8. Keep it on a cold cache and when both are present."""
    fp8 = te_prequant_sources(
        fam, te_quant_mode = "fp8", target = target, components = ("text_encoder",), base = base
    ).get("text_encoder")
    if (
        fp8 is None
        or fp8.location != preferred.location
        or not te_candidate_is_readable(fp8.filename)
    ):
        return preferred
    staged = _CACHED_TE_PICK.get()
    if staged is not None and "automatic" in staged:
        return staged["automatic"]
    if _held_locally(preferred.location, preferred.filename, None):
        return preferred
    if _te_snapshot_pin_enabled() and te_candidate_is_readable(preferred.filename):
        int8_pick = _cached_qwen_encoder(preferred, base, "int8")
        if int8_pick is not None:
            if staged is not None:
                staged["automatic"] = int8_pick
            return int8_pick
    pick = _cached_qwen_encoder(fp8, base, "fp8")
    if pick is None:
        return preferred
    if staged is not None:
        staged["automatic"] = pick
    return pick


def _cached_qwen_encoder(
    source: TePrequantSource, base: str, scheme: str
) -> Optional[TePrequantSource]:
    import os

    pin = _te_snapshot_pin_enabled()
    path = _local_te_path(source.location, source.filename, pin)
    if path is None:
        return None
    from .prequant_safetensors import read_prequant_header

    # Check the registered safetensors header before omitting any weights from the download plan.
    header = read_prequant_header(path)
    if not _validate_checkpoint(header, scheme, "text_encoder", base, None, header_only = True):
        return None
    if header["metadata"].get("te_class") != "Qwen3VLForConditionalGeneration":
        return None
    try:
        from .diffusion_compat import _snapshot_revision
        return replace(
            source,
            fallback_filenames = (),
            cached_bytes = os.path.getsize(path),
            cached_snapshot_path = path if pin and _snapshot_revision(path) else None,
        )
    except OSError:
        return None


def require_cached_te_pick(fam: Any, base: str, target: Any, scheme: str) -> None:
    """Recheck a user-confirmed file before eviction and pin it again on the load thread."""
    if getattr(fam, "name", None) != "qwen-image-2.1" or _is_local_base(base):
        raise ValueError("The cached encoder choice does not apply to this model.")
    source = te_prequant_sources_for_base(
        fam, base, te_quant_mode = scheme, target = target, components = ("text_encoder",)
    ).get("text_encoder")
    pick = None
    if source is not None and te_candidate_is_readable(source.filename):
        pick = _cached_qwen_encoder(source, base, scheme)
    if pick is None:
        raise _CachedEncoderUnavailable(
            f"The selected {scheme.upper()} text encoder is no longer available in the cache. "
            "Review the download options and try again."
        )
    staged = _CACHED_TE_PICK.get()
    if staged is not None:
        staged["required"] = pick


def _is_local_base(base: Optional[str]) -> bool:
    """Whether ``base`` is a folder on disk rather than a Hub id (the loaders' own rule)."""
    if not base:
        return False
    try:
        from .diffusion_families import _is_local_path
        return bool(_is_local_path(str(base)))
    except Exception:  # noqa: BLE001
        return False


def te_variant_family_view(fam: Any, base: Optional[str]) -> Any:
    """``fam`` as seen by a load of ``base``: unchanged unless ``base`` is (equivalent to) a variant listed in the
    family's ``te_prequant_variant_repos``, in which case a copy whose ``base_repo`` is that variant and whose
    ``te_prequant_repos`` are that variant's rows. ``family_te_int8_convrot`` keys its variant table on the same base,
    so the copy can never resolve the family base's encoder for a variant that ships another model."""
    rows = getattr(fam, "te_prequant_variant_repos", ()) or ()
    if not rows or not base:
        return fam
    registered = str(getattr(fam, "base_repo", "") or "")
    if registered and te_base_equivalent(registered, base):
        return fam
    for variant in dict.fromkeys(str(row[0]) for row in rows if row):
        if te_base_equivalent(variant, base):
            import dataclasses
            import types

            own = tuple(tuple(row[1:]) for row in rows if row and str(row[0]) == variant)
            try:
                return dataclasses.replace(fam, base_repo = variant, te_prequant_repos = own)
            except Exception:  # noqa: BLE001 - not a dataclass: no pre-cast encoder rather than the wrong one
                return types.SimpleNamespace(
                    name = getattr(fam, "name", None), base_repo = variant, te_prequant_repos = own
                )
    return fam


# Config, shard index and tokenizer stay: the pre-cast loader meta-inits from the base config.
_TE_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pth", ".pt", ".msgpack", ".h5")


def is_prequant_covered_weight(rfilename: str, components: Iterable[str]) -> bool:
    """True when ``rfilename`` is a dense weight shard of one of ``components`` -- i.e. a file
    a pre-cast checkpoint makes unnecessary to download."""
    lowered = rfilename.lower()
    if not lowered.endswith(_TE_WEIGHT_SUFFIXES):
        return False
    return any(rfilename.startswith(f"{component}/") for component in components)


def load_prequant_text_encoder(
    base: str,
    component: str,
    source: TePrequantSource,
    *,
    dtype: Any,
    hf_token: Optional[str] = None,
    scheme: str = "fp8",
    logger: Any = None,
    config_subfolder: Optional[str] = None,
    config_overrides: Optional[dict] = None,
    local_files_only: bool = False,
    trim_lm_head: bool = False,
    failures: Optional[list] = None,
    config_source: Optional[str] = None,
    drop_vision: bool = False,
    on_host_memory_error: Optional[Any] = None,
) -> Optional[Any]:
    """Load the pre-cast text encoder described by ``source`` (on CPU, for pipeline
    assembly to place), with the layerwise upcast hooks already installed.

    Returns the encoder, or None on any problem (missing / mismatched / unreadable
    checkpoint) so the caller falls back to the dense download + cast. Best-effort:
    never raises for an unavailable artifact.

    ``config_subfolder`` overrides where the encoder config lives in ``base`` (default:
    the component name; "" means the repo root, for encoders assembled from a separate
    standalone repo like HiDream's Llama TE4). ``config_overrides`` sets config fields
    the pipeline's assembly normally passes to ``from_pretrained`` (forward-behaviour
    flags only; the state dict is unaffected by them).
    ``trim_lm_head`` builds the encoder without its untied ``lm_head`` and never reads that tensor
    (``diffusion_text_encoder_trim``). ``failures`` collects the error text of a load that raised.
    ``config_source`` is where the encoder config is read when it is not ``base``: the staged directory the
    pipeline itself assembles from, which a cache-only load may have resolved under another cache root. ``base``
    stays the canonical id the checkpoint is validated against. ``drop_vision`` builds the encoder without its vision
    tower and never reads the tower's tensors (``diffusion_te_vision``), for a family that never runs it.
    ``on_host_memory_error(exc)``: the error to raise instead on system-memory exhaustion, None for the usual fallback."""
    # The same read without the load-time tail skip, for a probe that does not confirm it (diffusion_te_preload).
    reload_whole = functools.partial(
        load_prequant_text_encoder,
        base,
        component,
        source,
        dtype = dtype,
        hf_token = hf_token,
        scheme = scheme,
        logger = logger,
        config_subfolder = config_subfolder,
        config_overrides = config_overrides,
        local_files_only = local_files_only,
        trim_lm_head = trim_lm_head,
        config_source = config_source,
        drop_vision = drop_vision,
    )
    try:
        if source.kind == "path" and not _local_prequant_path_allowed(source.location):
            _warn(
                logger,
                f"{scheme}:{component}:path",
                RuntimeError(
                    "request-supplied local pre-cast path refused; set "
                    f"{ALLOW_LOCAL_PREQUANT_PATH_ENV} to an allowlisted directory "
                    "containing trusted checkpoints to permit it",
                ),
            )
            return None

        import os

        from utils.hf_cache_settings import active_hf_hub_cache

        cache_dir = active_hf_hub_cache()
        path = _resolve_checkpoint_path(
            source,
            hf_token,
            cache_dir = cache_dir,
            local_files_only = local_files_only,
            logger = logger,
        )
        if path is None:
            return None

        import torch

        from .prequant_safetensors import is_safetensors_checkpoint, load_plain_prequant_safetensors

        # weights_only=True: no pickle runs; a torchao-subclass scheme needs a format bump and an allowlist.
        from .diffusion_text_encoder_trim import (
            LM_HEAD_KEY,
            class_trims_lm_head,
            config_ties_lm_head,
            trim_text_encoder,
        )

        from .diffusion_te_vision import (
            VISION_TOWER_PREFIXES,
            drop_vision_tower,
            is_vision_tower_key,
            vision_tower_skipped,
        )

        from .diffusion_te_preload import direct_build, tail_checkpoint_names

        te_class = None
        skip = ()
        tail: set = set()
        if is_safetensors_checkpoint(path):
            if trim_lm_head:
                te_class = _safetensors_te_class(path)
            skip = (LM_HEAD_KEY,) if trim_lm_head and class_trims_lm_head(te_class) else ()
            # Decoder layers past the deepest hidden state the family reads are never read (diffusion_te_preload).
            tail = _safetensors_tail_names(path, component)
            ckpt = load_plain_prequant_safetensors(
                path,
                skip_names = skip + tuple(sorted(tail)),
                skip_prefixes = VISION_TOWER_PREFIXES if drop_vision else (),
            )
        else:
            ckpt = torch.load(path, weights_only = True, map_location = "cpu")
            if drop_vision and isinstance(ckpt, dict) and isinstance(ckpt.get("state_dict"), dict):
                for key in [k for k in ckpt["state_dict"] if is_vision_tower_key(k)]:
                    del ckpt["state_dict"][key]
            if isinstance(ckpt, dict) and isinstance(ckpt.get("state_dict"), dict):
                tail = tail_checkpoint_names(list(ckpt["state_dict"]), None, component)
                for key in tail:
                    del ckpt["state_dict"][key]
        # By format tag: an int8 request accepts its fp8 fallback; an fp8 request never accepts an int8 file.
        file_scheme = (
            "int8"
            if isinstance(ckpt, dict) and ckpt.get("format") == TE_PREQUANT_FORMAT_INT8_CONVROT
            else "fp8"
        )
        if file_scheme != scheme and not (scheme == "int8" and file_scheme == "fp8"):
            _warn(logger, scheme, ValueError(f"checkpoint scheme {file_scheme!r} != {scheme!r}"))
            return None
        if not _validate_checkpoint(
            ckpt, file_scheme, getattr(source, "component", None) or component, base, logger
        ):
            return None
        state_dict = ckpt["state_dict"]
        te_class = (ckpt.get("metadata") or {}).get("te_class")
        trim = trim_lm_head and class_trims_lm_head(te_class)

        import transformers

        encoder_cls = getattr(transformers, str(te_class), None)
        if encoder_cls is None:
            _warn(
                logger,
                f"{scheme}:{component}",
                ValueError(f"checkpoint te_class {te_class!r} not found in transformers"),
            )
            return None
        subfolder = component if config_subfolder is None else config_subfolder
        config_kwargs: dict[str, Any] = {
            "token": hf_token,
            "cache_dir": cache_dir,
            "local_files_only": local_files_only,
        }
        if subfolder:
            config_kwargs["subfolder"] = subfolder
        from .diffusion_families import pinned_revision_kwargs

        config_from = config_source or base
        config = transformers.AutoConfig.from_pretrained(
            config_from, **config_kwargs, **pinned_revision_kwargs(config_from)
        )
        # Krea-2 configs (transformers 5.x) put rope under rope_parameters; the meta-init must match
        # the runtime loader's 4.x remap or the rebuilt encoder forwards with a broken rope.
        from .diffusion_krea2 import remap_rope_parameters

        remap_rope_parameters(getattr(config, "text_config", config))
        for key, value in (config_overrides or {}).items():
            setattr(config, key, value)
        if file_scheme == "int8":
            # The module skips its tail slots exactly when the checkpoint read above dropped their tensors.
            with direct_build(bool(tail)):
                encoder = _build_int8_convrot_encoder(
                    encoder_cls, config, state_dict, dtype = dtype, trim = trim, drop_vision = drop_vision
                )
            setattr(encoder, TE_PREQUANT_SCHEME_ATTR, "int8")
            _tag_weight_files(encoder, path)
            _tag_full_reload(encoder, reload_whole)
            if logger is not None:
                logger.info(
                    "diffusion.te_prequant: loaded %s int8 ConvRot weight-only checkpoint (%s)",
                    component,
                    path
                    if source.kind == "path"
                    else f"{source.location}/{os.path.basename(path)}",
                )
            return encoder
        if trim and config_ties_lm_head(config):
            # Tied: nothing to drop.
            trim = False
            if LM_HEAD_KEY in skip:
                state_dict[LM_HEAD_KEY] = _read_safetensors_tensor(path, LM_HEAD_KEY)
        if trim:
            state_dict.pop(LM_HEAD_KEY, None)
        from accelerate import init_empty_weights

        with init_empty_weights(), direct_build(bool(tail)):
            encoder = encoder_cls(config)
        if trim:
            trim_text_encoder(encoder)
        if drop_vision:
            drop_vision_tower(encoder)
        _fill_tied_aliases(encoder, state_dict)
        encoder.load_state_dict(state_dict, strict = True, assign = True)
        if _has_meta_tensors(encoder):
            # Non-persistent buffers stay on meta: rebuild on CPU, then re-assign cast weights.
            with vision_tower_skipped(drop_vision), direct_build(bool(tail)):
                encoder = encoder_cls(config)
            if trim:
                trim_text_encoder(encoder)
            if drop_vision:
                drop_vision_tower(encoder)
            encoder.load_state_dict(state_dict, strict = True, assign = True)
        # assign=True unties tied weights (e.g. Qwen3 lm_head); re-tie them.
        tie = getattr(encoder, "tie_weights", None)
        if callable(tie):
            tie()
        encoder.eval()

        # Install the runtime upcast hooks, else fp8 weights meet bf16 activations.
        from .diffusion_precision import _cast_fp8

        if dtype in (torch.float16, torch.float32) and _keeps_bf16_weights_mapped():
            # No bf16 here: fp8 and bf16 weights stay as stored and widen on the card, the rest converts now.
            from .diffusion_small_host import prepare_streamed_encoder_
            prepare_streamed_encoder_(encoder, dtype)
        else:

            class _Target:
                pass

            target = _Target()
            target.dtype = dtype
            _cast_fp8(encoder, target)
        setattr(encoder, TE_PREQUANT_SCHEME_ATTR, "fp8")
        _tag_weight_files(encoder, path)
        _tag_full_reload(encoder, reload_whole)
        if logger is not None:
            # The FILE's scheme, not the request's (an fp8 fallback used to log int8).
            logger.info(
                "diffusion.te_prequant: loaded %s fp8 checkpoint (%s)%s",
                component,
                path if source.kind == "path" else f"{source.location}/{os.path.basename(path)}",
                "; the int8 request took the fp8 file because the int8 ConvRot file is not available"
                if scheme == "int8"
                else "",
            )
        return encoder
    except Exception as exc:  # noqa: BLE001 - fall back to the dense download + cast
        _warn(logger, f"{scheme}:{component}:{source.kind}", exc)
        short = (
            on_host_memory_error(exc)
            if on_host_memory_error is not None and is_host_memory_error(exc)
            else None
        )
        if short is not None:
            raise short from exc
        if failures is not None:
            # text only: the exception's traceback would pin this frame's checkpoint through the fp8 retry
            failures.append(str(exc))
        return None


def supplied_component_pipe_kwargs(
    base: str,
    *,
    dtype: Any,
    hf_token: Optional[str] = None,
    local_files_only: bool = False,
    family: Optional[str] = None,
    logger: Any = None,
) -> dict[str, Any]:
    """Supplied modules by component; failures are never swallowed (no base fallback)."""
    from .diffusion_comfy_components import active_component_overrides, load_override_modules

    overrides = active_component_overrides()
    if overrides is None or not overrides.files:
        return {}
    from utils.hf_cache_settings import active_hf_hub_cache

    return load_override_modules(
        overrides,
        base = base,
        dtype = dtype,
        hf_token = hf_token,
        local_files_only = local_files_only,
        family = family,
        cache_dir = active_hf_hub_cache(),
        logger = logger if logger is not None else _module_logger(),
    )


def _module_logger() -> Any:
    try:
        from loggers import get_logger
        return get_logger(__name__)
    except Exception:  # noqa: BLE001
        return None


def te_prequant_pipe_kwargs(
    fam: Any,
    base: str,
    *,
    te_quant_mode: Optional[str],
    target: Any,
    dtype: Any,
    hf_token: Optional[str] = None,
    logger: Any = None,
    local_files_only: bool = False,
    dense_source: Optional[str] = None,
    config_source: Optional[str] = None,
    dense_twins: bool = False,
    on_host_memory_error: Optional[Any] = None,
) -> dict[str, Any]:
    supplied = supplied_component_pipe_kwargs(
        base,
        dtype = dtype,
        hf_token = hf_token,
        local_files_only = local_files_only,
        family = getattr(fam, "name", None),
        logger = logger,
    )
    injected = _te_prequant_pipe_kwargs(
        fam,
        base,
        te_quant_mode = te_quant_mode,
        target = target,
        dtype = dtype,
        hf_token = hf_token,
        logger = logger,
        local_files_only = local_files_only,
        skip_components = tuple(supplied),
        dense_source = dense_source,
        config_source = config_source,
        dense_twins = dense_twins,
        on_host_memory_error = on_host_memory_error,
    )
    injected.update(supplied)
    return injected


class _CachedEncoderUnavailable(RuntimeError):
    pass


def unless_full_size_cached(
    fam: Any,
    part: str,
    source: str,
    component: str,
    exc: BaseException,
    *,
    twins: bool = False,
) -> Optional[Exception]:
    """An ``on_host_memory_error``: the error when the full-size ``part`` would be downloaded, None when it is on disk."""
    if _dense_component_cached(source, component, twins = twins):
        return None
    return host_memory_load_error(fam, part, exc)


def _te_prequant_pipe_kwargs(
    fam: Any,
    base: str,
    *,
    te_quant_mode: Optional[str],
    target: Any,
    dtype: Any,
    hf_token: Optional[str] = None,
    logger: Any = None,
    local_files_only: bool = False,
    skip_components: tuple = (),
    dense_source: Optional[str] = None,
    config_source: Optional[str] = None,
    dense_twins: bool = False,
    on_host_memory_error: Optional[Any] = None,
) -> dict[str, Any]:
    """Gated like the runtime cast, so injection never engages where quantize_text_encoders would not."""
    unavailable: list[str] = []
    unbudgeted: list[str] = []
    built_failed: dict[str, str] = {}
    refusal: Optional[str] = None
    failures: list = []
    disk_full: dict[str, str] = {}
    cause = ""
    try:
        from .diffusion_precision import TE_QUANT_FP8, normalize_te_quant, te_quant_supported
        from .diffusion_te_vision import family_drops_vision_tower
        from .diffusion_text_encoder_trim import family_trims_lm_head

        with _cache_only_scope(local_files_only):
            sources = te_prequant_sources_for_base(
                fam,
                base,
                te_quant_mode = te_quant_mode,
                target = target,
            )
        # Non-empty only for a hosted scheme (see te_prequant_sources' gate).
        mode = normalize_te_quant(te_quant_mode) or TE_QUANT_FP8
        injected: dict[str, Any] = {}
        for component, source in sources.items():
            if component in skip_components:
                continue
            failures.clear()
            short = on_host_memory_error or functools.partial(
                unless_full_size_cached,
                fam,
                "text encoder",
                dense_source or base,
                component,
                twins = dense_twins,
            )
            trim = component == "text_encoder" and family_trims_lm_head(getattr(fam, "name", None))
            drop_vision = component == "text_encoder" and family_drops_vision_tower(
                getattr(fam, "name", None)
            )
            encoder = load_prequant_text_encoder(
                base,
                component,
                source,
                dtype = dtype,
                hf_token = hf_token,
                scheme = "fp8"
                if getattr(source, "cached_bytes", 0) and _is_fp8_te_name(source.filename)
                else mode,
                logger = logger,
                local_files_only = local_files_only,
                trim_lm_head = trim,
                failures = failures,
                config_source = config_source,
                drop_vision = drop_vision,
                on_host_memory_error = short,
            )
            fp8_names = tuple(
                n for n in te_candidate_filenames(source) if n != getattr(source, "filename", None)
            )
            if (
                encoder is None
                and mode == "int8"
                and not _picked_automatically(te_quant_mode)
                and source.kind == "repo"
                and fp8_names
                and te_quant_supported(target, TE_QUANT_FP8)
                and _held_locally(source.location, source.filename, hf_token)
            ):
                # The int8 file resolved but was refused: the plan dropped the dense shards, so take the fp8 names.
                encoder = load_prequant_text_encoder(
                    base,
                    component,
                    replace(
                        source,
                        filename = fp8_names[0],
                        fallback_filenames = fp8_names[1:],
                    ),
                    dtype = dtype,
                    hf_token = hf_token,
                    scheme = TE_QUANT_FP8,
                    logger = logger,
                    local_files_only = local_files_only,
                    trim_lm_head = trim,
                    failures = failures,
                    config_source = config_source,
                    drop_vision = drop_vision,
                    on_host_memory_error = short,
                )
            if encoder is None and getattr(source, "cached_bytes", 0):
                # The staged file disappeared or failed to build. Never start a second download.
                raise _CachedEncoderUnavailable(
                    f"The cached text encoder {source.filename} is missing or unreadable. "
                    "Review the download options and try again."
                )
            if (
                encoder is None
                and _picked_automatically(te_quant_mode)
                and te_prequant_sources_confirmed(
                    {component: source}, local_files_only = local_files_only
                )
            ):
                # The file is there but did not build: the plan priced it, not the dense encoder.
                built_failed[component] = getattr(source, "filename", None) or str(source.location)
            if encoder is None and failures:
                full = disk_full_detail(
                    failures[-1],
                    source,
                    hf_token,
                    downloading = not local_files_only
                    and source.kind == "repo"
                    and not _held_locally(source.location, source.filename, hf_token),
                    local_files_only = local_files_only,
                )
                if full is not None:
                    disk_full[component] = full
            if encoder is not None:
                injected[component] = encoder
            elif int8_convrot_te_runs_on(target):
                # The MPS plan priced this checkpoint, not the dense shards beside it.
                unbudgeted.append(component)
                cause = f" ({failures[-1]})" if failures else cause
            elif (dense_source or component in built_failed) and not _dense_component_cached(
                dense_source or base, component, twins = dense_twins
            ):
                # Online too for a confirmed automatic file that did not build: the plan left the dense shards out and
                # priced the file, so fetching the dense encoder now would overrun it.
                unavailable.append(component)
                cause = f" ({failures[-1]})" if failures else cause
        if not unavailable and not unbudgeted:
            full = {c: disk_full[c] for c in built_failed if c in disk_full}
            if full:
                note = (
                    f"the {mode} text encoder {', '.join(built_failed[c] for c in full)} could not be downloaded: "
                    f"not enough disk space ({'; '.join(full.values())}); the cached dense encoder loaded instead. "
                    "Free up disk space and load again to use it"
                )
                _record_te_fallback_note(note)
                if logger is not None:
                    logger.warning("diffusion.te_prequant: for %s, %s", base, note)
            elif built_failed and logger is not None:
                # Dense cached off MPS is in the plan, which priced max(file, scanned dense).
                logger.warning(
                    "diffusion.te_prequant: automatic %s %s for %s is present but could not be loaded%s; loading the "
                    "cached dense encoder, which the memory plan covered",
                    mode,
                    ", ".join(built_failed.values()),
                    base,
                    cause,
                )
            return injected
        uncovered = [c for c in unbudgeted + unavailable if c in built_failed]
        if uncovered:
            # A confirmed automatic file that fails to build: the memory plan was sized for it (te_prequant_budget_scale,
            # _precast_text_encoder_mib), and the dense encoder is not covered (not cached, or MPS, where the plan never
            # takes the dense shards). Loading it anyway would overrun the plan after the resident model was evicted.
            names = ", ".join(f"{built_failed[c]} ({c})" for c in uncovered)
            full = [disk_full[c] for c in uncovered if c in disk_full]
            refusal = (
                (
                    f"The hosted pre-quantized text encoder {names} for {base} could not be downloaded: not enough "
                    f"disk space ({'; '.join(full)}). This load was sized for it, so the larger dense encoder is not "
                    "loaded in its place. Free up disk space and load again, or set Text encoder precision to Dense "
                    "(bf16) to load the dense encoder instead."
                )
                if full
                else (
                    f"The hosted pre-quantized text encoder {names} for {base} is present but could not be "
                    f"loaded{cause}. This load was sized for it, so the larger dense encoder is not loaded in its "
                    "place. Set Text encoder precision to Dense (bf16) to load the dense encoder instead, or delete "
                    "the cached file so it is downloaded again."
                )
            )
        elif _picked_automatically(te_quant_mode) and _fetch_dense_components(
            dense_source or base,
            unavailable + unbudgeted,
            hf_token = hf_token,
            local_files_only = local_files_only,
            logger = logger,
            twins = dense_twins,
        ):
            # Nobody asked for this scheme: the dense encoder loads in its place rather than failing the load.
            full = [disk_full[c] for c in unbudgeted + unavailable if c in disk_full]
            if full:
                _record_te_fallback_note(
                    f"the {mode} text encoder could not be downloaded: not enough disk space ({'; '.join(full)}); "
                    "the dense encoder loaded instead"
                )
            if logger is not None:
                logger.warning(
                    "diffusion.te_prequant: automatic %s %s for %s could not be loaded%s; loading the dense encoder",
                    mode,
                    ", ".join(unbudgeted + unavailable),
                    base,
                    cause,
                )
            return injected
    except (_CachedEncoderUnavailable, HostMemoryLoadError):
        raise
    except Exception as exc:  # noqa: BLE001 - injection is an optimisation, never a blocker
        _warn(logger, "pipe_kwargs", exc)
        return {}
    if refusal is not None:
        raise RuntimeError(refusal)
    full = [disk_full[c] for c in unbudgeted + unavailable if c in disk_full]
    if full:
        raise RuntimeError(
            f"The pre-quantized {', '.join(unbudgeted + unavailable)} for {base} could not be downloaded: not "
            f"enough disk space ({'; '.join(full)}). Free up disk space and load again."
        )
    if unbudgeted:
        raise RuntimeError(
            f"The pre-quantized {', '.join(unbudgeted)} for {base} could not be loaded{cause}. The "
            "memory check sized this load for it, so the larger dense encoder is not loaded in its "
            "place. Set Text encoder precision to Dense (bf16) to load the dense encoder instead."
        )
    raise RuntimeError(
        f"The pre-quantized {', '.join(unavailable)} for {base} could not be loaded{cause}. Its dense "
        "weights were not downloaded because the pre-quantized copy replaces them. If memory ran out "
        "(os error 1455 means the Windows page file is too small), close other apps or enlarge the page "
        "file and load again, or set Text encoder precision to Dense (bf16)."
    )


def _fetch_dense_components(
    source: str,
    components: list,
    *,
    hf_token: Optional[str],
    local_files_only: bool,
    logger: Any = None,
    twins: bool = False,
) -> bool:
    """Bring the dense shards of ``components`` the plan left out back into ``source`` (a Hub cache snapshot or repo
    id) so assembly can load them. True when there is nothing to fetch or the fetch worked; False offline, for a local
    folder that is not a cache snapshot, or on any failure."""
    if not components:
        return True
    try:
        if all(_dense_component_cached(source, c, twins = twins) for c in components):
            return True
    except Exception:  # noqa: BLE001 - unknown: try the fetch
        pass
    if local_files_only:
        return False
    try:
        import os

        from huggingface_hub import snapshot_download

        from utils.hf_cache_settings import active_hf_hub_cache

        repo_id, revision, cache_dir = source, None, active_hf_hub_cache()
        if os.path.isdir(str(source)):
            parts = os.path.normpath(str(source)).split(os.sep)
            if len(parts) < 3 or parts[-2] != "snapshots" or not parts[-3].startswith("models--"):
                return False
            repo_id = parts[-3][len("models--") :].replace("--", "/")
            # Same snapshot: cache root (secondary included) and revision, not a new snapshot.
            revision, cache_dir = parts[-1], os.sep.join(parts[:-3]) or os.sep
        fetched = snapshot_download(
            repo_id,
            allow_patterns = [f"{c}/*" for c in components],
            ignore_patterns = _dense_component_pickles(
                repo_id, components, revision, hf_token, cache_dir
            ),
            token = hf_token,
            cache_dir = cache_dir,
            revision = revision,
        )
        if revision is not None and os.path.realpath(str(fetched)) != os.path.realpath(str(source)):
            return False
        return True
    except Exception as exc:  # noqa: BLE001 - the strict refusal below still explains the load
        _warn(logger, "dense_fallback_fetch", exc)
        return False


def _dense_component_pickles(
    repo_id: str,
    components: list,
    revision: Optional[str],
    hf_token: Optional[str],
    cache_dir: Optional[str] = None,
) -> list:
    """Ignore patterns: .pt/.pth/.ckpt/.pkl always; .bin when safetensors are listed, except cached
    .bin matching the Hub sha256 (uncached safetensors skipped); no listing: pickles only."""
    from .diffusers_safetensors import (
        _is_model_safetensors,
        pipeline_pickle_files,
        verified_bin_components,
    )

    patterns = [
        f"{c}/*{suffix}"
        for c in components
        for suffix in (".pt", ".pth", ".ckpt", ".pkl", ".pickle")
    ]
    try:
        from huggingface_hub import HfApi
        names = HfApi().list_repo_files(repo_id, revision = revision, token = hf_token)
    except Exception:  # noqa: BLE001 - no listing: the .bin of a component without safetensors must stay fetchable
        return patterns
    reused: set = set()
    try:
        import os

        from huggingface_hub import try_to_load_from_cache

        hit = try_to_load_from_cache(
            repo_id, "model_index.json", cache_dir = cache_dir, revision = revision
        )
        if isinstance(hit, str):
            reused = verified_bin_components(
                os.path.dirname(hit), components, token = hf_token, revision = revision
            )
    except Exception:  # noqa: BLE001 - unverified: safetensors stays first
        reused = set()
    wanted = tuple(f"{c}/" for c in components)
    for n in pipeline_pickle_files(list(names) + ["model_index.json"]):
        if n.startswith(wanted) and n.split("/", 1)[0] not in reused:
            patterns.append(n)
    for n in names:
        if n.split("/", 1)[0] in reused and (
            _is_model_safetensors(n) or n.endswith(".safetensors.index.json")
        ):
            patterns.append(n)
    return patterns


def _cached_pick_path(source: TePrequantSource) -> Optional[str]:
    import os

    path = getattr(source, "cached_snapshot_path", None)
    if path is None:
        return _local_te_path(source.location, source.filename)
    # A removed or truncated entry must fail closed, even if main now has a namesake.
    try:
        if os.path.isfile(path) and os.path.getsize(path) == source.cached_bytes:
            return path
    except OSError:
        pass
    return None


def _held_locally(repo_id: str, name: Optional[str], hf_token: Optional[str]) -> bool:
    return _local_te_path(repo_id, name) is not None


def _local_te_path(
    repo_id: str,
    name: Optional[str],
    allow_older_snapshots: bool = False,
) -> Optional[str]:
    """Look in the operator's mirror, then the live and import-time Hub caches, without network access."""
    try:
        mirrored = te_prequant_mirror_path(repo_id, name)
        if mirrored is not None:
            return mirrored
        from utils.hf_cache_settings import active_hf_hub_cache

        from .diffusion_compat import _cached_hub_snapshot_file
        from .diffusion_prequant import _cached_in_root

        source = TePrequantSource(kind = "repo", location = repo_id, filename = name)
        roots = tuple(dict.fromkeys((active_hf_hub_cache(), None)))
        for root in roots:
            path = _cached_in_root(source, root, name)
            if path is not None:
                return path
        if allow_older_snapshots and _te_snapshot_pin_enabled():
            for root in roots:
                path = _cached_hub_snapshot_file(repo_id, name, root, allow_older_snapshots = True)
                if path is not None:
                    return path
    except Exception:  # noqa: BLE001 - not cached, or unanswerable
        pass
    return None


def _dense_component_cached(
    source: str,
    component: str,
    *,
    twins: bool = False,
) -> bool:
    from .media_locality import _component_present, _hosted_component_cached

    if twins:
        try:
            from .diffusion_dense_twins import dense_twin_folder
            if dense_twin_folder(source, component) is not None:
                return True
        except Exception:  # noqa: BLE001
            pass

    if _hosted_component_cached(source, component, "", ""):
        return True
    import os

    if os.path.isdir(str(source)):
        return False
    try:
        from pathlib import Path

        from huggingface_hub import constants

        repo_dir = Path(constants.HF_HUB_CACHE) / f"models--{str(source).replace('/', '--')}"
        ref = (repo_dir / "refs" / "main").read_text(encoding = "utf-8").strip()
        snapshot = repo_dir / "snapshots" / ref
        return bool(ref) and snapshot.is_dir() and _component_present(snapshot / component)
    except Exception:  # noqa: BLE001 - not cached there
        return False


def _keeps_bf16_weights_mapped() -> bool:
    """Widening a float32 encoder's bf16 weights at load doubles them in host RAM (MOSS-Image: 6 GB), so on CUDA they
    stay memory-mapped and widen on the card per call."""
    import torch
    return torch.cuda.is_available()


def _build_int8_convrot_encoder(
    encoder_cls: Any,
    config: Any,
    state_dict: dict,
    *,
    dtype: Any,
    trim: bool,
    drop_vision: bool = False,
) -> Any:
    """Every Linear with a ``<name>.weight_scale`` becomes MiniMax-H3's ``Int8ConvRotLinear``, the rest loads dense in
    ``dtype``. Plain tensors, so ``Module.to()`` and group offloading work. Raises on any mismatch. ``drop_vision``
    builds no vision tower; ``state_dict`` must then carry none of its tensors."""
    import torch
    from accelerate import init_empty_weights

    from .diffusion_text_encoder_trim import (
        LM_HEAD_KEY,
        _no_logits_head_class,
        config_ties_lm_head,
        is_trimmed,
        trim_text_encoder,
    )
    from .video_minimax_h3_te import (
        H3_TE_CONVROT_GROUP,
        _int8_convrot_linear_class,
        _meta_tensor_names,
        _validate_comfy_quant,
    )

    if LM_HEAD_KEY in state_dict:
        raise ValueError("the int8 ConvRot encoder unexpectedly carries an lm_head")
    scale_suffix, quant_suffix = ".weight_scale", ".comfy_quant"
    quantized = sorted(k[: -len(scale_suffix)] for k in state_dict if k.endswith(scale_suffix))
    if not quantized:
        raise ValueError("no int8 ConvRot projections in this checkpoint")
    # include_buffers=False: rotary inv_freq buffers are built for real; parameters arrive via assign=True.
    from .diffusion_te_vision import drop_vision_tower, vision_tower_skipped

    with init_empty_weights(include_buffers = False), vision_tower_skipped(drop_vision):
        encoder = encoder_cls(config)
    if drop_vision:
        drop_vision_tower(encoder)
    # An encoder-only class (UMT5EncoderModel) has no head at all; one that has a head needs the trim, as the file
    # carries no lm_head and a kept one would load random.
    if getattr(encoder, "lm_head", None) is not None and not trim:
        raise ValueError("the int8 ConvRot encoder carries no lm_head and needs the lm_head trim")
    if trim:
        trim_text_encoder(encoder)
    if (
        getattr(encoder, "lm_head", None) is not None
        and not is_trimmed(encoder)
        and config_ties_lm_head(config)
    ):
        # Hidden states only, so drop the tied head: a meta head would fail the strict load.
        head = encoder.lm_head
        encoder.lm_head = _no_logits_head_class()(head.in_features, head.out_features)
    linear_cls = _int8_convrot_linear_class()
    for prefix in quantized:
        blob = state_dict.pop(prefix + quant_suffix, None)
        if blob is None:
            raise ValueError(f"{prefix}: quantized weight with no {quant_suffix} metadata")
        _validate_comfy_quant(blob, prefix)
        parent_path, _, leaf = prefix.rpartition(".")
        parent = encoder.get_submodule(parent_path)
        existing = getattr(parent, leaf)
        weight = state_dict[prefix + ".weight"]
        if not isinstance(existing, torch.nn.Linear) or weight.dtype != torch.int8:
            raise ValueError(f"{prefix}: not an int8 weight for a Linear")
        if (existing.out_features, existing.in_features) != tuple(weight.shape):
            raise ValueError(
                f"{prefix}: checkpoint shape {tuple(weight.shape)} != model "
                f"{(existing.out_features, existing.in_features)}"
            )
        setattr(
            parent,
            leaf,
            linear_cls(
                existing.in_features,
                existing.out_features,
                bias = (prefix + ".bias") in state_dict,
                group_size = H3_TE_CONVROT_GROUP,
            ),
        )
    if any(k.endswith(quant_suffix) for k in state_dict):
        raise ValueError("quant metadata for a projection with no scale")
    # The encoder's own fp32-kept modules (T5's ``wo``, which overflows in low precision): a float32 tensor stored for
    # one stays float32, as from_pretrained keeps it.
    keep_fp32 = tuple(str(m) for m in (getattr(encoder, "_keep_in_fp32_modules", None) or ()))

    def _kept_fp32(key: str) -> bool:
        return any(token in key.split(".") for token in keep_fp32)

    # Storage dtypes stay (int8 payload, float32 scales); every dense float tensor follows the compute dtype.
    stream = dtype is torch.float32 and not keep_fp32 and _keeps_bf16_weights_mapped()
    for key, tensor in list(state_dict.items()):
        if (
            tensor.is_floating_point()
            and not key.endswith(scale_suffix)
            and dtype is not None
            and not stream
            and tensor.dtype != dtype
            and not (tensor.dtype == torch.float32 and _kept_fp32(key))
        ):
            state_dict[key] = tensor.to(dtype)
    # Dense block Linears would overrun the budget; fp32-kept modules (UMT5 wo) stay dense.
    dense = [
        n
        for n, m in encoder.named_modules()
        if isinstance(m, torch.nn.Linear) and TE_INT8_CONVROT_LINEAR.search(n) and not _kept_fp32(n)
    ]
    if dense:
        raise ValueError(
            f"{len(dense)} decoder projection(s) are not quantized in this artifact, e.g. {sorted(dense)[0]}"
        )
    _fill_tied_aliases(encoder, state_dict)
    encoder.load_state_dict(state_dict, strict = True, assign = True)
    if dtype is torch.float16:
        for module in encoder.modules():
            if isinstance(module, linear_cls):
                module.scale_weight_first = True
    # assign=True gives a tied pair separate tensors; re-tie a headless encoder (T5 / UMT5's encoder.embed_tokens ->
    # shared), as the fp8 path does. One with a (trimmed) head is left as loaded: its head is a stand-in with no weight
    # to tie.
    tie = getattr(encoder, "tie_weights", None)
    if callable(tie) and getattr(encoder, "lm_head", None) is None:
        tie()
    stranded = _meta_tensor_names(encoder)
    if stranded:
        raise ValueError(f"{len(stranded)} tensor(s) still on the meta device, e.g. {stranded[0]}")
    encoder.requires_grad_(False)
    encoder.eval()
    if stream:
        from .diffusion_small_host import prepare_streamed_encoder_
        prepare_streamed_encoder_(encoder, dtype)
    return encoder


def _safetensors_tail_names(path: str, component: str) -> set:
    """Dead-tail tensor names of a single-file encoder, from its header alone; empty outside a load-time skip scope."""
    from .diffusion_te_preload import family_read_depth, tail_checkpoint_names, _active

    frame = _active()
    if frame is None or family_read_depth(frame.get("family"), component) is None:
        return set()
    from safetensors import safe_open

    with safe_open(path, framework = "pt", device = "cpu") as handle:
        names = list(handle.keys())
    return tail_checkpoint_names(names, None, component)


def _tag_full_reload(encoder: Any, reload_whole: Any) -> None:
    from .diffusion_te_preload import RELOAD_ATTR, preloaded, suspended

    if preloaded(encoder) is None:
        return

    def reload() -> Any:
        with suspended():
            return reload_whole()

    setattr(encoder, RELOAD_ATTR, reload)


def _tag_weight_files(encoder: Any, path: Any) -> None:
    """Record the source file so a release reloads matching tensors from it instead of snapshotting."""
    from . import page_read_ahead

    page_read_ahead.note((path,))
    from .diffusion_te_release import WEIGHT_FILES_ATTR

    if str(path).endswith(".safetensors"):
        setattr(encoder, WEIGHT_FILES_ATTR, (str(path),))


def _fill_tied_aliases(encoder: Any, state_dict: dict) -> None:
    """Give a key the file leaves out because the model ties it to another one the source of that tie.

    A tied embedding is one tensor under two names (UMT5's ``encoder.embed_tokens.weight`` is ``shared.weight``), and a
    file that stores it once (the dense shards themselves, an int8 build, a converter run with --drop-tied-copies)
    would otherwise fail the strict load. Only ties the MODEL declares: transformers 5's ``_tied_weights_keys`` map,
    or one parameter registered under two names (4.x shares the module). ``lm_head`` ties are left alone, because
    whether a head is tied depends on the config and the callers handle it themselves."""
    pairs: list = []
    tied = getattr(encoder, "_tied_weights_keys", None)
    if isinstance(tied, dict):
        pairs.extend((str(t), str(s)) for t, s in tied.items())
    try:
        names: dict = {}
        for name, param in encoder.named_parameters(remove_duplicate = False):
            names.setdefault(id(param), []).append(name)
        for group in names.values():
            pairs.extend((t, s) for t in group for s in group if t != s)
    except Exception:  # noqa: BLE001 - no parameter walk, no shared-module ties to fill
        pass
    for target, source in pairs:
        if target.endswith("lm_head.weight"):
            continue
        if target not in state_dict and source in state_dict:
            state_dict[target] = state_dict[source]


def _safetensors_te_class(path: str) -> Optional[str]:
    try:
        import json

        from safetensors import safe_open

        from .prequant_safetensors import UNSLOTH_METADATA_KEY

        with safe_open(path, framework = "pt", device = "cpu") as handle:
            raw = handle.metadata() or {}
        metadata = json.loads(raw.get(UNSLOTH_METADATA_KEY) or "{}")
        value = metadata.get("te_class") if isinstance(metadata, dict) else None
        return str(value) if value else None
    except Exception:  # noqa: BLE001 - unreadable header: read every tensor, trim after
        return None


def _read_safetensors_tensor(path: str, name: str) -> Any:
    from safetensors import safe_open
    with safe_open(path, framework = "pt", device = "cpu") as handle:
        return handle.get_tensor(name)


def _resolve_checkpoint_path(
    source: TePrequantSource,
    hf_token: Optional[str],
    *,
    cache_dir: str,
    local_files_only: bool = False,
    logger: Any = None,
) -> Optional[str]:
    """The local file path for ``source``, downloading from the Hub if needed; None if absent."""
    if source.kind == "path":
        import os
        expanded = os.path.expanduser(source.location)
        return expanded if os.path.isfile(expanded) else None
    if source.kind == "repo":
        if getattr(source, "cached_bytes", 0):
            return _cached_pick_path(source)
        from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

        # Online only a real 404 advances: LocalEntryNotFoundError subclasses EntryNotFoundError
        # and also means an unreachable Hub. Offline, a cache miss is the only verdict.
        miss = (
            (EntryNotFoundError, LocalEntryNotFoundError)
            if local_files_only
            else (EntryNotFoundError,)
        )
        names = [n for n in te_candidate_filenames(source) if te_candidate_is_readable(n)]
        # Mirror for every name before the Hub for any, so the order is the same with or without one.
        for name in names:
            mirrored = te_prequant_mirror_path(source.location, name)
            if mirrored is not None:
                return mirrored
        last: Optional[Exception] = None
        from .diffusion_prequant import _first_mirrored

        # The operator's mirror answers before the Hub is asked for any name (and so also offline).
        mirrored = _first_mirrored(source.location, names, te_candidate_is_readable)
        if mirrored is not None:
            return mirrored
        from .diffusion_prequant import prefer_cached_pickle_twins

        names = prefer_cached_pickle_twins(
            source.location,
            names,
            readable = te_candidate_is_readable,
            cache_dir = cache_dir,
            logger = logger,
            roots = tuple(dict.fromkeys((cache_dir, None))),  # what _download_checkpoint_name reuses
        )
        from .diffusion_prequant import _download_checkpoint_name, explain_container_choice

        for index, name in enumerate(names):
            try:
                path = _download_checkpoint_name(
                    source,
                    name,
                    hf_token,
                    cache_dir,
                    propagate_missing = index < len(names) - 1,
                    local_files_only = local_files_only,
                )
                explain_container_choice(
                    source.location,
                    name,
                    te_candidate_filenames(source),
                    names,
                    readable = te_candidate_is_readable,
                    logger = logger,
                )
                return path
            except LocalEntryNotFoundError:
                # Hub unreachable: take a later name already cached, else re-raise.
                if not local_files_only:
                    unreachable = sys.exc_info()[1]
                    for cached_name in names[names.index(name) + 1 :]:
                        try:
                            # Both cache roots, as for any other name.
                            return _download_checkpoint_name(
                                source,
                                cached_name,
                                hf_token,
                                cache_dir,
                                propagate_missing = False,
                                local_files_only = True,
                            )
                        except (EntryNotFoundError, LocalEntryNotFoundError):
                            continue
                    raise unreachable
                last = sys.exc_info()[1]
                continue
            except miss as exc:
                # Name not in repo: try the next; anything else (auth, corrupt cache) surfaces as itself.
                last = exc
                continue
        if last is not None:
            raise last
    return None


def _validate_checkpoint(
    ckpt: Any,
    scheme: str,
    component: str,
    base: str,
    logger: Any,
    *,
    header_only: bool = False,
) -> bool:
    """Checks format, scheme, component and base only; torch and transformers versions are not enforced."""
    expected_format = TE_PREQUANT_FORMAT_INT8_CONVROT if scheme == "int8" else TE_PREQUANT_FORMAT
    if not isinstance(ckpt, dict) or ckpt.get("format") != expected_format:
        _warn(logger, scheme, ValueError("unrecognised pre-cast text-encoder checkpoint format"))
        return False
    if not header_only and "state_dict" not in ckpt:
        _warn(logger, scheme, ValueError("pre-cast checkpoint has no state_dict"))
        return False
    meta = ckpt.get("metadata") or {}
    if meta.get("scheme") != scheme:
        _warn(logger, scheme, ValueError(f"checkpoint scheme {meta.get('scheme')!r} != {scheme!r}"))
        return False
    if meta.get("component") != component:
        _warn(
            logger,
            scheme,
            ValueError(f"checkpoint component {meta.get('component')!r} != {component!r}"),
        )
        return False
    ckpt_base = meta.get("base_model_id")
    if base:
        # Builder always records base_model_id; refuse one that omits it (wrong-base keys load).
        if not isinstance(ckpt_base, str) or not ckpt_base:
            _warn(
                logger,
                scheme,
                ValueError(
                    f"checkpoint metadata missing base_model_id; refusing for base {base!r}"
                ),
            )
            return False
        if not te_base_equivalent(ckpt_base, base):
            _warn(logger, scheme, ValueError(f"checkpoint base {ckpt_base!r} != {base!r}"))
            return False
    return True


def te_prequant_unmirrored(
    repo_id: Optional[str], files: list[tuple[str, int]]
) -> list[tuple[str, int]]:
    """``files`` minus those a configured mirror serves: the loader reads those in place, never from the Hub."""
    return [(name, size) for name, size in files if te_prequant_mirror_path(repo_id, name) is None]


def te_prequant_hub_files(
    sources: dict[str, "TePrequantSource"],
    api: Any,
    logger: Any = None,
) -> dict[str, list[tuple[str, int]]]:
    """Only components listed here may drop dense weights; a missing artifact keeps its dense encoder."""
    found: dict[str, list[tuple[str, int]]] = {}
    for component, source in sources.items():
        if getattr(source, "kind", None) != "repo" or not getattr(source, "filename", None):
            continue
        if getattr(source, "cached_bytes", 0):
            found[component] = [(source.filename, source.cached_bytes)]
            continue
        mirrored = next(
            (
                (name, te_prequant_mirror_path(source.location, name))
                for name in te_candidate_filenames(source)
                if te_candidate_is_readable(name)
                and te_prequant_mirror_path(source.location, name) is not None
            ),
            None,
        )
        if mirrored is not None:
            import os
            found[component] = [(mirrored[0], os.path.getsize(mirrored[1]))]
            continue
        try:
            from .hub_reachability import always_asked

            # Picks the encoder: always asked, only bounded.
            info = always_asked(api).model_info(source.location, files_metadata = True)
        except Exception as exc:  # noqa: BLE001 -- unavailable pre-cast means the dense encoder
            _warn(logger, f"hub_files:{source.location}", exc)
            continue
        siblings = {s.rfilename: s for s in (info.siblings or [])}
        from .diffusion_prequant import prefer_cached_pickle_twins

        ordered = prefer_cached_pickle_twins(
            source.location, te_candidate_filenames(source), readable = te_candidate_is_readable
        )
        for name in ordered:
            if name in siblings and te_candidate_is_readable(name):
                sibling = siblings[name]
                found[component] = [(name, int(getattr(sibling, "size", 0) or 0))]
                staged = _CACHED_TE_PICK.get()
                if staged is not None:
                    staged.setdefault("listings", {})[(source.location, name)] = (
                        getattr(info, "sha", None),
                        sibling,
                    )
                break
    return found


def reuse_hosted_encoder_files(
    files: Iterable[tuple[str, str, int]], cache_dir: str, cancel: Any
) -> None:
    """Before a Hub read advances main, verify unchanged encoder bytes in regular-file caches (best-effort)."""
    listings = (_CACHED_TE_PICK.get() or {}).get("listings")
    if not listings:
        return
    try:
        import os
        from pathlib import Path

        if os.environ.get("UNSLOTH_DIFFUSION_REUSE_TE_SNAPSHOT", "1") == "0":
            return
        from huggingface_hub import constants
        from huggingface_hub.file_download import are_symlinks_supported
        from hub.utils.download_manifest import ExpectedFile
        from hub.utils.download_registry import incomplete_blob_hashes
        from hub.utils.gguf_plan import sibling_sha256
        from hub.utils.snapshot_reuse import cached_ref_commit, reuse_unchanged_snapshot_files

        root = Path(cache_dir)
        if root != Path(constants.HF_HUB_CACHE):
            return
        for repo, name, size in files:
            if cancel.is_set():
                return
            revision, sibling = listings.get((repo, name), (None, None))
            if not revision or not size:
                continue
            previous = cached_ref_commit("model", repo, root)
            if not previous or previous == revision or are_symlinks_supported(root):
                continue
            reuse_unchanged_snapshot_files(
                "model",
                repo,
                revision,
                [ExpectedFile(name, size, sibling_sha256(sibling))],
                hub_cache = root,
                protected_blob_hashes = frozenset(
                    incomplete_blob_hashes("model", repo, active_only = True, root = root)
                ),
                cancel = cancel.is_set,
            )
    except Exception:  # noqa: BLE001
        return


def _has_meta_tensors(module: Any) -> bool:
    """True if any parameter or buffer is still on the meta device after loading."""
    from itertools import chain
    try:
        return any(
            getattr(t, "is_meta", False) for t in chain(module.parameters(), module.buffers())
        )
    except Exception:  # noqa: BLE001
        return False


_DISK_FULL_TEXT = re.compile(
    r"no space left on device|\[errno 28\]|os error 28|disk quota exceeded|\[errno 122\]|"
    r"not enough space on the disk|\[winerror 112\]|os error 112",
    re.I,
)
_TE_FALLBACK_NOTES: list = []


def _record_te_fallback_note(note: str) -> None:
    _TE_FALLBACK_NOTES.append(note)


def take_te_fallback_notes() -> list:
    notes = list(_TE_FALLBACK_NOTES)
    del _TE_FALLBACK_NOTES[:]
    return notes


def disk_full_detail(
    failure: Any,
    source: Any,
    hf_token: Optional[str] = None,
    *,
    downloading: bool = False,
    local_files_only: Optional[bool] = None,
) -> Optional[str]:
    """Note when ``failure`` is a full disk; ``downloading`` also counts short free space (hf_xet: "receiver dropped")."""
    matched = bool(_DISK_FULL_TEXT.search(str(failure or "")))
    if not matched and not downloading:
        return None
    if local_files_only is None:
        try:
            from .diffusion_prequant import _LOCAL_FILES_ONLY
            local_files_only = bool(_LOCAL_FILES_ONLY.get())
        except Exception:  # noqa: BLE001
            local_files_only = False
    need: Optional[int] = None
    if (
        not local_files_only
        and not _hub_offline()
        and getattr(source, "kind", None) == "repo"
        and getattr(source, "filename", None)
    ):
        try:
            from huggingface_hub import HfApi
            infos = HfApi().get_paths_info(
                str(source.location), [str(source.filename)], token = hf_token
            )
            if infos:
                need = int(getattr(infos[0], "size", 0) or 0) or None
        except Exception:  # noqa: BLE001
            need = None
    root: Optional[str] = None
    free: Optional[int] = None
    try:
        import os
        import shutil

        from utils.hf_cache_settings import active_hf_hub_cache

        root = str(active_hf_hub_cache())
        probe = root
        while probe and not os.path.isdir(probe) and os.path.dirname(probe) != probe:
            probe = os.path.dirname(probe)
        free = int(shutil.disk_usage(probe).free)
    except Exception:  # noqa: BLE001
        free = None
    if not matched and (need is None or free is None or free >= need):
        return None
    parts = []
    if need is not None:
        parts.append(f"the file needs {need / 1e9:.1f} GB")
    if free is not None:
        parts.append(f"{free / 1e9:.1f} GB is free in {root}")
    return ", ".join(parts) or "the disk is full"


def _warn(logger: Any, what: str, exc: Exception) -> None:
    if logger is not None:
        logger.warning("diffusion.te_prequant: %s failed: %s", what, exc)
