# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
#
# The sampling recipe below (canvas rule, packed [text | references | image] layout, rotary grid, reference noising,
# velocity-form Euler step, presentation of edit references, decode) is a port of the MiniMax-H3-Image Modular
# Diffusers blocks of huggingface/diffusers PR 15230 (Apache-2.0, commit in vendor/diffusers_minimax_h3_image_manifest.json),
# and the native-checkpoint key mapping follows that PR's scripts/convert_minimax_h3_to_diffusers.py.

"""MiniMax-H3-Image (33B DiT + Qwen3-VL-32B conditioner) in Studio's image backend.

Runs on today's pinned diffusers: the transformer and VAE classes come from diffusers when it ships them, else from
the vendored PR copy. The released checkpoint is in MiniMax's native layout, so the DiT and VAE are converted while
they stream off the safetensors shards, never as a second full copy. The sampler's timesteps are known at load, so every block's
AdaLN projection (13B of the 33B parameters) collapses to a lookup table over the timesteps a render can ask for
(the reference sampler's steps for 1 to 6 steps + the 0.999 reference level), interpolated from dense rows on a
uniform knot grid at load, so 20B parameters are left to quantize."""

from __future__ import annotations

import contextlib
import contextvars
import copy
import functools
import gc
import hashlib
import importlib.util
import inspect
import json
import math
import os
import sys
import time
import types
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from loggers import get_logger

from . import diffusion_minimax_h3_image_batch as h3_batch
from . import diffusion_minimax_h3_image_shared_encode as h3_shared_encode
from .windows_free_pages import make_room_for_load
from . import diffusion_minimax_h3_image_split as h3_split
from .diffusion_compiling import is_compiling as _thread_compiling
from .diffusion_fast_load import mapped_upload
from .stop_pacing import image_stop_enabled, stop_before_calls

logger = get_logger(__name__)

H3_IMAGE_FAMILY_NAME = "minimax-h3-image"
H3_IMAGE_BASE_REPO = "MiniMaxAI/MiniMax-H3-Image"
# The image release conditions on MiniMax-H3's text encoder without carrying it (model_index.json names this repo).
H3_IMAGE_TEXT_ENCODER_REPO = "MiniMaxAI/MiniMax-H3"
H3_IMAGE_PIPELINE_CLASS = "MiniMaxH3ImagePipeline"
H3_IMAGE_TRANSFORMER_CLASS = "MiniMaxH3ImageTransformer2DModel"
H3_IMAGE_NATIVE_TRANSFORMER_CLASS = "MiniMaxH3DiTModel"
H3_IMAGE_VAE_CLASS = "AutoencoderKLMiniMaxH3Image"
H3_IMAGE_NATIVE_VAE_CLASS = "MiniMaxH3ImageVAE"

# Model card / pdd_config.json: distilled to 6 steps with one output head each, no CFG, no negative prompt.
H3_IMAGE_STEPS = 6
H3_IMAGE_GUIDANCE = 1.0
H3_IMAGE_SIGMAS: tuple[float, ...] = (
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
)
# Each step uses the dt-weighted mean of the heads its sigma interval spans.
H3_IMAGE_MAX_STEPS = H3_IMAGE_STEPS
# Reference sampler: sigma linear in the grid index over 1000 timesteps, "simple" pick, t = 1 - timestep / 1000.
H3_IMAGE_SAMPLING_TIMESTEPS = 1000
H3_IMAGE_TIMESTEP_MULTIPLIER = 1000.0
H3_IMAGE_ADALN_KNOTS = 1025
# Opt-in floor (min_generation_area=): a smaller request renders on this area, then resizes back.
H3_IMAGE_MIN_GENERATION_AREA = 2048 * 2048
H3_IMAGE_MIN_GENERATION_AREA_RANGE = (1024, 4096 * 4096)
# Kept for callers that pass max_sequence_length; the prompt is not truncated (the reference implementation has no cap).
H3_IMAGE_MAX_SEQUENCE_LENGTH = 4096
H3_IMAGE_TEXT_ENCODER_LAYER = 50
H3_IMAGE_MAX_REFERENCES = 16
H3_IMAGE_DEFAULT_SIZE = 2048
H3_IMAGE_CANVAS_MULTIPLE = 32
H3_IMAGE_VAE_SCALE = 16
H3_IMAGE_PIXEL_MEAN = (0.485, 0.456, 0.406)
H3_IMAGE_PIXEL_STD = (0.229, 0.224, 0.225)
H3_IMAGE_REFERENCE_NOISE_AUG = 0.999
H3_IMAGE_REFERENCE_SHORT_EDGE = (1024, 2048)
H3_IMAGE_VISION_SHORT_EDGE = (1024, 1024)
# The reference posterior is sampled with a fixed CPU seed, so a reference latent never depends on the request seed.
H3_IMAGE_POSTERIOR_SEED = 42
# An empty conditioning (empty prompt, no references) is this one token, the Qwen pad.
H3_IMAGE_EMPTY_TOKEN = "<|endoftext|>"
# The Qwen3-VL resize bounds of the reference implementation; inside them a multiple-of-32 picture is not resized.
H3_IMAGE_VISION_MIN_PIXELS = 3136
H3_IMAGE_VISION_MAX_PIXELS = 12845056
# Per-row modality tags index the AdaLN table: a checkpoint contract.
H3_IMAGE_IMAGE_TAG = 0
H3_IMAGE_TEXT_TAG = 1
H3_IMAGE_MODALITY_NUM = 3
# Model card "Sizes": the recommended ~16 MP canvases (width, height); 4 MP and up is the working range.
H3_IMAGE_16MP_SIZES: tuple[tuple[int, int], ...] = (
    (4096, 4096),
    (4736, 3552),
    (3552, 4736),
    (5024, 3360),
    (3360, 5024),
    (5472, 3072),
    (3072, 5472),
    (6272, 2688),
)
H3_IMAGE_PRESETS: tuple[tuple[int, int], ...] = (
    (2048, 2048),
    (2368, 1760),
    (1760, 2368),
    (2496, 1664),
    (1664, 2496),
    (2720, 1536),
    (1536, 2720),
) + H3_IMAGE_16MP_SIZES

H3_IMAGE_DIT_BF16_GB = 66.3
H3_IMAGE_DIT_TABLE_BF16_GB = 40.3
H3_IMAGE_DIT_TABLE_INT8_GB = 21.9
H3_IMAGE_VAE_GB = 2.34
# The whole released Qwen3-VL-32B; what a stock-class load (or a local folder's files) is priced at.
H3_IMAGE_TE_BF16_GB = 66.7
H3_IMAGE_TE_INT8_GB = 27.2


def _te_read_layers_gb(stock_gb: float) -> float:
    from .video_minimax_h3_te import h3_te_read_layers_gb
    return h3_te_read_layers_gb(stock_gb)


# The bf16 encoder this backend loads: only the layers hidden_states[50] reads (no layers 50+, norm or head).
H3_IMAGE_TE_BF16_READ_GB = _te_read_layers_gb(H3_IMAGE_TE_BF16_GB)

PDD_HEADS_FILE = "pdd_fused_heads.safetensors"
PDD_CONFIG_FILE = "pdd_config.json"
DIFFUSERS_TRANSFORMER_SUBFOLDER = "transformer_diffusers"
DIFFUSERS_VAE_SUBFOLDER = "vae_diffusers"
# Never the *_diffusers/ copy or the bundled text encoder.
H3_IMAGE_BASE_PATTERNS = (
    "model_index.json",
    PDD_CONFIG_FILE,
    "transformer/config.json",
    "vae/*",
    "tokenizer/*",
    "processor/*",
)
H3_IMAGE_DENSE_DIT_PATTERNS = (PDD_HEADS_FILE, "transformer/*")
# What the encoder load reads from the text-encoder repo: the config alone beside the hosted int8 file, or the
# released bf16 subfolder (config + index name the shards).
H3_IMAGE_TE_CONFIG_FILE = "text_encoder/config.json"
H3_IMAGE_TE_INDEX_FILE = "text_encoder/model.safetensors.index.json"

# "0" keeps the dense AdaLN projections (diagnostic: the table is the default and exact to the dense math).
ADALN_TABLE_ENV = "UNSLOTH_H3_IMAGE_ADALN_TABLE"
# Force a placement for tests and A/B runs: resident | sequential | stream.
PLACEMENT_ENV = "UNSLOTH_H3_IMAGE_PLACEMENT"
VRAM_BUDGET_ENV = "UNSLOTH_H3_IMAGE_VRAM_GB"
HOST_BUDGET_ENV = "UNSLOTH_H3_IMAGE_HOST_GB"
# "0": stream from pageable memory (ModuleListStreamer) instead of the pinned prefetch streamer
PINNED_STREAM_ENV = "UNSLOTH_H3_IMAGE_PINNED_STREAM"
# "0": the pinned DiT streamer streams the last blocks instead of spacing the streamed ones among the resident ones
STREAM_SPREAD_ENV = "UNSLOTH_H3_IMAGE_STREAM_SPREAD"
# "0": run every reference through the VAE encoder on every render (no posterior cache)
REF_CACHE_ENV = "UNSLOTH_H3_IMAGE_REF_CACHE"
# "0": keep the allocator blocks the load's staging and lever installs freed reserved on the card
TRIM_AFTER_LOAD_ENV = "UNSLOTH_H3_IMAGE_TRIM_AFTER_LOAD"
# Stream tier layout: "auto" (priced), "1" park once-per-phase pieces on the host, "0" keep them on the card.
PARK_ENV = "UNSLOTH_H3_IMAGE_PARK"
# Overrides the measured host-to-device GiB/s.
H2D_ENV = "UNSLOTH_H3_IMAGE_H2D_GIBS"
DENOISE_KEEP_ENV = "UNSLOTH_H3_IMAGE_DENOISE_KEEP"
# "0": old stream pricing (activation_gb + 1.5 GB margin, no per-render fit)
MEASURED_WORKING_SET_ENV = "UNSLOTH_H3_IMAGE_MEASURED_WORKING_SET"
TE_MAPPED_ENV = "UNSLOTH_H3_IMAGE_TE_MAPPED"
# "0": place the VAE once per image instead of once per lockstep decode group on sequential / parked-VAE tiers.
GROUP_VAE_DECODE_ENV = "UNSLOTH_H3_IMAGE_GROUP_VAE_DECODE"
H3_IMAGE_FETCH_OVERLAP_ENV = "UNSLOTH_H3_IMAGE_FETCH_OVERLAP"
H3_IMAGE_PRELOCK_STAGE_ENV = "UNSLOTH_H3_IMAGE_PRELOCK_STAGE"
# Posteriors kept per pipeline (a 2720x1536 reference is about 3 MB of mean / log-variance on the device)
REF_CACHE_ENTRIES = 8


def _h3_image_fetch_overlap_enabled() -> bool:
    for name in (H3_IMAGE_FETCH_OVERLAP_ENV, "UNSLOTH_DIFFUSION_HOSTED_FETCH_OVERLAP"):
        if (os.environ.get(name) or "").strip().lower() in ("0", "off", "false", "no"):
            return False
    return True


def _h3_image_prelock_stage_enabled() -> bool:
    return (os.environ.get(H3_IMAGE_PRELOCK_STAGE_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _is_download_cancelled(exc: BaseException, *events: Any) -> bool:
    return any(ev is not None and ev.is_set() for ev in events) or (
        isinstance(exc, RuntimeError) and str(exc) == "Cancelled"
    )


def te_mapped_for(te_scheme: Optional[str], *, supplied: bool, local_encoder: bool) -> bool:
    """Whether a per-prompt encoder streams from its file mapping: the hosted int8 file, unless TE_MAPPED_ENV is off."""
    return (
        te_scheme == "int8" and not supplied and not local_encoder and not _env_off(TE_MAPPED_ENV)
    )


def ref_cache_enabled() -> bool:
    return (os.environ.get(REF_CACHE_ENV) or "1").strip().lower() not in ("0", "off", "false", "no")


QUANT_SCHEMES = ("int8", "fp8")
# ConvRot group: the one the H3 video denoiser and its hosted encoder use (divides 5376, 7168 and 14336).
CONVROT_GROUP = 256
# The block linears the on-the-fly quantizer converts. The text-only token refiner and context embedder run at
# M = prompt tokens (can be under the int8 GEMM floor) and stay bf16 (0.8B parameters).
QUANT_LINEAR_SUFFIXES = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
)


def _env_off(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in ("0", "off", "false", "no")


_VENDOR_DIR = Path(__file__).resolve().parents[2] / "vendor" / "diffusers_minimax_h3_image"
_VENDOR_PACKAGE = "unsloth_studio_vendor_minimax_h3_image"


def _load_vendored(module: str) -> Any:
    """The vendored module by file path, registered under a private name (never on sys.path)."""
    name = f"{_VENDOR_PACKAGE}.{module}"
    loaded = sys.modules.get(name)
    if loaded is not None:
        return loaded
    path = _VENDOR_DIR / f"{module}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"vendored MiniMax-H3-Image source missing: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


def _diffusers_class(name: str) -> Any:
    try:
        import diffusers
    except Exception:  # noqa: BLE001 - no diffusers at all: the caller reports it
        return None
    try:
        cls = getattr(diffusers, name, None)
    except Exception:  # noqa: BLE001 - lazy-import failure inside diffusers
        return None
    return (
        cls if cls is not None and hasattr(cls, "from_config") and hasattr(cls, "forward") else None
    )


@functools.lru_cache(maxsize = None)
def transformer_class() -> Any:
    """``MiniMaxH3ImageTransformer2DModel``: diffusers' when installed, else the vendored copy."""
    return _diffusers_class(H3_IMAGE_TRANSFORMER_CLASS) or getattr(
        _load_vendored("transformer_minimax_h3_image"), H3_IMAGE_TRANSFORMER_CLASS
    )


@functools.lru_cache(maxsize = None)
def vae_class() -> Any:
    """``AutoencoderKLMiniMaxH3Image``: diffusers' when installed, else the vendored copy."""
    return _diffusers_class(H3_IMAGE_VAE_CLASS) or getattr(
        _load_vendored("autoencoder_kl_minimax_h3_image"), H3_IMAGE_VAE_CLASS
    )


def classes_source() -> str:
    """``"diffusers"`` when the installed diffusers ships both classes, else ``"vendored"``."""
    both = _diffusers_class(H3_IMAGE_TRANSFORMER_CLASS) and _diffusers_class(H3_IMAGE_VAE_CLASS)
    return "diffusers" if both else "vendored"


def in_tree_class(name: str) -> Any:
    """Resolve a class name the family table or a model_index names to Studio's in-tree class."""
    if name in (H3_IMAGE_PIPELINE_CLASS,):
        return MiniMaxH3ImagePipeline
    if name in (H3_IMAGE_TRANSFORMER_CLASS, H3_IMAGE_NATIVE_TRANSFORMER_CLASS):
        return transformer_class()
    if name in (H3_IMAGE_VAE_CLASS, H3_IMAGE_NATIVE_VAE_CLASS):
        return vae_class()
    if name == "MiniMaxH3ImageScheduler":
        return MiniMaxH3ImageScheduler
    raise KeyError(name)


def transformer_config_from_native(native: dict, num_pdd_heads: int = H3_IMAGE_STEPS) -> dict:
    """``MiniMaxH3ImageTransformer2DModel`` kwargs from the release's ``transformer/config.json``."""
    if native.get("audio_enabled"):
        raise ValueError(
            "MiniMax-H3-Image transformer config has audio_enabled; this is the video DiT."
        )
    patch = native.get("patch_size", [1, 2, 2])
    return {
        "num_attention_heads": int(native.get("num_attention_heads", 56)),
        "attention_head_dim": int(native.get("attention_head_dim", 128)),
        "hidden_size": int(native.get("hidden_size", 5376)),
        "num_layers": int(native.get("num_layers", 50)),
        "num_refiner_layers": int(native.get("token_refiner_num_layers", 2)),
        "ffn_dim": int(native.get("ffn_hidden_size", 14336)),
        "in_channels": int(native.get("latents_dim", 24)),
        "patch_size": tuple(int(p) for p in patch),
        "text_dim": int(native.get("text_dim", 5120)),
        "freq_dim": int(native.get("timestep_input_dim", 256)),
        "time_embed_hidden_dim": int(native.get("time_embed_hidden_size", 5376)),
        "time_embed_dim": int(native.get("time_embed_dim", 2688)),
        "rope_freq_dim": int(native.get("rope_inv_freq_len", 16)),
        "rope_theta": float(native.get("rope_theta", 10000.0)),
        "norm_eps": float(native.get("norm_eps", 1e-5)),
        "qk_norm_eps": float(native.get("qk_norm_eps", 1e-5)),
        "final_norm_eps": float(native.get("final_norm_eps", 1e-5)),
        "num_pdd_heads": int(num_pdd_heads),
    }


def vae_config_from_native(native: dict) -> dict:
    """``AutoencoderKLMiniMaxH3Image`` kwargs from the release's ``vae/config.json`` (converter checks included)."""
    if native.get("vit_decoder_2d") is not True:
        raise ValueError(
            "MiniMax-H3-Image VAE config is not the 2D ViT decoder (vit_decoder_2d is not true)."
        )
    kwargs = dict(native.get("vit_decoder_kwargs") or {})
    expected = {
        "vae_encoder_tiling": 1,
        "vae_decoder_tiling": 1,
        "vae_tile_size": 256,
        "vae_tile_overlap_min": 64,
    }
    bad = {k: native.get(k) for k, v in expected.items() if native.get(k, v) != v}
    if bad:
        raise ValueError(f"MiniMax-H3-Image VAE tile geometry differs from the released one: {bad}")
    geometry = {
        k: list(native[k])
        for k in ("block_out_channels", "spatial_downsample_factors", "temporal_downsample_factors")
        if k in native
    }
    if "layers_per_block" in native:
        geometry["layers_per_block"] = int(native["layers_per_block"])
    return {
        **geometry,
        "latent_channels": int(native.get("latent_channels", 24)),
        "decoder_num_layers": int(kwargs.get("num_layers", 24)),
        "decoder_num_attention_heads": int(kwargs.get("heads", 16)),
        "decoder_attention_head_dim": int(kwargs.get("dim_head", 64)),
        "decoder_rope_theta": float(kwargs.get("rope_theta", 100.0)),
        "decoder_rope_dim_ratio": float(kwargs.get("rope_dim_ratio", 0.5)),
        "latents_mean": tuple(float(v) for v in native["latents_mean"]),
        "latents_std": tuple(float(v) for v in native["latents_std"]),
    }


def reorder_interleaved_qkv(weight: Any, heads: int, head_dim: int) -> Any:
    """Raw shards store fused QKV per head ``[h0: q k v, h1: q k v, ...]``; returns ``[q_all; k_all; v_all]``."""
    import torch

    if weight.shape[0] != heads * 3 * head_dim:
        raise ValueError(
            f"fused qkv weight has {weight.shape[0]} rows, expected {heads} heads * 3 * {head_dim}"
        )
    grouped = weight.reshape(heads, 3 * head_dim, *weight.shape[1:])
    q, k, v = grouped.split(head_dim, dim = 1)
    return torch.cat([t.reshape(heads * head_dim, *weight.shape[1:]) for t in (q, k, v)], dim = 0)


_TRANSFORMER_RENAMES = (
    ("time_embedder.proj_in.", "time_embedder.linear_1."),
    ("time_embedder.proj_out.", "time_embedder.linear_2."),
    ("video_patch_proj.", "proj_in."),
    ("condition_proj.", "context_embedder."),
    ("final_layer.norm.", "norm_out.norm."),
    ("final_layer.adaln_proj.linear.", "norm_out.linear."),
    (".attn.q_norm.", ".attn.norm_q."),
    (".attn.k_norm.", ".attn.norm_k."),
    (".attn.out_proj.", ".attn.to_out.0."),
    (".mlp.fc2.", ".ff.net.2."),
)
_TRANSFORMER_DROPPED = ("rope.inv_freq",)


def native_transformer_key(key: str) -> Optional[str]:
    """The diffusers name of one native DiT key (before the qkv / fc1 tensor transforms), None when dropped."""
    if key in _TRANSFORMER_DROPPED or key.startswith("final_layer.video_out."):
        # The per-step PDD heads replace the release's own output layer.
        return None
    if key.startswith("audio_") or key.startswith("final_layer.audio_out."):
        return None
    name = key
    if name.startswith("token_refiner.blocks."):
        name = "token_refiner.refiner_blocks." + name[len("token_refiner.blocks.") :]
    elif name.startswith("blocks."):
        name = "transformer_blocks." + name[len("blocks.") :]
    for old, new in _TRANSFORMER_RENAMES:
        name = name.replace(old, new)
    return name


def convert_native_transformer_tensor(key: str, tensor: Any, heads: int, head_dim: int) -> list:
    """``[(diffusers key, tensor), ...]`` for one native DiT key/tensor (qkv split, SwiGLU half swap)."""
    import torch

    name = native_transformer_key(key)
    if name is None:
        return []
    if name.endswith(".attn.qkv_proj.weight"):
        fused = reorder_interleaved_qkv(tensor, heads, head_dim)
        q, k, v = fused.split(heads * head_dim, dim = 0)
        prefix = name[: -len("qkv_proj.weight")]
        return [
            (f"{prefix}to_q.weight", q.contiguous()),
            (f"{prefix}to_k.weight", k.contiguous()),
            (f"{prefix}to_v.weight", v.contiguous()),
        ]
    if name.endswith(".mlp.fc1.weight"):
        # Reference fc2(silu(gate) * value) from [gate; value]; diffusers SwiGLU reads [value; gate].
        gate, value = tensor.chunk(2, dim = 0)
        return [
            (
                name.replace(".mlp.fc1.weight", ".ff.net.0.proj.weight"),
                torch.cat([value, gate]).contiguous(),
            )
        ]
    return [(name, tensor)]


def split_pdd_heads(heads: dict, num_steps: int) -> dict:
    """``video_out.{weight,bias}`` stacked ``(steps, ...)`` -> ``pdd_proj_out.{i}.{weight,bias}``."""
    if set(heads) != {"video_out.weight", "video_out.bias"}:
        raise KeyError(
            f"{PDD_HEADS_FILE} must hold exactly video_out.weight and video_out.bias, got {sorted(heads)}"
        )
    out = {}
    for key, tensor in heads.items():
        if tensor.shape[0] != num_steps:
            raise ValueError(
                f"{PDD_HEADS_FILE} {key} has {tensor.shape[0]} heads, pdd_config says {num_steps}"
            )
        suffix = key[len("video_out.") :]
        for step in range(num_steps):
            out[f"pdd_proj_out.{step}.{suffix}"] = tensor[step].contiguous()
    return out


def native_vae_key(key: str) -> Optional[str]:
    """Rename one native image-VAE key onto the diffusers module path (no tensor transform); None when dropped."""
    if key == "decoder.mask_token":
        return None
    name = key
    if name.startswith("encoder.down."):
        level, rest = name[len("encoder.down.") :].split(".", 1)
        rest = rest.replace("block.", "resnets.", 1).replace("nin_shortcut.", "conv_shortcut.", 1)
        rest = rest.replace("downsample.", "downsamplers.0.", 1)
        name = f"encoder.down_blocks.{level}.{rest}"
    name = name.replace("decoder.x_embedder.", "decoder.proj_in.")
    name = name.replace(".attn.to_out.", ".attn.to_out.0.")
    name = name.replace(".ff.w1.", ".ff.net.0.proj.")
    name = name.replace(".ff.w2.", ".ff.net.2.")
    return name


def convert_native_vae_tensor(key: str, tensor: Any, heads: int, head_dim: int) -> list:
    import torch

    if key == "decoder.mask_token":
        return []
    if ".attn.to_qkv." in key:
        fused = reorder_interleaved_qkv(tensor, heads, head_dim)
        q, k, v = fused.split(heads * head_dim, dim = 0)
        prefix, suffix = key.split(".attn.to_qkv.")
        return [
            (f"{prefix}.attn.to_q.{suffix}", q.contiguous()),
            (f"{prefix}.attn.to_k.{suffix}", k.contiguous()),
            (f"{prefix}.attn.to_v.{suffix}", v.contiguous()),
        ]
    name = native_vae_key(key)
    if ".ff.w1." in key:
        gate, up = tensor.chunk(2, dim = 0)
        return [(name, torch.cat([up, gate]).contiguous())]
    return [(name, tensor)]


def grid_timesteps(sigmas: Sequence[float] = H3_IMAGE_SIGMAS) -> list[float]:
    """Every timestep a render can ask the DiT for: the float32 ``1 - sigma`` of each step, then the reference
    level. Float32 values, as the pipeline builds them."""
    import torch

    steps = torch.tensor([1.0 - s for s in sigmas[:-1]], dtype = torch.float32).tolist()
    ref = float(torch.tensor(H3_IMAGE_REFERENCE_NOISE_AUG, dtype = torch.float32))
    out = []
    for t in steps + [ref]:
        if t not in out:
            out.append(t)
    return out


def sampling_sigma_table(grid: Sequence[float] = H3_IMAGE_SIGMAS) -> Any:
    """The reference model sampling's 1000 sigmas: ``sigma(timestep)`` is linear in the grid index, float32."""
    import torch

    g = torch.tensor(list(grid), dtype = torch.float32).flip(0)
    n = g.shape[0] - 1
    ts = (
        torch.arange(1, H3_IMAGE_SAMPLING_TIMESTEPS + 1, 1) / H3_IMAGE_SAMPLING_TIMESTEPS
    ) * H3_IMAGE_TIMESTEP_MULTIPLIER
    pos = (ts / H3_IMAGE_TIMESTEP_MULTIPLIER).clamp(0.0, 1.0) * n
    i = pos.floor().long().clamp(max = n - 1)
    return torch.lerp(g[i], g[i + 1], pos - i)


def reference_sigmas(steps: int = H3_IMAGE_STEPS, grid: Sequence[float] = H3_IMAGE_SIGMAS) -> Any:
    """The reference "simple" scheduler over ``sampling_sigma_table``: ``steps + 1`` float32 sigmas ending at 0. At 6
    steps they sit up to 9e-4 off the distilled grid, as in the reference."""
    import torch

    table = sampling_sigma_table(grid)
    ss = len(table) / int(steps)
    sigs = [float(table[-(1 + int(x * ss))]) for x in range(int(steps))]
    return torch.FloatTensor(sigs + [0.0])


def model_sigma(sigma: Any) -> float:
    """The sigma the DiT sees for one sampler sigma, as the reference derives it: ``timestep = sigma * 1000`` in
    float32, read back as ``timestep / 1000`` in double."""
    import torch

    s = torch.as_tensor(sigma, dtype = torch.float32).reshape(1)
    timestep = (s * H3_IMAGE_TIMESTEP_MULTIPLIER).float()
    return float(timestep.flatten()[0]) / H3_IMAGE_TIMESTEP_MULTIPLIER


def model_timestep(sigma: Any) -> float:
    """The DiT's ``t = 1 - sigma`` for one sampler sigma (double; float32 when it reaches the model)."""
    return 1.0 - model_sigma(sigma)


def model_io(tensor: Any, dtype: Any) -> Any:
    """The DiT's input latent and its output velocity in the compute dtype, as the reference casts them."""
    return tensor.to(dtype)


def reference_row_timestep(t: float) -> float:
    """Reference picture rows sit at ``max(t, 0.999)``."""
    return max(float(t), H3_IMAGE_REFERENCE_NOISE_AUG)


def table_timesteps(max_steps: int = H3_IMAGE_MAX_STEPS) -> list[float]:
    """Every float32 timestep a render can ask the DiT for at 1 to ``max_steps`` steps, reference rows included."""
    import torch

    seen: list[float] = []
    for steps in range(1, int(max_steps) + 1):
        for sigma in reference_sigmas(steps)[:-1]:
            t = model_timestep(sigma)
            for value in (t, reference_row_timestep(t)):
                v = float(torch.tensor(value, dtype = torch.float32))
                if v not in seen:
                    seen.append(v)
    return sorted(seen)


PDD_BANK_ATTR = "_unsloth_pdd_bank"


def install_pdd_head_bank(transformer: Any) -> bool:
    """Turn the release's fused per-step heads into the reference's head bank: head 0 is a full head and the others
    are offsets from it (``fused_k - fused_0``, float32). The bank is kept on the transformer for other step counts,
    and each ``pdd_proj_out[k]`` becomes the head the reference runs for step ``k`` of 6 (``head_0 + offset_k``, which
    is not bit for bit ``fused_k``), so the stock call matches it too."""
    import torch

    heads = getattr(transformer, "pdd_proj_out", None)
    if heads is None or len(heads) < 1:
        return False
    if getattr(transformer, PDD_BANK_ATTR, None) is not None:
        return True
    with torch.no_grad():
        w0 = heads[0].weight.detach().to(torch.float32).clone()
        b0 = heads[0].bias.detach().to(torch.float32).clone()
        offsets_w = [heads[k].weight.detach().to(torch.float32) - w0 for k in range(1, len(heads))]
        offsets_b = [heads[k].bias.detach().to(torch.float32) - b0 for k in range(1, len(heads))]
        rows_w = torch.stack([w0] + offsets_w)
        rows_b = torch.stack([b0] + offsets_b)
        for k in range(1, len(heads)):
            w = heads[k].weight
            w.data = (w0 + rows_w[k]).to(device = w.device, dtype = w.dtype)
            if heads[k].bias is not None:
                b = heads[k].bias
                b.data = (b0 + rows_b[k]).to(device = b.device, dtype = b.dtype)
    object.__setattr__(transformer, PDD_BANK_ATTR, (rows_w.cpu(), rows_b.cpu()))
    return True


def pdd_head_span(
    sigma: float,
    sample_sigmas: Any,
    grid: Sequence[float] = H3_IMAGE_SIGMAS,
) -> tuple:
    """``(start, stop)``: the grid intervals a step from ``sigma`` to the next sampler sigma spans, as the reference
    final layer picks them (nearest grid points, at least one interval)."""
    import torch

    n = len(grid) - 1
    sample_sigmas = torch.as_tensor(sample_sigmas)
    i = int((sample_sigmas - sigma).abs().argmin())
    sigma_next = sample_sigmas[min(i + 1, sample_sigmas.shape[0] - 1)]
    start, stop = (
        min(range(n + 1), key = lambda k: abs(grid[k] - float(s))) for s in (sigma, sigma_next)
    )
    start = min(start, n - 1)
    return start, max(stop, start + 1)


def pdd_head_weights(
    bank: tuple,
    sigma: float,
    sample_sigmas: Any,
    grid: Sequence[float] = H3_IMAGE_SIGMAS,
) -> tuple:
    """The (weight, bias) of the output head for one step, as the reference's PDD head bank computes it: head 0 plus
    the dt-weighted mean of the offsets of the grid intervals the step spans (``install_pdd_head_bank``)."""
    import torch

    rows, brows = bank
    start, stop = pdd_head_span(sigma, sample_sigmas, grid)
    dt = [grid[k] - grid[k + 1] for k in range(start, stop)]
    w = torch.tensor(dt, dtype = rows.dtype, device = rows.device) / sum(dt)
    first = max(start, 1)
    return (
        rows[0] + torch.einsum("n,noi->oi", w[first - start :], rows[first:stop]),
        brows[0] + torch.einsum("n,no->o", w[first - start :], brows[first:stop]),
    )


def adaln_table_enabled() -> bool:
    return not _env_off(ADALN_TABLE_ENV)


def _grid_embedder_class() -> Any:
    import torch
    from torch import nn

    class H3ImageGridTimestepEmbedder(nn.Module):
        """Maps each timestep to a one-hot row over the fixed grid; the table Linears then select exact rows."""

        def __init__(self, grid: Sequence[float]) -> None:
            super().__init__()
            self.register_buffer(
                "grid", torch.tensor(list(grid), dtype = torch.float32), persistent = False
            )

        def forward(self, timestep: Any) -> Any:
            t = timestep.to(torch.float32).reshape(-1, 1)
            grid = self.grid.to(t.device)
            dist = (t - grid[None, :]).abs()
            best, index = dist.min(dim = 1)
            # A timestep off the grid has no table row: refuse rather than return a neighbour's modulation.
            if not _thread_compiling() and bool((best > 1e-6).any()):
                raise ValueError(
                    "MiniMax-H3-Image's AdaLN table holds only the reference sampler's timesteps for 1 to "
                    f"{H3_IMAGE_MAX_STEPS} steps; got timesteps {timestep.tolist()}"
                )
            return torch.nn.functional.one_hot(index, grid.numel()).to(torch.float32)

    return H3ImageGridTimestepEmbedder


def _raw_timestep_module() -> Any:
    from torch import nn
    class H3ImageRawTimestep(nn.Module):
        def forward(self, timestep: Any) -> Any:
            return timestep

    return H3ImageRawTimestep()


def _table_modulation_forward(self: Any, temb: Any) -> tuple:
    """One-hot rows in, the dense projection's rows out: no SiLU (already folded into the table)."""
    out = self.linear(temb.to(self.linear.weight.dtype))
    out = out.view(-1, 6 * self.hidden_size)
    return out.chunk(6, dim = -1)


def _table_norm_out_forward(self: Any, hidden_states: Any, temb: Any, timestep_indices: Any) -> Any:
    shift, scale = self.linear(temb.to(self.linear.weight.dtype)).chunk(2, dim = -1)
    hidden_states = self.norm(hidden_states)
    return hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(
        0, timestep_indices
    )


def dense_adaln_rows(
    temb: Any,
    weight: Any,
    bias: Any,
    dtype: Any,
    device: Any = None,
) -> Any:
    """``linear(silu(temb).to(dtype))`` as the dense module computes it, rows per grid timestep; computed on
    ``device`` (the card the render runs on) and returned on the CPU."""
    import torch
    import torch.nn.functional as F

    dev = torch.device(device) if device is not None else weight.device
    x = F.silu(temb.to(dev, torch.float32)).to(dtype)
    rows = F.linear(x, weight.to(dev, dtype), None if bias is None else bias.to(dev, dtype))
    return rows.to("cpu")


def table_linear(rows: Any) -> Any:
    """A ``Linear(K -> out)`` whose one-hot input selects ``rows[k]`` exactly (weight = rows.T, no bias)."""
    import torch
    from torch import nn

    k, out_features = rows.shape
    linear = nn.Linear(k, out_features, bias = False, device = "meta")
    linear.weight = nn.Parameter(rows.t().contiguous(), requires_grad = False)
    return linear


def install_grid_time_embedding(transformer: Any, grid: Sequence[float]) -> None:
    """Swap the timestep sinusoid + MLP for the one-hot grid embedder (the AdaLN Linears must already be tables)."""
    transformer.time_proj = _raw_timestep_module()
    transformer.time_embedder = _grid_embedder_class()(grid)
    transformer._unsloth_adaln_table = tuple(float(t) for t in grid)


def convert_block_adaln_to_table(block: Any, rows: Any) -> None:
    block.adaln_proj.linear = table_linear(rows)
    block.adaln_proj.forward = types.MethodType(_table_modulation_forward, block.adaln_proj)


def convert_norm_out_to_table(norm_out: Any, rows: Any) -> None:
    norm_out.linear = table_linear(rows)
    norm_out.forward = types.MethodType(_table_norm_out_forward, norm_out)


def grid_temb(transformer_dense_time: Any, grid: Sequence[float]) -> Any:
    """``time_embedder(time_proj(t))`` for every grid timestep, float32, on CPU."""
    import torch

    time_proj, time_embedder = transformer_dense_time
    t = torch.tensor(list(grid), dtype = torch.float32)
    with torch.no_grad():
        return time_embedder(time_proj(t).to(torch.float32)).to(torch.float32)


def adaln_curve_plan(timesteps: Sequence[float], knots: int = H3_IMAGE_ADALN_KNOTS) -> tuple:
    """``(knot timesteps, lower, upper, fraction)``: the AdaLN rows of each timestep are read as the reference reads
    its curve table, ``pos = clamp(t, 0, 1) * (knots - 1)`` and a linear blend of the two knots around it. Only the
    knots some timestep needs are listed (``lower`` / ``upper`` index into them)."""
    import torch

    t = torch.tensor([float(v) for v in timesteps], dtype = torch.float32)
    pos = t.clamp(0.0, 1.0) * (knots - 1)
    i0 = pos.floor().long().clamp(max = knots - 2)
    frac = pos - i0
    needed = sorted(set(i0.tolist()) | set((i0 + 1).tolist()))
    where = {k: j for j, k in enumerate(needed)}
    knot_t = torch.tensor(needed, dtype = torch.float32) / (knots - 1)
    lower = torch.tensor([where[k] for k in i0.tolist()], dtype = torch.long)
    upper = torch.tensor([where[k + 1] for k in i0.tolist()], dtype = torch.long)
    return knot_t.tolist(), lower, upper, frac


ADALN_ROW_CHUNK = 16384


def curve_adaln_rows(
    knot_temb: Any,
    weight: Any,
    bias: Any,
    plan: tuple,
    dtype: Any,
    device: Any = None,
) -> Any:
    """Rows per timestep: the dense projection ``linear(silu(temb))`` at the knots in float32, blended linearly per
    ``plan``, then cast to ``dtype`` (the reference also projects in float32 and casts at use). Computed on ``device``
    in output chunks, returned on the CPU."""
    import torch
    import torch.nn.functional as F

    _knots, lower, upper, frac = plan
    dev = torch.device(device) if device is not None else weight.device
    x = F.silu(knot_temb.to(dev, torch.float32))
    lower, upper, frac = lower.to(dev), upper.to(dev), frac.to(dev).unsqueeze(1)
    out = []
    for a in range(0, weight.shape[0], ADALN_ROW_CHUNK):
        w = weight[a : a + ADALN_ROW_CHUNK].to(dev, torch.float32)
        b = None if bias is None else bias[a : a + ADALN_ROW_CHUNK].to(dev, torch.float32)
        rows = F.linear(x, w, b)
        out.append(torch.lerp(rows[lower], rows[upper], frac).to(dtype).to("cpu"))
    return torch.cat(out, dim = 1)


def convert_dense_transformer_to_table(
    transformer: Any, grid: Optional[Sequence[float]] = None
) -> int:
    """In place on an already-loaded dense model (tests, small builds): every AdaLN projection -> its table over
    ``grid`` (default ``table_timesteps()``), rows interpolated on the knot grid."""
    import torch

    grid = list(grid or table_timesteps())
    plan = adaln_curve_plan(grid)
    temb = grid_temb((transformer.time_proj, transformer.time_embedder), plan[0])
    converted = 0
    with torch.no_grad():
        for block in transformer.transformer_blocks:
            lin = block.adaln_proj.linear
            rows = curve_adaln_rows(temb, lin.weight, lin.bias, plan, lin.weight.dtype)
            convert_block_adaln_to_table(block, rows)
            converted += 1
        lin = transformer.norm_out.linear
        convert_norm_out_to_table(
            transformer.norm_out, curve_adaln_rows(temb, lin.weight, lin.bias, plan, torch.float32)
        )
    install_grid_time_embedding(transformer, grid)
    return converted


def canvas_size(
    height: int,
    width: int,
    min_generation_area: int = H3_IMAGE_MIN_GENERATION_AREA,
) -> tuple[int, int]:
    """The opt-in canvas floor (``min_generation_area=``; the default renders natively): the ``(height, width)``
    canvas a ``height x width`` request is generated on, scaled up to ``min_generation_area`` at the same aspect when
    smaller, both sides rounded to multiples of 32."""
    if height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive, got {height}x{width}")
    lo, hi = H3_IMAGE_MIN_GENERATION_AREA_RANGE
    if not lo <= int(min_generation_area) <= hi:
        raise ValueError(
            f"min_generation_area must be within [{lo}, {hi}], got {min_generation_area}"
        )
    m = H3_IMAGE_CANVAS_MULTIPLE
    scale = max(1.0, math.sqrt(min_generation_area / (width * height)))
    return (max(m, round(height * scale / m) * m), max(m, round(width * scale / m) * m))


def size_short_edge(
    width: int,
    height: int,
    lo: int,
    hi: int,
    multiple: int = H3_IMAGE_CANVAS_MULTIPLE,
) -> tuple:
    """Reference size rule: the short edge clamped to ``[lo, hi]`` at the same aspect, then both sides rounded to
    multiples of 32, so an in-range picture is still snapped to the grid (never cropped)."""
    short = min(width, height)
    scale = min(max(short, lo), hi) / short
    return (
        max(multiple, round(width * scale / multiple) * multiple),
        max(multiple, round(height * scale / multiple) * multiple),
    )


# "0": the request guard charges each extra reference the flat 1 MP of an SD-style canvas (8192 MiB), 66-70 GB for a
# 9-picture edit at any canvas.
GUARD_REFERENCE_PRICE_ENV = "UNSLOTH_H3_IMAGE_GUARD_REFERENCE_PRICE"
# MiB the request guard charges per MP of extra-reference DiT rows: about 1.8x the measured per-row slope
# (STREAM_WORKING_GB_PER_MP, 0.30 GB/MP). A reference is only rows in the one joint sequence; its VAE encode runs and
# frees before the denoise, so nothing per reference is live beside the others.
GUARD_REFERENCE_MIB_PER_MP = 512
# The scale the guard's ``condition_pixels`` are charged at (``estimate_tiled_image_runtime_mib``).
_GUARD_CONDITION_MIB_PER_MP = 8192


def guard_reference_price_enabled() -> bool:
    return not _env_off(GUARD_REFERENCE_PRICE_ENV)


def guard_condition_pixels(sizes: Sequence[tuple]) -> Optional[int]:
    """Condition pixels the request guard charges for the extra references (Picture 2 on), on its 8192 MiB/MP scale:
    each at the area the VAE copy takes under the reference short-edge rule, at ``GUARD_REFERENCE_MIB_PER_MP``. Picture
    1 is not charged here (as before). None under the kill switch (the flat charge stands)."""
    if not guard_reference_price_enabled():
        return None
    rows = 0
    for width, height in sizes:
        w, h = size_short_edge(int(width), int(height), *H3_IMAGE_REFERENCE_SHORT_EDGE)
        rows += w * h
    return int(rows * GUARD_REFERENCE_MIB_PER_MP // _GUARD_CONDITION_MIB_PER_MP)


# Reference edit workflow: Picture 1 to this many MP (area), then cover-cropped to multiples of 32.
H3_IMAGE_SOURCE_MEGAPIXELS = 4


def total_pixels_size(
    width: int,
    height: int,
    megapixels: float = H3_IMAGE_SOURCE_MEGAPIXELS,
) -> tuple:
    """``(width, height)`` scaled to ``megapixels`` (units of 1024 * 1024 pixels) at the same aspect, sides rounded
    (Python ``round``), up or down."""
    total = int(megapixels * 1024 * 1024)
    scale = math.sqrt(total / (width * height))
    return round(width * scale), round(height * scale)


def multiple_cover_size(
    width: int,
    height: int,
    multiple: int = H3_IMAGE_CANVAS_MULTIPLE,
) -> tuple:
    """``(scaled_w, scaled_h, target_w, target_h)``: the size a picture is scaled to so that it covers the floored
    multiple-of-``multiple`` target, then centre-cropped to it. Unchanged sizes when already on the grid or when a
    side would floor to 0."""
    target_w = (width // multiple) * multiple
    target_h = (height // multiple) * multiple
    if target_w == 0 or target_h == 0 or (target_w == width and target_h == height):
        return width, height, width, height
    s_w = target_w / width
    s_h = target_h / height
    if s_w >= s_h:
        scaled_w, scaled_h = target_w, max(target_h, int(math.ceil(height * s_w)))
    else:
        scaled_w, scaled_h = max(target_w, int(math.ceil(width * s_h))), target_h
    return scaled_w, scaled_h, target_w, target_h


def reference_edit_size(width: int, height: int) -> tuple:
    """The default output size of an edit with Picture 1 of ``width x height``, as the reference edit workflow
    derives it: Picture 1 at 4 MP, then cut to multiples of 32."""
    w, h = total_pixels_size(int(width), int(height))
    return multiple_cover_size(w, h)[2:]


# "0": Picture 1 keeps its own size (no 4 MP rescale).
SOURCE_RESIZE_ENV = "UNSLOTH_H3_IMAGE_SOURCE_RESIZE"


def source_resize_enabled() -> bool:
    return not _env_off(SOURCE_RESIZE_ENV)


def picture_float(image: Any) -> Any:
    """A picture as the reference loads it: ``[1, H, W, 3]`` float32 ``uint8 / 255``; a float array passes through."""
    import numpy as np
    import torch

    array = np.asarray(image)
    if array.dtype != np.float32:
        array = array.astype(np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(array))[None]


def _area_resize(picture: Any, width: int, height: int) -> Any:
    """``[1, H, W, 3]`` float -> ``[1, height, width, 3]``, area interpolation on the channels-first view."""
    import torch.nn.functional as F
    return F.interpolate(picture.movedim(-1, 1), size = (height, width), mode = "area").movedim(1, -1)


def reference_source_picture(image: Any) -> Any:
    """Picture 1 of the reference edit workflow: scaled to 4 MP (area), then scaled to cover the floored multiple of
    32 (area) and centre-cropped to it. A float32 ``(H, W, 3)`` array in [0, 1], not rounded to 8 bits."""
    import numpy as np

    x = picture_float(image)
    w, h = total_pixels_size(int(x.shape[2]), int(x.shape[1]))
    x = _area_resize(x, w, h)
    sw, sh, tw, th = multiple_cover_size(w, h)
    if (tw, th) != (w, h):
        x = _area_resize(x, sw, sh)
        x0, y0 = (sw - tw) // 2, (sh - th) // 2
        x = x[:, y0 : y0 + th, x0 : x0 + tw, :]
    return np.ascontiguousarray(x[0].numpy())


PREPARED_PICTURE_ENTRIES = 4
_PREPARED_PICTURES: "OrderedDict[tuple, tuple]" = OrderedDict()


def _digested_picture_class() -> Any:
    import numpy as np
    class DigestedPicture(np.ndarray):
        """A float picture carrying the digest of its bytes, so the reference-latent cache does not rehash it."""

        digest: Optional[str] = None

        @classmethod
        def of(cls, array: Any) -> Any:
            out = np.ascontiguousarray(array).view(cls)
            out.digest = hashlib.blake2b(out.tobytes(), digest_size = 16).hexdigest()
            return out

    return DigestedPicture


class _LazyDigested:
    _cls = None

    def of(self, array: Any) -> Any:
        if _LazyDigested._cls is None:
            _LazyDigested._cls = _digested_picture_class()
        return _LazyDigested._cls.of(array)


_DigestedPicture = _LazyDigested()


def upright_size(image: Any) -> tuple:
    """``(width, height)`` of a PIL image after its EXIF orientation is applied, without transposing it."""
    width, height = image.size
    try:
        orientation = image.getexif().get(0x0112)
    except Exception:  # noqa: BLE001 - unreadable EXIF is treated as upright
        orientation = None
    return (height, width) if orientation in (5, 6, 7, 8) else (width, height)


def picture_size(picture: Any) -> tuple:
    """``(width, height)`` of a prepared picture: a PIL image or an ``(H, W, 3)`` array."""
    if hasattr(picture, "size") and not hasattr(picture, "shape"):
        return tuple(picture.size)
    return int(picture.shape[1]), int(picture.shape[0])


def lanczos_resize(picture: Any, size: tuple) -> Any:
    """The reference's LANCZOS resize: a float picture is truncated to 8 bits first (``clip(255 * x)`` cast to uint8),
    an 8-bit one is used as is (it round-trips exactly). Returns a PIL image."""
    import numpy as np
    from PIL import Image

    if not isinstance(picture, Image.Image):
        picture = Image.fromarray(np.clip(255.0 * np.asarray(picture), 0, 255).astype(np.uint8))
    return picture.resize(tuple(size), resample = Image.LANCZOS)


def vision_pixel_values(pictures: Sequence[Any], patch: int, temporal: int, merge: int) -> tuple:
    """``(pixel_values, image_grid_thw)`` for the Qwen3-VL tower, as the reference prepares each picture: float
    ``uint8 / 255``, bilinear (no antialias) to the processor's bounded size only when it differs (above
    ``H3_IMAGE_VISION_MAX_PIXELS`` or off the grid), normalized to [-1, 1] per channel, then patchified."""
    import torch
    import torch.nn.functional as F

    values, grids = [], []
    factor = patch * merge
    for picture in pictures:
        img = picture_float(picture).permute(0, 3, 1, 2)[0]
        height, width = int(img.shape[1]), int(img.shape[2])
        h_bar, w_bar = vision_smart_resize(height, width, factor)
        img = F.interpolate(
            img.unsqueeze(0), size = (h_bar, w_bar), mode = "bilinear", align_corners = False
        ).squeeze(0)
        normalized = img.clone()
        for c in range(3):
            normalized[c] = (img[c] - 0.5) / 0.5
        frames = normalized.unsqueeze(0).repeat(temporal, 1, 1, 1)
        grid_t, grid_h, grid_w = frames.shape[0] // temporal, h_bar // patch, w_bar // patch
        x = frames.reshape(
            grid_t, temporal, 3, grid_h // merge, merge, patch, grid_w // merge, merge, patch
        )
        x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        values.append(x.reshape(grid_t * grid_h * grid_w, 3 * temporal * patch * patch))
        grids.append([grid_t, grid_h, grid_w])
    return torch.cat(values), torch.tensor(grids, dtype = torch.long)


def vision_smart_resize(height: int, width: int, factor: int) -> tuple:
    """The Qwen2-VL target size the reference uses: multiples of ``factor`` with the pixel count inside
    ``[H3_IMAGE_VISION_MIN_PIXELS, H3_IMAGE_VISION_MAX_PIXELS]``."""
    lo, hi = H3_IMAGE_VISION_MIN_PIXELS, H3_IMAGE_VISION_MAX_PIXELS
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > hi:
        beta = math.sqrt((height * width) / hi)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < lo:
        beta = math.sqrt(lo / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def request_seed(generator: Any) -> int:
    """The seed a request's generator was made with (every random draw of a render is on CPU generators seeded from
    it, so a seed reproduces across devices); a fresh random seed without one."""
    import torch

    gens = generator if isinstance(generator, (list, tuple)) else [generator]
    gen = gens[0] if gens else None
    if isinstance(gen, torch.Generator):
        return int(gen.initial_seed())
    return int(torch.Generator().seed())


def cpu_generator(seed: int) -> Any:
    import torch
    return torch.Generator("cpu").manual_seed(int(seed))


def initial_noise(
    shape: Sequence[int],
    seed: int,
    batch_index: int = 0,
) -> Any:
    """The starting latent: float32 standard normal from a CPU generator seeded with the request seed. Images that
    share one generator take successive slices of one batch draw, so each gets its own noise."""
    import torch

    batch = (int(batch_index) + 1,) + tuple(shape)[1:]
    noise = torch.randn(batch, generator = cpu_generator(seed), dtype = torch.float32)
    return noise[int(batch_index) : int(batch_index) + 1]


def reference_noise(rows: Any, seed: int) -> Any:
    """Augmentation noise for one reference's patch rows ``(rows, C * patch)``: the CPU stream restarts from the
    request seed for every reference."""
    import torch
    return torch.randn(tuple(rows.shape), generator = cpu_generator(seed), dtype = torch.float32)


VAE_ENCODE_HALF_ENV = "UNSLOTH_H3_IMAGE_VAE_ENCODE_HALF"


def _reference_cache_key(image: Any, array: Any, vae: Any, vae_dtype: Any, device: Any) -> tuple:
    digest = (
        getattr(image, "digest", None)
        or hashlib.blake2b(array.tobytes(), digest_size = 16).hexdigest()
    )
    return (id(vae), str(vae_dtype), str(device), tuple(array.shape), digest)


def reference_encode_dtype(device: Any, vae: Any = None) -> Any:
    """The reference VAE's working dtype for an encode: float16 on CUDA, float32 elsewhere, with
    ``UNSLOTH_H3_IMAGE_VAE_ENCODE_HALF=0``, or once fp16 overflowed on this VAE."""
    import torch

    if (
        getattr(torch.device(device), "type", "cpu") == "cuda"
        and not _env_off(VAE_ENCODE_HALF_ENV)
        and not getattr(vae, "_unsloth_h3_encode_fp32", False)
    ):
        return torch.float16
    return torch.float32


def _decoder_input_dtype(vae: Any) -> Any:
    """The dtype the decode path takes its latent in: its first module's, not the whole VAE's (the encoder may run in
    another dtype, and it owns the VAE's first parameters)."""
    import torch

    for name in ("post_quant_conv", "decoder"):
        module = getattr(vae, name, None)
        if isinstance(module, torch.nn.Module) and any(True for _ in module.parameters()):
            return _module_dtype(module)
    return _module_dtype(vae)


def set_encoder_dtype(vae: Any, dtype: Any) -> None:
    """Cast the VAE encoder and its moment projection (the decoder keeps its own dtype)."""
    for name in ("encoder", "quant_conv"):
        module = getattr(vae, name, None)
        if module is not None:
            module.to(dtype = dtype)


def reference_vae_pixels(picture: Any, dtype: Any, mean: Any, std: Any) -> Any:
    """Encoder input as the reference builds it: ``[1, H, W, 3]`` float pixels to ``2x - 1``, cast to the working
    dtype, then normalized in that dtype (``(x + 1) * 0.5``, minus mean, over std)."""
    x = picture.permute(0, 3, 1, 2).mul(2.0).sub_(1.0).to(dtype)
    return x.add_(1.0).mul_(0.5).sub_(mean.to(x)).div_(std.to(x))


def reference_posterior_latents(posterior: Any, latents_mean: Any, latents_std: Any) -> Any:
    """A reference's normalized latent: the posterior sampled in float32 with a CPU generator seeded
    ``H3_IMAGE_POSTERIOR_SEED`` (deterministic, so it is cached per picture)."""
    import torch

    moments = posterior.parameters.float()
    mean, logvar = moments.chunk(2, dim = 1)
    noise = torch.randn(
        tuple(mean.shape), generator = cpu_generator(H3_IMAGE_POSTERIOR_SEED), dtype = torch.float32
    ).to(mean.device)
    latents = torch.addcmul(mean, torch.exp(0.5 * logvar.clamp(-30.0, 20.0)), noise)
    return (latents - latents_mean.to(latents)) / latents_std.to(latents)


def patchify(latents: Any, patch: tuple) -> Any:
    """``(B, C, T, H, W)`` -> rows ``(B * patches, C * prod(patch))``, frame-major then row-major."""
    pt, ph, pw = patch
    b, c, t, h, w = latents.shape
    if t % pt or h % ph or w % pw:
        raise ValueError(f"latents {tuple(latents.shape)} not divisible by patch {patch}")
    x = latents.reshape(b, c, t // pt, pt, h // ph, ph, w // pw, pw)
    x = x.permute(0, 2, 4, 6, 1, 3, 5, 7)
    return x.reshape(-1, c * pt * ph * pw).contiguous()


def unpatchify(
    rows: Any, latent_height: int, latent_width: int, channels: int, patch: tuple
) -> Any:
    _, ph, pw = patch
    x = rows.reshape(-1, latent_height // ph, latent_width // pw, channels, ph, pw)
    x = x.permute(0, 3, 1, 4, 2, 5)
    return x.reshape(-1, channels, latent_height, latent_width).contiguous()


def _spatial_grid(dim: int, patch: int, sqrt_area: float) -> Any:
    import numpy as np
    import torch

    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    grid = np.linspace(left, left + ratio, dim // patch, endpoint = False) * 32
    return torch.from_numpy(grid).to(torch.float64)


def _frame_grid(latent_height: int, latent_width: int, ph: int, pw: int) -> Any:
    import numpy as np
    import torch

    sqrt_area = np.sqrt(latent_height * latent_width)
    hg = _spatial_grid(latent_height, ph, sqrt_area)
    wg = _spatial_grid(latent_width, pw, sqrt_area)
    grids = torch.meshgrid(hg, wg, indexing = "ij")
    return torch.stack([g.reshape(-1) for g in grids], dim = -1)


def build_packed_layout(
    text_token_tags: Any,
    reference_grids: Sequence[tuple[int, int]],
    latent_height: int,
    latent_width: int,
    patch: tuple = (1, 2, 2),
) -> tuple:
    """``[text | references | generated image]``: (position_ids f64 (S,3), token_tags, image_indices, text_indices,
    number of reference rows)."""
    import torch

    _, ph, pw = patch
    n_text = int(text_token_tags.shape[0])
    n_ref = sum((h // ph) * (w // pw) for h, w in reference_grids)
    n_target = (latent_height // ph) * (latent_width // pw)
    seq = n_text + n_ref + n_target
    pos = torch.zeros(seq, 3, dtype = torch.float64)
    pos[:n_text, 0] = torch.arange(n_text, dtype = torch.float64)
    cursor = n_text
    clock = float(n_text)
    for h, w in reference_grids:
        rows = slice(cursor, cursor + (h // ph) * (w // pw))
        cursor = rows.stop
        pos[rows, 0] = clock
        pos[rows, 1:] = _frame_grid(h, w, ph, pw)
        clock += 1.0
    pos[cursor:, 0] = clock
    pos[cursor:, 1:] = _frame_grid(latent_height, latent_width, ph, pw)
    text_indices = torch.arange(n_text)
    image_indices = torch.arange(n_text, seq)
    tags = torch.empty(seq, dtype = torch.long)
    tags[text_indices] = text_token_tags.to(torch.long)
    tags[image_indices] = H3_IMAGE_IMAGE_TAG
    return pos, tags, image_indices, text_indices, n_ref


def row_timestep_plan(timesteps: Any, seq_len: int, reference_rows: Any) -> list:
    """Per step: (distinct timesteps, per-row index); reference rows sit at ``max(t, 0.999)``."""
    import torch

    plan = []
    for t in timesteps:
        row = torch.full((seq_len,), float(t), dtype = torch.float32)
        if reference_rows is not None and reference_rows.numel():
            row[reference_rows] = reference_row_timestep(float(t))
        unique, index = torch.unique(row, sorted = True, return_inverse = True)
        plan.append((unique, index))
    return plan


# "0": the text refiner runs every step again (the stock forward); the cached rows are bit-identical to it.
REFINER_CACHE_ENV = "UNSLOTH_H3_IMAGE_REFINER_CACHE"
# Output norm + head on the generated rows only, as the reference; "0" runs them on every row (stock forward).
TARGET_HEAD_ENV = "UNSLOTH_H3_IMAGE_TARGET_HEAD"


def refiner_cache_enabled() -> bool:
    return not _env_off(REFINER_CACHE_ENV)


def target_head_enabled() -> bool:
    return not _env_off(TARGET_HEAD_ENV)


def refined_text(transformer: Any, encoder_hidden_states: Any) -> Any:
    """``context_embedder`` + ``token_refiner`` over the conditioning."""
    from diffusers.models.modeling_utils import get_parameter_dtype

    dtype = get_parameter_dtype(transformer.context_embedder)
    refined = transformer.token_refiner(
        transformer.context_embedder(encoder_hidden_states.to(dtype))
    )
    # A float32-computing path (fp16 cards) hands the block stack its storage dtype.
    return refined.to(dtype)


def _h3_image_forward(
    self: Any,
    hidden_states: Any,
    encoder_hidden_states: Any,
    timestep: Any,
    timestep_indices: Any,
    token_tags: Any,
    position_ids: Any,
    image_indices: Any,
    text_indices: Any,
    pdd_step_index: int,
    return_dict: bool = True,
    text_embeds: Any = None,
    output_indices: Any = None,
    head: Any = None,
    lockstep: Any = None,
) -> Any:
    """The stock transformer forward plus ``text_embeds`` (refined text rows, computed once per render),
    ``output_indices`` (rows the output norm and head run on) and ``head`` (this step's ``(weight, bias)``, in place
    of ``pdd_proj_out[pdd_step_index]``). ``lockstep``: the keyword arguments of more images' forwards at the same
    step; each block then runs every image in turn as its own batch-1 call (``lockstep_blocks``), and the result is
    one output per image."""
    stock = type(self).forward
    # The fp16 contract (float32 conditioning) needs refined_text's dtype hand-off, which the stock forward lacks.
    if (
        not lockstep
        and text_embeds is None
        and output_indices is None
        and head is None
        and not self.__dict__.get(FP16_CONTRACT_ATTR)
    ):
        return stock(
            self,
            hidden_states = hidden_states,
            encoder_hidden_states = encoder_hidden_states,
            timestep = timestep,
            timestep_indices = timestep_indices,
            token_tags = token_tags,
            position_ids = position_ids,
            image_indices = image_indices,
            text_indices = text_indices,
            pdd_step_index = pdd_step_index,
            return_dict = return_dict,
        )
    from diffusers.models.modeling_outputs import Transformer2DModelOutput

    first = {
        "hidden_states": hidden_states,
        "encoder_hidden_states": encoder_hidden_states,
        "timestep": timestep,
        "timestep_indices": timestep_indices,
        "token_tags": token_tags,
        "position_ids": position_ids,
        "image_indices": image_indices,
        "text_indices": text_indices,
        "pdd_step_index": pdd_step_index,
        "text_embeds": text_embeds,
        "output_indices": output_indices,
        "head": head,
    }
    calls = [first] + [dict(kw) for kw in (lockstep or ())]
    states = [_h3_image_block_inputs(self, **_call_inputs(kw)) for kw in calls]
    split = self.__dict__.get(h3_split.SPLIT_ATTR)
    if split is not None:
        split.run(states, self.__dict__.get(LOCKSTEP_GATE_ATTR) if lockstep else None)
    elif lockstep:
        lockstep_blocks(self, states)
    else:
        hidden_states, temb, adaln_indices, rotary_emb = states[0]
        for block in self.transformer_blocks:
            if torch_grad_checkpointing(self):
                hidden_states = self._gradient_checkpointing_func(
                    block, hidden_states, temb, adaln_indices, rotary_emb
                )
            else:
                hidden_states = block(hidden_states, temb, adaln_indices, rotary_emb)
        states[0][0] = hidden_states
    outputs = [
        _h3_image_head_rows(self, state[0], state[1], kw) for state, kw in zip(states, calls)
    ]
    if lockstep:
        return tuple(outputs)
    if not return_dict:
        return (outputs[0],)
    return Transformer2DModelOutput(sample = outputs[0])


_BLOCK_INPUT_KEYS = (
    "hidden_states",
    "encoder_hidden_states",
    "timestep",
    "timestep_indices",
    "token_tags",
    "position_ids",
    "image_indices",
    "text_indices",
    "text_embeds",
)


def _call_inputs(kw: dict) -> dict:
    return {key: kw.get(key) for key in _BLOCK_INPUT_KEYS}


def torch_grad_checkpointing(transformer: Any) -> bool:
    import torch
    return bool(torch.is_grad_enabled() and transformer.gradient_checkpointing)


def _h3_image_block_inputs(
    self: Any,
    hidden_states: Any,
    encoder_hidden_states: Any,
    timestep: Any,
    timestep_indices: Any,
    token_tags: Any,
    position_ids: Any,
    image_indices: Any,
    text_indices: Any,
    text_embeds: Any = None,
) -> list:
    """One image's block-stack input: ``[hidden_states, temb, adaln_indices, rotary_emb]``."""
    from diffusers.models.modeling_utils import get_parameter_dtype

    if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
        raise ValueError(
            f"`position_ids` must be a `(seq_len, 3)` tensor, got {list(position_ids.shape)}."
        )
    sequence_length = position_ids.shape[0]
    if token_tags.shape != (sequence_length,) or timestep_indices.shape != (sequence_length,):
        raise ValueError(
            "`token_tags` and `timestep_indices` must both be `(seq_len,)` tensors matching `position_ids`, got "
            f"{list(token_tags.shape)} and {list(timestep_indices.shape)} for seq_len={sequence_length}."
        )
    rotary_emb = self.rope(position_ids)
    image_embeds = _per_row(self.proj_in, hidden_states.to(get_parameter_dtype(self.proj_in)))
    if text_embeds is None:
        text_embeds = refined_text(self, encoder_hidden_states)
    hidden_states = text_embeds.new_zeros(
        (text_embeds.shape[0], sequence_length, text_embeds.shape[-1])
    )
    hidden_states = hidden_states.index_copy(1, text_indices, text_embeds)
    hidden_states = hidden_states.index_copy(1, image_indices, image_embeds.to(text_embeds.dtype))
    temb = self.time_proj(timestep)
    temb = self.time_embedder(temb.to(get_parameter_dtype(self.time_embedder)))
    adaln_indices = timestep_indices * H3_IMAGE_MODALITY_NUM + token_tags
    return [hidden_states, temb, adaln_indices, rotary_emb]


def _per_row(fn: Callable, x: Any) -> Any:
    """``fn`` per row at batch 1: keeps batch-1 GEMM roundings (the sampler amplifies a 1e-7 head diff in 6 steps)."""
    import torch

    if int(x.shape[0]) == 1:
        return fn(x)
    return torch.cat([fn(x[b : b + 1]) for b in range(int(x.shape[0]))])


def _h3_image_head_rows(self: Any, hidden_states: Any, temb: Any, kw: dict) -> Any:
    return _per_row(lambda rows: _h3_image_head(self, rows, temb, kw), hidden_states)


def _h3_image_head(self: Any, hidden_states: Any, temb: Any, kw: dict) -> Any:
    """Output norm + this step's head over one image's block-stack output."""
    import torch
    from diffusers.models.modeling_utils import get_parameter_dtype

    proj_out = self.pdd_proj_out[kw["pdd_step_index"]]
    output_indices = kw.get("output_indices")
    rows = kw["image_indices"] if output_indices is None else output_indices
    hidden_states = self.norm_out(
        hidden_states.index_select(1, rows), temb, kw["timestep_indices"].index_select(0, rows)
    ).to(get_parameter_dtype(proj_out))
    head = kw.get("head")
    if head is not None:
        return torch.nn.functional.linear(hidden_states, head[0], head[1])
    return proj_out(hidden_states)


LOCKSTEP_GATE_ATTR = "_unsloth_h3_lockstep_gate"


class LockstepGate:
    """While installed, the DiT streamers' block hooks run once per block of a lockstep forward: the onload before
    the block's first image, the offload after its last, so every image runs on one upload. Other block hooks run
    on every call. Outside a lockstep forward (``first`` and ``last`` both True) every hook runs as before."""

    def __init__(self, blocks: Any, handles: Sequence[Any]) -> None:
        ids = {getattr(h, "id", None) for h in handles} - {None}
        self.first = True
        self.last = True
        self.saved: list = []
        self.gated = 0
        for block in blocks:
            for table, when in (
                (block._forward_pre_hooks, "first"),
                (block._forward_hooks, "last"),
            ):
                for hid, hook in list(table.items()):
                    if hid in ids:
                        self.saved.append((table, hid, hook))
                        table[hid] = self._gate(hook, when)
                        self.gated += 1

    def _gate(self, hook: Callable, when: str) -> Callable:
        # No later lockstep call follows a failed non-final image; pageable cleanup must still run.
        pageable = when == "last" and isinstance(
            getattr(hook, "__self__", None), ModuleListStreamer
        )

        def gated(*args: Any) -> Any:
            if getattr(self, when) or (pageable and args[-1] is None):
                return hook(*args)
            return None

        gated._unsloth_gated = hook
        return gated

    def remove(self) -> None:
        for table, hid, hook in self.saved:
            if hid in table:
                table[hid] = hook
        self.saved = []
        self.first = self.last = True


def lockstep_blocks(transformer: Any, states: list) -> None:
    """Each block runs every image (``states[j][0]`` in place) as its own batch-1 call before the next block, so a
    streamed block is uploaded once per step for all of them; each image's arithmetic is that of its own forward."""
    gate = transformer.__dict__.get(LOCKSTEP_GATE_ATTR)
    last = len(states) - 1
    try:
        for block in transformer.transformer_blocks:
            for j, state in enumerate(states):
                if gate is not None:
                    gate.first, gate.last = j == 0, j == last
                state[0] = block(state[0], state[1], state[2], state[3])
    finally:
        if gate is not None:
            gate.first = gate.last = True


def h3_image_forward_active(transformer: Any) -> bool:
    """Whether ``transformer`` still calls ``_h3_image_forward`` directly; a wrapped forward gets the stock call."""
    forward = transformer.__dict__.get("forward") if transformer is not None else None
    return getattr(forward, "__func__", None) is _h3_image_forward


def install_h3_image_forward(transformer: Any) -> bool:
    """Install ``_h3_image_forward`` as an instance attribute at load, before anything wraps ``forward``."""
    if transformer is None:
        return False
    if h3_image_forward_active(transformer):
        return True
    if "forward" in transformer.__dict__:
        # already wrapped: keep it, the render takes the stock call
        return False
    transformer.forward = types.MethodType(_h3_image_forward, transformer)
    return True


def _close_diffusers_import_window() -> None:
    """The download plan and load preflight import this module before any load closes the window."""
    try:
        from utils.torch_warmup import close_dynamo_import_window
        close_dynamo_import_window(logger)
    except Exception:  # noqa: BLE001 - ordering only; the import still runs
        pass


def _scheduler_bases() -> tuple:
    _close_diffusers_import_window()
    try:
        from diffusers.configuration_utils import ConfigMixin, register_to_config
        from diffusers.schedulers.scheduling_utils import SchedulerMixin
        return SchedulerMixin, ConfigMixin, register_to_config
    except Exception:  # noqa: BLE001 - diffusers missing: distinct empty bases (object twice is a TypeError)

        class _NoSchedulerMixin:
            pass

        class _NoConfigMixin:
            pass

        return _NoSchedulerMixin, _NoConfigMixin, (lambda f: f)


_SchedulerMixin, _ConfigMixin, _register_to_config = _scheduler_bases()


class MiniMaxH3ImageScheduler(_SchedulerMixin, _ConfigMixin):
    """The reference sampler: the "simple" scheduler over the grid-linear model sampling (``reference_sigmas``), the
    DiT at ``t = 1 - timestep / 1000`` with ``timestep = sigma * 1000`` in float32, and the Euler step on the denoised
    estimate ``x0 = x - out * sigma``, ``d = (x - x0) / sigma``, ``x_next = x + d * (sigma_next - sigma)`` in float32
    (``out`` is the model output, minus the head's velocity). ``sample_sigmas`` is the distilled head grid."""

    config_name = "scheduler_config.json"
    order = 1

    @_register_to_config
    def __init__(self, sample_sigmas: Optional[list] = None) -> None:
        self.sigmas = None
        self.timesteps = None
        self.model_sigmas = None
        self.num_inference_steps = None
        self._step_index = None

    @property
    def head_grid(self) -> list:
        return [float(s) for s in (self.config.sample_sigmas or H3_IMAGE_SIGMAS)]

    def set_timesteps(
        self,
        num_inference_steps: Optional[int] = None,
        device: Any = None,
        sigmas: Optional[Sequence[float]] = None,
        **_: Any,
    ) -> None:
        import torch

        if sigmas is not None:
            sig = torch.tensor([float(s) for s in sigmas], dtype = torch.float32)
        else:
            sig = reference_sigmas(int(num_inference_steps or H3_IMAGE_STEPS), self.head_grid)
        if sig.numel() < 2 or float(sig[-1]) != 0.0 or not bool((sig[1:] < sig[:-1]).all()):
            raise ValueError("sigmas must be strictly decreasing and end at 0.0")
        self.model_sigmas = [model_sigma(s) for s in sig[:-1]]
        self.sigmas = sig.to(device)
        self.timesteps = torch.tensor([1.0 - s for s in self.model_sigmas], dtype = torch.float32).to(
            device
        )
        self.num_inference_steps = int(self.timesteps.numel())
        self._step_index = 0

    def step(
        self,
        model_output: Any,
        timestep: Any,
        sample: Any,
        return_dict: bool = False,
        **_: Any,
    ) -> tuple:
        """``model_output`` is the head's velocity (the reference model returns its negative)."""
        import torch

        i = self._step_index
        sigma = self.sigmas[i].to(device = sample.device, dtype = torch.float32)
        sigma_next = self.sigmas[i + 1].to(device = sample.device, dtype = torch.float32)
        x = sample.to(torch.float32)
        out = -model_output.to(torch.float32)
        denoised = x - out * sigma
        d = (x - denoised) / sigma
        prev = x + d * (sigma_next - sigma)
        self._step_index = i + 1
        return (prev.to(sample.dtype),)

    @staticmethod
    def scale_noise(sample: Any, timestep: Any, noise: Any) -> Any:
        """``x_t = t * x0 + (1 - t) * noise``; a tensor ``t`` mixes in float32 as the release does."""
        import torch

        if not isinstance(timestep, torch.Tensor):
            return timestep * sample + (1.0 - timestep) * noise
        t = timestep.to(device = sample.device, dtype = sample.dtype)
        while t.ndim < sample.ndim:
            t = t.unsqueeze(-1)
        return t * sample + (1.0 - t) * noise


PLACE_RESIDENT = "resident"
PLACE_DIT_RESIDENT = "dit_resident"
PLACE_SEQUENTIAL = "sequential"
PLACE_STREAM = "stream"
PLACEMENTS = (PLACE_RESIDENT, PLACE_DIT_RESIDENT, PLACE_SEQUENTIAL, PLACE_STREAM)


@dataclass
class H3ImagePlan:
    """What the memory planner decided; recorded on the pipe and in the load's resolved controls."""

    placement: str
    dit_gb: float
    te_gb: float
    vae_gb: float
    vram_gb: Optional[float]
    host_gb: Optional[float]
    dit_resident_blocks: Optional[int] = None
    te_resident_layers: Optional[int] = None
    # False: the encoder is loaded for each encode and freed after (host RAM cannot hold it beside the DiT)
    te_kept_on_host: bool = True
    te_mapped: bool = False
    reasons: list = field(default_factory = list)
    # host GB held once placed (host DiT blocks + encoder + 4 GB); None without a host budget
    host_need_gb: Optional[float] = None
    parked: bool = False
    vae_parked: bool = False
    h2d_gib_s: Optional[float] = None
    # stream tier measured pricing (None = old pricing); see ``render_resident_blocks``
    working_gb: Optional[float] = None
    slack_gb: Optional[float] = None
    block_gb: Optional[float] = None
    layout: Optional[str] = None
    canvas: Optional[tuple] = None
    # second card's ordinal when the mapped encoder lives there between prompts (diffusion_minimax_h3_image_cards)
    te_card: Optional[int] = None

    def as_dict(self) -> dict:
        return {
            "placement": self.placement,
            "parked": self.parked,
            "vae_parked": self.vae_parked,
            "layout": self.layout,
            "working_gb": None if self.working_gb is None else round(self.working_gb, 2),
            "slack_gb": None if self.slack_gb is None else round(self.slack_gb, 2),
            "h2d_gib_s": None if self.h2d_gib_s is None else round(self.h2d_gib_s, 2),
            "dit_gb": round(self.dit_gb, 2),
            "te_gb": round(self.te_gb, 2),
            "vae_gb": round(self.vae_gb, 2),
            "vram_gb": None if self.vram_gb is None else round(self.vram_gb, 2),
            "host_gb": None if self.host_gb is None else round(self.host_gb, 2),
            "dit_resident_blocks": self.dit_resident_blocks,
            "te_resident_layers": self.te_resident_layers,
            "te_kept_on_host": self.te_kept_on_host,
            "te_mapped": self.te_mapped,
            **({} if self.te_card is None else {"te_card": self.te_card}),
            "reasons": list(self.reasons),
        }


def pinned_stream_enabled() -> bool:
    return not _env_off(PINNED_STREAM_ENV)


def stream_spread_enabled() -> bool:
    """Streamed DiT blocks spaced among the resident ones, so their copies overlap resident compute (same weights)."""
    return not _env_off(STREAM_SPREAD_ENV)


def group_vae_decode_enabled() -> bool:
    return not _env_off(GROUP_VAE_DECODE_ENV)


def stream_inflight() -> int:
    if not pinned_stream_enabled():
        return 1
    from .diffusion_offload_prefetch import LIST_STREAM_DEPTH
    return 1 + LIST_STREAM_DEPTH


def activation_gb(
    width: int,
    height: int,
    references: int = 0,
) -> float:
    """Peak denoise + decode working set at a canvas (bf16 DiT, fp32 tiled VAE); generous by design."""
    mp = max(width * height, H3_IMAGE_MIN_GENERATION_AREA) / 1e6
    return 1.5 + 0.35 * mp * (1 + references)


def measured_working_set_enabled() -> bool:
    return not _env_off(MEASURED_WORKING_SET_ENV)


# Measured on A100-40: whole-render peak reserved less kept weights at 2048x2048, per layout, rounded up.
STREAM_WORKING_GB = {"today": 1.9, "parked": 1.2, "parked+vae": 1.0}
# Per extra megapixel of DiT rows: +3.37 GB at 4096x4096, +3.74 GB for a 3-reference edit (12.6 MP each).
STREAM_WORKING_GB_PER_MP = 0.30
# Covers allocator rounding, cuBLAS/CUTLASS/Triton workspaces and card spread.
STREAM_RESERVE_GB = 0.75
STREAM_RESERVE_FRACTION = 0.03


def stream_working_gb(
    layout: str,
    width: int,
    height: int,
    references: int = 0,
    vram_gb: Optional[float] = None,
) -> float:
    """Priced stream-tier working set (GB) for ``layout`` at a canvas and reference count, with the reserve."""
    mp = max(width * height, H3_IMAGE_MIN_GENERATION_AREA) / 1e6 * (1 + max(0, int(references)))
    grow = STREAM_WORKING_GB_PER_MP * max(0.0, mp - H3_IMAGE_MIN_GENERATION_AREA / 1e6)
    reserve = max(STREAM_RESERVE_GB, STREAM_RESERVE_FRACTION * float(vram_gb or 0.0))
    return STREAM_WORKING_GB[layout] + grow + reserve


def render_resident_blocks(
    plan: "H3ImagePlan",
    width: int,
    height: int,
    references: int = 0,
) -> Optional[int]:
    """Resident DiT blocks this render fits under ``plan``; None without measured stream pricing."""
    if (
        plan.placement != PLACE_STREAM
        or plan.working_gb is None
        or plan.layout is None
        or plan.dit_resident_blocks is None
        or not plan.block_gb
    ):
        return None
    need = stream_working_gb(plan.layout, width, height, references, plan.vram_gb)
    short = need - plan.working_gb - max(0.0, float(plan.slack_gb or 0.0))
    resident = int(plan.dit_resident_blocks)
    if short <= 1e-9:
        return resident
    return max(0, resident - int(math.ceil(short / plan.block_gb - 1e-9)))


def denoise_keep_setting() -> Optional[int]:
    raw = (os.environ.get(DENOISE_KEEP_ENV) or "auto").strip().lower()
    if raw in ("", "auto", "on", "true", "yes"):
        return None
    if raw in ("0", "off", "false", "no"):
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return None


def denoise_keep_blocks(
    *, available_bytes: int, working_bytes: int, window_bytes: int, block_bytes: int, streamed: int
) -> int:
    if block_bytes <= 0 or streamed <= 0:
        return 0
    room = int(available_bytes) - int(working_bytes) - int(window_bytes)
    return max(0, min(int(streamed), room // int(block_bytes)))


# "0": the images of one stream-tier request render one after another, each streaming every block itself.
LOCKSTEP_ENV = "UNSLOTH_H3_IMAGE_LOCKSTEP"


def lockstep_enabled() -> bool:
    """Images of one stream-tier request denoise together: each streamed block is uploaded once per step for all."""
    return not _env_off(LOCKSTEP_ENV)


def lockstep_state_gb(
    seq: int,
    text_rows: int,
    rows: int,
    row_width: int,
    hidden: int,
    rope_width: int,
    itemsize: int = 2,
) -> float:
    """Device memory one more image holds through a lockstep denoise (GB): its block-stack hidden states, refined
    text, rope tables and indices, and its float32 latent rows and sampler state. Each block's own working set is
    not counted again: the images run through a block one at a time."""
    per = (
        seq
        * hidden
        * itemsize
        * 2  # the hidden states, and a block's output while its input is still held
        + text_rows * hidden * itemsize
        + 2 * seq * rope_width * 4
        + seq * (3 * 8 + 4 * 8)  # float64 positions; tags, indices, timestep and AdaLN indices
        + rows * row_width * (itemsize + 4 * 3)  # model input rows, x, the scheduler step, velocity
    )
    return per / 1e9


def _module_gb_off(module: Any, device: Any) -> float:
    try:
        import torch

        dev = torch.device(device)
        total = 0
        for t in list(module.parameters()) + list(module.buffers()):
            if t.device.type != dev.type:
                total += t.numel() * t.element_size()
        return total / 1e9
    except Exception:  # noqa: BLE001 - unreadable: no deduction
        return 0.0


def resident_room_gb(device: Any) -> Optional[float]:
    """GB a resident DiT's device leaves for more images now: CUDA free memory (allocator cache included) less the
    stream reserve; the host's available RAM on CPU; None elsewhere (not priced)."""
    try:
        import torch

        dev = torch.device(device)
        if dev.type == "cuda":
            from .rocm_card_room import mem_get_info

            free, total = mem_get_info(dev)
            cached = torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
            reserve = max(STREAM_RESERVE_GB, STREAM_RESERVE_FRACTION * total / 1e9)
            return max(0.0, (free + max(0, cached)) / 1e9 - reserve)
        if dev.type == "cpu":
            return _host_available_gb()
    except Exception:  # noqa: BLE001 - unpriced: the images render one after another
        return None
    return None


def lockstep_room_gb(
    plan: "H3ImagePlan",
    width: int,
    height: int,
    references: int = 0,
) -> Optional[float]:
    """GB the stream plan leaves past one image's priced working set at this canvas; None without measured pricing.
    The working set is priced from a 4 MP floor; a smaller canvas leaves the floor's per-megapixel share unused."""
    if (
        plan is None
        or plan.placement != PLACE_STREAM
        or plan.working_gb is None
        or plan.layout is None
    ):
        return None
    need = stream_working_gb(plan.layout, width, height, references, plan.vram_gb)
    room = float(plan.working_gb) + max(0.0, float(plan.slack_gb or 0.0)) - need
    mp = width * height / 1e6 * (1 + max(0, int(references)))
    room += STREAM_WORKING_GB_PER_MP * max(0.0, H3_IMAGE_MIN_GENERATION_AREA / 1e6 - mp)
    return max(0.0, room)


def dit_gb_for(scheme: Optional[str], table: bool = True) -> float:
    dense_adaln_gb = 0.0 if table else H3_IMAGE_DIT_BF16_GB - H3_IMAGE_DIT_TABLE_BF16_GB
    if scheme in QUANT_SCHEMES:
        # The AdaLN projections are never quantized: without the table they stay dense bf16.
        return H3_IMAGE_DIT_TABLE_INT8_GB + dense_adaln_gb
    return H3_IMAGE_DIT_TABLE_BF16_GB + dense_adaln_gb


def te_gb_for(scheme: Optional[str]) -> float:
    # Every bf16 encoder this backend loads itself is the read-layer one (load_h3_image_text_encoder).
    return H3_IMAGE_TE_INT8_GB if scheme == "int8" else H3_IMAGE_TE_BF16_READ_GB


# Device-side pieces that are not in the streamed lists: the DiT's refiner, embedders and heads (bf16 refiner,
# 0.8B), the encoder's token embedding + vision tower (1.56 + ~1.2 GB).
DIT_TOP_GB = 2.0
TE_TOP_GB = 3.0
# Parkable once-per-phase pieces (measured: refiner + context embedder 1.49 GiB, vision tower 1.11 GiB).
DIT_REFINER_GB = 1.6
TE_VISION_GB = 1.2
# Per-prompt int8 encoder streamed from its file mapping: only its dense pieces count (int8 layers are reclaimable).
TE_MAPPED_HOST_GB = TE_TOP_GB


def plan_te_host_gb(plan: "H3ImagePlan") -> float:
    return TE_MAPPED_HOST_GB if plan.te_mapped else float(plan.te_gb)


# Least parked first; a parked VAE decodes without tile graphs (they record the weights' addresses).
LAYOUT_TODAY = "today"
LAYOUT_PARKED = "parked"
LAYOUT_PARKED_VAE = "parked+vae"
# Multiply-adds of one DiT block per token (attention 154M + feed-forward 231M).
BLOCK_PARAMS = 385e6
# Measured / priced block time at the int8 GEMM rate (A100: 7.8 ms priced, 11.6 ms measured at 2048x2048).
INT8_BLOCK_EFFICIENCY = 0.67
# Extra decode seconds per 4 MP without tile graphs (A100: 0.47 against 0.33 s).
UNGRAPHED_DECODE_S = 0.15
# Priced saving a more parked layout needs: 10%, or 5% under spread (A100-40: 9.2% priced, 5.6% measured).
PARK_MIN_SAVING = 0.10
PARK_MIN_SAVING_SPREAD = 0.05


def park_setting() -> Optional[bool]:
    raw = (os.environ.get(PARK_ENV) or "auto").strip().lower()
    if raw in ("1", "on", "true", "yes"):
        return True
    if raw in ("0", "off", "false", "no"):
        return False
    return None


def stream_render_seconds(
    *,
    resident: int,
    num_blocks: int,
    block_gb: float,
    steps: int,
    h2d_gib_s: float,
    block_tops: float,
    width: int,
    height: int,
    uploaded_gb: float = 0.0,
    extra_s: float = 0.0,
    kept: int = 0,
    spread: bool = False,
) -> float:
    """``spread`` overlaps copies with compute (the tail formula misprices A100-40: 1.36 vs 1.235 s/step measured)."""
    tokens = max(1, int(width) * int(height) // (H3_IMAGE_VAE_SCALE * 2) ** 2)
    compute = 2.0 * BLOCK_PARAMS * tokens / (max(float(block_tops), 1e-6) * 1e12)
    bandwidth = max(float(h2d_gib_s), 1e-6) * 2**30
    copy = float(block_gb) * 1e9 / bandwidth
    blocks = int(num_blocks)

    def step(streamed: int) -> float:
        streamed = max(0, min(blocks, int(streamed)))
        if spread:
            return max(blocks * compute, streamed * copy)
        return (blocks - streamed) * compute + streamed * max(compute, copy)

    streamed = max(0, blocks - int(resident))
    steps = max(1, int(steps))
    total = step(streamed) + (steps - 1) * step(streamed - max(0, int(kept)))
    return total + float(uploaded_gb) * 1e9 / bandwidth + float(extra_s)


def _choose_layout(
    candidates: list, *, park: Optional[bool], priced: Optional[dict]
) -> tuple[Optional[tuple], str]:
    fitting = [c for c in candidates if c[1] >= 0]
    if park is True:
        fitting = fitting[-1:]
        return (fitting[0], "parked layout forced") if fitting else (None, "")
    if park is False:
        fitting = [c for c in fitting if c[0] == LAYOUT_TODAY]
        return (fitting[0], "parked layouts off") if fitting else (None, "")
    if not fitting:
        return None, ""
    best = fitting[0]
    if best[0] != LAYOUT_TODAY:
        why = (
            "the encoder's embedding + vision tower and the token refiner"
            + (" and VAE" if best[0] == LAYOUT_PARKED_VAE else "")
            + " do not fit beside the streamed blocks all session: they wait in system memory and come in for "
            "their phase"
        )
    else:
        why = "encoder, token refiner and VAE stay on the device"
    if priced is None:
        return best, why + " (link unmeasured)"
    tail = dict(priced, spread = False)
    cost_tail = {
        c[0]: stream_render_seconds(resident = c[2], uploaded_gb = c[3], extra_s = c[4], **tail)
        for c in fitting
    }
    cost = {
        c[0]: stream_render_seconds(
            resident = c[2], uploaded_gb = c[3], extra_s = c[4], kept = c[5] if len(c) > 5 else 0, **priced
        )
        for c in fitting
    }
    chosen = {best[0]: best}
    for prices, floor in ((cost_tail, PARK_MIN_SAVING), (cost, PARK_MIN_SAVING_SPREAD)):
        pick = fitting[0]
        for c in fitting[1:]:
            if c[2] > pick[2] and prices[c[0]] < prices[pick[0]] * (1.0 - floor):
                pick = c
        chosen[pick[0]] = pick
    pick = max(chosen.values(), key = lambda c: fitting.index(c))
    if pick is not best:
        best = pick
        why = f"{pick[0]} layout priced faster"
    numbers = ", ".join(f"{c[0]} {c[2]} resident {cost[c[0]]:.2f} s" for c in fitting)
    return best, (
        f"{why} ({priced['h2d_gib_s']:.1f} GiB/s host-to-device, {priced['block_tops']:.0f} effective TOPS per "
        f"render: {numbers})"
    )


def plan_placement(
    *,
    vram_gb: Optional[float],
    host_gb: Optional[float],
    dit_gb: float,
    te_gb: float,
    vae_gb: float = H3_IMAGE_VAE_GB,
    width: int = 2048,
    height: int = 2048,
    references: int = 0,
    num_blocks: int = 50,
    te_layers: int = 50,
    forced: Optional[str] = None,
    inflight: int = 1,
    h2d_gib_s: Optional[float] = None,
    block_tops: Optional[float] = None,
    steps: int = H3_IMAGE_STEPS,
    park: Optional[bool] = None,
    te_mapped: bool = False,
    te_card_gb: Optional[float] = None,
) -> H3ImagePlan:
    """Pure: VRAM and host budgets (GB, None = unknown/CPU) -> placement, best first:

    - resident: DiT + encoder + VAE + working set fit;
    - dit_resident: the DiT and VAE stay, the encoder's top stays and as many of its layers as fit, the rest stream
      through once per prompt (A100 40 GB with both at int8);
    - sequential: one big component on the card at a time (a DiT larger than the encoder room);
    - stream: DiT blocks stream past the ones that fit, the encoder streams every layer (L4 24 GB).

    Host: the encoder is kept only when it fits beside the DiT, else it loads per prompt and is freed after.
    ``inflight``: streamed members on the device at once (2 with the prefetch streamer: one runs, one copies).

    Stream tier layouts: today's keeps the encoder's embedding + vision tower, the token refiner and the VAE on the
    card for the whole session; the parked ones keep the first two (then the VAE too) on the host and bring each in
    only for its phase (encode, once-per-render refine, decode), so the phases take turns on one room and more DiT
    blocks stay. The least parked layout that fits is taken (an 8 GB card parks everything), and a more parked one
    where the card's measured link (``h2d_gib_s``) and block rate (``block_tops``) price it ``PARK_MIN_SAVING``
    faster (a slow link); ``park`` forces all or none. A card where no layout fits is refused here with what it
    would need.

    ``te_card_gb``: room for the encoder on a second card. It takes no room on this one then, and
    ``te_resident_layers`` counts the layers that second card keeps."""
    reasons = []
    act = activation_gb(width, height, references)
    margin = 1.5
    plan = H3ImagePlan(
        placement = PLACE_RESIDENT,
        dit_gb = dit_gb,
        te_gb = te_gb,
        vae_gb = vae_gb,
        vram_gb = vram_gb,
        host_gb = host_gb,
    )
    if vram_gb is None:
        plan.placement = PLACE_RESIDENT
        reasons.append("no accelerator budget: everything on the compute device")
        plan.reasons = reasons
        return plan
    layer_gb = max(te_gb - TE_TOP_GB, 0.1) / max(1, te_layers)
    block_gb = max(dit_gb - DIT_TOP_GB, 0.1) / max(1, num_blocks)
    inflight = max(1, int(inflight))
    beside = te_card_gb is not None
    te_top, te_vision = (0.0, 0.0) if beside else (TE_TOP_GB, TE_VISION_GB)
    te_window = 0.0 if beside else layer_gb
    card_layers = 0
    if beside:
        from .diffusion_minimax_h3_image_cards import CARD_WORKING_GB

        room = float(te_card_gb) - CARD_WORKING_GB - TE_TOP_GB
        card_layers = te_layers
        if room < layer_gb * te_layers:
            card_layers = max(0, int(room / layer_gb) - inflight)
    if forced in PLACEMENTS:
        choice = forced
        reasons.append(f"placement forced to {forced} by {PLACEMENT_ENV}")
    elif not beside and dit_gb + te_gb + vae_gb + act + margin <= vram_gb:
        choice = PLACE_RESIDENT
        reasons.append(
            f"DiT + encoder + VAE ({dit_gb + te_gb + vae_gb:.1f} GB) fit {vram_gb:.1f} GB"
        )
    elif dit_gb + vae_gb + act + margin + te_top + te_window * inflight <= vram_gb:
        choice = PLACE_DIT_RESIDENT
        reasons.append(
            f"DiT + VAE ({dit_gb + vae_gb:.1f} GB) stay on {vram_gb:.1f} GB; the encoder streams"
        )
    elif not beside and max(dit_gb, te_gb) + vae_gb + act + margin <= vram_gb:
        choice = PLACE_SEQUENTIAL
        reasons.append(
            f"one component at a time: largest {max(dit_gb, te_gb):.1f} GB + working set fits {vram_gb:.1f} GB"
        )
    else:
        choice = PLACE_STREAM
        reasons.append(f"DiT {dit_gb:.1f} GB + working set exceeds {vram_gb:.1f} GB: blocks stream")
    plan.placement = choice
    if choice == PLACE_DIT_RESIDENT:
        spare = vram_gb - dit_gb - vae_gb - act - margin - TE_TOP_GB - layer_gb * inflight
        plan.te_resident_layers = (
            card_layers if beside else max(0, min(te_layers, int(spare / layer_gb)))
        )
        reasons.append(f"{plan.te_resident_layers}/{te_layers} encoder layers stay on the device")
    elif choice == PLACE_STREAM:
        measured = measured_working_set_enabled()

        def _working(layout: str) -> float:
            if not measured:
                return act + margin
            return stream_working_gb(layout, width, height, references, vram_gb)

        spare = vram_gb - _working(LAYOUT_TODAY) - vae_gb - DIT_TOP_GB - te_top - block_gb
        spare -= (inflight - 1) * max(block_gb, te_window)
        # Parked: each phase brings its pieces in, so the peak is the largest phase.
        step_top = DIT_TOP_GB - DIT_REFINER_GB
        phases = [inflight * block_gb, inflight * te_window + te_vision, DIT_REFINER_GB]
        parked_spare = vram_gb - _working(LAYOUT_PARKED) - step_top - vae_gb - max(phases)
        vae_spare = vram_gb - _working(LAYOUT_PARKED_VAE) - step_top - max(phases + [vae_gb])

        def _kept(room: float) -> int:
            return max(0, min(num_blocks, int(room / block_gb)))

        ungraphed = (
            UNGRAPHED_DECODE_S * max(width * height, H3_IMAGE_MIN_GENERATION_AREA) / (2048 * 2048)
        )
        keep_setting = denoise_keep_setting() if pinned_stream_enabled() else 0
        keep_room = {
            LAYOUT_TODAY: 0.0,
            LAYOUT_PARKED: max(phases) - inflight * block_gb,
            LAYOUT_PARKED_VAE: max(phases + [vae_gb]) - inflight * block_gb,
        }

        def _keep(layout: str, resident: int) -> int:
            if keep_setting == 0:
                return 0
            room = _kept(max(0.0, keep_room[layout]))
            if keep_setting is not None:
                room = keep_setting
            return max(0, min(num_blocks - resident, room))

        candidates = [
            (LAYOUT_TODAY, spare, _kept(spare), 0.0, 0.0),
            (LAYOUT_PARKED, parked_spare, _kept(parked_spare), DIT_REFINER_GB, 0.0),
            (LAYOUT_PARKED_VAE, vae_spare, _kept(vae_spare), DIT_REFINER_GB + vae_gb, ungraphed),
        ]
        candidates = [c + (_keep(c[0], c[2]),) for c in candidates]
        priced = None
        if h2d_gib_s and block_tops:
            priced = dict(
                num_blocks = num_blocks,
                block_gb = block_gb,
                steps = steps,
                h2d_gib_s = h2d_gib_s,
                block_tops = block_tops,
                width = width,
                height = height,
                spread = pinned_stream_enabled() and stream_spread_enabled(),
            )
        chosen, why = _choose_layout(candidates, park = park, priced = priced)
        if chosen is None:
            need = _working(LAYOUT_PARKED_VAE) + step_top + max(phases + [vae_gb])
            raise RuntimeError(
                f"MiniMax-H3-Image needs about {need:.1f} GB of free GPU memory at {width}x{height} even with "
                f"every DiT block and encoder layer streamed and the text encoder, token refiner and VAE waiting "
                f"in system memory, and {vram_gb:.1f} GB is free. Free GPU memory (close other GPU applications) "
                f"or use a GPU with more memory."
            )
        layout, room, kept_blocks = chosen[:3]
        parked = layout != LAYOUT_TODAY
        plan.layout = layout
        plan.block_gb = block_gb
        plan.canvas = (int(width), int(height), int(references))
        if measured:
            plan.working_gb = _working(layout)
            plan.slack_gb = max(0.0, room - kept_blocks * block_gb)
        plan.vae_parked = layout == LAYOUT_PARKED_VAE
        plan.parked = parked
        plan.h2d_gib_s = h2d_gib_s
        plan.dit_resident_blocks = kept_blocks
        # The resident blocks hold their room through the encode, so every encoder layer streams (one card).
        plan.te_resident_layers = card_layers
        reasons.append(
            f"{plan.dit_resident_blocks}/{num_blocks} DiT blocks stay on the device; "
            + (
                f"{card_layers}/{te_layers} encoder layers stay on the second card"
                if beside
                else "encoder streams"
            )
        )
        reasons.append(why)
    if host_gb is not None:
        dit_host = {
            PLACE_RESIDENT: 0.0,
            PLACE_DIT_RESIDENT: 0.0,
            PLACE_SEQUENTIAL: dit_gb + vae_gb,
            PLACE_STREAM: block_gb * (num_blocks - int(plan.dit_resident_blocks or 0))
            # the encoder's parked pieces are already in te_gb
            + (DIT_REFINER_GB if plan.parked else 0.0)
            + (vae_gb if plan.vae_parked else 0.0),
        }[choice]
        need = dit_host + te_gb + 4.0
        plan.host_need_gb = need
        # a second card's encoder always takes the deferred path: the eager one places it on this card
        plan.te_kept_on_host = not beside and host_gb >= need
        plan.te_mapped = bool(te_mapped and not plan.te_kept_on_host)
        te_host = plan_te_host_gb(plan)
        if plan.te_mapped:
            plan.host_need_gb = dit_host + te_host + 4.0
        # Loading per prompt only frees the encoder between prompts: each load still holds it whole beside the
        # host-side DiT blocks, so a host below that peak would be OOM-killed on the first prompt.
        peak = dit_host + te_host + 1.0
        if host_gb < peak:
            held = (
                f"{te_host:.1f} GB of the text encoder's dense pieces (its int8 layers stream from the file)"
                if plan.te_mapped
                else f"the {te_gb:.1f} GB text encoder while it loads"
            )
            raise RuntimeError(
                f"MiniMax-H3-Image needs about {peak:.1f} GB of free system memory on this GPU "
                f"({choice} placement: {dit_host:.1f} GB of DiT blocks on the host plus {held}), and "
                f"{host_gb:.1f} GB is available. Close other applications or use a machine with more memory."
            )
        if plan.te_mapped and not beside:
            reasons.append(
                f"host {host_gb:.1f} GB < {need:.1f} GB for the host-side DiT + encoder: the int8 encoder streams "
                f"from its file mapping each prompt ({te_host:.1f} GB of it counted, its layers are page cache)"
            )
        elif not plan.te_kept_on_host and not beside:
            reasons.append(
                f"host {host_gb:.1f} GB < {need:.1f} GB for the host-side DiT + encoder: the encoder loads per prompt"
            )
    plan.reasons = reasons
    return plan


def replan_for_encoder(
    plan: H3ImagePlan,
    te_gb: float,
    plan_args: dict,
    slack_gb: float = 1.0,
) -> H3ImagePlan:
    """The plan again with the encoder's real size when it is larger than the one budgeted (a bf16 fallback for the
    int8 encoder, a local text_encoder/ folder); the plan unchanged otherwise. Raises when no tier fits."""
    if te_gb <= plan.te_gb + slack_gb:
        return plan
    # another encoder than the hosted int8 file: never the mapped accounting
    new = plan_placement(**dict(plan_args, te_gb = te_gb, te_mapped = False))
    vram = plan_args.get("vram_gb")
    if vram is not None and new.placement == PLACE_STREAM and not plan_args.get("forced"):
        floor = activation_gb(plan_args.get("width", 2048), plan_args.get("height", 2048), 0) + 1.5
        floor += H3_IMAGE_VAE_GB + DIT_TOP_GB + TE_TOP_GB
        if vram < floor:
            raise RuntimeError(
                f"MiniMax-H3-Image: the text encoder loaded is {te_gb:.1f} GB (the bf16 one, not Studio's 27.2 GB "
                f"int8 encoder) and no placement fits {vram:.1f} GB of GPU memory with it. Load it with the int8 "
                f"text encoder."
            )
    new.reasons = [
        f"encoder is {te_gb:.1f} GB, not the {plan.te_gb:.1f} GB planned: planned again"
    ] + list(new.reasons)
    logger.warning("diffusion.minimax_h3_image: %s", new.reasons[0])
    return new


_TE_STOP: contextvars.ContextVar[Any] = contextvars.ContextVar("h3_image_te_stop", default = None)


@contextlib.contextmanager
def deferred_te_stop_scope(cancel: Any):
    """Reset on exit, so this render's Stop does not linger on a reused thread."""
    off = _env_off("UNSLOTH_H3_IMAGE_TE_STOP") or not image_stop_enabled()
    token = _TE_STOP.set(None if off else cancel)
    try:
        yield
    finally:
        _TE_STOP.reset(token)


def _check_te_stop() -> None:
    cancel = _TE_STOP.get()
    if cancel is not None and cancel.is_set():
        from .diffusion_families import DIFFUSION_CANCELLED_MSG
        raise RuntimeError(DIFFUSION_CANCELLED_MSG)


def _te_stop_calls(*modules: Any) -> Any:
    if _TE_STOP.get() is None:
        return contextlib.nullcontext()
    return stop_before_calls(modules, _check_te_stop)


class ModuleListStreamer:
    """Pageable streamer: tensors keep identity unless tied, unwrappable or non-strided (clears keeps_parameters)."""

    def __init__(self, modules: Any, device: Any, resident: int) -> None:
        import torch

        self.device = torch.device(device)
        self.handles = []
        self.streamed = 0
        self.keeps_parameters = True
        self.stager: Any = None  # StagedUploads or EncoderReadAhead
        self._host: dict = {}
        self._blocks: dict = {}
        self.left_gemm = 0
        modules = list(modules)
        # host first: rebuilt after a spread pinned streamer, other blocks become resident, so free before placing
        for module in modules[max(0, int(resident)) :]:
            module.to("cpu")
        streamed = [m for i, m in enumerate(modules) if i >= resident]
        seen: dict = {}
        for module in streamed:
            for owner in module.modules():
                for table in (owner._parameters, owner._buffers):
                    for tensor in table.values():
                        if tensor is not None:
                            seen[id(tensor)] = seen.get(id(tensor), 0) + 1
        for index, module in enumerate(modules):
            if index < resident:
                module.to(self.device)
                continue
            entries = []
            for owner in module.modules():
                for kind, table in (("p", owner._parameters), ("b", owner._buffers)):
                    for name, tensor in table.items():
                        if tensor is None:
                            continue
                        # tied: whichever post-hook ran first would point it back
                        host = _host_snapshot(tensor) if seen.get(id(tensor), 0) == 1 else None
                        entries.append([owner, kind, name, tensor, host])
            # only parameters key the int8 routes; a buffer on the per-call swap leaves them on
            if any(host is None and kind == "p" for _o, kind, _n, _t, host in entries):
                self.keeps_parameters = False
            self._host[id(module)] = entries
            self._blocks[id(module)] = module
            self.handles.append(module.register_forward_pre_hook(self._onload))
            # A failed pre-hook can leave part of this block on device; always_call restores host bindings.
            self.handles.append(module.register_forward_hook(self._offload, always_call = True))
            self.streamed += 1

    def _onload(self, module: Any, args: Any) -> None:
        import torch

        from .diffusion_offload_prefetch import _to_device

        # A mapped encode runs long before the first step callback: honour Stop per layer.
        if getattr(self, "_unsloth_role", None) == "text_encoder":
            _check_te_stop()
        for owner, kind, name, tensor, host in self._host[id(module)]:
            if host is None:
                moved = tensor.to(self.device, non_blocking = True)
                if kind == "p":
                    owner._parameters[name] = torch.nn.Parameter(moved, requires_grad = False)
                else:
                    owner._buffers[name] = moved
                continue
            # copied on the current stream, which the block's compute follows: no event to wait on
            moved = self.stager.copy(host) if self.stager is not None else None
            if moved is None:
                moved = _to_device(host, self.device)
            if not _point(tensor, moved):
                self._to_legacy(owner, kind, name, moved)

    def _to_legacy(
        self,
        owner: Any,
        kind: str,
        name: str,
        moved: Any,
        rehome: bool = False,
    ) -> None:
        """Refused wrapper swap: slot goes per-call. ``rehome``: refused on the way back, slot takes ``moved``."""
        import torch

        value = torch.nn.Parameter(moved, requires_grad = False) if kind == "p" else moved
        for entries in self._host.values():
            for entry in entries:
                if entry[0] is owner and entry[2] == name:
                    entry[4] = None
                    if rehome:
                        entry[3] = value
        (owner._parameters if kind == "p" else owner._buffers)[name] = value
        if kind == "p":
            self.keeps_parameters = False
            self._repad(owner)

    def _repad(self, owner: Any) -> None:
        from .diffusion_int8_gemm import _REC
        if _REC not in owner.__dict__:
            return
        for block in self._blocks.values():
            for fqn, child in block.named_modules():
                if child is owner and fqn:
                    parent_name, _, leaf = fqn.rpartition(".")
                    parent = block.get_submodule(parent_name) if parent_name else block
                    if type(parent).__name__ == "H3ImageRowPad":
                        return
                    try:
                        self.left_gemm += wrap_row_multiple(parent, [leaf])
                    except Exception:  # noqa: BLE001 - the stock path still runs, unpadded
                        pass
                    return

    def _offload(self, module: Any, args: Any, output: Any) -> None:
        for owner, kind, name, tensor, host in self._host[id(module)]:
            if host is None:
                (owner._parameters if kind == "p" else owner._buffers)[name] = tensor
            elif not _point_back(tensor, host, check = False):
                self._to_legacy(owner, kind, name, host, rehome = True)

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []
        if self.stager is not None:
            self.stager.close()
        self.stager = None
        # a forward that raised skipped its post-hook: its block may still read device copies
        for entries in self._host.values():
            for owner, kind, name, tensor, host in entries:
                if host is None:
                    (owner._parameters if kind == "p" else owner._buffers)[name] = tensor
                elif not _point_back(tensor, host):
                    self._to_legacy(owner, kind, name, host, rehome = True)


def _pinned_bytes(size: int) -> Any:
    import torch
    return torch.empty(size, dtype = torch.uint8, pin_memory = True)


class StagedUploads:
    """Host tensors to the device through one reused pinned buffer."""

    def __init__(self, device: Any) -> None:
        self.device = device
        self.refused = False
        self._buffer: Any = None

    def copy(self, host: Any) -> Any:
        """``host`` on the device, or None for the direct copy."""
        import torch

        size = host.numel() * host.element_size()
        if (
            self.refused
            or type(host) is not torch.Tensor
            or size < 1 << 16
            or not host.is_contiguous()
        ):
            return None
        try:
            if self._buffer is None or self._buffer.numel() < size:
                self._buffer = None
                self._buffer = _pinned_bytes(size)
        except RuntimeError as exc:
            logger.warning("diffusion.minimax_h3_image: encoder uploads stay direct: %s", exc)
            self.refused = True
            return None
        staged = self._buffer[:size].view(host.dtype).view(host.shape)
        staged.copy_(host)
        # blocking: the next tensor reuses the buffer
        return staged.to(self.device, copy = True)

    def close(self) -> None:
        self._buffer = None

    def move(self, module: Any) -> None:
        """What ``copy`` takes of ``module``; a ``module.to`` after it moves the rest."""
        for tensor in (*module.parameters(), *module.buffers()):
            if tensor.device.type == "cpu":
                moved = self.copy(tensor.data)
                if moved is not None:
                    tensor.data = moved


def _host_snapshot(tensor: Any) -> Any:
    import torch

    from .diffusion_offload_prefetch import _inner, _plain_leaves, _rewrap
    try:
        if any(leaf.layout != torch.strided for leaf in _plain_leaves(tensor)):
            return None
        if not _inner(tensor):
            return tensor.data if type(tensor) in (torch.Tensor, torch.nn.Parameter) else None
        return _rewrap(tensor)
    except Exception:  # noqa: BLE001
        return None


def _swap_into(tensor: Any, source: Any) -> bool:
    """False when torch refuses (weakref): copying only the inner tensors would leave the wrapper on the wrong device."""
    import torch

    marker = tensor.__dict__.get("_is_param")
    if marker is not None:
        source.__dict__["_is_param"] = marker
    try:
        torch.utils.swap_tensors(tensor, source)
    except RuntimeError:
        return False
    return True


def _point(tensor: Any, moved: Any) -> bool:
    from .diffusion_offload_prefetch import _inner

    if _inner(tensor):
        return _swap_into(tensor, moved)
    tensor.data = moved
    return True


def _point_back(
    tensor: Any,
    host: Any,
    check: bool = True,
) -> bool:
    from .diffusion_offload_prefetch import _inner, _rewrap

    if (
        check
        and not _leaves_off(tensor, host)
        and getattr(tensor, "device", None) == getattr(host, "device", None)
    ):
        return True
    inner = _inner(host)
    if inner:
        if _swap_into(tensor, _rewrap(host)):
            return True
        for name, x in inner:
            setattr(tensor, name, x)
        return False
    tensor.data = host
    return True


def _leaves_off(tensor: Any, host: Any) -> bool:
    from .diffusion_offload_prefetch import _plain_leaves

    have = [x.data_ptr() for x in _plain_leaves(tensor)]
    want = [x.data_ptr() for x in _plain_leaves(host)]
    return have != want


PARKED_ATTR = "_unsloth_h3_parked"


def _arena_leaves(tensor: Any) -> list:
    import torch

    from .diffusion_pinned_arena import _plain_leaves

    try:
        leaves = _plain_leaves(tensor)
    except Exception:  # noqa: BLE001
        return []
    if any(type(leaf) not in (torch.Tensor, torch.nn.Parameter) for leaf in leaves):
        return []
    return [
        leaf
        for leaf in leaves
        if leaf.is_contiguous() and leaf.numel() > 0 and not leaf.dtype.is_complex
    ]


def _is_pinned(tensor: Any) -> bool:
    try:
        return bool(tensor.is_pinned())
    except Exception:  # noqa: BLE001
        return False


class HostParked:
    """``module``'s tensors live on the host and on ``device`` only between nested ``enter()``/``leave()``; a tensor
    the phase replaced or recast becomes the new host copy."""

    def __init__(
        self,
        module: Any,
        device: Any,
        *,
        pin: bool = True,
    ) -> None:
        import torch

        self.device = torch.device(device)
        self.module = module
        self.pin = pin
        self.depth = 0
        self.handles: list = []
        self._host: list = []
        self._placed: dict = {}
        self._packed: set = set()
        keys = self._keys()
        arena = self._new_arena(self._get(*key) for key in keys)
        for key in keys:
            tensor = self._get(*key)
            on_host = tensor.device.type == "cpu"
            host = self._to_host(tensor, arena, key)
            del tensor
            self._host.append((*key, host))
            if on_host:
                # the original's storage goes now, not after the loop
                self._place(*key, host)
        self._put(lambda t: t)

    @property
    def bytes(self) -> int:
        return sum(host.numel() * host.element_size() for *_k, host in self._host)

    def _keys(self) -> list:
        return [
            (owner, kind, name)
            for owner in self.module.modules()
            for kind, table in (("p", owner._parameters), ("b", owner._buffers))
            for name, tensor in list(table.items())
            if tensor is not None
        ]

    @staticmethod
    def _get(owner: Any, kind: str, name: str) -> Any:
        return (owner._parameters if kind == "p" else owner._buffers)[name]

    def _new_arena(
        self,
        tensors: Any,
        *,
        repack: bool = False,
    ) -> Any:
        if not self.pin:
            return None
        from .diffusion_pinned_arena import PinnedArena, exact_slabs, pin_arena_enabled

        if not pin_arena_enabled():
            return None
        sizes = [
            leaf.numel() * leaf.element_size()
            for tensor in tensors
            if repack or not _is_pinned(tensor)
            for leaf in _arena_leaves(tensor)
        ]
        if not sum(sizes):
            return None
        return PinnedArena(expected_bytes = sum(sizes), exact_slabs = exact_slabs(sizes))

    def _to_host(
        self,
        tensor: Any,
        arena: Any = None,
        key: Optional[tuple] = None,
        repack: bool = False,
    ) -> Any:
        host = tensor.detach()
        if host.device.type != "cpu":
            host = host.to("cpu")
        if not self.pin:
            return host
        if key is not None:
            self._packed.discard((id(key[0]), key[1], key[2]))
        if (
            arena is not None
            and not getattr(arena, "refused", False)
            and (repack or not _is_pinned(host))
            and _arena_leaves(host)
        ):
            try:
                packed = arena.pin(host)
            except Exception:  # noqa: BLE001
                packed = None
                arena.refused = True
            if packed is not None:
                if key is not None:
                    self._packed.add((id(key[0]), key[1], key[2]))
                return packed
        try:
            host = host.pin_memory()
        except Exception:  # noqa: BLE001
            pass
        return host

    @staticmethod
    def _print(tensor: Any) -> tuple:
        try:
            ptr = tensor.data_ptr()
        except Exception:  # noqa: BLE001 - a tensor subclass: its identity and dtype only
            ptr = None
        return (id(tensor), ptr, tensor.dtype)

    @staticmethod
    def _place(owner: Any, kind: str, name: str, value: Any) -> Any:
        import torch
        if kind == "p":
            value = torch.nn.Parameter(value, requires_grad = False)
            owner._parameters[name] = value
        else:
            owner._buffers[name] = value
        return value

    def _put(self, place: Callable) -> None:
        self._placed = {}
        for owner, kind, name, host in self._host:
            value = self._place(owner, kind, name, place(host))
            self._placed[(id(owner), kind, name)] = (self._print(value), host)

    def _keep_changes(self) -> None:
        keys = self._keys()
        ids = [(id(owner), kind, name) for owner, kind, name in keys]
        placed = [self._placed.get(i) for i in ids]
        stale = [p is None or p[0] != self._print(self._get(*key)) for p, key in zip(placed, keys)]
        # A replaced or dropped arena copy would keep its whole slab alive: repack every arena copy instead.
        repack = any(s and i in self._packed for s, i in zip(stale, ids)) or bool(
            self._packed - set(ids)
        )
        self._packed &= set(ids)
        if not any(stale) and not repack:
            self._host = [(*key, p[1]) for key, p in zip(keys, placed)]
            return
        arena = self._new_arena(
            [
                self._get(*key) if s else p[1]
                for s, key, i, p in zip(stale, keys, ids, placed)
                if s or (repack and i in self._packed)
            ],
            repack = True,
        )
        kept = []
        for s, key, i, p in zip(stale, keys, ids, placed):
            if s:
                kept.append((*key, self._to_host(self._get(*key), arena, key)))
            elif repack and i in self._packed:
                kept.append((*key, self._to_host(p[1], arena, key, repack = True)))
            else:
                kept.append((*key, p[1]))
        del placed
        self._host = kept

    def enter(self) -> None:
        if self.depth == 0:
            try:
                self._put(lambda t: t.to(self.device, non_blocking = True))
            except BaseException:
                # an upload that fails part way (out of memory) puts every tensor back on the host and does not
                # count as an entry, so the caller's retry uploads the whole module again
                self._put(lambda t: t)
                raise
        self.depth += 1

    def leave(self) -> None:
        if self.depth == 0:
            return
        self.depth -= 1
        if self.depth == 0:
            self._keep_changes()
            self._put(lambda t: t)

    def on_forward(self, module: Any) -> "HostParked":
        self.handles.append(module.register_forward_pre_hook(lambda _m, _a: self.enter()))
        self.handles.append(
            module.register_forward_hook(lambda _m, _a, _o: self.leave(), always_call = True)
        )
        return self

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []
        if self.depth:
            self._keep_changes()
        self.depth = 0
        self._put(lambda t: t)


def park_on_host(
    module: Any,
    device: Any,
    *,
    pin: bool = True,
    per_forward: bool = False,
) -> HostParked:
    """Idempotent; ``per_forward`` brings ``module`` in around each forward."""
    parked = module.__dict__.get(PARKED_ATTR)
    if parked is None:
        parked = HostParked(module, device, pin = pin)
        if per_forward:
            parked.on_forward(module)
        module.__dict__[PARKED_ATTR] = parked
    return parked


def unpark(module: Any) -> bool:
    parked = module.__dict__.pop(PARKED_ATTR, None) if module is not None else None
    if parked is None:
        return False
    parked.remove()
    return True


def lookup_on_host(embedding: Any, device: Any) -> None:
    """Host-side embedding lookup; rows go to ``device`` (bit-identical)."""
    import torch

    if embedding.__dict__.get(PARKED_ATTR) is not None:
        return
    embedding.to("cpu")
    dev = torch.device(device)
    handles = [
        embedding.register_forward_pre_hook(
            lambda _m, args: tuple(a.to("cpu") if torch.is_tensor(a) else a for a in args)
        ),
        embedding.register_forward_hook(lambda _m, _a, out: out.to(dev, non_blocking = True)),
    ]

    class _Lookup:
        bytes = 0

        def remove(self) -> None:
            for handle in handles:
                handle.remove()

    embedding.__dict__[PARKED_ATTR] = _Lookup()


def park_session_pieces(pipe: Any, device: Any, plan: H3ImagePlan) -> float:
    """Park the refiner + context embedder (per forward) and a parked VAE (via ``_enter``); returns GB parked."""
    if not plan.parked or plan.placement != PLACE_STREAM:
        return 0.0
    from .host_pinning import host_pinning_allowed

    pin = host_pinning_allowed(device)
    parked = 0
    transformer = getattr(pipe, "transformer", None)
    if transformer is not None:
        for name in ("context_embedder", "token_refiner"):
            child = getattr(transformer, name, None)
            if child is not None:
                parked += park_on_host(child, device, pin = pin, per_forward = True).bytes
    vae = getattr(pipe, "vae", None)
    if vae is not None and plan.vae_parked:
        from .diffusion_vae_canvas import release_graphs

        # tile graphs record the weights' addresses, which change per upload
        release_graphs(vae)
        vae.__dict__["_unsloth_canvas_graphs"] = False
        parked += park_on_host(vae, device, pin = pin).bytes
    _empty_cache()
    return parked / 1e9


def torch_no_grad(fn: Callable) -> Callable:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        import torch
        with torch.no_grad():
            return fn(*args, **kwargs)

    return wrapper


def _pipeline_base() -> Any:
    _close_diffusers_import_window()
    try:
        from diffusers import DiffusionPipeline
    except (
        ImportError
    ):  # diffusers missing: the module still imports (planner, family tables); loading raises
        return object
    return DiffusionPipeline


def _image_output(images: list) -> Any:
    from diffusers.pipelines.pipeline_utils import ImagePipelineOutput
    return ImagePipelineOutput(images = images)


class MiniMaxH3ImagePipeline(_pipeline_base()):
    """Text-to-image and reference editing (1-16 ``<Picture N>`` references) for MiniMax-H3-Image."""

    model_cpu_offload_seq = "text_encoder->transformer->vae"
    _callback_tensor_inputs = ["latents"]
    _optional_components = ["processor"]

    def __init__(
        self,
        transformer: Any,
        vae: Any,
        text_encoder: Any,
        tokenizer: Any,
        scheduler: Any,
        processor: Any = None,
    ) -> None:
        super().__init__()
        self.register_modules(
            transformer = transformer,
            vae = vae,
            text_encoder = text_encoder,
            tokenizer = tokenizer,
            scheduler = scheduler,
            processor = processor,
        )
        self._interrupt = False
        self._num_timesteps = H3_IMAGE_STEPS
        self._unsloth_h3_plan: Optional[H3ImagePlan] = None
        self._unsloth_h3_device: Any = None
        self._unsloth_h3_te_loader: Optional[Callable[[], Any]] = None
        self._unsloth_h3_split_card: Optional[int] = None
        self._unsloth_h3_split: Any = None
        # the encoder a second card keeps between prompts, and its host copies in the making
        self._unsloth_h3_te_kept: Any = None
        self._unsloth_h3_te_fill: Any = None
        self._unsloth_h3_streamers: list = []
        self._unsloth_h3_enter_depth: dict[str, int] = {}
        self._unsloth_h3_last_stats: dict = {}
        self._unsloth_h3_ref_posteriors: "OrderedDict[tuple, Any]" = OrderedDict()
        self._unsloth_h3_ref_stats: dict = {"hits": 0, "misses": 0}

    @property
    def interrupt(self) -> bool:
        return bool(self._interrupt)

    def _device(self) -> Any:
        import torch
        if self._unsloth_h3_device is not None:
            return torch.device(self._unsloth_h3_device)
        try:
            return self._execution_device
        except Exception:  # noqa: BLE001 - no registered module on a device
            return torch.device("cpu")

    def _encoder_card(self) -> Any:
        """The second card the text encoder lives on, or None."""
        ordinal = getattr(self._unsloth_h3_plan, "te_card", None)
        if ordinal is None:
            return None
        import torch

        return torch.device("cuda", int(ordinal))

    def _placement(self) -> str:
        plan = self._unsloth_h3_plan
        return plan.placement if plan is not None else PLACE_RESIDENT

    def _fit_render(self, width: int, height: int, references: int) -> Optional[dict]:
        """Demote resident DiT blocks before a render bigger than planned (one-way). None = nothing to do."""
        plan = self._unsloth_h3_plan
        if plan is None or not measured_working_set_enabled():
            return None
        keep = render_resident_blocks(plan, width, height, references)
        if keep is None:
            return None
        resident = int(plan.dit_resident_blocks or 0)
        if keep >= resident:
            return {"resident": resident}
        self.__dict__.pop("_unsloth_h3_demotion_refusal", None)
        done = demote_dit_blocks(
            self,
            keep,
            f"{width}x{height} with {references} reference(s) needs more working set than planned",
        )
        refusal = self.__dict__.pop("_unsloth_h3_demotion_refusal", None)
        if refusal is not None:
            raise RuntimeError(
                f"MiniMax-H3-Image: a {width}x{height} render with {references} reference picture(s) needs "
                f"{resident - keep} DiT blocks moved off the GPU, and system memory cannot take them: {refusal}. "
                f"Render at a smaller size or with fewer references, or free system memory and load the model "
                f"again."
            )
        return {"resident": int(plan.dit_resident_blocks or 0), "demoted": bool(done)}

    def _oom_demotable(self) -> bool:
        plan = self._unsloth_h3_plan
        return bool(
            plan is not None
            and plan.placement == PLACE_STREAM
            and measured_working_set_enabled()
            and int(plan.dit_resident_blocks or 0) > 0
        )

    def _oom_demote(self, what: str) -> bool:
        """After a stream-tier OOM: stream 4+ more DiT blocks; False when nothing could be given back."""
        plan = self._unsloth_h3_plan
        if not self._oom_demotable():
            return False
        gc.collect()
        _empty_cache()
        resident = int(plan.dit_resident_blocks or 0)
        step = max(4, int(math.ceil(STREAM_RESERVE_GB / max(float(plan.block_gb or 0.4), 1e-3))))
        logger.warning(
            "diffusion.minimax_h3_image: render ran out of GPU memory with %d resident DiT blocks (%s): "
            "streaming %d more and rendering again",
            resident,
            what,
            min(step, resident),
        )
        return demote_dit_blocks(self, max(0, resident - step), "out of memory")

    def _keep_for_denoise(self, jobs: list) -> int:
        plan = self._unsloth_h3_plan
        setting = denoise_keep_setting()
        if (
            plan is None
            or plan.placement != PLACE_STREAM
            or setting == 0
            or self.__dict__.get("_unsloth_h3_keep_off")
        ):
            return 0
        streamer = self._dit_streamer()
        pf = getattr(streamer, "prefetcher", None)
        if pf is None or not callable(getattr(streamer, "keep_for_phase", None)) or not pf.nbytes:
            return 0
        device = self._device()
        if device.type != "cuda":
            return 0
        block = max(pf.nbytes.values())
        streamed = len(streamer.groups)
        if setting is None:
            import torch

            from .rocm_card_room import mem_get_info

            free, _total = mem_get_info(device)
            cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
            working = 0.0
            for job in jobs:
                w, h = job["stats"].get("canvas") or (2048, 2048)
                need = stream_working_gb(
                    plan.layout or LAYOUT_TODAY,
                    int(w),
                    int(h),
                    int(job.get("ref_images", 0)),
                    plan.vram_gb,
                )
                working = max(working, need)
            count = denoise_keep_blocks(
                available_bytes = int(free) + max(0, int(cached)),
                working_bytes = int(working * 1e9),
                window_bytes = int(pf.window),
                block_bytes = int(block),
                streamed = streamed,
            )
        else:
            count = min(streamed, int(setting))
        armed = streamer.keep_for_phase(count) if count else 0
        self.__dict__["_unsloth_h3_keep_armed"] = armed
        for job in jobs:
            job["stats"]["denoise_keep_armed"] = armed
        return armed

    def _keep_oom(self) -> bool:
        if not self.__dict__.pop("_unsloth_h3_keep_armed", 0):
            return False
        self.__dict__["_unsloth_h3_keep_off"] = True
        logger.warning(
            "diffusion.minimax_h3_image: a render that kept streamed DiT blocks through its denoise ran out of GPU "
            "memory: later renders stream them every step"
        )
        return True

    def _release_denoise_keep(self, jobs: Sequence[dict] = ()) -> int:
        streamer = self._dit_streamer()
        pf = getattr(streamer, "prefetcher", None)
        if pf is None or not callable(getattr(streamer, "release_phase", None)):
            return 0
        kept = len(getattr(pf, "kept", None) or ())
        for job in jobs:
            job["stats"]["denoise_kept"] = kept
        released = streamer.release_phase()
        if released:
            _empty_cache()
        return released

    def _enter(self, name: str) -> Any:
        """Put component ``name`` where its phase runs; returns it."""
        module = getattr(self, name, None)
        if (
            name == "text_encoder"
            and self.__dict__.get("_unsloth_h3_split") is not None
            and self._encoder_card() is not None
        ):
            # a prompt needs the room of the block shells; they come back for the denoise
            h3_split.drop(self)
        if module is None and name == "text_encoder" and self._unsloth_h3_te_loader is not None:
            fill = self._unsloth_h3_te_fill
            if fill is not None and not fill.wait():
                self._drop_text_encoder()
            module = self._unsloth_h3_te_kept
            if module is None:
                module = self._unsloth_h3_te_loader()
            self.text_encoder = module
        if module is None:
            return None
        if self._placement() == PLACE_SEQUENTIAL:
            depths = self.__dict__.setdefault("_unsloth_h3_enter_depth", {})
            depth = int(depths.get(name, 0))
            if depth == 0:
                try:
                    module.to(self._device())
                except BaseException:
                    # Module.to can fail after a prefix reached the card, before the phase's finally is active.
                    try:
                        self._leave(name)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("H3-Image failed to return %s to the host: %s", name, exc)
                    raise
            depths[name] = depth + 1
        parked = module.__dict__.get(PARKED_ATTR) if name == "vae" else None
        if parked is not None:
            parked.enter()
        return module

    def _leave(self, name: str) -> None:
        module = getattr(self, name, None)
        if module is None:
            return
        placement = self._placement()
        if placement == PLACE_SEQUENTIAL:
            depths = self.__dict__.setdefault("_unsloth_h3_enter_depth", {})
            depth = int(depths.get(name, 0))
            if depth > 1:
                depths[name] = depth - 1
            else:
                depths.pop(name, None)
                module.to("cpu")
                _empty_cache()
        parked = module.__dict__.get(PARKED_ATTR) if name == "vae" else None
        if parked is not None:
            parked.leave()
        if name == "text_encoder" and self._unsloth_h3_te_loader is not None:
            if self._encoder_card() is not None:
                # stays on the second card for the next prompt; off the pipe, as the prompt cache keys on the encoder
                self._unsloth_h3_te_kept, self.text_encoder = module, None
                return
            del module
            self._drop_text_encoder()

    def _drop_text_encoder(self) -> None:
        fill, self._unsloth_h3_te_fill = self._unsloth_h3_te_fill, None
        if fill is not None:
            fill.close()
        module = self.text_encoder if self.text_encoder is not None else self._unsloth_h3_te_kept
        self.text_encoder = self._unsloth_h3_te_kept = None
        for streamer in list(self._unsloth_h3_streamers):
            if getattr(streamer, "_unsloth_role", None) == "text_encoder":
                streamer.remove()
                streamer._host.clear()
                self._unsloth_h3_streamers.remove(streamer)
        if module is not None:
            free_module_storage(module)
        del module
        gc.collect()
        _empty_cache()

    def _encoder_card_oom(self) -> bool:
        """An encode ran out of memory on the second card: keep fewer layers there, or go back to one card. False when
        the first card cannot make room either."""
        plan = self._unsloth_h3_plan
        from . import diffusion_minimax_h3_image_cards as cards

        self._drop_text_encoder()
        keep = int(plan.te_resident_layers or 0) - cards.OOM_STEP_LAYERS
        if keep >= cards.MIN_CARD_LAYERS:
            plan.te_resident_layers = keep
            logger.warning(
                "diffusion.minimax_h3_image: the prompt encode ran out of memory on cuda:%s: %d layers stay there now",
                plan.te_card,
                keep,
            )
            return True
        return self._leave_encoder_card("the second card ran out of memory")

    def _leave_encoder_card(self, why: str) -> bool:
        """Back to the one-card encoder: the DiT blocks that took its room on the first card stream again."""
        plan = self._unsloth_h3_plan
        self._drop_text_encoder()
        blocks = 0
        if plan.placement == PLACE_STREAM and plan.block_gb:
            layer = max(plan.te_gb - TE_TOP_GB, 0.1) / 50
            room = TE_TOP_GB + stream_inflight() * layer
            blocks = int(math.ceil(room / plan.block_gb))
        elif plan.placement == PLACE_DIT_RESIDENT:
            return False
        keep = max(0, int(plan.dit_resident_blocks or 0) - blocks)
        if blocks and keep < int(plan.dit_resident_blocks or 0):
            if not demote_dit_blocks(self, keep, why):
                return False
        plan.te_card = None
        plan.te_resident_layers = 0
        from .diffusion_minimax_h3_image_cards import record_again

        record_again(self)
        logger.warning("diffusion.minimax_h3_image: text encoder back on one card (%s)", why)
        return True

    def release(self) -> None:
        """Drop every component and streaming hook so an unload frees the card and the host at once (the hooks hold
        the host copies of the streamed blocks)."""
        h3_split.drop(self)
        if self._unsloth_h3_te_kept is not None or self._unsloth_h3_te_fill is not None:
            self._drop_text_encoder()
        for streamer in list(self._unsloth_h3_streamers):
            streamer.remove()
            streamer._host.clear()
        self._unsloth_h3_streamers.clear()
        self.__dict__.setdefault("_unsloth_h3_enter_depth", {}).clear()
        self._unsloth_h3_te_loader = None
        self.__dict__.get("_unsloth_h3_ref_posteriors", OrderedDict()).clear()
        owned = getattr(self, "_unsloth_h3_owned", ())
        for name in ("transformer", "text_encoder", "vae"):
            module = getattr(self, name, None)
            if module is not None:
                for sub in module.modules():
                    parked = sub.__dict__.pop(PARKED_ATTR, None)
                    if parked is not None:
                        parked.remove()
                if name == "vae":
                    # the VAE canvas's tile graphs keep their private pools while anything references the VAE
                    from .diffusion_vae_canvas import release_graphs
                    release_graphs(module)
                if name in owned:
                    free_module_storage(module)
                setattr(self, name, None)
        gc.collect()
        _empty_cache()

    def _processor(self) -> Any:
        if self.processor is not None:
            return self.processor
        raise ValueError(
            "MiniMax-H3-Image editing needs the Qwen3-VL processor (processor/ of the repo)."
        )

    def encode_prompt(
        self,
        prompt: str,
        vision_images: Optional[list] = None,
    ) -> tuple:
        """(prompt_embeds, per-row text tags). Named like diffusers' encoder entry point so ``diffusion_prompt_cache``
        wraps it; the VAE reference latents are sampled per render from a cached posterior (``_encode_references``)."""
        import torch

        tokenizer = self.tokenizer
        token_ids: list[int] = []
        tags: list[int] = []
        vision_inputs: dict = {}
        if vision_images:
            ip = self._processor().image_processor
            pixel_values, grid_thw = vision_pixel_values(
                vision_images,
                int(getattr(ip, "patch_size", 16)),
                int(getattr(ip, "temporal_patch_size", 2)),
                int(getattr(ip, "merge_size", 2)),
            )
            merge = int(getattr(ip, "merge_size", 2)) ** 2
            start = tokenizer.convert_tokens_to_ids("<|vision_start|>")
            pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
            end = tokenizer.convert_tokens_to_ids("<|vision_end|>")
            for index, grid in enumerate(grid_thw):
                label = tokenizer(f"Picture {index + 1}: ", add_special_tokens = False)["input_ids"]
                block = [start] + [pad] * (int(grid.prod()) // merge) + [end]
                token_ids += label + block
                tags += [H3_IMAGE_TEXT_TAG] * len(label) + [H3_IMAGE_IMAGE_TAG] * len(block)
            vision_inputs = {"pixel_values": pixel_values, "image_grid_thw": grid_thw}
        prompt_ids = tokenizer(prompt, add_special_tokens = False)["input_ids"] if prompt else []
        token_ids += prompt_ids
        tags += [H3_IMAGE_TEXT_TAG] * len(prompt_ids)
        if not token_ids:
            # nothing to condition on (empty prompt, no references): one pad token, tagged as text
            token_ids = [int(tokenizer.convert_tokens_to_ids(H3_IMAGE_EMPTY_TOKEN))]
            tags = [H3_IMAGE_TEXT_TAG]
        together = h3_shared_encode.SharedEncode(self, prompt)
        while True:
            card = self._encoder_card()
            try:
                # kernels and their workspaces follow the current device
                with torch.cuda.device(card) if card is not None else contextlib.nullcontext():
                    embeds = self._run_encoder(
                        token_ids, vision_inputs, card or self._device(), together
                    )
            except torch.OutOfMemoryError:
                if card is None and not together.dropped:
                    raise
                # leave the handler first: its traceback holds the failed encode's tensors
            else:
                if card is not None:
                    # not inside the scope above: an unindexed "cuda" would mean the second card there
                    embeds = embeds.to(self._device())
                break
            if together.dropped:
                # the waiting prompts took the room: once more without them, every layer where it was
                together.dropped = False
                _empty_cache()
                continue
            if not self._encoder_card_oom():
                raise RuntimeError(
                    "MiniMax-H3-Image: the text encoder ran out of memory on the second GPU and the first one has no "
                    "room for it. Close other applications on the second GPU, or select one GPU, and load the model "
                    "again."
                )
        together.store(self._device())
        return embeds, torch.tensor(tags, dtype = torch.long)

    def _run_encoder(self, token_ids: list, vision_inputs: dict, device: Any, together: Any) -> Any:
        encoder = self._enter("text_encoder")
        try:
            model = encoder.model
            vision = getattr(getattr(model, "visual", None), "blocks", None) or ()
            layers = getattr(getattr(model, "language_model", None), "layers", None) or ()
            with (
                _te_stop_calls(*vision, *layers),
                together.beside(encoder, self.processor, H3_IMAGE_TEXT_ENCODER_LAYER, device),
            ):
                embeds = qwen3vl_hidden_state(
                    encoder,
                    self.processor,
                    token_ids,
                    vision_inputs,
                    layer = H3_IMAGE_TEXT_ENCODER_LAYER,
                    device = device,
                )
            if self._unsloth_h3_te_fill is not None:
                self._unsloth_h3_te_fill.start()
            return embeds
        finally:
            self._leave("text_encoder")

    def _encode(self, prompt: str, vision_images: Optional[list]) -> tuple:
        return self.encode_prompt(prompt, vision_images)

    def _streamer_stats(self) -> dict:
        """Per role: pinned prefetch counters, or {"pageable": n}."""
        out = {}
        for streamer in self._unsloth_h3_streamers:
            role = getattr(streamer, "_unsloth_role", "?")
            read = getattr(streamer, "stats", None)
            out[role] = read() if callable(read) else {"pageable": int(streamer.streamed)}
        return out

    def _prompt_cache_hits(self) -> int:
        cache = getattr(self, "_unsloth_prompt_cache", None)
        stats = getattr(cache, "stats", None)
        return int(stats.get("hits", 0)) if isinstance(stats, dict) else 0

    def _cached_references(self, images: list, device: Any) -> Optional[list]:
        """Cached latents if every picture hits, else None; a miss counts and reorders nothing."""
        import numpy as np

        cache = self.__dict__.get("_unsloth_h3_ref_posteriors")
        vae = getattr(self, "vae", None)
        if not images or not cache or vae is None or not ref_cache_enabled():
            return None
        vae_dtype = reference_encode_dtype(device, vae)
        r = H3_IMAGE_VAE_SCALE
        keys = []
        for image in images:
            array = np.asarray(image)
            if array.shape[0] % (2 * r) or array.shape[1] % (2 * r):
                return None
            key = _reference_cache_key(image, array, vae, vae_dtype, device)
            if key not in cache:
                return None
            keys.append(key)
        stats = self.__dict__.setdefault("_unsloth_h3_ref_stats", {"hits": 0, "misses": 0})
        out = []
        for key in keys:
            cache.move_to_end(key)
            stats["hits"] += 1
            out.append(cache[key])
        return out

    def _encode_references(self, images: list) -> list:
        """Normalized reference latents ``(1, C, h, w)`` float32, one per picture (sized to multiples of 32 by
        ``prepare_references``). The posterior sample is seeded, so the whole latent is cached per picture."""
        import numpy as np
        import torch

        device = self._device()
        cached = self._cached_references(images, device)
        if cached is not None:
            return cached
        vae = self._enter("vae")
        try:
            vae_dtype = reference_encode_dtype(device, vae)
            encoder = getattr(vae, "encoder", None)
            if isinstance(encoder, torch.nn.Module) and _module_dtype(encoder) != vae_dtype:
                set_encoder_dtype(vae, vae_dtype)
            mean = torch.tensor(H3_IMAGE_PIXEL_MEAN, device = device).view(1, -1, 1, 1)
            std = torch.tensor(H3_IMAGE_PIXEL_STD, device = device).view(1, -1, 1, 1)
            lmean = torch.tensor(vae.config.latents_mean, device = device).view(1, -1, 1, 1)
            lstd = torch.tensor(vae.config.latents_std, device = device).view(1, -1, 1, 1)
            out = []
            r = H3_IMAGE_VAE_SCALE
            for image in images:
                array = np.asarray(image)
                if array.shape[0] % (2 * r) or array.shape[1] % (2 * r):
                    raise ValueError(
                        f"a reference must be sized to multiples of {2 * r} pixels, got {array.shape[1]}x{array.shape[0]}"
                    )
                key = (
                    _reference_cache_key(image, array, vae, vae_dtype, device)
                    if ref_cache_enabled()
                    else None
                )
                cache = self.__dict__.setdefault("_unsloth_h3_ref_posteriors", OrderedDict())
                stats = self.__dict__.setdefault("_unsloth_h3_ref_stats", {"hits": 0, "misses": 0})
                latents = cache.get(key) if key is not None else None
                if latents is not None:
                    cache.move_to_end(key)
                    stats["hits"] += 1
                else:
                    picture = picture_float(array).to(device)
                    posterior = vae.encode(
                        reference_vae_pixels(picture, vae_dtype, mean, std), return_dict = False
                    )[0]
                    if vae_dtype != torch.float32 and not bool(
                        torch.isfinite(posterior.parameters).all()
                    ):
                        # fp16 overflowed on this picture: this load encodes in float32 from now on
                        logger.warning(
                            "diffusion.minimax_h3_image: fp16 VAE encode overflowed; using float32"
                        )
                        vae._unsloth_h3_encode_fp32 = True
                        vae_dtype = torch.float32
                        set_encoder_dtype(vae, vae_dtype)
                        posterior = vae.encode(
                            reference_vae_pixels(picture, vae_dtype, mean, std), return_dict = False
                        )[0]
                        if key is not None:
                            key = (key[0], str(vae_dtype)) + key[2:]
                    latents = reference_posterior_latents(posterior, lmean, lstd)
                    del posterior, picture
                    if key is not None:
                        stats["misses"] += 1
                        cache[key] = latents
                        while len(cache) > REF_CACHE_ENTRIES:
                            cache.popitem(last = False)
                out.append(latents)
            return out
        finally:
            self._leave("vae")

    @staticmethod
    def prepare_references(images: Any, source_resize: Optional[bool] = None) -> tuple[list, list]:
        """(VAE copies, encoder copies) of the references, upright RGB, LANCZOS-resized to each short-edge rule. Picture
        1 first goes through the reference edit workflow's 4 MP rescale (``reference_source_picture``) unless
        ``source_resize`` (default ``source_resize_enabled()``) is off; a copy that keeps its size stays float."""
        from PIL import Image, ImageOps

        if images is None:
            return [], []
        items = images if isinstance(images, (list, tuple)) else [images]
        if len(items) > H3_IMAGE_MAX_REFERENCES:
            raise ValueError(
                f"MiniMax-H3-Image takes at most {H3_IMAGE_MAX_REFERENCES} reference images, got {len(items)}."
            )
        prepared = []
        for image in items:
            if not isinstance(image, Image.Image):
                raise ValueError("MiniMax-H3-Image references must be PIL images.")
            image = ImageOps.exif_transpose(image).convert("RGB")
            if min(image.size) < H3_IMAGE_CANVAS_MULTIPLE:
                raise ValueError(
                    f"A reference image needs at least {H3_IMAGE_CANVAS_MULTIPLE} pixels on each side, got {image.size}."
                )
            prepared.append(image)

        def resize(image: Any, lo: int, hi: int) -> Any:
            size = size_short_edge(*picture_size(image), lo, hi)
            return image if picture_size(image) == size else lanczos_resize(image, size)

        rescale_first = bool(prepared) and (
            source_resize_enabled() if source_resize is None else source_resize
        )
        vae_images, vision_images = [], []
        for index, image in enumerate(prepared):
            _check_te_stop()
            source = index == 0 and rescale_first
            key = (source, image.size, hashlib.blake2b(image.tobytes(), digest_size = 16).hexdigest())
            copies = _PREPARED_PICTURES.get(key)
            if copies is None:
                picture = reference_source_picture(image) if source else image
                vae_copy = resize(picture, *H3_IMAGE_REFERENCE_SHORT_EDGE)
                vision_copy = resize(picture, *H3_IMAGE_VISION_SHORT_EDGE)
                if source and (vae_copy is picture or vision_copy is picture):
                    # digest once: the latent and prompt caches both key on it
                    digested = _DigestedPicture.of(picture)
                    vae_copy = digested if vae_copy is picture else vae_copy
                    vision_copy = digested if vision_copy is picture else vision_copy
                copies = (vae_copy, vision_copy)
                _PREPARED_PICTURES[key] = copies
                while len(_PREPARED_PICTURES) > PREPARED_PICTURE_ENTRIES:
                    _PREPARED_PICTURES.popitem(last = False)
            else:
                _PREPARED_PICTURES.move_to_end(key)
            vae_images.append(copies[0])
            vision_images.append(copies[1])
        return vae_images, vision_images

    @h3_shared_encode.forgets_call_prompts
    def __call__(
        self,
        prompt: Any = None,
        image: Any = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: Optional[int] = H3_IMAGE_STEPS,
        guidance_scale: float = H3_IMAGE_GUIDANCE,
        negative_prompt: Any = None,
        num_images_per_prompt: int = 1,
        generator: Any = None,
        latents: Any = None,
        output_type: str = "pil",
        return_dict: bool = True,
        callback_on_step_end: Optional[Callable] = None,
        callback_on_step_end_tensor_inputs: Optional[list] = None,
        min_generation_area: Optional[int] = None,
        max_sequence_length: int = H3_IMAGE_MAX_SEQUENCE_LENGTH,
        row_images: Any = None,
    ) -> Any:
        """``row_images``: per-prompt reference image(s) (None = text-to-image), replacing the shared ``image``."""
        import torch

        steps = H3_IMAGE_STEPS if num_inference_steps is None else num_inference_steps
        if (
            isinstance(steps, bool)
            or int(steps) != steps
            or not 1 <= int(steps) <= H3_IMAGE_MAX_STEPS
        ):
            raise ValueError(
                f"MiniMax-H3-Image takes 1 to {H3_IMAGE_MAX_STEPS} steps (its distilled head bank); "
                f"got num_inference_steps={num_inference_steps}."
            )
        steps = int(steps)
        if guidance_scale is not None and float(guidance_scale) != H3_IMAGE_GUIDANCE:
            raise ValueError(
                "MiniMax-H3-Image is guidance-distilled: guidance_scale must be 1 (no CFG)."
            )
        if negative_prompt:
            logger.info(
                "diffusion.minimax_h3_image: negative prompt ignored (the model has no unconditional branch)"
            )
        prompts = [prompt] if isinstance(prompt, str) else list(prompt or [])
        if not prompts or any(not isinstance(p, str) for p in prompts):
            raise ValueError(
                "MiniMax-H3-Image needs a prompt (an empty one conditions on the references only)."
            )
        jobs = [p for p in prompts for _ in range(max(1, int(num_images_per_prompt or 1)))]
        shared = not isinstance(generator, list)
        generators = [generator] * len(jobs) if shared else generator
        if len(generators) != len(jobs):
            raise ValueError(f"got {len(generators)} generators for {len(jobs)} images")
        if row_images is None:
            vae_refs, vision_refs = self.prepare_references(image)
            height, width = self._output_size(image, vae_refs, height, width)
            per_job = None
        else:
            if image is not None:
                raise ValueError("MiniMax-H3-Image takes `image` or `row_images`, not both.")
            row_images = list(row_images)
            if len(row_images) != len(prompts):
                raise ValueError(f"got {len(row_images)} row_images for {len(prompts)} prompts")
            per_prompt = []
            for refs in row_images:
                vae_j, vision_j = self.prepare_references(refs)
                per_prompt.append((vae_j, vision_j, *self._output_size(refs, vae_j, height, width)))
            n = max(1, int(num_images_per_prompt or 1))
            per_job = [spec for spec in per_prompt for _ in range(n)]
            vae_refs, vision_refs, height, width = per_job[0]
        self._interrupt = False
        self.__dict__[h3_shared_encode.CALL_PROMPTS_ATTR] = (
            () if vision_refs or per_job is not None else tuple(prompts)
        )
        images = []
        done = 0
        refusal = self._together_refusal(len(jobs), (width, height, steps))
        self._unsloth_h3_together_refusal = refusal
        if refusal is None:
            done, finished = self._render_together(
                jobs,
                generators,
                shared,
                vae_refs,
                vision_refs,
                height,
                width,
                latents,
                min_generation_area,
                steps,
                callback_on_step_end,
                callback_on_step_end_tensor_inputs or ["latents"],
                output_type,
                per_job = per_job,
            )
            images.extend(finished)
            if done < 0:
                jobs = []  # interrupted
        elif len(jobs) > 1:
            logger.debug(
                "diffusion.minimax_h3_image: %d images render one after another (%s)",
                len(jobs),
                refusal,
            )
        for index, (text, gen) in enumerate(zip(jobs, generators)):
            if index < done:
                continue
            if per_job is not None:
                vae_refs, vision_refs, height, width = per_job[index]
            args = (
                text,
                vae_refs,
                vision_refs,
                height,
                width,
                gen,
                latents if index == 0 else None,
                min_generation_area,
                steps,
                callback_on_step_end,
                callback_on_step_end_tensor_inputs or ["latents"],
                output_type,
            )
            pixels = self._render_one_retrying(args, index if shared else 0)
            if pixels is None:
                break
            images.extend(pixels)
        if output_type == "pt" and images and isinstance(images[0], torch.Tensor):
            images = torch.stack(images)
        if not return_dict:
            return (images,)
        return _image_output(images)

    def _render_one_retrying(self, args: tuple, batch_index: int) -> Optional[list]:
        import torch

        oom = None
        kept = False
        try:
            return self._render_one(*args, batch_index = batch_index)
        except torch.OutOfMemoryError as exc:
            # retry outside this handler: its traceback holds the failed render's tensors
            kept = self._keep_oom()
            if not kept and not self._oom_demotable():
                raise
            oom = str(exc).splitlines()[0][:160] if str(exc) else type(exc).__name__
        if kept:
            gc.collect()
            _empty_cache()
            oom = None
            try:
                return self._render_one(*args, batch_index = batch_index)
            except torch.OutOfMemoryError as exc:
                if not self._oom_demotable():
                    raise
                oom = str(exc).splitlines()[0][:160] if str(exc) else type(exc).__name__
        if not self._oom_demote(oom):
            raise torch.OutOfMemoryError(oom)
        return self._render_one(*args, batch_index = batch_index)

    @staticmethod
    def _output_size(image: Any, vae_refs: list, height: Any, width: Any) -> tuple:
        """No size: an edit takes Picture 1's reference edit size (as the API and UI); text-to-image 2048x2048."""
        if not vae_refs:
            default_w, default_h = H3_IMAGE_DEFAULT_SIZE, H3_IMAGE_DEFAULT_SIZE
        elif source_resize_enabled():
            first = image[0] if isinstance(image, (list, tuple)) else image
            default_w, default_h = reference_edit_size(*upright_size(first))
        else:
            default_w, default_h = picture_size(vae_refs[0])
        return int(height or default_h), int(width or default_w)

    @torch_no_grad
    def _render_together(
        self,
        jobs: list,
        generators: list,
        shared: bool,
        vae_refs: list,
        vision_refs: list,
        height: int,
        width: int,
        latents: Any,
        min_generation_area: Optional[int],
        steps: int,
        callback: Optional[Callable],
        callback_inputs: list,
        output_type: str,
        per_job: Optional[list] = None,
    ) -> tuple:
        """Render ``jobs`` in lockstep groups the plan has room for: ``(images done, their pixels)``, -1 done when
        interrupted. Jobs are set up one at a time and join the group while the plan has room for every image's
        state (one that does not fit is set up again for the next group); a group of one, or one that runs out of
        memory, leaves the rest to separate renders. ``per_job`` overrides the shared refs and size per image."""
        import torch

        def setup(index: int) -> dict:
            refs_v, refs_e, out_h, out_w = (
                (vae_refs, vision_refs, height, width) if per_job is None else per_job[index]
            )
            job = self._render_setup(
                jobs[index],
                refs_v,
                refs_e,
                out_h,
                out_w,
                generators[index],
                latents if index == 0 else None,
                min_generation_area,
                steps,
                index if shared else 0,
            )
            # each image steps its own scheduler; the next set-up resets the pipe's
            job["scheduler"] = copy.deepcopy(self.scheduler)
            job["out_size"] = (out_h, out_w)
            return job

        done, out = 0, []
        while len(jobs) - done >= 2:
            group: list = []
            oom = None
            pixels = None
            try:
                # set-up (prompt / reference encode, per-image state) can run out of memory too: same fallback
                group.append(setup(done))
                room = self._together_room(group[0])
                while room is not None and done + len(group) < len(jobs):
                    nxt = setup(done + len(group))
                    if not self._lockstep_fits(group + [nxt], room):
                        del nxt  # over the room: set up again when its turn comes
                        break
                    group.append(nxt)
                if len(group) < 2:
                    logger.info(
                        "diffusion.minimax_h3_image: no room to denoise %d images together: one after another",
                        len(jobs) - done,
                    )
                    del group
                    return done, out
                pixels = self._render_lockstep(
                    group,
                    callback,
                    callback_inputs,
                    output_type,
                    height,
                    width,
                    cap = self._batch_cap(group, room),
                )
            except torch.OutOfMemoryError as exc:
                # fall back outside this handler: its traceback holds the failed render's tensors
                self._keep_oom()
                oom = str(exc).splitlines()[0][:160] if str(exc) else type(exc).__name__
            if oom is not None:
                count = len(group)
                del group
                gc.collect()
                _empty_cache()
                logger.warning(
                    "diffusion.minimax_h3_image: %d images together ran out of GPU memory (%s): rendering them "
                    "one after another",
                    count,
                    oom,
                )
                return done, out
            if pixels is None:
                return -1, out
            for one in pixels:
                out.extend(one)
            done += len(group)
        return done, out

    @torch_no_grad
    def _render_one(
        self,
        prompt: str,
        vae_refs: list,
        vision_refs: list,
        height: int,
        width: int,
        generator: Any,
        latents: Any,
        min_generation_area: Optional[int],
        steps: int,
        callback: Optional[Callable],
        callback_inputs: list,
        output_type: str,
        batch_index: int = 0,
    ) -> Optional[list]:
        job = self._render_setup(
            prompt,
            vae_refs,
            vision_refs,
            height,
            width,
            generator,
            latents,
            min_generation_area,
            steps,
            batch_index,
        )
        transformer = self._enter("transformer")
        job["t1"] = time.perf_counter()
        try:
            self._denoise_setup(job, transformer)
            self._keep_for_denoise([job])
            h3_split.arm(self, transformer, [job])
            for i, t in enumerate(job["timesteps"]):
                _check_te_stop()
                if self.interrupt:
                    return None
                velocity = h3_split.step(self, transformer, **self._step_inputs(job, i))[0]
                self._step_update(job, velocity, i, t)
                if callback is not None:
                    callback(self, i, t, self._step_payload(job, callback_inputs))
        finally:
            transformer.__dict__.pop(h3_split.SPLIT_ATTR, None)
            self._release_denoise_keep([job])
            self._leave("transformer")
        return self._render_finish(job, height, width, output_type)

    def _render_setup(
        self,
        prompt: str,
        vae_refs: list,
        vision_refs: list,
        height: int,
        width: int,
        generator: Any,
        latents: Any,
        min_generation_area: Optional[int],
        steps: int,
        batch_index: int = 0,
    ) -> dict:
        """One image's render up to its denoise loop: canvas, encode, noise, references, layout, schedule."""
        import torch

        stats: dict = {"canvas": None}
        t0 = time.perf_counter()
        self.__dict__.pop("_unsloth_h3_keep_armed", None)
        device = self._device()
        if min_generation_area is None:
            m = H3_IMAGE_CANVAS_MULTIPLE
            if height <= 0 or width <= 0 or height % m or width % m:
                raise ValueError(
                    f"MiniMax-H3-Image renders at multiples of {m} pixels, got {width}x{height}."
                )
            canvas_h, canvas_w = height, width
        else:
            canvas_h, canvas_w = canvas_size(height, width, min_generation_area)
        stats["canvas"] = (canvas_w, canvas_h)
        stats["fit"] = self._fit_render(canvas_w, canvas_h, len(vae_refs))
        hits = self._prompt_cache_hits()
        _check_te_stop()
        embeds, text_tags = self.encode_prompt(prompt, vision_refs)
        _check_te_stop()
        stats["encode_s"] = time.perf_counter() - t0
        stats["encode_cached"] = self._prompt_cache_hits() > hits
        patch = tuple(self.transformer.config.patch_size)
        channels = int(self.vae.config.latent_channels) if self.vae is not None else 24
        lh, lw = canvas_h // H3_IMAGE_VAE_SCALE, canvas_w // H3_IMAGE_VAE_SCALE
        shape = (1, channels, 1, lh, lw)
        seed = request_seed(generator)
        stats["seed"] = seed
        if latents is None:
            noise = initial_noise(shape, seed, batch_index).to(device)
        else:
            noise = latents.to(device, torch.float32).reshape(shape)
        target_rows = patchify(noise, patch)
        ref_hits = int(self.__dict__.get("_unsloth_h3_ref_stats", {}).get("hits", 0))
        reference_latents = self._encode_references(vae_refs) if vae_refs else []
        if vae_refs:
            stats["reference_cached"] = (
                int(self.__dict__.get("_unsloth_h3_ref_stats", {}).get("hits", 0)) - ref_hits
            )
        grids = [tuple(r.shape[-2:]) for r in reference_latents]
        pos, tags, image_idx, text_idx, n_ref = build_packed_layout(text_tags, grids, lh, lw, patch)
        if reference_latents:
            cond = []
            for ref in reference_latents:
                ref_rows = patchify(ref.to(device, torch.float32)[:, :, None], patch)
                ref_noise = reference_noise(ref_rows, seed).to(device)
                cond.append(
                    self.scheduler.scale_noise(ref_rows, H3_IMAGE_REFERENCE_NOISE_AUG, ref_noise)
                )
            cond = torch.cat(cond)
            if cond.shape[0] != n_ref:
                raise ValueError(
                    f"layout reserved {n_ref} reference rows, references packed {cond.shape[0]}"
                )
            rows = torch.cat([cond, target_rows])
        else:
            rows = target_rows
        self.scheduler.set_timesteps(steps, device = device)
        timesteps = self.scheduler.timesteps
        self._num_timesteps = len(timesteps)
        seq = int(image_idx.numel() + text_idx.numel())
        plan = row_timestep_plan(timesteps.cpu(), seq, image_idx[:n_ref])
        pos_dtype = torch.float64 if device.type in ("cpu", "cuda") else torch.float32
        fields = {
            "position_ids": pos.to(device, pos_dtype),
            "token_tags": tags.to(device),
            "image_indices": image_idx.to(device),
            "text_indices": text_idx.to(device),
        }
        return {
            "stats": stats,
            "t0": t0,
            "device": device,
            "embeds": embeds,
            "steps": steps,
            "patch": patch,
            "channels": channels,
            "lh": lh,
            "lw": lw,
            "rows": rows,
            "n_ref": n_ref,
            "ref_images": len(vae_refs),
            "image_idx": image_idx,
            "seq": seq,
            "text_rows": int(text_idx.numel()),
            "plan": plan,
            "fields": fields,
            "timesteps": timesteps,
            "scheduler": self.scheduler,
        }

    def _denoise_setup(self, job: dict, transformer: Any) -> None:
        """The per-render pieces that need the transformer: compute dtype, refined text, the head bank, x."""
        stats, device, scheduler = job["stats"], job["device"], job["scheduler"]
        steps, image_idx, n_ref = job["steps"], job["image_idx"], job["n_ref"]
        dtype = _module_dtype(transformer, skip_fp32 = True)
        prompt_embeds = job["embeds"].to(device = device, dtype = dtype)
        extra: dict = {}
        ours = h3_image_forward_active(transformer)
        if ours:
            if target_head_enabled():
                extra["output_indices"] = image_idx[n_ref:].to(device)
            if refiner_cache_enabled():
                # the text rows do not change across steps: refine them once per render
                extra["text_embeds"] = refined_text(transformer, prompt_embeds)
        stats["refiner_cached"] = "text_embeds" in extra
        stats["steps"] = steps
        grid = scheduler.head_grid
        sample_sigmas = scheduler.sigmas.cpu()
        bank = getattr(transformer, PDD_BANK_ATTR, None)
        if bank is None and steps != H3_IMAGE_STEPS:
            install_pdd_head_bank(transformer)
            bank = getattr(transformer, PDD_BANK_ATTR, None)
        spans = [pdd_head_span(s, sample_sigmas, grid) for s in scheduler.model_sigmas]
        if bank is not None and any(stop - start != 1 for start, stop in spans):
            bank = tuple(t.to(device) for t in bank)
        else:
            # every step spans one grid interval: pdd_proj_out[k] already is the reference's head for it
            bank = None
        if bank is not None and not ours:
            raise ValueError(
                f"MiniMax-H3-Image renders {steps} steps through its own forward (blended heads), and this "
                "transformer's forward is wrapped."
            )
        stats["pdd_blended_steps"] = sum(stop - start != 1 for start, stop in spans)
        # sampler state stays float32 in x; rows = the model input in the compute dtype, as the reference casts it
        job.update(
            dtype = dtype,
            prompt_embeds = prompt_embeds,
            extra = extra,
            ours = ours,
            grid = grid,
            sample_sigmas = sample_sigmas,
            bank = bank,
            spans = spans,
            x = job["rows"][n_ref:].clone(),
        )

    def _step_inputs(self, job: dict, i: int) -> dict:
        """The transformer keyword arguments of step ``i`` (writes this step's model input into the rows)."""
        unique, index = job["plan"][i]
        start, _stop = job["spans"][i]
        extra, device, rows = job["extra"], job["device"], job["rows"]
        if job["bank"] is not None:
            extra["head"] = pdd_head_weights(
                job["bank"], job["scheduler"].model_sigmas[i], job["sample_sigmas"], job["grid"]
            )
        rows[job["n_ref"] :] = model_io(job["x"], job["dtype"])
        return dict(
            hidden_states = rows[None],
            encoder_hidden_states = job["prompt_embeds"],
            timestep = unique.to(device),
            timestep_indices = index.to(device),
            pdd_step_index = start,
            return_dict = False,
            **job["fields"],
            **extra,
        )

    @staticmethod
    def _step_update(job: dict, velocity: Any, i: int, t: Any) -> None:
        if "output_indices" not in job["extra"]:
            velocity = velocity[:, job["n_ref"] :]
        velocity = model_io(velocity[0], job["dtype"]).float()
        job["x"] = job["scheduler"].step(velocity, t, job["x"])[0]

    @staticmethod
    def _step_payload(job: dict, callback_inputs: list) -> dict:
        if "latents" not in callback_inputs:
            return {}
        view = unpatchify(job["x"], job["lh"], job["lw"], job["channels"], job["patch"])
        return {"latents": view}

    def _render_finish(self, job: dict, height: int, width: int, output_type: str) -> list:
        import torch

        stats, device = job["stats"], job["device"]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        stats["denoise_s"] = time.perf_counter() - job["t1"]
        _check_te_stop()
        t2 = time.perf_counter()
        final = unpatchify(job["x"], job["lh"], job["lw"], job["channels"], job["patch"])
        if output_type == "latent":
            self._unsloth_h3_last_stats = stats
            return [final[0]]
        images = self._decode(final, height, width, output_type)
        stats["decode_s"] = time.perf_counter() - t2
        vae_stats = getattr(self.vae, "__dict__", {}).get("_unsloth_canvas_stats")
        if vae_stats:
            stats["vae"] = dict(vae_stats)
        stats["total_s"] = time.perf_counter() - job["t0"]
        stats["streamers"] = self._streamer_stats()
        self._unsloth_h3_last_stats = stats
        return images

    def _dit_streamer(self) -> Any:
        return next(
            (
                s
                for s in self._unsloth_h3_streamers
                if getattr(s, "_unsloth_role", None) == "transformer"
            ),
            None,
        )

    def _lockstep_refusal(self, images: int) -> Optional[str]:
        """Why ``images`` images of one request cannot share their streamed block uploads; None = they can."""
        if images < 2:
            return "one image"
        if not lockstep_enabled():
            return f"{LOCKSTEP_ENV}=0"
        if self._placement() != PLACE_STREAM:
            return "the DiT is not streamed"
        streamer = self._dit_streamer()
        if streamer is None or int(getattr(streamer, "streamed", 0) or 0) <= 0:
            return "no DiT block streams"
        if not h3_image_forward_active(self.transformer):
            return "the transformer's forward is wrapped"
        if not (
            target_head_enabled()
            or refiner_cache_enabled()
            or self.transformer.__dict__.get(FP16_CONTRACT_ATTR)
        ):
            return "the stock forward runs each image"
        return None

    def _together_refusal(
        self,
        images: int,
        shape: Optional[tuple] = None,
    ) -> Optional[str]:
        """Why ``images`` images cannot denoise together; None = they can. ``shape``: the call's (width, height,
        steps), which a resident DiT's Auto batched forward needs a race verdict for."""
        if images < 2 or self._placement() == PLACE_STREAM:
            return self._lockstep_refusal(images)
        if self._placement() == PLACE_SEQUENTIAL:
            return self._sequential_refusal()
        mode = h3_batch.batched_mode()
        if mode == h3_batch.MODE_OFF:
            return "the batched forward is off (forced by the env or a race arm)"
        if mode == h3_batch.MODE_AUTO and (
            shape is None or self._measured_size(images, *shape) is None
        ):
            return "no race on this card measured the batched forward faster at this size"
        if self._placement() not in (PLACE_RESIDENT, PLACE_DIT_RESIDENT):
            return "the DiT is offloaded"
        if not h3_image_forward_active(self.transformer):
            return "the transformer's forward is wrapped"
        if not (
            target_head_enabled()
            or refiner_cache_enabled()
            or self.transformer.__dict__.get(FP16_CONTRACT_ATTR)
        ):
            return "the stock forward runs each image"
        if self._compiled_blocks():
            return "compiled blocks (a new batch would recompile on the request)"
        return None

    def _sequential_refusal(self) -> Optional[str]:
        """Sequential tier: why images cannot denoise together (one DiT upload for all); None = they can."""
        if not lockstep_enabled():
            return f"{LOCKSTEP_ENV}=0"
        if not h3_image_forward_active(self.transformer):
            return "the transformer's forward is wrapped"
        if not (
            target_head_enabled()
            or refiner_cache_enabled()
            or self.transformer.__dict__.get(FP16_CONTRACT_ATTR)
        ):
            return "the stock forward runs each image"
        return None

    def _compiled_blocks(self) -> bool:
        return "h3_compiled" in (getattr(self, "_unsloth_h3_speed_levers", None) or ())

    def _together_room(self, job: dict) -> Optional[float]:
        if self._placement() == PLACE_STREAM:
            return self._lockstep_room(job)
        room = resident_room_gb(job["device"])
        if room is not None and self._placement() == PLACE_SEQUENTIAL:
            # DiT is on the host now: its room is taken when the denoise brings it in
            room = max(0.0, room - _module_gb_off(self.transformer, job["device"]))
        return room

    def _measured_size(
        self,
        images: int,
        width: Any,
        height: Any,
        steps: Any,
        canvas: Any = None,
    ) -> Optional[int]:
        """Auto: ``images`` when a race on this load and card measured them faster as one batched call at this shape."""
        from .diffusion_minimax_h3_image_batch_race import measured_size
        try:
            return measured_size(self, width, height, steps, images, canvas)
        except Exception:  # noqa: BLE001 - no verdict: lockstep
            return None

    def _jobs_measured_size(self, jobs: list) -> Optional[int]:
        """``_measured_size`` for set-up jobs: one output size, step count and canvas, else None."""
        first = jobs[0]
        keys = {
            (
                tuple(job.get("out_size") or ()),
                int(job["steps"]),
                tuple(job["stats"].get("canvas") or ()),
            )
            for job in jobs
        }
        if len(keys) != 1 or not first.get("out_size"):
            return None
        out_h, out_w = first["out_size"]
        return self._measured_size(
            len(jobs), out_w, out_h, int(first["steps"]), first["stats"].get("canvas")
        )

    def _batch_cap(self, jobs: list, room: Optional[float]) -> int:
        if room is None or len(jobs) < 2 or self._compiled_blocks():
            return 1
        mode = h3_batch.batched_mode()
        if mode == h3_batch.MODE_OFF:
            return 1
        measured = self._jobs_measured_size(jobs) if mode == h3_batch.MODE_AUTO else None
        if mode == h3_batch.MODE_AUTO and measured is None:
            return 1
        config = self.transformer.config
        hidden = int(getattr(config, "hidden_size", 5376))
        rope = 6 * int(getattr(config, "rope_freq_dim", 16))
        state = max(
            lockstep_state_gb(
                job["seq"],
                job["text_rows"],
                int(job["rows"].shape[0]),
                int(job["rows"].shape[-1]),
                hidden,
                rope,
            )
            for job in jobs
        )
        heads_dim = int(getattr(config, "num_attention_heads", 0) or 0) * int(
            getattr(config, "attention_head_dim", 0) or 0
        )
        row = max(
            h3_batch.batched_row_gb(
                job["seq"],
                hidden,
                int(
                    getattr(config, "ffn_dim", 0)
                    or getattr(config, "ffn_hidden_size", 0)
                    or 4 * hidden
                ),
                heads_dim or None,
            )
            for job in jobs
        )
        return h3_batch.batch_cap(
            len(jobs), room, state, row, max(int(job["seq"]) for job in jobs), measured = measured
        )

    def _lockstep_room(self, job: dict) -> Optional[float]:
        """GB the plan leaves for more images beside ``job`` (set up), None = not priced."""
        canvas_w, canvas_h = job["stats"]["canvas"]
        # the plan prices whole reference images; n_ref counts their packed patch rows
        return lockstep_room_gb(self._unsloth_h3_plan, canvas_w, canvas_h, job["ref_images"])

    def _lockstep_fits(self, jobs: list, room: float) -> bool:
        """Whether every image past the first of ``jobs`` (set up) fits ``room``, each priced as the largest."""
        config = self.transformer.config
        each = max(
            lockstep_state_gb(
                job["seq"],
                job["text_rows"],
                int(job["rows"].shape[0]),
                int(job["rows"].shape[-1]),
                int(getattr(config, "hidden_size", 5376)),
                6 * int(getattr(config, "rope_freq_dim", 16)),
            )
            for job in jobs
        )
        return (len(jobs) - 1) * each <= float(room)

    @torch_no_grad
    def _render_lockstep(
        self,
        jobs: list,
        callback: Optional[Callable],
        callback_inputs: list,
        output_type: str,
        height: int,
        width: int,
        cap: int = 1,
    ) -> Optional[list]:
        """Denoise ``jobs`` together, same-layout images batched up to ``cap`` rows per block call; a streamed block
        uploads once per step. Callback gets the first image's latents. None = interrupted."""
        transformer = self._enter("transformer")
        t1 = time.perf_counter()
        gate = None
        batches = [[j] for j in range(len(jobs))]
        try:
            streamer = self._dit_streamer()
            gate = LockstepGate(transformer.transformer_blocks, getattr(streamer, "handles", ()))
            transformer.__dict__[LOCKSTEP_GATE_ATTR] = gate
            # The first image steps the pipe's own scheduler (a step callback reads it), freshly set as its copy was.
            first = jobs[0]
            self.scheduler.set_timesteps(first["steps"], device = first["device"])
            first["scheduler"] = self.scheduler
            for job in jobs:
                job["t1"] = t1
                self._denoise_setup(job, transformer)
            if cap > 1:
                batches = h3_batch.batch_groups(jobs, cap)
                if h3_batch.batched_mode() == h3_batch.MODE_AUTO and len(batches) != 1:
                    # Auto's verdict covers one call of every image; layout groups are sizes nobody raced
                    batches = [[j] for j in range(len(jobs))]
            self._keep_for_denoise(jobs)
            if len(batches) == len(jobs):
                h3_split.arm(self, transformer, jobs)
            statics = None
            for i, t in enumerate(jobs[0]["timesteps"]):
                _check_te_stop()
                if self.interrupt:
                    return None
                calls = [self._step_inputs(job, i) for job in jobs]
                if statics is None:
                    statics = [h3_batch.merged_static([calls[j] for j in b]) for b in batches]
                merged = [
                    h3_batch.merge_step_calls([calls[j] for j in b], static)
                    for b, static in zip(batches, statics)
                ]
                if len(merged) == 1:
                    outputs = h3_split.step(self, transformer, **merged[0])
                else:
                    outputs = h3_split.step(self, transformer, **merged[0], lockstep = merged[1:])
                for b, output in zip(batches, outputs):
                    for j, velocity in zip(b, h3_batch.split_rows(output, len(b))):
                        self._step_update(jobs[j], velocity, i, t)
                if callback is not None:
                    callback(self, i, t, self._step_payload(jobs[0], callback_inputs))
        finally:
            transformer.__dict__.pop(LOCKSTEP_GATE_ATTR, None)
            transformer.__dict__.pop(h3_split.SPLIT_ATTR, None)
            if gate is not None:
                gate.remove()
            self._release_denoise_keep(jobs)
            self._leave("transformer")
        out = []
        shape = [len(b) for b in batches]
        group_vae = (
            output_type != "latent"
            and len(jobs) >= 2
            and group_vae_decode_enabled()
            and getattr(self, "vae", None) is not None
        )
        if group_vae:
            self._enter("vae")
        try:
            for job in jobs:
                job["stats"]["lockstep"] = len(jobs)
                job["stats"]["batched"] = shape
                out_h, out_w = job.get("out_size") or (height, width)
                out.append(self._render_finish(job, out_h, out_w, output_type))
        finally:
            if group_vae:
                self._leave("vae")
        return out

    def _decode(self, latents: Any, height: int, width: int, output_type: str) -> list:
        import numpy as np
        import torch
        from PIL import Image

        device = self._device()
        vae = self._enter("vae")
        try:
            lmean = torch.tensor(vae.config.latents_mean, device = device).view(1, -1, 1, 1)
            lstd = torch.tensor(vae.config.latents_std, device = device).view(1, -1, 1, 1)
            z = latents.to(device, torch.float32) * lstd + lmean
            image = vae.decode(z.to(_decoder_input_dtype(vae)), return_dict = False)[0]
        finally:
            self._leave("vae")
        mean = torch.tensor(H3_IMAGE_PIXEL_MEAN, device = image.device).view(1, -1, 1, 1)
        std = torch.tensor(H3_IMAGE_PIXEL_STD, device = image.device).view(1, -1, 1, 1)
        image = (image.float() * std + mean).clamp(0, 1)
        # Truncated to 8 bits as the reference saves it; only the opt-in canvas floor resizes the 8-bit image back.
        u8 = (image * 255).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        out = []
        for frame in u8:
            pil = Image.fromarray(frame)
            if pil.size != (width, height):
                pil = pil.resize((width, height), resample = Image.LANCZOS)
            out.append(pil)
        if output_type == "pil":
            return out
        arrays = [np.asarray(p).astype(np.float32) / 255.0 for p in out]
        if output_type == "np":
            return arrays
        return [torch.from_numpy(a).permute(2, 0, 1) for a in arrays]


def _module_dtype(module: Any, skip_fp32: bool = False) -> Any:
    import torch
    for name, p in module.named_parameters():
        if not p.is_floating_point():
            continue
        if (
            skip_fp32
            and p.dtype == torch.float32
            and any(k in name for k in ("proj_in", "time_embedder", "pdd_proj_out", "rope"))
        ):
            continue
        return p.dtype
    return torch.float32


# "1" lets the loader run on any device (the CPU tests, diagnostics); Studio refuses everything but CUDA / ROCm.
ALLOW_ANY_DEVICE_ENV = "UNSLOTH_H3_IMAGE_ALLOW_ANY_DEVICE"
H3_IMAGE_GGUF_REPO = "unsloth/MiniMax-H3-Image-GGUF"


def h3_image_device_refusal(device: Any) -> Optional[str]:
    """The pipeline load refusal for a device it cannot run on, else None. The 33B DiT and the 33B conditioner are
    streamed and quantized through CUDA (NVIDIA, or AMD through ROCm); elsewhere the GGUFs run on sd.cpp."""
    kind = str(getattr(device, "type", device) or "").split(":")[0].strip().lower()
    if kind == "cuda" or os.environ.get(ALLOW_ANY_DEVICE_ENV, "").strip() == "1":
        return None
    where = {"mps": "Apple Silicon", "cpu": "the CPU", "": "this machine"}.get(
        kind, f"this {kind} device"
    )
    return (
        f"MiniMax-H3-Image needs an NVIDIA or AMD GPU and cannot run on {where} yet: its 33B image model and 33B "
        f"text encoder are streamed and quantized through CUDA or ROCm. Load {H3_IMAGE_GGUF_REPO} instead, which "
        f"runs on the native stable-diffusion.cpp engine, or use a machine with an NVIDIA or AMD GPU."
    )


def _free_tensor_storage(tensor: Any) -> bool:
    """Swap ``tensor`` in place for an empty one, so its storage goes even while some other object still holds the
    tensor (plain tensors through ``.data``, torchao subclasses through ``swap_tensors``)."""
    import torch

    empty = torch.empty(0, dtype = tensor.dtype)
    try:
        if type(tensor) in (torch.Tensor, torch.nn.Parameter) and type(tensor.data) is torch.Tensor:
            tensor.data = empty
            return True
        replacement = (
            torch.nn.Parameter(empty, requires_grad = False)
            if isinstance(tensor, torch.nn.Parameter) or type(tensor) is not torch.Tensor
            else empty
        )
        torch.utils.swap_tensors(tensor, replacement)
        return True
    except Exception:  # noqa: BLE001 - teardown is best effort; dropping the module still frees an unshared tensor
        return False


def free_module_storage(module: Any) -> int:
    """Empty every parameter and buffer of a component this pipeline owns, in place: an unload must not depend on
    every outside reference (a retained frame, a cached closure) having let go of the module first."""
    freed = 0
    for sub in module.modules():
        for table in (sub._parameters, sub._buffers):
            for tensor in list(table.values()):
                if tensor is not None and tensor.numel():
                    freed += int(_free_tensor_storage(tensor))
    return freed


def _empty_cache() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            from .diffusion_cuda_graph import empty_cache_synced
            empty_cache_synced(torch)  # the second card may still run on memory this gives back
    except Exception:  # noqa: BLE001 - best effort
        pass


def qwen3vl_hidden_state(
    text_encoder: Any,
    processor: Any,
    token_ids: list,
    vision_inputs: dict,
    *,
    layer: int,
    device: Any,
) -> Any:
    """``hidden_states[layer]`` of the Qwen3-VL conditioner for one tokenized presentation. Calls
    ``text_encoder.model`` (the head is never needed) and builds ``mm_token_type_ids`` only where the installed
    transformers takes them (5.x); 4.57 derives the vision layout from the pad tokens."""
    import torch

    config = getattr(text_encoder.config, "text_config", text_encoder.config)
    if int(config.num_hidden_layers) <= layer:
        raise ValueError(
            f"MiniMax-H3 conditions on hidden_states[{layer}], which needs more than {layer} decoder layers; "
            f"the encoder has {config.num_hidden_layers}."
        )
    model = text_encoder.model
    hook = getattr(text_encoder, "_hf_hook", None)
    if hook is not None and hasattr(hook, "pre_forward"):
        hook.pre_forward(text_encoder)
    input_ids = torch.tensor([token_ids], dtype = torch.long, device = device)
    kwargs: dict = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "use_cache": False,
        "output_hidden_states": False,
    }
    params = inspect.signature(model.forward).parameters
    if (
        "mm_token_type_ids" in params
        and processor is not None
        and hasattr(processor, "create_mm_token_type_ids")
    ):
        kwargs["mm_token_type_ids"] = torch.tensor(
            processor.create_mm_token_type_ids([token_ids]), dtype = torch.long, device = device
        )
    from .h3_vision_fp32 import h3_vision_float32, vision_pixel_dtype

    # pixels stay float32 for the float32 vision tower (UNSLOTH_H3_VISION_FP32=0: the conditioner dtype)
    pixel_dtype = vision_pixel_dtype(_module_dtype(text_encoder))
    for name, value in (vision_inputs or {}).items():
        kwargs[name] = (
            value.to(device, pixel_dtype) if name.startswith("pixel_") else value.to(device)
        )
    # hidden_states[layer] is the output of decoder layer ``layer - 1``: captured by a hook instead of keeping every
    # layer's states (~10 GB with 16 references), and the layers past it are cut for the call.
    language_model = getattr(model, "language_model", None)
    layers = getattr(language_model, "layers", None)
    if layers is None or len(layers) < layer:
        kwargs["output_hidden_states"] = True
        with h3_vision_float32(model):
            return model(**kwargs).hidden_states[layer]
    captured: dict = {}

    def _capture(_module: Any, _args: Any, output: Any) -> None:
        captured["h"] = output[0] if isinstance(output, (tuple, list)) else output
        raise _ReadLayerReached()

    handle = layers[layer - 1].register_forward_hook(_capture)
    try:
        with h3_vision_float32(model):
            model(**kwargs)
    except _ReadLayerReached:
        pass
    finally:
        handle.remove()
    if "h" not in captured:
        raise RuntimeError(f"the conditioner never ran decoder layer {layer - 1}")
    return captured["h"]


class _ReadLayerReached(Exception):
    """Stops the conditioner once the read layer has run: nothing after it is used."""


# Metadata a hosted table-form checkpoint declares (the prequant_repos extension point), mirroring video's curve form.
ADALN_FORM_KEY = "adaln_form"
ADALN_GRID_FORM = "grid_table"
ADALN_GRID_KEY = "adaln_grid"


def _hub_files(
    repo_id: str,
    patterns: Sequence[str],
    *,
    hf_token: Optional[str],
    cache_dir: Optional[str],
    local_files_only: bool,
    cancel_event: Optional[Any] = None,
) -> Path:
    """Local root holding ``patterns`` of ``repo_id`` (a local folder is used as is)."""
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Cancelled")
    if os.path.isdir(str(repo_id)):
        return Path(repo_id)
    from huggingface_hub import snapshot_download

    from .diffusion_families import pinned_revision_kwargs

    root = snapshot_download(
        repo_id,
        allow_patterns = list(patterns),
        token = hf_token,
        cache_dir = cache_dir,
        local_files_only = local_files_only,
        max_workers = 8,
        **pinned_revision_kwargs(repo_id),
    )
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Cancelled")
    return Path(root)


def dense_dit_cached(root: Path) -> bool:
    """Every file load_h3_image_transformer opens is already under ``root``."""
    native = _native_layout(root, "transformer", DIFFUSERS_TRANSFORMER_SUBFOLDER)
    if native and not (root / PDD_HEADS_FILE).is_file():
        return False
    try:
        shards = native_shard_map(
            root / ("transformer" if native else DIFFUSERS_TRANSFORMER_SUBFOLDER)
        )
    except Exception:  # noqa: BLE001 - unreadable counts as missing
        return False
    return bool(shards) and all(path.is_file() for path in set(shards.values()))


def _native_layout(root: Path, native: str, converted: str) -> bool:
    """True to read ``root/native``: whenever it is there, else only when no converted copy is."""
    return (root / native / "config.json").is_file() or not (
        root / converted / "config.json"
    ).is_file()


def _read_json(path: Path) -> dict:
    with open(path, "r", encoding = "utf-8") as f:
        return json.load(f)


def native_shard_map(transformer_dir: Path) -> dict[str, Path]:
    """``{native key: shard path}`` from the index, else from every shard's header."""
    index = transformer_dir / "model.safetensors.index.json"
    if index.is_file():
        weight_map = _read_json(index).get("weight_map") or {}
        return {k: transformer_dir / v for k, v in weight_map.items()}
    from safetensors import safe_open

    out: dict[str, Path] = {}
    for shard in sorted(transformer_dir.glob("*.safetensors")):
        with safe_open(str(shard), framework = "pt", device = "cpu") as f:
            for key in f.keys():
                out[key] = shard
    if not out:
        raise FileNotFoundError(f"no transformer safetensors under {transformer_dir}")
    return out


class _ShardReader:
    """Keeps one mmap'd ``safe_open`` per shard; ``get`` materialises a single tensor."""

    def __init__(self, shard_map: dict[str, Path]) -> None:
        self.map = shard_map
        self._open: dict[Path, Any] = {}
        self.bytes_read = 0

    def get(self, key: str) -> Any:
        from safetensors import safe_open

        path = self.map[key]
        handle = self._open.get(path)
        if handle is None:
            handle = safe_open(str(path), framework = "pt", device = "cpu")
            self._open[path] = handle
        tensor = handle.get_tensor(key)
        self.bytes_read += tensor.numel() * tensor.element_size()
        return tensor

    def close(self) -> None:
        self._open.clear()


def _assign(module: Any, state: dict, *, where: str) -> None:
    missing, unexpected = module.load_state_dict(state, strict = False, assign = True)
    if unexpected:
        raise KeyError(f"{where}: unexpected keys {sorted(unexpected)[:5]}")
    stranded = [
        n for n, p in list(module.named_parameters()) + list(module.named_buffers()) if p.is_meta
    ]
    if stranded:
        raise KeyError(f"{where}: no checkpoint tensor for {sorted(stranded)[:5]}")


def _cast(tensor: Any, key: str, dtype: Any) -> Any:
    """Mixed precision as released: the fp32 modules stay fp32, the block stack follows ``dtype``."""
    import torch

    if not tensor.is_floating_point():
        return tensor
    if key.startswith(("proj_in.", "time_embedder.", "pdd_proj_out.")):
        return tensor.to(torch.float32)
    return tensor.to(dtype)


def _write_codes_(quantized: Any, weight: Any) -> None:
    """Remake a torchao weight's codes from float32 ``weight`` (used up) at the per-row scale it already has."""
    # torchao <= 0.17 nests its int8 weight: activation wrapper > affine tensor > plain layout
    inner = getattr(quantized, "original_weight_tensor", quantized)
    inner = getattr(inner, "tensor_impl", inner)
    codes = inner.qdata if hasattr(inner, "qdata") else inner.int_data
    scaled = weight.div_(inner.scale.to(weight.dtype).reshape(-1, 1))
    if codes.dtype.is_floating_point:
        scaled.clamp_(-448.0, 448.0)
    else:
        scaled.round_().clamp_(-127.0, 127.0)
    codes.copy_(scaled)


def quantize_block_(block: Any, scheme: str, *, device: Any) -> int:
    """Quantize the six big Linears of one block in place on ``device`` (ConvRot-rotated for int8)."""
    import torch
    from torch import nn
    from torchao.quantization import quantize_

    from .diffusion_transformer_quant import _make_quant_config

    names = [
        n
        for n, m in block.named_modules()
        if isinstance(m, nn.Linear) and n in QUANT_LINEAR_SUFFIXES
    ]
    if not names:
        return 0
    modules = dict(block.named_modules())
    dtype = next((p.dtype for p in block.parameters() if p.dtype != torch.float32), torch.float32)
    exact = {}  # merged LoRAs: the float32 weights the codes are made from, on a layer that computes in ``dtype``
    for name in names:
        weight = modules[name].weight
        if weight.dtype == torch.float32 != dtype:
            exact[name] = weight.data
            modules[name].weight = nn.Parameter(weight.to(dtype), requires_grad = False)
    block.to(device)
    rotatable = []
    if scheme == "int8":
        from .diffusion_convrot import rotate_convrot_weight_, rotate_linears_
        rotatable = [n for n in names if modules[n].in_features % CONVROT_GROUP == 0]
        rotate_linears_(block, rotatable, CONVROT_GROUP)
    wanted = set(names)
    quantize_(block, _make_quant_config(scheme), filter_fn = lambda module, fqn: fqn in wanted)
    for name in list(exact):
        dense = types.SimpleNamespace(weight = exact.pop(name).to(device))
        if name in rotatable:
            rotate_convrot_weight_(dense, CONVROT_GROUP)
        _write_codes_(modules[name].weight, dense.weight)
    wrap_row_multiple(block, names)
    return len(names)


# cuBLASLt refuses some int8 row counts and torchao silently falls back to fp32, so pad rows to 32.
ROW_MULTIPLE = 32


def _is_float8_linear(linear: Any) -> bool:
    """fp8 GEMMs (torch._scaled_mm, unit-scale, Triton) have no row floor, so the int8 row pad would only copy x."""
    import torch

    from .diffusion_quant_pad import _weight_tensors

    fp8 = tuple(
        getattr(torch, name)
        for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
        if hasattr(torch, name)
    )
    for tensor in _weight_tensors(linear):
        if "Float8" in type(tensor).__name__:
            return True
        qdata = getattr(tensor, "qdata", None)
        if getattr(qdata, "dtype", None) in fp8:
            return True
    return False


def _row_pad_class() -> Any:
    from torch import nn
    class H3ImageRowPad(nn.Module):
        """Pads a quantized Linear's rows to a multiple of ``ROW_MULTIPLE`` by repeating row 0, then drops them. Exact:
        every row's activation scale is its own (per-row dynamic quantization), so the kept rows are unchanged."""

        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: Any) -> Any:
            import torch

            lead = x.shape[:-1]
            flat = x.reshape(-1, x.shape[-1])
            m = flat.shape[0]
            pad = (-m) % ROW_MULTIPLE
            if pad and m:
                flat = torch.cat([flat, flat[:1].expand(pad, -1)], dim = 0)
                out = self.inner(flat)[:m]
            else:
                out = self.inner(flat)
            return out.reshape(*lead, out.shape[-1])

        def __getattr__(self, name: str) -> Any:
            try:
                return super().__getattr__(name)
            except AttributeError:
                if name == "inner":
                    raise
                return getattr(self._modules["inner"], name)

    return H3ImageRowPad


_ROW_PAD_CLASS: Any = None


def wrap_row_multiple(module: Any, names: Sequence[str]) -> int:
    """Wrap each named per-row int8 Linear in the row pad (fp8 stays bare); returns the count."""
    global _ROW_PAD_CLASS
    from .diffusion_quant_pad import activation_granularity_is_per_row, is_quantized_linear

    if _ROW_PAD_CLASS is None:
        _ROW_PAD_CLASS = _row_pad_class()
    wrapped = 0
    for fqn in names:
        parent_name, _, leaf = fqn.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        linear = getattr(parent, leaf)
        if not is_quantized_linear(linear) or activation_granularity_is_per_row(linear) is not True:
            continue
        if _is_float8_linear(linear):
            continue
        setattr(parent, leaf, _ROW_PAD_CLASS(linear))
        wrapped += 1
    return wrapped


def restore_row_pads(transformer: Any) -> int:
    """Re-wrap per-row int8 Linears the fused GEMM install unwrapped in the row pad; returns the count."""
    count = 0
    for block in getattr(transformer, "transformer_blocks", None) or ():
        names = []
        for fqn in tuple(QUANT_LINEAR_SUFFIXES) + ("attn.to_qkv",):
            parent_name, _, leaf = fqn.rpartition(".")
            try:
                parent = block.get_submodule(parent_name) if parent_name else block
            except AttributeError:
                continue
            child = parent._modules.get(leaf)
            if child is None or type(child).__name__ == "H3ImageRowPad":
                continue
            names.append(fqn)
        if names:
            count += wrap_row_multiple(block, names)
    return count


def _auto_scheme_by_fit(
    vram_gb: Optional[float],
    width: int,
    height: int,
    host_gb: Optional[float],
    te_gb: Optional[float],
    inflight: int,
) -> tuple[Optional[str], str]:
    """Auto picks bf16 DiT only if it fits beside the encoder (te_gb), else int8."""
    need = H3_IMAGE_DIT_TABLE_BF16_GB + activation_gb(width, height) + 1.5
    if vram_gb is not None and vram_gb >= need:
        if te_gb is None:
            return None, f"auto: bf16 DiT ({H3_IMAGE_DIT_TABLE_BF16_GB} GB) fits {vram_gb:.1f} GB"
        try:
            placement = plan_placement(
                vram_gb = vram_gb,
                host_gb = host_gb,
                dit_gb = dit_gb_for(None, adaln_table_enabled()),
                te_gb = te_gb,
                width = width,
                height = height,
                inflight = inflight,
            ).placement
        except RuntimeError:  # no bf16 placement fits this host at all
            placement = None
        if placement in (PLACE_RESIDENT, PLACE_DIT_RESIDENT):
            return (
                None,
                f"auto: bf16 DiT ({H3_IMAGE_DIT_TABLE_BF16_GB} GB) stays on {vram_gb:.1f} GB",
            )
        return (
            "int8",
            f"auto: beside the {te_gb:.1f} GB encoder the bf16 DiT would not stay on {vram_gb:.1f} GB "
            f"({placement or 'no placement fits'}), int8 ConvRot",
        )
    return (
        "int8",
        f"auto: bf16 DiT would not fit {vram_gb if vram_gb is not None else 0:.1f} GB, int8 ConvRot",
    )


def _rocm_fp8_capable(dev: Any) -> bool:
    """MI300-class ROCm cards (gfx94x / gfx95x) report compute capability 9.4 / 9.5."""
    import torch
    try:
        return (9, 4) <= tuple(torch.cuda.get_device_capability(dev)) < (10, 0)
    except Exception:
        return False


def resolve_dit_scheme(
    requested: Optional[str],
    *,
    device: Any,
    vram_gb: Optional[float],
    width: int = 2048,
    height: int = 2048,
    host_gb: Optional[float] = None,
    te_gb: Optional[float] = None,
    inflight: int = 1,
    measured_bf16: bool = True,
    hosted_int8: bool = False,
    rdna_probe: bool = True,
) -> tuple[Optional[str], str]:
    """(scheme or None for bf16, reason). Auto on NVIDIA: int8 beats bf16 even where bf16 fits (RTX PRO 6000 2048px,
    2.30 vs 3.52 s/image); ROCm, pre-Turing and sm_100 keep the fit-based pick, except an RDNA card that reads the
    hosted INT8-ConvRot DiT as native W8A8 (``hosted_int8``: the load can take that file; measured on gfx1151).
    ``rdna_probe=False`` (the download plan, before eviction) skips the allocating RDNA kernel probe."""
    import torch

    req = (requested or "auto").strip().lower()
    if req in ("bf16", "none", "off", "dense"):
        return None, "bf16 requested"
    dev = torch.device(device)
    if dev.type != "cuda":
        if req in QUANT_SCHEMES:
            return None, f"{req} needs a CUDA device; {dev.type} runs bf16"
        return None, f"{dev.type}: bf16"
    from .diffusion_precision import torchao_quantize_importable

    # Not a bare import: on Windows ROCm torchao is Studio's stub, which imports but cannot quantize.
    if not torchao_quantize_importable():
        # an RDNA card reads the hosted INT8-ConvRot DiT without torchao (diffusion_minimax_h3_image_rdna)
        if req == "int8" and _rdna_reason(dev, probe = False) is not None:
            return "int8", "int8 requested"
        if req not in QUANT_SCHEMES and hosted_int8:
            from .diffusion_minimax_h3_image_rdna import rdna_h3_image_auto_reason
            rdna_auto = rdna_h3_image_auto_reason(dev, probe = rdna_probe)
            if rdna_auto is not None and (
                _rdna_stream_enabled()
                or _int8_dit_stays_resident(vram_gb, width, height, host_gb, te_gb, inflight)
            ):
                return "int8", rdna_auto
        return None, "torchao unavailable: bf16"
    if req == "fp8":
        from core._torchao_stub import torch_is_rocm

        if torch_is_rocm() and not _rocm_fp8_capable(dev):
            return (
                "int8",
                "fp8 is not supported on this ROCm card (torchao fp8 needs MI300 or newer): int8 instead",
            )
        cap = torch.cuda.get_device_capability(dev)
        if torch_is_rocm():
            return "fp8", "fp8 requested"
        if tuple(cap) < (8, 9):
            return (
                "int8",
                f"fp8 needs compute capability 8.9+ (this card is {cap[0]}.{cap[1]}): int8 instead",
            )
        return "fp8", "fp8 requested"
    if req == "int8":
        return "int8", "int8 requested"
    from core._torchao_stub import torch_is_rocm

    from .diffusion_transformer_quant import (
        auto_bf16_when_resident_cap_reason,
        hosted_auto_scheme_order,
    )

    cap = tuple(torch.cuda.get_device_capability(dev))
    if torch_is_rocm() and hosted_int8:
        from .diffusion_minimax_h3_image_rdna import rdna_h3_image_auto_reason
        rdna_auto = rdna_h3_image_auto_reason(dev, probe = rdna_probe)
        if rdna_auto is not None:
            return "int8", rdna_auto
    if torch_is_rocm() or cap < (7, 5):
        # ROCm reports gfx versions through the capability API, and pre-Turing cards have no int8 tensor cores: no
        # measurement covers either, so they keep the fit-based choice (bf16 only when it fits, else int8).
        return _auto_scheme_by_fit(vram_gb, width, height, host_gb, te_gb, inflight)
    # measured_bf16=False: a cache-only load without the dense DiT keeps the hosted ladder.
    keep_bf16 = (
        auto_bf16_when_resident_cap_reason(H3_IMAGE_FAMILY_NAME, cap) if measured_bf16 else None
    )
    if keep_bf16 is not None:
        scheme, why = _auto_scheme_by_fit(vram_gb, width, height, host_gb, te_gb, inflight)
        return scheme, (f"{why}; {keep_bf16}" if scheme is None else why)
    order = hosted_auto_scheme_order(H3_IMAGE_FAMILY_NAME, cap)
    if not order:
        return None, f"auto: no int8 or fp8 rung on compute capability {cap[0]}.{cap[1]}, bf16"
    label = "int8 ConvRot" if order[0] == "int8" else order[0]
    return order[0], f"auto: {label} (auto order int8, fp8, bf16)"


def _int8_dit_stays_resident(
    vram_gb: Optional[float],
    width: int,
    height: int,
    host_gb: Optional[float],
    te_gb: Optional[float],
    inflight: int,
) -> bool:
    """Whether the int8 DiT gets a resident placement; an unknown budget or encoder size reads as yes."""
    if vram_gb is None or te_gb is None:
        return True
    try:
        placement = plan_placement(
            vram_gb = vram_gb,
            host_gb = host_gb,
            dit_gb = dit_gb_for("int8", adaln_table_enabled()),
            te_gb = te_gb,
            width = width,
            height = height,
            inflight = inflight,
        ).placement
    except RuntimeError:
        return False
    return placement in (PLACE_RESIDENT, PLACE_DIT_RESIDENT)


def _rdna_auto_reason_text() -> str:
    from .diffusion_minimax_h3_image_rdna import RDNA_H3_IMAGE_AUTO_REASON
    return RDNA_H3_IMAGE_AUTO_REASON


def _rdna_auto_fallback(*fit_args: Any) -> tuple[Optional[str], str]:
    """Auto's pick once the RDNA route drops out: the fit pick, but never int8 without torchao (the stub)."""
    from .diffusion_precision import torchao_quantize_importable

    scheme, why = _auto_scheme_by_fit(*fit_args)
    if scheme in QUANT_SCHEMES and not torchao_quantize_importable():
        return None, "torchao unavailable: bf16"
    return scheme, why


def _rdna_auto_may_apply(requested: Optional[str], device: Any = None) -> bool:
    """Auto on ROCm with the route on; with ``device``, also a measured card (no probe): gates the Hub lookup."""
    if (requested or "auto").strip().lower() in (*QUANT_SCHEMES, "bf16", "none", "off", "dense"):
        return False
    try:
        from core._torchao_stub import torch_is_rocm

        from .diffusion_minimax_h3_image_rdna import rdna_h3_image_auto_enabled

        if not (bool(torch_is_rocm()) and rdna_h3_image_auto_enabled()):
            return False
        return device is None or _rdna_reason(device, probe = False) is not None
    except Exception:  # noqa: BLE001
        return False


def _hosted_int8_reachable(
    repo_id: str, hf_token: Optional[str], cache_dir: Optional[str], local_files_only: bool
) -> bool:
    """Whether the family's hosted int8 DiT can be read (cache first, then one Hub lookup). Never raises."""
    try:
        from .diffusion_families import (
            detect_family,
            family_prequant_filename,
            family_prequant_repo,
        )

        fam = detect_family(repo_id) or detect_family("", override = H3_IMAGE_FAMILY_NAME)
        if fam is None:
            return False
        repo = family_prequant_repo(fam, "int8", repo_id)
        if not repo:
            return False
        from huggingface_hub.constants import HF_HUB_OFFLINE

        return hosted_prequant_available(
            repo,
            family_prequant_filename(fam, "int8"),
            hf_token = hf_token,
            cache_dir = cache_dir,
            local_files_only = local_files_only or bool(HF_HUB_OFFLINE),
        )
    except Exception:  # noqa: BLE001
        return False


def _rdna_reason(
    device: Any,
    dtype: Any = None,
    probe: bool = True,
) -> Optional[str]:
    from .diffusion_minimax_h3_image_rdna import rdna_h3_image_w8a8_reason
    return rdna_h3_image_w8a8_reason(device, dtype, probe = probe)


def _rdna_stream_enabled() -> bool:
    from .diffusion_minimax_h3_image_rdna import rdna_h3_image_stream_enabled
    return rdna_h3_image_stream_enabled()


def _rdna_takes_plan(plan: "H3ImagePlan") -> bool:
    """Whether the native RDNA route loads this placement."""
    return plan.placement in (PLACE_RESIDENT, PLACE_DIT_RESIDENT) or _rdna_stream_enabled()


_INT8_RATE_PROBES: dict = {}


def _int8_gemm_tops(device: Any) -> Optional[float]:
    """int8 GEMM TOPS at a DiT block's shape, cached per device; None without ``torch._int_mm``."""
    import torch

    dev = torch.device(device)
    key = (dev.type, dev.index if dev.index is not None else torch.cuda.current_device())
    if key in _INT8_RATE_PROBES:
        return _INT8_RATE_PROBES[key]
    result = None
    try:
        with torch.cuda.device(dev):
            a = torch.randint(-127, 127, (4096, 5376), dtype = torch.int8, device = dev)
            b = torch.randint(-127, 127, (5376, 5376), dtype = torch.int8, device = dev).t()
            torch._int_mm(a, b)
            torch.cuda.synchronize(dev)
            start, end = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
            best = float("inf")
            for _ in range(3):
                start.record()
                for _ in range(5):
                    torch._int_mm(a, b)
                end.record()
                end.synchronize()
                best = min(best, start.elapsed_time(end) / 5)
            del a, b
            torch.cuda.empty_cache()
        if 0 < best < float("inf"):
            result = 2.0 * 4096 * 5376 * 5376 / (best / 1000.0) / 1e12
    except Exception:  # noqa: BLE001 - no int8 GEMM here: priced from the bf16 rate
        result = None
    _INT8_RATE_PROBES[key] = result
    return result


def link_measurements(
    device: Any,
    scheme: Optional[str] = None,
    *,
    probe: bool = True,
) -> tuple[Optional[float], Optional[float]]:
    """``probe=False`` reads only earlier measurements: a probe beside a resident model would cache its contention."""
    import torch

    dev = torch.device(device)
    h2d = tops = None
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            from . import diffusion_memory

            with torch.cuda.device(dev):
                measured = (
                    diffusion_memory._offload_cost_measurements()
                    if probe
                    else diffusion_memory._OFFLOAD_COST_PROBES.get(torch.cuda.current_device())
                )
            if measured is not None:
                h2d, tops = float(measured[0]), float(measured[1])
            if scheme == "int8":
                if probe:
                    int8_tops = _int8_gemm_tops(dev)
                else:
                    idx = dev.index if dev.index is not None else torch.cuda.current_device()
                    int8_tops = _INT8_RATE_PROBES.get((dev.type, idx))
                tops = int8_tops or tops
            if tops is not None:
                tops *= INT8_BLOCK_EFFICIENCY
        except Exception:  # noqa: BLE001 - unpriced
            h2d = tops = None
    raw = (os.environ.get(H2D_ENV) or "").strip()
    if raw:
        try:
            h2d = float(raw)
        except ValueError:
            pass
    return h2d, tops


def device_budgets(device: Any) -> tuple[Optional[float], Optional[float]]:
    """(free VRAM GB on ``device`` or None, available host GB or None); env overrides win."""
    import torch

    vram = None
    dev = torch.device(device)
    if os.environ.get(VRAM_BUDGET_ENV):
        vram = float(os.environ[VRAM_BUDGET_ENV])
    elif dev.type == "cuda" and torch.cuda.is_available():
        free, _total = torch.cuda.mem_get_info(dev)
        vram = free / 1e9
    host = None
    if os.environ.get(HOST_BUDGET_ENV):
        host = float(os.environ[HOST_BUDGET_ENV])
    else:
        host = _host_available_gb()
    return vram, host


def explicit_scheme_refusal(
    scheme: str,
    device: Any,
    repo_id: Optional[str] = None,
    has_lora: bool = False,
) -> Optional[str]:
    """Why an explicit ``scheme`` cannot run as asked (resolve_dit_scheme would silently downgrade), or None.
    ``repo_id`` / ``has_lora``: the RDNA route reads only the hosted file, never a local folder, and merges a LoRA only
    while ``UNSLOTH_DIFFUSION_HOSTED_INT8_LORA`` is on."""
    import torch

    from .diffusion_denoiser_prequant import hosted_int8_loras_enabled
    from .diffusion_precision import torchao_quantize_importable

    if scheme not in QUANT_SCHEMES:
        return (
            f"MiniMax-H3-Image runs {' or '.join(QUANT_SCHEMES)} transformer weights, not {scheme}"
        )
    dev = torch.device(device)
    if not torchao_quantize_importable() and not (
        scheme == "int8"
        and (not has_lora or hosted_int8_loras_enabled())
        and not (repo_id and os.path.isdir(str(repo_id)))
        and _rdna_reason(dev, probe = False) is not None
    ):
        return (
            "torchao is not importable on this install, and MiniMax-H3-Image's int8 and fp8 weights "
            "need it"
        )
    if not torchao_quantize_importable() and _forced_streamed():
        # only the RDNA route reads int8 here, resident only with UNSLOTH_H3_IMAGE_RDNA_STREAM=0
        return (
            "torchao is not importable on this install, and the RDNA int8 kernels that read MiniMax-H3-Image's "
            f"int8 weights without it need a resident DiT, not {PLACEMENT_ENV}="
            f"{(os.environ.get(PLACEMENT_ENV) or '').strip().lower()}"
        )
    if scheme == "fp8" and dev.type == "cuda":
        from core._torchao_stub import torch_is_rocm
        if torch_is_rocm():
            if not _rocm_fp8_capable(dev):
                return "fp8 is not supported on this ROCm card (torchao fp8 needs MI300 or newer); int8 or bf16 runs here"
        elif torch.cuda.is_available():
            cap = tuple(torch.cuda.get_device_capability(dev))
            if cap < (8, 9):
                return f"fp8 needs compute capability 8.9 or newer, and this card is {cap[0]}.{cap[1]}; int8 runs here"
    return None


# Encoder requests that keep the bf16 encoder; any other value, unset included, takes the hosted int8 one.
DENSE_TE_REQUESTS = frozenset({"none", "off", "bf16", "dense", "bfloat16"})


def h3_image_te_scheme(requested: Optional[str]) -> Optional[str]:
    """The encoder a load takes for the raw ``text_encoder_quant`` request: "int8" (hosted) or None (bf16)."""
    return None if str(requested or "").strip().lower() in DENSE_TE_REQUESTS else "int8"


def h3_image_te_fetch_repo(
    text_encoder_repo: str,
    scheme: Optional[str],
    cache_dir: Optional[str] = None,
) -> str:
    """The repo the encoder's files are fetched from: the byte-identical unsloth mirror of ``text_encoder_repo``,
    unless the path is local, the upstream is already cached, or ``UNSLOTH_DIFFUSION_NO_MIRROR`` is set."""
    from .diffusion_families import _root_holds_upstream, prefer_ungated_mirror

    files = (
        (H3_IMAGE_TE_CONFIG_FILE,)
        if scheme == "int8"
        else (H3_IMAGE_TE_CONFIG_FILE, H3_IMAGE_TE_INDEX_FILE)
    )
    # The loader reads the caller's cache_dir, not only the active hub cache: an upstream copy there keeps the upstream.
    if cache_dir and not os.environ.get("UNSLOTH_DIFFUSION_NO_MIRROR", "").strip():
        try:
            if _root_holds_upstream(Path(cache_dir), text_encoder_repo, files):
                return text_encoder_repo
        except Exception:  # noqa: BLE001 - an unreadable cache_dir just means "not cached"
            pass
    return prefer_ungated_mirror(text_encoder_repo, files = files)


def planned_dit_scheme(
    transformer_quant: Optional[str],
    device: Any,
    text_encoder_quant: Optional[str] = None,
    reclaimable_host_gb: float = 0.0,
) -> Optional[str]:
    """DiT scheme for the download plan. The load evicts chat and the resident model first, so plan the whole card
    plus ``reclaimable_host_gb``; budget env vars still win."""
    import torch

    dev = torch.device(device)
    vram, host = _planning_budgets(dev, reclaimable_host_gb)
    return resolve_dit_scheme(
        transformer_quant,
        device = dev,
        vram_gb = vram,
        host_gb = host,
        te_gb = te_gb_for(h3_image_te_scheme(text_encoder_quant)),
        inflight = stream_inflight() if dev.type == "cuda" else 1,
        # the plan is the hosted file's: callers plan a LoRA or local load as the bf16 shards themselves
        hosted_int8 = not _forced_streamed(),
        rdna_probe = False,
    )[0]


def _forced_streamed() -> bool:
    """A forced streamed placement when the native RDNA route is pinned to resident placements."""
    if _rdna_stream_enabled():
        return False
    return (os.environ.get(PLACEMENT_ENV) or "").strip().lower() in (PLACE_STREAM, PLACE_SEQUENTIAL)


def _planning_budgets(
    dev: Any, reclaimable_host_gb: float = 0.0
) -> tuple[Optional[float], Optional[float]]:
    """(VRAM GB, host GB): whole card, since the load evicts the resident model."""
    import torch

    vram, host = device_budgets(dev)
    if not os.environ.get(VRAM_BUDGET_ENV) and dev.type == "cuda" and torch.cuda.is_available():
        vram = torch.cuda.mem_get_info(dev)[1] / 1e9
    if host is not None and not os.environ.get(HOST_BUDGET_ENV):
        host += max(0.0, float(reclaimable_host_gb))
    return vram, host


def te_bf16_fits(
    vram_gb: Optional[float],
    dit_gb: float,
    *,
    te_gb: float = H3_IMAGE_TE_BF16_READ_GB,
    width: int = 2048,
    height: int = 2048,
) -> tuple[bool, str]:
    from .diffusion_precision import te_bf16_auto_margin_mib

    if vram_gb is None:
        return False, "no accelerator budget"
    need = dit_gb + te_gb + H3_IMAGE_VAE_GB + activation_gb(width, height) + 1.5
    margin = te_bf16_auto_margin_mib(int(need * 1e9 / 2**20)) * 2**20 / 1e9
    why = f"needs {need:.1f} + {margin:.1f} GB, card {vram_gb:.1f} GB"
    return need + margin <= vram_gb, why


def planned_te_bf16_auto(
    transformer_quant: Optional[str],
    device: Any,
    text_encoder_quant: Optional[str],
    reclaimable_host_gb: float = 0.0,
) -> tuple[bool, str]:
    import torch

    from .diffusion_precision import te_bf16_auto_enabled, te_quant_is_auto

    if not te_bf16_auto_enabled():
        return False, "switched off"
    if not te_quant_is_auto(text_encoder_quant):
        return False, "explicit request"
    dev = torch.device(device)
    if dev.type != "cuda":
        return False, f"{dev.type}: no CUDA card"
    # Unified memory (ROCm APU, Jetson) would count one pool as both VRAM and host; the generic rule refuses it too.
    try:
        props = torch.cuda.get_device_properties(dev)
        integrated = bool(
            getattr(props, "integrated", False) or getattr(props, "is_integrated", False)
        )
    except Exception:  # noqa: BLE001 - unreadable keeps int8
        return False, "device properties unreadable"
    if integrated:
        return False, "unified memory: no discrete VRAM"
    vram, host = _planning_budgets(dev, reclaimable_host_gb)
    te_gb = te_gb_for(None)
    scheme, _ = resolve_dit_scheme(
        transformer_quant,
        device = dev,
        vram_gb = vram,
        host_gb = host,
        te_gb = te_gb,
        inflight = stream_inflight(),
    )
    dit_gb = dit_gb_for(scheme, adaln_table_enabled())
    fits, why = te_bf16_fits(vram, dit_gb, te_gb = te_gb)
    if fits:
        # The loader stages the encoder through host memory; one it would reload per prompt keeps int8.
        try:
            plan = plan_placement(
                vram_gb = vram,
                host_gb = host,
                dit_gb = dit_gb,
                te_gb = te_gb,
                inflight = stream_inflight(),
            )
        except RuntimeError as exc:
            return False, f"{why}; host: {exc}"
        if not plan.te_kept_on_host:
            return False, f"{why}; host {host:.1f} GB would reload the bf16 encoder per prompt"
    return fits, f"{why}, DiT {scheme or 'bf16'}"


def build_transformer_skeleton(config: dict, *, table_grid: Optional[Sequence[float]]) -> Any:
    """Meta-device model (buffers real), with the AdaLN table structure installed when ``table_grid`` is set."""
    from accelerate import init_empty_weights

    cls = transformer_class()
    with init_empty_weights(include_buffers = False):
        model = cls.from_config(config)
    if table_grid is not None:
        install_grid_time_embedding(model, table_grid)
    return model


def h3_image_prepare_prequant_model(logger_: Any = None) -> Callable:
    """``prepare_model`` for ``load_prequantized_transformer``: reshapes the skeleton to a hosted checkpoint's AdaLN
    form before ``load_state_dict``: the H3 video curve form (``adaln_form=curve``) or this module's table form
    (``adaln_form=grid_table`` + its grid)."""

    def _prepare(transformer: Any, metadata: Optional[dict]) -> None:
        import torch

        declared = metadata.get("attention") if isinstance(metadata, dict) else None
        if isinstance(declared, str) and declared.strip():
            setattr(transformer, CHECKPOINT_ATTENTION_ATTR, declared.strip().lower())

        from .video_minimax_h3_adaln import apply_h3_adaln_curve, is_curve_checkpoint

        if is_curve_checkpoint(metadata):
            # The hosted H3-Image files use the H3 video curve form: the raw timestep indexes the curve, so the
            # pipeline's float32 timesteps (0.999 reference rows included) drive it unchanged.
            apply_h3_adaln_curve(transformer, metadata, logger = logger_)
            return
        if not isinstance(metadata, dict) or metadata.get(ADALN_FORM_KEY) != ADALN_GRID_FORM:
            return
        grid = metadata.get(ADALN_GRID_KEY)
        if isinstance(grid, str):
            grid = json.loads(grid)
        grid = [float(t) for t in grid]
        k = len(grid)
        dtype = torch.bfloat16
        for block in transformer.transformer_blocks:
            out = block.adaln_proj.linear.out_features
            convert_block_adaln_to_table(block, torch.empty(k, out, dtype = dtype))
        out = transformer.norm_out.linear.out_features
        convert_norm_out_to_table(transformer.norm_out, torch.empty(k, out, dtype = dtype))
        install_grid_time_embedding(transformer, grid)
        if logger_ is not None:
            logger_.info(
                "diffusion.minimax_h3_image: hosted checkpoint is table form over %d timesteps", k
            )

    return _prepare


@functools.lru_cache(maxsize = None)
def native_config_transformer_class() -> Any:
    """The transformer class whose ``from_config`` also takes the release's native ``transformer/config.json``, for
    loaders that read the base repo's config (``diffusion_prequant.load_prequantized_transformer``)."""
    base = transformer_class()

    class MiniMaxH3ImageNativeConfigTransformer(base):
        @classmethod
        def from_config(
            cls,
            config: Any = None,
            **kwargs: Any,
        ) -> Any:
            cfg = dict(config or {})
            if (
                cfg.get("_class_name") == H3_IMAGE_NATIVE_TRANSFORMER_CLASS
                or "ffn_hidden_size" in cfg
            ):
                cfg = transformer_config_from_native(cfg)
            return base.from_config(cfg, **kwargs)

    MiniMaxH3ImageNativeConfigTransformer.__name__ = base.__name__
    return MiniMaxH3ImageNativeConfigTransformer


# The hosted files also quantize the text-conditioning path (context_embedder and the two token_refiner blocks), which
# the on-the-fly path keeps bf16: per-row dynamic activation quantization of the prompt embeddings moves the
# conditioning every block reads. "1" keeps them quantized (A/B only).
QUANT_CONDITIONING_ENV = "UNSLOTH_H3_IMAGE_QUANT_CONDITIONING"
CONDITIONING_PREFIXES = ("context_embedder", "token_refiner.")


def densify_conditioning_path(transformer: Any, dtype: Any = None) -> int:
    """Replace the quantized weights of the text-conditioning Linears with their dequantized copies (bf16), so the
    prompt embeddings are never activation-quantized. Rotated (ConvRot) Linears keep rotating the activation: the
    dequantized weight is the rotated one, so the product is unchanged. Returns the count."""
    import torch

    from .diffusion_quant_pad import is_quantized_linear

    if os.environ.get(QUANT_CONDITIONING_ENV, "").strip() == "1":
        if dtype is not torch.float16:
            return 0
        # fp16 cards (sm75): the conditioning stream outgrows float16, and only the dense path computes it in float32
        logger.warning(
            "diffusion.minimax_h3_image: %s=1 ignored on a float16 load; the text-conditioning path stays dense",
            QUANT_CONDITIONING_ENV,
        )
    dtype = dtype or torch.bfloat16
    count = 0
    for name, module in transformer.named_modules():
        if not name.startswith(CONDITIONING_PREFIXES) or not isinstance(module, torch.nn.Linear):
            continue
        if not is_quantized_linear(module):
            continue
        weight = module.weight
        dense = weight.dequantize() if hasattr(weight, "dequantize") else None
        if dense is None:
            continue
        module.weight = torch.nn.Parameter(dense.to(dtype), requires_grad = False)
        count += 1
    return count


def follow_compute_dtype(transformer: Any, dtype: Any) -> int:
    """A hosted file stores what it does not quantize as released: float32 (``proj_in``, the timestep embedder, the
    PDD heads, the curve AdaLN projections) or bfloat16 (every norm, the conditioning biases, the curve AdaLN output).
    The bfloat16 part is the block stack's precision, so it follows ``dtype`` as ``_cast`` does for the dense release;
    left at bfloat16 on an fp16 card (sm75) it meets fp16 activations (a dtype error in ``context_embedder``, the
    blocks promoted to float32 after the first norm). float32 tensors and quantized weights are untouched. Returns the
    number of tensors cast."""
    import torch

    count = 0
    for module in transformer.modules():
        for key, param in list(module.named_parameters(recurse = False)):
            if (
                not param.is_floating_point()
                or param.dtype in (dtype, torch.float32)
                or hasattr(param, "__tensor_flatten__")
            ):
                continue
            setattr(module, key, torch.nn.Parameter(param.detach().to(dtype), requires_grad = False))
            count += 1
        out = getattr(module, "_unsloth_adaln_out_dtype", None)
        if out is not None and out not in (dtype, torch.float32):
            module._unsloth_adaln_out_dtype = dtype
            count += 1
    return count


def _float32_linear_forward(self: Any, x: Any) -> Any:
    """The Linear (ConvRot or plain) in float32 from its half storage: the weight is upcast per call, never held."""
    import torch
    import torch.nn.functional as F

    from .diffusion_convrot import (
        build_convrot_hadamard,
        is_rotated_linear,
        rotate_convrot_activation,
    )

    x = x.float()
    if is_rotated_linear(self):
        group = self.convrot_groupsize
        x = rotate_convrot_activation(
            x, build_convrot_hadamard(group, device = x.device, dtype = torch.float32), group
        )
    bias = self.bias
    out = F.linear(x, self.weight.float(), None if bias is None else bias.float())
    # q / k / v come out of a norm: bounded, so attention keeps the storage dtype every backend takes
    return out.to(self.weight.dtype) if getattr(self, "_unsloth_storage_out", False) else out


_ATTENTION_INPUTS = (".attn.to_q", ".attn.to_k", ".attn.to_v")


FP16_CONTRACT_ATTR = "_unsloth_h3_fp16_contract"


def conditioning_computes_in_float32(transformer: Any) -> int:
    """fp16 runs only (sm75). The conditioning stream outgrows float16: on a real prompt the Qwen3-VL rows peak near
    15k and ``context_embedder`` writes values past 65504 into the refiner's residual stream, so the refined text is
    inf / NaN and the render black. bf16 has the range, float16 does not; the path runs once per render, so it
    computes in float32 from its float16 storage (each dense Linear upcasts its weight per call, the norms that read
    the stream hold float32) and ``refined_text`` hands the block stack its float16 copy. Attention itself (q / k / v
    out of a norm, so bounded) stays float16, which every attention backend takes. Returns the Linears switched."""
    import types

    import torch

    transformer.__dict__[FP16_CONTRACT_ATTR] = True
    count = 0
    for name, module in transformer.named_modules():
        if not name.startswith(CONDITIONING_PREFIXES):
            continue
        if isinstance(module, torch.nn.Linear):
            if hasattr(module.weight, "__tensor_flatten__"):
                continue  # still quantized (UNSLOTH_H3_IMAGE_QUANT_CONDITIONING=1): its own kernel's dtype
            module.forward = types.MethodType(_float32_linear_forward, module)
            module._unsloth_storage_out = name.endswith(_ATTENTION_INPUTS)
            count += 1
            continue
        if ".attn." in name:
            continue  # norm_q / norm_k: read the float16 q / k
        for key, param in list(module.named_parameters(recurse = False)):
            if param.is_floating_point() and param.dtype is not torch.float32:
                setattr(
                    module, key, torch.nn.Parameter(param.detach().float(), requires_grad = False)
                )
    return count


def _int8_rescaled(self: Any, y: Any) -> Any:
    """The output scales ``stream_runs_rescaled`` folds into this Linear, in place on a fresh output (float32 when
    called from the epilogue)."""
    out_scale = getattr(self, "_unsloth_out_scale", None)
    if out_scale is not None:
        y.mul_(out_scale)
    value_scale = getattr(self, "_unsloth_value_half_scale", None)
    if value_scale is not None:
        y[..., : y.shape[-1] // 2] *= value_scale
    return y


def _int8_float32_epilogue_forward(
    self: Any,
    x: Any,
    *,
    share_with: tuple = (),
) -> Any:
    """torchao's dynamic-int8 Int8Tensor linear, op for op, with the rescale kept in float32. torchao casts
    ``int32 acc * x_scale`` to the activation dtype before the weight scale: that product is the unscaled int8 sum,
    past 65504 in float16 on the H3 blocks, so attention reads inf. Anything it does not know (static activation
    scales, a torchao without these helpers, a non-float16 input) runs the class forward."""
    import torch

    weight = self.weight
    kwargs = getattr(weight, "act_quant_kwargs", None)
    quantize = scaled_matmul = None
    if (
        x.dtype is torch.float16
        and kwargs is not None
        and type(weight).__name__ == "Int8Tensor"
        and getattr(weight, "act_pre_scale", None) is None
        and getattr(weight, "act_quant_scale", None) is None
        and getattr(weight, "act_quant_zero_point", None) is None
    ):
        try:
            from torchao.kernel import int_scaled_matmul as scaled_matmul
            from torchao.quantization.quantize_.common import (
                _choose_quant_func_and_quantize_tensor as quantize,
            )
        except Exception:  # noqa: BLE001 - torchao without them: its own forward
            quantize = None
    if quantize is None:
        if share_with:
            return None
        return _int8_rescaled(self, type(self).forward(self, x))
    from .diffusion_convrot import (
        build_convrot_hadamard,
        is_rotated_linear,
        rotate_convrot_activation,
    )

    if x.is_cuda and not _thread_compiling() and not _env_off("UNSLOTH_H3_IMAGE_SPEED"):
        from .diffusion_int8_fused import h3_fp16_quantizer
        quantize = h3_fp16_quantizer(x, weight, quantize)
    if is_rotated_linear(self):
        group = self.convrot_groupsize
        x = rotate_convrot_activation(
            x, build_convrot_hadamard(group, device = x.device, dtype = x.dtype), group
        )
    q = quantize(x, kwargs)
    shape, dtype = x.shape, x.dtype
    del x
    if share_with:
        return tuple(
            _int8_project_fp32(m, shape, dtype, q, scaled_matmul) for m in (self, *share_with)
        )
    return _int8_project_fp32(self, shape, dtype, q, scaled_matmul)


def _int8_project_fp32(self: Any, shape: Any, dtype: Any, q: Any, scaled_matmul: Callable) -> Any:
    codes = q.qdata.reshape(-1, q.qdata.shape[-1])
    weight = self.weight
    x_scale = q.scale.reshape(-1, 1).float()
    # Only our quantizer builds this namespace; torchao results, even asymmetric, keep full correction.
    if type(q) is types.SimpleNamespace:
        project = getattr(q, "_h3_fp16_project", None)
        if project is not None:
            out = project(self, codes, x_scale, scaled_matmul)
            if out is not None:
                return out.reshape(*shape[:-1], out.shape[-1])
    y = scaled_matmul(codes, weight.qdata.contiguous().t(), x_scale)
    zero_point = getattr(q, "zero_point", None)
    mapping = getattr(getattr(weight, "act_quant_kwargs", None), "mapping_type", None)
    if zero_point is not None and getattr(mapping, "name", "") != "SYMMETRIC":
        # an asymmetric activation's correction. A symmetric one's zero points are all zero, and the sum widens the
        # weight to int64 on the card: 1.2 GB for the feed-forward, in every call
        y = y - (zero_point.reshape(-1, 1).float() * x_scale) * weight.qdata.sum(dim = -1).float()
    y = y * weight.scale.flatten().float()
    if self.bias is not None:
        y = y + self.bias.float()
    y = _int8_rescaled(self, y)
    return y.reshape(*shape[:-1], y.shape[-1]).to(dtype)


def _shared_fp16_qkv(attn: Any, x: Any) -> Optional[tuple]:
    """One row pad, rotation and torchao activation for three hosted H3-Image projections."""
    import torch

    if (
        torch.is_grad_enabled()
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
        or not x.numel()
    ):
        return None
    pads = (attn.to_q, attn.to_k, attn.to_v)
    if not all(type(p) is _ROW_PAD_CLASS and "forward" not in p.__dict__ for p in pads):
        return None
    layers = tuple(p.inner for p in pads)
    from .diffusion_convrot import is_rotated_linear
    from .diffusion_int8_fused import _plain_int8_weight

    if any(m._forward_hooks or m._forward_pre_hooks for m in (*pads, *layers)):
        return None
    if not all(
        getattr(m.forward, "__func__", None) is _int8_float32_epilogue_forward
        and is_rotated_linear(m)
        and m.convrot_groupsize == layers[0].convrot_groupsize
        and _plain_int8_weight(m.weight)
        and m.weight.act_quant_kwargs == layers[0].weight.act_quant_kwargs
        for m in layers
    ):
        return None
    flat = x.reshape(-1, x.shape[-1])
    rows = flat.shape[0]
    pad = (-rows) % ROW_MULTIPLE
    if pad:
        flat = torch.cat([flat, flat[:1].expand(pad, -1)], dim = 0)
    projected = layers[0](flat, share_with = layers[1:])
    if projected is None:
        return None
    return tuple(y[:rows].reshape(*x.shape[:-1], -1) for y in projected)


def int8_blocks_rescale_in_float32(transformer: Any) -> int:
    """fp16 runs only (sm75): every int8 block Linear keeps its torchao GEMM but rescales in float32, as Studio's own
    torchao-free int8 linear does on these cards. Returns the Linears switched."""
    import types

    import torch

    count = 0
    for name, module in transformer.named_modules():
        if (
            name.startswith("transformer_blocks.")
            and isinstance(module, torch.nn.Linear)
            and type(module.weight).__name__ == "Int8Tensor"
            and "forward" not in module.__dict__
        ):
            module.forward = types.MethodType(_int8_float32_epilogue_forward, module)
            count += 1
    return count


# fp16 cards run the residual stream at 1/4096: a T4 render reaches ~3.3e7 in blocks 39-49, past float16's 65504.
FP16_STREAM_SCALE = 4096.0
# and the SwiGLU product at 1/256 (block 39 reaches ~3.6e5).
FP16_MLP_SCALE = 256.0
_STREAM_WRITERS = ("attn.to_out.0", "attn.to_out.0.inner", "ff.net.2", "ff.net.2.inner")
_MLP_INPUTS = ("ff.net.0.proj", "ff.net.0.proj.inner")


def _dense_float32_rescaled_forward(self: Any, x: Any) -> Any:
    """A plain float16 Linear computed in float32 with ``_int8_rescaled``'s output scales, so a dense (non-int8) DiT
    gets the same stream and SwiGLU ranges as the int8 epilogue."""
    import torch.nn.functional as F

    bias = None if self.bias is None else self.bias.float()
    return _int8_rescaled(self, F.linear(x.float(), self.weight.float(), bias)).to(x.dtype)


def _dense_fp16_linear(module: Any) -> bool:
    import torch
    weight = getattr(module, "weight", None)
    return (
        type(module) is torch.nn.Linear
        and "forward" not in module.__dict__
        and type(weight) is torch.nn.Parameter
        and weight.dtype is torch.float16
    )


def _int8_epilogue(module: Any) -> bool:
    forward = module.__dict__.get("forward")
    return getattr(forward, "__func__", None) in (
        _int8_float32_epilogue_forward,
        _dense_float32_rescaled_forward,
    )


def stream_runs_rescaled(transformer: Any, scale: float = FP16_STREAM_SCALE) -> int:
    """fp16 only (sm75): stream runs at 1/scale, folded into the writers fp32 epilogue; norms are
    scale invariant (eps / scale^2), so exact up to rounding; returns 0 on an unknown layout"""
    inv = 1.0 / float(scale)
    blocks = list(getattr(transformer, "transformer_blocks", None) or ())
    norm_out = getattr(getattr(transformer, "norm_out", None), "norm", None)
    norms = [norm_out] + [getattr(b, n, None) for b in blocks for n in ("norm1", "norm2")]
    if transformer.__dict__.get("_unsloth_stream_scale") or not blocks:
        return 0
    if not all(isinstance(getattr(n, "eps", None), float) for n in norms):
        return 0
    writers = [
        m
        for name, m in transformer.named_modules()
        if name.startswith("transformer_blocks.")
        and name.endswith(_STREAM_WRITERS)
        and not hasattr(m, "inner")
    ]
    if len(writers) != 2 * len(blocks):
        return 0

    def _scaled(module: Any, args: Any, output: Any) -> Any:
        return output * inv

    mlp_in = {
        name.split(".ff.")[0]: m
        for name, m in transformer.named_modules()
        if name.startswith("transformer_blocks.")
        and name.endswith(_MLP_INPUTS)
        and not hasattr(m, "inner")
    }
    for module in list(writers) + list(mlp_in.values()):
        if not _int8_epilogue(module) and _dense_fp16_linear(module):
            module.forward = types.MethodType(_dense_float32_rescaled_forward, module)
    for name, module in transformer.named_modules():
        if module not in writers:
            continue
        if not _int8_epilogue(module):
            module.register_forward_hook(_scaled)
            continue
        scale_out = inv
        value = mlp_in.get(name.split(".ff.")[0]) if ".ff." in name else None
        if value is not None and _int8_epilogue(value):
            # the SwiGLU product is linear in its value half: scale it there, undo it in the projection out
            value._unsloth_value_half_scale = 1.0 / FP16_MLP_SCALE
            scale_out = inv * FP16_MLP_SCALE
        module._unsloth_out_scale = scale_out
    transformer.proj_in.register_forward_hook(_scaled)
    transformer.token_refiner.register_forward_hook(_scaled)
    for norm in norms:
        norm.eps = norm.eps * inv * inv
    transformer._unsloth_stream_scale = float(scale)
    return len(writers)


def hosted_prequant_available(
    repo: str,
    filename: Optional[str],
    *,
    hf_token: Optional[str],
    cache_dir: Optional[str],
    local_files_only: bool,
) -> bool:
    """Whether the hosted file exists: the local cache first, then (online) one Hub lookup per process. A failed
    lookup reads as absent, so the load quantizes on the fly instead of failing."""
    if not filename:
        return False
    try:
        from huggingface_hub import try_to_load_from_cache
        if isinstance(try_to_load_from_cache(repo, filename, cache_dir = cache_dir), str):
            return True
    except Exception:  # noqa: BLE001 - a cache probe only
        pass
    if local_files_only:
        return False
    return _hub_file_exists(repo, filename, hf_token)


@functools.lru_cache(maxsize = 32)
def _hub_file_exists(repo: str, filename: str, hf_token: Optional[str]) -> bool:
    try:
        from huggingface_hub import file_exists
        return bool(file_exists(repo, filename, token = hf_token))
    except Exception:  # noqa: BLE001 - offline / gated / not yet created: quantize on the fly
        return False


def load_hosted_prequant_transformer(
    scheme: str,
    *,
    base: str,
    device: Any,
    dtype: Any,
    hf_token: Optional[str],
    cache_dir: Optional[str],
    local_files_only: bool,
    keep_on_device: bool,
    cancel_event: Optional[Any] = None,
    dense_cached: bool = False,
) -> Optional[Any]:
    """A hosted pre-quantized DiT for ``scheme`` when the family declares one (``prequant_repos`` /
    ``prequant_filenames``, the H3 video mechanism), else None and the caller quantizes on the fly.

    The checkpoint is Studio's prequant container over the diffusers-layout model INCLUDING ``pdd_proj_out.*``, with a
    curve-form or table-form AdaLN that ``h3_image_prepare_prequant_model`` installs on the skeleton before the state
    dict is assigned. Out of system memory it raises unless ``dense_cached`` (shards on disk, never downloaded for that)."""
    from .diffusion_batched import HostMemoryLoadError
    from .video_minimax_h3_te import h3_host_memory_error

    try:
        from .diffusion_families import (
            detect_family,
            family_prequant_filename,
            family_prequant_repo,
        )

        fam = detect_family(base) or detect_family("", override = H3_IMAGE_FAMILY_NAME)
        if fam is None:
            return None
        repo = family_prequant_repo(fam, scheme, base)
        if not repo:
            return None
        from .diffusion_prequant import PrequantSource, load_prequantized_transformer

        filename = family_prequant_filename(fam, scheme)
        if not hosted_prequant_available(
            repo,
            filename,
            hf_token = hf_token,
            cache_dir = cache_dir,
            local_files_only = local_files_only,
        ):
            logger.info(
                "diffusion.minimax_h3_image: no hosted %s DiT at %s/%s yet; quantizing the release on the fly",
                scheme,
                repo,
                filename,
            )
            return None
        source = PrequantSource(
            kind = "repo",
            location = repo,
            filename = filename,
            declared_filenames = (filename,) if filename else (),
        )
        return load_prequantized_transformer(
            native_config_transformer_class(),
            base,
            source,
            device = str(device),
            dtype = dtype,
            hf_token = hf_token,
            scheme = scheme,
            cache_dir = cache_dir,
            prepare_model = h3_image_prepare_prequant_model(logger),
            local_files_only = local_files_only,
            logger = logger,
            placement_device = str(device) if keep_on_device else "cpu",
            family = H3_IMAGE_FAMILY_NAME,
            on_host_memory_error = None
            if dense_cached
            else functools.partial(h3_host_memory_error, "denoiser", H3_IMAGE_DIT_BF16_GB),
            **({"cancel_event": cancel_event} if cancel_event is not None else {}),
        )
    except Exception as exc:  # noqa: BLE001 - a hosted artifact is an optimisation: quantize on the fly instead
        if _is_download_cancelled(exc, cancel_event):
            raise
        if isinstance(exc, HostMemoryLoadError):
            raise
        logger.warning(
            "diffusion.minimax_h3_image: hosted %s DiT unusable (%s); quantizing on the fly",
            scheme,
            exc,
        )
        return None


@dataclass
class H3ImageLoadReport:
    scheme: Optional[str]
    scheme_reason: str
    te_scheme: Optional[str]
    plan: H3ImagePlan
    classes: str
    layout: str
    table: bool
    load_s: float = 0.0
    quantized_linears: int = 0
    bytes_read: int = 0
    speed_levers: tuple = ()

    def as_dict(self) -> dict:
        return {
            "transformer_quant": self.scheme or "bf16",
            "transformer_quant_reason": self.scheme_reason,
            "text_encoder_quant": self.te_scheme or "bf16",
            "classes": self.classes,
            "layout": self.layout,
            "adaln_table": self.table,
            "load_s": round(self.load_s, 1),
            "quantized_linears": self.quantized_linears,
            "bytes_read": self.bytes_read,
            "speed_levers": list(self.speed_levers),
            **{f"plan_{k}": v for k, v in self.plan.as_dict().items()},
        }


def apply_checkpoint_inv_freq(model: Any, checkpoint: Any) -> str:
    """Check the checkpoint's ``rope.inv_freq`` against the one the model computes from ``rope_theta``: "match" when
    they are equal; otherwise the checkpoint's frequencies are used ("checkpoint")."""
    import torch

    rope = getattr(model, "rope", None)
    current = getattr(rope, "inv_freq", None)
    if current is None:
        raise ValueError(
            "the transformer has no rope.inv_freq buffer to check the checkpoint's against"
        )
    ck = checkpoint.detach().to("cpu", torch.float32).reshape(-1)
    if ck.shape == current.shape and torch.equal(ck, current.detach().to("cpu", torch.float32)):
        return "match"
    if ck.shape != current.shape:
        raise ValueError(
            f"the checkpoint's rope.inv_freq has {ck.numel()} frequencies, the transformer {current.numel()}"
        )
    logger.warning(
        "diffusion.minimax_h3_image: the checkpoint's rope.inv_freq differs from the theta formula (max %.3g); "
        "using the checkpoint's",
        float((ck - current.detach().to("cpu", torch.float32)).abs().max()),
    )
    rope.inv_freq = ck.to(current.device)
    return "checkpoint"


# Key prefixes a LoRA file may carry before the diffusers module path (diffusers single file, PEFT, kohya-style).
_LORA_PREFIXES = ("transformer.", "base_model.model.", "diffusion_model.", "model.diffusion_model.")
_LORA_A_SUFFIXES = (".lora_A.weight", ".lora_A.default.weight", ".lora_down.weight")
_LORA_B_SUFFIXES = (".lora_B.weight", ".lora_B.default.weight", ".lora_up.weight")
_LORA_SUFFIXES = _LORA_A_SUFFIXES + _LORA_B_SUFFIXES + (".alpha",)


def _lora_metadata(path: str) -> dict:
    """The adapter config a LoRA file carries: diffusers' ``lora_adapter_metadata`` (``transformer.`` keys stripped),
    else a PEFT ``adapter_config.json`` beside it, else ``{}``."""
    try:
        from safetensors import safe_open
        with safe_open(str(path), framework = "pt", device = "cpu") as f:
            raw = (f.metadata() or {}).get("lora_adapter_metadata")
        if raw:
            meta = json.loads(raw)
            return {
                k.split(".", 1)[1] if k.startswith("transformer.") else k: v
                for k, v in meta.items()
            }
    except Exception:  # noqa: BLE001 - unreadable metadata: alpha = r
        pass
    sidecar = Path(str(path)).with_name("adapter_config.json")
    if sidecar.is_file():
        try:
            return dict(json.loads(sidecar.read_text(encoding = "utf-8")))
        except Exception:  # noqa: BLE001
            return {}
    return {}


def _pattern_value(patterns: Any, module: str, default: Any) -> Any:
    import re
    for key, value in (patterns or {}).items():
        if module == key or module.endswith("." + key) or re.fullmatch(key, module):
            return value
    return default


def _lora_module(key: str) -> str:
    name = next((key[len(p) :] for p in _LORA_PREFIXES if key.startswith(p)), key)
    return next((name[: -len(s)] for s in _LORA_SUFFIXES if name.endswith(s)), name)


def read_lora_deltas(loras: Sequence[tuple], into: Optional[dict] = None) -> dict:
    """``{diffusers module path: [(A, B, scale * weight), ...]}`` for ``[(path, weight), ...]`` LoRA files in the
    diffusers / PEFT layout (``<module>.lora_A.weight`` + ``lora_B``, or ``lora_down`` / ``lora_up`` + ``.alpha``).
    The scale is ``lora_alpha / r`` from the file's adapter config (``/ sqrt(r)`` under rsLoRA), else ``alpha / r``
    from an ``.alpha`` key, else 1 (alpha = r, as diffusers reads a file without either). Kohya ``lora_unet_`` names
    read as the native module they spell. Fused qkv B is contiguous thirds; DiffSynth's per-head rows are reordered."""
    from safetensors.torch import load_file

    from .video_lora import _H3_HEAD_DIM, checked_lora_alpha, h3_kohya_module

    out = into if into is not None else {}
    for path, weight in loras:
        if not float(weight):
            continue
        state = load_file(str(path))
        meta = _lora_metadata(str(path))
        parts: dict = {}
        for key, tensor in state.items():
            name = key
            for prefix in _LORA_PREFIXES:
                if name.startswith(prefix):
                    name = name[len(prefix) :]
                    break
            for slot, suffixes in (
                ("a", _LORA_A_SUFFIXES),
                ("b", _LORA_B_SUFFIXES),
                ("alpha", (".alpha",)),
            ):
                hit = next((sfx for sfx in suffixes if name.endswith(sfx)), None)
                if hit is not None:
                    module = name[: -len(hit)]
                    # musubi-tuner's kohya spelling of the native names: the same module, read as its dotted path
                    slots = parts.setdefault(h3_kohya_module(module) or module, {})
                    slots[slot] = tensor
                    if slot == "b":
                        slots["per_head_qkv"] = hit == ".lora_B.default.weight"
                    break
        if not parts:
            raise ValueError(f"{Path(str(path)).name} holds no LoRA weights this loader recognises")
        for module, slots in parts.items():
            if "a" not in slots or "b" not in slots:
                raise ValueError(
                    f"{Path(str(path)).name}: {module} has only one of its LoRA factors"
                )
            a, b = slots["a"].float(), slots["b"].float()
            r = int(a.shape[0])
            rank = int(_pattern_value(meta.get("rank_pattern"), module, meta.get("r", r)) or r)
            if "alpha" in slots:
                # kohya reads alpha 0 as alpha = rank
                alpha = float(slots["alpha"].float().reshape(-1)[0]) or float(rank)
            else:
                alpha = float(
                    _pattern_value(meta.get("alpha_pattern"), module, meta.get("lora_alpha", rank))
                    or rank
                )
            alpha = checked_lora_alpha(float(alpha), Path(str(path)).name, module)
            scale = alpha / (math.sqrt(rank) if meta.get("use_rslora") else rank)
            if module.endswith(".attn.qkv_proj") and slots.get("per_head_qkv"):
                rows = int(b.shape[0])
                if rows % (3 * _H3_HEAD_DIM):
                    raise ValueError(
                        f"{Path(str(path)).name}: {module} per-head fused qkv has {rows} rows, "
                        f"not heads * 3 * {_H3_HEAD_DIM}"
                    )
                b = reorder_interleaved_qkv(b, rows // (3 * _H3_HEAD_DIM), _H3_HEAD_DIM)
            out.setdefault(module, []).append((a, b, scale * float(weight)))
    return out


_NATIVE_LORA_PREFIXES = (
    "blocks.",
    "token_refiner.blocks.",
    "final_layer.",
    "video_patch_proj",
    "condition_proj",
    "time_embedder.proj_",
)


def native_lora_deltas(deltas: dict, heads: int, head_dim: int) -> dict:
    """``read_lora_deltas`` output with MiniMax's native module names (ai-toolkit LoRAs, ostris' training
    adapter: ``blocks.N.attn.qkv_proj``, ...) moved onto diffusers modules; fused qkv B is already contiguous thirds, not per head."""
    import torch

    out: dict = {}
    for module, terms in deltas.items():
        if not module.startswith(_NATIVE_LORA_PREFIXES):
            out.setdefault(module, []).extend(terms)
            continue
        if module.endswith(".attn.qkv_proj"):
            prefix = native_transformer_key(module + ".weight")[: -len("qkv_proj.weight")]
            for a, b, scale in terms:
                if b.shape[0] != 3 * heads * head_dim:
                    raise ValueError(
                        f"LoRA layer {module} has {b.shape[0]} qkv rows, the image DiT has 3 * {heads} heads * {head_dim}"
                    )
                q, k, v = b.split(heads * head_dim, dim = 0)
                for leaf, part in (("to_q", q), ("to_k", k), ("to_v", v)):
                    out.setdefault(prefix + leaf, []).append((a, part.contiguous(), scale))
            continue
        name = native_transformer_key(module + ".weight")
        if name is None:
            raise ValueError(f"LoRA layer {module} names a weight the image DiT does not have")
        target = name[: -len(".weight")]
        if module.endswith(".mlp.fc1"):
            target = target.replace(".mlp.fc1", ".ff.net.0.proj")
            terms = [(a, torch.cat(b.chunk(2, dim = 0)[::-1]).contiguous(), sc) for a, b, sc in terms]
        out.setdefault(target, []).extend(terms)
    return out


# Linears the hosted int8 DiT keeps as int8: not the modulation (a curve there) or the output layer (per-step heads).
_HOSTED_LORA_MODULES = (
    "transformer_blocks.",
    "blocks.",
    "token_refiner.refiner_blocks.",
    "token_refiner.blocks.",
)
_HOSTED_LORA_LEAVES = (".attn.", ".ff.", ".mlp.")


def hosted_dit_lora_refusal(keys: Sequence[str]) -> Optional[str]:
    """None for plain A/B factors on the int8 file's Linears; DoRA, biases, LoKr, LoHa need the released DiT."""
    from .video_lora import h3_kohya_module

    for key in keys:
        if not key.endswith(_LORA_SUFFIXES):
            return f"it holds {key}"
        module = _lora_module(key)
        module = h3_kohya_module(module) or module
        if not module.startswith(_HOSTED_LORA_MODULES) or not any(
            leaf in module for leaf in _HOSTED_LORA_LEAVES
        ):
            return f"it trains {module}"
    return None


def hosted_dit_takes_loras(sources: Sequence[Any], hf_token: Optional[str] = None) -> bool:
    from .diffusion_denoiser_prequant import hosted_int8_loras_enabled
    from .diffusion_lora import lora_file_keys

    if not sources:
        return True
    if not hosted_int8_loras_enabled():
        return False
    for source in sources:
        try:
            why = hosted_dit_lora_refusal(lora_file_keys(source, hf_token))
        except Exception as exc:  # noqa: BLE001 - the dense path names what is wrong with the file
            why = f"unreadable header ({type(exc).__name__})"
        if why is not None:
            name = source[1] if isinstance(source, tuple) else Path(str(source)).name
            logger.info("diffusion.minimax_h3_image: LoRA %s needs the released DiT: %s", name, why)
            return False
    return True


def merge_lora_deltas_(
    state: dict,
    deltas: dict,
    *,
    device: Any = None,
    keep_float32: tuple = (),
) -> set:
    """Add ``scale * B @ A`` (float32, on ``device``) to every ``<module>.weight`` of ``state`` a delta names; returns the
    merged module paths. Runs on the dense weights before any quantization. A LoRA's change is often smaller than the
    16-bit step of the weight: the sum stays float32 on a layer whose name ends in one of ``keep_float32`` (its weight is
    used up in float32 later in the load), else ``round_merged`` stores it."""
    import torch

    from .lora_rounding import round_merged

    merged = set()
    for key in list(state):
        if not key.endswith(".weight"):
            continue
        module = key[: -len(".weight")]
        terms = deltas.get(module)
        if not terms:
            continue
        weight = state[key]
        dev = torch.device(device) if device is not None else weight.device
        w = weight.to(dev, torch.float32)
        for a, b, scale in terms:
            if tuple(b.shape[:1]) + tuple(a.shape[1:]) != tuple(w.shape):
                raise ValueError(
                    f"LoRA for {module} is {tuple(b.shape[:1]) + tuple(a.shape[1:])}, the layer is {tuple(w.shape)}"
                )
            w.addmm_(b.to(dev, torch.float32), a.to(dev, torch.float32), alpha = float(scale))
        if not module.endswith(keep_float32):
            w = round_merged(w, weight, weight.dtype, module)
        state[key] = w.to(weight.device)
        merged.add(module)
    return merged


def load_h3_image_transformer(
    root: Path,
    *,
    dtype: Any,
    scheme: Optional[str],
    device: Any,
    keep_on_device: bool,
    table: bool = True,
    check_cancelled: Optional[Callable[[], None]] = None,
    lora_deltas: Optional[dict] = None,
) -> tuple[Any, dict]:
    """The DiT from the native ``transformer/`` + ``pdd_fused_heads.safetensors`` (or a converted
    ``transformer_diffusers/``), one block at a time: convert, merge any LoRA (``lora_deltas``, from
    ``read_lora_deltas``) into the dense weights, table the AdaLN, quantize on ``device``, then park on the host unless
    ``keep_on_device``. Host peak = the finished blocks + one dense block."""
    import torch
    from safetensors import safe_open

    check = check_cancelled or (lambda: None)
    merged_loras: set = set()

    def merge(state: dict, keep_float32: tuple = ()) -> None:
        if lora_deltas:
            merged_loras.update(
                merge_lora_deltas_(state, lora_deltas, device = device, keep_float32 = keep_float32)
            )

    block_float32 = QUANT_LINEAR_SUFFIXES if scheme in QUANT_SCHEMES else ()
    if table:
        block_float32 += ("adaln_proj.linear",)

    native = _native_layout(root, "transformer", DIFFUSERS_TRANSFORMER_SUBFOLDER)
    tdir = root / ("transformer" if native else DIFFUSERS_TRANSFORMER_SUBFOLDER)
    raw_config = _read_json(tdir / "config.json")
    if native:
        pdd = _read_json(root / PDD_CONFIG_FILE) if (root / PDD_CONFIG_FILE).is_file() else {}
        config = transformer_config_from_native(
            raw_config, int(pdd.get("num_inference_steps", H3_IMAGE_STEPS))
        )
    else:
        config = {k: v for k, v in raw_config.items() if not k.startswith("_")}
    heads, head_dim = int(config["num_attention_heads"]), int(config["attention_head_dim"])
    if lora_deltas:
        lora_deltas = native_lora_deltas(lora_deltas, heads, head_dim)
    grid = table_timesteps() if table else None
    curve = adaln_curve_plan(grid) if grid is not None else None
    model = build_transformer_skeleton(config, table_grid = None)
    shard_map = native_shard_map(tdir)
    reader = _ShardReader(shard_map)
    target = torch.device(device)
    park = torch.device("cpu") if not keep_on_device else target
    stats = {"quantized_linears": 0, "layout": "native" if native else "diffusers"}

    def converted(prefix_native: str) -> dict:
        out = {}
        for key in [k for k in shard_map if k.startswith(prefix_native)]:
            tensor = reader.get(key)
            pairs = (
                convert_native_transformer_tensor(key, tensor, heads, head_dim)
                if native
                else [(key, tensor)]
            )
            for name, t in pairs:
                out[name] = _cast(t, name, dtype)
        merge(out, block_float32)
        return out

    try:
        top: dict = {}
        block_prefix = "blocks." if native else "transformer_blocks."
        for key in shard_map:
            if key.startswith(block_prefix):
                continue
            tensor = reader.get(key)
            pairs = (
                convert_native_transformer_tensor(key, tensor, heads, head_dim)
                if native
                else [(key, tensor)]
            )
            for name, t in pairs:
                top[name] = _cast(t, name, dtype)
        if native:
            heads_path = root / PDD_HEADS_FILE
            index = root / "model_index.json"
            if index.is_file():
                name = (
                    (_read_json(index).get("_minimax_h3") or {}).get("pdd_fused_heads")
                ) or PDD_HEADS_FILE
                heads_path = root / name
            with safe_open(str(heads_path), framework = "pt", device = "cpu") as f:
                pdd = {k: f.get_tensor(k) for k in f.keys()}
            for name, t in split_pdd_heads(pdd, int(config["num_pdd_heads"])).items():
                top[name] = t.to(torch.float32)
        merge(top)
        blocks = model.transformer_blocks
        model.transformer_blocks = torch.nn.ModuleList()
        _assign(model, top, where = "transformer (top level)")
        model.transformer_blocks = blocks
        if "rope.inv_freq" in shard_map:
            stats["rope_inv_freq"] = apply_checkpoint_inv_freq(model, reader.get("rope.inv_freq"))
        temb = (
            grid_temb((model.time_proj, model.time_embedder), curve[0])
            if curve is not None
            else None
        )
        if temb is not None:
            lin = model.norm_out.linear
            # float32 rows: the final modulation runs in float32 against the float32 heads, as in the reference
            rows = curve_adaln_rows(temb, lin.weight, lin.bias, curve, torch.float32, target)
            convert_norm_out_to_table(model.norm_out, rows)
        check()
        for index, block in enumerate(model.transformer_blocks):
            native_prefix = f"blocks.{index}." if native else f"transformer_blocks.{index}."
            state = converted(native_prefix)
            local = {k[len(f"transformer_blocks.{index}.") :]: v for k, v in state.items()}
            if temb is not None:
                weight = local.pop("adaln_proj.linear.weight")
                bias = local.pop("adaln_proj.linear.bias", None)
                rows = curve_adaln_rows(temb, weight, bias, curve, dtype, target)
                del weight, bias
                convert_block_adaln_to_table(block, rows)
            _assign(block, local, where = f"transformer_blocks.{index}")
            del state, local
            if scheme in QUANT_SCHEMES:
                stats["quantized_linears"] += quantize_block_(block, scheme, device = target)
            block.to(park)
            check()
        if grid is not None:
            install_grid_time_embedding(model, grid)
        model.eval()
        model.requires_grad_(False)
        if keep_on_device:
            model.to(target)
        else:
            for name, child in model.named_children():
                if name != "transformer_blocks":
                    child.to(target if keep_on_device else "cpu")
        stats["bytes_read"] = reader.bytes_read
        if lora_deltas:
            missing = sorted(set(lora_deltas) - merged_loras)
            if missing:
                raise ValueError(
                    f"LoRA layers name no Linear of this MiniMax-H3-Image transformer: {missing[:5]}"
                )
            stats["lora_merged_layers"] = len(merged_loras)
    finally:
        reader.close()
    return model, stats


def load_h3_image_vae(root: Path, *, dtype: Any = None) -> Any:
    """The image VAE from the native ``vae/`` (or a converted ``vae_diffusers/``), fp32 by default."""
    import torch
    from accelerate import init_empty_weights
    from safetensors import safe_open

    native = _native_layout(root, "vae", DIFFUSERS_VAE_SUBFOLDER)
    vdir = root / ("vae" if native else DIFFUSERS_VAE_SUBFOLDER)
    raw = _read_json(vdir / "config.json")
    config = (
        vae_config_from_native(raw)
        if native
        else {k: v for k, v in raw.items() if not k.startswith("_")}
    )
    cls = vae_class()
    with init_empty_weights(include_buffers = False):
        vae = cls.from_config(config)
    heads = int(config.get("decoder_num_attention_heads", 16))
    head_dim = int(config.get("decoder_attention_head_dim", 64))
    state = {}
    files = sorted(vdir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no VAE safetensors under {vdir}")
    for path in files:
        with safe_open(str(path), framework = "pt", device = "cpu") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                pairs = (
                    convert_native_vae_tensor(key, tensor, heads, head_dim)
                    if native
                    else [(key, tensor)]
                )
                for name, t in pairs:
                    state[name] = t.to(dtype or torch.float32) if t.is_floating_point() else t
    _assign(vae, state, where = "vae")
    vae.eval()
    vae.requires_grad_(False)
    return vae


def load_h3_image_text_encoder(
    scheme: Optional[str],
    *,
    dtype: Any,
    text_encoder_repo: str,
    hf_token: Optional[str],
    cache_dir: Optional[str],
    local_files_only: bool,
    cancel_event: Optional[Any] = None,
    fallback_check: Optional[Callable[[], None]] = None,
) -> tuple[Any, Optional[str]]:
    """(encoder on the host, scheme engaged). int8 = Studio's hosted ConvRot conditioner (the video family's file),
    bf16 = the released encoder; a broken hosted file falls back to bf16 (the read layers only,
    ``H3_IMAGE_TE_BF16_READ_GB``). ``fallback_check`` runs before
    that fallback allocates anything and raises when the plan cannot hold it."""
    if scheme == "int8":
        from .video_minimax_h3_te import load_h3_quantized_text_encoder

        # The config comes from the unsloth mirror of the H3 release (h3_image_te_fetch_repo), never MiniMaxAI.
        int8_repo = h3_image_te_fetch_repo(text_encoder_repo, "int8", cache_dir)
        # __wrapped__: this backend owns the encoder's lifetime (the low-host tier frees it after each prompt).
        loader = getattr(
            load_h3_quantized_text_encoder, "__wrapped__", load_h3_quantized_text_encoder
        )
        encoder = loader(
            int8_repo,
            "int8",
            dtype = dtype,
            hf_token = hf_token,
            cache_dir = cache_dir,
            local_files_only = local_files_only,
            cancel_event = cancel_event,
            logger = logger,
        )
        if encoder is not None:
            return encoder, "int8"
        if fallback_check is not None:
            fallback_check()
        logger.warning(
            "diffusion.minimax_h3_image: hosted int8 encoder unusable, loading the bf16 encoder"
        )
    from .diffusion_families import pinned_revision_kwargs
    from .video_minimax_h3_te import h3_read_layers_text_encoder_class

    bf16_repo = h3_image_te_fetch_repo(text_encoder_repo, None, cache_dir)
    # Only the 50 layers hidden_states[50] reads, as the hosted int8 one: layers 50+, norm and head are never read.
    encoder = h3_read_layers_text_encoder_class().from_pretrained(
        bf16_repo,
        subfolder = "text_encoder",
        torch_dtype = dtype,
        token = hf_token,
        cache_dir = cache_dir,
        local_files_only = local_files_only,
        low_cpu_mem_usage = True,
        **pinned_revision_kwargs(bf16_repo),
    )
    encoder.eval()
    return encoder, None


def file_mapped_bytes(module: Any, maps_path: str = "/proc/self/maps") -> tuple[int, int]:
    import bisect

    from .video_minimax_h3_te import _file_mappings

    maps = _file_mappings(maps_path)
    starts = [m[0] for m in maps]
    mapped = total = 0
    seen = set()
    for tensor in list(module.parameters()) + list(module.buffers()):
        if tensor is None or tensor.device.type != "cpu" or not tensor.numel():
            continue
        ptr = int(tensor.data_ptr())
        if ptr in seen:
            continue
        seen.add(ptr)
        size = int(tensor.numel()) * int(tensor.element_size())
        total += size
        i = bisect.bisect_right(starts, ptr) - 1
        if i >= 0 and maps[i][0] <= ptr and ptr + size <= maps[i][1]:
            mapped += size
    return mapped, total


def _log_te_mapped_share(encoder: Any) -> None:
    try:
        mapped, total = file_mapped_bytes(encoder)
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        logger.debug("diffusion.minimax_h3_image: encoder mapping unreadable: %r", exc)
        return
    held = (total - mapped) / 1e9
    log = logger.warning if held > TE_MAPPED_HOST_GB + 0.5 else logger.info
    log(
        "diffusion.minimax_h3_image: text encoder %.1f of %.1f GB mapped from its file (page cache), %.2f GB in "
        "memory (%.1f GB counted)",
        mapped / 1e9,
        total / 1e9,
        held,
        TE_MAPPED_HOST_GB,
    )


TE_TAIL_DROP_ENV = "UNSLOTH_H3_IMAGE_TE_TAIL_DROP"
# A direct ROCm copy out of the encoder's file mapping can wait forever on a host too short to cache the file (RX 9060 XT,
# gfx1151). A host with room keeps the encoder in RAM and never gets here.
TE_STAGED_UPLOAD_ENV = "UNSLOTH_H3_IMAGE_TE_STAGED_UPLOAD"
# Headroom so the kept head fits the cache: an oversized head is evicted whole.
TE_PAGE_KEEP_MARGIN_GB = 2.0


def te_page_keep_bytes(plan: H3ImagePlan) -> Optional[int]:
    if not plan.te_mapped or plan.host_gb is None or plan.host_need_gb is None:
        return None
    room = float(plan.host_gb) - float(plan.host_need_gb) - TE_PAGE_KEEP_MARGIN_GB
    return max(0, int(room * 1e9))


def _plain_cpu_leaves(module: Any) -> list:
    from .diffusion_offload_prefetch import _plain_leaves

    out = []
    seen = set()
    for tensor in list(module.parameters()) + list(module.buffers()):
        if tensor is None:
            continue
        try:
            leaves = _plain_leaves(tensor)
        except Exception:  # noqa: BLE001
            continue
        for leaf in leaves:
            try:
                if leaf.device.type != "cpu" or not leaf.numel():
                    continue
                ptr = int(leaf.data_ptr())
            except Exception:  # noqa: BLE001
                continue
            if ptr not in seen:
                seen.add(ptr)
                out.append(leaf)
    return out


def _module_host_bytes(module: Any) -> int:
    return sum(int(t.numel()) * int(t.element_size()) for t in _plain_cpu_leaves(module))


def _merge_spans(spans: list) -> list:
    out: list = []
    for lo, hi in sorted(spans):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def _file_page_dropper() -> Optional[Callable[[Any], int]]:
    """``drop(module)`` FADV_DONTNEEDs CPU tensors' file pages; clean mappings only (written pages would lose data)."""
    if not sys.platform.startswith("linux") or not hasattr(os, "posix_fadvise"):
        return None
    import bisect
    import ctypes
    import ctypes.util
    import mmap as _mmap

    from .video_minimax_h3_te import _MADV_DONTNEED, _clean_file_mappings

    mappings = _clean_file_mappings()
    if not mappings:
        return None
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno = True)
        madvise = libc.madvise
        madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        madvise.restype = ctypes.c_int
    except (OSError, AttributeError):
        return None
    starts = [m[0] for m in mappings]
    page = _mmap.PAGESIZE
    # re-advise all spans dropped so far: a folio across two layers frees only once both are covered.
    dropped: dict = {}

    def drop(module: Any) -> int:
        spans: dict = {}
        for leaf in _plain_cpu_leaves(module):
            ptr = int(leaf.data_ptr())
            end = ptr + int(leaf.numel()) * int(leaf.element_size())
            i = bisect.bisect_right(starts, ptr) - 1
            if i < 0 or end > mappings[i][1]:
                continue
            spans.setdefault(i, []).append((ptr // page * page, -(-end // page) * page))
        advised = 0
        for i, ranges in spans.items():
            start, _end, offset, path = mappings[i]
            # unmap first: FADV_DONTNEED skips pages still mapped
            fresh = [
                (lo, hi)
                for lo, hi in _merge_spans(ranges)
                if madvise(lo, hi - lo, _MADV_DONTNEED) == 0
            ]
            if not fresh:
                continue
            merged = _merge_spans(dropped.get(i, []) + fresh)
            dropped[i] = merged
            try:
                fd = os.open(path, os.O_RDONLY)
            except OSError:
                continue
            try:
                for lo, hi in merged:
                    try:
                        os.posix_fadvise(fd, offset + lo - start, hi - lo, os.POSIX_FADV_DONTNEED)
                        advised += hi - lo
                    except OSError:
                        pass
            finally:
                os.close(fd)
        return advised

    return drop


def install_te_page_drop(layers: Any, keep_bytes: Optional[int], sizes: Sequence[int]) -> int:
    if keep_bytes is None or _env_off(TE_TAIL_DROP_ENV):
        return 0
    layers = list(layers)
    head = 0
    kept = 0
    for size in sizes:
        if kept + int(size) > keep_bytes:
            break
        kept += int(size)
        head += 1
    if head >= len(layers):
        return 0
    drop = _file_page_dropper()
    if drop is None:
        return 0

    def _after(module: Any, _args: Any, _output: Any) -> None:
        try:
            drop(module)
        except Exception as exc:  # noqa: BLE001
            logger.debug("diffusion.minimax_h3_image: encoder page drop skipped: %r", exc)

    for layer in layers[head:]:
        layer.register_forward_hook(_after)
    tail = sum(int(s) for s in list(sizes)[head:])
    logger.info(
        "diffusion.minimax_h3_image: encoder layers %d-%d (%.1f GB) leave the page cache after use; layers 0-%d "
        "(%.1f GB) stay cached for the next prompt",
        head,
        len(layers) - 1,
        tail / 1e9,
        head - 1,
        kept / 1e9,
    )
    return len(layers) - head


H3_IMAGE_SHARED_UPLOAD_ENV = "UNSLOTH_H3_IMAGE_SHARED_UPLOAD"


def _h3_image_shared_upload_enabled() -> bool:
    return (os.environ.get(H3_IMAGE_SHARED_UPLOAD_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _share_h3_image_mapped_weights(
    modules: Sequence[Any],
    log: Any = None,
    *,
    label: str = "diffusion.h3_image",
) -> tuple[int, int]:
    """Share clean MAP_PRIVATE views before ROCm H2D copies; private-mapping copies turn pages anonymous."""
    if not _h3_image_shared_upload_enabled():
        return 0, 0
    try:
        from .rocm_shared_mapping import share_mapped_weights
        return share_mapped_weights(
            [m for m in modules if m is not None],
            log if log is not None else logger,
            label = label,
        )
    except Exception:  # noqa: BLE001 - the private views upload as before
        return 0, 0


def pin_room_bytes(plan: H3ImagePlan, pinned: Sequence[Any] = ()) -> Optional[int]:
    """Host bytes left for pins, net of ``pinned`` locks that did not replace counted host copies. None without a budget."""
    if plan.host_gb is None or plan.host_need_gb is None:
        return None
    room = int((float(plan.host_gb) - float(plan.host_need_gb)) * 1e9)
    room -= sum(
        max(0, int(getattr(s, "pinned_bytes", 0) or 0) - int(getattr(s, "replaced_bytes", 0) or 0))
        for s in pinned
        if s is not None
    )
    return max(0, room)


def pins_replace_counted(plan: H3ImagePlan) -> bool:
    return bool(
        plan.host_gb is not None
        and plan.host_need_gb is not None
        and (plan.te_kept_on_host or plan.te_mapped)
    )


def make_list_streamer(
    owner: Any,
    members: Any,
    device: Any,
    resident: int,
    role: str,
    *,
    pinned: bool = True,
    reserve_bytes: int = 0,
    max_pin_bytes: Optional[int] = None,
    replaces_counted: bool = False,
    later_host_bytes: int = 0,
    spread: bool = False,
) -> Any:
    """A streamer for ``members[resident:]``: the pinned prefetch one where it fits, else ``ModuleListStreamer``.
    ``later_host_bytes``: host memory the load still takes after this streamer (a split encoder pin leaves it).
    ``spread``: the pinned streamer spaces as many streamed members among the resident ones instead."""
    streamer = None
    if pinned and pinned_stream_enabled():
        from .diffusion_offload_prefetch import stream_module_list
        streamer = stream_module_list(
            owner,
            members,
            device,
            resident,
            logger = logger,
            reserve_bytes = reserve_bytes,
            max_pin_bytes = max_pin_bytes,
            replaces_counted = replaces_counted,
            release_after_forward = role == "text_encoder",
            spread = spread,
        )
    if streamer is None and pinned and role == "text_encoder" and te_partial_pin_enabled():
        streamer = _split_text_encoder_streamer(
            owner,
            members,
            device,
            resident,
            reserve_bytes = reserve_bytes + max(0, int(later_host_bytes)),
            max_pin_bytes = max_pin_bytes,
            replaces_counted = replaces_counted,
        )
    if streamer is None:
        streamer = ModuleListStreamer(members, device, resident)
    streamer._unsloth_role = role
    return streamer


TE_PARTIAL_PIN_ENV = "UNSLOTH_H3_IMAGE_TE_PARTIAL_PIN"
# kept free of the pin budget for the arena's last slab and allocator rounding
TE_PARTIAL_PIN_SLACK_BYTES = 1 << 30


# Host memory a parked stream-tier render takes past the load; 2 GiB dipped under the reserve on Colab L4, 3 GiB holds.
TE_PARTIAL_PIN_RENDER_BYTES = 3 << 30


def te_later_host_bytes(plan: "H3ImagePlan") -> int:
    """Host bytes still taken after the encoder is placed (parked refiner / VAE, render working memory)."""
    if not plan.parked or plan.placement != PLACE_STREAM:
        return 0
    parked = DIT_REFINER_GB + (float(plan.vae_gb) if plan.vae_parked else 0.0)
    return int(parked * 1e9) + TE_PARTIAL_PIN_RENDER_BYTES


def dit_restream_pin_bytes(transformer: Any, plan: "H3ImagePlan", early_streamer: Any) -> int:
    """Pins of a DiT streamer placed after the encoder, else 0; the replaced one's pins stay held, so none are netted."""
    if plan.placement != PLACE_STREAM:
        return 0
    resident = int(plan.dit_resident_blocks or 0)
    if (
        early_streamer is not None
        and getattr(early_streamer, "_unsloth_resident", None) == resident
    ):
        return 0
    from .diffusion_memory import _storage_nbytes

    blocks = list(transformer.transformer_blocks)
    if stream_spread_enabled():
        from .diffusion_offload_prefetch import spread_stream_indices
        blocks = [
            blocks[i] for i in spread_stream_indices(len(blocks), len(blocks) - max(0, resident))
        ]
    else:
        blocks = blocks[max(0, resident) :]
    return int(
        sum(
            sum(_storage_nbytes(t))
            for b in blocks
            for t in list(b.parameters()) + list(b.buffers())
        )
    )


def te_partial_pin_enabled() -> bool:
    return pinned_stream_enabled() and not _env_off(TE_PARTIAL_PIN_ENV)


class SplitListStreamer:
    """Pinned prefetch streamer for the leading layers, pageable ``ModuleListStreamer`` for the rest, seen as one."""

    def __init__(self, pinned: Any, pageable: Any) -> None:
        self.parts = [pinned, pageable]
        self.pinned_bytes = int(getattr(pinned, "pinned_bytes", 0) or 0)
        self.replaced_bytes = int(getattr(pinned, "replaced_bytes", 0) or 0)
        self.streamed = int(getattr(pageable, "streamed", 0) or 0)
        self._host = pageable._host

    def stats(self) -> dict:
        read = getattr(self.parts[0], "stats", None)
        out = dict(read()) if callable(read) else {}
        out["pageable"] = self.streamed
        return out

    def remove(self) -> None:
        for part in self.parts:
            part.remove()
            host = getattr(part, "_host", None)
            if isinstance(host, dict) and host is not self._host:
                host.clear()


def partial_pin_count(
    sizes: Sequence[int],
    budget_bytes: Optional[int],
    *,
    reserve_bytes: int = 0,
    max_pin_bytes: Optional[int] = None,
    replaced: bool = False,
    slack_bytes: Optional[int] = None,
) -> int:
    """Leading members that fit the host pin budget and plan pin room, less ``slack_bytes``."""
    if budget_bytes is None:
        return 0
    if slack_bytes is None:
        slack_bytes = TE_PARTIAL_PIN_SLACK_BYTES
    room = int(budget_bytes) - int(reserve_bytes) - int(slack_bytes)
    if max_pin_bytes is not None and not replaced:
        room = min(room, int(max_pin_bytes) - int(slack_bytes))
    count = total = 0
    for size in sizes:
        if total + int(size) > room:
            break
        total += int(size)
        count += 1
    return count


def _split_text_encoder_streamer(
    owner: Any,
    members: Any,
    device: Any,
    resident: int,
    *,
    reserve_bytes: int = 0,
    max_pin_bytes: Optional[int] = None,
    replaces_counted: bool = False,
) -> Optional[SplitListStreamer]:
    """Pin the leading encoder layers the budget holds, stream the rest; None when none or all fit."""
    from .diffusion_memory import _pin_budget_mib, _storage_nbytes
    from .diffusion_offload_prefetch import pin_replaces_host_enabled, stream_module_list

    members = list(members)
    resident = max(0, min(len(members), int(resident)))
    streamed = members[resident:]
    sizes = [
        sum(sum(_storage_nbytes(t)) for t in list(m.parameters()) + list(m.buffers()))
        for m in streamed
    ]
    budget = _pin_budget_mib()
    count = partial_pin_count(
        sizes,
        None if budget is None else int(budget) << 20,
        reserve_bytes = reserve_bytes,
        max_pin_bytes = max_pin_bytes,
        replaced = bool(replaces_counted and pin_replaces_host_enabled()),
    )
    if count <= 0 or count >= len(streamed):
        return None
    pinned = stream_module_list(
        owner,
        members[: resident + count],
        device,
        resident,
        logger = logger,
        reserve_bytes = reserve_bytes,
        max_pin_bytes = max_pin_bytes,
        replaces_counted = replaces_counted,
        release_after_forward = True,
    )
    if pinned is None:
        return None
    pageable = ModuleListStreamer(streamed[count:], device, 0)
    logger.info(
        "diffusion.minimax_h3_image: text encoder streams %d of %d layers with pinned copies (%.1f GB, the host pin "
        "budget) and %d pageable (%.1f GB)",
        count,
        len(streamed),
        sum(sizes[:count]) / 1e9,
        len(streamed) - count,
        sum(sizes[count:]) / 1e9,
    )
    return SplitListStreamer(pinned, pageable)


def stream_list(
    pipe: Any,
    owner: Any,
    members: Any,
    device: Any,
    resident: int,
    role: str,
    *,
    pinned: bool = True,
    reserve_bytes: int = 0,
    max_pin_bytes: Optional[int] = None,
    replaces_counted: bool = False,
    later_host_bytes: int = 0,
) -> Any:
    """``make_list_streamer``, registered on the pipe by role."""
    streamer = make_list_streamer(
        owner,
        members,
        device,
        resident,
        role,
        pinned = pinned,
        reserve_bytes = reserve_bytes,
        max_pin_bytes = max_pin_bytes,
        replaces_counted = replaces_counted,
        later_host_bytes = later_host_bytes,
    )
    pipe._unsloth_h3_streamers.append(streamer)
    return streamer


def _place_streamed_dit(
    transformer: Any,
    vae: Any,
    device: Any,
    plan: H3ImagePlan,
    pinned_already: Sequence[Any] = (),
) -> Any:
    """Placed before the encoder so the DiT blocks (streamed every step) get the pin budget first."""
    _share_h3_image_mapped_weights([vae, transformer], logger, label = "diffusion.h3_image")
    vae.to(device)
    for name, child in transformer.named_children():
        if name != "transformer_blocks":
            child.to(device)
    resident = int(plan.dit_resident_blocks or 0)
    streamer = make_list_streamer(
        transformer,
        transformer.transformer_blocks,
        device,
        resident,
        "transformer",
        max_pin_bytes = pin_room_bytes(plan, pinned_already),
        replaces_counted = pins_replace_counted(plan),
        spread = stream_spread_enabled(),
    )
    streamer._unsloth_resident = resident
    return streamer


def _host_available_gb() -> Optional[float]:
    """Available host RAM in GB, capped by an enforcing cgroup's headroom: a container's limit, not the host's free RAM.
    The headroom credits clean mapped page cache as the pin budget does, so the plan and its pins read alike."""
    try:
        import psutil
        available = int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001 - psutil missing: the plan's own budget still applies
        return None
    try:
        from utils import host_memory
        headroom_mib = host_memory.credited_cgroup_headroom_mib()
        if headroom_mib is not None:
            available = min(available, int(headroom_mib) << 20)
    except Exception:  # noqa: BLE001 - no readable limit is the same answer as none
        pass
    return available / 1e9


def demotion_host_refusal(
    plan: "H3ImagePlan",
    count: int,
    encoder_loaded: bool = True,
) -> Optional[str]:
    """Why ``count`` more DiT blocks cannot move to system memory (load's host plan, then free RAM), or None."""
    extra = max(0, int(count)) * float(plan.block_gb or 0.0)
    if extra <= 0:
        return None
    if plan.host_gb is not None and plan.host_need_gb is not None:
        te_host = plan_te_host_gb(plan)
        dit_host = float(plan.host_need_gb) - te_host - 4.0
        # as ``plan_placement`` budgets: kept encoder + 4 GB, per-prompt encoder + 1 GB load peak
        need = dit_host + extra + te_host + (4.0 if plan.te_kept_on_host else 1.0)
        if need > float(plan.host_gb):
            return (
                f"{extra:.1f} GB more of DiT blocks in system memory would need {need:.1f} GB beside the "
                f"{te_host:.1f} GB text encoder, over the {plan.host_gb:.1f} GB this load planned with"
            )
    available = _host_available_gb()
    if available is not None:
        te_host = plan_te_host_gb(plan)
        want = extra + (0.0 if encoder_loaded else te_host) + 1.0
        if want > available:
            return (
                f"{extra:.1f} GB more of DiT blocks in system memory"
                + (
                    ""
                    if encoder_loaded
                    else f" plus the {te_host:.1f} GB text encoder it loads per prompt"
                )
                + f" would need {want:.1f} GB, and {available:.1f} GB is free"
            )
    return None


def demote_dit_blocks(
    pipe: Any,
    keep: int,
    why: str = "",
) -> bool:
    """Stream ``blocks[keep:]``, reusing existing pins; True when the residency changed."""
    plan = getattr(pipe, "_unsloth_h3_plan", None)
    streamers = getattr(pipe, "_unsloth_h3_streamers", None)
    if plan is None or plan.placement != PLACE_STREAM or streamers is None:
        return False
    old = next((s for s in streamers if getattr(s, "_unsloth_role", None) == "transformer"), None)
    if old is None:
        return False
    resident = int(getattr(old, "_unsloth_resident", plan.dit_resident_blocks or 0) or 0)
    keep = max(0, min(int(keep), resident))
    if keep >= resident:
        return False
    if (
        getattr(plan, "te_card", None) is not None
        and getattr(pipe, "_unsloth_h3_te_kept", None) is not None
    ):
        # its host copies hold the RAM these blocks need; the next prompt loads it into what is left
        pipe._drop_text_encoder()
    refusal = demotion_host_refusal(
        plan, resident - keep, encoder_loaded = getattr(pipe, "text_encoder", None) is not None
    )
    if refusal is not None:
        logger.warning(
            "diffusion.minimax_h3_image: %s, but %s: keeping %d resident", why, refusal, resident
        )
        pipe.__dict__["_unsloth_h3_demotion_refusal"] = refusal
        return False
    h3_split.drop(pipe)  # it holds the card copies of the blocks that leave
    transformer = pipe.transformer
    device = pipe._device()
    blocks = transformer.transformer_blocks
    from .diffusion_offload_prefetch import PrefetchedListStreamer, stream_module_list
    from .diffusion_minimax_h3_image_speed import speed_levers

    gemm = any(str(name).startswith("h3_int8_gemm") for name in speed_levers(pipe) or ())
    if gemm:
        from .diffusion_int8_gemm import fused_gemm_state

        # Rotation-only swaps need no pinned streaming: they take the pageable fallback, as with no int8 GEMM lever.
        gemm = fused_gemm_state(transformer) is not False
    pageable = isinstance(old, ModuleListStreamer)
    if pageable and int(getattr(old, "streamed", 0) or 0) > 0:
        old.remove()
        new = ModuleListStreamer(blocks, device, keep)
        if gemm and getattr(old, "keeps_parameters", False) and not new.keeps_parameters:
            restore_row_pads(transformer)
    else:
        others = [s for s in streamers if s is not old]
        reuse = old.detach() if isinstance(old, PrefetchedListStreamer) else None
        arenas = list(getattr(old, "arenas", ())) if reuse is not None else []

        def _pinned(count: int) -> Any:
            return stream_module_list(
                transformer,
                blocks,
                device,
                count,
                logger = logger,
                max_pin_bytes = pin_room_bytes(plan, others),
                replaces_counted = pins_replace_counted(plan),
                reuse = reuse,
                reuse_arenas = arenas,
                # spread: the reused (already streamed) blocks stay streamed, the new ones space among the rest
                spread = bool(getattr(old, "spread", False)),
            )

        new = _pinned(keep)
        if new is None and reuse is not None:
            keep = resident
            new = _pinned(resident)
            if new is None:
                new = ModuleListStreamer(blocks, device, resident)
                # a per-call swap leaves the GEMM: row pads back, else cuBLASLt refuses packed row counts
                padded = restore_row_pads(transformer) if gemm and not new.keeps_parameters else 0
                logger.warning(
                    "diffusion.minimax_h3_image: the pinned DiT streamer could not be rebuilt: %d resident "
                    "blocks, the rest stream from pageable memory (%d int8 Linears padded again)",
                    resident,
                    padded,
                )
        if new is None:
            if gemm:
                for block in list(blocks)[:resident]:
                    block.to(device)
                logger.warning(
                    "diffusion.minimax_h3_image: %s, but the blocks cannot be pinned and the int8 GEMM needs "
                    "pinned streaming: keeping %d resident",
                    why,
                    resident,
                )
                return False
            new = ModuleListStreamer(blocks, device, keep)
    new._unsloth_role = "transformer"
    new._unsloth_resident = keep
    streamers[streamers.index(old)] = new
    if keep >= resident:
        return False
    gc.collect()
    _empty_cache()
    before = plan.dit_resident_blocks
    plan.dit_resident_blocks = keep
    if plan.block_gb:
        if plan.working_gb is not None:
            plan.working_gb += (
                max(0.0, float(plan.slack_gb or 0.0)) + (resident - keep) * plan.block_gb
            )
        plan.slack_gb = 0.0
        if plan.host_need_gb is not None:
            plan.host_need_gb += (resident - keep) * plan.block_gb
    plan.reasons = list(plan.reasons) + [
        f"{why}: {before} -> {keep}/{len(blocks)} DiT blocks stay on the device"
    ]
    logger.info("diffusion.minimax_h3_image: %s", plan.reasons[-1])
    return True


# "0": native attention; "1": probe-gated SageAttention, no timing race; unset: kept only where it times faster
INT8_ATTENTION_ENV = "UNSLOTH_H3_IMAGE_INT8_ATTENTION"
CHECKPOINT_ATTENTION_ATTR = "_unsloth_checkpoint_attention"
# the INT8 DiT checkpoint runs INT8 attention on its DiT blocks unless its file says otherwise
SCHEME_ATTENTION = {"int8": "int8"}
ATTENTION_SAVED_ATTR = "_unsloth_h3_attention_saved"
_LOG = logger


def checkpoint_attention_wanted(transformer: Any, scheme: Optional[str]) -> Optional[str]:
    """The DiT blocks' attention backend ("sage" or None) per the env switch or checkpoint."""
    from .diffusion_attention import checkpoint_attention_backend

    raw = (os.environ.get(INT8_ATTENTION_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return None
    if raw in ("1", "on", "true", "yes"):
        return "sage"
    declared = getattr(transformer, CHECKPOINT_ATTENTION_ATTR, None)
    if not declared:
        declared = SCHEME_ATTENTION.get(scheme or "")
    return checkpoint_attention_backend(declared)


def _attention_processors(module: Any) -> list:
    return [
        m for m in module.modules() if hasattr(getattr(m, "processor", None), "_attention_backend")
    ]


def explicit_attention_pick(requested: Any) -> Optional[str]:
    """The load's explicit attention alias ("sage", "native", "cudnn", ...), or None when Studio picks (unset, "auto",
    "unsloth_int8", which is the INT8 attention control's On, or an unknown name)."""
    from .diffusion_attention import ATTN_AUTO, normalize_attention_backend

    try:
        alias = normalize_attention_backend(requested)
    except ValueError:
        return None
    return None if alias in (ATTN_AUTO, "unsloth_int8") else alias


def install_checkpoint_attention(
    pipe: Any,
    device: Any,
    *,
    scheme: Optional[str] = None,
    logger: Any = None,
    int8_policy: Any = None,
    attention_backend: Optional[str] = None,
) -> Optional[str]:
    """Route the DiT blocks to the declared backend (SageAttention must pass its probe here first); the token refiner
    keeps its own. Returns the engaged backend, or None with every processor unchanged. ``attention_backend``: the
    load's pick; an explicit "sage" pins SageAttention on the blocks (no race against native, and INT8 only when its
    control is On), any other explicit pick keeps the checkpoint's SageAttention off."""
    import torch

    log = logger if logger is not None else _LOG
    transformer = getattr(pipe, "transformer", None)
    if transformer is None or getattr(pipe, ATTENTION_SAVED_ATTR, None):
        return None
    pick = explicit_attention_pick(attention_backend)
    want = (
        checkpoint_attention_wanted(transformer, scheme)
        if pick is None
        else "sage"
        if pick == "sage"
        else None
    )
    dev = torch.device(device)
    if want is None or dev.type != "cuda":
        return None
    from .diffusion_attention import ATTENTION_BACKEND_ATTR, apply_attention_backend

    modules = _attention_processors(transformer)
    saved = {m: m.processor._attention_backend for m in modules}
    tag = getattr(transformer, ATTENTION_BACKEND_ATTR, None)

    def restore(only: Any = None) -> None:
        for m, backend in saved.items():
            if only is None or m in only:
                m.processor._attention_backend = backend

    dtype = _module_dtype(transformer, skip_fp32 = True)
    target = types.SimpleNamespace(device = dev.type, dtype = dtype, torch_device = str(dev))
    try:
        engaged = apply_attention_backend(
            pipe,
            want,
            logger = log,
            target = target,
            # an explicit pick is never raced over by the dispatch route
            **({"requested": attention_backend} if pick is not None else {}),
            # only a load's own policy: a direct call keeps the env switch, as before
            **({"int8_policy": int8_policy} if int8_policy is not None else {}),
        )
    except Exception as exc:  # noqa: BLE001 - native attention stays
        engaged = None
        log.warning("diffusion.minimax_h3_image: INT8 attention unavailable (%s)", exc)
    blocks = {id(m) for b in getattr(transformer, "transformer_blocks", ()) for m in b.modules()}
    block_modules = [m for m in modules if id(m) in blocks]
    sage_on = bool(engaged) and "sage" in str(engaged)
    if not sage_on:
        restore()
        setattr(transformer, ATTENTION_BACKEND_ATTR, tag)
    # the env switch, or the user's own SageAttention pick, pins it: no race against native
    forced = pick == "sage" or (os.environ.get(INT8_ATTENTION_ENV) or "").strip().lower() in (
        "1",
        "on",
        "true",
        "yes",
    )
    # The INT8 kernel takes the DiT blocks only when >2% faster than the race winner; its block race also times
    # SageAttention vs native, so SageAttention's own race runs only when the kernel neither won nor timed the blocks
    kernel_blocks, race = _race_int8_kernel(
        transformer,
        block_modules,
        saved,
        dev,
        dtype,
        (None if not forced else True) if sage_on else False,
        forced,
        log,
        **({"policy": int8_policy} if int8_policy is not None else {}),
    )
    if race is None and sage_on and not forced and not kernel_blocks:
        race = race_checkpoint_attention(transformer, saved, dtype, device = dev)
    sage_kept = sage_on and (forced or race is None or race["keep"])
    if kernel_blocks:
        from .diffusion_int8_attention import BACKEND as INT8_KERNEL

        restore()
        setattr(transformer, ATTENTION_BACKEND_ATTR, tag)
        setattr(pipe, ATTENTION_SAVED_ATTR, (saved, tag))
        log.info(
            "diffusion.minimax_h3_image: INT8 attention (%s) on %d DiT blocks, as the checkpoint declares",
            INT8_KERNEL,
            kernel_blocks,
        )
        return INT8_KERNEL
    if not sage_on:
        return None
    if not sage_kept:
        restore()
        setattr(transformer, ATTENTION_BACKEND_ATTR, tag)
        log.info(
            "diffusion.minimax_h3_image: INT8 attention (%s) kept off: a DiT block's attention took %.2f ms with it "
            "against %.2f ms with %s on this card",
            engaged,
            race["ms"][1],
            race["ms"][0],
            race["native"],
        )
        return None
    restore(only = [m for m in modules if id(m) not in blocks])
    setattr(pipe, ATTENTION_SAVED_ATTR, (saved, tag))
    log.info(
        "diffusion.minimax_h3_image: INT8 attention (%s) on %d DiT blocks, as the checkpoint declares",
        engaged,
        len(block_modules),
    )
    return engaged


# Rows of the race's packed sequence: a 2048x2048 canvas (64 x 64 latent patches) plus a prompt.
_RACE_ROWS = (4096, 300)
_KERNEL_RACE_IMAGES = (4096, 1024)
_KERNEL_LARGE_ROWS = 2560
# Off: the block race wins 3-5% (L4 / G4 / A100) but 2048x2048 renders end to end run 6-13% slower.
KERNEL_AUTO = False
_RACE_ROUNDS = 7
ATTENTION_RACE_ATTR = "_unsloth_h3_attention_race"


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _paired_ratio(times: list, first: int, second: int) -> float:
    """Median over the rounds of variant ``first``'s time over variant ``second``'s in the same round: a card whose
    clock moves while it is timed moves both alike, so the decision does not depend on which variant ran first."""
    return _median([a / b for a, b in zip(times[first], times[second]) if b > 0] or [float("inf")])


@contextlib.contextmanager
def _weights_on(module: Any, device: Any) -> Any:
    """Swap ``module``'s host tensors for ``device`` copies, restoring the same host tensors after (streamers hold them)."""
    import torch

    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    swapped: list = []
    try:
        for owner in module.modules():
            for kind, table in (("p", owner._parameters), ("b", owner._buffers)):
                for name, tensor in list(table.items()):
                    # The full device, index included: a tensor on another card is staged too.
                    if tensor is None or tensor.device == device:
                        continue
                    moved = tensor.to(device)
                    swapped.append((table, name, tensor))
                    table[name] = (
                        torch.nn.Parameter(moved, requires_grad = False) if kind == "p" else moved
                    )
        yield module
    finally:
        for table, name, tensor in reversed(swapped):
            table[name] = tensor


def race_checkpoint_attention(
    transformer: Any,
    saved: dict,
    dtype: Any,
    *,
    kernel: bool = False,
    device: Any = None,
    kernel_pair: bool = False,
) -> Optional[dict]:
    """Time one resident DiT block's attention module with the engaged INT8 backend against the backend it had
    (which keeps Studio's strided layout and fused q/k norm + RoPE); ``keep`` when INT8 is more than 2% faster.
    A fully streamed DiT stages the first block's attention on CUDA ``device`` for the race, so it decides as a resident
    layout would (else images differ by layout). None when nothing could be timed (the caller keeps the INT8 route).

    ``kernel`` adds Studio's INT8 attention kernel on the backend the block had: ``kernel`` maps each image row
    count of ``_KERNEL_RACE_IMAGES`` to the [native, engaged, kernel] medians in ms and ``paired`` to the per-round
    [engaged / native, kernel / native, kernel / engaged] median ratios the decisions use."""
    import torch

    attn = None
    norm = None
    streamed = None
    for block in getattr(transformer, "transformer_blocks", ()) or ():
        module = getattr(block, "attn", None)
        params = list(module.parameters()) if module is not None else []
        if module not in saved or not params:
            continue
        if all(p.is_cuda for p in params):
            attn, norm = module, getattr(block, "norm1", None)
            break
        if streamed is None:
            streamed = (module, getattr(block, "norm1", None))
    stage = None
    if attn is None and streamed is not None and device is not None:
        stage = torch.device(device)
        if stage.type != "cuda":
            stage = None
        else:
            attn, norm = streamed
    rope = getattr(transformer, "rope", None)
    if attn is None or norm is None or rope is None:
        return None
    proc = attn.processor
    engaged = proc._attention_backend
    native = saved[attn]
    kernel = kernel and hasattr(type(proc), "_unsloth_int8")
    routed = (getattr(proc, "_unsloth_int8", False), getattr(proc, "_unsloth_int8_min_tokens", 0))
    device = stage if stage is not None else next(attn.parameters()).device
    width = int(norm.normalized_shape[0])
    text = _RACE_ROWS[1]

    def timed(image: int, variants: tuple) -> list:
        side = int(math.isqrt(image))
        g = torch.Generator(device = "cpu").manual_seed(7)
        x = torch.randn(1, image + text, width, generator = g).to(device = device, dtype = dtype)
        idx = torch.arange(image)
        pos = torch.zeros(image + text, 3, dtype = torch.float64)
        pos[text:, 1] = (idx // side).double()
        pos[text:, 2] = (idx % side).double()
        pos[:text, 0] = torch.arange(text).double()
        rotary = rope(pos.to(device))

        def select(variant: tuple) -> None:
            proc._attention_backend = variant[0]
            if kernel:
                proc._unsloth_int8, proc._unsloth_int8_min_tokens = variant[1], 0

        def once() -> float:
            a = torch.cuda.Event(enable_timing = True)
            b = torch.cuda.Event(enable_timing = True)
            a.record()
            attn(x, rotary, None)
            b.record()
            b.synchronize()
            return a.elapsed_time(b)

        times: list = [[] for _ in variants]
        for variant in variants:
            select(variant)
            for _ in range(2):
                attn(x, rotary, None)
        # interleaved, alternate rounds reversed: a card changing clock mid-timing (A100, L4) skews every variant alike
        order = list(range(len(variants)))
        for r in range(_RACE_ROUNDS):
            for i in order if r % 2 == 0 else order[::-1]:
                select(variants[i])
                times[i].append(once())
        return times

    variants = ((native, False), (engaged, False)) + (((native, True),) if kernel else ())
    try:
        with (
            torch.no_grad(),
            torch.cuda.device(device),
            _weights_on(attn, device) if stage is not None else contextlib.nullcontext(),
        ):
            if kernel_pair:
                if not kernel:
                    return None
                times = timed(_RACE_ROWS[0], (variants[0], variants[2]))
                return {"ms": [_median(t) for t in times], "ratio": _paired_ratio(times, 1, 0)}
            rows = {
                image: timed(image, variants)
                for image in (_KERNEL_RACE_IMAGES if kernel else _RACE_ROWS[:1])
            }
    except torch.OutOfMemoryError:
        if stage is None:
            raise
        # no room for a streamed block's attention beside the load: untimed, as before
        return None
    except Exception:  # noqa: BLE001 - untimed: the caller keeps the INT8 route it already engaged
        return None
    finally:
        proc._attention_backend = engaged
        if kernel:
            proc._unsloth_int8, proc._unsloth_int8_min_tokens = routed
    large = rows[_RACE_ROWS[0]]
    found = {
        "keep": _paired_ratio(large, 1, 0) < 0.98,
        "ms": [_median(t) for t in large[:2]],
        "native": str(native),
        "staged": stage is not None,
    }
    if kernel:
        found["kernel"] = {n: [_median(t) for t in times] for n, times in rows.items()}
        found["paired"] = {
            n: [_paired_ratio(times, 1, 0), _paired_ratio(times, 2, 0), _paired_ratio(times, 2, 1)]
            for n, times in rows.items()
        }
    return found


GFX1151_RACE_ENV = "UNSLOTH_H3_IMAGE_GFX1151_RACE"
GFX1201_RACE_ENV = "UNSLOTH_H3_IMAGE_GFX1201_RACE"
_RDNA_RACE_ENVS = {"gfx1151": GFX1151_RACE_ENV, "gfx1201": GFX1201_RACE_ENV}


def _rdna_image_race(
    transformer: Any, dev: Any, dtype: Any, modules: list, sage: Optional[bool]
) -> tuple:
    import torch
    from . import diffusion_int8_attention as i8
    from .diffusion_minimax_h3_image_rdna import rdna_native_qkv

    try:
        device = torch.device(dev)
        if device.type != "cuda" or not i8._is_rocm():
            return None, None
        if sage is not False:
            return None, "SageAttention runs the blocks"
        if sys.platform != "linux":
            return None, "it was measured on Linux only"
        if dtype != torch.bfloat16:
            return None, "it was measured in bfloat16 only"
        arch = i8._gfx_arch(i8._device_index(device))
        if arch not in _RDNA_RACE_ENVS:
            return None, f"no measurement switched it on for {arch or 'this card'}"
        if os.environ.get(_RDNA_RACE_ENVS[arch], "").strip() == "0":
            return None, f"{_RDNA_RACE_ENVS[arch]}=0"
        if not rdna_native_qkv(transformer):
            return None, "it was measured on the hosted INT8 weights only and these are not"
        if not all(
            m.heads == 56
            and i8._head_dim(m) == 128
            and getattr(m.processor, "_unsloth_stock_dispatch", False)
            for m in modules
        ):
            return None, "the attention blocks are not the measured ones"
        return arch, None
    except Exception as exc:  # noqa: BLE001
        return None, f"the card check failed: {exc}"


def _race_int8_kernel(
    transformer: Any,
    block_modules: list,
    saved: dict,
    dev: Any,
    dtype: Any,
    sage: Optional[bool],
    forced: bool,
    log: Any,
    policy: Any = None,
) -> tuple:
    """Route the DiT blocks to Studio's INT8 attention kernel when it matches fp32 attention on this card and is more
    than 2% faster than what they would run (SageAttention or their native backend) on a resident block.
    ``sage``: True when SageAttention runs them (pinned), False when it does not, None when it is engaged but still
    has to win its race against the native backend: the block race times it too and decides that as well.
    ``forced`` (the env switch pinned SageAttention) leaves the kernel alone unless the kernel's own switch forces it.
    Returns (blocks routed, 0 keeps the incumbent; the block race's result or None when no block race ran)."""
    import torch

    from . import diffusion_int8_attention as int8_attention

    setting = int8_attention.mode(policy)
    if not block_modules or setting == "off" or (setting != "force" and forced):
        return 0, None
    rdna = setting != "force" and not KERNEL_AUTO
    arch, reason = (
        _rdna_image_race(transformer, dev, dtype, block_modules, sage) if rdna else (None, None)
    )
    if rdna and not arch:
        if reason:
            log.info(
                "diffusion.int8_attention: Auto keeps the standard attention for %s (%s)",
                type(transformer).__name__,
                reason,
            )
        return 0, None
    started = time.perf_counter()
    record: dict = {"mode": setting, "incumbent": "sage" if sage else "native"}
    setattr(transformer, ATTENTION_RACE_ATTR, record)
    race = None
    try:
        ready = int8_attention.install_int8_attention(
            transformer,
            device = dev,
            dtype = dtype,
            modules = block_modules,
            force = True,
            logger = log,
            policy = policy,
        )
        record["checked_s"] = round(time.perf_counter() - started, 3)
        # which INT8 implementation passed the card check: the CUDA kernel, or Triton where it cannot load
        impls = {getattr(m.processor, "_unsloth_int8_impl", None) for m in block_modules}
        record["impl"] = "/".join(sorted(x for x in impls if x)) or None
        if not ready or setting == "force":
            record["blocks"] = ready
            return ready, None
        for m in block_modules:
            m.processor._unsloth_int8 = False
        if rdna:
            if ready == len(block_modules) and impls == {"triton"}:
                race = race_checkpoint_attention(
                    transformer, saved, dtype, kernel = True, device = dev, kernel_pair = True
                )
            if race is None:
                record["blocks"] = 0
                return 0, None
            wins = race["ratio"] < 0.90
            routed = len(block_modules) if wins else 0
            record.update(blocks = routed, timed = "block", ms = {"4096": race["ms"]})
            log.info(
                "diffusion.minimax_h3_image: %s attention %.2f ms vs %.2f ms native, %d blocks",
                arch,
                race["ms"][1],
                race["ms"][0],
                routed,
            )
            if wins:
                for m in block_modules:
                    m.processor._unsloth_int8_min_tokens = _RACE_ROWS[0]
                    m.processor._unsloth_int8_image_2k = True
                    m.processor._unsloth_int8 = True
            return routed, race
        race = race_checkpoint_attention(transformer, saved, dtype, kernel = True)
        if race is None or "kernel" not in race:
            # no block on the card to time (a streamed DiT): the attention-only race on synthetic q, k, v decides
            race = None
            routed = int8_attention.install_int8_attention(
                transformer,
                device = dev,
                dtype = dtype,
                modules = block_modules,
                incumbent = _sage_incumbent(block_modules[0])
                if sage is not False
                else int8_attention._sdpa_incumbent(saved.get(block_modules[0])),
                logger = log,
                policy = policy,
            )
            record.update(blocks = routed, timed = "attention")
            return routed, None
        if sage is None:
            sage = bool(race["keep"])
            record["incumbent"] = "sage" if sage else "native"
        rows = race["kernel"]
        paired = race.get("paired") or {
            n: [r[1] / r[0], r[2] / r[0], r[2] / r[1]] for n, r in rows.items()
        }
        large, small = (rows[n] for n in _KERNEL_RACE_IMAGES)
        margin = int8_attention.RACE_MARGIN
        wins = paired[_KERNEL_RACE_IMAGES[0]][2 if sage else 1] < margin
        short = paired[_KERNEL_RACE_IMAGES[1]]
        # short sequences fall back to the native backend, so the kernel must beat it and SageAttention there
        everywhere = wins and short[1] < margin and (not sage or short[2] < margin)
        record.update(
            timed = "block",
            ms = {str(n): [round(v, 3) for v in rows[n]] for n in rows},
            blocks = len(block_modules) if wins else 0,
        )
        log.info(
            "diffusion.minimax_h3_image: INT8 attention kernel race on a DiT block: %.2f ms against %.2f ms with %s "
            "(%d + %d rows), %.2f ms against %.2f ms (%d + %d rows): %s",
            large[2],
            large[1 if sage else 0],
            "SageAttention" if sage else race["native"],
            _KERNEL_RACE_IMAGES[0],
            _RACE_ROWS[1],
            small[2],
            small[0],
            _KERNEL_RACE_IMAGES[1],
            _RACE_ROWS[1],
            "engaged" if wins else "kept off",
        )
        if not wins:
            return 0, race
        for m in block_modules:
            m.processor._unsloth_int8 = True
            m.processor._unsloth_int8_min_tokens = 0 if everywhere else _KERNEL_LARGE_ROWS
        record["min_tokens"] = 0 if everywhere else _KERNEL_LARGE_ROWS
        return len(block_modules), race
    except Exception as exc:  # noqa: BLE001 - the incumbent stays
        for m in block_modules:
            if hasattr(type(m.processor), "_unsloth_int8"):
                m.processor._unsloth_int8 = False
        if isinstance(exc, torch.OutOfMemoryError):
            raise
        record.update(blocks = 0, error = repr(exc)[:200])
        log.info("diffusion.minimax_h3_image: INT8 attention kernel skipped (%s)", exc)
        return 0, race if race is not None and "keep" in race else None
    finally:
        record["seconds"] = round(time.perf_counter() - started, 3)


def _sage_incumbent(attn: Any) -> tuple:
    """(name, callable(q, k, v)) making the SageAttention call the strided processor makes."""
    from .video_minimax_h3_attn import h3_processor_base

    backend = attn.processor._attention_backend
    dispatch = getattr(
        sys.modules.get(h3_processor_base(attn).__module__), "dispatch_attention_fn", None
    )
    if not callable(dispatch):
        raise RuntimeError("no attention dispatcher to time SageAttention with")

    def sage(q: Any, k: Any, v: Any) -> Any:
        return dispatch(
            q,
            k,
            v,
            attn_mask = None,
            dropout_p = 0.0,
            is_causal = False,
            backend = backend,
            parallel_config = None,
        )

    return str(getattr(backend, "value", backend)), sage


def remove_checkpoint_attention(pipe: Any) -> int:
    """Every attention processor back to the backend it had before ``install_checkpoint_attention``."""
    entry = getattr(pipe, ATTENTION_SAVED_ATTR, None)
    if not entry:
        return 0
    from .diffusion_attention import ATTENTION_BACKEND_ATTR
    from .diffusion_int8_attention import remove_int8_attention

    remove_int8_attention(getattr(pipe, "transformer", None))

    saved, tag = entry
    for m, backend in saved.items():
        m.processor._attention_backend = backend
        if getattr(m.processor, "_unsloth_int8_image_2k", False):
            m.processor._unsloth_int8_image_2k = False
    transformer = getattr(pipe, "transformer", None)
    if transformer is not None:
        setattr(transformer, ATTENTION_BACKEND_ATTR, tag)
    setattr(pipe, ATTENTION_SAVED_ATTR, None)
    return len(saved)


def _place_text_encoder(
    pipe: Any,
    encoder: Any,
    plan: H3ImagePlan,
    device: Any,
    *,
    per_prompt: bool = False,
    reserve_bytes: int = 0,
    pinned_already: Sequence[Any] = (),
    dit_pin_bytes: int = 0,
) -> Any:
    """``per_prompt`` (low-host tier, encoder reloaded each prompt) streams pageable: pinning would copy 27 GB per
    prompt. ``pinned_already``: streamers whose pins count against the host room first. ``dit_pin_bytes``: pins a DiT
    streamer placed after the encoder still takes (``dit_restream_pin_bytes``); a split encoder pin leaves them."""
    if encoder is None:
        return None
    try:
        import torch
        dev = torch.device(device)
        if dev.type == "cuda":
            from .diffusion_patch_embed import install_patch_embed_linear
            install_patch_embed_linear(
                types.SimpleNamespace(components = {"text_encoder": encoder}),
                types.SimpleNamespace(device = dev.type),
                logger = logger,
                rocm_only = True,
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("diffusion.minimax_h3_image: patch_embed_linear skipped: %s", exc)
    _share_h3_image_mapped_weights([encoder], logger, label = "diffusion.h3_image_te")
    keep = te_page_keep_bytes(plan) if per_prompt else None
    stager = _encoder_stager(device) if keep is not None else None
    if stager is not None and plan.placement in (PLACE_RESIDENT, PLACE_SEQUENTIAL):
        stager.move(encoder)
    if plan.placement == PLACE_RESIDENT:
        with mapped_upload([encoder], device, logger = logger, shared_radeon = not per_prompt):
            encoder.to(device)
    elif plan.placement in (PLACE_STREAM, PLACE_DIT_RESIDENT):
        layers = encoder.model.language_model.layers
        # the parked pieces make room on the first card only
        te_card = getattr(plan, "te_card", None)
        parked = plan.parked and plan.placement == PLACE_STREAM and te_card is None
        if parked:
            from .host_pinning import host_pinning_allowed
            pin = not per_prompt and host_pinning_allowed(device)
        for name, child in encoder.model.named_children():
            if name == "language_model":
                continue
            if parked and name == "visual":
                park_on_host(child, device, pin = pin, per_forward = True)
            else:
                child.to(device)
        for name, child in encoder.model.language_model.named_children():
            if name == "layers":
                continue
            if parked and name == "embed_tokens":
                lookup_on_host(child, device)
            else:
                child.to(device)
        resident = int(plan.te_resident_layers or 0)
        on_card = per_prompt and te_card is not None
        if on_card:
            from .diffusion_minimax_h3_image_cards import EncoderFill
            EncoderFill(
                pipe, encoder.model.language_model, layers, device, resident, _file_page_dropper()
            )
            return encoder
        sizes = [_module_host_bytes(layer) for layer in layers] if keep is not None else ()
        if stager is not None:
            for layer in layers[:resident]:
                stager.move(layer)
        te_streamer = stream_list(
            pipe,
            encoder.model.language_model,
            layers,
            device,
            resident,
            "text_encoder",
            pinned = not per_prompt,
            reserve_bytes = reserve_bytes,
            max_pin_bytes = pin_room_bytes(plan, pinned_already),
            replaces_counted = pins_replace_counted(plan),
            later_host_bytes = te_later_host_bytes(plan) + max(0, int(dit_pin_bytes)),
        )
        if keep is not None:
            # after the streamer's hooks, so each tail layer is back on its host views
            leaving = install_te_page_drop(layers, keep, sizes)
            if stager is None and leaving:
                try:
                    from .diffusion_minimax_h3_image_te_read import encoder_read_ahead
                    stager = encoder_read_ahead(
                        pipe, te_streamer, layers, len(layers) - leaving, device
                    )
                except Exception as exc:  # noqa: BLE001 - the copies out of the mapping need none of this
                    logger.warning(
                        "diffusion.minimax_h3_image: encoder read-ahead skipped: %r", exc
                    )
            te_streamer.stager = stager
    return encoder


def _encoder_stager(device: Any) -> Optional[StagedUploads]:
    import torch

    from .rocm_bf16 import is_rocm_torch

    if not is_rocm_torch(torch) or _env_off(TE_STAGED_UPLOAD_ENV):
        return None
    logger.info(
        "diffusion.minimax_h3_image: encoder layers upload through a pinned buffer (host RAM is short)"
    )
    return StagedUploads(device)


def stage_minimax_h3_image_downloads(
    repo_id: str = H3_IMAGE_BASE_REPO,
    *,
    dtype: Any = None,
    device: Any = "cuda",
    transformer_quant: Optional[str] = None,
    text_encoder_quant: Optional[str] = "int8",
    text_encoder_repo: Optional[str] = None,
    hf_token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    local_files_only: bool = False,
    cancel_event: Optional[Any] = None,
    check_cancelled: Optional[Callable[[], None]] = None,
    plan_width: int = 2048,
    plan_height: int = 2048,
    loras: Sequence[tuple] = (),
    include_te: bool = True,
    include_dit: bool = True,
    resident_present: bool = False,
    reclaimable_host_gb: float = 0.0,
    listings: Optional[dict[str, dict[str, Any]]] = None,
    on_dit_source: Optional[Callable[[Optional[str]], None]] = None,
) -> Optional[Path]:
    import threading as _threading
    from fnmatch import fnmatch

    import torch
    from huggingface_hub import HfApi

    from . import hub_reachability
    from .diffusion_download_pool import download_workers, run_downloads
    from .diffusion_families import detect_family, family_prequant_filename, family_prequant_repo
    from .diffusion_precision import torchao_quantize_importable
    from .video_minimax_h3_te import h3_te_quant_filename, h3_te_quant_source
    from .diffusion_families import pinned_revision_kwargs
    from utils.hf_xet_fallback import hf_hub_download_with_xet_fallback

    base_revision = pinned_revision_kwargs(repo_id).get("revision")
    check = check_cancelled or (lambda: None)
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Cancelled")
    check()
    if os.path.isdir(str(repo_id)):
        return Path(repo_id)
    if local_files_only or not _h3_image_prelock_stage_enabled():
        return None

    active_cancel = cancel_event if cancel_event is not None else _threading.Event()
    known_listings: dict[str, dict[str, int]] = {}
    if listings:
        for l_repo, entries in listings.items():
            known_listings[l_repo] = {
                name: int(val[0] if isinstance(val, tuple) else val)
                for name, val in entries.items()
            }

    def _repo_listing(target_repo: str) -> dict[str, int]:
        if target_repo not in known_listings:
            info = hub_reachability.model_info(
                HfApi(token = hf_token or None),
                target_repo,
                files_metadata = True,
                skip_when_unreachable = False,
            )
            known_listings[target_repo] = {
                s.rfilename: int(getattr(s, "size", 0) or 0)
                for s in getattr(info, "siblings", None) or ()
                if getattr(s, "rfilename", None)
            }
        return known_listings[target_repo]

    try:
        base_listing = _repo_listing(repo_id)
    except Exception as exc:  # noqa: BLE001
        if _is_download_cancelled(exc, active_cancel):
            raise
        return None

    def _announce(cb: Optional[Callable], arg: Any) -> None:
        if cb is None:
            return
        try:
            cb(arg)
        except Exception:  # noqa: BLE001
            pass

    staged_base_paths: dict[str, str] = {}
    te_repo = text_encoder_repo
    if te_repo is None and "model_index.json" in base_listing:
        try:
            idx_path = hf_hub_download_with_xet_fallback(
                repo_id,
                "model_index.json",
                hf_token,
                cache_dir = cache_dir,
                revision = base_revision,
                cancel_event = active_cancel,
                reuse_other_cache_root = True,
                local_files_only = local_files_only,
            )
            staged_base_paths["model_index.json"] = idx_path
            index = _read_json(Path(idx_path))
            te_entry = index.get("text_encoder")
            if isinstance(te_entry, list) and len(te_entry) > 2 and isinstance(te_entry[2], dict):
                te_repo = te_entry[2].get("pretrained_model_name_or_path")
        except Exception as exc:  # noqa: BLE001
            if _is_download_cancelled(exc, active_cancel):
                raise
    te_repo = te_repo or H3_IMAGE_TEXT_ENCODER_REPO
    check()

    dtype = dtype or torch.bfloat16
    dev = torch.device(device)
    vram, host = (
        _planning_budgets(dev, reclaimable_host_gb) if resident_present else device_budgets(dev)
    )
    te_scheme = "int8" if (text_encoder_quant or "").strip().lower() == "int8" else None
    inflight = stream_inflight() if dev.type == "cuda" else 1
    hosted_reachable = (
        include_dit
        and not os.path.isdir(str(repo_id))
        and hosted_dit_takes_loras([path for path, _weight in loras])
    )
    scheme, scheme_reason = resolve_dit_scheme(
        transformer_quant,
        device = dev,
        vram_gb = vram,
        width = plan_width,
        height = plan_height,
        host_gb = host,
        te_gb = te_gb_for(te_scheme),
        inflight = inflight,
        measured_bf16 = True,
        hosted_int8 = hosted_reachable
        and _rdna_auto_may_apply(transformer_quant, dev)
        and _hosted_int8_reachable(repo_id, hf_token, cache_dir, local_files_only),
        rdna_probe = False,
    )
    hosted_reachable = hosted_reachable and (not loras or scheme == "int8")
    rdna_reason = (
        _rdna_reason(dev, dtype, probe = False) if scheme == "int8" and hosted_reachable else None
    )
    table = adaln_table_enabled()
    link_probe = not resident_present
    h2d, block_tops = (
        link_measurements(dev, scheme, probe = link_probe) if dev.type == "cuda" else (None, None)
    )
    plan_args = {
        "vram_gb": vram if dev.type == "cuda" else None,
        "host_gb": host,
        "dit_gb": dit_gb_for(scheme, table),
        "width": plan_width,
        "height": plan_height,
        "forced": (os.environ.get(PLACEMENT_ENV) or "").strip().lower() or None,
        "inflight": inflight,
        "h2d_gib_s": h2d,
        "block_tops": block_tops,
        "park": park_setting(),
        "te_mapped": te_mapped_for(te_scheme, supplied = not include_te, local_encoder = False),
    }
    try:
        plan = plan_placement(te_gb = te_gb_for(te_scheme), **plan_args)
    except RuntimeError:
        # Defer placement refusal to the loader: it runs after teardown frees the exact budgets.
        return None
    if rdna_reason is not None and not _rdna_takes_plan(plan):
        rdna_reason = None
    if rdna_reason is None and scheme_reason == _rdna_auto_reason_text():
        te_gb_now = te_gb_for(te_scheme)
        scheme, scheme_reason = _rdna_auto_fallback(
            vram, plan_width, plan_height, host, te_gb_now, inflight
        )
        plan_args["dit_gb"] = dit_gb_for(scheme, table)
        plan_args["h2d_gib_s"], plan_args["block_tops"] = (
            link_measurements(dev, scheme, probe = link_probe) if dev.type == "cuda" else (None, None)
        )
        try:
            plan = plan_placement(te_gb = te_gb_now, **plan_args)
        except RuntimeError:
            return None

    dit_entries: list[tuple[str, str]] = []
    if (
        include_dit
        and hosted_reachable
        and scheme in QUANT_SCHEMES
        and (rdna_reason is not None or torchao_quantize_importable())
    ):
        fam = detect_family(repo_id) or detect_family("", override = H3_IMAGE_FAMILY_NAME)
        dit_repo = family_prequant_repo(fam, scheme, repo_id) if fam is not None else None
        dit_file = family_prequant_filename(fam, scheme) if fam is not None else None
        if (
            dit_repo
            and dit_file
            and hosted_prequant_available(
                dit_repo,
                dit_file,
                hf_token = hf_token,
                cache_dir = cache_dir,
                local_files_only = local_files_only,
            )
        ):
            _announce(on_dit_source, scheme)
            dit_entries.append((dit_repo, dit_file))
    base_patterns = list(H3_IMAGE_BASE_PATTERNS)
    if include_dit and not dit_entries:
        if loras and scheme in QUANT_SCHEMES and not torchao_quantize_importable():
            return None  # the load refuses this LoRA here: do not fetch 66 GB first
        _announce(on_dit_source, None)
        base_patterns.extend(H3_IMAGE_DENSE_DIT_PATTERNS)

    te_primary: list[tuple[str, str]] = []
    te_aux: list[tuple[str, str]] = []
    if include_te:
        # also where RAM is short and each prompt loads the encoder: its first image must not download 27 GB
        if te_scheme == "int8":
            int8_te_repo = h3_te_quant_source("int8")
            int8_te_file = h3_te_quant_filename("int8")
            if int8_te_repo and int8_te_file:
                te_primary.append((int8_te_repo, int8_te_file))
            te_cfg_repo = h3_image_te_fetch_repo(te_repo, "int8", cache_dir)
            te_aux.append((te_cfg_repo, H3_IMAGE_TE_CONFIG_FILE))
        else:
            bf16_repo = h3_image_te_fetch_repo(te_repo, None, cache_dir)
            try:
                bf16_files = sorted(
                    (name for name in _repo_listing(bf16_repo) if name.startswith("text_encoder/")),
                    key = lambda n: (-_repo_listing(bf16_repo).get(n, 0), n),
                )
                for name in bf16_files:
                    (te_primary if name.endswith(".safetensors") else te_aux).append(
                        (bf16_repo, name)
                    )
            except Exception as exc:  # noqa: BLE001
                if _is_download_cancelled(exc, active_cancel):
                    raise

    matched_base = [
        name
        for name in base_listing
        if name not in staged_base_paths and any(fnmatch(name, pat) for pat in base_patterns)
    ]
    matched_base.sort(key = lambda n: (not n.endswith(".safetensors"), -base_listing.get(n, 0), n))

    def _fetch_optional(entry: tuple[str, str], ev: _threading.Event) -> Optional[str]:
        t_repo, t_file = entry
        try:
            return hf_hub_download_with_xet_fallback(
                t_repo,
                t_file,
                hf_token,
                cache_dir = cache_dir,
                cancel_event = ev,
                reuse_other_cache_root = True,
                local_files_only = local_files_only,
            )
        except Exception as exc:  # noqa: BLE001
            if _is_download_cancelled(exc, ev, active_cancel):
                raise
            logger.warning(
                "diffusion.minimax_h3_image: pre-stage fetch %s/%s failed (%s)",
                t_repo,
                t_file,
                exc,
            )
            return None

    def _fetch_base(rfilename: str, ev: _threading.Event) -> tuple[str, str]:
        local = hf_hub_download_with_xet_fallback(
            repo_id,
            rfilename,
            hf_token,
            cache_dir = cache_dir,
            revision = base_revision,
            cancel_event = ev,
            reuse_other_cache_root = True,
            local_files_only = local_files_only,
        )
        return rfilename, local

    dit_tasks = [functools.partial(_fetch_optional, entry) for entry in dit_entries]
    te_tasks = [functools.partial(_fetch_optional, entry) for entry in (*te_primary, *te_aux)]
    base_tasks = [functools.partial(_fetch_base, name) for name in matched_base]

    overlap = _h3_image_fetch_overlap_enabled()
    t_stage = time.perf_counter()
    workers = 1
    if overlap:
        large_base = [
            functools.partial(_fetch_base, name)
            for name in matched_base
            if name.endswith(".safetensors")
        ]
        small_base = [
            functools.partial(_fetch_base, name)
            for name in matched_base
            if not name.endswith(".safetensors")
        ]
        te_pri_tasks = [functools.partial(_fetch_optional, entry) for entry in te_primary]
        te_aux_tasks = [functools.partial(_fetch_optional, entry) for entry in te_aux]
        ordered = [*dit_tasks, *te_pri_tasks, *large_base, *te_aux_tasks, *small_base]
        if ordered:
            workers = download_workers(len(ordered))
            if workers <= 1:
                ordered = [*dit_tasks, *te_tasks, *base_tasks]
            results = run_downloads(
                ordered,
                cancel = active_cancel,
                cancelled = lambda: RuntimeError("Cancelled"),
                workers = workers,
            )
            for item in results:
                if isinstance(item, tuple) and len(item) == 2:
                    staged_base_paths[item[0]] = item[1]
    else:
        for phase in (dit_tasks, te_tasks, base_tasks):
            if not phase:
                continue
            results = run_downloads(
                phase,
                cancel = active_cancel,
                cancelled = lambda: RuntimeError("Cancelled"),
                workers = 1,
            )
            for item in results:
                if isinstance(item, tuple) and len(item) == 2:
                    staged_base_paths[item[0]] = item[1]

    check()
    logger.info(
        "diffusion.minimax_h3_image.prestage: dit=%d te=%d base=%d files in %.1fs, %d worker(s), overlap=%s, te_kept_on_host=%s",
        len(dit_entries),
        len(te_primary) + len(te_aux),
        len(matched_base),
        time.perf_counter() - t_stage,
        workers,
        overlap,
        plan.te_kept_on_host,
    )
    if not staged_base_paths:
        return None
    roots: set[str] = set()
    for rfilename, local in staged_base_paths.items():
        try:
            roots.add(str(Path(local).parents[len(Path(rfilename).parts) - 1]))
        except (IndexError, ValueError, OSError):
            return None
    if len(roots) == 1 and "" not in roots:
        return Path(next(iter(roots)))
    return None


def _streamed_plan_after_card_oom(plan: Any, plan_args: dict, device: Any) -> Optional[Any]:
    """The stream tier on the memory free now, for the one retry of a hosted DiT that did not fit on the card.
    ``plan_args`` follows it. None when the DiT was not on the card, or its placement was forced."""
    from .diffusion_memory import CARD_OOM_REASON, card_oom_retry_enabled

    if (
        plan.placement not in (PLACE_RESIDENT, PLACE_DIT_RESIDENT)
        or plan_args.get("forced")
        or plan_args.get("vram_gb") is None
        or not card_oom_retry_enabled()
    ):
        return None
    gc.collect()
    _empty_cache()
    vram, host = device_budgets(device)
    plan_args.update(vram_gb = vram, host_gb = host, forced = PLACE_STREAM)
    new = plan_placement(te_gb = plan.te_gb, **plan_args)
    new.reasons = [CARD_OOM_REASON] + [
        r for r in new.reasons if not r.startswith("placement forced")
    ]
    logger.warning("diffusion.minimax_h3_image: %s", CARD_OOM_REASON)
    return new


def load_minimax_h3_image_pipeline(
    repo_id: str = H3_IMAGE_BASE_REPO,
    *,
    dtype: Any = None,
    device: Any = "cuda",
    transformer_quant: Optional[str] = None,
    text_encoder_quant: Optional[str] = "int8",
    text_encoder_repo: Optional[str] = None,
    hf_token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    local_files_only: bool = False,
    cancel_event: Optional[Any] = None,
    check_cancelled: Optional[Callable[[], None]] = None,
    text_encoder: Any = None,
    transformer: Any = None,
    plan_width: int = 2048,
    plan_height: int = 2048,
    loras: Sequence[tuple] = (),
    int8_policy: Any = None,
    attention_backend: Optional[str] = None,
    on_dit_source: Optional[Callable[[Optional[str]], None]] = None,
    on_te_source: Optional[Callable[[str], None]] = None,
    _staged_base_root: Optional[Path] = None,
    _pre_staged: bool = False,
) -> Any:
    """A ready ``MiniMaxH3ImagePipeline`` for ``repo_id`` (Hub id or local folder) placed for ``device``.

    ``int8_policy``: the load's ``diffusion_int8_attention.Int8Policy`` (or ``int8_attention`` request) for Studio's
    INT8 attention kernel; None reads the env switch. ``attention_backend``: the load's attention pick (see
    ``install_checkpoint_attention``).

    ``loras``: ``[(path, weight), ...]`` merged at load, so a different selection is a reload: into the hosted int8 file
    when it has every layer they train, else the released weights before quantization.

    ``transformer_quant``: None/"auto" (int8, then fp8, then bf16), "int8", "fp8", "bf16". ``text_encoder_quant``:
    "int8" (Studio's hosted ConvRot conditioner) or None (bf16). ``text_encoder`` / ``transformer`` hand in prebuilt
    components (tests, a hosted prequant DiT).

    ``on_dit_source(scheme)`` announces the DiT files before they are fetched (None = bf16 shards);
    ``on_te_source(source)`` announces an encoder that is "deferred" or falls back to "bf16". Both let the
    progress plan follow the files really read; their errors never fail the load."""
    import torch

    t0 = time.perf_counter()

    def _announce_dit(source: Optional[str]) -> None:
        if on_dit_source is None:
            return
        try:
            on_dit_source(source)
        except Exception as exc:  # noqa: BLE001 - progress bookkeeping only
            logger.debug("diffusion.minimax_h3_image: DiT source hook failed: %r", exc)

    # What release() may empty in place: never a component the caller handed in.
    owned = (
        {"vae"}
        | ({"transformer"} if transformer is None else set())
        | ({"text_encoder"} if text_encoder is None else set())
    )
    raw_check = check_cancelled or (lambda: None)

    def check() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Cancelled")
        raw_check()

    dtype = dtype or torch.bfloat16
    device = torch.device(device)
    if (
        not _pre_staged
        and _staged_base_root is None
        and _h3_image_prelock_stage_enabled()
        and not local_files_only
        and not os.path.isdir(str(repo_id))
        and (transformer is None or text_encoder is None)
    ):
        _staged_base_root = stage_minimax_h3_image_downloads(
            repo_id,
            dtype = dtype,
            device = device,
            transformer_quant = transformer_quant,
            text_encoder_quant = text_encoder_quant,
            text_encoder_repo = text_encoder_repo,
            hf_token = hf_token,
            cache_dir = cache_dir,
            local_files_only = local_files_only,
            cancel_event = cancel_event,
            check_cancelled = check,
            plan_width = plan_width,
            plan_height = plan_height,
            loras = loras,
            include_te = text_encoder is None,
            include_dit = transformer is None,
            on_dit_source = on_dit_source,
        )
    vram, host = device_budgets(device)
    patterns = list(H3_IMAGE_BASE_PATTERNS)
    hub = {
        "hf_token": hf_token,
        "cache_dir": cache_dir,
        "local_files_only": local_files_only,
        "cancel_event": cancel_event,
    }
    root = (
        Path(_staged_base_root)
        if _staged_base_root is not None
        else _hub_files(repo_id, patterns, **hub)
    )
    check()
    index = _read_json(root / "model_index.json") if (root / "model_index.json").is_file() else {}
    te_entry = index.get("text_encoder")
    te_repo = text_encoder_repo
    if (
        te_repo is None
        and isinstance(te_entry, list)
        and len(te_entry) > 2
        and isinstance(te_entry[2], dict)
    ):
        te_repo = te_entry[2].get("pretrained_model_name_or_path")
    te_repo = te_repo or H3_IMAGE_TEXT_ENCODER_REPO
    te_scheme = "int8" if (text_encoder_quant or "").strip().lower() == "int8" else None
    inflight = stream_inflight() if device.type == "cuda" else 1
    from huggingface_hub.constants import HF_HUB_OFFLINE

    hosted_reachable = (
        transformer is None
        and not os.path.isdir(str(repo_id))
        and hosted_dit_takes_loras([path for path, _weight in loras])
    )
    scheme, scheme_reason = resolve_dit_scheme(
        transformer_quant,
        device = device,
        vram_gb = vram,
        width = plan_width,
        height = plan_height,
        host_gb = host,
        te_gb = te_gb_for(te_scheme) if text_encoder is None else _module_gb(text_encoder),
        inflight = inflight,
        measured_bf16 = not (hosted_reachable and (local_files_only or HF_HUB_OFFLINE))
        or dense_dit_cached(root),
        hosted_int8 = hosted_reachable
        and _rdna_auto_may_apply(transformer_quant, device)
        and _hosted_int8_reachable(repo_id, hf_token, cache_dir, local_files_only),
    )
    hosted_reachable = hosted_reachable and (not loras or scheme == "int8")
    # The hosted INT8-ConvRot DiT as native W8A8 Linears on the RDNA Triton kernels (ROCm), else None.
    rdna_reason = _rdna_reason(device, dtype) if scheme == "int8" and hosted_reachable else None
    table = adaln_table_enabled()
    h2d, block_tops = link_measurements(device, scheme) if device.type == "cuda" else (None, None)
    plan_args = {
        "vram_gb": vram if device.type == "cuda" else None,
        "host_gb": host,
        "dit_gb": dit_gb_for(scheme, table),
        "width": plan_width,
        "height": plan_height,
        "forced": (os.environ.get(PLACEMENT_ENV) or "").strip().lower() or None,
        "inflight": inflight,
        "h2d_gib_s": h2d,
        "block_tops": block_tops,
        "park": park_setting(),
        "te_mapped": te_mapped_for(
            te_scheme,
            supplied = text_encoder is not None,
            local_encoder = os.path.isdir(str(repo_id))
            and (root / "text_encoder" / "config.json").is_file(),
        ),
    }
    plan = plan_placement(
        te_gb = te_gb_for(te_scheme) if text_encoder is None else _module_gb(text_encoder),
        **plan_args,
    )
    rdna_streamed = False
    if rdna_reason is not None and not _rdna_takes_plan(plan):
        rdna_reason = None
        rdna_streamed = True
    if rdna_reason is None and scheme_reason == _rdna_auto_reason_text():
        # Auto took int8 for the native route only (fp16, a failed probe or a streamed placement drop it)
        te_gb_now = te_gb_for(te_scheme) if text_encoder is None else _module_gb(text_encoder)
        scheme, scheme_reason = _rdna_auto_fallback(
            vram, plan_width, plan_height, host, te_gb_now, inflight
        )
        plan_args["dit_gb"] = dit_gb_for(scheme, table)
        plan_args["h2d_gib_s"], plan_args["block_tops"] = link_measurements(device, scheme)
        plan = plan_placement(te_gb = te_gb_now, **plan_args)
    if text_encoder is None and rdna_reason is None:
        from .diffusion_minimax_h3_image_cards import plan_with_encoder_card
        plan = plan_with_encoder_card(plan, te_gb_for(te_scheme), plan_args, device)

    def _make_room(gb: float) -> None:
        make_room_for_load(gb * 1e9 / 2**20, device, (repo_id, te_repo), logger, check = check)

    _make_room(plan.dit_gb + plan.te_gb + plan.vae_gb)
    logger.info(
        "diffusion.minimax_h3_image: dit=%s (%s) te=%s placement=%s reasons=%s",
        scheme or "bf16",
        scheme_reason,
        te_scheme or "bf16",
        plan.placement,
        "; ".join(plan.reasons),
    )

    def _announce_te(source: str) -> None:
        if on_te_source is None:
            return
        try:
            on_te_source(source)
        except Exception as exc:  # noqa: BLE001 - progress bookkeeping only
            logger.debug("diffusion.minimax_h3_image: encoder source hook failed: %r", exc)

    if text_encoder is None and not plan.te_kept_on_host:
        _announce_te("deferred")
    stats: dict = {"layout": "supplied", "quantized_linears": 0, "bytes_read": 0}
    lora_deltas = read_lora_deltas(list(loras)) if loras else None
    if loras and transformer is not None:
        raise ValueError(
            "MiniMax-H3-Image merges LoRAs while it loads the DiT; a supplied transformer cannot take them"
        )
    if hosted_reachable and scheme in QUANT_SCHEMES:
        _announce_dit(scheme)
        if rdna_reason is not None:
            from .diffusion_minimax_h3_image_rdna import load_h3_image_rdna_transformer
            transformer = load_h3_image_rdna_transformer(
                repo_id,
                device = device,
                hf_token = hf_token,
                cache_dir = cache_dir,
                local_files_only = local_files_only,
                keep_on_device = plan.placement in (PLACE_RESIDENT, PLACE_DIT_RESIDENT),
                cancel_event = cancel_event,
                lora_deltas = lora_deltas,
                logger = logger,
            )
            if transformer is not None:
                merged = int(getattr(transformer, "_unsloth_lora_merged_layers", 0))
                if merged:
                    logger.info(
                        "diffusion.minimax_h3_image: %d LoRA(s) merged into %d int8 Linears of the hosted DiT",
                        len(loras),
                        merged,
                    )
                follow_compute_dtype(transformer, dtype)
                if rdna_reason not in scheme_reason:
                    scheme_reason = f"{scheme_reason}; {rdna_reason}"
                stats = {
                    "layout": "hosted_native_w8a8_rdna",
                    "quantized_linears": 0,
                    "bytes_read": 0,
                    "lora_merged_layers": merged,
                }
            elif scheme_reason == _rdna_auto_reason_text():
                # Auto's int8 was for the native read only: keep the fit pick, not the torchao build (24.5 s/step).
                te_gb_now = (
                    te_gb_for(te_scheme) if text_encoder is None else _module_gb(text_encoder)
                )
                scheme, scheme_reason = _rdna_auto_fallback(
                    vram, plan_width, plan_height, host, te_gb_now, inflight
                )
                plan_args["dit_gb"] = dit_gb_for(scheme, table)
                plan_args["h2d_gib_s"], plan_args["block_tops"] = link_measurements(device, scheme)
                plan = plan_placement(te_gb = te_gb_now, **plan_args)
                logger.warning(
                    "diffusion.minimax_h3_image: hosted int8 DiT unreadable for the RDNA kernels, Auto takes %s (%s)",
                    scheme or "bf16",
                    scheme_reason,
                )
        from .diffusion_precision import torchao_quantize_importable

        # No torchao means the hosted file is unreadable: skip its 33 GB fetch and refuse.
        if transformer is None and scheme in QUANT_SCHEMES and torchao_quantize_importable():
            from .diffusion_prequant import take_card_oom

            def _hosted_dit() -> Optional[Any]:
                return load_hosted_prequant_transformer(
                    scheme,
                    base = repo_id,
                    device = device,
                    dtype = dtype,
                    hf_token = hf_token,
                    cache_dir = cache_dir,
                    local_files_only = local_files_only,
                    keep_on_device = plan.placement in (PLACE_RESIDENT, PLACE_DIT_RESIDENT),
                    cancel_event = cancel_event,
                    dense_cached = _staged_base_root is not None and dense_dit_cached(root),
                )

            take_card_oom()
            transformer = _hosted_dit()
            if transformer is None and take_card_oom():
                check()
                streamed = _streamed_plan_after_card_oom(plan, plan_args, device)
                if streamed is not None:
                    plan = streamed
                    transformer = _hosted_dit()
        if transformer is not None and stats.get("layout") != "hosted_native_w8a8_rdna":
            merged = 0
            if lora_deltas:
                from .diffusion_lora_quant_merge import merge_deltas_
                merged = merge_deltas_(
                    transformer,
                    native_lora_deltas(
                        lora_deltas,
                        int(transformer.config.num_attention_heads),
                        int(transformer.config.attention_head_dim),
                    ),
                    device,
                )
                logger.info(
                    "diffusion.minimax_h3_image: %d LoRA(s) merged into %d int8 Linears of the hosted DiT",
                    len(loras),
                    merged,
                )
            for block in transformer.transformer_blocks:
                wrap_row_multiple(block, QUANT_LINEAR_SUFFIXES)
            densified = densify_conditioning_path(transformer, dtype)
            follow_compute_dtype(transformer, dtype)
            logger.info(
                "diffusion.minimax_h3_image: hosted DiT, text-conditioning path kept dense (%d Linears)",
                densified,
            )
            stats = {
                "layout": "hosted_prequant",
                "quantized_linears": 0,
                "bytes_read": 0,
                "dense_conditioning_linears": densified,
                "lora_merged_layers": merged,
            }
    if transformer is None and scheme in QUANT_SCHEMES:
        from .diffusion_precision import torchao_quantize_importable
        if not torchao_quantize_importable():
            # Windows ROCm: only the RDNA route above reads int8 without torchao
            if rdna_streamed:
                raise RuntimeError(
                    f"MiniMax-H3-Image: the RDNA int8 kernels need a resident DiT, and this load streams it "
                    f"(placement {plan.placement}); this install has no torchao to quantize the release with. "
                    "Load it as bf16 instead."
                )
            if loras and not hosted_reachable:
                raise RuntimeError(
                    "MiniMax-H3-Image: this LoRA trains layers that the int8 model file does not hold as int8, and "
                    "this install has no torchao to quantize the release with. Load it as bf16 instead."
                )
            raise RuntimeError(
                "MiniMax-H3-Image: the hosted int8 DiT could not be read for the RDNA int8 kernels, and this "
                "install has no torchao to quantize the release with. Load it as bf16 instead."
            )
    if transformer is None:
        _announce_dit(None)
        dit_root = (
            root
            if _staged_base_root is not None and dense_dit_cached(root)
            else _hub_files(repo_id, H3_IMAGE_DENSE_DIT_PATTERNS, **hub)
        )
        transformer, stats = load_h3_image_transformer(
            dit_root,
            dtype = dtype,
            scheme = scheme,
            device = device,
            keep_on_device = plan.placement in (PLACE_RESIDENT, PLACE_DIT_RESIDENT),
            table = table,
            check_cancelled = check,
            lora_deltas = lora_deltas,
        )
    check()
    if dtype is torch.float16:
        conditioning_computes_in_float32(transformer)
        int8_blocks_rescale_in_float32(transformer)
        stream_runs_rescaled(transformer)
    install_h3_image_forward(transformer)
    install_pdd_head_bank(transformer)
    vae = load_h3_image_vae(root)
    check()
    early_streamer = None
    if plan.placement == PLACE_STREAM:
        # Place the streamed tier before any encoder is materialised: the host-memory plan counts only the DiT
        # blocks left on the host, not the whole DiT + VAE the loaders park there.
        early_streamer = _place_streamed_dit(transformer, vae, device, plan)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(root / "tokenizer"))
    processor = None
    if (root / "processor").is_dir():
        try:
            from transformers import AutoProcessor
            processor = AutoProcessor.from_pretrained(str(root / "processor"))
        except Exception as exc:  # noqa: BLE001 - t2i still works; editing reports the missing processor
            logger.warning(
                "diffusion.minimax_h3_image: processor unavailable, editing disabled (%s)", exc
            )
    te_kwargs = {
        "dtype": dtype,
        "text_encoder_repo": te_repo,
        "hf_token": hf_token,
        "cache_dir": cache_dir,
        "local_files_only": local_files_only,
    }
    engaged_te = te_scheme if text_encoder is None else "supplied"

    def _encoder_fits(te_gb: float, what: str) -> None:
        again = replan_for_encoder(plan, te_gb, plan_args)
        cpu_short = (
            plan.vram_gb is None
            and plan.host_gb is not None
            and plan.host_gb < plan.dit_gb + te_gb + 1.0
        )
        if cpu_short or not again.te_kept_on_host:
            raise RuntimeError(
                f"MiniMax-H3-Image: {what} ({te_gb:.1f} GB) does not fit this machine's "
                f"{plan.host_gb:.1f} GB of free system memory beside the model."
            )

    local_te = root / "text_encoder"
    # Local folders only: a Hub snapshot may hold the unplanned bundled bf16 copy.
    if (
        text_encoder is None
        and os.path.isdir(str(repo_id))
        and (local_te / "config.json").is_file()
    ):
        local_gb = sum(f.stat().st_size for f in local_te.glob("*.safetensors")) / 1e9
        if local_gb > plan.te_gb + 1.0:
            _encoder_fits(local_gb, "the text encoder in this model folder")
        from .video_minimax_h3_te import h3_read_layers_text_encoder_class

        text_encoder = (
            h3_read_layers_text_encoder_class()
            .from_pretrained(str(root / "text_encoder"), torch_dtype = dtype, low_cpu_mem_usage = True)
            .eval()
        )
        engaged_te = None
    if text_encoder is None and plan.te_kept_on_host:

        def _bf16_fits() -> None:
            _encoder_fits(
                H3_IMAGE_TE_BF16_READ_GB,
                "Studio's hosted int8 text encoder could not be loaded (check the network or the Hugging Face "
                "cache), and the bf16 encoder it would fall back to",
            )
            _announce_te("bf16")

        text_encoder, engaged_te = load_h3_image_text_encoder(
            te_scheme,
            fallback_check = _bf16_fits,
            cancel_event = cancel_event,
            **te_kwargs,
        )
    check()
    if text_encoder is not None:
        plan = replan_for_encoder(plan, _module_gb(text_encoder), plan_args)
        if stats.get("layout") == "hosted_native_w8a8_rdna" and not _rdna_takes_plan(plan):
            free_module_storage(text_encoder)
            raise RuntimeError(
                "MiniMax-H3-Image: Studio's hosted int8 text encoder could not be loaded, and with the bf16 "
                "encoder in its place the int8 DiT no longer fits on the card. Check the network or the Hugging "
                "Face cache and load the model again, or load the DiT as bf16."
            )
    pipe = MiniMaxH3ImagePipeline(
        transformer = transformer,
        vae = vae,
        text_encoder = text_encoder,
        tokenizer = tokenizer,
        scheduler = MiniMaxH3ImageScheduler(sample_sigmas = list(H3_IMAGE_SIGMAS)),
        processor = processor,
    )
    pipe._unsloth_h3_plan = plan
    pipe._unsloth_h3_device = str(device)
    pipe._unsloth_h3_owned = frozenset(owned)
    if text_encoder is None:

        def _refuse_bf16() -> None:
            raise RuntimeError(
                "MiniMax-H3-Image: Studio's hosted int8 text encoder could not be loaded, and the "
                f"{H3_IMAGE_TE_BF16_READ_GB:.1f} GB bf16 "
                "encoder it would fall back to does not fit this machine's memory plan (it loads the encoder "
                "for each prompt because host memory is short). Check the network or the Hugging Face cache "
                "and load the model again."
            )

        def _te_loader() -> Any:
            encoder, engaged = load_h3_image_text_encoder(
                te_scheme, fallback_check = _refuse_bf16, **te_kwargs
            )
            if te_scheme is not None and engaged != te_scheme:
                # Placed under this plan, the bf16 fallback would overrun the budget the plan made for the int8 one.
                free_module_storage(encoder)
                raise RuntimeError(
                    "MiniMax-H3-Image: Studio's hosted int8 text encoder could not be loaded, and the "
                    f"{H3_IMAGE_TE_BF16_READ_GB:.1f} GB bf16 "
                    "encoder it would fall back to does not fit this machine's memory plan (it loads the encoder "
                    "for each prompt because host memory is short). Check the network or the Hugging Face cache "
                    "and load the model again."
                )
            if plan.te_mapped:
                _log_te_mapped_share(encoder)
            home = pipe._encoder_card() or device
            try:
                return _place_text_encoder(pipe, encoder, plan, home, per_prompt = True)
            except BaseException:
                # Stop or an OOM part way: nothing of the encoder may stay on the card
                pipe.text_encoder = encoder
                pipe._drop_text_encoder()
                raise

        pipe._unsloth_h3_te_loader = _te_loader
    else:
        _place_text_encoder(
            pipe,
            text_encoder,
            plan,
            device,
            pinned_already = [early_streamer],
            dit_pin_bytes = dit_restream_pin_bytes(transformer, plan, early_streamer),
        )
    _share_h3_image_mapped_weights([vae, transformer], logger, label = "diffusion.h3_image")
    if plan.placement == PLACE_RESIDENT:
        # Ryzen AI Max, Windows: reading the files used up the free pages. A decoder and a picture's own memory out of
        # the file cache cost 10 to 52% per picture (2048 px, gfx1151).
        _make_room(plan.vae_gb + activation_gb(plan_width, plan_height))
    if plan.placement != PLACE_SEQUENTIAL:
        with mapped_upload([vae], device, logger = logger, shared_radeon = True):
            vae.to(device)
    if plan.placement in (PLACE_RESIDENT, PLACE_DIT_RESIDENT):
        transformer.to(device)
    elif plan.placement == PLACE_SEQUENTIAL:
        transformer.to("cpu")
    elif plan.placement == PLACE_STREAM:
        resident = int(plan.dit_resident_blocks or 0)
        if early_streamer is None or early_streamer._unsloth_resident != resident:
            if early_streamer is not None:
                early_streamer.remove()
            early_streamer = _place_streamed_dit(
                transformer, vae, device, plan, pinned_already = pipe._unsloth_h3_streamers
            )
        pipe._unsloth_h3_streamers.append(early_streamer)
        early_streamer = None
    if early_streamer is not None:
        early_streamer.remove()
    from .diffusion_minimax_h3_image_speed import install_h3_image_speed

    speed_levers = install_h3_image_speed(
        pipe,
        plan,
        device,
        logger,
        int8_policy = int8_policy,
        **({"attention_backend": attention_backend} if attention_backend else {}),
    )
    speed_levers = tuple(speed_levers) + install_h3_image_vae_canvas(vae, device, logger)
    int8_attention = install_checkpoint_attention(
        pipe,
        device,
        scheme = scheme,
        logger = logger,
        int8_policy = int8_policy,
        **({"attention_backend": attention_backend} if attention_backend else {}),
    )
    if int8_attention:
        speed_levers = tuple(speed_levers) + (f"checkpoint_attention={int8_attention}",)
    parked_gb = park_session_pieces(pipe, device, plan)
    if parked_gb:
        logger.info(
            "diffusion.minimax_h3_image: parked layout: token refiner and VAE (%.2f GB) wait in system memory "
            "and come in for their phase; the encoder's embedding looks up on the host",
            parked_gb,
        )
    if device.type == "cuda" and (
        os.environ.get(TRIM_AFTER_LOAD_ENV) or "1"
    ).strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    ):
        # Load staging and probes leave several GB of freed blocks reserved: release them before rendering.
        gc.collect()
        _empty_cache()
    report = H3ImageLoadReport(
        scheme = scheme,
        scheme_reason = scheme_reason,
        te_scheme = engaged_te,
        plan = plan,
        classes = classes_source(),
        layout = stats.get("layout", "native"),
        table = table
        and stats.get("layout") not in ("supplied", "hosted_prequant", "hosted_native_w8a8_rdna"),
        load_s = time.perf_counter() - t0,
        quantized_linears = int(stats.get("quantized_linears", 0)),
        bytes_read = int(stats.get("bytes_read", 0)),
        speed_levers = speed_levers,
    )
    pipe._unsloth_h3_report = report
    if plan.placement == PLACE_STREAM and device.type == "cuda" and scheme in QUANT_SCHEMES:
        from . import diffusion_minimax_h3_image_cards as h3_cards

        card, why = h3_cards.split_card(plan)
        pipe._unsloth_h3_split_card = card
        pipe._unsloth_h3_link = (plan_args["h2d_gib_s"], plan_args["block_tops"])
        logger.info(
            "diffusion.minimax_h3_image: h3_split %s (%s)",
            "off" if card is None else f"with cuda:{card}",
            why,
        )
        h3_cards.record(pipe, plan)
    pipe._unsloth_h3_lora_layers = int(stats.get("lora_merged_layers", 0))
    try:
        transformer._unsloth_runtime_quant = scheme
    except Exception:  # noqa: BLE001 - marker only
        pass
    logger.info("diffusion.minimax_h3_image: loaded %s", report.as_dict())
    return pipe


_ORIG_LOAD_MINIMAX_H3_IMAGE_PIPELINE = load_minimax_h3_image_pipeline


def install_h3_image_vae_canvas(
    vae: Any,
    device: Any,
    log: Any = None,
) -> tuple:
    """Composited-canvas tiled decode (seam-correct corners) plus, under the speed levers on CUDA, tile batching,
    the tile-graph race, the probed fp16 decoder (``diffusion_vae_canvas``) and the fused ViT decoder block stack
    (``video_minimax_h3_vae``). Never raises."""
    levers: tuple = ()
    try:
        from .diffusion_minimax_h3_image_speed import speed_enabled
        from .diffusion_vae_canvas import install
        levers = install(vae, device, speed = speed_enabled(), half = True, logger = log or logger)
    except Exception as exc:  # noqa: BLE001 - the stock tiled decode stays
        (log or logger).warning("diffusion.minimax_h3_image: VAE canvas skipped: %s", exc)
    try:
        from .diffusion_minimax_h3_image_speed import speed_enabled
        from .video_minimax_h3_vae import install_h3_image_fast_decoder
        levers = tuple(levers) + install_h3_image_fast_decoder(
            vae, device, speed = speed_enabled(), logger = log or logger
        )
    except Exception as exc:  # noqa: BLE001 - the stock decoder stays
        (log or logger).warning("diffusion.minimax_h3_image: fused VAE decoder skipped: %s", exc)
    return tuple(levers)


def _module_gb(module: Any) -> float:
    total = 0
    for t in list(module.parameters()) + list(module.buffers()):
        total += t.numel() * t.element_size()
    return total / 1e9
