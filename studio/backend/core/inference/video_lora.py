# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Load-time LoRA bake for the video backend, before any quantisation, compile or offload."""

from __future__ import annotations

import contextvars
import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Optional

from loggers import get_logger
from utils.account_context import current_account_id

from .diffusion_load_stop import raise_if_load_stopped

logger = get_logger(__name__)

# Shared with core/inference/diffusion.py.
LORAS_ATTR = "_unsloth_loras"
LORAS_BAKED_ATTR = "_unsloth_loras_baked"
BAKED_SPECS_ATTR = "_unsloth_baked_lora_specs"
ACCOUNTS_ATTR = "_unsloth_lora_accounts"

_PREFIXES = ("transformer.", "base_model.model.", "diffusion_model.", "model.diffusion_model.")
_A_SUFFIXES = (".lora_A.weight", ".lora_A.default.weight", ".lora_down.weight")
_B_SUFFIXES = (".lora_B.weight", ".lora_B.default.weight", ".lora_up.weight")
_DENOISER_COMPONENTS = frozenset({"transformer", "transformer_2", "transformer_ref"})
# Wan's original module names (the lightx2v / kohya adapters) -> diffusers WanTransformer3DModel's.
_WAN_NATIVE_MODULE = re.compile(
    r"^(blocks\.\d+\.)(self_attn|cross_attn|ffn)\.(q|k|v|o|k_img|v_img|0|2)$"
)
# musubi-tuner writes lora_unet_blocks_N_self_attn_q; VideoX-Fun writes lora_unet__blocks_N_...
_WAN_MUSUBI_MODULE = re.compile(
    r"^lora_unet__?blocks_(\d+)_(self_attn|cross_attn|ffn)_(q|k|v|o|k_img|v_img|0|2)$"
)
_WAN_NATIVE_LEAF = {
    ("self_attn", "q"): "attn1.to_q",
    ("self_attn", "k"): "attn1.to_k",
    ("self_attn", "v"): "attn1.to_v",
    ("self_attn", "o"): "attn1.to_out.0",
    ("cross_attn", "q"): "attn2.to_q",
    ("cross_attn", "k"): "attn2.to_k",
    ("cross_attn", "v"): "attn2.to_v",
    ("cross_attn", "o"): "attn2.to_out.0",
    ("cross_attn", "k_img"): "attn2.add_k_proj",
    ("cross_attn", "v_img"): "attn2.add_v_proj",
    ("ffn", "0"): "ffn.net.0.proj",
    ("ffn", "2"): "ffn.net.2",
}
_WAN_NONBLOCK_RENAMES = {
    "time_embedding.0": "condition_embedder.time_embedder.linear_1",
    "time_embedding.2": "condition_embedder.time_embedder.linear_2",
    "text_embedding.0": "condition_embedder.text_embedder.linear_1",
    "text_embedding.2": "condition_embedder.text_embedder.linear_2",
    "time_projection.1": "condition_embedder.time_proj",
    "head.head": "proj_out",
    "img_emb.proj.1": "condition_embedder.image_embedder.ff.net.0.proj",
    "img_emb.proj.3": "condition_embedder.image_embedder.ff.net.2",
}
_WAN_NONBLOCK_RENAMES |= {
    prefix + old.replace(".", "_"): new
    for old, new in _WAN_NONBLOCK_RENAMES.items()
    for prefix in ("lora_unet_", "lora_unet__")
}


# MiniMax-H3 community LoRAs name the original modules: fused attn.qkv_proj, gated mlp.fc1.
_H3_FAMILY = "minimax-h3"
_H3_COMMUNITY_MODULE = re.compile(
    r"^(?:blocks\.\d+\.(?:attn\.(?:qkv_proj|out_proj)|mlp\.(?:fc1|fc2)|adaln_proj\.linear)"
    r"|token_refiner\.blocks\.\d+\.(?:attn\.(?:qkv_proj|out_proj)|mlp\.(?:fc1|fc2))"
    r"|final_layer\.adaln_proj\.linear)$"
)


_H3_COMMUNITY_RENAMES = (
    (".attn.out_proj", ".attn.to_out.0"),
    (".mlp.fc2", ".ff.net.2"),
)


# musubi-tuner's kohya names; H3's own names hold underscores too, so each layout is matched whole.
_H3_KOHYA_MODULES = tuple(
    (re.compile(pattern), dotted)
    for pattern, dotted in (
        (r"blocks_(\d+)_attn_(qkv|out)_proj", r"blocks.\1.attn.\2_proj"),
        (r"blocks_(\d+)_mlp_fc([12])", r"blocks.\1.mlp.fc\2"),
        (r"blocks_(\d+)_adaln_proj_linear", r"blocks.\1.adaln_proj.linear"),
        (
            r"token_refiner_blocks_(\d+)_attn_(qkv|out)_proj",
            r"token_refiner.blocks.\1.attn.\2_proj",
        ),
        (r"token_refiner_blocks_(\d+)_mlp_fc([12])", r"token_refiner.blocks.\1.mlp.fc\2"),
        (r"(video|audio)_patch_proj", r"\1_patch_proj"),
        (r"condition_proj", r"condition_proj"),
        (r"time_embedder_proj_(in|out)", r"time_embedder.proj_\1"),
        (r"final_layer_adaln_proj_linear", r"final_layer.adaln_proj.linear"),
        (r"final_layer_(video|audio)_out", r"final_layer.\1_out"),
    )
)


def h3_kohya_module(module: str) -> Optional[str]:
    if not module.startswith("lora_unet_"):
        return None
    flat = module[len("lora_unet_") :]
    for pattern, dotted in _H3_KOHYA_MODULES:
        if pattern.fullmatch(flat):
            return pattern.sub(dotted, flat)
    return None


# Fused qkv: raw H3 DiT is [heads, 3, head_dim] (DiffSynth), the single-file repack [3, heads, head_dim].
_H3_HEAD_DIM = 128


# Original ltx-core names, per diffusers' LTX-2 LoRA converter and convert_ltx2_to_diffusers.py.
LTX2_LORA_KEYS_ENV = "UNSLOTH_VIDEO_LTX2_LORA_KEYS"
_LTX2_FAMILIES = frozenset({"ltx-2", "ltx-2.5"})
_LTX2_DIT_RENAMES = {
    "patchify_proj": "proj_in",
    "audio_patchify_proj": "audio_proj_in",
    "adaln_single": "time_embed",
    "audio_adaln_single": "audio_time_embed",
    "prompt_adaln_single": "prompt_adaln",
    "audio_prompt_adaln_single": "audio_prompt_adaln",
    "av_ca_video_scale_shift_adaln_single": "av_cross_attn_video_scale_shift",
    "av_ca_a2v_gate_adaln_single": "av_cross_attn_video_a2v_gate",
    "av_ca_audio_scale_shift_adaln_single": "av_cross_attn_audio_scale_shift",
    "av_ca_v2a_gate_adaln_single": "av_cross_attn_audio_v2a_gate",
}
_LTX2_CONNECTOR_RENAMES = {
    "text_embedding_projection.aggregate_embed": "text_proj_in",
    "text_embedding_projection.video_aggregate_embed": "video_text_proj_in",
    "text_embedding_projection.audio_aggregate_embed": "audio_text_proj_in",
    "video_embeddings_connector.transformer_1d_blocks": "video_connector.transformer_blocks",
    "audio_embeddings_connector.transformer_1d_blocks": "audio_connector.transformer_blocks",
}
# Modules bound for ``pipe.connectors`` carry this prefix; the rest adapt the denoiser.
LTX2_CONNECTORS = "connectors."


_LTX2_ATTN = r"attn[12]|audio_attn[12]|audio_to_video_attn|video_to_audio_attn"
_LTX2_ADALN = (
    r"(?:audio_)?(?:prompt_)?adaln_single|av_ca_(?:video_scale_shift|audio_scale_shift|a2v_gate|v2a_gate)_adaln_single"
    r"|(?:audio_)?time_embed|(?:audio_)?prompt_adaln"
    r"|av_cross_attn_(?:video_scale_shift|audio_scale_shift|video_a2v_gate|audio_v2a_gate)"
)
_LTX2_CONNECTOR_BLOCKS = r"(video|audio)_embeddings_connector_transformer_1d_blocks_(\d+)"
_LTX2_KOHYA_MODULES = tuple(
    (re.compile(pattern), dotted)
    for pattern, dotted in (
        (
            rf"transformer_blocks_(\d+)_({_LTX2_ATTN})_(to_q|to_k|to_v|to_gate_logits)",
            r"transformer_blocks.\1.\2.\3",
        ),
        (
            rf"transformer_blocks_(\d+)_({_LTX2_ATTN})_to_out_0",
            r"transformer_blocks.\1.\2.to_out.0",
        ),
        (
            r"transformer_blocks_(\d+)_(ff|audio_ff)_net_0_proj",
            r"transformer_blocks.\1.\2.net.0.proj",
        ),
        (r"transformer_blocks_(\d+)_(ff|audio_ff)_net_2", r"transformer_blocks.\1.\2.net.2"),
        (
            rf"{_LTX2_CONNECTOR_BLOCKS}_attn1_(to_q|to_k|to_v|to_gate_logits)",
            r"\1_embeddings_connector.transformer_1d_blocks.\2.attn1.\3",
        ),
        (
            rf"{_LTX2_CONNECTOR_BLOCKS}_attn1_to_out_0",
            r"\1_embeddings_connector.transformer_1d_blocks.\2.attn1.to_out.0",
        ),
        (
            rf"{_LTX2_CONNECTOR_BLOCKS}_ff_net_0_proj",
            r"\1_embeddings_connector.transformer_1d_blocks.\2.ff.net.0.proj",
        ),
        (
            rf"{_LTX2_CONNECTOR_BLOCKS}_ff_net_2",
            r"\1_embeddings_connector.transformer_1d_blocks.\2.ff.net.2",
        ),
        (
            r"text_embedding_projection_((?:video_|audio_)?aggregate_embed)",
            r"text_embedding_projection.\1",
        ),
        (rf"({_LTX2_ADALN})_linear", r"\1.linear"),
        (
            rf"({_LTX2_ADALN})_emb_timestep_embedder_linear_([12])",
            r"\1.emb.timestep_embedder.linear_\2",
        ),
        (r"((?:audio_)?caption_projection)_linear_([12])", r"\1.linear_\2"),
        (
            r"(audio_patchify_proj|patchify_proj|audio_proj_in|proj_in|audio_proj_out|proj_out)",
            r"\1",
        ),
    )
)


def ltx2_kohya_module(module: str) -> Optional[str]:
    if not module.startswith("lora_unet_"):
        return None
    flat = module[len("lora_unet_") :]
    for pattern, dotted in _LTX2_KOHYA_MODULES:
        if pattern.fullmatch(flat):
            return pattern.sub(dotted, flat)
    return None


def ltx2_lora_keys_enabled(family: Optional[str]) -> bool:
    import os
    return family in _LTX2_FAMILIES and (
        os.environ.get(LTX2_LORA_KEYS_ENV) or ""
    ).strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def ltx2_module_name(module: str) -> str:
    module = ltx2_kohya_module(module) or module
    if module.startswith(LTX2_CONNECTORS):
        return module
    for old, new in _LTX2_CONNECTOR_RENAMES.items():
        if module == old or module.startswith(old + "."):
            return LTX2_CONNECTORS + new + module[len(old) :]
    head, dot, rest = module.partition(".")
    return _LTX2_DIT_RENAMES.get(head, head) + dot + rest


def checked_lora_alpha(alpha: float, file: str, module: str) -> float:
    """Merged into the dense weights, a NaN, inf or non-positive alpha would corrupt them silently."""
    if not (math.isfinite(alpha) and alpha > 0):
        raise ValueError(
            f"{file}: {module} has LoRA alpha {alpha}; a LoRA alpha must be a positive number "
            "(the adapter is scaled by alpha / rank)"
        )
    return alpha


def h3_community_key_map(
    module: str,
    rows: int,
    per_head_qkv: bool = False,
) -> list:
    """qkv splits into to_q / to_k / to_v; gated fc1 [gate; value] becomes ff.net.0.proj [value; gate]."""
    if module == "final_layer.adaln_proj.linear":
        return [("norm_out.linear", None)]
    if module.startswith("token_refiner.blocks."):
        name = "token_refiner.refiner_blocks." + module[len("token_refiner.blocks.") :]
    else:
        name = "transformer_blocks." + module[len("blocks.") :]
    for old, new in _H3_COMMUNITY_RENAMES:
        if name.endswith(old):
            name = name[: -len(old)] + new
    if name.endswith(".attn.qkv_proj"):
        if rows % 3:
            raise ValueError(f"{module}: fused qkv with {rows} rows is not three equal projections")
        third = rows // 3
        stem = name[: -len("qkv_proj")]
        if per_head_qkv:
            width = _H3_HEAD_DIM
            if third % width:
                raise ValueError(
                    f"{module}: per-head fused qkv with {rows} rows is not heads * 3 * {width}"
                )
            return [
                (
                    f"{stem}{part}",
                    [(head * 3 * width + i * width, width) for head in range(third // width)],
                )
                for i, part in enumerate(("to_q", "to_k", "to_v"))
            ]
        return [
            (f"{stem}{part}", [(i * third, third)])
            for i, part in enumerate(("to_q", "to_k", "to_v"))
        ]
    if name.endswith(".mlp.fc1"):
        if rows % 2:
            raise ValueError(f"{module}: gated fc1 with an odd row count {rows}")
        half = rows // 2
        return [(name[: -len(".mlp.fc1")] + ".ff.net.0.proj", [(half, half), (0, half)])]
    return [(name, None)]


def _h3_community_targets(
    module: str,
    b: Any,
    per_head_qkv: bool = False,
) -> Optional[list]:
    """``[(diffusers module, B)]`` for a community-layout H3 module, else None; every split shares A."""
    if not _H3_COMMUNITY_MODULE.match(module):
        return None
    import torch

    return [
        (key, b if rows is None else torch.cat([b[s : s + n] for (s, n) in rows], dim = 0))
        for key, rows in h3_community_key_map(module, int(b.shape[0]), per_head_qkv)
    ]


def _diffusers_module_name(module: str) -> str:
    nonblock = _WAN_NONBLOCK_RENAMES.get(module)
    if nonblock is not None:
        return nonblock
    hit = _WAN_NATIVE_MODULE.match(module)
    if hit is None:
        musubi = _WAN_MUSUBI_MODULE.match(module)
        if musubi is not None:
            block, group, proj = musubi.groups()
            leaf = _WAN_NATIVE_LEAF.get((group, proj))
            return f"blocks.{block}.{leaf}" if leaf else module
    leaf = _WAN_NATIVE_LEAF.get((hit.group(2), hit.group(3))) if hit else None
    return hit.group(1) + leaf if leaf else module


def normalize_specs(loras: Any) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for entry in loras or ():
        if isinstance(entry, dict):
            lora_id, weight = entry.get("id"), entry.get("weight", 1.0)
        elif hasattr(entry, "id"):
            lora_id, weight = getattr(entry, "id"), getattr(entry, "weight", 1.0)
        else:
            try:
                lora_id, weight = entry
            except (TypeError, ValueError):
                continue
        try:
            weight = float(1.0 if weight is None else weight)
        except (TypeError, ValueError):
            continue
        if lora_id:
            out.append((str(lora_id), weight))
    return out


def active_specs(loras: Any) -> list[tuple[str, float]]:
    return [(i, w) for (i, w) in normalize_specs(loras) if w != 0]


def has_active(loras: Any) -> bool:
    return bool(active_specs(loras))


def is_denoiser_component(name: str) -> bool:
    return name in _DENOISER_COMPONENTS


def _precision_unset(value: Optional[str]) -> bool:
    return value is None or str(value).strip().lower() in ("", "auto")


def _precision_dense(value: Optional[str]) -> bool:
    return value is not None and str(value).strip().lower() in ("none", "off")


def load_refusal(
    fam: Any,
    kind: Optional[str],
    transformer_quant: Optional[str],
    loras: Any = None,
) -> Optional[str]:
    """Network-free; a two-expert model with LoRAs needs a catalog high/low pair."""
    if fam is None:
        return None
    label = getattr(fam, "label", None) or getattr(fam, "name", None) or "this model"
    from . import video_gguf_lora, video_sd_cpp

    if kind != "pipeline" and video_sd_cpp.torch_absent():
        return video_sd_cpp.torch_required_for(f"A LoRA on {label}")
    if kind != "pipeline" and not video_gguf_lora.supported(fam, kind):
        what = "GGUF" if kind == "gguf" else "single-file"
        return (
            f"LoRAs are baked into the bfloat16 denoiser of a full diffusers pipeline, and a {what} {label} "
            "checkpoint has none. Load the base repo (no checkpoint file) with the LoRA selected."
        )
    if getattr(fam, "is_moe", False):
        single = next((i for (i, _w) in active_specs(loras) if not _is_pair(i)), None)
        if single is not None:
            return _pair_mismatch(single, True)
    precision = str(transformer_quant or "").strip().lower()
    if (
        getattr(fam, "modular_workflow", None)
        and side_branch_enabled(fam)
        and not (_precision_unset(transformer_quant) or _precision_dense(transformer_quant))
        and precision != "int8"
    ):
        # The side branch cannot adapt the stored-fp8 native layers used on cards without an fp8 GEMM.
        return (
            f"{label} LoRAs run beside the released bfloat16 or the hosted int8 denoiser, not the hosted "
            f"'{transformer_quant}' one. Load with transformer_quant unset, 'int8' or 'none' to use the LoRA."
        )
    if (
        getattr(fam, "modular_workflow", None)
        and not side_branch_enabled(fam)
        and not (_precision_unset(transformer_quant) or _precision_dense(transformer_quant))
    ):
        return (
            f"{label} LoRAs merge into the released bfloat16 denoiser, so they cannot ride on the hosted "
            f"'{transformer_quant}' denoiser. Leave transformer_quant unset (or 'none') to load with the LoRA."
        )
    return None


def dense_transformer_quant(
    fam: Any, transformer_quant: Optional[str], loras: Any
) -> Optional[str]:
    """Unset H3 precision takes the hosted quantized denoiser; a baked LoRA pins the released one, a side branch not."""
    if (
        has_active(loras)
        and not side_branch_enabled(fam)
        and getattr(fam, "modular_workflow", None)
        and _precision_unset(transformer_quant)
    ):
        return "none"
    return transformer_quant


# Layers the hosted curve-form MiniMax-H3 denoiser rebuilds with other shapes (apply_h3_adaln_curve).
_H3_CURVE_REPLACED = re.compile(
    r"(?:^|\.)(?:adaln_proj|norm_out|time_embedder|time_proj|time_embed)(?:\.|$)"
)


_H3_CURVE_FOLDED = re.compile(
    r"^(?:(?:transformer_)?blocks\.\d+\.adaln_proj|final_layer\.adaln_proj|norm_out)\.linear$"
)

_DIFF_SUFFIXES = (".bias.diff", ".diff", ".diff_b")


def h3_curve_replaced_target(files: Iterable[str]) -> Optional[str]:
    """Reads safetensors headers only; the load reports an unreadable file."""
    from .diffusion_lora import lora_file_keys

    for path in filter(None, files):
        try:
            keys = lora_file_keys(str(path))
        except Exception:  # noqa: BLE001
            continue
        name = _curve_replaced_module(keys)
        if name is not None:
            return name
    return None


def _adapted_modules(keys: Iterable[str]) -> Iterable[str]:
    known = _A_SUFFIXES + _B_SUFFIXES
    for key in keys:
        hit = next((s for s in known if key.endswith(s)), None)
        if hit is None:
            continue
        name = key[: -len(hit)]
        for prefix in _PREFIXES:
            if name.startswith(prefix):
                name = name[len(prefix) :]
                break
        yield name


def _curve_replaced_module(keys: Iterable[str]) -> Optional[str]:
    """The first layer that needs the released denoiser; None if the hosted int8 one takes the whole LoRA."""
    from .video_minimax_h3_adaln import h3_modulation_lora_enabled

    keys = list(keys)
    names = (h3_kohya_module(name) or name for name in _adapted_modules(keys))
    hits = [name for name in names if _H3_CURVE_REPLACED.search(name)]
    if not hits:
        return None
    cut = ((key, next((s for s in _DIFF_SUFFIXES if key.endswith(s)), None)) for key in keys)
    whole = (key[: -len(suffix)] for key, suffix in cut if suffix)
    if not h3_modulation_lora_enabled() or any(
        _H3_CURVE_REPLACED.search(h3_kohya_module(name) or name) for name in whole
    ):
        return hits[0]
    return next((name for name in hits if not _H3_CURVE_FOLDED.match(name)), None)


_LTX2_BLOCK = re.compile(rf"transformer_blocks\.\d+\.(?:{_LTX2_ATTN}|ff|audio_ff)\.")
_WAN_BLOCK = re.compile(r"blocks\.\d+\.(?:attn[12]|ffn)\.")
_H3_BLOCK = re.compile(
    r"(?:transformer_blocks\.\d+\.(?:attn|ff|adaln_proj)|token_refiner\.refiner_blocks\.\d+\.(?:attn|ff))"
    r"\.(?:to_[qkv]|to_out\.0|net\.0\.proj|net\.2|linear)$"
)


def _not_ltx2_module(keys: Iterable[str]) -> Optional[str]:
    for name in _adapted_modules(keys):
        module = ltx2_module_name(name)
        if module.startswith(LTX2_CONNECTORS) or _LTX2_BLOCK.match(module):
            continue
        if "blocks." in module or module.startswith("lora_"):
            return name
    return None


def _not_wan_module(keys: Iterable[str]) -> Optional[str]:
    for name in _adapted_modules(keys):
        module = _diffusers_module_name(name)
        if _WAN_BLOCK.match(module):
            continue
        if "blocks." in module or module.startswith("lora_"):
            return name
    return None


# Wan's models share their layer names, so only the width of a layer tells them apart.
_WAN_WIDTHS = {
    "wan2.2-ti2v-5b": 3072,
    "wan2.1-t2v-1.3b": 1536,
    "wan2.1-t2v-14b": 5120,
    "wan2.2-t2v-a14b": 5120,
}
_WAN_MADE_FOR = {1536: "Wan 2.1 1.3B", 3072: "Wan 2.2 5B", 5120: "Wan 2.1 or 2.2 14B"}
_WAN_FULL_WIDTH_INPUT = re.compile(
    r"blocks\.\d+\.(?:attn[12]\.to_(?:[qkv]|out\.0)|ffn\.net\.0\.proj)$"
)
_WAN_START_PICTURE = re.compile(r"blocks\.\d+\.attn2\.add_[kv]_proj$")


def _other_wan_size(name: str, shapes: Any, family: Optional[str]) -> Optional[str]:
    width = _WAN_WIDTHS.get(family or "")
    if width is None:
        return None
    made_for = None
    for key, shape in shapes.items():
        if not key.endswith(_A_SUFFIXES) or len(shape) != 2:
            continue
        module = _diffusers_module_name(next(iter(_adapted_modules([key]))))
        if _WAN_START_PICTURE.match(module):
            made_for = "Wan 2.1 image to video"
            break
        if _WAN_FULL_WIDTH_INPUT.match(module) and shape[1] != width:
            made_for = _WAN_MADE_FOR.get(shape[1])
            break
    if made_for is None:
        return None
    here = _WAN_MADE_FOR[width]
    return f"'{name}' was made for {made_for}, not for {here}. Pick a LoRA made for {here}."


LTX_19B, LTX_22B = "LTX-2 (19B)", "LTX-2.3 or 2.5 (22B)"
_LTX_VIDEO = "LTX-Video, the model before LTX-2"
_LTX_19B_REPOS = frozenset({"lightricks/ltx-2", "unsloth/ltx-2-fp8", "unsloth/ltx-2-gguf"})
# Layers where LTX-2 and 2.3 / 2.5 differ; their blocks are the same.
_LTX_MARKS = tuple(
    (re.compile(layer), suffixes, models)
    for layer, suffixes, models in (
        (r".+\.to_gate_logits", _A_SUFFIXES, LTX_22B),
        (r"(?:audio_)?prompt_adaln\..+", _A_SUFFIXES, LTX_22B),
        (r"connectors\.(?:video|audio)_text_proj_in", _A_SUFFIXES, LTX_22B),
        (r"connectors\.text_proj_in", _A_SUFFIXES, LTX_19B),
        (
            r"connectors\.\w+\.transformer_blocks\.\d+\.(?:attn1\.to_(?:[qkv]|out\.0)|ff\.net\.0\.proj)",
            _A_SUFFIXES,
            {3840: LTX_19B, 4096: LTX_22B, 2048: LTX_22B},
        ),
        (r"time_embed\.linear", _B_SUFFIXES, {24576: LTX_19B, 36864: LTX_22B}),
        (r"audio_time_embed\.linear", _B_SUFFIXES, {12288: LTX_19B, 18432: LTX_22B}),
        (r"audio_caption_projection\.linear_1", _A_SUFFIXES, LTX_19B),
        (r"caption_projection\.linear_1", _A_SUFFIXES, {3840: LTX_19B, 4096: _LTX_VIDEO}),
        (r"transformer_blocks\.\d+\.attn1\.to_[qkv]", _A_SUFFIXES, {2048: _LTX_VIDEO}),
    )
)


def ltx_size(
    fam: Any,
    repo_id: Optional[str],
    gguf_filename: Optional[str] = None,
    display_repo_id: Optional[str] = None,
) -> Optional[str]:
    """None where neither the local file nor the names tell: many LTX-2.3 files are named after LTX-2, so that counts for our sources only."""
    from .video_families import LTX2_FAMILY, LTX25_FAMILY, ltx_pick_version

    family = getattr(fam, "name", None)
    if family == LTX25_FAMILY:
        return LTX_22B
    if family == LTX2_FAMILY:
        from .diffusion_content import local_pick_file
        local = local_pick_file(repo_id, gguf_filename)
        if local and local.lower().endswith(".gguf"):
            from .video_ltx2 import ltx_table_rows
            size = {6: LTX_19B, 9: LTX_22B}.get(ltx_table_rows(local))
            if size:
                return size
    found = ltx_pick_version(repo_id, gguf_filename, display_repo_id)
    if family != LTX2_FAMILY or found is None:
        return None
    if found[0] == "2.3":
        return LTX_22B
    return LTX_19B if str(repo_id).lower() in _LTX_19B_REPOS else None


def _other_ltx_size(
    name: str, shapes: Any, family: Optional[str], here: Optional[str]
) -> Optional[str]:
    if not ltx2_lora_keys_enabled(family):
        return None
    found = set()
    for key, shape in shapes.items():
        if len(shape) != 2 or not key.endswith(_A_SUFFIXES + _B_SUFFIXES):
            continue
        module = _diffusers_module_name(ltx2_module_name(next(iter(_adapted_modules([key])))))
        for layer, suffixes, models in _LTX_MARKS:
            if key.endswith(suffixes) and layer.fullmatch(module):
                size = shape[1 if suffixes is _A_SUFFIXES else 0]
                found.add(models if isinstance(models, str) else models.get(size))
    other = {LTX_19B: LTX_22B, LTX_22B: LTX_19B}.get(here)
    made_for = next((model for model in (_LTX_VIDEO, other) if model and model in found), None)
    if made_for is None:
        return None
    here = here or "LTX-2"
    return f"'{name}' was made for {made_for}, not for {here}. Pick a LoRA made for {here}."


def _other_size(name: str, shapes: Any, family: Optional[str], ltx: Optional[str]) -> Optional[str]:
    return _other_wan_size(name, shapes, family) or _other_ltx_size(name, shapes, family, ltx)


def _other_size_of_file(
    name: str, path: str, family: Optional[str], ltx: Optional[str]
) -> Optional[str]:
    from .diffusion_lora import lora_file_shapes
    if family not in _WAN_WIDTHS and family not in _LTX2_FAMILIES:
        return None
    try:
        return _other_size(name, lora_file_shapes(str(path)), family, ltx)
    except (OSError, ValueError):  # the load names what is wrong with the file
        return None


def _not_h3_module(keys: Iterable[str]) -> Optional[str]:
    for name in _adapted_modules(keys):
        module = h3_kohya_module(name) or name
        if _H3_COMMUNITY_MODULE.match(module) or _H3_BLOCK.match(module):
            continue
        if "blocks." in module or module.startswith(("layers.", "lora_")):
            return name
    return None


# huggingface_hub sets no time limit on listing a repo.
_HUB_PLAN_SECONDS = 15.0
_HUB_PLAN_READERS = threading.BoundedSemaphore(8)


def _hub_lora_keys(
    loras: Any,
    family: Optional[str],
    hf_token: Optional[str],
    task: Optional[str] = None,
) -> tuple[list[tuple[str, dict[str, list[int]]]], Optional[Exception]]:
    from .diffusion_lora import lora_file_shapes, lora_sources

    slots = _HUB_PLAN_READERS
    read: list[tuple[str, dict[str, list[int]]]] = []
    ended: list[Optional[Exception]] = []

    def read_all() -> None:
        try:
            for source in lora_sources(loras, family = family, hf_token = hf_token, task = task):
                name = Path(source if isinstance(source, str) else source[1]).name
                read.append((name, lora_file_shapes(source, hf_token)))
            ended.append(None)
        except Exception as exc:  # noqa: BLE001 - handed to the caller
            ended.append(exc)
        finally:
            slots.release()

    deadline = time.monotonic() + _HUB_PLAN_SECONDS
    stalled = TimeoutError(f"the Hub did not answer within {_HUB_PLAN_SECONDS:.0f} s")
    if not slots.acquire(timeout = _HUB_PLAN_SECONDS):
        return [], stalled
    # Daemon: a stalled connection delays neither the plan nor Studio's exit.
    context = contextvars.copy_context()
    reader = threading.Thread(
        target = context.run, args = (read_all,), name = "video-lora-plan", daemon = True
    )
    try:
        reader.start()
    except BaseException:
        slots.release()
        raise
    reader.join(max(0.0, deadline - time.monotonic()))
    error = ended[0] if ended else stalled
    return list(read), error


def _hub_curve_replaced_target(
    loras: Any,
    family: Optional[str],
    hf_token: Optional[str],
    task: Optional[str] = None,
    headers: Optional[tuple] = None,
) -> Optional[str]:
    """Raises when no file read has such a layer and one could not be read, or not in time."""
    read, error = headers or _hub_lora_keys(loras, family, hf_token, task)
    hit = next(filter(None, (_curve_replaced_module(keys) for _name, keys in read)), None)
    if hit is None and error is not None:
        raise error
    return hit


def refuse_unusable_loras(
    fam: Any,
    loras: Any,
    hf_token: Optional[str],
    task: Optional[str] = None,
    ltx: Optional[str] = None,
) -> tuple:
    """Runs before the model is fetched; a Hub error that is not a refusal is left to the load."""
    from .diffusion_lora import lora_refusal
    from .video_gguf_lora import WAN_FAMILIES

    family = getattr(fam, "name", None)
    label = getattr(fam, "label", None) or family
    other_layer = None
    if ltx2_lora_keys_enabled(family):
        other_layer = _not_ltx2_module
    elif family in WAN_FAMILIES:
        other_layer = _not_wan_module
    elif family == _H3_FAMILY:
        other_layer = _not_h3_module

    headers = read, error = _hub_lora_keys(active_specs(loras), family, hf_token, task)
    for name, keys in read:
        layer = other_layer and other_layer(keys)
        if layer:
            raise ValueError(
                f"This LoRA was trained for a different model: it changes {layer}, which {label} does not have. "
                f"Pick a LoRA made for {label}."
            )
        refusal = _kind_refusal(name, _unbakeable_keys(keys), keys, family)
        refusal = refusal or _other_size(name, keys, family, ltx)
        if refusal:
            raise ValueError(refusal)
    refusal = None if error is None else lora_refusal(error)
    if refusal is not None:
        raise refusal from error
    return headers


def side_branch_transformer_quant(
    fam: Any, transformer_quant: Optional[str], resolved: Iterable[tuple]
) -> Optional[str]:
    """LoRAs on layers hosted int8 replaces pin released bf16 if precision is unset, and are refused under 'int8'."""
    if not (side_branch_enabled(fam) and getattr(fam, "modular_workflow", None)):
        return transformer_quant
    if not (
        _precision_unset(transformer_quant) or str(transformer_quant).strip().lower() == "int8"
    ):
        return transformer_quant
    hit = h3_curve_replaced_target(
        p for e in resolved for p in (e[1], e[3] if len(e) > 3 else None)
    )
    return _quant_for_target(fam, transformer_quant, hit)


def _quant_for_target(
    fam: Any, transformer_quant: Optional[str], hit: Optional[str]
) -> Optional[str]:
    if hit is None:
        return transformer_quant
    if _precision_unset(transformer_quant):
        return "none"
    label = getattr(fam, "label", None) or getattr(fam, "name", None) or "this model"
    raise ValueError(
        f"This LoRA adapts {hit}, which the hosted int8 {label} denoiser replaces with a pruned modulation of "
        "another shape. Load with transformer_quant unset or 'none' to use the LoRA on the released denoiser."
    )


def planned_side_branch_quant(
    fam: Any,
    transformer_quant: Optional[str],
    loras: Any,
    *,
    hf_token: Optional[str],
    local_files_only: Optional[bool] = None,
    cancel_event: Optional[threading.Event] = None,
    task: Optional[str] = None,
    headers: Optional[tuple] = None,
    on_unread: Any = None,
) -> Optional[str]:
    """``local_files_only`` None is a download plan: it fetches no adapter and reads Hub headers, unless given."""
    if not (side_branch_enabled(fam) and getattr(fam, "modular_workflow", None)):
        return transformer_quant
    if not (
        _precision_unset(transformer_quant) or str(transformer_quant).strip().lower() == "int8"
    ):
        return transformer_quant
    from .diffusion_lora import LoraFileChoiceError

    planning = local_files_only is None
    family = getattr(fam, "name", None)
    hub_error: Optional[Exception] = None
    if planning:
        from .hub_reachability import offline_mode
        if not offline_mode():
            try:
                hit = _hub_curve_replaced_target(
                    active_specs(loras), family, hf_token, task = task, headers = headers
                )
            except LoraFileChoiceError:
                raise
            except Exception as exc:  # noqa: BLE001 - the cached copies decide
                hub_error = exc
            else:
                return _quant_for_target(fam, transformer_quant, hit)
    try:
        resolved = resolve(
            active_specs(loras),
            family = family,
            hf_token = hf_token,
            cancel_event = cancel_event,
            local_files_only = True if planning else local_files_only,
            expert_pair = bool(getattr(fam, "is_moe", False)),
            task = task,
        )
    except Exception:
        if not planning:
            raise
        from .diffusion_lora import lora_refusal

        refusal = None if hub_error is None else lora_refusal(hub_error)
        if refusal is not None:
            raise refusal from hub_error
        if on_unread is not None:
            on_unread()
        return "none" if _precision_unset(transformer_quant) else transformer_quant
    return side_branch_transformer_quant(fam, transformer_quant, resolved)


def check_families(specs: Iterable[tuple[str, float]], family: Optional[str]) -> None:
    """Network-free: wrong-family catalog ids 400 before eviction; unknown ids gated by load."""
    from core.inference import diffusion_lora

    req = (family or "").strip().lower()
    specs = [(i, w) for (i, w) in specs if w != 0]
    if not specs:
        return
    catalog = diffusion_lora._catalog_by_id()
    for lora_id, _weight in specs:
        entry = catalog.get(lora_id)
        if entry is None and "/" not in lora_id:
            entry = diffusion_lora.unlisted_local_lora(lora_id)
        if entry is None:
            if "/" not in lora_id:
                raise diffusion_lora.LoraSelectionError(
                    f"unknown LoRA '{lora_id}': not a local adapter, catalog entry, or HF repo id"
                )
            continue
        fams = {f.lower() for f in entry.families}
        if fams and req and req not in fams:
            raise diffusion_lora.LoraSelectionError(
                f"LoRA '{lora_id}' is for {', '.join(entry.families)}, not the loaded "
                f"'{family}' model family; pick a LoRA built for this family."
            )
        if entry.fmt != "safetensors":
            raise diffusion_lora.LoraSelectionError(
                f"LoRA '{lora_id}' is a GGUF adapter; video loads take .safetensors adapters only."
            )


def resolve(
    specs: Iterable[tuple[str, float]],
    *,
    family: Optional[str],
    hf_token: Optional[str],
    cancel_event: Optional[threading.Event] = None,
    local_files_only: bool = False,
    expert_pair: bool = False,
    task: Optional[str] = None,
    ltx: Optional[str] = None,
) -> tuple[tuple[str, str, float, Optional[str]], ...]:
    """With ``expert_pair`` every spec must be a catalog pair, whose ``path_2`` adapts ``transformer_2``."""
    from core.inference import diffusion_lora
    from core.inference.lora_repo_files import made_for_another
    from core.inference.peft_names import adapter_names

    resolved = diffusion_lora.resolve_specs(
        [(i, w) for (i, w) in specs if w != 0],
        family = family,
        hf_token = hf_token,
        cancel_event = cancel_event,
        local_files_only = local_files_only,
        task = task,
    )
    bad = [r.id for r in resolved if r.fmt != "safetensors"]
    if bad:
        raise diffusion_lora.LoraSelectionError(
            f"GGUF LoRA adapters cannot be baked into a video model ({', '.join(bad)}); use a .safetensors adapter."
        )
    out: list[tuple[str, str, float]] = []
    for name, r in zip(adapter_names(r.alias for r in resolved), resolved):
        if bool(r.path_2) != expert_pair:
            raise diffusion_lora.LoraSelectionError(_pair_mismatch(r.id, expert_pair))
        for path in filter(None, (r.path, r.path_2)):
            _fetch_hub_adapter_config(path, hf_token, local_files_only)
            if family == "minimax-h3" and Path(path).name == "adapter.safetensors":
                _fetch_beside(path, "manifest.json", hf_token, local_files_only)
            kind = _unbakeable_feature(path)
            refusal = kind and _kind_refusal(
                r.id, kind, diffusion_lora.lora_file_keys(path), family
            )
            refusal = refusal or _other_size_of_file(r.id, path, family, ltx)
            if refusal:
                raise diffusion_lora.LoraSelectionError(refusal)
        if _names_no_file(r.id):
            logger.info("video.lora_file: '%s' gave %s", r.id, _file_in_repo(r.path))
            if made_for_another(r.id, _file_in_repo(r.path), task):
                logger.warning(
                    "video.lora_file: '%s' says it was made for the other model",
                    _file_in_repo(r.path),
                )
        out.append((name, r.path, r.weight, r.path_2))
    return tuple(out)


def _pair_mismatch(lora_id: str, expert_pair: bool) -> str:
    if expert_pair:
        return (
            f"'{lora_id}' is one adapter, but this two-expert model swaps between a high-noise and a low-noise "
            "denoiser, so it needs a pair: pick a two-expert LoRA pair from the catalog (for example "
            "lightx2v/Wan2.2-Distill-Loras)."
        )
    return f"'{lora_id}' is a two-expert LoRA pair; it loads only on a two-expert model such as Wan2.2-T2V-A14B."


def _is_pair(lora_id: str) -> bool:
    from core.inference import diffusion_lora
    return any(e.id == lora_id and e.weight_name_2 for e in diffusion_lora._CURATED)


def recommended_scheduler(pipe: Any) -> dict:
    from core.inference import diffusion_lora
    rows = diffusion_lora.recommended_scheduler(
        i for (i, _w) in getattr(pipe, BAKED_SPECS_ATTR, ()) or ()
    )
    return {k: list(v) if isinstance(v, tuple) else v for k, v in rows}


def recommended_params(pipe: Any) -> Optional[tuple[int, float]]:
    from core.inference import diffusion_lora
    return diffusion_lora.recommended_params(
        i for (i, _w) in getattr(pipe, BAKED_SPECS_ATTR, ()) or ()
    )


_LORA_SUFFIXES = _A_SUFFIXES + _B_SUFFIXES + (".alpha",)
_FULL_WEIGHT = "full-weight (modules_to_save or diff)"


def _unbakeable_feature(path: str) -> Optional[str]:
    """What a plain ``scale * B @ A`` weight bake cannot reproduce; None for a plain adapter."""
    from .diffusion_lora import lora_file_keys

    meta = _file_metadata(path)
    if meta.get("use_dora"):
        return "DoRA"
    if meta.get("lora_bias"):
        return "LoRA-bias"
    if meta.get("fan_in_fan_out"):
        return "fan_in_fan_out"
    try:
        return _unbakeable_keys(lora_file_keys(str(path)))
    except Exception:  # noqa: BLE001 - unreadable here fails later with its own error
        return None


def _unbakeable_keys(keys: Iterable[str]) -> Optional[str]:
    keys = list(keys)
    for kind, marks in (
        ("DoRA", ("lora_magnitude_vector", ".dora_scale")),
        ("LoRA-bias", (".lora_B.bias", ".lora_B.default.bias", ".lora_up.bias")),
        ("LoKr", (".lokr_",)),
        ("LoHa", (".hada_",)),
    ):
        if any(mark in key for key in keys for mark in marks):
            return kind
    # The bake would skip anything but A / B / alpha.
    return _FULL_WEIGHT if any(not k.endswith(_LORA_SUFFIXES) for k in keys) else None


def _kind_refusal(
    lora_id: str, kind: Optional[str], keys: Iterable[str], family: Optional[str]
) -> Optional[str]:
    from . import video_lora_diffs
    from .video_gguf_lora import WAN_FAMILIES

    if kind == _FULL_WEIGHT and family in WAN_FAMILIES:
        return video_lora_diffs.refusal(
            lora_id, [k for k in keys if not k.endswith(_LORA_SUFFIXES)]
        )
    return kind and (
        f"'{lora_id}' is a {kind} file. Studio can use only plain LoRA files for video. "
        "Pick a plain LoRA version of this file."
    )


def _hub_cache_location(path: str) -> Optional[tuple[str, str, str, str]]:
    """``(cache_dir, repo_id, revision, file in repo)``, or None outside a Hub cache snapshot."""
    parts = Path(str(path)).parts
    for i, part in enumerate(parts):
        if part.startswith("models--") and len(parts) > i + 3 and parts[i + 1] == "snapshots":
            owner_name = part[len("models--") :].split("--", 1)
            if len(owner_name) != 2:
                return None
            return (
                str(Path(*parts[:i])),
                "/".join(owner_name),
                parts[i + 2],
                "/".join(parts[i + 3 :]),
            )
    return None


def _fetch_hub_adapter_config(path: str, hf_token: Optional[str], local_files_only: bool) -> None:
    """lora_alpha / rsLoRA may be only in adapter_config.json, and the resolver downloads only weights."""
    _fetch_beside(path, "adapter_config.json", hf_token, local_files_only)


def _fetch_beside(path: str, name: str, hf_token: Optional[str], local_files_only: bool) -> None:
    if Path(str(path)).with_name(name).is_file():
        return
    where = _hub_cache_location(path)
    if where is None:
        return
    cache_dir, repo_id, revision, filename = where
    folder = filename.rsplit("/", 1)[0] + "/" if "/" in filename else ""
    try:
        from huggingface_hub import hf_hub_download
        hf_hub_download(
            repo_id,
            folder + name,
            revision = revision,
            token = hf_token,
            cache_dir = cache_dir,
            local_files_only = local_files_only,
        )
    except Exception:  # noqa: BLE001 - no such file in the repo (or offline): the file's own metadata decides
        pass


def _file_metadata(path: str) -> dict:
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
    except Exception:  # noqa: BLE001 - unreadable metadata reads as alpha = r
        pass
    sidecar = Path(str(path)).with_name("adapter_config.json")
    if sidecar.is_file():
        try:
            return dict(json.loads(sidecar.read_text(encoding = "utf-8")))
        except Exception:  # noqa: BLE001
            return {}
    return {}


def _studio_sidecar_alpha(path: str) -> Optional[tuple[int, float]]:
    """Studio trainer sidecar: LTX-2 adapters lack metadata, so only it records an alpha other than the rank."""
    try:
        data = json.loads(Path(str(path)).with_suffix(".json").read_text(encoding = "utf-8"))
        rank, alpha = int(data["lora_rank"]), float(data["lora_alpha"])
    except Exception:  # noqa: BLE001 - absent or foreign sidecar
        return None
    return (rank, alpha) if rank > 0 and alpha > 0 else None


_BAKED_ALPHA_KEYS = ("baked_scale", "alpha_tensors", "alpha_normalized")
# Foreign loaders ignore the header: without per-layer alpha they run at alpha = rank.
_H3_FOREIGN_KEYS = ("diffusion_model.", "lora_unet_")
# LightX2V's first Turbo LoRA states no alpha: (rank, alpha) from its recipe.
_H3_UNSTATED_ALPHA = {"minimax_h3_fl2v_turbo_4step_v0.1.safetensors": (128, 8.0)}


def _h3_header_alpha(path: str) -> Optional[tuple[Optional[int], float]]:
    try:
        from safetensors import safe_open

        with safe_open(str(path), framework = "pt", device = "cpu") as f:
            header = f.metadata() or {}
        if any(key in header for key in _BAKED_ALPHA_KEYS):
            return None
        if "alpha" not in header:
            return _H3_UNSTATED_ALPHA.get(Path(str(path)).name)
        alpha = float(header["alpha"])
        rank = header.get("rank") or header.get("lora_rank")
        rank = None if rank is None else int(rank)
    except Exception:  # noqa: BLE001
        return None
    return (rank, alpha) if math.isfinite(alpha) and alpha > 0 else None


def _pattern_value(patterns: Any, module: str, default: Any) -> Any:
    import re
    for key, value in (patterns or {}).items():
        if module == key or module.endswith("." + key) or re.fullmatch(key, module):
            return value
    return default


def read_deltas(
    files: Iterable[tuple[str, float]],
    *,
    family: Optional[str] = None,
    as_stored: bool = False,
    keep_zero: bool = False,
) -> dict:
    """{module path: [(A, B, scale * weight), ...]}"""
    from .diffusion_lora_files import read_lora_file

    out: dict = {}
    ltx2 = ltx2_lora_keys_enabled(family)
    for path, weight in files:
        if not float(weight) and not keep_zero:
            continue
        state = read_lora_file(path)
        meta = _file_metadata(str(path))
        sidecar = None if meta else _studio_sidecar_alpha(str(path))
        header = None
        if (
            family == _H3_FAMILY
            and not meta
            and not any(k.startswith(_H3_FOREIGN_KEYS) for k in state)
        ):
            header = _h3_header_alpha(str(path))
        parts: dict = {}
        for key, tensor in state.items():
            name = key
            for prefix in _PREFIXES:
                if name.startswith(prefix):
                    name = name[len(prefix) :]
                    break
            for slot, suffixes in (("a", _A_SUFFIXES), ("b", _B_SUFFIXES), ("alpha", (".alpha",))):
                hit = next((s for s in suffixes if name.endswith(s)), None)
                if hit is not None:
                    module = name[: -len(hit)]
                    if family == _H3_FAMILY:
                        module = h3_kohya_module(module) or module
                    elif ltx2:
                        module = ltx2_module_name(module)
                    slots = parts.setdefault(_diffusers_module_name(module), {})
                    slots[slot] = tensor
                    if slot == "b":
                        # DiffSynth-Studio's PEFT ``.default`` names mean raw-DiT per-head qkv rows.
                        slots["per_head_qkv"] = hit == ".lora_B.default.weight"
                    break
        if not parts:
            raise ValueError(f"{Path(str(path)).name} holds no LoRA weights this loader recognises")
        for module, slots in parts.items():
            if "a" not in slots or "b" not in slots:
                raise ValueError(
                    f"{Path(str(path)).name}: {module} has only one of its LoRA factors"
                )
            a, b = _factor(slots["a"], as_stored), _factor(slots["b"], as_stored)
            r = int(a.shape[0])
            rank = int(_pattern_value(meta.get("rank_pattern"), module, meta.get("r", r)) or r)
            if "alpha" in slots:
                # kohya reads alpha 0 as alpha = rank
                alpha = float(slots["alpha"].float().reshape(-1)[0]) or float(rank)
            elif sidecar is not None and sidecar[0] == r:
                alpha = sidecar[1]
            elif header is not None and header[0] in (None, r):
                alpha = header[1]
            else:
                alpha = float(
                    _pattern_value(meta.get("alpha_pattern"), module, meta.get("lora_alpha", rank))
                    or rank
                )
            alpha = checked_lora_alpha(float(alpha), Path(str(path)).name, module)
            scale = alpha / (math.sqrt(rank) if meta.get("use_rslora") else rank)
            split = (
                _h3_community_targets(module, b, slots.get("per_head_qkv", False))
                if family == _H3_FAMILY
                else None
            )
            for target, part in split if split is not None else ((module, b),):
                out.setdefault(target, []).append((a, part, scale * float(weight)))
    return out


def _factor(tensor: Any, as_stored: bool) -> Any:
    import torch
    if as_stored and tensor.dtype in (torch.float32, torch.bfloat16, torch.float16):
        return tensor
    return tensor.float()


def _plain_float(tensor: Any) -> bool:
    import torch
    return (
        type(tensor) in (torch.Tensor, torch.nn.Parameter)
        and tensor.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and not tensor.is_meta
    )


def _checked_params(module: Any, deltas: dict, label: str) -> dict:
    params = dict(module.named_parameters())
    missing = [m for m in deltas if f"{m}.weight" not in params]
    if missing:
        modules = dict(module.named_modules())
        absent = [m for m in missing if m not in modules]
        names = absent or missing
        shown = ", ".join(sorted(names)[:4]) + (" ..." if len(names) > 4 else "")
        if absent:
            raise ValueError(
                f"This LoRA adapts layers the {label} does not have ({shown}); it was trained for a different model."
            )
        # The layers exist but hold quantized codes (e.g. a ModelOpt FP8 runtime).
        raise ValueError(
            f"The {label} layers {shown} hold quantized weights, not a dense float weight; LoRAs bake only into "
            "dense bfloat16 weights."
        )
    for m, terms in deltas.items():
        weight = params[f"{m}.weight"]
        if not _plain_float(weight.data):
            raise ValueError(
                f"The {label} layer {m} is not a dense float weight here ({type(weight.data).__name__}, "
                f"{weight.dtype}); LoRAs bake only into dense bfloat16 weights."
            )
        want = tuple(weight.shape)
        for a, b, _scale in terms:
            got = (int(b.shape[0]), *tuple(a.shape[1:]))
            if a.ndim != 2 or b.ndim != 2 or got != want or b.shape[1] != a.shape[0]:
                raise ValueError(f"LoRA for {m} is {got}, the {label} layer is {want}")
    return params


BAKE_FRESH_HOST_ENV = "UNSLOTH_VIDEO_LORA_BAKE_FRESH_HOST"


def bake_fresh_host_weights_enabled() -> bool:
    import os
    return (os.environ.get(BAKE_FRESH_HOST_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def bake_into_module_(
    module: Any,
    files: Iterable[tuple[str, float]],
    *,
    device: Any = None,
    label: str = "denoiser",
    family: Optional[str] = None,
    connectors: Any = None,
    connectors_label: str = "text connectors",
    packed: bool = False,
) -> int:
    """Merges in place (``packed``: kept beside GGUF weights); a missing or non-float layer: ValueError, none merged."""
    import torch

    from . import video_lora_diffs
    from .lora_rounding import round_merged
    from .video_gguf_lora import WAN_FAMILIES

    files = list(files)
    # 16-bit factors as stored: an fp32 copy would double the LoRA's host footprint.
    deltas = read_deltas(files, family = family, as_stored = True)
    adapted = len(deltas)
    if connectors is None and any(m.startswith(LTX2_CONNECTORS) for m in deltas):
        raise ValueError(
            "This LoRA also adapts the LTX-2 text connectors, which this load does not have to bake into."
        )
    targets = [(module, label, deltas)]
    if connectors is not None and any(m.startswith(LTX2_CONNECTORS) for m in deltas):
        cut = len(LTX2_CONNECTORS)
        targets = [
            (module, label, {m: t for m, t in deltas.items() if not m.startswith(LTX2_CONNECTORS)}),
            (
                connectors,
                connectors_label,
                {m[cut:]: t for m, t in deltas.items() if m.startswith(LTX2_CONNECTORS)},
            ),
        ]
    # Check every target before any weight changes.
    changes = video_lora_diffs.read(files) if family in WAN_FAMILIES else {}
    video_lora_diffs.check(module, changes, label)
    if packed:
        from . import video_gguf_lora

        beside = targets.pop(0)[2]
        video_gguf_lora.check(module, beside, label)
        del deltas  # attach_ frees each layer's factors as it goes
    checked = [(mod, part, _checked_params(mod, part, lab)) for mod, lab, part in targets]
    video_lora_diffs.apply_(module, changes, keep = packed)
    if packed:
        video_gguf_lora.attach_(module, beside)
    fresh = bake_fresh_host_weights_enabled()
    with torch.no_grad():
        for mod, part, params in checked:
            for m, terms in part.items():
                raise_if_load_stopped()
                param = params[f"{m}.weight"]
                dev = torch.device(device) if device is not None else param.device
                w = param.data.to(dev, torch.float32)
                for a, b, scale in terms:
                    w.addmm_(b.to(dev, torch.float32), a.to(dev, torch.float32), alpha = float(scale))
                if fresh and param.device.type == "cpu":
                    # Writing into the checkpoint mmap makes every page copy-on-write anonymous memory (OOM on 53 GB hosts).
                    merged = torch.empty_like(param.data)
                    merged.copy_(round_merged(w, param.data, param.dtype, m))
                    param.data = merged
                    del merged
                else:
                    param.data.copy_(round_merged(w, param.data, param.dtype, m))
                del w
            if part:
                # Cache writers read this: a merged build must never be served as the base.
                setattr(mod, LORAS_BAKED_ATTR, True)
    return adapted


SIDE_BRANCH_ENV = "UNSLOTH_VIDEO_LORA_SIDE_BRANCH"
SIDE_BRANCH_ADAPTER = "unsloth_video_lora"
SIDE_BRANCH_ATTR = "_unsloth_lora_side_branch"
# Zero strengths included, unlike BAKED_SPECS_ATTR.
SIDE_BRANCH_SPECS_ATTR = "_unsloth_side_branch_specs"


def side_branch_enabled(fam: Any = None) -> bool:
    """H3 LoRAs stay unmerged: a bf16 bake rounds most away. UNSLOTH_VIDEO_LORA_SIDE_BRANCH=0 bakes."""
    import os

    if fam is not None and getattr(fam, "name", None) != _H3_FAMILY:
        return False
    return (os.environ.get(SIDE_BRANCH_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def side_branch_bytes(module: Any) -> int:
    if not getattr(module, SIDE_BRANCH_ATTR, 0):
        return 0
    return sum(
        layer[SIDE_BRANCH_ADAPTER].weight.numel() * layer[SIDE_BRANCH_ADAPTER].weight.element_size()
        for m in module.modules()
        for layer in (getattr(m, "lora_A", ()), getattr(m, "lora_B", ()))
        if SIDE_BRANCH_ADAPTER in layer
    )


def _side_branch_deltas(
    module: Any,
    files: Iterable[tuple[str, float]],
    *,
    label: str,
    family: Optional[str],
    **read: Any,
) -> dict:
    import torch

    from .diffusion_native_quant import NATIVE_INT8, is_native_linear
    from .video_minimax_h3_adaln import H3_TIME_EMBED_DIM, h3_curve_table

    modules = dict(module.named_modules())
    curve = family == _H3_FAMILY and h3_curve_table(module) is not None
    deltas = {}
    for m, terms in read_deltas(files, family = family, **read).items():
        layer = modules.get(m)
        # A small-M int8 layer sits in a PadToMinM wrapper: adapt its Linear.
        while (
            layer is not None
            and not isinstance(layer, torch.nn.Linear)
            and isinstance(getattr(layer, "inner", None), torch.nn.Module)
        ):
            m, layer = m + ".inner", layer.inner
        deltas[m] = terms
        if SIDE_BRANCH_ADAPTER in getattr(layer, "lora_B", ()):
            layer = layer.get_base_layer()
        if layer is None:
            raise ValueError(
                f"This LoRA adapts a layer the {label} does not have ({m}); it was trained for a different model."
            )
        # Native int8 adapts like a torchao int8 Linear; native fp8 is refused.
        native = is_native_linear(layer) and getattr(layer, "scheme", None) == NATIVE_INT8
        if not isinstance(layer, torch.nn.Linear) and not native:
            raise ValueError(f"The {label} layer {m} is a {type(layer).__name__}, not a Linear.")
        folded = curve and _H3_CURVE_FOLDED.match(m)
        want = (int(layer.out_features), H3_TIME_EMBED_DIM if folded else int(layer.in_features))
        for a, b, _scale in terms:
            got = (int(b.shape[0]), int(a.shape[1]))
            if got != want or b.shape[1] != a.shape[0]:
                raise ValueError(f"LoRA for {m} is {got}, the {label} layer is {want}")
    return deltas


def _stacked_b(terms: Iterable[tuple]) -> Any:
    import torch
    return torch.cat([b.float() * float(scale) for _a, b, scale in terms], dim = 1)


def _layer_factors(module: Any, deltas: dict, family: Optional[str], component: str) -> Iterable:
    import torch

    from .video_minimax_h3_adaln import fold_modulation_lora, h3_curve_table, h3_time_basis

    table = h3_curve_table(module) if family == _H3_FAMILY else None
    folded = {m for m in deltas if table is not None and _H3_CURVE_FOLDED.match(m)}
    basis = h3_time_basis(table, component) if folded else None
    for m, terms in deltas.items():
        a = torch.cat([t[0].float() for t in terms], dim = 0)
        yield m, fold_modulation_lora(a, basis) if m in folded else a, _stacked_b(terms)


def _side_branch_factors(
    module: Any,
    files: Iterable[tuple[str, float]],
    *,
    label: str,
    family: Optional[str],
    component: str,
) -> dict:
    deltas = _side_branch_deltas(module, files, label = label, family = family)
    return {m: (a, b) for m, a, b in _layer_factors(module, deltas, family, component)}


def attach_side_branch_(
    module: Any,
    files: Iterable[tuple[str, float]],
    *,
    label: str = "denoiser",
    family: Optional[str] = None,
    dtype: Any = None,
    component: str = "transformer",
) -> int:
    """LoRAs attach unmerged, as base(x) + (x @ A.T) @ B.T."""
    import torch
    from peft import LoraConfig, inject_adapter_in_model

    from .diffusion_int8_gemm import resolve_peft_forward
    from .diffusion_lora_files import _native_layers_as_linears
    from .diffusion_native_quant import is_native_linear

    factors = _side_branch_factors(module, files, label = label, family = family, component = component)
    if not factors:
        return 0
    ranks = {m: int(a.shape[0]) for m, (a, _b) in factors.items()}
    first = next(iter(ranks.values()))
    config = LoraConfig(
        r = first,
        lora_alpha = first,
        target_modules = sorted(factors),
        rank_pattern = {m: r for m, r in ranks.items()},
        alpha_pattern = {m: r for m, r in ranks.items()},
        lora_dropout = 0.0,
        bias = "none",
    )
    # PEFT would hand a torchao weight to TorchaoLoraLinear, whose merge requantizes the codes.
    from peft.tuners.lora.layer import Linear as LoraLinear

    config._register_custom_module({torch.nn.Linear: LoraLinear})
    # A native int8 Linear rebuilds its weight on every `.weight` read; PEFT reads it often.
    with _native_layers_as_linears(module):
        inject_adapter_in_model(config, module, adapter_name = SIDE_BRANCH_ADAPTER)
    wrapped = dict(module.named_modules())
    with torch.no_grad():
        for m, (a, b) in factors.items():
            layer = wrapped[m]
            base = layer.get_base_layer()
            weight = None if is_native_linear(base) else getattr(base, "weight", None)
            target = dtype or (
                weight.dtype
                if weight is not None and weight.dtype.is_floating_point
                else getattr(base, "compute_dtype", None) or torch.bfloat16
            )
            la, lb = layer.lora_A[SIDE_BRANCH_ADAPTER], layer.lora_B[SIDE_BRANCH_ADAPTER]
            if float(layer.scaling[SIDE_BRANCH_ADAPTER]) != 1.0:
                raise ValueError(
                    f"{m}: side-branch scaling is {layer.scaling[SIDE_BRANCH_ADAPTER]}, expected 1"
                )
            if int(a.shape[1]) == int(base.in_features) + 1:
                # Folded modulation layer: the last column is A's bias, which B scales too.
                a, bias = a[:, :-1], a[:, -1]
                la.bias = torch.nn.Parameter(bias.to(target).contiguous(), requires_grad = False)
            la.weight = torch.nn.Parameter(a.to(target).contiguous(), requires_grad = False)
            lb.weight = torch.nn.Parameter(b.to(target).contiguous(), requires_grad = False)
    # Must run before any trace, which cannot import PEFT.
    resolve_peft_forward()
    module.requires_grad_(False)
    setattr(module, SIDE_BRANCH_ATTR, len(factors))
    # Cache writers read this: an adapted denoiser must never be served as base.
    setattr(module, LORAS_BAKED_ATTR, True)
    return len(factors)


STRENGTH_IN_PLACE_ENV = "UNSLOTH_VIDEO_LORA_STRENGTH_IN_PLACE"
OFF_IN_PLACE_ENV = "UNSLOTH_VIDEO_LORA_OFF_IN_PLACE"
# (what the load asked for, ((id, path, size, time), ...) in stacking order)
SIDE_BRANCH_SOURCE_ATTR = "_unsloth_side_branch_source"
SWITCHABLE_ATTR = "_unsloth_switchable_loras"
# True: a load without the LoRAs runs a faster build, so leaving one out loads the model
FASTER_WITHOUT_ATTR = "_unsloth_faster_without_loras"
SIDE_BRANCH_DTYPE_ATTR = "_unsloth_side_branch_dtype"


def side_branch_source(request: tuple, specs: Any, paths: Iterable[str]) -> tuple:
    marks = []
    for (lora_id, _weight), path in zip(active_specs(specs), paths):
        st = Path(str(path)).stat()
        marks.append((lora_id, str(path), st.st_size, st.st_mtime_ns))
    return (request, tuple(marks))


def record_packed_source(
    pipe: Any,
    request: tuple,
    specs: Any,
    paths: Iterable[str],
    *,
    target: Any = None,
) -> bool:
    """Let a placed GGUF build take other strengths in place, except where ``rescale_side_branch_`` does not write."""
    from .diffusion_int8_attention_dispatch import ltx2_gguf_int8_but_for_a_lora
    from .diffusion_layer_split_plan import is_layer_split

    denoiser = getattr(pipe, "transformer", None)
    if (
        not getattr(denoiser, SIDE_BRANCH_ATTR, 0)
        # Wan 2.2 A14B: the pair's other half is on the second expert. A distill LoRA also set the sampler.
        or getattr(pipe, "transformer_2", None) is not None
        or recommended_scheduler(pipe)
        or getattr(getattr(pipe, "connectors", None), LORAS_BAKED_ATTR, False)
        or getattr(denoiser, "_unsloth_cfg_router", None) is not None
        or is_layer_split(pipe)
    ):
        return False
    try:
        setattr(pipe, SIDE_BRANCH_SOURCE_ATTR, side_branch_source(request, specs, paths))
    except OSError:
        return False
    setattr(pipe, FASTER_WITHOUT_ATTR, ltx2_gguf_int8_but_for_a_lora(denoiser, target))
    return True


def strength_in_place(pipe: Any) -> bool:
    import os
    switch = (os.environ.get(STRENGTH_IN_PLACE_ENV) or "").strip().lower()
    return getattr(pipe, SIDE_BRANCH_SOURCE_ATTR, None) is not None and switch not in (
        "0",
        "off",
        "false",
        "no",
    )


def lora_off_in_place(pipe: Any = None) -> bool:
    import os

    if getattr(pipe, FASTER_WITHOUT_ATTR, False):
        return False
    switch = (os.environ.get(OFF_IN_PLACE_ENV) or "").strip().lower()
    return switch not in ("0", "off", "false", "no")


def side_branch_strengths(pipe: Any, loras: Any) -> Optional[list[float]]:
    """Held LoRAs' strengths, 0 for one that `loras` leaves out; None for another LoRA or order."""
    if not strength_in_place(pipe):
        return None
    held = [mark[0] for mark in getattr(pipe, SIDE_BRANCH_SOURCE_ATTR)[1]]
    specs = normalize_specs(loras)
    if held == [i for i, _w in specs]:
        return [w for _i, w in specs]
    if not lora_off_in_place(pipe):
        return None
    out = []
    for lora_id in held:
        out.append(specs.pop(0)[1] if specs and specs[0][0] == lora_id else 0.0)
    return None if specs else out


def switchable_loras(pipe: Any) -> list[str]:
    # One read of each: the status asks while a load puts another LoRA in place.
    source = getattr(pipe, SIDE_BRANCH_SOURCE_ATTR, None)
    if source is None or not (strength_in_place(pipe) and lora_off_in_place(pipe)):
        return []
    held = getattr(pipe, SWITCHABLE_ATTR, None)
    if held is None or held[0] is not source:
        pinned = h3_curve_replaced_target(m[1] for m in source[1]) is not None
        held = (source, [] if pinned else [m[0] for m in source[1]])
        setattr(pipe, SWITCHABLE_ATTR, held)
    return list(held[1])


def names_side_branch(pipe: Any, loras: Any) -> bool:
    return side_branch_strengths(pipe, loras) is not None


def strength_change_files(
    pipe: Any, request: Optional[tuple], loras: Any, baked: tuple
) -> Optional[list[tuple[str, float]]]:
    strengths = side_branch_strengths(pipe, loras)
    specs = normalize_specs(loras)
    if strengths is None or specs == getattr(pipe, SIDE_BRANCH_SPECS_ATTR, None):
        return None
    source = getattr(pipe, SIDE_BRANCH_SOURCE_ATTR)
    paths = [mark[1] for mark in source[1]]
    if [str(e[1]) for e in baked] != [p for p, w in zip(paths, strengths) if w != 0]:
        return None
    named = {i for i, _w in specs}
    # Without a LoRA on the modulation, a load takes the hosted INT8 denoiser.
    if h3_curve_replaced_target(m[1] for m in source[1] if m[0] not in named) is not None:
        return None
    try:
        if source != side_branch_source(request, [(m[0], 1.0) for m in source[1]], paths):
            return None
    except OSError:
        return None
    return list(zip(paths, strengths))


def rescale_side_branch_(
    module: Any,
    files: Iterable[tuple[str, float]],
    *,
    label: str = "denoiser",
    family: Optional[str] = None,
) -> int:
    """Rewrites every B in place. Never during a render; raises before the first write on a mismatch."""
    import torch

    from . import diffusion_gguf_dense_cache, video_lora_diffs

    files = list(files)
    deltas = _side_branch_deltas(
        module, files, label = label, family = family, keep_zero = True, as_stored = True
    )
    if not deltas or len(deltas) != getattr(module, SIDE_BRANCH_ATTR, 0):
        raise ValueError(f"the {label}'s LoRA layers are not the ones of this selection")
    modules = dict(module.named_modules())
    writes = []
    for m, terms in deltas.items():
        weight = modules[m].lora_B[SIDE_BRANCH_ADAPTER].weight
        rank = sum(int(b.shape[1]) for _a, b, _scale in terms)
        if weight.shape[1] != rank:
            raise ValueError(f"{m}: the LoRA has rank {rank}, not {weight.shape[1]}")
        if weight.is_meta or weight.dtype != getattr(
            modules[m], SIDE_BRANCH_DTYPE_ATTR, weight.dtype
        ):
            raise ValueError(f"{m}: the LoRA's weights were moved or cast since the load")
        writes.append((modules[m], weight, terms))
    changed = video_lora_diffs.rewrites(module, files)
    write = video_lora_diffs.every_copy(module)
    # Inference mode: a host copy rebuilt during a render is an inference tensor, read-only outside it.
    with torch.inference_mode():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        for layer, weight, terms in writes:
            if hasattr(type(layer), "idle"):
                layer.idle = not any(float(scale) for _a, _b, scale in terms)
            write(weight, _stacked_b(terms).to(weight.dtype))
        for param, value in changed:
            write(param, value)
        if changed:
            diffusion_gguf_dense_cache.invalidate(module)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    return len(writes)


def skip_side_branch_(module: Any, *, off: bool) -> bool:
    """True if changed. Dynamo guards on the flag, so each state compiles once."""
    changed = False
    for layer in module.modules():
        # Its own flag: PadToMinM hands out the attributes of its inner LoRA layer.
        if "_disable_adapters" in layer.__dict__ and SIDE_BRANCH_ADAPTER in getattr(
            layer, "lora_B", ()
        ):
            skip = off or getattr(layer, "idle", False)
            changed |= bool(layer.__dict__["_disable_adapters"]) != skip
            layer.__dict__["_disable_adapters"] = skip
    return changed


def mark_baked(pipe: Any, baked: tuple, specs: Any) -> None:
    setattr(pipe, SIDE_BRANCH_SPECS_ATTR, normalize_specs(specs))
    setattr(pipe, LORAS_ATTR, tuple(baked))
    setattr(pipe, LORAS_BAKED_ATTR, bool(baked))
    setattr(pipe, BAKED_SPECS_ATTR, tuple(active_specs(specs)) if baked else ())
    me = current_account_id()
    # Added to the earlier ones: a change in place leaves another account's LoRA in the model, switched off.
    brought = {i: me for (i, _w) in normalize_specs(specs)}
    setattr(pipe, ACCOUNTS_ATTR, {**getattr(pipe, ACCOUNTS_ATTR, {}), **brought})


def visible_loras(pipe: Any) -> dict[str, Any]:
    from .diffusion_lora import HIDDEN_LORA, hidden_loras

    specs, files = baked_lora_specs(pipe), baked_lora_files(pipe)
    names, switchable = baked_lora_names(pipe), switchable_loras(pipe)
    baked = [i for (i, _w) in getattr(pipe, BAKED_SPECS_ATTR, ()) or ()]
    brought = getattr(pipe, ACCOUNTS_ATTR, {})
    held = [*baked, *switchable, *(spec["id"] for spec in specs)]
    ids = hidden_loras((i, brought.get(i)) for i in held)
    if ids:
        shown = [name for i, name in zip(baked, names) if i not in ids]
        # Last, so the others still line up with the specs the page selects for the next load.
        names = shown + [HIDDEN_LORA] * (len(names) - len(shown))
        specs = [spec for spec in specs if spec["id"] not in ids]
        files = {i: file for i, file in files.items() if i not in ids}
        switchable = [i for i in switchable if i not in ids]
    return {
        "baked_loras": names,
        "baked_lora_specs": specs,
        "baked_lora_files": files,
        "switchable_loras": switchable,
    }


def baked_lora_names(pipe: Any) -> list[str]:
    if pipe is None or not getattr(pipe, LORAS_BAKED_ATTR, False):
        return []
    names = []
    for entry in getattr(pipe, LORAS_ATTR, ()) or ():
        try:
            name = entry[0]
        except Exception:  # noqa: BLE001
            continue
        if name:
            names.append(str(name))
    return names


def _names_no_file(lora_id: str) -> bool:
    return "/" in lora_id and ":" not in lora_id


def _file_in_repo(path: str) -> str:
    where = _hub_cache_location(path)
    return where[3] if where else Path(str(path)).name


def baked_lora_files(pipe: Any) -> dict[str, str]:
    """The file Studio took from each repo that was named without one."""
    if not baked_lora_names(pipe):
        return {}
    applied = getattr(pipe, LORAS_ATTR, ()) or ()
    specs = getattr(pipe, BAKED_SPECS_ATTR, ()) or ()
    return {
        str(i): _file_in_repo(entry[1])
        for (i, _w), entry in zip(specs, applied)
        if _names_no_file(str(i))
    }


def held_loras(pipe: Any) -> list[str]:
    source = getattr(pipe, SIDE_BRANCH_SOURCE_ATTR, None)
    return [str(m[0]) for m in source[1]] if source else [s["id"] for s in baked_lora_specs(pipe)]


def baked_lora_specs(pipe: Any) -> list[dict]:
    if pipe is not None and getattr(pipe, SIDE_BRANCH_SOURCE_ATTR, None) is not None:
        return [{"id": i, "weight": w} for (i, w) in getattr(pipe, SIDE_BRANCH_SPECS_ATTR, ())]
    if pipe is None or not getattr(pipe, LORAS_BAKED_ATTR, False):
        return []
    return [{"id": i, "weight": w} for (i, w) in getattr(pipe, BAKED_SPECS_ATTR, ()) or ()]


LORA_FUSE_BAKED = "baked"
LORA_FUSE_SIDE_BRANCH = "side_branch"


def _has_side_branch(pipe: Any) -> bool:
    return any(
        getattr(getattr(pipe, name, None), SIDE_BRANCH_ATTR, 0) for name in _DENOISER_COMPONENTS
    )


def lora_fuse_status(pipe: Any) -> Optional[str]:
    try:
        if getattr(pipe, SIDE_BRANCH_SOURCE_ATTR, None) is not None:
            return LORA_FUSE_SIDE_BRANCH
        if not baked_lora_names(pipe):
            return None
        return LORA_FUSE_SIDE_BRANCH if _has_side_branch(pipe) else LORA_FUSE_BAKED
    except Exception:  # noqa: BLE001 -- status must never fail
        return None
