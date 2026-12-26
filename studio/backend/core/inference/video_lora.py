# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Load-time LoRA bake for the video backend: adapters merge into the dense bf16 denoiser before any
quantisation, compile or offload. LTX-2.x and Wan GGUFs keep them beside the packed weights (``video_gguf_lora``);
other GGUF, single-file and hosted-quantized loads are refused."""

from __future__ import annotations

import contextvars
import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Optional

# Shared with core/inference/diffusion.py so both backends describe a baked set the same way.
LORAS_ATTR = "_unsloth_loras"
LORAS_BAKED_ATTR = "_unsloth_loras_baked"
BAKED_SPECS_ATTR = "_unsloth_baked_lora_specs"

# Key prefixes a LoRA file may carry before the denoiser's module path (diffusers save_lora_weights, PEFT, kohya).
_PREFIXES = ("transformer.", "base_model.model.", "diffusion_model.", "model.diffusion_model.")
_A_SUFFIXES = (".lora_A.weight", ".lora_A.default.weight", ".lora_down.weight")
_B_SUFFIXES = (".lora_B.weight", ".lora_B.default.weight", ".lora_up.weight")
_DENOISER_COMPONENTS = frozenset({"transformer", "transformer_2", "transformer_ref"})
# Wan's original module names (the lightx2v / kohya adapters) -> diffusers WanTransformer3DModel's.
_WAN_NATIVE_MODULE = re.compile(
    r"^(blocks\.\d+\.)(self_attn|cross_attn|ffn)\.(q|k|v|o|k_img|v_img|0|2)$"
)
# musubi-tuner's default Wan format: lora_unet_blocks_N_self_attn_q; VideoX-Fun writes lora_unet__blocks_N_...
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


# MiniMax-H3 LoRAs in the community layout name the original modules: fused attn.qkv_proj, gated mlp.fc1, out_proj,
# fc2 and adaln_proj.linear. They map onto the diffusers denoiser by the row map its weight loader already uses.
_H3_FAMILY = "minimax-h3"
_H3_COMMUNITY_MODULE = re.compile(
    r"^(?:blocks\.\d+\.(?:attn\.(?:qkv_proj|out_proj)|mlp\.(?:fc1|fc2)|adaln_proj\.linear)"
    r"|token_refiner\.blocks\.\d+\.(?:attn\.(?:qkv_proj|out_proj)|mlp\.(?:fc1|fc2)))$"
)


_H3_COMMUNITY_RENAMES = (
    (".attn.out_proj", ".attn.to_out.0"),
    (".mlp.fc2", ".ff.net.2"),
)


# musubi-tuner's kohya names for the same modules: ``lora_unet_`` and the original path with every dot an underscore.
# H3's own names hold underscores too (qkv_proj, token_refiner, final_layer), so each layout is matched whole.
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
    """The original dotted H3 module path a kohya ``lora_unet_`` module name spells, else None."""
    if not module.startswith("lora_unet_"):
        return None
    flat = module[len("lora_unet_") :]
    for pattern, dotted in _H3_KOHYA_MODULES:
        if pattern.fullmatch(flat):
            return pattern.sub(dotted, flat)
    return None


# Raw H3 DiT reads fused qkv as [heads, 3, head_dim] (DiffSynth minimax_h3_dit.py); single-file repack as [3, heads, head_dim].
_H3_HEAD_DIM = 128


# LTX-2 / LTX-2.3 / LTX-2.5 LoRAs in the original ltx-core names (the Lightricks releases, ltx-trainer and most
# community trainers): the DiT renames of diffusers' LTX-2 LoRA converter, plus the text connector renames of its
# checkpoint converter (convert_ltx2_to_diffusers.py), which the LoRA converter lacks. Matched on the leading module.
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
# Module names bound for ``pipe.connectors`` (LTX2TextConnectors) carry this prefix; the rest adapt the denoiser.
LTX2_CONNECTORS = "connectors."


# Module names hold underscores too, so each kohya layout is matched whole.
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
    """LTX-2 / LTX-2.5 map the original module names and bake text connector LoRAs into ``pipe.connectors``;
    ``UNSLOTH_VIDEO_LTX2_LORA_KEYS=0`` keeps the denoiser-only diffusers names."""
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
    """The diffusers name of an LTX-2 LoRA module: ``connectors.<path>`` for the text connectors, else the denoiser
    path."""
    module = ltx2_kohya_module(module) or module
    if module.startswith(LTX2_CONNECTORS):
        return module
    for old, new in _LTX2_CONNECTOR_RENAMES.items():
        if module == old or module.startswith(old + "."):
            return LTX2_CONNECTORS + new + module[len(old) :]
    head, dot, rest = module.partition(".")
    return _LTX2_DIT_RENAMES.get(head, head) + dot + rest


def checked_lora_alpha(alpha: float, file: str, module: str) -> float:
    """Refuse a NaN, inf or non-positive alpha: merged into the dense weights, it would corrupt them silently."""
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
    """``[(diffusers module, B row slices or None)]`` for one community-layout H3 module with ``rows`` output rows:
    fused qkv splits by thirds into to_q / to_k / to_v, gated fc1 [gate; value] becomes ff.net.0.proj [value; gate].
    ``per_head_qkv``: qkv rows are per head (DiffSynth-Studio layout), not contiguous thirds."""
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
    """``[(diffusers module, B)]`` for a community-layout H3 module, else None; A is shared by every split."""
    if not _H3_COMMUNITY_MODULE.match(module):
        return None
    import torch

    return [
        (key, b if rows is None else torch.cat([b[s : s + n] for (s, n) in rows], dim = 0))
        for key, rows in h3_community_key_map(module, int(b.shape[0]), per_head_qkv)
    ]


def _diffusers_module_name(module: str) -> str:
    """Rename a Wan original (dotted or musubi-flattened) projection to diffusers; else unchanged."""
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
    """``[(id, weight), ...]`` from LoraSpec models, dicts or pairs; anything unrecognised is dropped."""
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
    """The specs that change the weights (weight != 0); empty means a plain load."""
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
    """Refusal reason or None, network-free; two-expert plus loras needs catalog high/low pair."""
    if fam is None:
        return None
    label = getattr(fam, "label", None) or getattr(fam, "name", None) or "this model"
    from . import video_gguf_lora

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
        # The side branch wraps nn.Linear layers only; the hosted fp8 denoiser becomes stored-fp8 native layers on
        # cards without an fp8 GEMM (Ampere), which it cannot adapt.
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
    """MiniMax-H3: an unset precision takes the hosted quantized denoiser. A baked LoRA pins the released one; the
    side branch leaves the codes untouched, so it keeps the hosted pick like a plain load."""
    if (
        has_active(loras)
        and not side_branch_enabled(fam)
        and getattr(fam, "modular_workflow", None)
        and _precision_unset(transformer_quant)
    ):
        return "none"
    return transformer_quant


# Layers the hosted pruned-modulation (curve form) MiniMax-H3 denoiser rebuilds with other shapes: every block's
# adaln_proj.linear and norm_out.linear take the 8-wide curve basis instead of the 2688-wide time embedding, and the
# time embedder / time_proj are replaced (video_minimax_h3_adaln.apply_h3_adaln_curve). Community names included.
_H3_CURVE_REPLACED = re.compile(
    r"(?:^|\.)(?:adaln_proj|norm_out|time_embedder|time_proj|time_embed)(?:\.|$)"
)


def h3_curve_replaced_target(files: Iterable[str]) -> Optional[str]:
    """The first module an H3 LoRA in ``files`` adapts that the hosted curve-form denoiser replaces, else None.
    Reads tensor names from the safetensors header only; an unreadable file is left for the load to report."""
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
    """The module names behind a LoRA file's tensor names, as the file spells them."""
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
    names = (h3_kohya_module(name) or name for name in _adapted_modules(keys))
    return next((name for name in names if _H3_CURVE_REPLACED.search(name)), None)


_LTX2_BLOCK = re.compile(rf"transformer_blocks\.\d+\.(?:{_LTX2_ATTN}|ff|audio_ff)\.")
_WAN_BLOCK = re.compile(r"blocks\.\d+\.(?:attn[12]|ffn)\.")


def _not_ltx2_module(keys: Iterable[str]) -> Optional[str]:
    """The first adapted layer that belongs to another model's blocks, else None."""
    for name in _adapted_modules(keys):
        module = ltx2_module_name(name)
        if module.startswith(LTX2_CONNECTORS) or _LTX2_BLOCK.match(module):
            continue
        if "blocks." in module or module.startswith("lora_"):
            return name
    return None


def _not_wan_module(keys: Iterable[str]) -> Optional[str]:
    """The first adapted layer that belongs to another model's blocks, else None."""
    for name in _adapted_modules(keys):
        module = _diffusers_module_name(name)
        if _WAN_BLOCK.match(module):
            continue
        if "blocks." in module or module.startswith("lora_"):
            return name
    return None


# A plan answers a click in the page, and huggingface_hub lists a repo without a time limit of its own.
_HUB_PLAN_SECONDS = 15.0
_HUB_PLAN_READERS = threading.BoundedSemaphore(8)


def _hub_curve_replaced_target(
    loras: Any,
    family: Optional[str],
    hf_token: Optional[str],
    find: Any = _curve_replaced_module,
) -> Optional[str]:
    """``h3_curve_replaced_target`` (``find``) of the files the load will fetch, read from their headers on the Hub (a
    cached copy may be older). Raises when a header cannot be read, or not in time."""
    from .diffusion_lora import lora_file_keys, lora_sources

    slots = _HUB_PLAN_READERS
    out: dict[str, Any] = {}

    def read() -> None:
        try:
            names = (
                find(lora_file_keys(source, hf_token))
                for source in lora_sources(loras, family = family, hf_token = hf_token)
            )
            out["target"] = next(filter(None, names), None)
        except Exception as exc:  # noqa: BLE001 - raised below, on the caller's thread
            out["error"] = exc
        finally:
            slots.release()

    deadline = time.monotonic() + _HUB_PLAN_SECONDS
    stalled = f"the Hub did not answer within {_HUB_PLAN_SECONDS:.0f} s"
    if not slots.acquire(timeout = _HUB_PLAN_SECONDS):
        raise TimeoutError(stalled)
    # Daemon: a stalled connection holds up neither the plan nor Studio's exit.
    context = contextvars.copy_context()
    reader = threading.Thread(target = context.run, args = (read,), name = "h3-lora-plan", daemon = True)
    try:
        reader.start()
    except BaseException:
        slots.release()
        raise
    reader.join(max(0.0, deadline - time.monotonic()))
    if "error" in out:
        raise out["error"]
    if "target" not in out:
        raise TimeoutError(stalled)
    return out["target"]


def refuse_other_model(fam: Any, loras: Any, hf_token: Optional[str]) -> None:
    """LTX-2.x and Wan: a LoRA whose header names another model's layers ends the load before anything is downloaded.
    A header that cannot be read is left to the load, which checks every layer again."""
    from .video_gguf_lora import WAN_FAMILIES

    family = getattr(fam, "name", None)
    if ltx2_lora_keys_enabled(family):
        finder = _not_ltx2_module
    elif family in WAN_FAMILIES:
        finder = _not_wan_module
    else:
        return
    try:
        layer = _hub_curve_replaced_target(active_specs(loras), family, hf_token, finder)
    except Exception:  # noqa: BLE001
        return
    if layer is not None:
        label = getattr(fam, "label", None) or family
        raise ValueError(
            f"This LoRA was trained for a different model: it changes {layer}, which {label} does not have. "
            f"Pick a LoRA made for {label}."
        )


def side_branch_transformer_quant(
    fam: Any, transformer_quant: Optional[str], resolved: Iterable[tuple]
) -> Optional[str]:
    """The side branch keeps an unset precision on the hosted int8 denoiser, whose pruned modulation and time embedder
    do not have the released shapes. A LoRA adapting those layers pins the released bf16 denoiser when the precision
    is unset, and is refused under an explicit 'int8'; attention / MLP LoRAs keep the hosted pick."""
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
) -> Optional[str]:
    """``side_branch_transformer_quant``, made before the denoiser shards are planned.

    ``local_files_only`` None: a download plan, which fetches no adapter and reads the Hub header of each instead. With
    no answer the cached copies decide; without those the targets are unknown, so an unset precision plans the released
    denoiser, which every target can ride on. True / False: a load, whose adapters are resolved here. One it cannot
    have ends it now, not after the denoiser's download."""
    if not (side_branch_enabled(fam) and getattr(fam, "modular_workflow", None)):
        return transformer_quant
    if not (
        _precision_unset(transformer_quant) or str(transformer_quant).strip().lower() == "int8"
    ):
        return transformer_quant
    planning = local_files_only is None
    family = getattr(fam, "name", None)
    hub_error: Optional[Exception] = None
    if planning:
        from .hub_reachability import offline_mode
        if not offline_mode():
            try:
                hit = _hub_curve_replaced_target(active_specs(loras), family, hf_token)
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
        )
    except Exception:
        if not planning:
            raise
        from .diffusion_lora import lora_refusal

        refusal = None if hub_error is None else lora_refusal(hub_error)
        if refusal is not None:
            raise refusal from hub_error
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
) -> tuple[tuple[str, str, float, Optional[str]], ...]:
    """``(name, path, weight, path_2)`` per active spec, resolved and family-gated like the Images load; a cache-only
    load resolves Hub adapters from the cache alone. ``expert_pair`` (a two-expert model): every spec must be a
    catalog pair, whose ``path_2`` adapts ``transformer_2``; elsewhere ``path_2`` is None."""
    from core.inference import diffusion_lora

    resolved = diffusion_lora.resolve_specs(
        [(i, w) for (i, w) in specs if w != 0],
        family = family,
        hf_token = hf_token,
        cancel_event = cancel_event,
        local_files_only = local_files_only,
    )
    bad = [r.id for r in resolved if r.fmt != "safetensors"]
    if bad:
        raise diffusion_lora.LoraSelectionError(
            f"GGUF LoRA adapters cannot be baked into a video model ({', '.join(bad)}); use a .safetensors adapter."
        )
    out: list[tuple[str, str, float]] = []
    seen: set[str] = set()
    for r in resolved:
        if bool(r.path_2) != expert_pair:
            raise diffusion_lora.LoraSelectionError(_pair_mismatch(r.id, expert_pair))
        name, n = r.alias, 1
        while name in seen:
            n += 1
            name = f"{r.alias}_{n}"
        seen.add(name)
        for path in filter(None, (r.path, r.path_2)):
            _fetch_hub_adapter_config(path, hf_token, local_files_only)
            unsupported = _unbakeable_feature(path)
            if unsupported:
                raise diffusion_lora.LoraSelectionError(
                    f"'{r.id}' is a {unsupported} adapter; video loads bake plain LoRA deltas into the weights only, so "
                    "it would merge wrong. Use a plain LoRA adapter."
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
    """A curated two-expert pair (only the in-memory catalog holds pairs; anything else resolves to one file)."""
    from core.inference import diffusion_lora
    return any(e.id == lora_id and e.weight_name_2 for e in diffusion_lora._CURATED)


def recommended_scheduler(pipe: Any) -> dict:
    """Scheduler overrides the baked step-distilled adapter wants (lists kept); {} when none."""
    from core.inference import diffusion_lora

    rows = diffusion_lora.recommended_scheduler(
        i for (i, _w) in getattr(pipe, BAKED_SPECS_ATTR, ()) or ()
    )
    return {k: list(v) if isinstance(v, tuple) else v for k, v in rows}


def recommended_params(pipe: Any) -> Optional[tuple[int, float]]:
    """``(steps, guidance)`` a baked step-distilled adapter asks for (its catalog preset), else None."""
    from core.inference import diffusion_lora
    return diffusion_lora.recommended_params(
        i for (i, _w) in getattr(pipe, BAKED_SPECS_ATTR, ()) or ()
    )


def _unbakeable_feature(path: str) -> Optional[str]:
    """What a plain ``scale * B @ A`` weight bake cannot reproduce: DoRA's learned per-weight magnitude, a trained
    lora_B bias (PEFT lora_bias), transposed fan_in_fan_out factors, or full-weight tensors beside the factors. None
    for a plain adapter."""
    meta = _file_metadata(path)
    if meta.get("use_dora"):
        return "DoRA"
    if meta.get("lora_bias"):
        return "LoRA-bias"
    try:
        from safetensors import safe_open
        with safe_open(str(path), framework = "pt", device = "cpu") as f:
            keys = list(f.keys())
    except Exception:  # noqa: BLE001 - unreadable here fails later with its own error
        return None
    if any("lora_magnitude_vector" in k or k.endswith(".dora_scale") for k in keys):
        return "DoRA"
    if any(k.endswith((".lora_B.bias", ".lora_B.default.bias", ".lora_up.bias")) for k in keys):
        return "LoRA-bias"
    if meta.get("fan_in_fan_out"):
        return "fan_in_fan_out"
    # Anything but A / B / alpha (modules_to_save copies, .diff / .diff_b full deltas) would be skipped by the bake.
    known = _A_SUFFIXES + _B_SUFFIXES + (".alpha",)
    if any(not k.endswith(known) for k in keys):
        return "full-weight (modules_to_save or diff)"
    return None


def _hub_cache_location(path: str) -> Optional[tuple[str, str, str, str]]:
    """``(cache_dir, repo_id, revision, file in repo)`` for a file inside a Hugging Face cache snapshot, else None."""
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
    """A Hub PEFT adapter may keep lora_alpha / rsLoRA only in adapter_config.json beside the weights; the resolver
    downloads the weights alone, so fetch the config too (same revision, cache-only when asked). Absent: no-op."""
    if Path(str(path)).with_name("adapter_config.json").is_file():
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
            folder + "adapter_config.json",
            revision = revision,
            token = hf_token,
            cache_dir = cache_dir,
            local_files_only = local_files_only,
        )
    except Exception:  # noqa: BLE001 - no config in the repo (or offline): the file's own metadata decides
        pass


def _file_metadata(path: str) -> dict:
    """The adapter config a file carries (diffusers ``lora_adapter_metadata``, ``transformer.`` stripped), else a
    PEFT ``adapter_config.json`` beside it, else ``{}``."""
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
    """``(rank, alpha)`` from the Studio trainer's ``<stem>.json``: LTX-2 adapters are saved without adapter
    metadata, so this is the only record of an alpha that differs from the rank."""
    try:
        data = json.loads(Path(str(path)).with_suffix(".json").read_text(encoding = "utf-8"))
        rank, alpha = int(data["lora_rank"]), float(data["lora_alpha"])
    except Exception:  # noqa: BLE001 - absent or foreign sidecar
        return None
    return (rank, alpha) if rank > 0 and alpha > 0 else None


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
    """``{module path: [(A, B, scale * weight), ...]}`` for ``[(path, weight), ...]`` diffusers / PEFT LoRA files.
    Scale is ``lora_alpha / r`` from the file's adapter config (``/ sqrt(r)`` under rsLoRA), else from ``.alpha``
    keys, else from the Studio trainer sidecar, else 1 (alpha = r, as diffusers reads such a file). ``family``
    ``minimax-h3`` also maps the community layout (fused qkv, gated fc1, and its kohya ``lora_unet_`` spelling) onto the
    diffusers module names; ``ltx-2`` / ``ltx-2.5`` map the original ltx-core names (``ltx2_module_name``)."""
    from safetensors.torch import load_file

    out: dict = {}
    ltx2 = ltx2_lora_keys_enabled(family)
    for path, weight in files:
        if not float(weight) and not keep_zero:
            continue
        state = load_file(str(path))
        meta = _file_metadata(str(path))
        sidecar = None if meta else _studio_sidecar_alpha(str(path))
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
    """``module``'s parameters once every delta in ``deltas`` matches a dense float Linear weight of its shape; a
    missing, quantized or mis-shaped layer raises ValueError."""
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
        # the layers exist but keep quantized codes (e.g. a ModelOpt FP8 runtime) rather than a float weight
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
    """Merges LoRA deltas into dense Linear weights in place and returns the layer count; a missing
    or non-float layer raises ValueError with nothing merged (no silent partial bake). ``connectors``: the LTX-2
    ``pipe.connectors``, which takes the ``connectors.`` deltas (without it they are refused as missing layers).
    ``packed``: ``module`` holds GGUF weights, so its part stays beside them (``video_gguf_lora``)."""
    import torch

    from .lora_rounding import round_merged

    # 16-bit factors as stored (the merge casts per layer): an fp32 copy of a multi-GB distilled LoRA would
    # double its host footprint.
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
    # Every target is checked before any weight changes.
    if packed:
        from . import video_gguf_lora

        beside = targets.pop(0)[2]
        video_gguf_lora.check(module, beside, label)
        del deltas  # attach_ frees each layer's factors as it goes
    checked = [(mod, part, _checked_params(mod, part, lab)) for mod, lab, part in targets]
    if packed:
        video_gguf_lora.attach_(module, beside)
    fresh = bake_fresh_host_weights_enabled()
    with torch.no_grad():
        for mod, part, params in checked:
            for m, terms in part.items():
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
                # Read by every cache writer keyed on the base's shards: a merged build must never be served as the base.
                setattr(mod, LORAS_BAKED_ATTR, True)
    return adapted


SIDE_BRANCH_ENV = "UNSLOTH_VIDEO_LORA_SIDE_BRANCH"
SIDE_BRANCH_ADAPTER = "unsloth_video_lora"
SIDE_BRANCH_ATTR = "_unsloth_lora_side_branch"
# Zero strengths included, unlike BAKED_SPECS_ATTR.
SIDE_BRANCH_SPECS_ATTR = "_unsloth_side_branch_specs"


def side_branch_enabled(fam: Any = None) -> bool:
    """MiniMax-H3 keeps LoRAs as an unmerged low-rank branch rather than a bf16 bake, whose nearest rounding drops most
    of a LoRA's per-weight update; ``UNSLOTH_VIDEO_LORA_SIDE_BRANCH=0`` restores the bake."""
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

    modules = dict(module.named_modules())
    deltas = {}
    for m, terms in read_deltas(files, family = family, **read).items():
        layer = modules.get(m)
        # a small-M int8 layer sits inside a row-padding wrapper (diffusion_quant_pad.PadToMinM): adapt its Linear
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
        # native int8 (hosted W8A8 read on RDNA) adapts like the torchao int8 Linear; native fp8 stays refused
        native = is_native_linear(layer) and getattr(layer, "scheme", None) == NATIVE_INT8
        if not isinstance(layer, torch.nn.Linear) and not native:
            raise ValueError(f"The {label} layer {m} is a {type(layer).__name__}, not a Linear.")
        want = (int(layer.out_features), int(layer.in_features))
        for a, b, _scale in terms:
            got = (int(b.shape[0]), int(a.shape[1]))
            if got != want or b.shape[1] != a.shape[0]:
                raise ValueError(f"LoRA for {m} is {got}, the {label} layer is {want}")
    return deltas


def _stacked_b(terms: Iterable[tuple]) -> Any:
    import torch
    return torch.cat([b.float() * float(scale) for _a, b, scale in terms], dim = 1)


def _side_branch_factors(
    module: Any, files: Iterable[tuple[str, float]], *, label: str, family: Optional[str]
) -> dict:
    import torch
    return {
        m: (torch.cat([t[0].float() for t in terms], dim = 0), _stacked_b(terms))
        for m, terms in _side_branch_deltas(module, files, label = label, family = family).items()
    }


def attach_side_branch_(
    module: Any,
    files: Iterable[tuple[str, float]],
    *,
    label: str = "denoiser",
    family: Optional[str] = None,
    dtype: Any = None,
) -> int:
    """Attach every LoRA in ``files`` to ``module`` as one unmerged PEFT LoRA layer per adapted Linear: the forward is
    ``base(x) + (x @ A.T) @ B.T`` with ``A`` the adapters' factors stacked along the rank and ``B`` carrying each
    file's ``scale * weight``, so the base weights (bf16 or hosted int8 codes) are never rewritten and the update is
    never rounded into them. Validates every layer first; returns the number of adapted layers."""
    import torch
    from peft import LoraConfig, inject_adapter_in_model

    from .diffusion_int8_gemm import resolve_peft_forward
    from .diffusion_lora_files import _native_layers_as_linears
    from .diffusion_native_quant import is_native_linear

    factors = _side_branch_factors(module, files, label = label, family = family)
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
    # Plain lora.Linear for every target: PEFT would hand a torchao (hosted int8) weight to TorchaoLoraLinear, whose
    # merge requantizes the codes; the side branch never merges, so the base stays any Linear's own forward.
    from peft.tuners.lora.layer import Linear as LoraLinear

    config._register_custom_module({torch.nn.Linear: LoraLinear})
    # A native int8 Linear (RDNA) rebuilds its whole weight on every `.weight` read, and PEFT reads it about 20 times
    # per layer (20 minutes for MiniMax-H3 on gfx1151): one-element stand-ins answer instead.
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
            la.weight = torch.nn.Parameter(a.to(target).contiguous(), requires_grad = False)
            lb.weight = torch.nn.Parameter(b.to(target).contiguous(), requires_grad = False)
    # Before any trace, which cannot import PEFT: unresolved, compiled code never looks through a LoRA that is off.
    resolve_peft_forward()
    module.requires_grad_(False)
    setattr(module, SIDE_BRANCH_ATTR, len(factors))
    # Read by every cache writer keyed on the base's shards: an adapted denoiser must never be served as the base.
    setattr(module, LORAS_BAKED_ATTR, True)
    return len(factors)


STRENGTH_IN_PLACE_ENV = "UNSLOTH_VIDEO_LORA_STRENGTH_IN_PLACE"
# 0: taking a LoRA out loads the model again, and one at 0 is still computed
OFF_IN_PLACE_ENV = "UNSLOTH_VIDEO_LORA_OFF_IN_PLACE"
# (what the load asked for, ((id, path, size, time), ...) in stacking order)
SIDE_BRANCH_SOURCE_ATTR = "_unsloth_side_branch_source"
SWITCHABLE_ATTR = "_unsloth_switchable_loras"
# True: a load without the LoRAs runs another, faster build, so leaving one out loads the model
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
        # Wan 2.2 A14B: the pair's other half sits on the second expert. A distill LoRA also set the sampler.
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
    """The strength of every LoRA the resident build holds, 0 for one ``loras`` leaves out; None when it names another
    one or another order."""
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
    """The LoRAs, in stacking order, that a load may leave out and bring back without a reload."""
    if not (strength_in_place(pipe) and lora_off_in_place(pipe)):
        return []
    held = getattr(pipe, SWITCHABLE_ATTR, None)
    if held is None:
        marks = getattr(pipe, SIDE_BRANCH_SOURCE_ATTR)[1]
        pinned = h3_curve_replaced_target(m[1] for m in marks) is not None
        held = [] if pinned else [m[0] for m in marks]
        setattr(pipe, SWITCHABLE_ATTR, held)  # the files are read once, not per status call
    return list(held)


def names_side_branch(pipe: Any, loras: Any) -> bool:
    return side_branch_strengths(pipe, loras) is not None


def strength_change_files(
    pipe: Any, request: Optional[tuple], loras: Any, baked: tuple
) -> Optional[list[tuple[str, float]]]:
    """``[(path, new strength), ...]`` when the resident build only needs other strengths, else None. ``baked``: the
    adapters above 0 as this load resolved them."""
    strengths = side_branch_strengths(pipe, loras)
    specs = normalize_specs(loras)
    if strengths is None or specs == getattr(pipe, SIDE_BRANCH_SPECS_ATTR, None):
        return None
    source = getattr(pipe, SIDE_BRANCH_SOURCE_ATTR)
    paths = [mark[1] for mark in source[1]]
    if [str(e[1]) for e in baked] != [p for p, w in zip(paths, strengths) if w != 0]:
        return None
    named = {i for i, _w in specs}
    # A LoRA on the modulation runs on the released 16-bit denoiser; without it a load takes the hosted INT8 one.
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
    """Rewrite each copy of every ``B`` as the attach builds it; not during a render; raises before any write."""
    import torch

    from .diffusion_memory import _BG_PIN_ATTR, _KEEP_ATTR, TOP_GROUP_HOST_ATTR, _offload_groups
    from .diffusion_offload_prefetch import module_prefetcher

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
    kept = getattr(module, "__dict__", {}).get(_KEEP_ATTR) or {}
    pinner = kept.get("pinner") and kept["pinner"]()
    if pinner is not None:
        pinner.wait(module)
    groups = _offload_groups(module)
    for group in groups:
        # A pin in progress copies the old values: let it finish.
        wait = getattr(getattr(group, _BG_PIN_ATTR, None), "wait", None)
        if callable(wait):
            wait(group)
    prefetcher = module_prefetcher(module)
    if prefetcher is not None:
        prefetcher.drop_carried()
    held = [
        getattr(group, name, None) or {}
        for group in groups
        for name in ("cpu_param_dict", TOP_GROUP_HOST_ATTR)
    ]
    # Whole-module offload goes back to these unless it sees the card's copy change, which a write below hides from it.
    whole = kept.get("host") or {}
    held.append({p: whole[name] for name, p in (kept.get("owner") or {}).items() if name in whole})
    swapped = getattr(module, "_unsloth_pinned_swap", None) or {}
    # Inference mode: a host copy rebuilt during a render is an inference tensor, read-only outside it.
    with torch.inference_mode():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        for layer, weight, terms in writes:
            if hasattr(type(layer), "idle"):
                layer.idle = not any(float(scale) for _a, _b, scale in terms)
            b = _stacked_b(terms).to(weight.dtype)
            copies = [weight.data, swapped.get(id(weight)), *(cpu.get(weight) for cpu in held)]
            for copy in {t.data_ptr(): t for t in copies if t is not None}.values():
                copy.copy_(b)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    return len(writes)


def skip_side_branch_(module: Any, *, off: bool) -> bool:
    """Skip the branch (PEFT's ``_disable_adapters``) or compute it again; True when that changed. Dynamo guards on the
    flag, so each of the two is compiled once."""
    changed = False
    for layer in module.modules():
        # Its own flag: a padding wrapper (PadToMinM) hands out the attributes of the LoRA layer inside it.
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
