# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Checkpoint parts from the header alone (no torch, no weight bytes); same-arch variants share
keys, so the file name decides"""

from __future__ import annotations

import json
import os
import re
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from utils.gguf_dims import drop_padded_dims
from utils.paths.path_utils import left_unread_in_a_list

ROLE_DIT = "dit"
ROLE_TEXT_ENCODER = "text_encoder"
ROLE_VAE = "vae"
ROLE_LORA = "lora"
ROLE_CONTROLNET = "controlnet"
ROLE_UNKNOWN = "unknown"

PAGE_IMAGE = "image"
PAGE_VIDEO = "video"

NON_DIT_ROLES = frozenset({ROLE_TEXT_ENCODER, ROLE_VAE, ROLE_LORA, ROLE_CONTROLNET})

SAME_ARCH_VARIANTS: dict[str, frozenset[str]] = {
    "flux.1": frozenset({"flux.1", "flux.1-kontext"}),
    "qwen-image": frozenset({"qwen-image", "qwen-image-edit"}),
    "qwen-image-edit": frozenset({"qwen-image-edit"}),
    "hunyuanvideo-1.5": frozenset({"hunyuanvideo-1.5", "hunyuanvideo-1.5-720p"}),
    # A name naming neither keeps the header's A14B answer.
    "wan2.2-t2v-a14b": frozenset({"wan2.2-t2v-a14b", "wan2.1-t2v-14b"}),
}


from .video_families import (
    HV15_UPSCALER_REFUSAL,
    LTX2_AUDIO_ONLY_REFUSAL,
    OVI_REFUSAL,
    _FAMILIES as _VIDEO_REGISTRY,
)

# Every video registry name; the registries are torch-free.
_VIDEO_FAMILIES = frozenset(fam.name for fam in _VIDEO_REGISTRY)

_MAX_SAFETENSORS_HEADER = 128 * 1024 * 1024


@dataclass(frozen = True)
class CheckpointInfo:
    role: str
    family: Optional[str] = None
    page: Optional[str] = None
    what: str = ""  # e.g. "a VAE", used in refusals
    layout: str = ""
    variant: Optional[str] = None  # flux.1-schnell vs flux.1-dev
    # denoiser + text encoder(s) + VAE in one file (an SDXL checkpoint, or its stable-diffusion.cpp GGUF)
    whole_pipeline: bool = False
    hint: str = ""
    refusal: str = ""


CHROMA_RADIANCE = "a Chroma1-Radiance (pixel-space) diffusion transformer (not supported)"
FLUX1_FILL = "a FLUX.1 Fill/Depth/Canny-style diffusion transformer (not supported)"
WAN_OF_ANOTHER_SIZE = "a Wan diffusion transformer of an unsupported size"
TELA_FILE = "a model file made for the program tela, in a format of its own"
TELA_HINT = "Pick an INT8, FP8, W4A8 or W4A4 ConvRot file of this model instead."


def family_page(family: Optional[str]) -> Optional[str]:
    if not family:
        return None
    return PAGE_VIDEO if family in _VIDEO_FAMILIES else PAGE_IMAGE


def _read_safetensors_header(path: str) -> Optional[tuple[dict[str, list[int]], dict]]:
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) < 8:
            return None
        (n,) = struct.unpack("<Q", head)
        if n < 2 or n > _MAX_SAFETENSORS_HEADER:
            return None
        raw = f.read(n)
    if len(raw) < n:
        return None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None
    if not isinstance(payload, dict):
        return None
    meta = payload.pop("__metadata__", None)
    shapes: dict[str, list[int]] = {}
    for key, entry in payload.items():
        shape = entry.get("shape") if isinstance(entry, dict) else None
        shapes[str(key)] = [int(d) for d in shape] if isinstance(shape, list) else []
    return shapes, (meta if isinstance(meta, dict) else {})


COMFY_GGUF_QUANT_PREFIX = "comfy.gguf.quant."


def gguf_comfy_quant_declared(path: Optional[str]) -> bool:
    """stable-diffusion.cpp ignores ComfyUI per-layer quant formats in a GGUF and aborts on the scale shapes."""
    from utils.models.gguf_metadata import iter_gguf_kv, read_gguf_counts
    try:
        with open(str(path), "rb") as f:
            _, n_kv = read_gguf_counts(f)
            return any(key.startswith(COMFY_GGUF_QUANT_PREFIX) for key, _ in iter_gguf_kv(f, n_kv))
    except (OSError, ValueError):
        return False


def sd_cpp_gguf_refusal(path: Optional[str]) -> Optional[str]:
    if not path or not str(path).lower().endswith(".gguf") or not gguf_comfy_quant_declared(path):
        return None
    return (
        f"{Path(str(path)).name} is a ComfyUI-quantized GGUF (per-layer int8 ConvRot weights), which the native "
        "stable-diffusion.cpp engine cannot run. Pick a standard GGUF quant from the same repo (for example "
        "Q4_K_M, Q6_K or Q8_0)."
    )


def _read_gguf_header(path: str) -> Optional[tuple[dict[str, list[int]], dict]]:
    from utils.models.gguf_metadata import (
        iter_gguf_kv,
        iter_gguf_tensors,
        read_gguf_counts,
        read_gguf_string,
    )

    meta: dict[str, str] = {}
    shapes: dict[str, tuple] = {}
    with open(path, "rb") as f:
        try:
            n_tensors, n_kv = read_gguf_counts(f)
            for key, vtype in iter_gguf_kv(f, n_kv):
                if vtype == 8 and key == "general.architecture":
                    meta[key] = read_gguf_string(f).decode("utf-8", "replace")
        except ValueError:
            return None
        try:
            for name, shape, _type in iter_gguf_tensors(f, n_tensors):
                shapes[name.decode("utf-8", "replace")] = shape
        except ValueError:
            pass  # a truncated table still classifies on what was read
    dims = drop_padded_dims(shapes.values())
    return {name: list(reversed(shape)) for name, shape in zip(shapes, dims)}, meta


_DIT_PREFIXES = (
    "model.diffusion_model.",
    "diffusion_model.",
    "model.model.",
    "model.",
    "transformer.",
    # Anima (Cosmos-Predict2 reference checkpoints).
    "net.",
    "",
)

# Not cond_stage_model: older sd.cpp converts keep SDXL's second encoder there, which diffusers misreads.
_BUNDLED_TEXT_ENCODER_TOPS = frozenset({"conditioner", "text_encoders"})
_BUNDLED_VAE_TOPS = frozenset({"first_stage_model", "vae"})

_LORA_RE = re.compile(
    r"(?:^|\.)(?:lora_[AB]|lora_down|lora_up|lora\.(?:up|down)|lokr_w\d|hada_w\d_[ab])(?:\.|$)|^lora_unet_|^lora_te\d?_"
)


def _strip(shapes: dict[str, list[int]], prefix: str) -> dict[str, list[int]]:
    if not prefix:
        return shapes
    n = len(prefix)
    return {k[n:]: v for k, v in shapes.items() if k.startswith(prefix)}


def _tops(keys) -> set[str]:
    return {k.split(".", 1)[0] for k in keys}


def _dim(
    shapes: dict[str, list[int]],
    key: str,
    axis: int = 0,
) -> Optional[int]:
    shape = shapes.get(key)
    if not shape or len(shape) <= axis:
        return None
    return shape[axis]


def _any(keys, pattern: str) -> bool:
    rx = re.compile(pattern)
    return any(rx.search(k) for k in keys)


LTX25_VARIANT = "ltx-2.5"


def is_ltx25_dit_keys(keys) -> bool:
    """LTX-2.5 DiT: keyframe position embedding, or block 0 video FFN without bias (every 2.0 / 2.3 file has it)."""
    names = set(keys)
    if "keyframes_abs_pos_embedding" in names:
        return True
    ff = "transformer_blocks.0.ff.net.0.proj"
    has_weight = any(k == f"{ff}.weight" or k.startswith(f"{ff}.weight") for k in names)
    return has_weight and f"{ff}.bias" not in names


def _dit(
    family: Optional[str],
    what: str,
    layout: str,
    refusal: str = "",
) -> CheckpointInfo:
    return CheckpointInfo(ROLE_DIT, family, family_page(family), what, layout, refusal = refusal)


def _match_dit(s: dict[str, list[int]], gguf: bool = False) -> Optional[CheckpointInfo]:
    """Most specific signature first."""
    keys = s.keys()
    tops = _tops(keys)

    if {"early_stream_modulations", "txt_mode_blocks"} <= tops:
        distilled = bool(tops & {"ref_time_in", "target_timestep_embedder"})
        return _dit(
            "flux.3-klein" if distilled else "flux.3-klein-base",
            f"a FLUX.3 Klein {'' if distilled else 'Base '}diffusion transformer",
            "comfy" if "emb_in" in tops else "diffusers",
        )

    if "single_stream_modulation" in tops and "double_stream_modulation_img" in tops:
        layout = "diffusers" if "x_embedder" in tops else "comfy"
        width = _dim(s, "img_in.weight") or _dim(s, "x_embedder.weight")
        if width == 6144 or "guidance_in" in tops:
            return _dit("flux.2-dev", "a FLUX.2 [dev] diffusion transformer", layout)
        return _dit("flux.2-klein", "a FLUX.2 [klein] diffusion transformer", layout)

    if "distilled_guidance_layer" in tops and (
        {"double_blocks", "single_blocks"} <= tops
        or {"transformer_blocks", "single_transformer_blocks"} <= tops
    ):
        layout = "diffusers" if "transformer_blocks" in tops else "comfy"
        if any(t.startswith("nerf") for t in tops):
            return _dit(None, CHROMA_RADIANCE, layout)
        return _dit("chroma", "a Chroma diffusion transformer", layout)

    if "double_blocks" in tops and "single_blocks" in tops and "vector_in" in tops:
        if "img_in.proj.weight" in s:
            return _dit(
                None, "a HunyuanVideo 1.0 video diffusion transformer (not supported)", "comfy"
            )
        in_ch = _dim(s, "img_in.weight", 1)
        if in_ch not in (None, 64):
            return _dit(None, FLUX1_FILL, "comfy")
        info = _dit("flux.1", "a FLUX.1 diffusion transformer", "comfy")
        # schnell is the only FLUX.1 without guidance_in
        return CheckpointInfo(
            **{
                **info.__dict__,
                "variant": "flux.1-dev" if "guidance_in" in tops else "flux.1-schnell",
            }
        )

    if {"double_blocks", "single_blocks"} <= tops and _dim(s, "img_in.proj.weight", 1) == 128:
        return _dit(None, "a HunyuanImage-2.1 refiner (not supported)", "comfy")

    if "byt5_in" in tops and "double_blocks" in tops:
        if "single_blocks" in tops:
            return _dit("hunyuanimage-2.1", "a HunyuanImage-2.1 diffusion transformer", "comfy")
        if _dim(s, "img_in.proj.weight", 1) == 98:
            return _dit(
                None,
                "a HunyuanVideo-1.5 video upscaler (not supported)",
                "comfy",
                HV15_UPSCALER_REFUSAL,
            )
        if "cond_special_token_embedding" in tops:
            return _dit(None, "a Capybara video diffusion transformer (not supported)", "comfy")
        return _dit("hunyuanvideo-1.5", "a HunyuanVideo-1.5 diffusion transformer", "comfy")

    if tops == {"redux_down", "redux_up"}:
        return _dit(None, "a FLUX.1 Redux adapter (not supported)", "comfy")

    if "double_stream_blocks" in tops and "single_stream_blocks" in tops:
        return _dit("hidream-i1", "a HiDream-I1 diffusion transformer", "comfy")

    if "noise_refiner" in tops and "context_refiner" in tops and "layers" in tops:
        if "cap_pad_token" in tops or "all_x_embedder" in tops or "x_pad_token" in tops:
            # stable-diffusion.cpp draws with a TwinFlow GGUF as with any Z-Image one.
            if "t_embedder_2" in tops and not gguf:
                return _dit(
                    None, "a TwinFlow Z-Image diffusion transformer (not supported)", "diffusers"
                )
            return _dit(
                "z-image",
                "a Z-Image diffusion transformer",
                "diffusers" if "all_x_embedder" in tops else "comfy",
            )
        return _dit(
            "lumina-2",
            "a Lumina-Image-2.0 diffusion transformer",
            "diffusers" if "time_caption_embed" in tops else "comfy",
        )

    if {
        "layers",
        "text_embedder",
        "shared_block_modulation",
        "video_embedder",
        "video_head_modulation",
    } <= tops:
        return _dit("moss-image", "a MOSS-Image diffusion transformer", "comfy")

    if {"embed_image_indicator", "llm_cond_proj", "adaln_proj", "layers"} <= tops:
        newer = "ref_latent_proj" in tops
        return _dit(
            "ideogram-4.6" if newer else "ideogram-4",
            f"an Ideogram {'4.6' if newer else '4'} diffusion transformer",
            "diffusers" if "layers.0.attention.to_q.weight" in s else "comfy",
        )

    if {"blocks", "llm_adapter", "x_embedder", "t_embedder", "final_layer"} <= tops:
        if "anima_v2_connector" in tops:
            return _dit(None, "an Anima v2 diffusion transformer (not supported)", "comfy")
        return _dit("anima", "an Anima diffusion transformer", "comfy")

    if {"txtfusion", "tmlp", "first"} <= tops:
        return _dit("krea-2", "a Krea-2 diffusion transformer", "comfy")
    if {"text_fusion", "time_mod_proj", "transformer_blocks"} <= tops:
        return _dit("krea-2", "a Krea-2 diffusion transformer", "diffusers")

    if "token_refiner" in tops and (
        {"video_patch_proj", "audio_patch_proj"} <= tops or "audio_proj_in" in tops
    ):
        if "endpoint_time_embedder" in tops:
            return _dit(None, "a HyperFlow-H3-Flash diffusion transformer (not supported)", "comfy")
        # MiniMax-H3 has 50 blocks, this one 42.
        if "blocks.41.norm1.weight" in s and "blocks.42.norm1.weight" not in s:
            return _dit(None, "a MiniMax-H3-Tiny diffusion transformer (not supported)", "comfy")
        return _dit(
            "minimax-h3",
            "a MiniMax-H3 audio-video diffusion transformer",
            "comfy" if "video_patch_proj" in tops else "diffusers",
        )
    if {"token_refiner", "video_patch_proj", "condition_proj"} <= tops:
        return _dit("minimax-h3-image", "a MiniMax-H3-Image diffusion transformer", "comfy")

    if "transformer_blocks" in tops and (
        "audio_adaln_single" in tops
        or "av_ca_a2v_gate_adaln_single" in tops
        or "av_cross_attn_audio_scale_shift" in tops
        or "audio_caption_projection" in tops
    ):
        if not tops & {"patchify_proj", "proj_in"}:
            return _dit(
                None,
                "the audio half of an LTX-2 transformer (not supported)",
                "comfy",
                LTX2_AUDIO_ONLY_REFUSAL,
            )
        if is_ltx25_dit_keys(keys):
            # Its own family: the LTX-2 assembly cannot build this DiT (no FFN bias), so the name never routes it there.
            return CheckpointInfo(
                ROLE_DIT,
                LTX25_VARIANT,
                family_page(LTX25_VARIANT),
                "an LTX-2.5 audio-video diffusion transformer",
                "diffusers" if "proj_in" in tops else "comfy",
                LTX25_VARIANT,
            )
        return _dit(
            "ltx-2",
            "an LTX-2 audio-video diffusion transformer",
            "diffusers" if "proj_in" in tops else "comfy",
        )
    if "patchify_proj" in tops and "transformer_blocks" in tops:
        return _dit(None, "an LTX-Video (v0.9) diffusion transformer (not supported)", "comfy")

    if (
        tops == {"velocity_model"}
        and any(k.startswith("velocity_model.transformer_blocks.0.audio_attn1.") for k in keys)
        and not any(k.startswith("velocity_model.transformer_blocks.0.attn1.") for k in keys)
    ):
        return _dit(
            None,
            "the audio half of an LTX-2 transformer (not supported)",
            "comfy",
            LTX2_AUDIO_ONLY_REFUSAL,
        )

    if (
        "video_model" in tops
        and "audio_model" in tops
        and "video_model.patch_embedding.weight" in s
    ) or (
        tops == {"audio_model"}
        and any(k.startswith("audio_model.blocks.0.cross_attn.") and "_fusion." in k for k in keys)
    ):
        return _dit(
            None,
            "an Ovi audio-video diffusion transformer (not supported)",
            "comfy",
            OVI_REFUSAL,
        )

    if (
        "patch_embedding" in tops
        and "blocks" in tops
        and ("head" in tops or "condition_embedder" in tops)
    ):
        layout = "diffusers" if "condition_embedder" in tops else "comfy"
        pe = s.get("patch_embedding.weight") or []
        width = pe[0] if pe else None
        in_ch = pe[1] if len(pe) > 1 else None
        bias = s.get("patch_embedding.bias") or []
        if len(pe) == 4 and len(bias) == 1 and bias[0] and pe[0] % bias[0] == 0:
            # sd.cpp's converter folds the five dimensions into ggml's four: [width * channels, t, h, w].
            width, in_ch = bias[0], pe[0] // bias[0]
        if "spark_ref_proj" in tops:
            return _dit(None, "a TaoMate-FVSR diffusion transformer (not supported)", layout)
        if tops & {"casual_audio_encoder", "audio_injector"}:
            return _dit(
                None, "a Wan S2V (speech-to-video) diffusion transformer (not supported)", layout
            )
        if any(k.startswith(("vace_", "motion_encoder", "face_")) for k in tops):
            return _dit(None, "a Wan VACE/Animate diffusion transformer (not supported)", layout)
        if "audio_model" in tops or any(
            k.startswith("blocks.0.cross_attn.") and "_fusion." in k for k in keys
        ):
            return _dit(
                None,
                "an Ovi audio-video diffusion transformer (not supported)",
                layout,
                OVI_REFUSAL,
            )
        if in_ch == 48 and width == 3072:
            return _dit("wan2.2-ti2v-5b", "a Wan2.2 TI2V-5B diffusion transformer", layout)
        if in_ch == 16 and width == 5120:
            return _dit(
                "wan2.2-t2v-a14b",
                "a Wan 14B text-to-video diffusion transformer (Wan2.1 T2V-14B or one Wan2.2 A14B expert)",
                layout,
            )
        if in_ch == 16 and width == 1536:
            return _dit("wan2.1-t2v-1.3b", "a Wan2.1 T2V-1.3B diffusion transformer", layout)
        if in_ch == 36:
            return _dit(
                None,
                "a Wan image-to-video diffusion transformer (not supported yet: image-to-video is coming)",
                layout,
            )
        return _dit(None, WAN_OF_ANOTHER_SIZE, layout)

    if (
        "transformer_blocks" in tops
        and ("cond_type_embed" in tops or "image_embedder" in tops)
        and ("context_embedder_2" in tops or "x_embedder" in tops)
    ):
        if _dim(s, "x_embedder.proj.weight", 1) == 98:
            return _dit(
                None,
                "a HunyuanVideo-1.5 video upscaler (not supported)",
                "diffusers",
                HV15_UPSCALER_REFUSAL,
            )
        return _dit("hunyuanvideo-1.5", "a HunyuanVideo-1.5 diffusion transformer", "diffusers")
    if {
        "transformer_blocks",
        "single_transformer_blocks",
        "x_embedder",
        "context_embedder",
    } <= tops and ("time_guidance_embed" in tops or "context_embedder_2" in tops):
        return _dit("hunyuanimage-2.1", "a HunyuanImage-2.1 diffusion transformer", "diffusers")

    if "transformer_blocks" in tops and "img_in" in tops and "txt_in" in tops:
        if "txt_norm" in tops:
            if "time_text_embed.addition_t_embedding.weight" in s:
                return _dit(
                    "qwen-image-layered", "a Qwen-Image-Layered diffusion transformer", "comfy"
                )
            if "__index_timestep_zero__" in s:
                return _dit(
                    "qwen-image-edit", "a Qwen-Image-Edit-2511 diffusion transformer", "comfy"
                )
            return _dit("qwen-image", "a Qwen-Image diffusion transformer", "comfy")
        if "modulation" in tops or _any(keys, r"^txt_in\.(in_layer|text_norm)"):
            return _dit("qwen-image-2.1", "a Qwen-Image-2.1 diffusion transformer", "comfy")

    if {
        "transformer_blocks",
        "single_transformer_blocks",
        "x_embedder",
        "context_embedder",
    } <= tops and ("time_text_embed" in tops):
        if "x_embedder.proj.weight" in s:
            return _dit(
                None, "a HunyuanVideo 1.0 video diffusion transformer (not supported)", "diffusers"
            )
        in_ch = _dim(s, "x_embedder.weight", 1)
        if in_ch not in (None, 64):
            return _dit(None, FLUX1_FILL, "diffusers")
        info = _dit("flux.1", "a FLUX.1 diffusion transformer", "diffusers")
        guided = _any(keys, r"^time_text_embed\.guidance_embedder\.")
        return CheckpointInfo(
            **{**info.__dict__, "variant": "flux.1-dev" if guided else "flux.1-schnell"}
        )

    if {"input_blocks", "middle_block", "output_blocks"} <= tops:
        if "label_emb" in tops:
            return _dit("sdxl", "an SDXL UNet", "comfy")
        return _dit(None, "a Stable Diffusion 1.x/2.x UNet (not supported)", "comfy")
    if {"down_blocks", "mid_block", "up_blocks", "conv_in"} <= tops and "time_embedding" in tops:
        if "add_embedding" in tops:
            return _dit("sdxl", "an SDXL UNet", "diffusers")
        return _dit(None, "a Stable Diffusion 1.x/2.x UNet (not supported)", "diffusers")

    if "joint_blocks" in tops:
        return _dit(None, "a Stable Diffusion 3 diffusion transformer (not supported)", "comfy")
    if "double_layers" in tops and "cond_seq_linear" in tops:
        return _dit(None, "an AuraFlow diffusion transformer (not supported)", "comfy")
    return None


def _match_controlnet(keys) -> bool:
    tops = _tops(keys)
    return bool(
        {t for t in tops if t.startswith(("controlnet_", "control_"))}
        or "control_model" in tops
        or "controlnet_cond_embedding" in tops
        or "vace_blocks" in tops
    )


def _match_text_encoder(keys) -> Optional[str]:
    tops = _tops(keys)
    joined_tail = {k.split(".", 2)[1] if k.count(".") >= 1 else "" for k in keys}
    if (
        "text_model" in tops
        or "text_projection" in tops
        or "transformer" in tops
        and "text_model" in joined_tail
    ):
        return "a CLIP text encoder"
    if "encoder" in tops and "shared" in tops:
        return "a T5 text encoder"
    if "spiece_model" in tops or "tekken_model" in tops:
        return "a text encoder (LLM)"
    if "token_embd" in tops or "blk" in tops and "output_norm" in tops:
        return "a text encoder (LLM, GGUF)"
    if "lm_head" in tops or "visual" in tops or "vision_tower" in tops or "vision_model" in tops:
        return "a text encoder (LLM / vision-language model)"
    if _any(keys, r"^model\.(language_model\.)?(embed_tokens|layers\.\d+\.self_attn)"):
        return "a text encoder (LLM)"
    if tops == {"text_embedding_projection"}:
        return "an LTX-2 text-embedding projection (a text-encoder companion)"
    if "conditioner" in tops or "cond_stage_model" in tops or "text_encoders" in tops:
        return "a text encoder bundle"
    return None


def _match_vae(keys) -> Optional[str]:
    tops = _tops(keys)
    if "audio_vae" in tops or "vocoder" in tops:
        return "an audio VAE / vocoder"
    if "first_stage_model" in tops or "vae" in tops:
        return "a VAE"
    if "encoder" in tops and "decoder" in tops:
        return "a VAE"
    if "decoder" in tops and (
        "post_quant_conv" in tops or "latents_mean" in tops or "per_channel_statistics" in tops
    ):
        return "a VAE (decoder)"
    return None


_TE_GGUF_ARCHS = frozenset(
    {
        "t5",
        "t5encoder",
        "llama",
        "qwen2",
        "qwen2vl",
        "qwen25vl",
        "qwen3",
        "qwen3vl",
        "qwen35",
        "gemma",
        "gemma2",
        "gemma3",
        "mistral3",
        "clip",
        "bert",
    }
)


def _is_tela_file(meta: Optional[dict]) -> bool:
    meta = meta or {}
    if str(meta.get("format") or "").startswith("tela_"):
        return True
    return str(meta.get("self_contained")).lower() == "true" and "svd_rank" in meta


def _whole_model_with_low_rank_parts(meta: Optional[dict]) -> bool:
    return "svdquant" in str((meta or {}).get("quantization_config") or "").lower()


def classify_tensors(
    shapes: dict[str, list[int]],
    meta: Optional[dict] = None,
    gguf: bool = False,
) -> CheckpointInfo:
    if not shapes:
        return CheckpointInfo(ROLE_UNKNOWN, what = "an empty or unreadable checkpoint")
    if _is_tela_file(meta):
        info = classify_tensors({k: v for k, v in shapes.items() if not _LORA_RE.search(k)})
        if info.role in NON_DIT_ROLES:
            return info
        return CheckpointInfo(ROLE_DIT, what = TELA_FILE, hint = TELA_HINT)
    if _whole_model_with_low_rank_parts(meta):
        shapes = {k: v for k, v in shapes.items() if not _LORA_RE.search(k)}
    keys = list(shapes)
    if any(_LORA_RE.search(k) for k in keys):
        return CheckpointInfo(ROLE_LORA, what = "a LoRA adapter")
    arch = str((meta or {}).get("general.architecture") or "").lower()
    if arch in _TE_GGUF_ARCHS:
        return CheckpointInfo(
            ROLE_TEXT_ENCODER, what = f"a text encoder ({arch} GGUF)", layout = "gguf"
        )
    if _match_controlnet(keys):
        return CheckpointInfo(ROLE_CONTROLNET, what = "a ControlNet")

    tops = _tops(keys)
    bundled = bool(
        tops
        & {
            "vae",
            "first_stage_model",
            "text_encoders",
            "conditioner",
            "cond_stage_model",
            "audio_vae",
        }
    )
    whole_pipeline = bool(tops & _BUNDLED_TEXT_ENCODER_TOPS) and bool(tops & _BUNDLED_VAE_TOPS)
    for prefix in _DIT_PREFIXES:
        sub = _strip(shapes, prefix)
        if not sub:
            continue
        info = _match_dit(sub, gguf)
        if info is not None:
            layout = "gguf" if arch else ("checkpoint" if bundled else info.layout)
            return CheckpointInfo(
                info.role,
                info.family,
                info.page,
                info.what,
                layout,
                info.variant,
                whole_pipeline,
                info.hint,
                info.refusal,
            )

    te = _match_text_encoder(keys)
    if te:
        return CheckpointInfo(ROLE_TEXT_ENCODER, what = te)
    vae = _match_vae(keys)
    if vae:
        return CheckpointInfo(ROLE_VAE, what = vae)
    return CheckpointInfo(ROLE_UNKNOWN, what = "an unrecognised checkpoint layout")


_CACHE: dict[tuple, CheckpointInfo] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_MAX = 4096


ONLINE_ONLY = "a file kept only online"
# The group names are ROLE_* values.
_NAMED_ROLE = re.compile(
    r"(?P<lora>lora|lokr|lycoris)|(?P<controlnet>controlnet)|(?<![a-z])(?P<vae>vae)"
)


def _role_by_name(path: str, size: int) -> str:
    """For a file that is not read: its name or folder; one of 4 GiB or more is a merged model."""
    name = "/".join(Path(path).parts[-2:]).lower()
    found = name.endswith(".safetensors") and size < 1 << 32 and _NAMED_ROLE.search(name)
    return found.lastgroup if found else ROLE_UNKNOWN


def is_unnamed_online_only(path: str, info: CheckpointInfo) -> bool:
    """1 GiB or more: a smaller file is rarely a whole model."""
    return (
        info.what == ONLINE_ONLY and info.role == ROLE_UNKNOWN and os.path.getsize(path) >= 1 << 30
    )


def inspect_checkpoint(path: str) -> CheckpointInfo:
    """Header-only classification of a local ``.safetensors`` / ``.gguf``; never raises."""
    try:
        st = os.stat(path)
    except (OSError, TypeError, ValueError):
        return CheckpointInfo(ROLE_UNKNOWN, what = "an unreadable file")
    key = (os.path.realpath(path), st.st_size, st.st_mtime_ns)
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
    if hit is not None:
        return hit
    if left_unread_in_a_list(path):
        return CheckpointInfo(_role_by_name(path, st.st_size), what = ONLINE_ONLY)
    reader: Optional[Callable] = None
    low = str(path).lower()
    if low.endswith(".gguf"):
        reader = _read_gguf_header
    elif low.endswith((".safetensors", ".sft")):
        reader = _read_safetensors_header
    info = CheckpointInfo(ROLE_UNKNOWN, what = "an unsupported file type")
    if reader is not None:
        try:
            parsed = reader(str(path))
        except (
            OSError,
            ValueError,
            TypeError,
            OverflowError,
            struct.error,
            MemoryError,
            RecursionError,
        ):
            parsed = None
        info = (
            classify_tensors(*parsed, gguf = reader is _read_gguf_header)
            if parsed
            else CheckpointInfo(ROLE_UNKNOWN, what = "an unreadable checkpoint header")
        )
    with _CACHE_LOCK:
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.clear()
        _CACHE[key] = info
    return info


def offer_as_dit(path: str) -> bool:
    """False for TE / VAE / LoRA / ControlNet; an unclassified header is left to the caller's name check."""
    return inspect_checkpoint(path).role not in NON_DIT_ROLES


def whole_pipeline_gguf_family(path: Optional[str]) -> Optional[str]:
    if not path or not str(path).lower().endswith(".gguf"):
        return None
    info = inspect_checkpoint(str(path))
    if info.role != ROLE_DIT or not info.family or not info.whole_pipeline:
        return None
    try:
        from .diffusion_families import detect_family
        fam = detect_family("", override = info.family)
    except Exception:  # noqa: BLE001 - no registry: not a pick this module can vouch for
        return None
    return info.family if fam is not None and fam.single_file_is_pipeline else None


def local_pick_file(repo_id: Optional[str], filename: Optional[str]) -> Optional[str]:
    from utils.paths.path_utils import names_own_place
    try:
        if not repo_id:
            return None
        root = Path(str(repo_id)).expanduser()
        if filename:
            name = str(filename)
            if names_own_place(name) or ".." in Path(name).parts:
                return None
            candidate = root / name
            return str(candidate) if root.is_dir() and candidate.is_file() else None
        if root.is_file() and root.suffix.lower() in (".safetensors", ".gguf", ".sft"):
            return str(root)
    except (OSError, ValueError):
        return None
    return None


def unsupported_model_refusal(info: CheckpointInfo, name: str) -> Optional[str]:
    if info.role != ROLE_DIT or info.family:
        return None
    if info.refusal:
        return info.refusal
    return f"'{name}' is {info.what}, which Unsloth cannot load. {info.hint}".rstrip()


def refusal_for(path: str, page: str) -> Optional[str]:
    """Why ``path`` cannot be this page's diffusion model (non-DiT, or other page's DiT), else None."""
    info = inspect_checkpoint(path)
    name = os.path.basename(str(path))
    if info.role in NON_DIT_ROLES:
        kind = {
            ROLE_TEXT_ENCODER: "text_encoders/ or clip/",
            ROLE_VAE: "vae/",
            ROLE_LORA: "loras/",
            ROLE_CONTROLNET: "controlnet/",
        }[info.role]
        return (
            f"'{name}' is {info.what}, not a diffusion model (DiT/UNet), so it cannot be loaded as the "
            f"model. In a ComfyUI layout it belongs in {kind}; pick the diffusion model file "
            f"(diffusion_models/, unet/ or checkpoints/) instead."
        )
    unsupported = unsupported_model_refusal(info, name)
    if unsupported:
        return unsupported
    if info.role == ROLE_DIT and info.page and info.page != page:
        other = "Video" if info.page == PAGE_VIDEO else "Image"
        return f"'{name}' is {info.what} ({info.family}); load it from the {other} page."
    return None


def is_ltx25_checkpoint(path: str) -> bool:
    return inspect_checkpoint(path).variant == LTX25_VARIANT


def resolve_family_with_content(
    name_family: Optional[str],
    path: Optional[str],
    page: str,
    name_vetoed: bool = False,
    file_family: Optional[str] = None,
) -> tuple[Optional[str], bool]:
    """Same-architecture variants keep the name (file_family outranks name_family); else a supported header wins."""
    if not path:
        return name_family, False
    info = inspect_checkpoint(path)
    if info.role in NON_DIT_ROLES:
        return None, True
    if info.role != ROLE_DIT:
        return name_family, False
    if not info.family:
        # recognised but unsupported (FLUX Fill, SD3): the name never revives it
        return None, True
    if info.page != page:
        return None, True
    variants = SAME_ARCH_VARIANTS.get(info.family, frozenset({info.family}))
    if file_family and file_family in variants:
        return file_family, False
    if name_family and name_family in variants:
        return name_family, False
    if name_vetoed and name_family is None:
        return None, False
    return info.family, name_family != info.family


def assert_local_pick_is_dit(repo_id: Optional[str], filename: Optional[str], page: str) -> None:
    """ValueError when a LOCAL pick is not this page's diffusion model. Header-only, before any load."""
    from .damaged_files import damaged_denoiser_reason

    path = local_pick_file(repo_id, filename)
    if not path:
        return
    message = refusal_for(path, page) or damaged_denoiser_reason(path)
    if message:
        raise ValueError(message)


def content_variant_hint(repo_id: Optional[str], filename: Optional[str]) -> Optional[str]:
    """Use after the file name but before the folder path and base repo: FLUX.1's base is schnell."""
    path = local_pick_file(repo_id, filename)
    return inspect_checkpoint(path).variant if path else None
