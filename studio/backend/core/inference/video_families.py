# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import functools
import os
import re
from dataclasses import dataclass, field
from typing import Optional, Union

from .diffusion_nvfp4_flag import nvfp4_blocked, without_nvfp4
from .fast_model_names import FULL_LENGTH_STEPS, fast_name_steps
from .family_name_match import model_identity, normalize_family_name, token_in_name, token_length
from .family_profile import AutoPrefer, ConvRotSpec, FamilyProfile, UntiledVae

# num_frames ceiling; VideoGenerateRequest imports it for its `le`, so gate and bound cannot drift.
MAX_VIDEO_NUM_FRAMES = 1024

# Routes match these messages exactly to return 409 instead of 500.
VIDEO_NOT_LOADED_MSG = "No video model is loaded."
VIDEO_CANCELLED_MSG = "Video generation was cancelled."
VIDEO_GENERATION_BUSY_MSG = "A video generation is already in progress."
VIDEO_MODEL_CHANGED_MSG = "The requested video model changed before generation was reserved."

# Names like "ltx-24fps" or bare "ltx23" deliberately give no version.
_LTX_VERSION = re.compile(
    r"(?<![a-z0-9])ltx(?:v|[-_ ]?video)?[-_ ]?2(?:[._]([0-9]+)(?![0-9])|([0-9])(?![0-9a-z])|(?![0-9a-z]|[._][0-9]))"
)


def ltx_name_version(name: Optional[str]) -> Optional[str]:
    for found in _LTX_VERSION.finditer((name or "").lower()):
        if found.group(2) is None or int(found.group(2)) >= 4:
            return f"2.{found.group(1) or found.group(2) or 0}"
    return None


LTX2_FAMILY = "ltx-2"
LTX25_FAMILY = "ltx-2.5"
LTX_FAMILIES = (LTX2_FAMILY, LTX25_FAMILY)


def ltx_family_for_version(version: Optional[str]) -> Optional[str]:
    if not version:
        return None
    minor = int(version[2:])
    if minor <= 3:
        return LTX2_FAMILY
    if minor <= 5:
        return LTX25_FAMILY
    return None


def unsupported_ltx_version(*names: Optional[str]) -> Optional[str]:
    for name in names:
        version = ltx_name_version(name)
        if version is not None and ltx_family_for_version(version) is None:
            return version
    return None


def unsupported_ltx_message(version: str, subject: str) -> str:
    return (
        f"{subject} is LTX-{version}, which Unsloth does not support yet. Unsloth runs LTX-2.0 / LTX-2.3 "
        "(Lightricks/LTX-2.3 or unsloth/LTX-2.3-GGUF) and LTX-2.5 (Lightricks/LTX-2.5-Diffusers or "
        "unsloth/LTX-2.5-GGUF)."
    )


def wrong_ltx_family_message(version: str, family: str, subject: str) -> str:
    expected = ltx_family_for_version(version)
    return (
        f"{subject} is LTX-{version}, which loads as the '{expected}' family, not '{family}'. "
        "LTX-2.5 is not a drop-in LTX-2.3 (Gemma 4 text encoder, no video FFN bias, keyframe position "
        "embedding), so one family cannot load the other's weights. Pick the "
        f"'{expected}' family, or leave the family on Auto."
    )


def _ltx_leaf(name: Optional[str]) -> str:
    # Last segment only: a local parent folder must not decide.
    return os.path.basename((name or "").replace("\\", "/").rstrip("/"))


def ltx_pick_version(
    repo_id: Optional[str],
    filename: Optional[str] = None,
    display_repo_id: Optional[str] = None,
) -> Optional[tuple[str, str]]:
    """A filename with a versioned LTX token decides alone, before the display id and repo id."""
    base = _ltx_leaf(filename)
    if ltx_name_version(base) is not None:
        picks: tuple[tuple[str, Optional[str]], ...] = ((base, filename),)
    else:
        picks = (
            (base, filename),
            (_ltx_leaf(display_repo_id), display_repo_id),
            (_ltx_leaf(repo_id), repo_id),
        )
    for name, shown in picks:
        version = ltx_name_version(name)
        if version is not None:
            return version, str(shown)
    return None


def assert_supported_ltx_version(
    repo_id: Optional[str],
    filename: Optional[str] = None,
    display_repo_id: Optional[str] = None,
) -> None:
    found = ltx_pick_version(repo_id, filename, display_repo_id)
    if found is not None and ltx_family_for_version(found[0]) is None:
        raise ValueError(unsupported_ltx_message(found[0], f"'{found[1]}'"))


def ltx_family_by_name(
    repo_id: Optional[str],
    filename: Optional[str] = None,
    display_repo_id: Optional[str] = None,
) -> Optional[str]:
    found = ltx_pick_version(repo_id, filename, display_repo_id)
    return ltx_family_for_version(found[0]) if found is not None else None


def assert_ltx_pick_supported(
    family: Optional[str],
    repo_id: Optional[str],
    filename: Optional[str] = None,
    display_repo_id: Optional[str] = None,
) -> None:
    if family not in LTX_FAMILIES:
        return
    found = ltx_pick_version(repo_id, filename, display_repo_id)
    if found is None:
        return
    version, shown = found
    expected = ltx_family_for_version(version)
    if expected is None:
        raise ValueError(unsupported_ltx_message(version, f"'{shown}'"))
    if expected != family:
        raise ValueError(wrong_ltx_family_message(version, family, f"'{shown}'"))


def local_ltx_pipeline_family(path: Optional[str]) -> Optional[str]:
    import json
    from pathlib import Path

    try:
        index = Path(str(path or "")).expanduser() / "model_index.json"
        if not path or not index.is_file():
            return None
        spec = json.loads(index.read_text(encoding = "utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(spec, dict) or not str(spec.get("_class_name", "")).startswith("LTX2"):
        return None
    encoder = spec.get("text_encoder")
    encoder_class = encoder[1] if isinstance(encoder, list) and len(encoder) == 2 else ""
    if str(encoder_class).startswith("Gemma4") or any(
        isinstance(spec.get(k), list) and bool(spec.get(k)) and spec.get(k)[0]
        for k in ("diffusion_decoder", "duration_head")
    ):
        return LTX25_FAMILY
    return LTX2_FAMILY


def assert_local_pipeline_family(path: Optional[str], family: Optional[str]) -> None:
    if family not in LTX_FAMILIES:
        return
    declared = local_ltx_pipeline_family(path)
    if declared is not None and declared != family:
        version = "2.5" if declared == LTX25_FAMILY else "2.3"
        raise ValueError(
            wrong_ltx_family_message(version, family, f"'{path}' (by its model_index.json)")
        )


@dataclass(frozen = True)
class VideoFamily:
    name: str
    pipeline_class: str
    transformer_class: str
    base_repo: str
    cfg_kwarg: str = "guidance_scale"
    denoiser_attr: str = "transformer"
    aliases: tuple[str, ...] = field(default_factory = tuple)
    has_audio: bool = False
    prompt_hint: Optional[str] = None
    transformer2_class: Optional[str] = None
    is_moe: bool = False
    cfg2_kwarg: Optional[str] = None
    # HunyuanVideo-1.5: __call__ takes no guidance kwarg; CFG is set on guider.
    guidance_via_guider: bool = False
    # A valid frame count is k*frame_step + frame_offset.
    default_steps: int = 40
    default_guidance: float = 4.0
    # Used when a guided request names no negative prompt.
    default_negative_prompt: Optional[str] = None
    default_num_frames: int = 121
    default_fps: int = 24
    fps_range: Optional[tuple[int, int]] = None
    fps_choices: tuple[int, ...] = ()
    frame_step: int = 8
    frame_offset: int = 1
    min_num_frames: int = 1
    max_num_frames: Optional[int] = None
    snap_frames_up: bool = False
    resolution_multiple: int = 32
    resolution_presets: tuple[tuple[int, int], ...] = ((768, 512),)
    duration_presets: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0)
    # Resident bf16 decimal GB: denoiser(s), text encoder, VAE + audio.
    bf16_components_gb: Optional[tuple[float, float, float]] = None
    supports_torch_compile: bool = True
    # Default tier leaves TF32 off to keep fp32 layers strict (UNSLOTH_DIFFUSION_TF32=1 overrides).
    strict_fp32: bool = False
    # CUDA-graph capture: only for one forward per step, no CFG and no step cache.
    supports_cuda_graph: bool = False
    offload_cuda_graph: bool = False
    cuda_graph_decline: Optional[str] = None
    fp16_incompatible: bool = True
    # "native" = accurate in plain float16 on fp16-only cards; None = promote.
    fp16_guard: Optional[str] = None
    # bf16 Wan VAE decode causes banding or black frames.
    vae_force_fp32: bool = False
    # False stops cudnn.benchmark's per-process conv pick from changing decodes.
    cudnn_benchmark: bool = True
    # False keeps the stock encoder: fused rounding changes samples that attend to the clip.
    vae_fused_encoder: bool = True
    # True pins one config per reduction, avoiding a per-process benchmark that can change the render.
    filter_reduction_configs: bool = False
    filter_reduction_configs_archs: tuple[Union[tuple[int, int], str], ...] = field(
        default_factory = tuple
    )
    gguf_repo: Optional[str] = None
    gguf_default_subdir: Optional[str] = None
    gguf_root_label: Optional[str] = None
    te_prequant_repos: tuple[tuple[str, str, str], ...] = field(default_factory = tuple)
    # Scheme used when text_encoder_quant is unset; must be family-hosted, or the default downloads dense.
    te_quant_auto: Optional[str] = None
    # Encoders the automatic text-encoder quant pick casts; empty = every present encoder.
    te_quant_auto_encoders: tuple[str, ...] = ()
    # Pre-quantized DiT repos as (scheme, repo_id); te_prequant_repos covers the text encoder.
    prequant_repos: tuple[tuple[str, str], ...] = field(default_factory = tuple)
    # Set where _QUANT_STEADY_FACTOR is wrong, else a fitting load is refused.
    prequant_resident_gb: Optional[float] = None
    prequant_resident_gb_by_scheme: tuple[tuple[str, float], ...] = field(default_factory = tuple)
    # (lowercased base_repo, scheme, repo_id): a prequant only loads on its own base.
    prequant_variant_repos: tuple[tuple[str, str, str], ...] = field(default_factory = tuple)
    # Lowercased base ids no hosted family prequant may stand in for.
    prequant_excluded_bases: tuple[str, ...] = field(default_factory = tuple)
    # Overrides the derived filename, which stays a fallback for old installs; task rows get no fallback.
    prequant_filenames: tuple[tuple[str, ...], ...] = field(default_factory = tuple)
    # A task listed here is served only by its own (scheme, task, filename) row, or the wrong partition loads.
    prequant_partition_tasks: tuple[str, ...] = field(default_factory = tuple)
    # True: offloaded int8 loads read the hosted file (ConvRot safetensors, or unrotated W8A8 with pickle flag).
    native_offload_from_hosted_int8: bool = False
    native_offload_hosted_int8_pickle: bool = False
    modular_workflow: Optional[str] = None
    default_flow_shift: Optional[float] = None
    comfy_flow_shift: Optional[float] = None
    scheduler_overrides: tuple[tuple[str, object], ...] = field(default_factory = tuple)
    call_kwargs: tuple[tuple[str, object], ...] = field(default_factory = tuple)
    default_audio_flow_shift: Optional[float] = None
    supports_keyframes: bool = False
    keyframes_keep_canvas: bool = False
    ui_default_resolution: Optional[tuple[int, int]] = None
    accepts_last_frame: bool = True
    i2v_pipeline_class: Optional[str] = None
    native_frames: tuple[str, ...] = ()
    # False: the pipeline fits the first frame itself, so Studio passes the source image.
    i2v_fits_first_frame: bool = True
    i2v_pipeline_config: tuple[tuple[str, object], ...] = field(default_factory = tuple)
    # (identifier regex, ((kwarg, value), ...)); first matching row applies.
    i2v_call_kwargs: tuple[tuple[str, tuple[tuple[str, object], ...]], ...] = field(
        default_factory = tuple
    )
    unsupported_checkpoints: tuple[tuple[str, str], ...] = field(default_factory = tuple)
    supports_references: bool = False
    supports_video_continuation: bool = False
    supports_cfg: bool = True
    # True = Unsloth can train a LoRA on this family; every such name must resolve through get_trainer.
    trainable: bool = False
    label: Optional[str] = None
    profile: FamilyProfile = field(default_factory = FamilyProfile)


def _h3_480p_presets() -> tuple[tuple[int, int], ...]:
    flag = os.environ.get("UNSLOTH_VIDEO_H3_480P", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return ()
    return ((864, 480), (480, 864))


_LTX_VIDEO_09_RE = (
    r"^(?!.*(?<![a-z0-9])ltx[-_ ]?2(?:$|[-_ /.]))"
    r"(?=.*(?<![a-z0-9])ltx(?:[-_ ]?video|v)(?:$|[-_ /.](?!2(?:$|[-_ /.]|\.\d))))"
)
_LTX_VIDEO_09_REFUSAL = (
    "This is an LTX-Video 0.9.x checkpoint, a different architecture from LTX-2 that Unsloth does not "
    "run. Load LTX-2 or LTX-2.3 instead (for example unsloth/LTX-2.3-GGUF)."
)
_H3_PDD_WITHOUT_HEADS_RE = r"(?<![a-z0-9])pdd(?![a-z])[^/\\|]*without[-_ ]?heads"
H3_PDD_WITHOUT_HEADS_REFUSAL = (
    "This MiniMax-H3 PDD checkpoint has no head bank: it keeps the single original output heads and needs the "
    "external PDD head bank applied per step by a custom node, which Unsloth does not have, so it would render "
    "wrong output. Load the matching '..._pdd_acc_8step_baked_with_heads_...' checkpoint instead, which carries "
    "the 32 video and audio heads in the file."
)
_H3_PDD_BANK_RE = r"(?<![a-z0-9])pdd(?![a-z])[^/\\|]*(?:lora|_comfyui\.safetensors$)"
_H3_PDD_BANK_REFUSAL = (
    "This is a MiniMax-H3 PDD acceleration LoRA with an external head bank for a companion custom node, not a "
    "denoiser Unsloth can load. Load a '..._pdd_acc_8step_baked_with_heads_...' checkpoint instead."
)
_HV15_I2V_RE = r"(?<![a-z0-9])i2v(?![a-z0-9])(?=[^/\\|]*[/\\]*\s*(?:$|\|))"
_HV15_I2V_REFUSAL = (
    "This is a HunyuanVideo-1.5 image-to-video checkpoint. It needs its own image-conditioned "
    "transformer and SigLIP image encoder, which Unsloth does not load yet. Load a HunyuanVideo-1.5 "
    "text-to-video checkpoint (hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v or "
    "720p_t2v) instead."
)


COSMOS3_NANO_FAMILY = "cosmos3-nano"
COSMOS3_EDGE_FAMILY = "cosmos3-edge"
COSMOS3_FAMILIES = (COSMOS3_NANO_FAMILY, COSMOS3_EDGE_FAMILY)
PIPELINE_ONLY_VIDEO_FAMILIES = frozenset(COSMOS3_FAMILIES)
# Nano's index names the pre-release class.
_COSMOS3_INDEX_CLASSES = frozenset({"Cosmos3OmniPipeline", "Cosmos3OmniDiffusersPipeline"})
_COSMOS3_MODEL_TYPES = {
    "cosmos3_omni": {4096: COSMOS3_NANO_FAMILY},
    "cosmos3_edge": {2048: COSMOS3_EDGE_FAMILY},
}
_COSMOS3_TRANSFORMER_SIZES = {
    size: family for sizes in _COSMOS3_MODEL_TYPES.values() for size, family in sizes.items()
}
_COSMOS3_VARIANT = r"(?<![a-z0-9])cosmos3[-_. ]?(?:nano|edge)[-_. ]"
_COSMOS3_REASONER_RE = _COSMOS3_VARIANT + r"reasoner(?![a-z0-9])(?=[^/\\|]*[/\\]*\s*(?:$|\|))"
_COSMOS3_REASONER_REFUSAL = (
    "This is a Cosmos3 Reasoner checkpoint, a vision-language model that answers in text rather than generating "
    "video. Load it from Chat, or load nvidia/Cosmos3-Nano or nvidia/Cosmos3-Edge here."
)
_COSMOS3_CONDITIONED_RE = (
    _COSMOS3_VARIANT + r"(?:policy|sim|transfer)(?![a-z0-9])(?=[^/\\|]*[/\\]*\s*(?:$|\|))"
)
_COSMOS3_CONDITIONED_REFUSAL = (
    "This Cosmos3 checkpoint is a Policy, Sim or Transfer build. Those need action or control inputs (and their own "
    "Diffusers pipelines) that Unsloth Studio's Video page does not provide. Load nvidia/Cosmos3-Nano or nvidia/Cosmos3-Edge "
    "(or their -FP8 builds) instead."
)
_COSMOS3_UNSUPPORTED = (
    (_COSMOS3_REASONER_RE, _COSMOS3_REASONER_REFUSAL),
    (_COSMOS3_CONDITIONED_RE, _COSMOS3_CONDITIONED_REFUSAL),
)
# Wan2.2-TI2V-5B VAE: stock tiles leave a 4-latent edge tile at 480 / 832 px; priced as measured.
_COSMOS3_UNTILED_VAE = UntiledVae(bytes_per_latent_pixel = 2.5 * 2**20, output_scale = (16, 4))
COSMOS3_FP8_REPOS = {
    COSMOS3_NANO_FAMILY: "nvidia/Cosmos3-Nano-FP8",
    COSMOS3_EDGE_FAMILY: "nvidia/Cosmos3-Edge-FP8",
}
_COSMOS3_NANO_PROFILE = FamilyProfile(
    untiled_vae = _COSMOS3_UNTILED_VAE,
    trusted_repos = (COSMOS3_FP8_REPOS[COSMOS3_NANO_FAMILY].lower(),),
)
_COSMOS3_EDGE_PROFILE = FamilyProfile(
    untiled_vae = _COSMOS3_UNTILED_VAE,
    trusted_repos = (COSMOS3_FP8_REPOS[COSMOS3_EDGE_FAMILY].lower(),),
)
_COSMOS3_NANO_SCHEDULER = (("flow_shift", 10.0),)
_COSMOS3_EDGE_SCHEDULER = (("flow_shift", 12.0), ("use_karras_sigmas", False))
_COSMOS3_256P = ((320, 192), (192, 320), (256, 256), (320, 256), (256, 320))


def local_cosmos3_pipeline_family(path: Optional[str]) -> Optional[str]:
    import json
    from pathlib import Path

    from utils.scan_listing import scan_text

    def _read(name: str) -> Optional[dict]:
        try:
            data = json.loads(scan_text(Path(str(path)).expanduser() / name))
        except (OSError, ValueError, TypeError):
            return None
        return data if isinstance(data, dict) else None

    if not path:
        return None
    index = _read("model_index.json")
    if index is None or index.get("_class_name") not in _COSMOS3_INDEX_CLASSES:
        return None
    transformer = _read("transformer/config.json") or {}
    hidden = transformer.get("hidden_size")
    if (Path(str(path)).expanduser() / "config.json").exists():
        sizes = _COSMOS3_MODEL_TYPES.get(str((_read("config.json") or {}).get("model_type") or ""))
    elif transformer.get("_class_name") == "Cosmos3OmniTransformer":
        sizes = _COSMOS3_TRANSFORMER_SIZES
    else:
        sizes = None
    return sizes.get(hidden) if sizes and isinstance(hidden, int) else None


# The attention trim leaves M <= 16, which int8 _int_mm rejects; changes need an artifact republish.
_HUNYUAN15_INT8_EXCLUDES = (
    "context_embedder",
    "image_embedder",
    "add_q_proj",
    "add_k_proj",
    "add_v_proj",
    "to_add_out",
    "ff_context",
)
_NVFP4_GATE_FAILED = frozenset({"nvfp4"})
NVFP4_GATE_FAILURES: dict[str, str] = {
    "hunyuanvideo-1.5": "the hosted NVFP4 build measured LPIPS 0.62 against bf16 (bar 0.25), and no NVFP4 rebuild "
    "clears it: the best rebuild reached 0.44 and fp8 itself 0.35 to 0.37",
    "hunyuanvideo-1.5-720p": "the hosted NVFP4 build measured LPIPS 0.59 against bf16 (bar 0.25), and no NVFP4 "
    "rebuild clears it: on the 480p weights the best rebuild reached 0.44 and fp8 itself 0.35 to 0.37",
    "wan2.2-ti2v-5b": "the hosted NVFP4 build measured LPIPS 0.29 to 0.30 against bf16 (bar 0.25); weight-only 4-bit is "
    "already 0.29, while fp8 passes at 0.17",
}


def nvfp4_gate_failure(family: Optional[str]) -> Optional[str]:
    return NVFP4_GATE_FAILURES.get(str(family or "").strip().lower())


# nvfp4 raises on empty activations, which HunyuanVideo-1.5's attention trim produces in t2v.
_HUNYUAN15_NVFP4_ZERO_ROW_TOKENS = ("image_embedder", "context_embedder_2")
# These Linears can run at M = 1, below _int_mm's M > 16 floor.
_LTX2_INT8_EXCLUDES = ("audio", "av_cross_attn", "adaln")
# Wan's causal cache decodes one latent frame at a time, so cost is per latent pixel.
_WAN21_VAE_UNTILED = UntiledVae(bytes_per_latent_pixel = 0.6 * 2**20, output_scale = (8, 4))
# The LTX-2 VAE holds every frame; LTX-2.5 is unmeasured and priced as 2.3.
_LTX2_VAE_UNTILED = UntiledVae(bytes_per_frame_latent_pixel = 0.11 * 2**20, temporal_scale = 8)
_WAN_UMT5_TE_PREQUANT = (("fp8", "text_encoder", "unsloth/Wan2.2-TI2V-5B-FP8"),)

# Wan's sample_neg_prompt (wan/configs/shared_config.py), which its own code uses when a request names none.
_WAN_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，"
    "形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)
_WAN_A14B_NEGATIVE_PROMPT = _WAN_NEGATIVE_PROMPT + "，裸露，NSFW"

_LTX2_NEGATIVE_PROMPT = "blurry, low quality, still frame, frames, watermark, overlay, titles, has blurbox, has subtitles"
# Lightricks' DEFAULT_NEGATIVE_PROMPT (ltx-pipelines utils/constants.py), for LTX-2.3 and later.
_LTX23_NEGATIVE_PROMPT = (
    "has_subtitles, has_blurbox, transition from black, transition to black, speech_ending_short, "
    "blurry, out of focus, overexposed, underexposed, low contrast, washed out colors, excessive noise, "
    "grainy texture, poor lighting, flickering, motion blur, distorted proportions, unnatural skin tones, "
    "deformed facial features, asymmetrical face, missing facial features, extra limbs, disfigured hands, "
    "wrong hand count, artifacts around text, inconsistent perspective, camera shake, incorrect depth of "
    "field, background too sharp, background clutter, distracting reflections, harsh shadows, inconsistent "
    "lighting direction, color banding, cartoonish rendering, 3D CGI look, unrealistic materials, uncanny "
    "valley effect, incorrect ethnicity, wrong gender, exaggerated expressions, wrong gaze direction, "
    "mismatched lip sync, silent or muted audio, distorted voice, robotic voice, echo, background noise, "
    "off-sync audio, incorrect dialogue, added dialogue, repetitive speech, jittery movement, awkward "
    "pauses, incorrect timing, unnatural transitions, inconsistent framing, tilted camera, flat lighting, "
    "inconsistent tone, cinematic oversaturation, stylized filters, or AI artifacts."
)

_FAMILIES: tuple[VideoFamily, ...] = (
    VideoFamily(
        name = "minimax-h3",
        trainable = True,
        label = "MiniMax-H3",
        profile = FamilyProfile(
            # The dense checkpoint's adaln_proj runs at M = 1, below the int8 _int_mm floor.
            int8_exclude_tokens = ("adaln_proj",),
            # Padding these small-M Linears to the _int_mm floor leaves the caller's rows bitwise unchanged.
            int8_pad_tokens = ("context_embedder", "token_refiner"),
            # Packed sequences have a different activation range than the one measured.
            train_scheme_deny = frozenset({"fp8", "mxfp8"}),
            auto_static_skip = (("minimaxai/minimax-h3", (("max", 2), ("steps", 30))),),
            preview_factors = "minimax_h3",
        ),
        pipeline_class = "ModularPipeline",
        transformer_class = "MiniMaxH3Transformer3DModel",
        base_repo = "MiniMaxAI/MiniMax-H3",
        aliases = ("minimax_h3", "minimaxh3", "h3"),
        has_audio = True,
        default_steps = 20,
        default_guidance = 1.0,
        default_num_frames = 124,
        default_fps = 24,
        frame_step = 17,
        frame_offset = 5,
        min_num_frames = 124,
        max_num_frames = 345,
        snap_frames_up = True,
        resolution_multiple = 32,
        resolution_presets = (
            (1344, 768),
            (1536, 672),
            (1024, 768),
            (1024, 1024),
            (768, 1024),
            (768, 1344),
            (960, 544),
            (544, 960),
        )
        + _h3_480p_presets(),
        duration_presets = (5.0, 10.0, 14.4),
        bf16_components_gb = (66.3, 66.8, 11.1),
        strict_fp32 = True,
        supports_torch_compile = True,
        filter_reduction_configs = True,
        cudnn_benchmark = False,
        supports_cuda_graph = False,
        cuda_graph_decline = (
            "measured GPU-bound: 1.0018x resident for 3.93 GB held; streamed, its group onloads wait on the host "
            "(27 per step at 16 GB), which a graph cannot record"
        ),
        gguf_repo = "unsloth/MiniMax-H3-GGUF",
        prequant_repos = (("int8", "unsloth/MiniMax-H3-FP8"), ("fp8", "unsloth/MiniMax-H3-FP8")),
        prequant_filenames = (
            ("int8", "MiniMax-H3-INT8-ConvRot.pt"),
            ("int8", "ref2va", "MiniMax-H3-Ref2VA-INT8-ConvRot.pt"),
            ("fp8", "ref2va", "MiniMax-H3-Ref2VA-FP8.pt"),
        ),
        # Must equal H3_TASK_REFERENCES; a literal avoids importing the H3 module.
        prequant_partition_tasks = ("ref2va",),
        prequant_resident_gb = 20.3,
        modular_workflow = "fl2va",
        default_flow_shift = 12.0,
        default_audio_flow_shift = 3.0,
        supports_keyframes = True,
        keyframes_keep_canvas = True,
        ui_default_resolution = (864, 480),
        supports_references = True,
        unsupported_checkpoints = (
            (_H3_PDD_WITHOUT_HEADS_RE, H3_PDD_WITHOUT_HEADS_REFUSAL),
            (_H3_PDD_BANK_RE, _H3_PDD_BANK_REFUSAL),
        ),
        supports_cfg = False,
    ),
    # The Gemma 4 text encoder runs in a spawned worker on the .venv_t5_510 sidecar (transformers >= 5.10.1).
    VideoFamily(
        name = "ltx-2.5",
        trainable = True,
        label = "LTX-2.5",
        profile = FamilyProfile(
            int8_exclude_tokens = _LTX2_INT8_EXCLUDES,
            # Rotation is baked into the hosted file; group 0 keeps quantizing at load plain int8.
            int8_convrot = ConvRotSpec(
                group = 0,
                suffixes = (),
                variant_repos = ("unsloth/LTX-2.5-FP8",),
                default_on = True,
            ),
            auto_prequant_when_resident = frozenset({"int8"}),
            untiled_vae = _LTX2_VAE_UNTILED,
            compile_static = True,
            stg_compile_adapter = True,
            preview_factors = "ltx2",
            trusted_repos = ("lightricks/ltx-2.5",),
            rdna_explicit_w8a8 = (
                "hosted int8 W8A8 measured 16.01 vs 18.61 s/clip against weight-only int8 on gfx1151 (512x320x17, "
                "8 steps), LPIPS 0.102 vs 0.164 against bf16"
            ),
        ),
        pipeline_class = "LTX2Pipeline",
        transformer_class = "LTX2VideoTransformer3DModel",
        base_repo = "Lightricks/LTX-2.5-Diffusers",
        aliases = ("ltx2.5", "ltx25", "ltxv-2.5", "ltx-video-2.5"),
        has_audio = True,
        default_steps = 8,
        default_guidance = 1.0,
        default_negative_prompt = _LTX23_NEGATIVE_PROMPT,
        default_num_frames = 121,
        default_fps = 24,
        frame_step = 8,
        resolution_multiple = 64,
        resolution_presets = ((1280, 704), (704, 1280), (960, 512), (768, 512)),
        bf16_components_gb = (42.0, 23.9, 9.2),
        # Keyed on the diffusers pack: only a pipeline load seeds a hosted DiT; the pack never loads its own.
        prequant_variant_repos = (
            ("lightricks/ltx-2.5-diffusers", "int8", "unsloth/LTX-2.5-FP8"),
            ("lightricks/ltx-2.5-diffusers", "fp8", "unsloth/LTX-2.5-FP8"),
        ),
        native_offload_from_hosted_int8 = True,
        prequant_resident_gb_by_scheme = (("int8", 25.11), ("fp8", 19.06)),
        gguf_repo = "unsloth/LTX-2.5-GGUF",
        gguf_default_subdir = "distilled",
        gguf_root_label = "dev",
        supports_keyframes = True,
        accepts_last_frame = False,
        cudnn_benchmark = False,
        filter_reduction_configs = True,
    ),
    VideoFamily(
        name = "ltx-2",
        trainable = True,
        label = "LTX-2",
        profile = FamilyProfile(
            int8_exclude_tokens = _LTX2_INT8_EXCLUDES,
            quant_names = ("ltx-2.3",),
            untiled_vae = _LTX2_VAE_UNTILED,
            compile_static = True,
            stg_compile_adapter = True,
            preview_factors = "ltx2",
            trusted_repos = ("lightricks/ltx-2.3-fp8",),
        ),
        pipeline_class = "LTX2Pipeline",
        transformer_class = "LTX2VideoTransformer3DModel",
        base_repo = "Lightricks/LTX-2",
        aliases = ("ltx-2.3", "ltx2", "ltx-video", "ltxv", "ltx"),
        has_audio = True,
        default_steps = 40,
        default_guidance = 4.0,
        default_negative_prompt = _LTX2_NEGATIVE_PROMPT,
        default_num_frames = 121,
        default_fps = 24,
        frame_step = 8,
        resolution_multiple = 32,
        resolution_presets = ((768, 512), (1216, 704), (704, 1216), (512, 768)),
        bf16_components_gb = (37.8, 24.4, 5.5),
        gguf_repo = "unsloth/LTX-2.3-GGUF",
        gguf_default_subdir = "distilled",
        gguf_root_label = "dev",
        te_prequant_repos = (("fp8", "text_encoder", "unsloth/LTX-2-FP8"),),
        te_quant_auto = "fp8",
        # fp8 only: LTX-2-INT8.safetensors predates _LTX2_INT8_EXCLUDES and quantizes Linears kept bf16.
        prequant_variant_repos = (
            ("lightricks/ltx-2.3", "fp8", "unsloth/LTX-2.3-FP8"),
            ("lightricks/ltx-2", "fp8", "unsloth/LTX-2-FP8"),
        ),
        # No prequant_resident_gb_by_scheme row: it is per family and would reprice 2.3's quantize-at-load plan.
        cudnn_benchmark = False,
        # Near-tied reduction configs, benchmarked per process, can render different clips for one seed.
        filter_reduction_configs = True,
        i2v_pipeline_class = "LTX2ImageToVideoPipeline",
        # LTX-2.3's reference workflow re-compresses the frame at CRF 18; LTX-2.0 keeps diffusers' 33.
        i2v_call_kwargs = ((r"ltx[-_ ]?2[-_.]?3(?![0-9])", (("image_crf", 18),)),),
        unsupported_checkpoints = ((_LTX_VIDEO_09_RE, _LTX_VIDEO_09_REFUSAL),),
    ),
    VideoFamily(
        name = "wan2.2-ti2v-5b",
        trainable = True,
        label = "Wan2.2 TI2V 5B",
        profile = FamilyProfile(
            scheme_deny = _NVFP4_GATE_FAILED,
            # No auto_prequant_when_resident: int8 failed the LPIPS bar against bf16.
            untiled_vae = UntiledVae(
                bytes_per_latent_pixel = 2.5 * 2**20,
                output_scale = (16, 4),
                measured_margin = (1.16, 512),
                measured_up_to = (31, 44 * 80),
            ),
            preview_factors = "wan22_5b",
            auto_static_skip = (
                ("wan-ai/wan2.2-ti2v-5b-diffusers", (("default", 2), ("max", 3), ("steps", 50))),
            ),
            # One digit per step, 1 = computed; 20 and 30 steps stay unskipped because quality failed.
            auto_static_skip_masks = (
                (
                    "wan-ai/wan2.2-ti2v-5b-diffusers",
                    (
                        ("max", "11111111111101010100100100010001001001000100011111"),
                        ("max", "1111111111101010010001000100010001001111"),
                    ),
                ),
            ),
            trusted_repos = ("fastvideo/fastwan2.2-ti2v-5b-fullattn-diffusers",),
        ),
        comfy_flow_shift = 8.0,
        pipeline_class = "WanPipeline",
        transformer_class = "WanTransformer3DModel",
        base_repo = "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        # The FastWan DMD student shares the architecture, not the weights.
        prequant_excluded_bases = ("fastvideo/fastwan2.2-ti2v-5b-fullattn-diffusers",),
        prequant_repos = (
            ("nvfp4", "unsloth/Wan2.2-TI2V-5B-NVFP4"),
            ("fp8", "unsloth/Wan2.2-TI2V-5B-FP8"),
            ("int8", "unsloth/Wan2.2-TI2V-5B-FP8"),
        ),
        prequant_filenames = (("nvfp4", "Wan2.2-TI2V-5B-NVFP4.safetensors"),),
        prequant_resident_gb_by_scheme = (("nvfp4", 2.9), ("fp8", 5.1), ("int8", 5.0)),
        aliases = (
            "wan2.2-5b",
            "wan-ti2v",
            "wan2.2-ti2v",
            "wan-ti2v-5b",
            "fastwan2.2-ti2v-5b",
        ),
        has_audio = False,
        default_steps = 20,
        default_guidance = 5.0,
        default_negative_prompt = _WAN_NEGATIVE_PROMPT,
        default_num_frames = 121,
        default_fps = 24,
        frame_step = 4,
        resolution_multiple = 32,
        resolution_presets = ((1280, 704), (704, 1280)),
        ui_default_resolution = (1280, 704),
        bf16_components_gb = (10.0, 11.4, 2.8),
        vae_force_fp32 = True,
        cudnn_benchmark = False,
        filter_reduction_configs = True,
        offload_cuda_graph = True,
        fp16_guard = "native",
        te_prequant_repos = _WAN_UMT5_TE_PREQUANT,
        te_quant_auto = "fp8",
        gguf_repo = "unsloth/Wan2.2-TI2V-5B-GGUF",
        i2v_pipeline_class = "WanImageToVideoPipeline",
    ),
    VideoFamily(
        name = "wan2.2-t2v-a14b",
        profile = FamilyProfile(
            # Auto leads with nvfp4 only after an accuracy-gate pass; none yet, so int8.
            auto_prefer = AutoPrefer(
                floor = (10, 0),
                schemes = ("nvfp4", "int8", "fp8", "mxfp8"),
                gated = True,
                backend = "flashinfer",
            ),
            # No auto_prequant_when_resident: int8 drifted too far from bf16.
            untiled_vae = _WAN21_VAE_UNTILED,
        ),
        comfy_flow_shift = 5.0,
        pipeline_class = "WanPipeline",
        transformer_class = "WanTransformer3DModel",
        base_repo = "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        # fp8 / int8: expert 2 is <name>-2.pt, not the derived transformer_2 name, so it needs its own row.
        prequant_repos = (
            ("nvfp4", "unsloth/Wan2.2-T2V-A14B-NVFP4"),
            ("fp8", "unsloth/Wan2.2-T2V-A14B-FP8"),
            ("int8", "unsloth/Wan2.2-T2V-A14B-FP8"),
        ),
        prequant_filenames = (
            ("nvfp4", "Wan2.2-T2V-A14B-NVFP4.safetensors"),
            ("nvfp4", "transformer_2", "Wan2.2-T2V-A14B-transformer_2-NVFP4.safetensors"),
            ("fp8", "transformer_2", "Wan2.2-T2V-A14B-FP8-2.pt"),
            ("int8", "transformer_2", "Wan2.2-T2V-A14B-INT8-2.pt"),
        ),
        # BOTH experts: the plan subtracts one denoiser term and this family builds two.
        prequant_resident_gb_by_scheme = (("nvfp4", 16.2), ("fp8", 29.2), ("int8", 28.8)),
        native_offload_from_hosted_int8 = True,
        native_offload_hosted_int8_pickle = True,
        aliases = ("wan2.2-14b", "wan-t2v", "wan2.2-t2v", "wan2.2_t2v", "wan-t2v-a14b", "wan-a14b"),
        has_audio = False,
        transformer2_class = "WanTransformer3DModel",
        is_moe = True,
        cfg2_kwarg = "guidance_scale_2",
        default_steps = 20,
        default_guidance = 3.5,
        default_negative_prompt = _WAN_A14B_NEGATIVE_PROMPT,
        default_num_frames = 81,
        default_fps = 16,
        frame_step = 4,
        resolution_multiple = 16,
        resolution_presets = ((1280, 720), (832, 480), (480, 832), (720, 1280)),
        ui_default_resolution = (1280, 720),
        bf16_components_gb = (57.2, 11.4, 0.5),
        vae_force_fp32 = True,
        fp16_guard = "native",
        te_prequant_repos = _WAN_UMT5_TE_PREQUANT,
        te_quant_auto = "fp8",
        cudnn_benchmark = False,
        # No gguf_repo: GGUFs split experts; any gguf or single_file pick loads the pair.
    ),
    # 480P only: upstream calls 720P unstable for 1.3B.
    VideoFamily(
        name = "wan2.1-t2v-1.3b",
        profile = FamilyProfile(
            untiled_vae = _WAN21_VAE_UNTILED,
            trusted_repos = ("fastvideo/fastwan2.1-t2v-1.3b-diffusers",),
        ),
        comfy_flow_shift = 8.0,  # reference workflow shift; replaces the repo's flow_shift 3.0
        pipeline_class = "WanPipeline",
        transformer_class = "WanTransformer3DModel",
        base_repo = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        aliases = ("wan2.1-1.3b", "wan21-t2v-1.3b", "wan21-1.3b", "fastwan2.1-t2v-1.3b"),
        has_audio = False,
        default_steps = 30,
        default_guidance = 6.0,
        default_negative_prompt = _WAN_NEGATIVE_PROMPT,
        default_num_frames = 33,
        default_fps = 16,
        frame_step = 4,
        resolution_multiple = 16,
        resolution_presets = ((832, 480), (480, 832)),
        ui_default_resolution = (832, 480),
        bf16_components_gb = (2.8, 11.4, 0.5),
        vae_force_fp32 = True,
        fp16_guard = "native",
        te_prequant_repos = _WAN_UMT5_TE_PREQUANT,
        te_quant_auto = "fp8",
        cudnn_benchmark = False,
    ),
    VideoFamily(
        name = "wan2.1-t2v-14b",
        profile = FamilyProfile(untiled_vae = _WAN21_VAE_UNTILED),
        comfy_flow_shift = 5.0,  # reference 14B workflow shift; replaces the repo's flow_shift 3.0
        pipeline_class = "WanPipeline",
        transformer_class = "WanTransformer3DModel",
        base_repo = "Wan-AI/Wan2.1-T2V-14B-Diffusers",
        aliases = ("wan2.1-14b", "wan21-t2v-14b", "wan21-14b"),
        has_audio = False,
        default_steps = 20,
        default_guidance = 6.0,
        default_negative_prompt = _WAN_NEGATIVE_PROMPT,
        default_num_frames = 33,
        default_fps = 16,
        frame_step = 4,
        resolution_multiple = 16,
        resolution_presets = ((832, 480), (1280, 720), (480, 832), (720, 1280)),
        ui_default_resolution = (832, 480),
        bf16_components_gb = (28.6, 11.4, 0.5),
        vae_force_fp32 = True,
        fp16_guard = "native",
        te_prequant_repos = _WAN_UMT5_TE_PREQUANT,
        te_quant_auto = "fp8",
        cudnn_benchmark = False,
    ),
    # No guidance kwarg (CFG is on the guider) and no callback_on_step_end (generate() wraps scheduler.step).
    VideoFamily(
        name = "hunyuanvideo-1.5",
        profile = FamilyProfile(
            scheme_deny = _NVFP4_GATE_FAILED,
            int8_exclude_tokens = _HUNYUAN15_INT8_EXCLUDES,
            nvfp4_zero_row_tokens = _HUNYUAN15_NVFP4_ZERO_ROW_TOKENS,
            preview_factors = "hv15",
            auto_static_skip = (
                (
                    "hunyuanvideo-community/hunyuanvideo-1.5-diffusers-480p_t2v",
                    (("max", 2), ("steps", 50)),
                ),
            ),
        ),
        comfy_flow_shift = 7.0,
        pipeline_class = "HunyuanVideo15Pipeline",
        transformer_class = "HunyuanVideo15Transformer3DModel",
        base_repo = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v",
        unsupported_checkpoints = ((_HV15_I2V_RE, _HV15_I2V_REFUSAL),),
        prequant_repos = (("nvfp4", "unsloth/HunyuanVideo-1.5-NVFP4"),),
        prequant_filenames = (("nvfp4", "HunyuanVideo-1.5-Diffusers-480p_t2v-NVFP4.safetensors"),),
        prequant_resident_gb_by_scheme = (("nvfp4", 4.8),),
        # No bare "hunyuanvideo" alias: it would also claim the incompatible 1.0 repos.
        aliases = ("hunyuanvideo-1-5", "hunyuanvideo1.5", "hunyuanvideo1-5", "hv15"),
        has_audio = False,
        guidance_via_guider = True,
        default_steps = 20,
        default_guidance = 6.0,
        default_num_frames = 121,
        default_fps = 24,
        frame_step = 4,
        resolution_multiple = 16,
        resolution_presets = ((832, 480), (480, 832), (640, 640), (848, 480)),
        ui_default_resolution = (848, 480),
        bf16_components_gb = (16.6, 14.8, 2.4),
        te_prequant_repos = (("fp8", "text_encoder", "unsloth/HunyuanVideo-1.5-FP8"),),
        te_quant_auto = "fp8",
        te_quant_auto_encoders = ("text_encoder",),
        fp16_guard = "native",
        cudnn_benchmark = False,
        filter_reduction_configs = True,
        # Needs the capture-safe forward (diffusion_capture_safe) and the memoized trim (diffusion_attention).
        offload_cuda_graph = True,
    ),
    VideoFamily(
        name = "hunyuanvideo-1.5-720p",
        profile = FamilyProfile(
            scheme_deny = _NVFP4_GATE_FAILED,
            int8_exclude_tokens = _HUNYUAN15_INT8_EXCLUDES,
            nvfp4_zero_row_tokens = _HUNYUAN15_NVFP4_ZERO_ROW_TOKENS,
            preview_factors = "hv15",
        ),
        comfy_flow_shift = 7.0,
        pipeline_class = "HunyuanVideo15Pipeline",
        transformer_class = "HunyuanVideo15Transformer3DModel",
        base_repo = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v",
        unsupported_checkpoints = ((_HV15_I2V_RE, _HV15_I2V_REFUSAL),),
        prequant_repos = (("nvfp4", "unsloth/HunyuanVideo-1.5-NVFP4"),),
        prequant_filenames = (("nvfp4", "HunyuanVideo-1.5-Diffusers-720p_t2v-NVFP4.safetensors"),),
        prequant_resident_gb_by_scheme = (("nvfp4", 4.8),),
        aliases = ("hunyuanvideo-1.5-diffusers-720p_t2v", "hv15-720p"),
        has_audio = False,
        guidance_via_guider = True,
        default_steps = 20,
        default_guidance = 6.0,
        default_num_frames = 121,
        default_fps = 24,
        frame_step = 4,
        resolution_multiple = 16,
        resolution_presets = ((1280, 720), (720, 1280), (960, 960)),
        ui_default_resolution = (1280, 720),
        bf16_components_gb = (16.6, 14.8, 2.4),
        te_prequant_repos = (("fp8", "text_encoder", "unsloth/HunyuanVideo-1.5-FP8"),),
        te_quant_auto = "fp8",
        te_quant_auto_encoders = ("text_encoder",),
        fp16_guard = "native",
        cudnn_benchmark = False,
        filter_reduction_configs = True,
    ),
    VideoFamily(
        name = "cosmos3-nano",
        pipeline_class = "Cosmos3OmniPipeline",
        transformer_class = "Cosmos3OmniTransformer",
        base_repo = "nvidia/Cosmos3-Nano",
        profile = _COSMOS3_NANO_PROFILE,
        has_audio = False,
        default_steps = 35,
        default_guidance = 6.0,
        default_num_frames = 189,
        default_fps = 24,
        # NVIDIA/cosmos docs/reference/models.md, "Generation settings"
        fps_choices = (10, 16, 24, 30),
        frame_step = 4,
        min_num_frames = 5,
        max_num_frames = 397,
        resolution_multiple = 16,
        resolution_presets = (
            (1280, 720),
            (720, 1280),
            (960, 960),
            (1104, 832),
            (832, 1104),
            (832, 480),
            (480, 832),
            (640, 640),
            (736, 544),
            (544, 736),
            *_COSMOS3_256P,
        ),
        duration_presets = (2.0, 5.0, 7.875),
        ui_default_resolution = (832, 480),
        bf16_components_gb = (30.4, 0.0, 1.4),
        supports_torch_compile = False,
        i2v_pipeline_class = "Cosmos3OmniPipeline",
        i2v_fits_first_frame = False,
        supports_video_continuation = True,
        scheduler_overrides = _COSMOS3_NANO_SCHEDULER,
        cudnn_benchmark = False,
        vae_fused_encoder = False,
    ),
    VideoFamily(
        name = "cosmos3-edge",
        pipeline_class = "Cosmos3OmniPipeline",
        transformer_class = "Cosmos3OmniTransformer",
        base_repo = "nvidia/Cosmos3-Edge",
        profile = _COSMOS3_EDGE_PROFILE,
        has_audio = False,
        default_steps = 20,
        default_guidance = 6.0,
        default_num_frames = 121,
        default_fps = 24,
        # 53 and 149 are the 4k+1 counts inside the card's 50-150 frames.
        fps_range = (12, 30),
        frame_step = 4,
        min_num_frames = 53,
        max_num_frames = 149,
        resolution_multiple = 16,
        resolution_presets = (
            (832, 480),
            (480, 832),
            (640, 640),
            (736, 544),
            (544, 736),
            *_COSMOS3_256P,
        ),
        duration_presets = (3.0, 5.0, 6.0),
        ui_default_resolution = (832, 480),
        bf16_components_gb = (6.7, 0.0, 1.4),
        supports_torch_compile = False,
        i2v_pipeline_class = "Cosmos3OmniPipeline",
        i2v_fits_first_frame = False,
        scheduler_overrides = _COSMOS3_EDGE_SCHEDULER,
        call_kwargs = (("add_resolution_template", False), ("add_duration_template", False)),
        cudnn_benchmark = False,
        # The fused encoder moved I2V renders off the card's call.
        vae_fused_encoder = False,
    ),
)


# FastWan, AnyFlow, I2V and conditioning markers count only in the last path segment.
_WAN21_TOKEN = r"(?<![a-z0-9])wan-?2-?1(?![0-9])"
_H3_IMAGE_NOT_VIDEO = (
    "MiniMax-H3-Image is a text-to-image and image-editing model, not a video model. Load it on the Images page "
    "instead."
)
_WAN21_CONDITIONING_REFUSAL = (
    "This is a Wan2.1 conditioning variant (VACE, Fun, MAGREF, Phantom, talking-head, "
    "ControlNet, ReCamMaster, FlashVSR or FlowRVS). Its transformer takes extra control inputs the text-to-video "
    "pipeline does not provide, so Unsloth cannot run it. Load a plain Wan2.1 text-to-video "
    "checkpoint instead."
)
HV15_UPSCALER_REFUSAL = (
    "This is a HunyuanVideo-1.5 upscaler. It makes a finished clip larger and cannot make one from text, so "
    "Unsloth cannot run it. Load a HunyuanVideo-1.5 text-to-video checkpoint (t2v) instead."
)
OVI_REFUSAL = (
    "This is an Ovi checkpoint, a pair of a video and an audio model. Unsloth would run only its video half. "
    "Load Wan-AI/Wan2.2-TI2V-5B-Diffusers, or MiniMaxAI/MiniMax-H3 for video with sound."
)
LTX2_AUDIO_ONLY_REFUSAL = (
    "This is only the audio half of an LTX-2 transformer, so it cannot make a video. Load an LTX-2.3 "
    "checkpoint such as Lightricks/LTX-2.3 instead."
)
_UNSUPPORTED_VIDEO_CHECKPOINTS: tuple[tuple[str, str], ...] = (
    (
        r"(?:^|[/\\])pika[-_ .]h3[-_ .]flex(?:[-_ .]turbo[-_ .]lora)?[/\\]*$",
        "Pika H3 Flex is an add-on (LoRA) for MiniMax-H3, not a model of its own: loaded by itself it would run "
        "without the add-on. Load MiniMaxAI/MiniMax-H3 and add this repo under LoRAs.",
    ),
    (
        r"(?:^|[/\\])(?=[^/\\]*minimax[-_ .]?h3[-_ .]?image)[^/\\]*[/\\]*$",
        _H3_IMAGE_NOT_VIDEO,
    ),
    (
        # Only the dense-attention DMD students run (video_dmd). Every FastWan2.2-TI2V-5B is one: its maker published no
        # sparse-attention release of that size. It also loads from a GGUF file.
        r"(?:^|[/\\])(?=[^/\\]*(?<![a-z0-9])fastwan(?![a-z]))"
        r"(?!(?![^/\\]*(?<![a-z0-9])(?:vsa|qad|lora)(?![a-z0-9]))[^/\\]*(?<![a-z0-9])"
        r"fastwan-?2-2-ti2v-5b(?:(?![a-z0-9])[^/\\]*gguf|[/\\]*$))"
        r"(?!(?![^/\\]*(?:gguf|safetensors))[^/\\]*(?<![a-z0-9])"
        r"fastwan-?2-(?:2-ti2v-5b-fullattn|1-t2v-1-3b)(?![a-z0-9]))[^/\\]*[/\\]*$",
        "This is a FastVideo FastWan checkpoint Unsloth cannot run faithfully: the sparse-attention releases need "
        "FastVideo's own attention kernels, and of the dense-attention DMD students only the Diffusers repos and the "
        "FastWan2.2-TI2V-5B GGUF files load. Load FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers, "
        "Green-Sky/FastWan2.2-TI2V-5B-FullAttn-GGUF or FastVideo/FastWan2.1-T2V-1.3B-Diffusers (3-step students) or "
        "Wan-AI/Wan2.1-T2V-1.3B-Diffusers instead.",
    ),
    (
        r"(?:^|[/\\])(?=[^/\\]*(?<![a-z0-9])anyflow(?![a-z]))[^/\\]*[/\\]*$",
        "This is an NVIDIA AnyFlow checkpoint. AnyFlow is a flow-map distillation of Wan2.1 whose "
        "transformer takes a second (delta) timestep and samples through AnyFlowPipeline with "
        "FlowMapEulerDiscreteScheduler, so the Wan text-to-video pipeline Unsloth loads cannot run it "
        "faithfully. Load Wan-AI/Wan2.1-T2V-1.3B-Diffusers or Wan-AI/Wan2.1-T2V-14B-Diffusers instead.",
    ),
    (
        r"(?:^|[/\\])(?=[^/\\]*"
        + _WAN21_TOKEN
        + r")(?=[^/\\]*(?<![a-z0-9])(?:i2v|flf2v)(?![a-z0-9]))"
        r"[^/\\]*[/\\]*$",
        "This is a Wan2.1 image-to-video checkpoint (I2V-14B 480P / 720P or FLF2V). It generates "
        "from a start frame through its own image-conditioned transformer and a CLIP vision "
        "encoder, which Unsloth does not load yet; image-to-video support is coming. Load a Wan2.1 "
        "text-to-video checkpoint (Wan-AI/Wan2.1-T2V-1.3B-Diffusers or "
        "Wan-AI/Wan2.1-T2V-14B-Diffusers) instead.",
    ),
    (
        r"(?:^|[/\\])(?=[^/\\]*" + _WAN21_TOKEN + r")(?=[^/\\]*(?:(?<![a-z0-9])"
        r"(?:vace|magref|phantom|multitalk|infinitetalk|controlnet|recammaster)|"
        + _WAN21_TOKEN
        + r"-fun)"
        r"(?![a-z0-9]))[^/\\]*[/\\]*$",
        _WAN21_CONDITIONING_REFUSAL,
    ),
    (
        r"(?:^|[/\\])(?=[^/\\]*(?<![a-z0-9])(?:flashvsr|flow-?rvs)(?![a-z0-9]))[^/\\]*[/\\]*$",
        _WAN21_CONDITIONING_REFUSAL,
    ),
    (
        r"(?:^|[/\\])(?=[^/\\]*hunyuan-?video-?1[-.]5)(?=[^/\\]*(?<![a-z0-9])(?:sr|upsampler|upscaler)(?![a-z0-9]))[^/\\]*[/\\]*$",
        HV15_UPSCALER_REFUSAL,
    ),
    (
        r"(?:^|[/\\])(?=[^/\\]*wan)(?=[^/\\]*(?<![a-z0-9])ovi(?:[-.]?\d+(?:[-.]\d+)*)?(?![a-z0-9]))[^/\\]*[/\\]*$",
        OVI_REFUSAL,
    ),
    (
        r"(?:^|[/\\])(?=[^/\\]*(?<![a-z0-9])(?:dramabox|scenema-?audio)(?![a-z0-9]))[^/\\]*[/\\]*$",
        LTX2_AUDIO_ONLY_REFUSAL,
    ),
    (
        r"(?:^|[/\\])unsloth[/\\]+hunyuanvideo-1[-.]5-(?:480|720)p-fp8[/\\]*$",
        "This repo holds only a shrunk copy of the HunyuanVideo-1.5 transformer in a format Unsloth does not read. "
        "Load hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v or "
        "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v instead.",
    ),
    # Cosmos3 non-generators are listed here, not on the family rows, so detection names no family for them.
    *_COSMOS3_UNSUPPORTED,
)


_VIDEO_FP8_REPOS: dict[str, tuple[str, Optional[str]]] = {
    "unsloth/minimax-h3-fp8": ("MiniMaxAI/MiniMax-H3", None),
    "unsloth/ltx-2.3-fp8": ("unsloth/LTX-2.3-FP8", "ltx-2.3-22b-distilled.safetensors"),
}


def fp8_repo_model(repo_id: Optional[str]) -> Optional[tuple[str, Optional[str]]]:
    key = (repo_id or "").strip()
    found = _VIDEO_FP8_REPOS.get(key.lower())
    if found is None or os.path.exists(os.path.expanduser(key)):
        return None
    return found


def unsupported_video_checkpoint_reason(
    *identifiers: Optional[str], wan21_checkpoint: Optional[str] = None
) -> Optional[str]:
    """Why a pick cannot load, or None. wan21_checkpoint (resolved to Wan2.1) is judged as if it named Wan2.1."""
    needles = [normalize_family_name(model_identity(str(i))) for i in identifiers if i]
    if wan21_checkpoint:
        needle = normalize_family_name(str(wan21_checkpoint))
        needles.append(needle)
        name = re.split(r"[/\\]", needle.rstrip("/\\"))[-1]
        # A leading fun marks a Fun release only if it names a version, size, InP or Control.
        generic_fun = re.match(r"fun(?![a-z0-9])", name) and not re.match(
            r"fun-(?:v\d|1-3b|14b|inp|control)", name
        )
        needles.append(("wan2-1-t2v-" if generic_fun else "wan2-1-") + name)
    for needle in needles:
        for pattern, message in _UNSUPPORTED_VIDEO_CHECKPOINTS:
            if re.search(pattern, needle):
                return message
    if any(is_minimax_h3_image_folder(str(identifier)) for identifier in identifiers if identifier):
        return _H3_IMAGE_NOT_VIDEO
    from .diffusion_families import excluded_model_reason

    return next((r for i in identifiers if i and (r := excluded_model_reason(str(i)))), None)


def _token_in_needle(token: str, needle: str) -> bool:
    return token_in_name(token, needle)


def detect_video_family(repo_id: str, override: Optional[str] = None) -> Optional[VideoFamily]:
    if override:
        key = override.strip().lower()
        for fam in _FAMILIES:
            if key == fam.name or key in fam.aliases:
                return fam
        norm = normalize_family_name(key)
        for fam in _FAMILIES:
            if any(normalize_family_name(t) == norm for t in (fam.name, *fam.aliases)):
                return fam
        return None
    memo = _detect_video_family_memo()
    try:
        return memo[repo_id]
    except (KeyError, TypeError):
        pass
    family = _detect_video_family_by_name(repo_id)
    try:
        if len(memo) >= _DETECT_VIDEO_FAMILY_MEMO_MAX:
            memo.clear()
        memo[repo_id] = family
    except TypeError:
        pass
    return family


_DETECT_VIDEO_FAMILY_MEMO_MAX = 8192
_detect_video_family_memo_state: tuple[object, object, dict] = ((), (), {})


def _detect_video_family_memo() -> dict:
    global _detect_video_family_memo_state
    families, unsupported, memo = _detect_video_family_memo_state
    if families is not _FAMILIES or unsupported is not _UNSUPPORTED_VIDEO_CHECKPOINTS:
        memo = {}
        _detect_video_family_memo_state = (_FAMILIES, _UNSUPPORTED_VIDEO_CHECKPOINTS, memo)
    return memo


_H3_IMAGE_CLASSES = frozenset(
    (
        "MiniMaxH3ImagePipeline",
        "MiniMaxH3ImageModularPipeline",
        "MiniMaxH3ImageBlocks",
        "MiniMaxH3ImageTransformer2DModel",
    )
)


def is_minimax_h3_image_folder(path: Optional[str]) -> bool:
    import json

    root = (path or "").strip()
    if not root or not os.path.isdir(root):
        return False
    for name in (
        "model_index.json",
        "modular_model_index.json",
        os.path.join("transformer_diffusers", "config.json"),
        os.path.join("transformer", "config.json"),
    ):
        try:
            target = os.path.join(root, name)
            if not os.path.isfile(target) or os.path.getsize(target) > 1_000_000:
                continue
            with open(target, encoding = "utf-8-sig") as handle:
                payload = json.load(handle)
        except (OSError, ValueError, RecursionError):
            continue
        if not isinstance(payload, dict):
            continue
        if (
            payload.get("_class_name") in _H3_IMAGE_CLASSES
            or payload.get("_blocks_class_name") in _H3_IMAGE_CLASSES
        ):
            return True
        h3 = payload.get("_minimax_h3")
        if isinstance(h3, dict) and str(h3.get("partition", "")).strip().lower() == "image":
            return True
    return False


def _detect_video_family_by_name(repo_id: str) -> Optional[VideoFamily]:
    # I2V / VACE / FastWan names can carry a T2V token; no T2V pipeline may be built over those weights.
    if unsupported_video_checkpoint_reason(repo_id):
        return None
    needle = model_identity(repo_id).lower()
    best: Optional[tuple[VideoFamily, int]] = None
    for fam in _FAMILIES:
        for token in (fam.name, *fam.aliases):
            if _token_in_needle(token, needle) and (best is None or token_length(token) > best[1]):
                best = (fam, token_length(token))
    if best is None:
        return None
    fam = best[0]
    if fam.name == "hunyuanvideo-1.5" and re.search(r"(?:^|[-_./\\])720p", needle):
        for candidate in _FAMILIES:
            if candidate.name == "hunyuanvideo-1.5-720p":
                return candidate
    return fam


def gguf_default_subdir_for_repo(repo_id: Optional[str]) -> Optional[str]:
    needle = (repo_id or "").strip().casefold()
    if not needle:
        return None
    for fam in _FAMILIES:
        if fam.gguf_repo and fam.gguf_default_subdir and fam.gguf_repo.casefold() == needle:
            return fam.gguf_default_subdir
    return None


def gguf_root_label_for_repo(repo_id: Optional[str]) -> Optional[str]:
    needle = (repo_id or "").strip().casefold()
    if not needle:
        return None
    for fam in _FAMILIES:
        if fam.gguf_repo and fam.gguf_root_label and fam.gguf_repo.casefold() == needle:
            return fam.gguf_root_label
    return None


def supported_video_family_names() -> tuple[str, ...]:
    return tuple(fam.name for fam in _FAMILIES)


def pipeline_available_video_families(*, device: Optional[str] = None) -> tuple[VideoFamily, ...]:
    from .diffusion_families import family_selectable
    return tuple(
        fam
        for fam in _FAMILIES
        if family_selectable(fam) and not (device == "mps" and fam.modular_workflow)
    )


@functools.cache
def video_family_capabilities(
    *, detect_device: bool = True
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    # Idle status must not import torch, so provisional and measured catalogs are cached separately.
    from .diffusion_device import resolve_diffusion_device_target
    from .torch_free import torch_absent

    device = resolve_diffusion_device_target().device if detect_device else None
    available = pipeline_available_video_families(device = device)
    if torch_absent():
        from .video_sd_cpp import native_family_names
        native = (*native_family_names(), "minimax-h3")
        available = tuple(fam for fam in available if fam.name in native)
    return (
        tuple(fam.name for fam in available),
        tuple(fam.name for fam in available if fam.modular_workflow),
    )


def unloaded_video_status() -> dict:
    from utils.hardware import hardware as hw
    supported, modular = video_family_capabilities(
        detect_device = hw.DEVICE is not None and hw.torch_was_asked()
    )
    return {"supported_families": list(supported), "modular_families": list(modular)}


def resolve_video_base_repo(
    fam: VideoFamily,
    base_repo: Optional[str],
    repo_id: Optional[str] = None,
) -> str:
    """The caller's base_repo, else the family's; an LTX-2.5 split-release DiT defaults to that release."""
    base = (base_repo or "").strip()
    if not base and fam.name == LTX25_FAMILY and repo_id:
        from .video_ltx25 import ltx25_default_base
        base = ltx25_default_base(repo_id) or ""
    return base or fam.base_repo


def _prequant_base_key(repo_id: Optional[str]) -> str:
    """prequant_variant_repos lookup key: the lowercased upstream id; a video base's mirror maps to it."""
    text = (repo_id or "").strip()
    try:
        from .diffusion_families import canonical_base
    except Exception:  # the fold is an addition; the plain key is the old way
        return text.lower()
    return canonical_base(text).strip().lower()


def video_family_prequant_repo(
    fam: VideoFamily,
    scheme: str,
    base_repo: Optional[str] = None,
) -> Optional[str]:
    if nvfp4_blocked(scheme):
        return None
    base = _prequant_base_key(base_repo)
    if base:
        from .diffusion_own_weights import keeps_own_weights
        if keeps_own_weights(base_repo, getattr(fam, "base_repo", None)):
            return None
        for entry in getattr(fam, "prequant_variant_repos", ()) or ():
            if not isinstance(entry, (tuple, list)) or len(entry) != 3:
                continue
            entry_base, entry_scheme, repo_id = entry
            if _prequant_base_key(entry_base) == base and entry_scheme == scheme and repo_id:
                return repo_id
    for entry in getattr(fam, "prequant_repos", ()) or ():
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            continue
        entry_scheme, repo_id = entry
        if entry_scheme == scheme and repo_id:
            return repo_id
    return None


def video_family_prequant_resident_gb(fam: VideoFamily, scheme: str) -> Optional[float]:
    if nvfp4_blocked(scheme):
        return None
    for entry in getattr(fam, "prequant_resident_gb_by_scheme", ()) or ():
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            continue
        entry_scheme, resident_gb = entry
        if entry_scheme == scheme and resident_gb:
            try:
                return float(resident_gb)
            except (TypeError, ValueError):
                continue
    measured = getattr(fam, "prequant_resident_gb", None)
    try:
        return float(measured) if measured else None
    except (TypeError, ValueError):
        return None


def video_family_prequant_task_specific(fam: VideoFamily, scheme: str, task: str) -> bool:
    wanted = (task or "").strip().lower()
    if not wanted:
        return False
    try:
        from .diffusion_families import family_prequant_filename
        specific = family_prequant_filename(fam, scheme, task = wanted)
    except Exception:  # a bad table is "no artifact", never a 500
        return False
    return specific is not None and specific != family_prequant_filename(fam, scheme)


def video_family_prequant_available(
    fam: VideoFamily,
    scheme: str,
    *,
    task: Optional[str] = None,
    base_repo: Optional[str] = None,
) -> bool:
    if video_family_prequant_repo(fam, scheme, base_repo) is None:
        return False
    wanted = (task or "").strip().lower()
    partition_tasks = {
        (t or "").strip().lower() for t in (getattr(fam, "prequant_partition_tasks", ()) or ())
    }
    if wanted and wanted in partition_tasks:
        return video_family_prequant_task_specific(fam, scheme, wanted)
    return True


def video_family_prequant_schemes(fam: VideoFamily, task: Optional[str] = None) -> tuple[str, ...]:
    schemes: list[str] = []
    for entry in getattr(fam, "prequant_repos", ()) or ():
        if isinstance(entry, (tuple, list)) and len(entry) == 2 and entry[0] not in schemes:
            schemes.append(entry[0])
    for entry in getattr(fam, "prequant_variant_repos", ()) or ():
        if isinstance(entry, (tuple, list)) and len(entry) == 3 and entry[1] not in schemes:
            schemes.append(entry[1])
    if task:
        schemes = [s for s in schemes if video_family_prequant_available(fam, s, task = task)]
    denied = getattr(getattr(fam, "profile", None), "scheme_deny", None) or frozenset()
    # A denied scheme failed a measured gate, though its build is hosted.
    return without_nvfp4([s for s in schemes if s not in denied])


def snap_num_frames(fam: VideoFamily, num_frames: int) -> int:
    step = max(1, fam.frame_step)
    offset = max(1, fam.frame_offset)
    requested = max(offset, fam.min_num_frames, num_frames)
    if fam.max_num_frames is not None:
        requested = min(requested, fam.max_num_frames)
    delta = requested - offset
    if fam.snap_frames_up:
        snapped = ((delta + step - 1) // step) * step + offset
    else:
        snapped = (delta // step) * step + offset
    if fam.max_num_frames is not None:
        snapped = min(snapped, fam.max_num_frames)
    return max(offset, fam.min_num_frames, snapped)


def snap_video_size(fam: VideoFamily, width: int, height: int) -> tuple[int, int]:
    multiple = max(1, fam.resolution_multiple)
    snap = lambda v: max(multiple, (max(1, v) // multiple) * multiple)
    return snap(width), snap(height)


def format_video_resolution_presets(fam: VideoFamily) -> str:
    return ", ".join(f"{w}x{h}" for w, h in fam.resolution_presets)


# Custom-size area is capped at the largest preset's because MiniMax-H3 budgets denoiser residency there.
CUSTOM_VIDEO_MAX_ASPECT = 4.0


def video_custom_size_bounds(fam: VideoFamily) -> Optional[tuple[int, int, float]]:
    presets = [(int(w), int(h)) for w, h in fam.resolution_presets if int(w) > 0 and int(h) > 0]
    if not presets:
        return None
    areas = [w * h for w, h in presets]
    max_aspect = max([CUSTOM_VIDEO_MAX_ASPECT] + [max(w, h) / min(w, h) for w, h in presets])
    return min(min(areas), max(areas) // 2), max(areas), max_aspect


def video_family_limits(fam: VideoFamily) -> dict:
    """What validate_video_request_shape takes, as the status and the model lists show it."""
    limits = {
        "num_frames": fam.default_num_frames,
        "fps": fam.default_fps,
        "fps_range": list(fam.fps_range) if fam.fps_range else None,
        "fps_choices": list(fam.fps_choices),
        "min_num_frames": max(int(fam.frame_offset), int(fam.min_num_frames)),
        "max_num_frames": fam.max_num_frames,
        "frame_step": fam.frame_step,
        "frame_offset": fam.frame_offset,
        "duration_presets": list(fam.duration_presets),
        "resolution_multiple": fam.resolution_multiple,
        "resolution_presets": [list(p) for p in fam.resolution_presets],
    }
    bounds = video_custom_size_bounds(fam)
    if bounds is not None:
        for name, bound in zip(("min_pixels", "max_pixels", "max_aspect"), bounds):
            limits[f"custom_size_{name}"] = bound
    return limits


class VideoShapeError(ValueError):
    """The generate route answers 422 for this; existing callers catch ValueError."""


def video_family_fps_options(fam: VideoFamily) -> Optional[tuple[int, ...]]:
    choices = tuple(sorted({int(f) for f in getattr(fam, "fps_choices", ()) or ()}))
    if choices:
        return choices
    bounds = getattr(fam, "fps_range", None)
    if bounds:
        return tuple(range(int(bounds[0]), int(bounds[1]) + 1))
    return None


def validate_video_fps(fam: VideoFamily, fps: Optional[int]) -> None:
    options = video_family_fps_options(fam)
    if fps is None or options is None or int(fps) in options:
        return
    if getattr(fam, "fps_choices", ()):
        supported = ", ".join(str(f) for f in options)
    else:
        supported = f"{options[0]} to {options[-1]}"
    raise VideoShapeError(
        f"{fps} fps is not a supported frame rate for {fam.name}. Supported: {supported} fps "
        f"(the default is {fam.default_fps})."
    )


def _validate_custom_video_size(fam: VideoFamily, width: int, height: int) -> None:
    bounds = video_custom_size_bounds(fam)
    if bounds is None:
        return
    min_pixels, max_pixels, max_aspect = bounds
    multiple = max(1, fam.resolution_multiple)
    presets = format_video_resolution_presets(fam)
    if width <= 0 or height <= 0 or width % multiple or height % multiple:
        raise VideoShapeError(
            f"{width}x{height} is not a supported resolution for {fam.name}: width and height must "
            f"be multiples of {multiple}. Trained resolutions: {presets}."
        )
    area = width * height
    if area < min_pixels or area > max_pixels:
        raise VideoShapeError(
            f"{width}x{height} is not a supported resolution for {fam.name}: the frame must hold "
            f"between {min_pixels:,} and {max_pixels:,} pixels, near the sizes it was trained at. "
            f"Trained resolutions: {presets}."
        )
    if max(width, height) / min(width, height) > max_aspect + 1e-9:
        raise VideoShapeError(
            f"{width}x{height} is not a supported resolution for {fam.name}: the aspect ratio "
            f"must stay within {max_aspect:g}:1. Trained resolutions: {presets}."
        )


def validate_video_request_shape(
    fam: VideoFamily,
    width: Optional[int] = None,
    height: Optional[int] = None,
    num_frames: Optional[int] = None,
    fps: Optional[int] = None,
) -> None:
    validate_video_fps(fam, fps)
    presets = tuple((int(w), int(h)) for w, h in fam.resolution_presets)
    if presets and (width is not None or height is not None):
        want_w = presets[0][0] if width is None else int(width)
        want_h = presets[0][1] if height is None else int(height)
        if (want_w, want_h) not in presets:
            _validate_custom_video_size(fam, want_w, want_h)
    if num_frames is not None:
        step = max(1, fam.frame_step)
        offset = max(1, fam.frame_offset)
        count = int(num_frames)
        ceiling = MAX_VIDEO_NUM_FRAMES
        if fam.max_num_frames is not None:
            ceiling = min(ceiling, int(fam.max_num_frames))
        floor = max(offset, int(fam.min_num_frames))
        if count < offset or (count - offset) % step != 0:
            # From the lattice, not snap_num_frames, which floors for some families and ceils for others.
            below = offset + max(0, (count - offset) // step) * step
            above = below + step
            loadable = [n for n in (below, above) if floor <= n <= ceiling]
            if len(loadable) == 2:
                nearest = f"the nearest supported counts are {loadable[0]} and {loadable[1]}"
            elif len(loadable) == 1:
                nearest = f"the nearest supported count is {loadable[0]}"
            else:
                nearest = f"supported counts run from {floor} to {ceiling}"
            raise VideoShapeError(
                f"{count} is not a supported frame count for {fam.name}. Its VAE compresses time by "
                f"{step}, so a frame count must be k * {step} + {offset}; {nearest} "
                f"(the default is {fam.default_num_frames})."
            )
        if count < floor or count > ceiling:
            raise VideoShapeError(
                f"{count} is not a supported frame count for {fam.name}. "
                f"Supported counts run from {floor} to {ceiling} "
                f"(the default is {fam.default_num_frames})."
            )


def video_family_accepts_first_frame(fam: VideoFamily) -> bool:
    return bool(
        getattr(fam, "supports_keyframes", False)
        or getattr(fam, "i2v_pipeline_class", None)
        or "first" in (getattr(fam, "native_frames", None) or ())
    )


def video_family_accepts_last_frame(fam: VideoFamily) -> bool:
    if "last" in (getattr(fam, "native_frames", None) or ()):
        return True
    return bool(getattr(fam, "supports_keyframes", False)) and bool(
        getattr(fam, "accepts_last_frame", True)
    )


def video_family_uses_i2v_pipeline(fam: VideoFamily) -> bool:
    return bool(
        getattr(fam, "i2v_pipeline_class", None) or getattr(fam, "native_frames", None)
    ) and not getattr(fam, "supports_keyframes", False)


def _identifier_blob(identifiers: tuple[Optional[str], ...]) -> list[str]:
    return [model_identity(str(i).strip()).lower() for i in identifiers if i and str(i).strip()]


def video_checkpoint_refusal(fam: VideoFamily, *identifiers: Optional[str]) -> Optional[str]:
    """The last segment is also judged alone: an LTX-2 folder must not excuse an LTX-Video 0.9 file."""
    names = _identifier_blob(identifiers)
    joined = " | ".join(names)
    pick = os.path.basename(names[-1].replace("\\", "/").rstrip("/")) if names else ""
    for entry in getattr(fam, "unsupported_checkpoints", ()) or ():
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            continue
        pattern, message = entry
        try:
            if any(text and re.search(pattern, text) for text in (pick, joined)):
                return str(message)
        except re.error:
            continue
    return None


def video_i2v_call_kwargs(fam: VideoFamily, *identifiers: Optional[str]) -> dict[str, object]:
    names = _identifier_blob(identifiers)
    for entry in getattr(fam, "i2v_call_kwargs", ()) or ():
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            continue
        pattern, pairs = entry
        try:
            if any(re.search(pattern, name) for name in names):
                return {str(k): v for k, v in pairs}
        except (re.error, TypeError, ValueError):
            continue
    return {}


def snap_canvas_within_cap(
    width: float, height: float, multiple: int, max_pixels: int
) -> tuple[int, int]:
    """The frontend's matchedCanvas mirrors this."""
    import math

    def down(value: float) -> int:
        return max(multiple, math.floor(value / multiple) * multiple)

    def near(value: float) -> int:
        return max(multiple, math.floor(value / multiple + 0.5) * multiple)

    w, h = near(width), near(height)
    if w * h <= max_pixels:
        return w, h
    target = math.log(width / height)
    fits = [
        (cw, ch)
        for cw, ch in ((down(width), h), (w, down(height)), (down(width), down(height)))
        if cw * ch <= max_pixels
    ]
    if not fits:
        return down(width), down(height)
    return max(fits, key = lambda wh: (wh[0] * wh[1], -abs(math.log(wh[0] / wh[1]) - target)))


def first_frame_canvas(
    fam: VideoFamily, aspect_width: float, aspect_height: float
) -> tuple[int, int]:
    """Ties keep table order so the family default wins."""
    import math

    if aspect_width <= 0 or aspect_height <= 0:
        raise ValueError(
            f"The first frame has no usable aspect ratio ({aspect_width}x{aspect_height})."
        )
    presets = tuple((int(w), int(h)) for w, h in fam.resolution_presets)
    if not presets:
        return snap_video_size(fam, int(aspect_width), int(aspect_height))
    target = math.log(aspect_width / aspect_height)
    return min(presets, key = lambda wh: abs(math.log(wh[0] / wh[1]) - target))


def validate_video_keyframe_conditioning(
    fam: VideoFamily,
    h3_task: Optional[str],
    *,
    has_keyframes: bool,
    has_last_frame: bool = False,
) -> None:
    if not (has_keyframes or has_last_frame):
        return
    from .video_minimax_h3 import H3_TASK_REFERENCES

    if not video_family_accepts_first_frame(fam):
        raise ValueError(
            f"{fam.name} generates from the prompt alone; it takes no first or last frame."
        )
    if has_last_frame and not video_family_accepts_last_frame(fam):
        raise ValueError(f"{fam.name} animates from a first frame only; it takes no last frame.")
    if h3_task == H3_TASK_REFERENCES:
        raise ValueError(
            "This MiniMax-H3 is loaded for references, so it cannot start or end on a picture. "
            "Load MiniMax-H3 for first and last frames (fl2va), or send the picture as a reference."
        )


VIDEO_CONTINUATION_KEEP = ("last", "first")
DEFAULT_VIDEO_CONTINUATION_KEEP = "last"
# Pixel frames kept clean: latent indexes (0, 1) under the Wan2.2 VAE's 4x temporal compression.
COSMOS3_CONTINUATION_FRAMES = 5


def validate_video_continuation(
    fam: VideoFamily,
    *,
    has_video: bool,
    keep: Optional[str] = None,
    has_keyframes: bool = False,
    has_references: bool = False,
    num_frames: Optional[int] = None,
) -> None:
    if not has_video:
        if keep is not None:
            raise ValueError("continuation_keep needs a continuation_video.")
        return
    if not fam.supports_video_continuation:
        raise ValueError(f"{fam.name} takes no input video, so it cannot continue a clip.")
    if keep is not None and keep not in VIDEO_CONTINUATION_KEEP:
        raise ValueError("continuation_keep must be 'last' or 'first'.")
    if has_keyframes or has_references:
        raise ValueError(
            "A clip to continue cannot be combined with a start frame, end frame or references."
        )
    if num_frames is not None and num_frames <= COSMOS3_CONTINUATION_FRAMES:
        raise VideoShapeError(
            f"Continuing a clip keeps its {COSMOS3_CONTINUATION_FRAMES} frames, so the length must be more than "
            f"{COSMOS3_CONTINUATION_FRAMES} frames to generate anything; got {num_frames}."
        )


def validate_video_flow_controls(
    fam: VideoFamily,
    flow_shift: Optional[float],
    audio_flow_shift: Optional[float],
    *,
    engine: Optional[str] = None,
) -> None:
    if flow_shift is not None and fam.default_flow_shift is None:
        raise ValueError(f"{fam.name} does not expose a video flow_shift control.")
    if audio_flow_shift is not None and fam.default_audio_flow_shift is None:
        raise ValueError(f"{fam.name} does not expose an audio_flow_shift control.")
    if (
        audio_flow_shift is not None
        and engine == "sd_cpp"
        and audio_flow_shift != fam.default_audio_flow_shift
    ):
        raise ValueError(
            "stable-diffusion.cpp derives the audio schedule against a fixed "
            f"{fam.default_audio_flow_shift:g} shift, so audio_flow_shift needs the "
            "Diffusers engine."
        )


def validate_video_reference_conditioning(
    fam: VideoFamily,
    h3_task: Optional[str],
    *,
    has_references: bool,
    reference_image_size: Optional[str] = None,
    engine: Optional[str] = None,
) -> None:
    """ref2va has no text-only denoiser; pass engine so unservable references are refused before eviction."""
    from .video_minimax_h3 import H3_REF_SIZE_MATCH, H3_REF_SIZE_MAX, H3_TASK_REFERENCES

    if not has_references:
        if h3_task == H3_TASK_REFERENCES:
            raise ValueError(
                "This MiniMax-H3 is loaded for references. Add at least one reference picture or "
                "video, or load MiniMax-H3 for first and last frames (fl2va) to make a clip from "
                "text."
            )
        return
    if not fam.supports_references:
        raise ValueError(f"{fam.name} takes no reference images, videos or audio.")
    if h3_task != H3_TASK_REFERENCES:
        raise ValueError(
            "This MiniMax-H3 is loaded for first and last frames, so it takes no references. "
            "Load MiniMax-H3 for references (ref2va)."
        )
    policy = (reference_image_size or H3_REF_SIZE_MATCH).strip().lower()
    if policy not in (H3_REF_SIZE_MATCH, H3_REF_SIZE_MAX):
        raise ValueError(
            f"reference_image_size must be '{H3_REF_SIZE_MATCH}' or '{H3_REF_SIZE_MAX}'."
        )
    if policy == H3_REF_SIZE_MAX and engine == "sd_cpp":
        raise ValueError(
            "stable-diffusion.cpp scales every reference to the generation's pixel area, so "
            f"'{H3_REF_SIZE_MAX}' reference sizing needs the Diffusers engine. Use "
            f"'{H3_REF_SIZE_MATCH}' with this checkpoint."
        )


# (steps, guidance) per variant, matched by substring, most specific first.
_VIDEO_GENERATION_DEFAULTS: tuple[tuple[str, int, float], ...] = (
    # FastWan DMD students: 3 trained timesteps, no CFG; must precede every Wan key.
    ("fastwan2.2-ti2v-5b", 3, 1.0),
    ("fastwan2.1-t2v-1.3b", 3, 1.0),
    ("cosmos3-nano", 35, 6.0),
    ("cosmos3-edge", 20, 6.0),
    ("pdd", 8, 1.0),
    ("distilled", 8, 1.0),
    ("fusionx", 8, 1.0),
    ("ltx", 40, 4.0),
    ("a14b", 20, 3.5),
    ("wan2.2-14b", 20, 3.5),
    ("wan2.2-t2v", 20, 3.5),
    ("wan2.1-t2v-14b", 20, 6.0),
    ("wan2.1-14b", 20, 6.0),
    ("wan21-t2v-14b", 20, 6.0),
    ("wan21-14b", 20, 6.0),
    ("wan2.1", 30, 6.0),
    ("wan21", 30, 6.0),
    ("wan", 20, 5.0),
    ("hunyuanvideo", 20, 6.0),
)
# Wan and FusionX keys count only in the model or file name.
_NAME_SEGMENT_DEFAULT_KEYS = frozenset(
    k
    for k, _s, _g in _VIDEO_GENERATION_DEFAULTS
    if k.startswith(("wan", "fastwan", "fusionx", "pdd", "cosmos3"))
)
# A Wan file under /models/pdd/ would otherwise silently run 8 steps at CFG 1.
_FAMILY_SCOPED_DEFAULT_KEYS = {"pdd": "minimax-h3"}


def _family_recipe(family: Optional[str]) -> Optional[tuple[int, float]]:
    return next(
        ((fam.default_steps, fam.default_guidance) for fam in _FAMILIES if fam.name == family), None
    )


@functools.lru_cache(maxsize = 512)
def default_video_generation_params(
    *identifiers: Optional[str],
    fallback: tuple[int, float] = (40, 4.0),
    family: Optional[str] = None,
) -> tuple[int, float]:
    if family == LTX25_FAMILY:
        return LTX25_DEV_DEFAULTS if ltx25_is_dev(*identifiers) else LTX25_DISTILLED_DEFAULTS
    variant = video_generation_variant(*identifiers, family = family)
    if variant == "ltx" and ltx_named_version(*identifiers) == "2.3":
        recipe = LTX23_DEV_DEFAULTS
    else:
        recipe = next(
            (row[1:] for row in _VIDEO_GENERATION_DEFAULTS if row[0] == variant), fallback
        )
        if variant is not None and recipe[0] >= FULL_LENGTH_STEPS:
            recipe = _family_recipe(family) or recipe
    if variant is not None and recipe[0] < FULL_LENGTH_STEPS:
        return recipe
    steps = fast_name_steps("video", identifiers, _names_video_model)
    return recipe if steps is None else (steps, 1.0)


@functools.lru_cache(maxsize = 1)
def unlisted_video_families() -> tuple[VideoFamily, ...]:
    return tuple(fam for fam in _FAMILIES if video_generation_variant(fam.name) is None)


def _names_video_model(segment: str) -> bool:
    folded = normalize_family_name(segment)
    return video_generation_variant(segment) is not None or any(
        fam.name in folded for fam in unlisted_video_families()
    )


# Lightricks' LTX_2_3_PARAMS (ltx-pipelines utils/constants.py) has 30 steps; its guidance 3 looked worse than 4.
LTX23_DEV_DEFAULTS: tuple[int, float] = (30, 4.0)
LTX25_DISTILLED_DEFAULTS: tuple[int, float] = (8, 1.0)
LTX25_DEV_DEFAULTS: tuple[int, float] = (30, 3.0)
_LTX25_DEV = re.compile(r"(?<![a-z0-9])(?:dev|full|sft)(?![a-z0-9])|transformer_full")
_LTX25_DISTILLED = re.compile(r"(?<![a-z0-9])distill")


def ltx_named_version(*identifiers: Optional[str]) -> Optional[str]:
    """The pick comes before its base repo, and a file name before the folders it lies in."""
    for identifier in identifiers:
        for segment in reversed(re.split(r"[\\/]", model_identity(identifier))):
            version = ltx_name_version(segment)
            if version is not None:
                return version
    return None


def default_negative_prompt_for(fam: Any, *identifiers: Optional[str]) -> Optional[str]:
    if fam.name == "ltx-2" and ltx_named_version(*identifiers) == "2.3":
        return _LTX23_NEGATIVE_PROMPT
    return getattr(fam, "default_negative_prompt", None)


def ltx25_is_dev(*identifiers: Optional[str]) -> bool:
    for identifier in identifiers:
        leaf = _ltx_leaf(identifier).lower()
        if _LTX25_DISTILLED.search(leaf):
            return False
        if _LTX25_DEV.search(leaf):
            return True
    return False


def video_generation_variant(
    *identifiers: Optional[str], family: Optional[str] = None
) -> Optional[str]:
    for identifier in identifiers:
        whole = model_identity(identifier).lower()
        name = whole.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        for key, _steps, _guidance in _VIDEO_GENERATION_DEFAULTS:
            scope = _FAMILY_SCOPED_DEFAULT_KEYS.get(key)
            if scope is not None and family != scope:
                continue
            needle = name if key in _NAME_SEGMENT_DEFAULT_KEYS else whole
            if re.search(r"(?<![a-z])" + re.escape(key), needle) or re.search(
                r"(?<![a-z])" + re.escape(normalize_family_name(key)), normalize_family_name(needle)
            ):
                return key
    return None
