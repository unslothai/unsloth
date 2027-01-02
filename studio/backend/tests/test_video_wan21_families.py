# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The header fixture holds real Hub tensor names and shapes, first block of each stack only."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from core.inference import diffusion_content as dc
from core.inference import video_families as vf

from ._whole_model_files import write_whole

_HEADERS = json.loads(
    (Path(__file__).parent / "fixtures" / "wan21_checkpoint_headers.json").read_text(
        encoding = "utf-8"
    )
)

_I2V = "image-to-video"
_VARIANT = "conditioning variant"
_FASTWAN = "FastWan"
_ANYFLOW = "NVIDIA AnyFlow checkpoint"

# Rows above the marker must not move; the Wan2.1 rows below all detected None on main.
_TABLE = [
    ("Wan-AI/Wan2.2-TI2V-5B-Diffusers", "wan2.2-ti2v-5b"),
    ("Wan-AI/Wan2.2-TI2V-5B", "wan2.2-ti2v-5b"),
    ("unsloth/Wan2.2-TI2V-5B-GGUF", "wan2.2-ti2v-5b"),
    ("QuantStack/Wan2.2-TI2V-5B-GGUF/Wan2.2-TI2V-5B-Q4_K_M.gguf", "wan2.2-ti2v-5b"),
    ("wan2.2_ti2v_5B_fp16.safetensors", "wan2.2-ti2v-5b"),
    ("Wan-AI/Wan2.2-T2V-A14B-Diffusers", "wan2.2-t2v-a14b"),
    ("Wan-AI/Wan2.2-T2V-A14B", "wan2.2-t2v-a14b"),
    (
        "QuantStack/Wan2.2-T2V-A14B-GGUF/HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf",
        "wan2.2-t2v-a14b",
    ),
    ("wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors", "wan2.2-t2v-a14b"),
    ("Wan2_2-T2V-A14B-LOW_fp8_e4m3fn_scaled_KJ.safetensors", "wan2.2-t2v-a14b"),
    ("Wan-AI/Wan2.2-I2V-A14B-Diffusers", None),
    # The dense-attention DMD student (video_dmd); the sparse FastWan releases below stay refused.
    ("FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers", "wan2.2-ti2v-5b"),
    ("Lightricks/LTX-2", "ltx-2"),
    ("Lightricks/LTX-2.3", "ltx-2"),
    ("unsloth/LTX-2.3-GGUF", "ltx-2"),
    ("hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v", "hunyuanvideo-1.5"),
    ("hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v", "hunyuanvideo-1.5-720p"),
    ("hunyuanvideo1.5_720p_t2v_fp16.safetensors", "hunyuanvideo-1.5-720p"),
    ("tencent/HunyuanVideo", None),
    ("MiniMaxAI/MiniMax-H3", "minimax-h3"),
    ("unsloth/MiniMax-H3-GGUF", "minimax-h3"),
    ("minimax_h3_fl2va_int8_convrot.safetensors", "minimax-h3"),
    # ---- Wan2.1 (None on main for every row) ----
    ("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "wan2.1-t2v-1.3b"),
    ("Wan-AI/Wan2.1-T2V-1.3B", "wan2.1-t2v-1.3b"),
    ("Wan-AI/Wan2.1-T2V-14B-Diffusers", "wan2.1-t2v-14b"),
    ("Wan-AI/Wan2.1-T2V-14B", "wan2.1-t2v-14b"),
    (
        "Comfy-Org/Wan_2.1_ComfyUI_repackaged/split_files/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors",
        "wan2.1-t2v-1.3b",
    ),
    (
        "Comfy-Org/Wan_2.1_ComfyUI_repackaged/split_files/diffusion_models/wan2.1_t2v_14B_fp8_scaled.safetensors",
        "wan2.1-t2v-14b",
    ),
    ("city96/Wan2.1-T2V-14B-gguf", "wan2.1-t2v-14b"),
    ("city96/Wan2.1-T2V-14B-gguf/wan2.1-t2v-14b-Q4_K_M.gguf", "wan2.1-t2v-14b"),
    ("samuelchristlie/Wan2.1-T2V-1.3B-GGUF/Wan2.1-T2V-1.3B-Q8_0.gguf", "wan2.1-t2v-1.3b"),
    (
        "QuantStack/Wan2.1_T2V_14B_FusionX-GGUF/Wan2.1_T2V_14B_FusionX-Q4_K_M.gguf",
        "wan2.1-t2v-14b",
    ),
    ("Kijai/WanVideo_comfy/Wan2_1-T2V-1_3B_bf16.safetensors", "wan2.1-t2v-1.3b"),
    ("someone/wan21-14b-gguf", "wan2.1-t2v-14b"),
    ("someone/wan21-1.3b-gguf/wan21-1.3b-Q8_0.gguf", "wan2.1-t2v-1.3b"),
    ("Kijai/WanVideo_comfy/Wan2_1-T2V-14B_fp8_e4m3fn.safetensors", "wan2.1-t2v-14b"),
    ("Wan-AI/Wan2.1-I2V-14B-480P-Diffusers", None),
    ("Wan-AI/Wan2.1-I2V-14B-720P-Diffusers", None),
    ("city96/Wan2.1-I2V-14B-480P-gguf/wan2.1-i2v-14b-480p-Q4_K_M.gguf", None),
    ("Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers", None),
    ("Wan-AI/Wan2.1-VACE-14B-diffusers", None),
    ("QuantStack/Wan2.1_T2V_14B_FusionX_VACE-GGUF", None),
    ("lym00/Wan2.1_T2V_1.3B_SelfForcing_VACE-GGUF", None),
    ("TheDenk/wan2.1-t2v-1.3b-controlnet-canny-v1", None),
    ("FastVideo/FastWan2.1-T2V-1.3B-Diffusers", "wan2.1-t2v-1.3b"),
    ("FastVideo/FastWan2.1-T2V-14B-Diffusers", None),
]


@pytest.mark.parametrize("identifier, expected", _TABLE)
def test_detection_table(identifier, expected):
    fam = vf.detect_video_family(identifier)
    assert (fam.name if fam else None) == expected


@pytest.mark.parametrize(
    "identifier, reason",
    [
        ("Wan-AI/Wan2.1-I2V-14B-480P-Diffusers", _I2V),
        ("Wan-AI/Wan2.1-I2V-14B-720P", _I2V),
        ("wan2.1_i2v_480p_14B_fp8_scaled.safetensors", _I2V),
        ("city96/Wan2.1-I2V-14B-720P-gguf", _I2V),
        ("Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers", _I2V),
        ("Wan-AI/Wan2.1-VACE-1.3B", _VARIANT),
        ("wan2.1_fun_inp_1.3B_bf16.safetensors", _VARIANT),
        ("QuantStack/Wan2.1_T2V_14B_FusionX_VACE-GGUF", _VARIANT),
        ("alibaba-pai/Wan2.1-Fun-1.3B-InP", _VARIANT),
        ("alibaba-pai/Wan2.1-Fun-V1.1-14B-Control", _VARIANT),
        ("/models/Wan2.1-VACE-14B-diffusers/", _VARIANT),
        ("FlashVSR/Wan2_1-T2V-1_3B_FlashVSR_fp32.safetensors", _VARIANT),
        ("FlashVSR/FlashVSR_v1.1_transformer_bf16.safetensors", _VARIANT),
        ("JunhaoZhuang/FlashVSR-v1.1", _VARIANT),
        ("FlowRVS/wan21_1.3b_flow_rvs_bf16.safetensors", _VARIANT),
        ("xmz111/FlowRVS", _VARIANT),
        ("hunyuanvideo1.5_720p_sr_distilled_fp16.safetensors", "upscaler"),
        ("hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-1080p_sr_distilled", "upscaler"),
        (
            "DeepBeepMeep/HunyuanVideo1.5/hunyuan_video_1.5_upsampler_720_bf16.safetensors",
            "upscaler",
        ),
        ("TI2V/Ovi/Wan2_2-5B-Ovi_960x960_fp8_e4m3fn_scaled_KJ.safetensors", "Ovi checkpoint"),
        ("DeepBeepMeep/Wan2.2/wan2.2_ovi1_1_video_10B_bf16.safetensors", "Ovi checkpoint"),
        ("DeepBeepMeep/LTX-2/dramabox-dit-v1_bf16.safetensors", "audio half"),
        ("DeepBeepMeep/LTX-2/scenema-audio-transformer_bf16.safetensors", "audio half"),
        ("FastVideo/FastWan2.1-T2V-14B-Diffusers", _FASTWAN),
        ("FastVideo/FastWan-QAD-1.3B", _FASTWAN),
    ],
)
def test_unsupported_wan21_checkpoints_name_their_reason(identifier, reason):
    message = vf.unsupported_video_checkpoint_reason(identifier)
    assert message is not None and reason in message
    assert vf.detect_video_family(identifier) is None


@pytest.mark.parametrize("identifier, expected", [row for row in _TABLE if row[1] is not None])
def test_supported_names_carry_no_refusal(identifier, expected):
    assert vf.unsupported_video_checkpoint_reason(identifier) is None


@pytest.mark.parametrize(
    "identifier, expected",
    [
        ("fun/Wan2.1-T2V-14B-Diffusers", "wan2.1-t2v-14b"),
        ("someone/Wan2.1-T2V-14B-fun-style", "wan2.1-t2v-14b"),
        ("/home/fun/models/Wan2.1-T2V-1.3B-Diffusers", "wan2.1-t2v-1.3b"),
        ("vace-lab/Wan2.1-T2V-1.3B-Diffusers", "wan2.1-t2v-1.3b"),
        ("i2v-lab/Wan2.1-T2V-14B-Diffusers", "wan2.1-t2v-14b"),
        ("/home/i2v/models/Wan2.1-T2V-14B-Diffusers", "wan2.1-t2v-14b"),
        ("/data/flf2v/Wan2.1-T2V-1.3B-Diffusers/", "wan2.1-t2v-1.3b"),
        ("/home/fastwan/models/Wan2.1-T2V-1.3B-Diffusers", "wan2.1-t2v-1.3b"),
        ("fastwanderers/Wan2.1-T2V-14B-Diffusers", "wan2.1-t2v-14b"),
        ("sr/hunyuanvideo1.5_480p_t2v_fp16.safetensors", "hunyuanvideo-1.5"),
        ("upsampler/hunyuanvideo1.5_480p_t2v_fp16.safetensors", "hunyuanvideo-1.5"),
        ("ovi/Wan2_2-TI2V-5B_fp8_e4m3fn.safetensors", "wan2.2-ti2v-5b"),
        ("flashvsr/Wan2.1-T2V-1.3B-Diffusers", "wan2.1-t2v-1.3b"),
        ("flowrvs/Wan2.1-T2V-1.3B-Diffusers", "wan2.1-t2v-1.3b"),
        ("dramabox/ltx-2.3-22b-dev.safetensors", "ltx-2"),
        ("scenema-audio/ltx-2.3-22b-dev.safetensors", "ltx-2"),
    ],
)
def test_conditioning_markers_outside_the_model_name_do_not_refuse(identifier, expected):
    assert vf.unsupported_video_checkpoint_reason(identifier) is None
    assert vf.detect_video_family(identifier).name == expected


def test_comfyui_template_defaults():
    for name, presets, steps, shift in (
        ("wan2.1-t2v-1.3b", ((832, 480), (480, 832)), 30, 8.0),
        ("wan2.1-t2v-14b", ((832, 480), (1280, 720), (480, 832), (720, 1280)), 20, 5.0),
    ):
        fam = vf.detect_video_family("", override = name)
        assert fam.pipeline_class == "WanPipeline"
        assert fam.transformer_class == "WanTransformer3DModel"
        assert not fam.is_moe and fam.transformer2_class is None
        assert (fam.default_steps, fam.default_guidance) == (steps, 6.0)
        assert fam.comfy_flow_shift == shift
        assert (fam.default_num_frames, fam.default_fps, fam.frame_step) == (33, 16, 4)
        assert fam.resolution_presets == presets and fam.resolution_multiple == 16
        assert fam.vae_force_fp32 and not fam.cudnn_benchmark
        vf.validate_video_request_shape(fam, 832, 480, 33)
        with pytest.raises(vf.VideoShapeError):
            vf.validate_video_request_shape(fam, 832, 480, 32)
    assert vf.detect_video_family("", override = "wan2.1-t2v-14b").base_repo == (
        "Wan-AI/Wan2.1-T2V-14B-Diffusers"
    )
    assert vf.detect_video_family("", override = "wan2_1_t2v_1_3b").name == "wan2.1-t2v-1.3b"


@pytest.mark.parametrize(
    "ids, expected",
    [
        (("Wan-AI/Wan2.1-T2V-1.3B-Diffusers",), (30, 6.0)),
        (("wan2.1-t2v-14b-Q4_K_M.gguf", "city96/Wan2.1-T2V-14B-gguf"), (20, 6.0)),
        (("wan2.1_t2v_14B_fp8_scaled.safetensors",), (20, 6.0)),
        ((None, "Wan-AI/Wan2.1-T2V-14B-Diffusers"), (20, 6.0)),
        (("Wan2_1-T2V-1_3B_bf16.safetensors",), (30, 6.0)),
        (("wan21-t2v-1.3b-Q8_0.gguf",), (30, 6.0)),
        (("Wan21_T2V_14B_fp8.safetensors",), (20, 6.0)),
        (("someone/wan21-14b-gguf",), (20, 6.0)),
        (
            ("Wan2.1_T2V_14B_FusionX-Q4_K_M.gguf", "QuantStack/Wan2.1_T2V_14B_FusionX-GGUF"),
            (8, 1.0),
        ),
        (("wan21-lab/HunyuanVideo-1.5-Diffusers-480p_t2v",), (20, 6.0)),
        (("fusionx-lab/HunyuanVideo-1.5-Diffusers-480p_t2v",), (20, 6.0)),
        (("/models/FusionX/wan2.1-t2v-14b-Q4_K_M.gguf",), (20, 6.0)),
        (("/home/wan2.1/models/HunyuanVideo-1.5-Diffusers-480p_t2v",), (20, 6.0)),
        (("/models/wan2.1-t2v-14b/",), (20, 6.0)),
        ((None, "Wan-AI/Wan2.2-TI2V-5B-Diffusers"), (20, 5.0)),
        ((None, "Wan-AI/Wan2.2-T2V-A14B-Diffusers"), (20, 3.5)),
        (("wan2.2-ti2v-5b-Q4_K_M.gguf",), (20, 5.0)),
        (("Lightricks/LTX-2",), (40, 4.0)),
    ],
)
def test_generation_defaults(ids, expected):
    assert vf.default_video_generation_params(*ids) == expected


def test_registry_lists_the_new_families_after_the_existing_ones():
    names = vf.supported_video_family_names()
    assert names[-4:-2] == ("hunyuanvideo-1.5", "hunyuanvideo-1.5-720p")
    assert "wan2.1-t2v-1.3b" in names and "wan2.1-t2v-14b" in names
    for fam in ("wan2.1-t2v-1.3b", "wan2.1-t2v-14b"):
        assert dc.family_page(fam) == dc.PAGE_VIDEO


def _row(suffix: str) -> dict:
    return next(v for k, v in _HEADERS.items() if k.endswith(suffix))


@pytest.mark.parametrize(
    "suffix, role, family",
    [
        ("wan2.1_t2v_1.3B_bf16.safetensors", dc.ROLE_DIT, "wan2.1-t2v-1.3b"),
        ("Wan2.1-T2V-1.3B-Q8_0.gguf", dc.ROLE_DIT, "wan2.1-t2v-1.3b"),
        # The 14B stack has an A14B expert's keys exactly: the header alone keeps main's answer.
        ("wan2.1_t2v_14B_fp8_scaled.safetensors", dc.ROLE_DIT, "wan2.2-t2v-a14b"),
        ("wan2.1-t2v-14b-Q4_K_M.gguf", dc.ROLE_DIT, "wan2.2-t2v-a14b"),
        ("Wan2.1_T2V_14B_FusionX-Q4_K_M.gguf", dc.ROLE_DIT, "wan2.2-t2v-a14b"),
        ("wan2.1_i2v_480p_14B_fp8_scaled.safetensors", dc.ROLE_DIT, None),
        ("wan2.1-i2v-14b-480p-Q4_K_M.gguf", dc.ROLE_DIT, None),
        ("wan2.1_vace_1.3B_fp16.safetensors", dc.ROLE_DIT, None),
        ("wan2.1_fun_inp_1.3B_bf16.safetensors", dc.ROLE_DIT, None),
        ("wan_2.1_vae.safetensors", dc.ROLE_VAE, None),
    ],
)
def test_header_classification(suffix, role, family):
    row = _row(suffix)
    info = dc.classify_tensors(row["shapes"], row["meta"])
    assert (info.role, info.family) == (role, family)


def _write_safetensors(path: Path, shapes: dict) -> Path:
    header = {k: {"dtype": "BF16", "shape": v, "data_offsets": [0, 0]} for k, v in shapes.items()}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)
    return path


def test_name_picks_wan21_14b_over_the_a14b_header(tmp_path):
    shapes = _row("wan2.1_t2v_14B_fp8_scaled.safetensors")["shapes"]
    _write_safetensors(tmp_path / "wan2.1_t2v_14B_fp8_scaled.safetensors", shapes)
    _write_safetensors(tmp_path / "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors", shapes)
    _write_safetensors(tmp_path / "renamed.safetensors", shapes)
    resolve = lambda f: dc.resolve_family_with_content(  # noqa: E731
        (vf.detect_video_family(f).name if vf.detect_video_family(f) else None),
        str(tmp_path / f),
        dc.PAGE_VIDEO,
    )[0]
    assert resolve("wan2.1_t2v_14B_fp8_scaled.safetensors") == "wan2.1-t2v-14b"
    assert resolve("wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors") == "wan2.2-t2v-a14b"
    assert resolve("renamed.safetensors") == "wan2.2-t2v-a14b"


def test_file_name_outranks_the_folder_for_a_14b_header(tmp_path):
    from core.inference.video import _detect_load_family

    shapes = _row("wan2.1_t2v_14B_fp8_scaled.safetensors")["shapes"]
    folder = tmp_path / "Wan2.1-T2V-14B"
    folder.mkdir()
    _write_safetensors(folder / "Wan2.2-T2V-A14B-HighNoise-fp8.safetensors", shapes)
    _write_safetensors(folder / "model-fp8.safetensors", shapes)
    assert _detect_load_family(
        str(folder), "Wan2.2-T2V-A14B-HighNoise-fp8.safetensors", None
    ).name == ("wan2.2-t2v-a14b")
    assert _detect_load_family(
        str(folder / "Wan2.2-T2V-A14B-HighNoise-fp8.safetensors"), None, None
    ).name == ("wan2.2-t2v-a14b")
    assert _detect_load_family(str(folder), "model-fp8.safetensors", None).name == "wan2.1-t2v-14b"


@pytest.mark.parametrize(
    "repo, filename, expected",
    [
        ("someorg/Wan2.2-T2V-A14B-GGUF", "Wan2.1-T2V-14B-Q4_K_M.gguf", "wan2.1-t2v-14b"),
        ("someorg/Wan2.1-T2V-14B-GGUF", "Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf", "wan2.2-t2v-a14b"),
        ("someorg/Wan2.1-T2V-14B-GGUF", "model-Q4_K_M.gguf", "wan2.1-t2v-14b"),
        ("city96/Wan2.1-T2V-14B-gguf", "wan2.1-t2v-14b-Q4_K_M.gguf", "wan2.1-t2v-14b"),
        ("org/Wan2.2-TI2V-5B-GGUF", "Wan2.1-T2V-1.3B-Q8_0.gguf", "wan2.1-t2v-1.3b"),
        ("org/Wan2.1-T2V-1.3B-GGUF", "Wan2.2-TI2V-5B-Q4_K_M.gguf", "wan2.2-ti2v-5b"),
        ("org/Wan2.2-TI2V-5B-GGUF", "model-Q4_K_M.gguf", "wan2.2-ti2v-5b"),
        ("org/LTX-2-GGUF", "Wan2.1-T2V-1.3B-Q8_0.gguf", "ltx-2"),
    ],
)
def test_remote_file_name_outranks_the_repo_for_same_layout_wan(
    repo, filename, expected, monkeypatch
):
    import core.inference.video as video
    monkeypatch.setattr(video, "_picked_gguf_arch", lambda *a, **k: None)
    assert video._detect_load_family(repo, filename, None).name == expected


@pytest.mark.parametrize(
    "repo, filename, expected",
    [
        ("org/Wan2.1-T2V-14B-GGUF", "Wan2.1-T2V-1.3B-Q8_0.gguf", "wan2.1-t2v-1.3b"),
        ("org/Wan2.1-T2V-1.3B-GGUF", "Wan2.1-T2V-14B-Q4_K_M.gguf", "wan2.1-t2v-14b"),
        ("org/Wan2.1-T2V-14B-GGUF", "model-Q8_0.gguf", "wan2.1-t2v-14b"),
    ],
)
def test_remote_file_name_naming_the_other_wan21_size_outranks_the_repo(
    repo, filename, expected, monkeypatch
):
    # A remote pick gets no header pass, so the file's size token picks the base config.
    import core.inference.video as video
    monkeypatch.setattr(video, "_picked_gguf_arch", lambda *a, **k: None)
    assert video._detect_load_family(repo, filename, None).name == expected


def test_renamed_wan21_1_3b_gguf_resolves_by_header(tmp_path):
    from core.inference.video import _detect_load_family

    shapes = _row("Wan2.1-T2V-1.3B-Q8_0.gguf")["shapes"]
    write_whole(tmp_path / "model-Q8_0.gguf", shapes, "wan")
    fam = _detect_load_family(str(tmp_path), "model-Q8_0.gguf", None)
    assert fam is not None and fam.name == "wan2.1-t2v-1.3b"


def test_comfy_folder_hides_refused_names_with_a_t2v_header(tmp_path):
    from hub.utils import comfy_models

    folder = tmp_path / "diffusion_models"
    folder.mkdir()
    shapes = _row("wan2.1_t2v_1.3B_bf16.safetensors")["shapes"]
    for name in (
        "wan2.1_t2v_1.3B_bf16.safetensors",
        "FastWan2.1-T2V-1.3B_bf16.safetensors",
        "wan2.1_fun_1.3B_bf16.safetensors",
    ):
        _write_safetensors(folder / name, shapes)
    names = {p.name for p in comfy_models.loose_diffusion_checkpoints(folder)}
    assert names == {"wan2.1_t2v_1.3B_bf16.safetensors"}


def test_comfy_folder_hides_variant_names_without_the_family_token(tmp_path):
    from hub.utils import comfy_models

    folder = tmp_path / "diffusion_models"
    folder.mkdir()
    shapes = _row("wan2.1_t2v_1.3B_bf16.safetensors")["shapes"]
    for name in (
        "renamed-1.3b_bf16.safetensors",
        "fun-inp-1.3b.safetensors",
        "vace-1.3b.safetensors",
        "i2v-1.3b.safetensors",
    ):
        _write_safetensors(folder / name, shapes)
    names = {p.name for p in comfy_models.loose_diffusion_checkpoints(folder)}
    assert names == {"renamed-1.3b_bf16.safetensors"}


def test_comfy_folder_lists_wan21_t2v_files(tmp_path):
    from hub.utils import comfy_models

    folder = tmp_path / "diffusion_models"
    folder.mkdir()
    for suffix in (
        "wan2.1_t2v_1.3B_bf16.safetensors",
        "wan2.1_t2v_14B_fp8_scaled.safetensors",
        "wan2.1_i2v_480p_14B_fp8_scaled.safetensors",
        "wan2.1_vace_1.3B_fp16.safetensors",
    ):
        _write_safetensors(folder / suffix, _row(suffix)["shapes"])
    # An unpaired A14B expert stays hidden, as on main.
    _write_safetensors(
        folder / "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors",
        _row("wan2.1_t2v_14B_fp8_scaled.safetensors")["shapes"],
    )
    names = {p.name for p in comfy_models.loose_diffusion_checkpoints(folder)}
    assert names == {"wan2.1_t2v_1.3B_bf16.safetensors", "wan2.1_t2v_14B_fp8_scaled.safetensors"}


@pytest.mark.parametrize(
    "arch, hints, task",
    [
        ("wan", ("city96/Wan2.1-T2V-14B-gguf", "wan2.1-t2v-14b-Q4_K_M.gguf"), "text-to-video"),
        (
            "wan",
            ("samuelchristlie/Wan2.1-T2V-1.3B-GGUF", "Wan2.1-T2V-1.3B-Q8_0.gguf"),
            "text-to-video",
        ),
        (
            "wan",
            ("city96/Wan2.1-I2V-14B-480P-gguf", "wan2.1-i2v-14b-480p-Q4_K_M.gguf"),
            "image-diffusion-unsupported",
        ),
        (
            "wan",
            ("QuantStack/Wan2.1_T2V_14B_FusionX_VACE-GGUF", "x-Q4_K_M.gguf"),
            "image-diffusion-unsupported",
        ),
        ("wan", ("unsloth/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q4_K_M.gguf"), "text-to-video"),
        (
            "wan",
            ("QuantStack/Wan2.2-T2V-A14B-GGUF", "Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf"),
            "text-to-video",
        ),
        (
            "wan",
            ("org/Wan2.2-TI2V-5B-GGUF", "wan2.2_ovi1_1-Q8_0.gguf"),
            "image-diffusion-unsupported",
        ),
        (
            "wan",
            ("org/Wan2.1-T2V-1.3B-GGUF", "FlashVSR_v1.1-Q8_0.gguf"),
            "image-diffusion-unsupported",
        ),
        ("ltxv", ("Lightricks/LTX-2.3-GGUF", "ltx-2.3-22b-dev-Q8_0.gguf"), "text-to-video"),
        (
            "ltxv",
            ("ResembleAI/Dramabox", "dramabox-dit-v1-Q8_0.gguf"),
            "image-diffusion-unsupported",
        ),
        (
            "ltxv",
            ("DeepBeepMeep/LTX-2", "scenema-audio-transformer-Q8_0.gguf"),
            "image-diffusion-unsupported",
        ),
        (
            None,
            ("org/HunyuanVideo-1.5-GGUF", "hunyuanvideo1.5_720p_sr_distilled-Q8_0.gguf"),
            "image-diffusion-unsupported",
        ),
        (
            None,
            ("org/HunyuanVideo-1.5-GGUF", "hunyuanvideo1.5_480p_t2v-Q8_0.gguf"),
            "text-to-video",
        ),
    ],
)
def test_wan_gguf_listing_task(arch, hints, task):
    from hub.services.models.catalog_classification import _arch_to_task
    assert _arch_to_task(arch, hints) == task


def test_load_validation_refuses_with_the_named_reason():
    from core.inference.video import VideoBackend

    backend = VideoBackend()
    with pytest.raises(ValueError, match = _I2V):
        backend.validate_load_request("Wan-AI/Wan2.1-I2V-14B-480P-Diffusers")
    with pytest.raises(ValueError, match = _I2V):
        backend.validate_load_request(
            "city96/Wan2.1-I2V-14B-480P-gguf",
            gguf_filename = "wan2.1-i2v-14b-480p-Q4_K_M.gguf",
            model_kind = "gguf",
        )
    with pytest.raises(ValueError, match = _FASTWAN):
        backend.validate_load_request("FastVideo/FastWan2.1-T2V-14B-Diffusers")
    with pytest.raises(ValueError, match = "not a supported text-to-video model"):
        backend.validate_load_request("someorg/some-image-model")


@pytest.mark.parametrize(
    "repo, kwargs, reason",
    [
        (
            "city96/Wan2.1-T2V-14B-gguf",
            {"gguf_filename": "wan2.1-i2v-14b-480p-Q4_K_M.gguf", "model_kind": "gguf"},
            _I2V,
        ),
        (
            "Wan-AI/Wan2.1-T2V-1.3B",
            {"gguf_filename": "wan2.1_vace_1.3B_fp16.safetensors", "model_kind": "single_file"},
            _VARIANT,
        ),
        (
            "someorg/Wan2.1-T2V-1.3B-mix",
            {"gguf_filename": "FastWan2.1-T2V-1.3B-Q8_0.gguf", "model_kind": "gguf"},
            _FASTWAN,
        ),
        (
            "city96/Wan2.1-T2V-14B-gguf",
            {"gguf_filename": "i2v-14b-480p-Q4_K_M.gguf", "model_kind": "gguf"},
            _I2V,
        ),
        (
            "someorg/Wan2.1-T2V-1.3B-mix",
            {"gguf_filename": "vace-1.3b-Q8_0.gguf", "model_kind": "gguf"},
            _VARIANT,
        ),
        (
            "someorg/Wan2.1-T2V-1.3B-mix",
            {"gguf_filename": "fun-inp-1.3b-Q8_0.gguf", "model_kind": "gguf"},
            _VARIANT,
        ),
        (
            "someorg/Wan2.1-T2V-14B-GGUF",
            {"gguf_filename": "fun-14b-control-Q4_K_M.gguf", "model_kind": "gguf"},
            _VARIANT,
        ),
        (
            "someorg/Wan2.1-T2V-1.3B-mix",
            {"gguf_filename": "fun-v1.1-1.3b-inp-Q8_0.gguf", "model_kind": "gguf"},
            _VARIANT,
        ),
        (
            "city96/Wan2.1-T2V-14B-gguf",
            {"gguf_filename": "fun-style-i2v-14b-Q4_K_M.gguf", "model_kind": "gguf"},
            _I2V,
        ),
    ],
)
def test_unsupported_file_under_a_t2v_repo_is_refused(repo, kwargs, reason):
    # The repo id alone resolves a T2V family; the picked file must still be judged.
    from core.inference.video import VideoBackend
    assert vf.detect_video_family(repo) is not None
    with pytest.raises(ValueError, match = reason):
        VideoBackend().validate_load_request(repo, **kwargs)


@pytest.mark.parametrize(
    "repo, kwargs, family",
    [
        ("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", {}, "wan2.1-t2v-1.3b"),
        ("Wan-AI/Wan2.1-T2V-14B-Diffusers", {}, "wan2.1-t2v-14b"),
        (
            "city96/Wan2.1-T2V-14B-gguf",
            {"gguf_filename": "wan2.1-t2v-14b-Q4_K_M.gguf", "model_kind": "gguf"},
            "wan2.1-t2v-14b",
        ),
        (
            "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
            {
                "gguf_filename": "split_files/diffusion_models/wan2.1_t2v_1.3B_bf16.safetensors",
                "model_kind": "single_file",
            },
            "wan2.1-t2v-1.3b",
        ),
    ],
)
def test_load_validation_accepts_wan21_t2v(repo, kwargs, family):
    from core.inference.video import VideoBackend
    assert VideoBackend().validate_load_request(repo, **kwargs).name == family


@pytest.mark.parametrize("filename", ["fun-style-Q4_K_M.gguf", "funky-Q4_K_M.gguf"])
def test_short_file_starting_with_fun_is_not_made_a_fun_release(filename):
    # The one-segment spelling Wan2.1-T2V-14B-fun-style is accepted, so this must be too.
    from core.inference.video import VideoBackend
    fam = VideoBackend().validate_load_request(
        "someone/Wan2.1-T2V-14B-GGUF", gguf_filename = filename, model_kind = "gguf"
    )
    assert fam.name == "wan2.1-t2v-14b"


def test_non_diffusers_upstream_repo_stays_untrusted():
    from core.inference.video import VideoBackend

    # The original-format repo has no model_index.json, so it is not a pipeline load.
    with pytest.raises(ValueError, match = "limited to"):
        VideoBackend().validate_load_request("Wan-AI/Wan2.1-T2V-1.3B")


def test_vae_untiled_tables_cover_wan21():
    from core.inference import video_vae_untiled as vu
    for fam in ("wan2.1-t2v-1.3b", "wan2.1-t2v-14b"):
        assert vu._BYTES_PER_LATENT_PIXEL[fam] == vu._BYTES_PER_LATENT_PIXEL["wan2.2-t2v-a14b"]
        assert vu._OUTPUT_SCALE[fam] == (8, 4)


@pytest.mark.parametrize(
    "identifier",
    [
        "nvidia/AnyFlow-Wan2.1-T2V-14B-Diffusers",
        "nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers",
        "nvidia/AnyFlow-FAR-Wan2.1-14B-Diffusers",
        "/models/AnyFlow-Wan2.1-T2V-1.3B-Diffusers/",
    ],
)
def test_anyflow_is_refused(identifier):
    from core.inference.video import VideoBackend

    assert _ANYFLOW in vf.unsupported_video_checkpoint_reason(identifier)
    assert vf.detect_video_family(identifier) is None
    with pytest.raises(ValueError, match = _ANYFLOW):
        VideoBackend().validate_load_request(identifier)


def test_anyflow_owner_or_folder_does_not_refuse():
    assert vf.unsupported_video_checkpoint_reason("/home/anyflow/Wan2.1-T2V-14B-Diffusers") is None


@pytest.mark.parametrize(
    "repo, kwargs, reason",
    [
        (
            "city96/Wan2.1-I2V-14B-480P-gguf",
            {"gguf_filename": "wan2.1-i2v-14b-480p-Q4_K_M.gguf", "model_kind": "gguf"},
            _I2V,
        ),
        (
            "someorg/opaque-gguf",
            {"gguf_filename": "i2v-14b-480p-Q4_K_M.gguf", "model_kind": "gguf"},
            _I2V,
        ),
        ("FastVideo/FastWan2.1-T2V-14B-Diffusers", {}, "FastVideo FastWan checkpoint"),
        ("nvidia/AnyFlow-Wan2.1-T2V-14B-Diffusers", {}, _ANYFLOW),
    ],
)
def test_family_override_does_not_bypass_the_refusal(repo, kwargs, reason):
    from core.inference.video import VideoBackend
    with pytest.raises(ValueError, match = reason):
        VideoBackend().validate_load_request(repo, family_override = "wan2.1-t2v-14b", **kwargs)


@pytest.mark.parametrize("folder", ["i2v", "vace", "fun"])
def test_wan21_context_is_added_only_to_the_picked_file(tmp_path, folder):
    from core.inference.video import VideoBackend

    (tmp_path / folder).mkdir()
    write_whole(
        tmp_path / folder / "Wan2.1-T2V-1.3B-Q8_0.gguf",
        _row("Wan2.1-T2V-1.3B-Q8_0.gguf")["shapes"],
        "wan",
    )
    fam = VideoBackend().validate_load_request(
        str(tmp_path / folder), gguf_filename = "Wan2.1-T2V-1.3B-Q8_0.gguf", model_kind = "gguf"
    )
    assert fam.name == "wan2.1-t2v-1.3b"
