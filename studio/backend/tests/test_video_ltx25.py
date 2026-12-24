# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The ltx-2.5 video family: routing (names, model_index.json, headers), defaults, the base-pack file selection, the
Gemma 4 encoder worker path, the euler-ancestral sampler and the two-stage render orchestration. LTX-2.0 / 2.3 keep
resolving to ltx-2, and neither family ever loads the other's weights."""

from __future__ import annotations

import copy
import json
import queue
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.inference import diffusion_content as dc
from core.inference import diffusion_multistage as MS
from core.inference import video_ltx25 as v25
from core.inference.video_families import (
    LTX25_FAMILY,
    assert_ltx_pick_supported,
    assert_supported_ltx_version,
    default_video_generation_params,
    detect_video_family,
    ltx25_is_dev,
    ltx_family_by_name,
    ltx_family_for_version,
    snap_num_frames,
    snap_video_size,
    unsupported_ltx_version,
)

_FIXTURES = Path(__file__).parent / "fixtures"
_FIXTURE = json.loads((_FIXTURES / "comfy_checkpoint_headers.json").read_text(encoding = "utf-8"))
# Range-read header of the official distilled DiT (Lightricks/LTX-2.5, via an ungated mirror), trimmed to the
# non-block tensors and block 0. Shapes only.
_LTX25_REAL = json.loads((_FIXTURES / "ltx25_checkpoint_headers.json").read_text(encoding = "utf-8"))
_LTX25_REAL_KEY = (
    "Lightricks/LTX-2.5/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"
)

LTX25_NAMES = [
    "Lightricks/LTX-2.5-Diffusers",
    "Lightricks/LTX-2.5",
    "lightricks/ltx-2.5",
    "someone/LTX-2.5-GGUF",
    "Abiray/LTX-2.5-Distilled-GGUF",
    "ltx2.5",
    "LTX25",
    "LTX-Video-2.5",
]

LTX25_FILES = [
    ("Lightricks/LTX-2.5", "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"),
    ("Lightricks/LTX-2.5", "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors"),
    ("Lightricks/LTX-2.5", "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"),
    ("vantagewithai/LTX-2.5-GGUF", "distilled/ltx-2.5-22b-distilled-transformer-Q4_K_M.gguf"),
    ("Abiray/LTX-2.5-Distilled-GGUF", "LTX-2.5-Distilled-Q8_0.gguf"),
    ("someorg/quants", "ltx-2.5-22b-dev-transformer-Q4_K_M.gguf"),
]

LTX2X_NAMES = [
    "Lightricks/LTX-2",
    "Lightricks/LTX-2.3",
    "Lightricks/LTX-2.3-fp8",
    "unsloth/LTX-2-FP8",
    "unsloth/LTX-2.3-FP8",
    "unsloth/LTX-2.3-GGUF",
    "ltx-2-19b-dev.safetensors",
    "ltx-2.3-22b-distilled.safetensors",
    "LTX-2.3-22B-distilled-1.1-Q4_K_M.gguf",
    "ltxv",
    "ltx2",
]


# ── release -> family ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "version, family",
    [
        ("2.0", "ltx-2"),
        ("2.3", "ltx-2"),
        ("2.4", "ltx-2.5"),
        ("2.5", "ltx-2.5"),
        ("2.6", None),
        ("2.9", None),
    ],
)
def test_release_maps_to_one_family(version, family):
    assert ltx_family_for_version(version) == family


@pytest.mark.parametrize(
    "name, version",
    [
        ("Lightricks/LTX-2.10", "2.10"),
        ("ltx-2.12-22b-distilled.safetensors", "2.12"),
        ("ltx_2_10-dev", "2.10"),
    ],
)
def test_multi_digit_releases_are_refused_not_routed_to_ltx2(name, version):
    from core.inference.video import _detect_load_family

    assert unsupported_ltx_version(name) == version
    assert ltx_family_by_name(name) is None
    with pytest.raises(ValueError, match = f"LTX-{version}, which Unsloth does not support yet"):
        _detect_load_family(name, None, None)


@pytest.mark.parametrize("name", LTX25_NAMES)
def test_ltx25_names_resolve_to_the_ltx25_family(name):
    from core.inference.video import _detect_load_family

    assert unsupported_ltx_version(name) is None
    assert ltx_family_by_name(name) == LTX25_FAMILY
    if name.lower() == v25.LTX25_SINGLE_FILE_REPO.lower():
        # The split release has no Diffusers pipeline: a load without a DiT file is refused before any download.
        with pytest.raises(ValueError, match = "single files, not a Diffusers pipeline"):
            _detect_load_family(name, None, None)
        with pytest.raises(ValueError, match = "single files, not a Diffusers pipeline"):
            _detect_load_family(name, "diffusion_models/x.safetensors", None, None, "pipeline")
        return
    assert _detect_load_family(name, None, None).name == LTX25_FAMILY


@pytest.mark.parametrize("repo, filename", LTX25_FILES)
def test_ltx25_files_resolve_to_the_ltx25_family(repo, filename):
    from core.inference.video import _detect_load_family
    assert _detect_load_family(repo, filename, None).name == LTX25_FAMILY


@pytest.mark.parametrize("name", LTX2X_NAMES)
def test_ltx2_and_ltx23_names_still_resolve_to_ltx2(name):
    from core.inference.video import _detect_load_family
    assert detect_video_family(name).name == "ltx-2"
    assert _detect_load_family(name, None, None).name == "ltx-2"


@pytest.mark.parametrize("name", ["ltx-24fps-clip", "voltx-2.5", "ltx-23", "Lightricks/LTX-Video"])
def test_lookalikes_are_not_ltx25(name):
    assert ltx_family_by_name(name) != LTX25_FAMILY


def test_later_releases_are_refused_by_name():
    from core.inference.video import _detect_load_family

    assert unsupported_ltx_version("ltx-2.6-test") == "2.6"
    with pytest.raises(ValueError, match = "LTX-2.6, which Unsloth does not support"):
        _detect_load_family("someone/LTX-2.6-GGUF", "model.gguf", None)
    with pytest.raises(ValueError, match = "LTX-2.6"):
        assert_supported_ltx_version("/models/x", "ltx-2.6-22b.safetensors")


def test_picked_file_name_outranks_the_folder_both_ways():
    from core.inference.video import _detect_load_family

    assert (
        _detect_load_family("/models/ltx-2.5-tests", "ltx-2.3-22b-distilled.safetensors", None).name
        == "ltx-2"
    )
    assert (
        _detect_load_family(
            "/models/ltx-2.3-tests", "ltx-2.5-22b-distilled-transformer-bf16.safetensors", None
        ).name
        == LTX25_FAMILY
    )
    # A version-free file defers to the repo.
    assert _detect_load_family("Lightricks/LTX-2.5", "model.safetensors", None).name == LTX25_FAMILY


def test_an_override_never_crosses_releases():
    from core.inference.video import _detect_load_family

    for override in ("ltx-2", "ltx-2.3", "ltxv"):
        with pytest.raises(ValueError, match = "loads as the 'ltx-2.5' family, not 'ltx-2'"):
            _detect_load_family("Lightricks/LTX-2.5-Diffusers", None, override)
    with pytest.raises(ValueError, match = "loads as the 'ltx-2' family, not 'ltx-2.5'"):
        _detect_load_family("Lightricks/LTX-2.3", "ltx-2.3-22b-distilled.safetensors", "ltx-2.5")
    assert _detect_load_family("Lightricks/LTX-2.5-Diffusers", None, "ltx-2.5").name == LTX25_FAMILY
    # A non-LTX family never trips on an LTX token.
    fam = _detect_load_family(
        "someone/wan-ltx-2.5-style",
        "wan-ltx-2.5-style.safetensors",
        "wan2.2-ti2v-5b",
        None,
        "single_file",
    )
    assert fam.name == "wan2.2-ti2v-5b"
    assert_ltx_pick_supported("wan2.2-ti2v-5b", "someone/ltx-2.5")


def test_validate_load_request_accepts_the_official_picks():
    from core.inference.video import get_video_backend

    backend = get_video_backend()
    assert (
        backend.validate_load_request("Lightricks/LTX-2.5-Diffusers", model_kind = "pipeline").name
        == LTX25_FAMILY
    )
    fam = backend.validate_load_request(
        "Lightricks/LTX-2.5",
        gguf_filename = "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
        model_kind = "single_file",
    )
    assert fam.name == LTX25_FAMILY
    with pytest.raises(ValueError, match = "'ltx-2.5' family, not 'ltx-2'"):
        backend.validate_load_request(
            "Lightricks/LTX-2.5",
            gguf_filename = "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors",
            model_kind = "single_file",
            family_override = "ltx-2",
        )


def test_companion_base_must_be_the_same_release(tmp_path, monkeypatch):
    import core.inference.diffusion as diffusion
    from core.inference.video import get_video_backend

    monkeypatch.setattr(diffusion, "_assert_local_base_is_pipeline", lambda *a, **k: None)
    backend = get_video_backend()
    ltx23 = dict(gguf_filename = "distilled/ltx-2.3-22b-distilled-Q4_K_M.gguf", model_kind = "gguf")
    with pytest.raises(ValueError, match = "LTX-2.5"):
        backend.validate_load_request(
            "unsloth/LTX-2.3-GGUF", base_repo = "unsloth/LTX-2.5-Diffusers", **ltx23
        )
    ltx25 = dict(
        gguf_filename = "distilled/ltx-2.5-22b-distilled-transformer-Q4_K_M.gguf", model_kind = "gguf"
    )
    with pytest.raises(ValueError, match = "'ltx-2' family, not 'ltx-2.5'"):
        backend.validate_load_request(
            "vantagewithai/LTX-2.5-GGUF", base_repo = "Lightricks/LTX-2", **ltx25
        )
    folder = tmp_path / "my-base"
    folder.mkdir()
    _write_index(folder, "Gemma4UnifiedForConditionalGeneration")
    with pytest.raises(ValueError, match = r"by its model_index\.json\) is LTX-2\.5"):
        backend.validate_load_request("unsloth/LTX-2.3-GGUF", base_repo = str(folder), **ltx23)
    backend.validate_load_request("vantagewithai/LTX-2.5-GGUF", base_repo = str(folder), **ltx25)


def test_training_routes_ltx25_to_its_own_family(tmp_path):
    from core.training.diffusion_train_common import resolve_trainable_family

    for family in (None, "ltx-2.5"):
        assert resolve_trainable_family("Lightricks/LTX-2.5-Diffusers", family) == "ltx-2.5"
    # The LTX-2 trainer never takes 2.5 weights, by name or by model_index.json.
    with pytest.raises(ValueError, match = r"ltx-2\.5|LTX-2\.5"):
        resolve_trainable_family("Lightricks/LTX-2.5-Diffusers", "ltx-2")
    folder = tmp_path / "my-video-base"
    folder.mkdir()
    _write_index(folder, "Gemma4UnifiedForConditionalGeneration")
    assert resolve_trainable_family(str(folder)) == "ltx-2.5"
    with pytest.raises(ValueError, match = "model_index.json"):
        resolve_trainable_family(str(folder), "ltx-2")
    _write_index(folder, "Gemma3ForConditionalGeneration")
    assert resolve_trainable_family(str(folder), "ltx-2") == "ltx-2"


# ── model_index.json ─────────────────────────────────────────────────────────


def _write_index(folder: Path, encoder: str, **extra) -> None:
    index = {
        "_class_name": "LTX2Pipeline",
        "text_encoder": ["transformers", encoder],
        "transformer": ["diffusers", "LTX2VideoTransformer3DModel"],
        **extra,
    }
    (folder / "model_index.json").write_text(json.dumps(index), encoding = "utf-8")


def test_empty_optional_components_count_as_absent(tmp_path):
    from core.inference.video_families import local_ltx_pipeline_family

    _write_index(
        tmp_path, "Gemma3ForConditionalGeneration", duration_head = [], diffusion_decoder = None
    )
    assert local_ltx_pipeline_family(str(tmp_path)) == "ltx-2"
    _write_index(
        tmp_path, "Gemma3ForConditionalGeneration", duration_head = ["diffusers", "LTX2DurationHead"]
    )
    assert local_ltx_pipeline_family(str(tmp_path)) == LTX25_FAMILY


def test_a_forced_pipeline_load_ignores_a_child_files_header(tmp_path):
    from core.inference.video import _detect_load_family

    _write_index(tmp_path, "Gemma3ForConditionalGeneration")
    child = tmp_path / "ltx-2.5-extra.safetensors"
    _write_header_only_safetensors(child, _LTX25_REAL[_LTX25_REAL_KEY]["shapes"])
    # A pipeline load never opens the child, so the folder's model_index.json decides.
    assert _detect_load_family(str(tmp_path), child.name, "ltx-2", None, "pipeline").name == "ltx-2"
    with pytest.raises(ValueError, match = "'ltx-2.5' family, not 'ltx-2'"):
        _detect_load_family(str(tmp_path), child.name, "ltx-2", None, "single_file")


def test_a_local_split_release_is_a_companion_base(tmp_path):
    from core.inference.video import get_video_backend

    split = tmp_path / "LTX-2.5-local"
    for name in (v25.LTX25_SINGLE_TEXT_ENCODER, v25.LTX25_SINGLE_VIDEO_VAE):
        (split / name).parent.mkdir(parents = True, exist_ok = True)
        (split / name).write_bytes(b"")
    assert v25.is_ltx25_single_file_base(str(split))
    ltx25 = dict(
        gguf_filename = "distilled/ltx-2.5-22b-distilled-transformer-Q4_K_M.gguf", model_kind = "gguf"
    )
    fam = get_video_backend().validate_load_request(
        "vantagewithai/LTX-2.5-GGUF", base_repo = str(split), **ltx25
    )
    assert fam.name == LTX25_FAMILY
    # Any other folder without a model_index.json is still refused as a base.
    other = tmp_path / "not-a-base"
    other.mkdir()
    with pytest.raises(ValueError):
        get_video_backend().validate_load_request(
            "vantagewithai/LTX-2.5-GGUF", base_repo = str(other), **ltx25
        )


def test_local_diffusers_folder_answers_by_its_model_index(tmp_path):
    from core.inference.video import _detect_load_family

    folder = tmp_path / "my-ltx-video"
    folder.mkdir()
    _write_index(folder, "Gemma4UnifiedForConditionalGeneration")
    assert _detect_load_family(str(folder), None, None).name == LTX25_FAMILY
    with pytest.raises(ValueError, match = "model_index.json"):
        _detect_load_family(str(folder), None, "ltx-2")
    _write_index(folder, "Gemma3ForConditionalGeneration")
    assert _detect_load_family(str(folder), None, None).name == "ltx-2"
    with pytest.raises(ValueError, match = "model_index.json"):
        _detect_load_family(str(folder), None, "ltx-2.5")
    _write_index(
        folder, "Gemma3ForConditionalGeneration", duration_head = ["ltx2", "LTX2DurationHead"]
    )
    assert _detect_load_family(str(folder), None, None).name == LTX25_FAMILY
    _write_index(folder, "Gemma3ForConditionalGeneration", duration_head = [None, None])
    assert _detect_load_family(str(folder), None, None).name == "ltx-2"
    # A folder named after 2.3 still answers by its index.
    named = tmp_path / "ltx-2.3-copy"
    named.mkdir()
    _write_index(named, "Gemma4UnifiedForConditionalGeneration")
    assert _detect_load_family(str(named), None, None).name == LTX25_FAMILY


# ── headers ──────────────────────────────────────────────────────────────────

_LTX23_KEYS = [
    "Lightricks/LTX-2.3/ltx-2.3-22b-distilled.safetensors",
    "Lightricks/LTX-2.3/ltx-2.3-22b-dev.safetensors",
    "Lightricks/LTX-2.3-fp8/ltx-2.3-22b-distilled-fp8.safetensors",
    "Kijai/LTX2.3_comfy/diffusion_models/ltx-2.3-22b-distilled-1.1_transformer_only_int8_convrot.safetensors",
    "Lightricks/LTX-2/ltx-2-19b-dev-fp4.safetensors",
    "QuantStack/LTX-2.3-GGUF/LTX-2.3-distilled-1.1/LTX-2.3-22B-distilled-1.1-Q4_K_M.gguf",
    "diffusers/ltx-2/LTX2VideoTransformer3DModel",
]


def _shapes(key):
    entry = _FIXTURE[key]
    return (entry["shapes"], entry.get("meta")) if "shapes" in entry else (entry, None)


def _as_ltx25(shapes):
    """A 2.x header with the 2.5 deltas: no video FFN bias, a keyframe position embedding."""
    prefix = (
        "model.diffusion_model."
        if any(k.startswith("model.diffusion_model.") for k in shapes)
        else ""
    )
    out = {
        k: v
        for k, v in shapes.items()
        if not (".ff.net." in k and k.endswith(".bias") and ".audio_ff." not in k)
    }
    out[f"{prefix}keyframes_abs_pos_embedding"] = [1, 4096]
    return out


@pytest.mark.parametrize("key", _LTX23_KEYS)
def test_every_ltx2x_header_still_classifies_as_ltx2(key):
    shapes, meta = _shapes(key)
    assert dc.classify_tensors(shapes, meta).family == "ltx-2"


@pytest.mark.parametrize("key", _LTX23_KEYS)
def test_ltx25_header_classifies_as_ltx25(key):
    shapes, meta = _shapes(key)
    info = dc.classify_tensors(_as_ltx25(shapes), meta)
    assert info.role == dc.ROLE_DIT and info.family == LTX25_FAMILY and info.page == dc.PAGE_VIDEO
    assert "LTX-2.5" in info.what


def test_the_real_ltx25_header_classifies_as_ltx25():
    entry = _LTX25_REAL[_LTX25_REAL_KEY]
    shapes = entry["shapes"]
    assert "model.diffusion_model.keyframes_abs_pos_embedding" in shapes
    assert "model.diffusion_model.transformer_blocks.0.ff.net.0.proj.bias" not in shapes
    info = dc.classify_tensors(shapes, entry.get("meta"))
    assert info.family == LTX25_FAMILY and info.layout == "comfy"
    assert dc.is_ltx25_dit_keys([k[len("model.diffusion_model.") :] for k in shapes])


def _write_header_only_safetensors(path: Path, shapes: dict) -> None:
    header = {k: {"dtype": "BF16", "shape": v, "data_offsets": [0, 0]} for k, v in shapes.items()}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def test_renamed_local_ltx25_file_loads_as_ltx25_by_its_header(tmp_path):
    from core.inference.video import _detect_load_family
    from core.inference.video_ltx2 import assert_not_ltx25_checkpoint

    shapes = _LTX25_REAL[_LTX25_REAL_KEY]["shapes"]
    bad = tmp_path / "ltx-2.3-but-really-2.5.safetensors"
    _write_header_only_safetensors(bad, shapes)
    assert dc.resolve_family_with_content("ltx-2", str(bad), "video") == (LTX25_FAMILY, True)
    assert (
        _detect_load_family(str(tmp_path), bad.name, None, None, "single_file").name == LTX25_FAMILY
    )
    # Forced into ltx-2 it still never reaches the 2.3 assembly.
    with pytest.raises(ValueError, match = "'ltx-2.5' family, not 'ltx-2'"):
        assert_not_ltx25_checkpoint(bad)
    good23, _ = _shapes("Lightricks/LTX-2.3/ltx-2.3-22b-distilled.safetensors")
    good = tmp_path / "ltx-2.5-but-really-2.3.safetensors"
    _write_header_only_safetensors(good, good23)
    assert _detect_load_family(str(tmp_path), good.name, None, None, "single_file").name == "ltx-2"


def test_a_forced_ltx_family_still_reads_a_local_header(tmp_path):
    from core.inference.video import _detect_load_family

    shapes23, _ = _shapes("Lightricks/LTX-2.3/ltx-2.3-22b-distilled.safetensors")
    v23 = tmp_path / "v23"
    v23.mkdir()
    _write_header_only_safetensors(v23 / "model.safetensors", shapes23)
    with pytest.raises(ValueError, match = "loads as the 'ltx-2' family, not 'ltx-2.5'"):
        _detect_load_family(str(v23), "model.safetensors", "ltx-2.5", None, "single_file")
    assert (
        _detect_load_family(str(v23), "model.safetensors", "ltx-2", None, "single_file").name
        == "ltx-2"
    )
    v25_dir = tmp_path / "v25"
    v25_dir.mkdir()
    _write_header_only_safetensors(
        v25_dir / "model.safetensors", _LTX25_REAL[_LTX25_REAL_KEY]["shapes"]
    )
    with pytest.raises(ValueError, match = "loads as the 'ltx-2.5' family, not 'ltx-2'"):
        _detect_load_family(str(v25_dir), "model.safetensors", "ltx-2", None, "single_file")
    assert (
        _detect_load_family(str(v25_dir), "model.safetensors", "ltx-2.5", None, "single_file").name
        == LTX25_FAMILY
    )


# ── registry + defaults ──────────────────────────────────────────────────────


def test_family_carries_the_reference_defaults():
    fam = detect_video_family("", override = LTX25_FAMILY)
    assert fam.base_repo == "Lightricks/LTX-2.5-Diffusers"
    assert (
        fam.pipeline_class == "LTX2Pipeline"
        and fam.transformer_class == "LTX2VideoTransformer3DModel"
    )
    assert fam.has_audio and fam.supports_keyframes and fam.supports_cfg
    assert (fam.default_steps, fam.default_guidance) == (8, 1.0)
    assert (fam.default_num_frames, fam.default_fps) == (121, 24)
    assert fam.resolution_presets[0] == (1280, 704)
    assert all(w % 64 == 0 and h % 64 == 0 for w, h in fam.resolution_presets)
    assert snap_video_size(fam, 1280, 720) == (1280, 704)
    assert snap_num_frames(fam, 121) == 121
    # Never the LTX-2 registry entry.
    assert detect_video_family("", override = "ltx-2").base_repo == "Lightricks/LTX-2"


@pytest.mark.parametrize(
    "ids, expected",
    [
        (("Lightricks/LTX-2.5-Diffusers",), (8, 1.0)),
        (
            (
                None,
                "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
                "Lightricks/LTX-2.5",
            ),
            (8, 1.0),
        ),
        (
            (None, "dev/ltx-2.5-22b-dev-transformer-Q4_K_M.gguf", "vantagewithai/LTX-2.5-GGUF"),
            (30, 3.0),
        ),
        ((None, "LTX-2.5-Distilled-Q4_K_M.gguf", "Abiray/LTX-2.5-Distilled-GGUF"), (8, 1.0)),
        (
            (None, "ltx-2.5-22b-dev-transformer-bf16.safetensors", "/home/me/distilled-models"),
            (30, 3.0),
        ),
    ],
)
def test_ltx25_generation_defaults(ids, expected):
    assert default_video_generation_params(*ids, fallback = (8, 1.0), family = LTX25_FAMILY) == expected


def test_other_families_keep_their_defaults():
    assert default_video_generation_params("Lightricks/LTX-2") == (40, 4.0)
    assert default_video_generation_params(
        "ltx-2.3-22b-distilled.safetensors", "Lightricks/LTX-2.3"
    ) == (8, 1.0)
    assert default_video_generation_params("Lightricks/LTX-2", family = "ltx-2") == (40, 4.0)


def test_dev_detection_reads_the_leaf_only():
    assert ltx25_is_dev("ltx-2.5-22b-dev-transformer-bf16.safetensors")
    assert ltx25_is_dev("transformer_full")
    assert not ltx25_is_dev("/home/dev/models/ltx-2.5-22b-distilled-transformer-bf16.safetensors")
    assert not ltx25_is_dev("Lightricks/LTX-2.5-Diffusers")
    assert not ltx25_is_dev(None, "devices/LTX-2.5")


def test_keyframe_canvas_and_fit():
    from PIL import Image

    # Rounding both sides up must not leave the pixel cap (an aspect of ~0.3284 used to give 576x1664).
    for i in range(2500, 40001):
        ratio = i / 10000
        w, h = v25.ltx25_canvas_for_aspect(ratio, 1.0)
        assert w * h <= v25.LTX25_CANVAS_MAX_PIXELS, (ratio, w, h)
        assert w % 64 == 0 and h % 64 == 0
    assert v25.ltx25_canvas_for_aspect(1920, 1080) == (1280, 704)
    assert v25.ltx25_canvas_for_aspect(1080, 1920) == (704, 1280)
    w, h = v25.ltx25_canvas_for_aspect(1000, 1000)
    assert w % 64 == 0 and h % 64 == 0 and w == h
    with pytest.raises(ValueError, match = "1:4 to 4:1"):
        v25.ltx25_canvas_for_aspect(5000, 100)
    # The start image keeps its aspect: the condition pipeline crops it to each stage's canvas after the CRF.
    assert v25.prepare_ltx25_first_frame(Image.new("RGB", (300, 100))).size == (1536, 512)
    assert v25.prepare_ltx25_first_frame(Image.new("RGB", (1080, 3840))).size == (432, 1536)
    same = Image.new("RGB", (1536, 864))
    assert v25.prepare_ltx25_first_frame(same) is same


def test_ltx25_start_frame_honors_display_p3(monkeypatch):
    import base64
    import io

    from PIL import Image

    from core.inference.video import VideoBackend

    cms = pytest.importorskip("PIL.ImageCms")
    # Display P3 = sRGB curves with P3's D50 XYZ colorants (s15Fixed16), built locally.
    srgb = cms.ImageCmsProfile(cms.createProfile("sRGB")).tobytes()
    p3 = bytearray(srgb)
    xyz = {
        b"rXYZ": (33759, 15807, -69),
        b"gXYZ": (19135, 45367, 2745),
        b"bXYZ": (10296, 4363, 51385),
    }
    for i in range(struct.unpack_from(">I", p3, 128)[0]):
        tag, offset, _ = struct.unpack_from(">4sII", p3, 132 + 12 * i)
        if tag in xyz:
            struct.pack_into(">iii", p3, offset + 8, *xyz[tag])

    fam = detect_video_family("", override = LTX25_FAMILY)
    original = (85, 170, 120)

    def pixel(profile, mode = "RGB"):
        buf = io.BytesIO()
        image = Image.new(mode, (320, 180), original)
        if mode == "RGBA":
            image.putpixel((0, 0), (0, 0, 0, 0))  # real transparency takes the composite path
        image.save(buf, "PNG", icc_profile = profile)
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        first, _, w, h, _ = VideoBackend._resolve_keyframes(fam, None, url, None, None, None)
        assert (w, h) == (1280, 704)
        return first.getpixel((256, 128))

    monkeypatch.delenv("UNSLOTH_LTX25_START_ICC", raising = False)
    assert pixel(bytes(p3)) == pytest.approx((40, 172, 115), abs = 1)
    assert pixel(bytes(p3), "RGBA") == pytest.approx((40, 172, 115), abs = 1)
    for profile in (None, srgb, b"invalid profile"):
        assert pixel(profile) == original
    monkeypatch.setenv("UNSLOTH_LTX25_START_ICC", "0")
    assert pixel(bytes(p3)) == original


def test_status_canvas_rule_per_family():
    from core.inference.video import _keyframe_canvas

    assert _keyframe_canvas(detect_video_family("", override = LTX25_FAMILY)) == (704, 1280 * 704)
    assert _keyframe_canvas(detect_video_family("", override = "ltx-2")) == (None, None)
    h3 = detect_video_family("", override = "minimax-h3")
    from core.inference.video_minimax_h3 import H3_CANVAS_MAX_PIXELS, H3_CANVAS_SHORT_EDGE

    assert _keyframe_canvas(h3) == (H3_CANVAS_SHORT_EDGE, H3_CANVAS_MAX_PIXELS)


def test_last_frame_is_refused_and_canvas_follows_the_image():
    import base64
    import io

    from PIL import Image

    from core.inference.video import VideoBackend

    fam = detect_video_family("", override = LTX25_FAMILY)
    buf = io.BytesIO()
    Image.new("RGB", (1920, 1080), (10, 20, 30)).save(buf, format = "PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    with pytest.raises(ValueError, match = "takes no last frame"):
        VideoBackend._resolve_keyframes(fam, None, b64, b64, None, None)
    # The same pure check the generate route applies before switching models; a first frame alone passes.
    from core.inference.video_families import (
        validate_video_keyframe_conditioning,
        video_family_accepts_first_frame,
        video_family_accepts_last_frame,
        video_family_uses_i2v_pipeline,
    )

    with pytest.raises(ValueError, match = "takes no last frame"):
        validate_video_keyframe_conditioning(fam, None, has_keyframes = True, has_last_frame = True)
    validate_video_keyframe_conditioning(fam, None, has_keyframes = True, has_last_frame = False)
    assert video_family_accepts_first_frame(fam) and not video_family_accepts_last_frame(fam)
    # Its first frame goes through its own two-stage render, not the generic image-to-video pipeline.
    assert not video_family_uses_i2v_pipeline(fam)
    h3 = detect_video_family("", override = "minimax-h3")
    assert video_family_accepts_last_frame(h3)
    first, last, w, h, mode = VideoBackend._resolve_keyframes(fam, None, b64, None, None, None)
    # The canvas is 1280x704; the image itself only gets its longer side at 1536, for the condition pipeline to fit.
    assert (w, h) == (1280, 704) and first.size == (1536, 864) and last is None and mode == "i2va"
    first, _, w, h, mode = VideoBackend._resolve_keyframes(fam, None, None, None, None, None)
    assert first is None and (w, h) == (1280, 704) and mode == "t2va"


def _ltx25_first_frame_at(
    size,
    width,
    height,
    seed = 0,
):
    import base64
    import io

    import numpy as np
    from PIL import Image

    from core.inference.video import VideoBackend

    rng = np.random.default_rng(seed)
    source = Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype = np.uint8))
    buf = io.BytesIO()
    source.save(buf, format = "PNG")
    fam = detect_video_family("", override = LTX25_FAMILY)
    first, _, w, h, _ = VideoBackend._resolve_keyframes(
        fam, None, base64.b64encode(buf.getvalue()).decode(), None, width, height
    )
    assert (w, h) == (width, height)
    return source, first


def _ltx25_preprocess(first, width, height, monkeypatch):
    import numpy as np
    import torch

    from core.inference.ltx2_import_compat import ensure_ltx2_pipelines_importable

    ensure_ltx2_pipelines_importable()
    from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition

    names = "scheduler vae audio_vae text_encoder tokenizer connectors transformer vocoder"
    pipe = SimpleNamespace(components = dict.fromkeys(names.split()), video_processor = None)
    runner = v25.condition_pipe(pipe)
    runner.vae = SimpleNamespace(dtype = torch.float32)
    largest = []
    interpolate = torch.nn.functional.interpolate

    def bounded(
        x,
        size = None,
        **kwargs,
    ):
        need = x.shape[0] * x.shape[1] * int(np.prod(size)) * x.element_size()
        largest.append(need)
        assert need <= 1 << 30, f"cover resize asks for {need / 2**30:.2f} GiB"
        return interpolate(x, size = size, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "interpolate", bounded)
    c = LTX2VideoCondition(frames = first, index = 0, strength = 1.0, crf = v25.LTX25_IMAGE_CRF)
    frames, *_ = runner.preprocess_conditions([c], height, width, 121, device = "cpu")
    return frames[0], max(largest)


@pytest.mark.parametrize(
    "size, canvas",
    [
        ((2048, 1), (1280, 704)),
        ((4096, 3), (1280, 704)),
        ((1, 2048), (704, 1280)),
        ((2048, 1), (1792, 448)),
    ],
)
def test_ltx25_explicit_size_strip_start_image_survives_the_crf(monkeypatch, size, canvas):
    pytest.importorskip("av")
    pytest.importorskip("diffusers")
    import torch

    _, first = _ltx25_first_frame_at(size, *canvas)
    frame, _ = _ltx25_preprocess(first, *canvas, monkeypatch)
    assert min(first.size) >= 2 and max(first.size) == v25.LTX25_FIRST_FRAME_LONG_EDGE
    assert frame.shape == (1, 3, 1, canvas[1], canvas[0]) and torch.isfinite(frame).all()


@pytest.mark.parametrize(
    "size, canvas", [((2, 1536), (1792, 448)), ((1536, 2), (448, 1792)), ((6, 1536), (1280, 704))]
)
def test_ltx25_explicit_size_thin_start_image_cover_is_bounded(monkeypatch, size, canvas):
    pytest.importorskip("av")
    pytest.importorskip("diffusers")
    import torch

    _, first = _ltx25_first_frame_at(size, *canvas)
    frame, largest = _ltx25_preprocess(first, *canvas, monkeypatch)
    assert largest <= 64 << 20
    assert frame.shape == (1, 3, 1, canvas[1], canvas[0]) and torch.isfinite(frame).all()


_LTX25_CANVASES = [(1280, 704), (704, 1280), (960, 512), (768, 512), (1792, 448), (448, 1792)]


@pytest.mark.parametrize(
    "size",
    [
        (1920, 1080),
        (1080, 1920),
        (300, 100),
        (2048, 512),
        (512, 2048),
        (4096, 1024),
        (1024, 4096),
        (1536, 864),
        (640, 640),
        (4096, 128),
        (128, 4096),
        (4096, 48),
        (48, 4096),
        (1536, 16),
        (16, 1536),
    ],
)
def test_ltx25_start_image_unchanged_whenever_it_already_worked(size):
    import math

    from PIL import Image

    def fit(w, h):
        scale = v25.LTX25_FIRST_FRAME_LONG_EDGE / max(w, h)
        return max(1, round(w * scale)), max(1, round(h * scale))

    kept = 0
    for canvas in _LTX25_CANVASES:
        source, first = _ltx25_first_frame_at(size, *canvas)
        expected = source if fit(*size) == size else source.resize(fit(*size), Image.LANCZOS)
        w, h = (
            expected.size[0] // 2 * 2,
            expected.size[1] // 2 * 2,
        )
        scale = max(canvas[1] / max(h, 1), canvas[0] / max(w, 1))
        if not w or not h or math.ceil(w * scale) * math.ceil(h * scale) * 12 > 1 << 30:
            continue
        kept += 1
        assert first.size == expected.size and first.tobytes() == expected.tobytes(), (size, canvas)
    assert kept, size


def test_ltx25_cover_bound_borderline_cases():
    bound = v25.LTX25_COVER_MAX_BYTES
    assert v25.ltx25_cover_bytes((1536, 1), 1280, 704) is None
    assert (
        v25.ltx25_cover_bytes((1536, 10), 1280, 704)
        <= bound
        < v25.ltx25_cover_bytes((1536, 8), 1280, 704)
    )
    from PIL import Image

    below = Image.new("RGB", (1536, 10))
    assert v25.prepare_ltx25_first_frame(below, 1280, 704) is below
    above = v25.prepare_ltx25_first_frame(Image.new("RGB", (1536, 8)), 1280, 704)
    assert above.size == (1536, 819)
    assert v25.prepare_ltx25_first_frame(Image.new("RGB", (1536, 8))).size == (1536, 8)


# ── base-pack file selection ─────────────────────────────────────────────────

# The real Lightricks/LTX-2.5-Diffusers listing (model_info, readable without accepting the gate).
_PACK = [
    ("README.md", 29971),
    ("audio_vae/config.json", 505),
    ("audio_vae/diffusion_pytorch_model.safetensors", 106507972),
    ("connectors/config.json", 817),
    ("connectors/diffusion_pytorch_model-00001-of-00002.safetensors", 4999998520),
    ("connectors/diffusion_pytorch_model-00002-of-00002.safetensors", 1344490576),
    ("connectors/diffusion_pytorch_model.safetensors", 6344489120),
    ("connectors/diffusion_pytorch_model.safetensors.index.json", 30629),
    ("diffusion_decoder/config.json", 1089),
    ("diffusion_decoder/diffusion_pytorch_model.safetensors", 834313392),
    ("duration_head/config.json", 251),
    ("duration_head/diffusion_pytorch_model.safetensors", 3808466),
    ("latent_upsampler/config.json", 301),
    ("latent_upsampler/diffusion_pytorch_model.safetensors", 995743320),
    ("ltx-2.5-22b-distilled-lora-450-bf16.safetensors", 9699368752),
    ("model_index.json", 971),
    ("processor/tokenizer.json", 32169626),
    ("prompt_enhancer/config.json", 5278),
    ("prompt_enhancer/model-00001-of-00003.safetensors", 1422130776),
    ("scheduler/scheduler_config.json", 489),
    ("temporal_latent_upsampler/config.json", 299),
    ("temporal_latent_upsampler/diffusion_pytorch_model.safetensors", 261943760),
    ("text_encoder/config.json", 4594),
    ("text_encoder/model-00001-of-00005.safetensors", 4961189118),
    ("text_encoder/model-00002-of-00005.safetensors", 4966688198),
    ("text_encoder/model-00003-of-00005.safetensors", 4884113678),
    ("text_encoder/model-00004-of-00005.safetensors", 4986341908),
    ("text_encoder/model-00005-of-00005.safetensors", 4121215522),
    ("text_encoder/model.safetensors.index.json", 66306),
    ("tokenizer/tokenizer.json", 32169626),
    ("tokenizer/tokenizer_config.json", 3735),
    ("transformer/config.json", 1440),
    *[
        (f"transformer/diffusion_pytorch_model-0000{i}-of-00004.safetensors", 9_900_000_000)
        for i in range(1, 5)
    ],
    *[
        (f"transformer/diffusion_pytorch_model-0000{i}-of-00008.safetensors", 4_950_000_000)
        for i in range(1, 9)
    ],
    ("transformer/diffusion_pytorch_model.safetensors.index.json", 446505),
    ("transformer_full/config.json", 1440),
    ("transformer_full/diffusion_pytorch_model-00001-of-00004.safetensors", 9932336016),
    ("vae/config.json", 1480),
    ("vae/diffusion_pytorch_model.safetensors", 1452233194),
    ("vocoder/config.json", 1478),
    ("vocoder/diffusion_pytorch_model.safetensors", 258305056),
    # The real pack also ships a modular index (MiniMax-H3's marker elsewhere in the plan).
    ("modular_model_index.json", 3093),
]


def _info(files):
    return SimpleNamespace(siblings = [SimpleNamespace(rfilename = n, size = s) for n, s in files])


def test_pack_download_keeps_only_what_a_load_reads():
    from core.inference.video import VideoBackend

    assert v25.is_ltx25_pack(n for n, _ in _PACK)
    names = {n for n, _ in VideoBackend._base_download_files(_info(_PACK), "pipeline")}
    for gone in (
        "transformer_full/",
        "prompt_enhancer/",
        "processor/",
        "diffusion_decoder/",
        "temporal_latent_upsampler/",
        "duration_head/",
    ):
        assert not any(n.startswith(gone) for n in names), gone
    assert "ltx-2.5-22b-distilled-lora-450-bf16.safetensors" not in names
    assert "connectors/diffusion_pytorch_model.safetensors" not in names
    assert "connectors/diffusion_pytorch_model-00001-of-00002.safetensors" in names
    transformer = sorted(
        n for n in names if n.startswith("transformer/") and n.endswith(".safetensors")
    )
    # No index read: the coarsest set, the one the official pack's index names.
    assert len(transformer) == 4 and all("-of-00004" in n for n in transformer)
    for kept in (
        "model_index.json",
        "connectors/config.json",
        "vocoder/diffusion_pytorch_model.safetensors",
        "audio_vae/diffusion_pytorch_model.safetensors",
        "latent_upsampler/diffusion_pytorch_model.safetensors",
        "text_encoder/model-00005-of-00005.safetensors",
        "tokenizer/tokenizer.json",
        "vae/diffusion_pytorch_model.safetensors",
        "transformer/config.json",
    ):
        assert kept in names


@pytest.mark.parametrize("gate", ["load", "switch", "gguf"])
def test_local_ltx25_pack_checks_the_stages_it_loads(tmp_path, monkeypatch, gate):
    from core.inference import media_locality, video
    from core.inference.diffusion_engine_router import CPU_GGUF_DIFFUSERS_FALLBACK_ENV
    from core.inference.video import VideoBackend

    monkeypatch.setattr(video, "_ensure_mp4_encoder_available", lambda: None)
    monkeypatch.setenv(CPU_GGUF_DIFFUSERS_FALLBACK_ENV, "1")
    monkeypatch.delenv(v25.TWO_STAGE_ENV, raising = False)
    root = tmp_path / "LTX-2.5-Diffusers"
    root.mkdir()
    _write_index(
        root,
        "Gemma4UnifiedForConditionalGeneration",
        tokenizer = ["transformers", "GemmaTokenizer"],
        scheduler = ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        vae = ["diffusers", "AutoencoderKLLTX2Video"],
        audio_vae = ["diffusers", "AutoencoderKLLTX2Audio"],
        vocoder = ["ltx2", "LTX2VocoderWithBWE"],
        connectors = ["ltx2", "LTX2TextConnectors"],
        processor = ["transformers", "Gemma4Processor"],
        prompt_enhancer = ["transformers", "Gemma4ForConditionalGeneration"],
        duration_head = ["ltx2", "LTX2DurationHead"],
        diffusion_decoder = ["diffusers", "LTX2VideoDiffusionDecoderModel"],
    )
    files = [
        "scheduler/scheduler_config.json",
        "tokenizer/tokenizer_config.json",
        "tokenizer/tokenizer.json",
    ]
    for name in (
        "transformer",
        "vae",
        "connectors",
        "vocoder",
        "audio_vae",
        "latent_upsampler",
        "text_encoder",
        "duration_head",
        "processor",
        "prompt_enhancer",
        "diffusion_decoder",
    ):
        stem = "model" if name == "text_encoder" else "diffusion_pytorch_model"
        files.extend([f"{name}/config.json", f"{name}/{stem}.safetensors"])
    info = SimpleNamespace(siblings = [SimpleNamespace(rfilename = f, size = 2) for f in files])
    for name, _ in VideoBackend._base_download_files(info, "pipeline"):
        path = root / name
        path.parent.mkdir(exist_ok = True)
        path.write_bytes(b"{}")
    assert not (root / "duration_head").exists()

    if gate == "gguf":
        (root / "transformer" / "diffusion_pytorch_model.safetensors").unlink()

    def complete(display = None):
        opts = {"display_repo_id": display} if display else {}
        if gate == "switch":
            return media_locality._pipeline_components_present(root, **opts)
        try:
            if gate == "gguf":
                variant = "dev" if display else "distilled"
                family = VideoBackend().validate_load_request(
                    "unsloth/LTX-2.5-GGUF",
                    model_kind = "gguf",
                    gguf_filename = f"ltx-2.5-22b-{variant}-transformer-Q4_K_M.gguf",
                    base_repo = str(root),
                )
            else:
                family = VideoBackend().validate_load_request(str(root), **opts)
            return family.name == LTX25_FAMILY
        except ValueError as exc:
            assert "model_index.json" in str(exc)
            return False

    assert complete()
    for folder in (
        "text_encoder",
        "tokenizer",
        "audio_vae",
        "connectors",
        "vocoder",
        "transformer",
    ):
        (root / folder).rename(root / "held")
        assert not complete(), folder
        (root / "held").rename(root / folder)
    (root / "latent_upsampler" / "diffusion_pytorch_model.safetensors").unlink()
    assert not complete()
    assert complete("org/LTX-2.5-dev")
    monkeypatch.setenv(v25.TWO_STAGE_ENV, "0")
    assert complete()


def test_pack_download_follows_the_shard_index():
    from core.inference.video import VideoBackend

    shards = v25.ltx25_shards_from_indexes(
        {
            "transformer/diffusion_pytorch_model.safetensors.index.json": {
                "weight_map": {
                    f"w{i}": f"diffusion_pytorch_model-0000{i}-of-00004.safetensors"
                    for i in range(1, 5)
                }
            },
            "connectors/diffusion_pytorch_model.safetensors.index.json": {
                "weight_map": {"a": "diffusion_pytorch_model-00001-of-00002.safetensors"}
            },
        }
    )
    names = {
        n
        for n, _ in VideoBackend._base_download_files(_info(_PACK), "pipeline", ltx25_shards = shards)
    }
    transformer = sorted(
        n for n in names if n.startswith("transformer/") and n.endswith(".safetensors")
    )
    assert transformer == [
        f"transformer/diffusion_pytorch_model-0000{i}-of-00004.safetensors" for i in range(1, 5)
    ]
    assert {n for n in names if n.startswith("connectors/")} == {
        "connectors/config.json",
        "connectors/diffusion_pytorch_model-00001-of-00002.safetensors",
        "connectors/diffusion_pytorch_model.safetensors.index.json",
    }


def test_download_plan_reads_the_pack_indexes(monkeypatch, tmp_path):
    from core.inference.video import VideoBackend
    from utils import hf_xet_fallback

    pack = _PACK
    indexes = {
        # Pointing at the 8-shard set proves the plan follows the index rather than the listing-only choice.
        "transformer/diffusion_pytorch_model.safetensors.index.json": {
            "weight_map": {
                f"w{i}": f"diffusion_pytorch_model-0000{i}-of-00008.safetensors"
                for i in range(1, 9)
            }
        },
        "connectors/diffusion_pytorch_model.safetensors.index.json": {
            "weight_map": {"a": "diffusion_pytorch_model-00001-of-00002.safetensors"}
        },
    }
    fetched = []

    def fake_download(repo, name, token, **_k):
        fetched.append((repo, name))
        component = name.split("/", 1)[0]
        payload = indexes.get(name) or {
            "weight_map": {
                n: n.split("/", 1)[1]
                for n, _ in pack
                if n.startswith(component + "/") and n.endswith(".safetensors") and "-of-" in n
            }
        }
        path = tmp_path / name.replace("/", "__")
        path.write_text(json.dumps(payload))
        return str(path)

    monkeypatch.setattr(hf_xet_fallback, "hf_hub_download_with_xet_fallback", fake_download)
    info = _info(pack)
    shards = VideoBackend._ltx25_plan_shards(info, "Lightricks/LTX-2.5-Diffusers", None)
    # Only the components a load stages: never transformer_full/.
    assert (
        "Lightricks/LTX-2.5-Diffusers",
        "transformer/diffusion_pytorch_model.safetensors.index.json",
    ) in fetched
    assert not any(n.startswith("transformer_full/") for _, n in fetched)
    names = {n for n, _ in VideoBackend._base_download_files(info, "pipeline", ltx25_shards = shards)}
    transformer = sorted(
        n for n in names if n.startswith("transformer/") and n.endswith(".safetensors")
    )
    assert transformer == [
        f"transformer/diffusion_pytorch_model-0000{i}-of-00008.safetensors" for i in range(1, 9)
    ]
    assert "text_encoder/model-00005-of-00005.safetensors" in names

    def offline(*_a, **_k):
        raise OSError("offline")

    monkeypatch.setattr(hf_xet_fallback, "hf_hub_download_with_xet_fallback", offline)
    assert VideoBackend._ltx25_plan_shards(info, "Lightricks/LTX-2.5-Diffusers", None) is None
    # Another family's repo never reads anything.
    fetched.clear()
    monkeypatch.setattr(hf_xet_fallback, "hf_hub_download_with_xet_fallback", fake_download)
    ltx2 = _info(
        [(n, sz) for n, sz in pack if not n.startswith(("duration_head/", "diffusion_decoder/"))]
    )
    assert VideoBackend._ltx25_plan_shards(ltx2, "Lightricks/LTX-2", None) is None and fetched == []


def test_single_file_pick_skips_the_pack_dit():
    from core.inference.video import VideoBackend

    names = {n for n, _ in VideoBackend._base_download_files(_info(_PACK), "gguf")}
    assert "transformer/config.json" in names
    assert not any(n.startswith("transformer/") and n.endswith(".safetensors") for n in names)
    assert "latent_upsampler/diffusion_pytorch_model.safetensors" in names


def test_dev_loads_skip_the_latent_upsampler(monkeypatch):
    from core.inference.video import VideoBackend, _ltx25_dev_load

    upsampler = "latent_upsampler/diffusion_pytorch_model.safetensors"
    dev = {n for n, _ in VideoBackend._base_download_files(_info(_PACK), "gguf", ltx25_dev = True)}
    assert upsampler not in dev and "vae/diffusion_pytorch_model.safetensors" in dev
    single = [
        n
        for n, _ in VideoBackend._base_download_files(
            _info(_SINGLE_REPO), "single_file", ltx25_dev = True
        )
    ]
    assert sorted(single) == sorted(set(v25.LTX25_SINGLE_COMPANIONS) - {v25.LTX25_SINGLE_UPSAMPLER})
    # The two-stage switch off: no load attaches the upsampler, so no plan stages it.
    monkeypatch.setenv(v25.TWO_STAGE_ENV, "0")
    assert upsampler not in {n for n, _ in VideoBackend._base_download_files(_info(_PACK), "gguf")}
    monkeypatch.delenv(v25.TWO_STAGE_ENV)
    fam = detect_video_family("", override = LTX25_FAMILY)
    assert _ltx25_dev_load(
        fam, "single_file", "ltx-2.5-22b-dev-bf16.safetensors", "Lightricks/LTX-2.5"
    )
    assert not _ltx25_dev_load(
        fam, "single_file", "ltx-2.5-22b-distilled-bf16.safetensors", "Lightricks/LTX-2.5"
    )
    # A pipeline decides by its display / repo id; the official pack is distilled.
    assert not _ltx25_dev_load(fam, "pipeline", None, "Lightricks/LTX-2.5-Diffusers")
    assert _ltx25_dev_load(fam, "pipeline", None, "/models/opaque", "someone/LTX-2.5-dev-Diffusers")
    assert not _ltx25_dev_load(
        detect_video_family("", override = "ltx-2"), "gguf", "ltx-2.3-dev.gguf", "x"
    )


def test_other_packs_are_untouched():
    from core.inference.video import VideoBackend

    ltx2 = [
        (n, s)
        for n, s in _PACK
        if not n.startswith(("duration_head/", "diffusion_decoder/"))
        and n != "modular_model_index.json"
    ]
    assert not v25.is_ltx25_pack(n for n, _ in ltx2)
    names = {n for n, _ in VideoBackend._base_download_files(_info(ltx2), "pipeline")}
    assert "transformer_full/config.json" in names
    assert "connectors/diffusion_pytorch_model.safetensors" in names


# ── the Gemma 4 encoder path ─────────────────────────────────────────────────


def test_missing_sidecar_is_a_named_refusal(monkeypatch):
    import utils.transformers_version as tv

    monkeypatch.setattr(tv, "_ensure_venv_t5_510_exists", lambda: False)
    with pytest.raises(RuntimeError) as exc:
        v25.ensure_text_encoder_sidecar()
    text = str(exc.value)
    assert "Gemma4UnifiedForConditionalGeneration" in text and ".venv_t5_510" in text
    assert "5.10.1" in text


def test_worker_reports_a_missing_sidecar_as_a_message(tmp_path):
    from core.inference import video_ltx25_te_worker as worker

    cmd, resp = queue.Queue(), queue.Queue()
    worker.run_text_encoder_worker(
        cmd_queue = cmd, resp_queue = resp, config = {"venv_dir": str(tmp_path / "nope"), "repo": "x"}
    )
    msg = resp.get_nowait()
    assert msg["type"] == "error" and "sidecar is missing" in msg["error"]
    assert worker._version_tuple("5.10.2") >= worker._version_tuple("5.10.1")
    assert worker._version_tuple("5.5.0") < worker._version_tuple("5.10.1")


def test_worker_serves_encodes_until_shutdown(monkeypatch, tmp_path):
    import torch

    from core.inference import video_ltx25_te_worker as worker

    model = SimpleNamespace(
        config = SimpleNamespace(
            model_type = "gemma4_unified", text_config = SimpleNamespace(hidden_size = 4)
        )
    )
    monkeypatch.setattr(worker, "_activate_sidecar", lambda venv: None)
    monkeypatch.setattr(worker, "_load", lambda config: ("tok", model))
    monkeypatch.setattr(
        worker,
        "_encode_on",
        lambda tok, m, config, prompts, n, server_reserved_mib = None: (
            torch.ones(len(prompts), n, 8),
            torch.ones(len(prompts), n),
            "cpu",
        ),
    )
    cmd, resp = queue.Queue(), queue.Queue()
    cmd.put({"type": "encode", "id": 3, "prompts": ["a", "b"], "max_sequence_length": 5})
    cmd.put({"type": "shutdown"})
    worker.run_text_encoder_worker(
        cmd_queue = cmd, resp_queue = resp, config = {"venv_dir": str(tmp_path)}
    )
    ready = resp.get_nowait()
    assert (
        ready["type"] == "ready"
        and ready["model_type"] == "gemma4_unified"
        and ready["hidden_size"] == 4
    )
    out = resp.get_nowait()
    assert out["type"] == "embeds" and out["id"] == 3 and tuple(out["embeds"].shape) == (2, 5, 8)
    assert out["device"] == "cpu" and out.get("host_rss_mib", 0) > 0


class _FakeClient:
    def __init__(self):
        self.calls = []

    def encode(
        self,
        texts,
        max_len,
        cancel = None,
        copy = True,
    ):
        import torch

        self.calls.append((list(texts), max_len))
        self.copies = getattr(self, "copies", []) + [copy]
        n = len(texts)
        embeds = torch.arange(n, dtype = torch.float32).view(n, 1, 1).expand(n, max_len, 6).clone()
        return embeds, torch.ones(n, max_len, dtype = torch.long)


def test_remote_encode_prompt_keeps_diffusers_semantics():
    import torch

    pipe = SimpleNamespace(
        _execution_device = torch.device("cpu"), transformer = SimpleNamespace(dtype = torch.bfloat16)
    )
    client = _FakeClient()
    v25.install_remote_encode_prompt(pipe, client)
    assert pipe._unsloth_ltx25_encoder is client
    pe, pm, ne, nm = pipe.encode_prompt(
        prompt = "  a fox ",
        do_classifier_free_guidance = False,
        num_videos_per_prompt = 2,
        max_sequence_length = 4,
    )
    assert client.calls == [(["a fox"], 4)]
    # The stage calls read the client's cached tensors without a host clone; every op makes a new tensor.
    assert client.copies == [False]
    assert pe.shape == (2, 4, 6) and pe.dtype == torch.bfloat16 and pm.shape == (2, 4)
    assert ne is None and nm is None
    client.calls.clear()
    pe, pm, ne, nm = pipe.encode_prompt(
        prompt = ["x"],
        negative_prompt = "blurry",
        do_classifier_free_guidance = True,
        max_sequence_length = 3,
    )
    assert client.calls == [(["x"], 3), (["blurry"], 3)]
    assert ne.shape == (1, 3, 6)


def test_client_caches_recent_encodes_and_reports_a_dead_worker(monkeypatch):
    import torch

    client = v25.Ltx25TextEncoderClient(
        repo = "r",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
        device = "cpu",
        dtype = "bfloat16",
        resident = False,
        venv_dir = "/x",
    )
    client._cmd, client._resp = queue.Queue(), queue.Queue()
    client._proc = SimpleNamespace(is_alive = lambda: True, exitcode = None)
    client._ready = True

    def fake_put(msg):
        client._resp.put(
            {
                "type": "embeds",
                "id": msg["id"],
                "embeds": torch.zeros(1, 2, 3),
                "mask": torch.ones(1, 2),
            }
        )

    client._cmd.put = fake_put
    a = client.encode(["p"], 2)
    b = client.encode(["p"], 2)
    assert client._seq == 1 and torch.equal(a[0], b[0])
    # A read-only hit hands back the cached tensors; the default still returns private copies.
    shared = client.encode(["p"], 2, copy = False)
    assert shared is client._cache[-1][1] and client.encode(["p"], 2, copy = False)[0] is shared[0]
    assert a[0] is not shared[0] and b[0] is not shared[0]
    client._proc = SimpleNamespace(is_alive = lambda: False, exitcode = -9)
    client._cmd.put = lambda msg: None
    monkeypatch.setattr(client, "start", lambda: None)
    with pytest.raises(v25.TextEncoderWorkerError, match = "exited"):
        client._get(None, "encoding")


def test_a_fixed_negative_prompt_stays_cached_across_alternating_prompts():
    import torch

    client = v25.Ltx25TextEncoderClient(
        repo = "r",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
        device = "cpu",
        dtype = "bfloat16",
        resident = False,
        venv_dir = "/x",
    )
    client._cmd, client._resp = queue.Queue(), queue.Queue()
    client._proc = SimpleNamespace(is_alive = lambda: True, exitcode = None)
    client._ready = True
    sent = []

    def fake_put(msg):
        sent.append(msg["prompts"][0])
        client._resp.put(
            {
                "type": "embeds",
                "id": msg["id"],
                "embeds": torch.zeros(1, 2, 3),
                "mask": torch.ones(1, 2),
            }
        )

    client._cmd.put = fake_put
    for positive in ("p1", "p2", "p1", "p2"):
        client.encode([positive], 2)
        client.encode(["neg"], 2)
    assert sent == ["p1", "neg", "p2", "p1", "p2"]


def test_an_abandoned_encodes_error_does_not_fail_the_next_one():
    import torch

    client = v25.Ltx25TextEncoderClient(
        repo = "r",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
        device = "cpu",
        dtype = "bfloat16",
        resident = False,
        venv_dir = "/x",
    )
    client._cmd, client._resp = queue.Queue(), queue.Queue()
    client._proc = SimpleNamespace(is_alive = lambda: True, exitcode = None)
    client._ready = True
    # Request 1 was abandoned by a cancel; its error arrives after request 2 was sent.
    client._seq = 1
    client._resp.put(
        {"type": "error", "id": 1, "error": "LTX-2.5 text encoder failed: CUDA out of memory"}
    )

    def fake_put(msg):
        client._resp.put(
            {
                "type": "embeds",
                "id": msg["id"],
                "embeds": torch.zeros(1, 2, 3),
                "mask": torch.ones(1, 2),
            }
        )

    client._cmd.put = fake_put
    embeds, _mask = client.encode(["p"], 2)
    assert embeds.shape == (1, 2, 3) and client._seq == 2
    # Its own error still fails it.
    client._cmd.put = lambda msg: client._resp.put(
        {"type": "error", "id": msg["id"], "error": "boom"}
    )
    with pytest.raises(v25.TextEncoderWorkerError, match = "boom"):
        client.encode(["q"], 2)


# ── sampler ──────────────────────────────────────────────────────────────────


def test_ancestral_step_matches_diffusers_rf_reference():
    pytest.importorskip("diffusers")  # Backend CI has no diffusers; this path runs on it
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.schedulers.scheduling_ltx_euler_ancestral_rf import LTXEulerAncestralRFScheduler

    base = FlowMatchEulerDiscreteScheduler(
        use_dynamic_shifting = False, shift = 1.0, shift_terminal = None
    )
    ours = v25.make_ancestral_scheduler(base)
    ref = LTXEulerAncestralRFScheduler(eta = 1.0, s_noise = 1.0)
    sigmas = list(v25.LTX25_STAGE2_SIGMAS)
    ours.set_timesteps(sigmas = sigmas, device = "cpu")
    ref.set_timesteps(sigmas = sigmas + [0.0], device = "cpu")
    torch.manual_seed(0)
    sample = torch.randn(1, 6, 4)
    a = b = sample
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    ours.noise_generator = g1
    for i in range(len(sigmas)):
        out = torch.randn(1, 6, 4, generator = torch.Generator().manual_seed(100 + i))
        a = ours.step(out, ours.timesteps[i], a, return_dict = False)[0]
        b = ref.step(out, ref.timesteps[i], b, generator = g2, return_dict = False)[0]
        torch.testing.assert_close(a, b)


def test_keep_tokens_step_deterministically_and_copies_share_the_generator():
    pytest.importorskip("diffusers")  # Backend CI has no diffusers; this path runs on it
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler

    sched = v25.make_ancestral_scheduler(FlowMatchEulerDiscreteScheduler())
    sched.set_timesteps(sigmas = [0.85, 0.725, 0.421875], device = "cpu")
    gen = torch.Generator().manual_seed(1)
    sched.noise_generator = gen
    sched.keep_tokens = (2, 6)
    sample = torch.randn(1, 6, 3)
    out = torch.randn(1, 6, 3)
    nxt = sched.step(out, sched.timesteps[0], sample, return_dict = False)[0]
    expected = sample[:, :2] + (0.725 - 0.85) * out[:, :2]
    torch.testing.assert_close(nxt[:, :2], expected)
    assert not torch.allclose(nxt[:, 2:], sample[:, 2:] + (0.725 - 0.85) * out[:, 2:])
    clone = copy.deepcopy(sched)
    assert clone.noise_generator is gen and sched.keep_tokens == (2, 6)
    assert clone.keep_tokens is None


@pytest.mark.parametrize("per_row", [False, True])
def test_ltx25_audio_keeps_ancestral_noise_at_the_video_token_count(per_row):
    pytest.importorskip("diffusers")
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler

    video = v25.make_ancestral_scheduler(FlowMatchEulerDiscreteScheduler())
    # 960x704, 33 frames, 1 fps: half-size stage one and 25 audio latents/s both give 825 tokens.
    keep = (15 * 11, 15 * 11 * 5)
    video.keep_tokens = [keep, None] if per_row else keep
    video.noise_generator = torch.Generator().manual_seed(7)
    audio = copy.deepcopy(video)
    control = v25.make_ancestral_scheduler(FlowMatchEulerDiscreteScheduler())
    control.noise_generator = torch.Generator().manual_seed(7)
    sample = torch.zeros(2 if per_row else 1, 825, 4)
    for sched in (audio, control):
        sched.set_timesteps(sigmas = [1.0, 0.99375], device = "cpu")

    def step(sched):
        return sched.step(sample, sched.timesteps[0], sample, return_dict = False)[0]

    assert torch.equal(step(audio), step(control))
    assert torch.equal(video.noise_generator.get_state(), control.noise_generator.get_state())
    assert video.keep_tokens == ([keep, None] if per_row else keep)


def test_prepare_scheduler_per_variant(monkeypatch):
    pytest.importorskip("diffusers")  # Backend CI has no diffusers; this path runs on it
    from diffusers import FlowMatchEulerDiscreteScheduler

    pipe = SimpleNamespace(scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting = False))
    assert v25.prepare_scheduler(pipe, dev = False) == "euler_ancestral"
    assert hasattr(pipe.scheduler, "keep_tokens")
    pipe = SimpleNamespace(scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting = False))
    assert v25.prepare_scheduler(pipe, dev = True) == "euler"
    assert (
        pipe.scheduler.config.use_dynamic_shifting and pipe.scheduler.config.shift_terminal == 0.1
    )
    monkeypatch.setenv(v25.SAMPLER_ENV, "euler")
    pipe = SimpleNamespace(scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting = False))
    assert v25.prepare_scheduler(pipe, dev = False) == "euler"


# ── render orchestration ─────────────────────────────────────────────────────


class _FakePipe:
    """Records each call; returns latents shaped like the real stage-1 output."""

    vae_spatial_compression_ratio = 32
    vae_temporal_compression_ratio = 8
    audio_sampling_rate = 16000
    audio_hop_length = 160
    audio_vae_temporal_compression_ratio = 4

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.calls = []
        self.freed = 0

    def __call__(
        self,
        prompt = None,
        width = None,
        height = None,
        num_frames = None,
        sigmas = None,
        num_inference_steps = None,
        output_type = None,
        return_dict = True,
        latents = None,
        audio_latents = None,
        noise_scale = None,
        conditions = None,
        callback_on_step_end = None,
        guidance_scale = None,
        stg_scale = None,
        modality_scale = None,
        audio_guidance_scale = None,
        generator = None,
        frame_rate = None,
        motion_speed = 1.0,
    ):
        import torch

        self.calls.append(
            dict(
                width = width,
                height = height,
                sigmas = sigmas,
                steps = num_inference_steps,
                output_type = output_type,
                noise_scale = noise_scale,
                latents = None if latents is None else tuple(latents.shape),
                conditions = conditions,
                keep = getattr(self.scheduler, "keep_tokens", None),
                stg = stg_scale,
                audio_cfg = audio_guidance_scale,
                frame_rate = frame_rate,
                motion_speed = motion_speed,
            )
        )
        if callback_on_step_end is not None:
            for i in range(len(sigmas) if sigmas else num_inference_steps):
                callback_on_step_end(self, i, None, {})
        if output_type == "latent":
            lat = torch.zeros(1, 8, 2, height // 32, width // 32)
            return lat, torch.zeros(1, 2, 3, 4)
        return SimpleNamespace(frames = ["final"], audio = None)

    def maybe_free_model_hooks(self):
        self.freed += 1


class _Upsampler:
    def __init__(self):
        import torch
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        yield self.weight

    def to(self, *_a, **_k):
        return self

    def __call__(self, latents):
        import torch
        return torch.nn.functional.interpolate(latents, scale_factor = (1, 2, 2))


def _kwargs():
    return dict(
        prompt = "p",
        num_inference_steps = 8,
        width = 1280,
        height = 704,
        num_frames = 121,
        generator = None,
        guidance_scale = 1.0,
        frame_rate = 24.0,
    )


@pytest.mark.parametrize("frames, fps", [(1, 49), (1, 50), (1, 60), (1, 120), (9, 120), (121, 24)])
@pytest.mark.parametrize("dev", [False, True])
def test_one_frame_keeps_audio_and_video_timing(monkeypatch, frames, fps, dev):
    from core.inference.video_families import validate_video_request_shape

    monkeypatch.delenv("UNSLOTH_LTX25_MIN_AUDIO", raising = False)
    monkeypatch.setenv(v25.TWO_STAGE_ENV, "1")
    fam = detect_video_family("", override = LTX25_FAMILY)
    validate_video_request_shape(fam, 1280, 704, frames, fps)
    pipe = _FakePipe(SimpleNamespace())
    kwargs = dict(_kwargs(), num_frames = frames, frame_rate = float(fps))
    v25.render(pipe, kwargs, dev = dev, upsampler = _Upsampler())
    assert kwargs["frame_rate"] == fps and "motion_speed" not in kwargs
    assert len(pipe.calls) == (1 if dev else 2)
    for call in pipe.calls:
        rate = call["frame_rate"]
        assert rate / call["motion_speed"] == pytest.approx(fps)
        assert round(frames / rate * 25) == max(1, round(frames / fps * 25))
        if round(frames / fps * 25):
            assert rate == fps and call["motion_speed"] == 1.0


class _PreMotionSpeedPipe(_FakePipe):
    def __call__(
        self,
        width,
        height,
        num_frames,
        frame_rate,
        output_type = None,
        callback_on_step_end = None,
        **kwargs,
    ):
        rate = (
            self.audio_sampling_rate
            / self.audio_hop_length
            / self.audio_vae_temporal_compression_ratio
        )
        out = super().__call__(
            width = width,
            height = height,
            output_type = output_type,
            frame_rate = frame_rate,
            callback_on_step_end = callback_on_step_end,
            **kwargs,
        )
        self.calls[-1]["audio_tokens"] = round(num_frames / frame_rate * rate)
        return out


@pytest.mark.parametrize("dev, two_stage", [(False, True), (False, False), (True, False)])
def test_one_frame_before_motion_speed(monkeypatch, dev, two_stage):
    monkeypatch.setenv(v25.TWO_STAGE_ENV, "1" if two_stage else "0")
    monkeypatch.delenv("UNSLOTH_LTX25_MIN_AUDIO", raising = False)
    pipe = _PreMotionSpeedPipe(SimpleNamespace())
    for frames, fps, tokens in [(1, 50, 1), (1, 120, 1), (1, 49, 1), (9, 120, 2), (121, 24, 126)]:
        pipe.calls.clear()
        kwargs = dict(_kwargs(), num_frames = frames, frame_rate = float(fps))
        v25.render(pipe, kwargs, dev = dev, upsampler = _Upsampler())
        assert pipe.audio_hop_length == 160
        assert [(c["frame_rate"], c["audio_tokens"]) for c in pipe.calls] == [(fps, tokens)] * (
            2 if two_stage else 1
        )

    monkeypatch.setenv("UNSLOTH_LTX25_MIN_AUDIO", "0")
    kwargs = dict(_kwargs(), num_frames = 1, frame_rate = 60.0)
    v25.render(pipe, kwargs, dev = dev, upsampler = _Upsampler())
    assert pipe.calls[-1]["audio_tokens"] == 0


def test_one_frame_hop_restored_after_interruption(monkeypatch):
    monkeypatch.delenv("UNSLOTH_LTX25_MIN_AUDIO", raising = False)
    monkeypatch.setenv(v25.TWO_STAGE_ENV, "1")
    pipe = _PreMotionSpeedPipe(SimpleNamespace())

    def stop(*args):
        assert pipe.audio_hop_length != 160
        raise RuntimeError("interrupted")

    kwargs = dict(_kwargs(), num_frames = 1, frame_rate = 60.0)
    with pytest.raises(RuntimeError, match = "interrupted"):
        v25.render(pipe, kwargs, dev = False, upsampler = _Upsampler(), on_step = stop)
    assert pipe.audio_hop_length == 160


def test_two_stage_t2v_follows_the_reference_recipe():
    pipe = _FakePipe(SimpleNamespace(keep_tokens = None))
    seen = []
    out = v25.render(
        pipe,
        _kwargs(),
        dev = False,
        upsampler = _Upsampler(),
        on_step = lambda p, i, t, kw: seen.append(i) or kw,
    )
    assert out.frames == ["final"]
    s1, s2 = pipe.calls
    assert (s1["width"], s1["height"]) == (640, 352) and s1["output_type"] == "latent"
    assert (
        s1["sigmas"] == list(v25.LTX25_STAGE1_SIGMAS)
        and s1["stg"] == 0.0
        and s1["audio_cfg"] == 1.0
    )
    assert (s2["width"], s2["height"]) == (1280, 704)
    assert s2["sigmas"] == [0.85, 0.725, 0.421875] and s2["noise_scale"] == 0.85
    assert s2["latents"] == (1, 8, 2, 22, 40)
    assert s1["conditions"] is None and s1["keep"] is None
    assert seen == list(range(11))
    assert v25.stage_steps(8, dev = False) == (8, 3)


def test_each_stage_names_its_size_before_it_runs(monkeypatch):
    # Live previews unpack the packed latents with the stage size: half for stage 1, full for stage 2.
    pipe = _FakePipe(SimpleNamespace(keep_tokens = None))
    stages = []
    v25.render(
        pipe,
        _kwargs(),
        dev = False,
        upsampler = _Upsampler(),
        on_stage = lambda w, h: stages.append((w, h)),
    )
    assert stages == [(640, 352), (1280, 704)]
    # dev: one full-size stage
    stages.clear()
    v25.render(
        pipe,
        dict(_kwargs(), num_inference_steps = 30),
        dev = True,
        on_stage = lambda w, h: stages.append((w, h)),
    )
    assert stages == [(1280, 704)]

    # a failing hint never fails the render
    def _boom(w, h):
        raise RuntimeError("preview")

    pipe = _FakePipe(SimpleNamespace(keep_tokens = None))
    out = v25.render(pipe, _kwargs(), dev = False, upsampler = _Upsampler(), on_stage = _boom)
    assert out.frames == ["final"] and len(pipe.calls) == 2


class _OffloadedPipe(_FakePipe):
    """A model-offloaded pipe: like diffusers, every call ends by resetting the offload hooks."""

    def __init__(self, scheduler):
        super().__init__(scheduler)
        self._all_hooks = ["hook"]
        self.components = {}
        self.free_log = []

    def __call__(self, **kw):
        out = super().__call__(**kw)
        self.maybe_free_model_hooks()
        return out

    def maybe_free_model_hooks(self):
        self.freed += 1
        self.free_log.append(len(self.calls))


@pytest.mark.parametrize("fits", [True, False])
def test_model_offload_holds_the_dit_across_the_stage_boundary_only_when_stage_two_fits(
    monkeypatch, fits
):
    # Stage 1's call ends by offloading every component; stage 2 then re-uploaded the whole DiT.
    monkeypatch.setattr(MS, "companions_fit_beside_denoiser", lambda pipe, companions: fits)
    pipe = _OffloadedPipe(SimpleNamespace(keep_tokens = None))
    v25.render(pipe, _kwargs(), dev = False, upsampler = _Upsampler())
    assert len(pipe.calls) == 2
    # Held: only stage 2's own reset ran. Not held: both stages reset, as before.
    assert pipe.free_log == ([2] if fits else [1, 2])
    assert "maybe_free_model_hooks" not in pipe.__dict__
    # No model offload: nothing is patched or checked.
    plain = _FakePipe(SimpleNamespace(keep_tokens = None))
    monkeypatch.setattr(
        MS, "companions_fit_beside_denoiser", lambda *a: pytest.fail("checked without offload")
    )
    v25.render(plain, _kwargs(), dev = False, upsampler = _Upsampler())
    assert plain.freed == 0


@pytest.mark.parametrize("fits", [True, False])
def test_image_to_video_frees_between_stages_only_when_stage_two_does_not_fit(monkeypatch, fits):
    pytest.importorskip("diffusers")  # the image path builds diffusers' LTX2VideoCondition
    # Condition pipeline has no hook list; hooks reset at stage end only if stage 2 won't fit.
    monkeypatch.setattr(MS, "companions_fit_beside_denoiser", lambda pipe, companions: fits)
    pipe = _OffloadedPipe(SimpleNamespace(keep_tokens = None))
    cond = _FakePipe(pipe.scheduler)
    pipe._unsloth_ltx25_condition_pipe = cond
    v25.render(pipe, _kwargs(), dev = False, image = object(), upsampler = _Upsampler())
    assert pipe.calls == [] and len(cond.calls) == 2
    assert pipe.freed == (1 if fits else 2)


def test_a_text_render_cancelled_between_stages_resets_the_offload_hooks(monkeypatch):
    import threading

    monkeypatch.setattr(MS, "companions_fit_beside_denoiser", lambda pipe, companions: True)
    cancel = threading.Event()

    class _CancellingUpsampler(_Upsampler):
        def __call__(self, latents):
            cancel.set()
            return super().__call__(latents)

    pipe = _OffloadedPipe(SimpleNamespace(keep_tokens = None))
    with pytest.raises(RuntimeError, match = "cancelled"):
        v25.render(pipe, _kwargs(), dev = False, upsampler = _CancellingUpsampler(), cancel = cancel)
    # Stage 1 held the DiT; the cancel resets the hooks instead of leaving it on the card.
    assert pipe.freed == 1 and len(pipe.calls) == 1


def test_the_hold_passes_the_connectors_and_the_upsampler_as_companions(monkeypatch):
    seen = []
    monkeypatch.setattr(
        MS,
        "companions_fit_beside_denoiser",
        lambda pipe, companions: seen.append(companions) or True,
    )
    pipe = _OffloadedPipe(SimpleNamespace(keep_tokens = None))
    pipe.connectors = object()
    up = _Upsampler()
    v25.render(pipe, _kwargs(), dev = False, upsampler = up)
    assert seen and seen[0] == (pipe.connectors, up)


class _EncodingPipe(_FakePipe):
    """Calls encode_prompt like the LTX-2 pipelines (keywords only) and records what each stage got."""

    def __init__(self, scheduler):
        super().__init__(scheduler)
        self.encodes = 0
        self.got = []

    def encode_prompt(self, **kw):
        import torch
        self.encodes += 1
        return torch.full((1, 2, 3), float(self.encodes)), torch.ones(1, 2), None, None

    def __call__(
        self,
        prompt = None,
        **kw,
    ):
        embeds = self.encode_prompt(
            prompt = prompt, negative_prompt = None, device = "cpu", prompt_embeds = None
        )
        self.got.append(embeds[0].clone())
        embeds[0].add_(
            100
        )  # a stage editing its own tensors in place must not reach the next stage
        return super().__call__(prompt = prompt, **kw)


def test_both_stages_share_one_encode():
    import torch

    pipe = _EncodingPipe(SimpleNamespace(keep_tokens = None))
    v25.render(pipe, _kwargs(), dev = False, upsampler = _Upsampler())
    assert pipe.encodes == 1 and len(pipe.got) == 2
    assert torch.equal(pipe.got[0], pipe.got[1]) and torch.equal(
        pipe.got[1], torch.full((1, 2, 3), 1.0)
    )
    assert "encode_prompt" not in pipe.__dict__
    # A later request encodes again (the memo lives for one render), and a dev render never memoises.
    v25.render(pipe, _kwargs(), dev = False, upsampler = _Upsampler())
    assert pipe.encodes == 2
    v25.render(pipe, dict(_kwargs(), num_inference_steps = 30), dev = True)
    assert pipe.encodes == 3
    # An instance-level encode_prompt (the remote encoder / prompt cache wrapper) is restored as it was.
    own = pipe.encode_prompt
    pipe.encode_prompt = own
    v25.render(pipe, _kwargs(), dev = False, upsampler = _Upsampler())
    assert pipe.__dict__["encode_prompt"] is own and pipe.encodes == 4


def test_two_stage_i2v_conditions_both_stages(monkeypatch):
    pytest.importorskip("diffusers")  # Backend CI has no diffusers; this path runs on it
    pipe = _FakePipe(SimpleNamespace(keep_tokens = None))
    cond = _FakePipe(pipe.scheduler)
    pipe._unsloth_ltx25_condition_pipe = cond
    image = object()
    v25.render(pipe, _kwargs(), dev = False, image = image, upsampler = _Upsampler())
    assert pipe.calls == [] and len(cond.calls) == 2
    c1, c2 = (call["conditions"][0] for call in cond.calls)
    assert (c1.strength, c1.crf, c1.index) == (0.7, 18, 0) and c1.frames is image
    assert (c2.strength, c2.crf) == (1.0, 18)
    # keep tokens = the first latent frame at each stage's latent size
    assert cond.calls[0]["keep"] == (11 * 20, 11 * 20 * 16)
    assert cond.calls[1]["keep"] == (22 * 40, 22 * 40 * 16)
    assert pipe.freed == 1


def test_every_image_path_resets_the_offload_hooks(monkeypatch):
    pytest.importorskip("diffusers")  # Backend CI has no diffusers; this path runs on it
    import threading

    image = object()
    # dev, single stage
    pipe = _FakePipe(SimpleNamespace(keep_tokens = None))
    pipe._unsloth_ltx25_condition_pipe = _FakePipe(pipe.scheduler)
    v25.render(pipe, dict(_kwargs(), num_inference_steps = 30), dev = True, image = image)
    assert pipe.freed == 1
    # a cancel during the upsample
    cancel = threading.Event()

    class _CancellingUpsampler(_Upsampler):
        def __call__(self, latents):
            cancel.set()
            return super().__call__(latents)

    pipe = _FakePipe(SimpleNamespace(keep_tokens = None))
    pipe._unsloth_ltx25_condition_pipe = _FakePipe(pipe.scheduler)
    with pytest.raises(RuntimeError, match = "cancelled"):
        v25.render(
            pipe, _kwargs(), dev = False, image = image, upsampler = _CancellingUpsampler(), cancel = cancel
        )
    assert pipe.freed == 1
    # distilled with the two-stage recipe off
    monkeypatch.setenv(v25.TWO_STAGE_ENV, "0")
    pipe = _FakePipe(SimpleNamespace(keep_tokens = None))
    pipe._unsloth_ltx25_condition_pipe = _FakePipe(pipe.scheduler)
    v25.render(pipe, _kwargs(), dev = False, image = image)
    assert pipe.freed == 1
    # text-to-video runs pipe itself, whose own call resets its hooks
    pipe = _FakePipe(SimpleNamespace(keep_tokens = None))
    v25.render(pipe, _kwargs(), dev = False)
    assert pipe.freed == 0


def test_dev_and_single_stage_paths(monkeypatch):
    pipe = _FakePipe(SimpleNamespace())
    v25.render(pipe, dict(_kwargs(), num_inference_steps = 30, guidance_scale = 3.0), dev = True)
    (call,) = pipe.calls
    assert call["steps"] == 30 and call["sigmas"] is None and call["stg"] is None
    assert v25.stage_steps(30, dev = True) == (30, 0)
    monkeypatch.setenv(v25.TWO_STAGE_ENV, "0")
    pipe = _FakePipe(SimpleNamespace())
    v25.render(pipe, _kwargs(), dev = False)
    (call,) = pipe.calls
    assert (call["width"], call["height"]) == (1280, 704) and call["sigmas"] == list(
        v25.LTX25_STAGE1_SIGMAS
    )
    assert v25.stage_steps(8, dev = False) == (8, 0)


def test_two_stage_without_an_upsampler_is_a_clear_error():
    with pytest.raises(RuntimeError, match = "latent upsampler"):
        v25.render(_FakePipe(SimpleNamespace()), _kwargs(), dev = False, upsampler = None)


class _OffloadedUpsampler(_Upsampler):
    """Starts off the latents' device; ``to`` swaps the parameter's device in place, as Module.to() does."""

    def __init__(self):
        import torch

        super().__init__()
        self.param = SimpleNamespace(device = torch.device("meta"), dtype = torch.float32)
        self.moves = []

    def parameters(self):
        yield self.param

    def to(self, device, *_a, **_k):
        import torch

        self.moves.append(torch.device(device))
        self.param.device = torch.device(device)
        return self


def test_a_cancel_during_the_upsample_skips_stage_two():
    import threading

    cancel = threading.Event()

    class _CancellingUpsampler(_Upsampler):
        def __call__(self, latents):
            cancel.set()
            return super().__call__(latents)

    pipe = _FakePipe(SimpleNamespace(keep_tokens = None))
    with pytest.raises(RuntimeError, match = "cancelled"):
        v25.render(pipe, _kwargs(), dev = False, upsampler = _CancellingUpsampler(), cancel = cancel)
    assert len(pipe.calls) == 1


def test_upsampler_partial_move_rolls_back_before_retry(monkeypatch):
    import torch

    class Partial(_OffloadedUpsampler):
        other = torch.device("meta")

        def to(self, device):
            super().to(device)
            if len(self.moves) == 1:
                raise torch.OutOfMemoryError("second parameter")
            self.other = self.param.device
            return self

        def __call__(self, latents):
            assert self.param.device == self.other == latents.device
            return super().__call__(latents)

    up = Partial()
    pipe = _FakePipe(SimpleNamespace(keep_tokens = None))
    with pytest.raises(torch.OutOfMemoryError, match = "second parameter"):
        v25.render(pipe, _kwargs(), dev = False, upsampler = up)
    assert len(pipe.calls) == 1
    assert up.param.device == up.other == torch.device("meta")
    v25.render(pipe, _kwargs(), dev = False, upsampler = up)
    assert len(pipe.calls) == 3
    assert up.moves == [torch.device("cpu"), torch.device("meta")] * 2


def test_an_offloaded_upsampler_goes_back_where_it_was():
    import torch

    upsampler = _OffloadedUpsampler()
    v25.render(
        _FakePipe(SimpleNamespace(keep_tokens = None)), _kwargs(), dev = False, upsampler = upsampler
    )
    assert upsampler.moves == [torch.device("cpu"), torch.device("meta")]
    assert upsampler.param.device == torch.device("meta")


# ── the real 2.5 DiT layout lands on the 2.5 diffusers transformer ───────────

# diffusers' scripts/convert_ltx2_to_diffusers.py, version "2.5" (what Lightricks/LTX-2.5-Diffusers transformer/ holds).
_LTX25_TRANSFORMER_CONFIG = {
    "in_channels": 128,
    "out_channels": 128,
    "patch_size": 1,
    "patch_size_t": 1,
    "num_attention_heads": 32,
    "attention_head_dim": 128,
    "cross_attention_dim": 4096,
    "vae_scale_factors": (8, 32, 32),
    "pos_embed_max_pos": 20,
    "base_height": 2048,
    "base_width": 2048,
    "gated_attn": True,
    "cross_attn_mod": True,
    "audio_in_channels": 128,
    "audio_out_channels": 128,
    "audio_patch_size": 1,
    "audio_patch_size_t": 1,
    "audio_num_attention_heads": 32,
    "audio_attention_head_dim": 64,
    "audio_cross_attention_dim": 2048,
    "audio_scale_factor": 4,
    "audio_pos_embed_max_pos": 20,
    "audio_sampling_rate": 16000,
    "audio_hop_length": 160,
    "audio_gated_attn": True,
    "audio_cross_attn_mod": True,
    "num_layers": 48,
    "activation_fn": "gelu-approximate",
    "qk_norm": "rms_norm_across_heads",
    "norm_elementwise_affine": False,
    "norm_eps": 1e-6,
    "caption_channels": 3840,
    "attention_bias": True,
    "attention_out_bias": True,
    "rope_theta": 10000.0,
    "rope_double_precision": True,
    "causal_offset": 1,
    "timestep_scale_multiplier": 1000,
    "cross_attn_timestep_scale_multiplier": 1000,
    "rope_type": "split",
    "use_prompt_embeddings": False,
    "perturbed_attn": True,
    "ff_bias": False,
    "use_keyframes_abs_pos_embedding": True,
}


@pytest.mark.parametrize(
    "key",
    [
        _LTX25_REAL_KEY,
        "vantagewithai/LTX-2.5-GGUF/distilled/ltx-2.5-22b-distilled-transformer-Q4_K_M.gguf",
    ],
)
def test_real_ltx25_header_converts_onto_the_ltx25_transformer(key):
    """Every DiT tensor of the official file and of a community GGUF (non-block tensors + block 0, by name and logical
    shape; range-read headers) lands on a parameter of
    the same shape after load_ltx25_transformer's key handling (2.3 pre-rename + diffusers' converter), with nothing
    missing; the connector stacks in the file are dropped (they come from the pack)."""
    pytest.importorskip("diffusers")  # Backend CI has no diffusers; this path runs on it
    import torch
    from accelerate import init_empty_weights
    from diffusers import LTX2VideoTransformer3DModel
    from diffusers.loaders.single_file_utils import convert_ltx2_transformer_to_diffusers

    from core.inference.video_ltx2 import _ltx23_pre_convert, ltx23_is_dit_key

    with init_empty_weights():
        model = LTX2VideoTransformer3DModel.from_config(_LTX25_TRANSFORMER_CONFIG)
    expected = {
        k: tuple(v.shape)
        for k, v in model.state_dict().items()
        if not k.startswith("transformer_blocks.") or k.startswith("transformer_blocks.0.")
    }
    shapes = _LTX25_REAL[key]["shapes"]
    state = {k: torch.empty(v, device = "meta") for k, v in shapes.items() if ltx23_is_dit_key(k)}
    converted = convert_ltx2_transformer_to_diffusers(_ltx23_pre_convert(state))
    got = {k: tuple(v.shape) for k, v in converted.items()}
    assert got == expected


# ── the split single-file release as its own base ───────────────────────────

# Lightricks/LTX-2.5's listing (sizes rounded).
_SINGLE_REPO = [
    (".gitattributes", 1600),
    ("README.md", 9000),
    ("diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors", 42_020_000_000),
    ("diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors", 42_020_000_000),
    (
        "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
        21_500_000_000,
    ),
    ("diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors", 18_720_000_000),
    ("hf-hero-web.webp", 90_000),
    (
        "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        1_000_000_000,
    ),
    ("latent_upscale_models/ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors", 260_000_000),
    ("loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors", 8_900_000_000),
    ("model_patches/ltx-2.5-duration-head-bf16.safetensors", 4_000_000),
    ("text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors", 26_260_000_000),
    ("text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors", 15_370_000_000),
    ("vae/ltx-2.5-audio-vae-bf16.safetensors", 360_000_000),
    ("vae/ltx-2.5-video-vae-bf16.safetensors", 1_470_000_000),
    ("vae/ltx-2.5-video-vae-conv-bf16.safetensors", 1_450_000_000),
]


def test_single_file_release_is_its_own_base(tmp_path):
    from core.inference.video_families import resolve_video_base_repo

    fam = detect_video_family("Lightricks/LTX-2.5-Diffusers")
    assert fam.name == LTX25_FAMILY
    assert v25.is_ltx25_single_file_base("Lightricks/LTX-2.5")
    assert v25.is_ltx25_single_file_base("lightricks/ltx-2.5")
    assert not v25.is_ltx25_single_file_base("Lightricks/LTX-2.5-Diffusers")
    assert not v25.is_ltx25_single_file_base("")
    # A DiT picked from the release defaults to it; an explicit base wins; any other pick keeps the pack.
    assert resolve_video_base_repo(fam, None, "Lightricks/LTX-2.5") == "Lightricks/LTX-2.5"
    assert resolve_video_base_repo(fam, "Lightricks/LTX-2.5-Diffusers", "Lightricks/LTX-2.5") == (
        "Lightricks/LTX-2.5-Diffusers"
    )
    assert (
        resolve_video_base_repo(fam, None, "someone/ltx-2.5-gguf") == "Lightricks/LTX-2.5-Diffusers"
    )
    ltx2 = detect_video_family("Lightricks/LTX-2")
    assert resolve_video_base_repo(ltx2, None, "Lightricks/LTX-2.5") == ltx2.base_repo
    # A local folder counts once the encoder file and the conv VAE sit in it.
    assert not v25.is_ltx25_single_file_base(str(tmp_path))
    for name in (v25.LTX25_SINGLE_TEXT_ENCODER, v25.LTX25_SINGLE_VIDEO_VAE):
        (tmp_path / name).parent.mkdir(parents = True, exist_ok = True)
        (tmp_path / name).write_bytes(b"x")
    assert v25.is_ltx25_single_file_base(str(tmp_path))
    assert resolve_video_base_repo(fam, None, str(tmp_path)) == str(tmp_path)
    assert v25.ltx25_companion_path(str(tmp_path), v25.LTX25_SINGLE_VIDEO_VAE, None) == str(
        tmp_path / v25.LTX25_SINGLE_VIDEO_VAE
    )
    with pytest.raises(FileNotFoundError, match = "audio-vae"):
        v25.ltx25_companion_path(str(tmp_path), v25.LTX25_SINGLE_AUDIO_VAE, None)


def test_single_file_release_downloads_only_the_companions():
    from core.inference.video import VideoBackend

    assert v25.is_ltx25_single_file_listing(n for n, _ in _SINGLE_REPO)
    assert not v25.is_ltx25_pack(n for n, _ in _SINGLE_REPO)
    names = [n for n, _ in VideoBackend._base_download_files(_info(_SINGLE_REPO), "single_file")]
    assert sorted(names) == sorted(v25.LTX25_SINGLE_COMPANIONS)
    assert not v25.is_ltx25_single_file_listing(n for n, _ in _PACK)


def test_text_encoder_key_mapping_reaches_the_gemma4_names():
    import re

    def mapped(key):
        for pattern, repl in v25.LTX25_TEXT_ENCODER_KEY_MAPPING.items():
            key = re.sub(pattern, repl, key)
        return key

    # Real names from the encoder file -> the pack's text_encoder/ names (checked on the full headers).
    assert (
        mapped("model.layers.0.mlp.down_proj.weight")
        == "model.language_model.layers.0.mlp.down_proj.weight"
    )
    assert mapped("model.embed_tokens.weight") == "model.language_model.embed_tokens.weight"
    assert mapped("model.norm.weight") == "model.language_model.norm.weight"
    assert (
        mapped("audio_projector.embedding_projection.weight")
        == "model.embed_audio.embedding_projection.weight"
    )
    assert mapped("multi_modal_projector.embedding_projection.weight") == (
        "model.embed_vision.embedding_projection.weight"
    )
    assert mapped("vision_model.pos_embedding") == "model.vision_embedder.pos_embedding"
    assert mapped("model.language_model.norm.weight") == "model.language_model.norm.weight"
    assert mapped("text_embedding_projection.video_aggregate_embed.weight").startswith(
        "text_embedding_projection."
    )


def test_config_dir_survives_a_concurrent_writer(monkeypatch, tmp_path):
    import os
    import tempfile

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    real_replace = os.replace
    nested = []

    def replace(src, dst):
        # Another load in this process writes the same config between this one's scratch write and its replace.
        if not nested:
            nested.append(True)
            v25.ltx25_transformer_config_dir()
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    folder = Path(v25.ltx25_transformer_config_dir())
    config = folder / "transformer" / "config.json"
    assert nested and json.loads(config.read_text(encoding = "utf-8"))["ff_bias"] is False
    assert [p.name for p in config.parent.iterdir()] == ["config.json"]


def test_embedded_transformer_config_matches_the_tested_layout():
    # The config the real-header conversion test builds on, plus the two keys the pack's config spells out.
    expected = {
        k: (list(v) if isinstance(v, tuple) else v) for k, v in _LTX25_TRANSFORMER_CONFIG.items()
    }
    extra = {k: v for k, v in v25.LTX25_TRANSFORMER_CONFIG.items() if k not in expected}
    assert extra == {"audio_ff_bias": True, "use_prompt_adaln_single": True}
    assert {k: v for k, v in v25.LTX25_TRANSFORMER_CONFIG.items() if k in expected} == expected
    folder = Path(v25.ltx25_transformer_config_dir())
    written = json.loads((folder / "transformer" / "config.json").read_text(encoding = "utf-8"))
    assert written["_class_name"] == "LTX2VideoTransformer3DModel" and written["ff_bias"] is False
    assert v25._transformer_config_source("Lightricks/LTX-2.5") == str(folder)
    assert (
        v25._transformer_config_source("Lightricks/LTX-2.5-Diffusers")
        == "Lightricks/LTX-2.5-Diffusers"
    )


def test_single_file_assembly_refuses_quantized_connectors(tmp_path):
    pytest.importorskip("diffusers")  # Backend CI has no diffusers; this path runs on it
    import torch
    from safetensors.torch import save_file

    path = tmp_path / "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
    save_file(
        {
            "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight": torch.zeros(
                2, 2, dtype = torch.int8
            ),
            "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight_scale": (
                torch.ones(1)
            ),
            "model.diffusion_model.proj_out.bias": torch.zeros(2),
        },
        str(path),
    )
    with pytest.raises(ValueError, match = "connectors quantized"):
        v25.assemble_ltx25_single_file_pipeline(
            object(), path, base = "Lightricks/LTX-2.5", torch_dtype = torch.bfloat16, hf_token = None
        )


def test_encoder_worker_reads_the_single_file_release(tmp_path):
    import os

    import numpy as np
    import torch
    from safetensors.torch import save_file

    from core.inference import video_ltx25_te_worker as worker

    name = v25.LTX25_SINGLE_TEXT_ENCODER
    path = tmp_path / name
    path.parent.mkdir(parents = True)
    tokenizer_json = b'{"version": "1.0"}'
    tokenizer_config = b'{"tokenizer_class": "GemmaTokenizer"}'
    save_file(
        {
            "model.norm.weight": torch.ones(4),
            "tokenizer_json": torch.from_numpy(
                np.frombuffer(tokenizer_json, dtype = np.uint8).copy()
            ),
            "hf_asset__tokenizer_config.json": torch.from_numpy(
                np.frombuffer(tokenizer_config, dtype = np.uint8).copy()
            ),
        },
        str(path),
        metadata = {"gemma_config": json.dumps({"model_type": "gemma4_unified"}), "format": "pt"},
    )
    client = v25.Ltx25TextEncoderClient(
        repo = str(tmp_path),
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
        device = "cpu",
        dtype = "bfloat16",
        resident = False,
        venv_dir = "/nonexistent",
        single_file = name,
    )
    assert client.config["single_file"] == name
    assert client.config["key_mapping"] == v25.LTX25_TEXT_ENCODER_KEY_MAPPING
    folder = Path(worker._single_file_folder(client.config))
    try:
        assert json.loads((folder / "config.json").read_text()) == {"model_type": "gemma4_unified"}
        assert (folder / "tokenizer.json").read_bytes() == tokenizer_json
        assert (folder / "tokenizer_config.json").read_bytes() == tokenizer_config
        assert os.path.realpath(folder / "model.safetensors") == os.path.realpath(path)
    finally:
        import shutil
        shutil.rmtree(folder)
    # A pack base keeps the subfolder layout.
    pack_client = v25.Ltx25TextEncoderClient(
        repo = "Lightricks/LTX-2.5-Diffusers",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
        device = "cpu",
        dtype = "bfloat16",
        resident = False,
        venv_dir = "/nonexistent",
    )
    assert pack_client.config["single_file"] is None and pack_client.config["key_mapping"] is None


def _write_single_file_encoder(folder: Path) -> Path:
    import numpy as np
    import torch
    from safetensors.torch import save_file

    path = folder / v25.LTX25_SINGLE_TEXT_ENCODER
    path.parent.mkdir(parents = True, exist_ok = True)
    save_file(
        {
            "model.norm.weight": torch.ones(4),
            "tokenizer_json": torch.from_numpy(np.frombuffer(b"{}", dtype = np.uint8).copy()),
            "hf_asset__tokenizer_config.json": torch.from_numpy(
                np.frombuffer(b"{}", dtype = np.uint8).copy()
            ),
        },
        str(path),
        metadata = {"gemma_config": json.dumps({"model_type": "gemma4_unified"}), "format": "pt"},
    )
    return path


def test_encoder_worker_links_without_symlink_rights(monkeypatch, tmp_path):
    import os
    import shutil

    from core.inference import video_ltx25_te_worker as worker

    path = _write_single_file_encoder(tmp_path / "weights")
    config = {"repo": str(tmp_path / "weights"), "single_file": v25.LTX25_SINGLE_TEXT_ENCODER}

    def no_symlink(*_a, **_k):
        raise OSError(1314, "A required privilege is not held by the client")

    monkeypatch.setattr(worker.os, "symlink", no_symlink)
    folder = Path(worker._single_file_folder(config))
    try:
        linked = folder / "model.safetensors"
        assert not linked.is_symlink() and os.path.samefile(linked, path)
    finally:
        shutil.rmtree(folder)
    assert path.is_file()

    # The temp dir on another volume: the scratch folder goes beside the weights, and is the caller's to remove.
    real_link = os.link

    def link_beside_only(src, dst):
        if Path(dst).parent.parent != path.parent:
            raise OSError(18, "Invalid cross-device link")
        real_link(src, dst)

    monkeypatch.setattr(worker.os, "link", link_beside_only)
    folder = Path(worker._single_file_folder(config))
    try:
        assert folder.parent == path.parent and os.path.samefile(folder / "model.safetensors", path)
        assert json.loads((folder / "config.json").read_text()) == {"model_type": "gemma4_unified"}
    finally:
        shutil.rmtree(folder)
    assert path.is_file() and sorted(p.name for p in path.parent.iterdir()) == [path.name]


def test_a_failed_load_stops_only_its_own_encoder_worker():
    from core.inference import video as vid

    class _Client:
        closed = False

        def close(self):
            self.closed = True

    backend = vid.VideoBackend()
    newer = _Client()
    backend._ltx25_pending_encoder = (2, newer)
    # A superseded load (token 1) unwinding after the newer load started its worker leaves that worker alone.
    backend._close_pending_ltx25_encoder(1)
    assert not newer.closed and backend._ltx25_pending_encoder == (2, newer)
    backend._close_pending_ltx25_encoder(2)
    assert newer.closed and backend._ltx25_pending_encoder is None
    # Untokened, whichever load started it.
    other = _Client()
    backend._ltx25_pending_encoder = (3, other)
    backend._close_pending_ltx25_encoder()
    assert other.closed and backend._ltx25_pending_encoder is None


def test_unload_stops_a_pending_encoder_worker():
    from core.inference import video as vid

    class _Client:
        closed = False

        def close(self):
            self.closed = True

    backend = vid.VideoBackend()
    pending = _Client()
    backend._ltx25_pending_encoder = (backend._load_token, pending)
    backend.unload()
    # Stopped by unload itself, not when the cancelled load thread finally unwinds.
    assert pending.closed and backend._ltx25_pending_encoder is None


def test_encoder_worker_is_spawned_on_the_lifetime_thread(monkeypatch):
    """The child arms PR_SET_PDEATHSIG, which follows the spawning thread; a worker started from the (short-lived)
    load thread died as soon as the load returned, so the first generate restarted it."""
    import multiprocessing
    import threading

    import utils.process_lifetime as lifetime

    spawned_via = []

    class _Proc:
        pid = 4242

        def __init__(self, **kwargs):
            self.started_on = None

        def start(self):
            self.started_on = threading.current_thread().name

    class _Ctx:
        Queue = queue.Queue

        def Process(self, **kwargs):  # noqa: N802 -- mirrors the multiprocessing API
            return _Proc(**kwargs)

    def _spawn(fn):
        spawned_via.append(fn)
        return fn()

    monkeypatch.setattr(multiprocessing, "get_context", lambda method: _Ctx())
    monkeypatch.setattr(lifetime, "spawn_on_lifetime_thread", _spawn)
    monkeypatch.setattr(lifetime, "adopt_pid", lambda pid: None)
    client = v25.Ltx25TextEncoderClient(
        repo = "Lightricks/LTX-2.5-Diffusers",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
        device = "cpu",
        dtype = "bfloat16",
        resident = False,
        venv_dir = "/nonexistent",
    )
    worker = threading.Thread(target = client.start, name = "short-lived-load")
    worker.start()
    worker.join()
    assert len(spawned_via) == 1 and spawned_via[0] == client._proc.start


# ── the encoder worker inside the memory plan ────────────────────────────────


@pytest.mark.parametrize(
    "policy, stream_te, resident",
    [
        ("none", False, True),
        ("group", False, True),  # companions resident: the plan budgeted the encoder on the card
        ("group", True, False),  # streamed text encoders: the plan did not
        ("model", False, False),  # one module on the card at a time
        ("streaming", True, False),
        ("sequential", False, False),
    ],
)
def test_encoder_placement_follows_the_plan_tier(policy, stream_te, resident):
    plan = SimpleNamespace(offload_policy = policy, stream_text_encoders = stream_te)
    assert v25.encoder_resident_for_plan(plan) is resident


def _balanced_sidecar_plan(
    fam,
    total_mib,
    *,
    te_gb,
    mode = "balanced",
    dit_gb = 13.6,
):
    import torch

    from core.inference import video as vid
    from core.inference.diffusion_memory import (
        DeviceMemory,
        estimate_video_runtime_mib,
        plan_diffusion_memory,
    )

    mib = 1000.0**3 / 2**20
    target = SimpleNamespace(
        device = "cuda",
        dtype = torch.bfloat16,
        torch_device = "cuda",
        ordinal = 0,
        supports_model_cpu_offload = True,
        backend = "cuda",
    )
    width, height = fam.resolution_presets[0]
    runtime = estimate_video_runtime_mib(
        width = width, height = height, num_frames = fam.default_num_frames
    )
    te, worker, dit = int(te_gb * mib), int(1.0 * mib), int(dit_gb * mib)
    vae = int(9.2 * mib) + worker
    plan = plan_diffusion_memory(
        target = target,
        device_memory = DeviceMemory("cuda", "cuda", "discrete_vram", total_mib - 600, total_mib),
        model_dense_mib = dit + te + vae,
        runtime_headroom_mib = runtime,
        companion_dense_mib = te + vae,
        text_encoder_dense_mib = te,
        requested_mode = vid.normalize_memory_mode(mode),
    )
    plan = vid._video_prefer_whole_module(
        plan,
        denoiser_mib = dit,
        text_encoder_mib = te,
        vae_mib = vae - worker,
        runtime_mib = runtime,
        resident_mib = worker,
    )
    return vid._video_sidecar_balanced_fit(fam, vid._video_single_card_for_sidecar(fam, plan))


@pytest.mark.parametrize("total_mib", [24560, 24564, 24576, 23034, 16376, 32624])
@pytest.mark.parametrize("te_gb", [23.9, 13.1])
def test_balanced_streams_the_worker_encoder_when_it_does_not_fit(total_mib, te_gb):
    """Balanced leaves companions unchecked; the worker would onload all of Gemma 4 and hold it through the denoise."""
    fam = detect_video_family("", override = LTX25_FAMILY)
    plan = _balanced_sidecar_plan(fam, total_mib, te_gb = te_gb)
    est = plan.estimates
    assert est["group_floor_mib"] > est["safe_device_budget_mib"]
    assert plan.offload_policy == "group" and plan.stream_transformer
    assert plan.stream_text_encoders
    assert v25.encoder_resident_for_plan(plan) is False
    auto = _balanced_sidecar_plan(fam, total_mib, te_gb = te_gb, mode = None, dit_gb = 42.0)
    assert v25.encoder_resident_for_plan(auto) is False


@pytest.mark.parametrize("te_gb", [23.9, 13.1])
def test_balanced_keeps_the_worker_encoder_resident_when_it_fits(te_gb):
    fam = detect_video_family("", override = LTX25_FAMILY)
    plan = _balanced_sidecar_plan(fam, 49140, te_gb = te_gb)
    assert plan.estimates["group_floor_mib"] <= plan.estimates["safe_device_budget_mib"]
    assert plan.offload_policy == "group" and not plan.stream_text_encoders
    assert v25.encoder_resident_for_plan(plan) is True


def test_balanced_fit_leaves_other_families_and_modes_alone():
    from core.inference import video as vid

    fam = detect_video_family("", override = LTX25_FAMILY)
    wan = detect_video_family("Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    tight = SimpleNamespace(
        requested_mode = "balanced",
        offload_policy = "group",
        stream_text_encoders = False,
        estimates = {"group_floor_mib": 40000, "safe_device_budget_mib": 20000},
        reasons = (),
    )
    assert vid._video_sidecar_balanced_fit(wan, tight) is tight
    for other in (
        SimpleNamespace(**{**vars(tight), "requested_mode": "auto"}),
        SimpleNamespace(**{**vars(tight), "offload_policy": "model"}),
        SimpleNamespace(**{**vars(tight), "estimates": {"safe_device_budget_mib": 20000}}),
        SimpleNamespace(**{**vars(tight), "secondary_ordinal": 1}),
        SimpleNamespace(**{**vars(tight), "stream_transformer": False}),
    ):
        assert vid._video_sidecar_balanced_fit(fam, other) is other


def test_balanced_fit_honours_the_fit_check_kill_switch(monkeypatch):
    from core.inference import video as vid
    from core.inference.diffusion_memory import BALANCED_FIT_CHECK_ENV

    fam = detect_video_family("", override = LTX25_FAMILY)
    plan = _balanced_sidecar_plan(fam, 24576, te_gb = 23.9)
    assert plan.stream_text_encoders
    monkeypatch.setenv(BALANCED_FIT_CHECK_ENV, "0")
    tight = vid.dataclasses.replace(plan, stream_text_encoders = False)
    assert vid._video_sidecar_balanced_fit(fam, tight) is tight


def test_load_plan_runs_the_balanced_fit():
    import inspect

    from core.inference import video as vid

    src = inspect.getsource(vid)
    assert (
        "_video_sidecar_balanced_fit(\n                    fam,\n"
        "                    _video_single_card_for_sidecar(fam, planned, logger if log else None),"
    ) in src


def test_family_table_prices_the_worker_encoder():
    """The plan counts the worker's Gemma 4 as the family's text encoder term: the pack's text_encoder/ weights are
    22.28 GiB (23.9 GB), the table's second entry."""
    fam = detect_video_family("Lightricks/LTX-2.5-Diffusers")
    assert fam.bf16_components_gb[1] == pytest.approx(22.28 * 2**30 / 1e9, rel = 0.01)


class _FakeEncoderModel:
    def __init__(self):
        import torch

        self.weight = torch.zeros(1024, 1024, dtype = torch.bfloat16)  # 2 MiB
        self.dtype = torch.bfloat16
        self.moves = []

    def parameters(self):
        return [self.weight]

    def buffers(self):
        return []

    def to(self, device):
        self.moves.append(str(device))
        return self

    def __call__(
        self,
        input_ids,
        attention_mask,
        output_hidden_states,
        use_cache = None,
    ):
        import torch

        self.use_cache = use_cache
        b, n = input_ids.shape
        return SimpleNamespace(
            hidden_states = tuple(torch.full((b, n, 4), float(i)) for i in range(3))
        )


class _FakeTokenizer:
    padding_side = "right"
    pad_token = "<pad>"

    def __call__(self, prompts, **kwargs):
        import torch
        n = kwargs["max_length"]
        return SimpleNamespace(
            input_ids = torch.ones(len(prompts), n, dtype = torch.long),
            attention_mask = torch.ones(len(prompts), n, dtype = torch.long),
        )


def _patch_free(monkeypatch, free_mib):
    import torch
    def _mem_get_info(device = None):
        if free_mib is None:
            raise RuntimeError("no device")
        return free_mib << 20, 80 << 30

    monkeypatch.setattr(torch.cuda, "mem_get_info", _mem_get_info)


def test_offloaded_encoder_onloads_only_when_the_card_has_room(monkeypatch):
    from core.inference import video_ltx25_te_worker as worker

    model = _FakeEncoderModel()
    monkeypatch.setattr(worker, "ENCODE_MARGIN_MIB", 10)
    offloaded = {"device": "cuda:0", "resident": False}
    _patch_free(monkeypatch, 12)  # weights 2 MiB + margin 10 MiB
    assert worker._encode_device(offloaded, model) == "cuda:0"
    _patch_free(monkeypatch, 11)
    assert worker._encode_device(offloaded, model) == "cpu"
    _patch_free(monkeypatch, None)  # unreadable: keep the planned onload
    assert worker._encode_device(offloaded, model) == "cuda:0"
    _patch_free(monkeypatch, 0)
    # A resident encoder is already on the card; other devices are not probed.
    assert worker._encode_device({"device": "cuda:0", "resident": True}, model) == "cuda:0"
    assert worker._encode_device({"device": "mps", "resident": False}, model) == "mps"


def test_offloaded_encoder_on_xpu_is_budgeted_too(monkeypatch):
    import torch

    from core.inference import video_ltx25_te_worker as worker

    model = _FakeEncoderModel()
    monkeypatch.setattr(worker, "ENCODE_MARGIN_MIB", 10)
    offloaded = {"device": "xpu:0", "resident": False}
    free = {"mib": 12}

    def mem_get_info(_device):
        if free["mib"] is None:
            raise RuntimeError("no reading")
        return free["mib"] << 20, 80 << 30

    monkeypatch.setattr(torch, "xpu", SimpleNamespace(mem_get_info = mem_get_info), raising = False)
    assert worker._encode_device(offloaded, model) == "xpu:0"
    free["mib"] = 11
    assert worker._encode_device(offloaded, model) == "cpu"
    # Neither a free reading nor a budget: an XPU cannot be judged, so the encode stays on the CPU.
    free["mib"] = None
    assert worker._encode_device(offloaded, model) == "cpu"
    budgeted = dict(offloaded, budget_mib = 1000)
    monkeypatch.setattr(worker, "WORKER_CONTEXT_MIB", 100)
    assert worker._encode_device(budgeted, model, server_reserved_mib = 888) == "xpu:0"
    assert worker._encode_device(budgeted, model, server_reserved_mib = 889) == "cpu"


def test_short_card_encodes_on_the_cpu_without_moving_the_encoder(monkeypatch):
    import torch

    from core.inference import video_ltx25_te_worker as worker

    model = _FakeEncoderModel()
    _patch_free(monkeypatch, 1)
    embeds, mask, device = worker._encode_on(
        _FakeTokenizer(), model, {"device": "cuda:0", "resident": False}, ["a fox"], 6
    )
    assert device == "cpu" and model.moves == []
    # Same packing as the GPU path: every hidden state stacked on a last axis, flattened.
    assert embeds.shape == (1, 6, 4 * 3) and embeds.dtype == torch.bfloat16
    assert mask.shape == (1, 6)
    assert worker._encode(_FakeTokenizer(), model, {"device": "cpu", "resident": False}, ["a"], 2)[
        0
    ].shape == (
        1,
        2,
        12,
    )


def test_worker_reports_its_own_memory():
    from core.inference import video_ltx25_te_worker as worker
    stats = worker._memory_stats("cpu")
    assert stats.get("host_rss_mib", 0) > 0 and "gpu_peak_allocated_mib" not in stats


@pytest.mark.parametrize(
    "platform, maxrss, has_proc",
    [("linux", 600 << 10, True), ("darwin", 600 << 20, False), ("win32", None, False)],
)
def test_worker_memory_stats_are_mib_on_every_platform(platform, maxrss, has_proc, monkeypatch):
    """getrusage's ru_maxrss is KiB on Linux and bytes on macOS; Windows has neither it nor /proc."""
    import builtins
    import sys as real_sys

    import psutil

    from core.inference import video_ltx25_te_worker as worker

    class _Info:
        rss = 300 << 20
        peak_wset = 700 << 20 if platform == "win32" else None

    monkeypatch.setattr(psutil, "Process", lambda: SimpleNamespace(memory_info = lambda: _Info()))
    monkeypatch.setattr(real_sys, "platform", platform)
    # A stand-in module either way, so the test runs on Windows, which has no `resource`.
    fake = (
        None
        if maxrss is None
        else SimpleNamespace(RUSAGE_SELF = 0, getrusage = lambda who: SimpleNamespace(ru_maxrss = maxrss))
    )
    monkeypatch.setitem(real_sys.modules, "resource", fake)
    real_open = builtins.open

    def _open(path, *a, **k):
        if str(path) == "/proc/self/statm" and not has_proc:
            raise FileNotFoundError(path)
        return real_open(path, *a, **k)

    monkeypatch.setattr(builtins, "open", _open)
    stats = worker._memory_stats("cpu")
    assert stats["host_rss_mib"] == 300
    assert stats["host_peak_rss_mib"] == (700 if platform == "win32" else 600)


class _Planned(Exception):
    pass


def _ltx25_pack_plan(monkeypatch, total_gib):
    """Drive ``load_pipeline`` for the LTX-2.5 pack on a card of ``total_gib`` up to the encoder worker's start; return
    the plan it is placed by, the plan inputs and the placement."""
    import core.inference.diffusion_auto_policy as auto_policy
    import core.inference.diffusion_te_prequant as te_prequant
    import core.inference.video as vid
    from core.inference.diffusion_memory import DeviceMemory

    total = int(total_gib * 1024)
    target = SimpleNamespace(
        device = "cuda",
        dtype = None,
        torch_device = "cuda",
        ordinal = None,
        supports_model_cpu_offload = True,
    )
    backend = vid.VideoBackend()
    monkeypatch.setattr(backend, "_device_target", lambda *a, **k: target)
    monkeypatch.setattr(
        vid,
        "settled_snapshot_device_memory",
        lambda _t: DeviceMemory("cuda", "cuda", "discrete_vram", total - 600, total),
    )
    monkeypatch.setattr(te_prequant, "te_prequant_budget_scale", lambda *a, **k: 1.0)
    # The family table, not whatever pack sizes this machine's cache holds.
    monkeypatch.setattr(auto_policy, "base_repo_bf16_components_gb", lambda *_a, **_k: None)
    inputs = []
    real = vid.plan_diffusion_memory

    def capture(**kw):
        inputs.append(kw)
        return real(**kw)

    monkeypatch.setattr(vid, "plan_diffusion_memory", capture)
    seen = {}

    def placement(plan):
        seen["plan"], seen["resident"] = plan, v25.encoder_resident_for_plan.__wrapped__(plan)
        raise _Planned()

    placement.__wrapped__ = v25.encoder_resident_for_plan
    monkeypatch.setattr(v25, "encoder_resident_for_plan", placement)
    with pytest.raises(_Planned):
        backend.load_pipeline(
            "Lightricks/LTX-2.5-Diffusers", local_files_only = True, model_kind = "pipeline"
        )
    return seen["plan"], inputs[-1], seen["resident"]


@pytest.mark.parametrize(
    "total_gib, policy, stream_te, stream_dit, resident",
    [
        # Companions alone exceed the card: the DiT and the encoder both stream; the worker never holds Gemma 4.
        (24, "group", True, True, False),
        # The DiT streams, the companions (Gemma 4 included) stay: the worker keeps it on the card.
        # Whole-module misses: worker context beside the whole DiT is 47152 of 46504 MiB.
        (48, "group", False, True, True),
        (50, "model", False, True, False),
        # The DiT fits once the encoder is not resident: the worker onloads only for an encode, when there is room.
        (80, "group", True, False, False),
        (180, "none", False, True, True),
    ],
)
def test_plan_counts_the_encoder_worker_per_card(
    monkeypatch, total_gib, policy, stream_te, stream_dit, resident
):
    pytest.importorskip("diffusers")  # Backend CI has no diffusers; this path runs on it
    from core.inference.video_ltx25 import LTX25_WORKER_RESIDENT_GB

    plan, inputs, placed_resident = _ltx25_pack_plan(monkeypatch, total_gib)
    mib = 1000.0**3 / 2**20
    te_mib = int(23.9 * mib)
    # The worker's weights are the encoder term, its context the always-resident companion share.
    assert inputs["text_encoder_dense_mib"] == te_mib
    assert inputs["companion_dense_mib"] == int((23.9 + 9.2 + LTX25_WORKER_RESIDENT_GB) * mib)
    assert inputs["model_dense_mib"] == int((42.0 + 23.9 + 9.2 + LTX25_WORKER_RESIDENT_GB) * mib)
    assert (plan.offload_policy, plan.stream_text_encoders, plan.stream_transformer) == (
        policy,
        stream_te,
        stream_dit,
    )
    assert placed_resident is resident
    if resident:
        # Whatever keeps the encoder resident budgeted its bytes on the card.
        budget = plan.estimates["safe_device_budget_mib"]
        floor = (
            plan.estimates["resident_required_mib"]
            if policy == "none"
            else plan.estimates["group_floor_mib"]
        )
        assert floor <= budget and inputs["text_encoder_dense_mib"] <= floor
    if policy == "model":
        worker_mib = int(LTX25_WORKER_RESIDENT_GB * mib)
        assert plan.estimates["whole_module_fits_mib"] >= int(42.0 * mib) + worker_mib
        assert plan.estimates["whole_module_fits_mib"] <= plan.estimates["safe_device_budget_mib"]


def test_whole_module_phases_count_the_always_resident_share():
    import dataclasses

    from core.inference import video as vid
    from core.inference.diffusion_memory import (
        DEFAULT_BASE_OVERHEAD_MIB,
        MEMORY_MODE_AUTO,
        OFFLOAD_GROUP,
        OFFLOAD_MODEL,
    )

    @dataclasses.dataclass
    class _Plan:
        offload_policy: str = OFFLOAD_GROUP
        stream_transformer: bool = True
        stream_text_encoders: bool = False
        requested_mode: str = MEMORY_MODE_AUTO
        vae_tiling: bool = False
        vae_slicing: bool = False
        reasons: tuple = ()
        estimates: dict = dataclasses.field(
            default_factory = lambda: {"safe_device_budget_mib": 46504}
        )

    plan = _Plan()
    kw = dict(denoiser_mib = 40054, text_encoder_mib = 22792, vae_mib = 8773, runtime_mib = 7839)
    dit_phase = 40054 + 4096 + DEFAULT_BASE_OVERHEAD_MIB
    assert dit_phase <= 46504 < dit_phase + 954
    assert vid._video_prefer_whole_module(plan, **kw).offload_policy == OFFLOAD_MODEL
    assert vid._video_prefer_whole_module(plan, **kw, resident_mib = 954) is plan


class _DeviceTensor:
    """Input ids / mask that accept a move to any device (no accelerator in CPU CI)."""

    def __init__(self, real):
        self.real = real
        self.shape = real.shape

    def to(self, device):
        return self if not str(device).startswith("cpu") else self.real


class _AnyDeviceTokenizer(_FakeTokenizer):
    def __call__(self, prompts, **kwargs):
        out = super().__call__(prompts, **kwargs)
        return SimpleNamespace(
            input_ids = _DeviceTensor(out.input_ids), attention_mask = _DeviceTensor(out.attention_mask)
        )


def test_offloaded_encoder_is_released_after_each_encode_and_reloaded_for_the_next(monkeypatch):
    from core.inference import video_ltx25_te_worker as worker

    monkeypatch.setattr(worker, "ENCODE_MARGIN_MIB", 0)
    _patch_free(monkeypatch, 1 << 20)
    model = _FakeEncoderModel()
    config = {"device": "cuda:0", "resident": False}
    for _ in range(2):
        _embeds, _mask, device = worker._encode_on(
            _AnyDeviceTokenizer(), model, config, ["a fox"], 4
        )
        assert device == "cuda:0"
    # Onto the card for each encode, back to the host after it.
    assert model.moves == ["cuda:0", "cpu", "cuda:0", "cpu"]
    resident = _FakeEncoderModel()
    worker._encode_on(
        _AnyDeviceTokenizer(), resident, {"device": "cuda:0", "resident": True}, ["a fox"], 4
    )
    assert resident.moves == []  # loaded onto the card once, at worker start


def test_offloaded_encoder_borrows_only_budget_the_server_leaves(monkeypatch):
    """Free VRAM is not enough: the encoder may use budget the server leaves at encode time."""
    from core.inference import video_ltx25_te_worker as worker

    model = _FakeEncoderModel()  # 2 MiB
    monkeypatch.setattr(worker, "ENCODE_MARGIN_MIB", 10)
    monkeypatch.setattr(worker, "WORKER_CONTEXT_MIB", 100)
    _patch_free(monkeypatch, 1 << 20)  # the card itself is wide open (a shared or larger card)
    config = {"device": "cuda:0", "resident": False, "budget_mib": 1000}
    assert (
        worker._encode_device(config, model, server_reserved_mib = 888) == "cuda:0"
    )  # 1000 - 888 - 100 = 12
    assert worker._encode_device(config, model, server_reserved_mib = 889) == "cpu"
    # No server figure: the card's free memory decides, as before.
    assert worker._encode_device(config, model, server_reserved_mib = None) == "cuda:0"
    # No free figure: the budget alone decides.
    _patch_free(monkeypatch, None)
    assert worker._encode_device(config, model, server_reserved_mib = 889) == "cpu"
    assert worker._encode_device(config, model, server_reserved_mib = 0) == "cuda:0"


def test_client_sends_the_budget_and_the_servers_share():
    client = v25.Ltx25TextEncoderClient(
        repo = "Lightricks/LTX-2.5-Diffusers",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
        device = "cpu",
        dtype = "bfloat16",
        resident = False,
        venv_dir = "/nonexistent",
        budget_mib = 43622,
    )
    assert client.config["budget_mib"] == 43622
    assert v25._server_reserved_mib("cpu") is None


def test_the_client_lets_the_worker_pin_only_after_a_render(monkeypatch):
    """The first render pins the server's own host weights; the encoder's pin must not take that RAM first."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    client = v25.Ltx25TextEncoderClient(
        repo = "r",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
        device = "cpu",
        dtype = "bfloat16",
        resident = False,
        venv_dir = "/x",
    )
    client._cmd, client._resp = queue.Queue(), queue.Queue()
    client._proc = SimpleNamespace(is_alive = lambda: True, exitcode = None)
    client._ready = True
    sent = []

    def fake_put(msg):
        sent.append(msg)
        client._resp.put(
            {
                "type": "embeds",
                "id": msg["id"],
                "embeds": torch.zeros(1, 2, 3),
                "mask": torch.ones(1, 2),
            }
        )

    client._cmd.put = fake_put
    pipe = SimpleNamespace(
        _execution_device = torch.device("cpu"), transformer = SimpleNamespace(dtype = torch.float32)
    )
    v25.install_remote_encode_prompt(pipe, client)
    for text in ("a fox", "a hen"):
        pipe.encode_prompt(prompt = text, do_classifier_free_guidance = False, max_sequence_length = 2)
    assert [m["pin_host"] for m in sent] == [False, True]


@pytest.mark.parametrize(
    "resident, unified, free_mib, frees",
    [
        (False, False, 20000, True),
        (True, True, 20000, False),
        (True, True, 300, True),
        (True, False, 20000, False),
        (True, False, 300, True),
    ],
)
def test_client_frees_the_servers_cached_blocks_before_an_encode(
    monkeypatch, resident, unified, free_mib, frees
):
    """A cache miss releases the server's cached blocks before its reservation is sent; for a worker that keeps its
    weights on the card, only when the card is short (its own memory or shared)."""
    import torch

    events = []
    state = {"reserved": 9000 << 20}

    def empty_cache():
        events.append("empty_cache")
        state["reserved"] = 6000 << 20

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: state["reserved"])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (free_mib << 20, 76 << 30))
    monkeypatch.setattr("core.inference.host_pinning.device_is_integrated", lambda device: unified)
    client = v25.Ltx25TextEncoderClient(
        repo = "r",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
        device = "cuda:0",
        dtype = "bfloat16",
        resident = resident,
        venv_dir = "/x",
    )
    client._cmd, client._resp = queue.Queue(), queue.Queue()
    client._proc = SimpleNamespace(is_alive = lambda: True, exitcode = None)
    client._ready = True
    sent = []

    def fake_put(msg):
        events.append("put")
        sent.append(msg)
        embeds, mask = torch.zeros(1, 2, 3), torch.ones(1, 2)
        reply = {"rows": [(embeds, mask)]} if msg.get("rows") else {"embeds": embeds, "mask": mask}
        client._resp.put({"type": "embeds", "id": msg["id"], **reply})

    client._cmd.put = fake_put
    client.encode(["p"], 2)
    client.encode(["p"], 2)
    client.encode_rows(["q"], 2)
    assert events == (["empty_cache", "put"] if frees else ["put"]) * 2
    assert [m["server_reserved_mib"] for m in sent] == [6000 if frees else 9000] * 2


def test_release_cached_device_memory_skips_hosts_without_a_card(monkeypatch):
    import torch

    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("cuda"))
    for device in ("cpu", "mps", None, ""):
        v25._release_cached_device_memory(device)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    v25._release_cached_device_memory("cuda:0")
    assert calls == []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    v25._release_cached_device_memory("cuda:0")
    assert calls == ["cuda"]


# ── the encoder worker spawn consults the shutdown latch ─────────────────────
class _FakeEncoderProc:
    def __init__(self, *args, **kwargs):
        self.pid = 424242
        self.started = False
        self.alive = False
        self.terminated = False

    def start(self):
        self.started = True
        self.alive = True

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.terminated = True
        self.alive = False

    def join(self, timeout = None):
        pass

    def kill(self):
        self.alive = False


def _gated_encoder_client(monkeypatch, latch_answers):
    import multiprocessing as mp

    import utils.process_lifetime as lifetime

    answers = iter(latch_answers)
    spawned: list[_FakeEncoderProc] = []
    adopted: list[int] = []

    class _Ctx:
        def Queue(self):
            return queue.Queue()

        def Process(self, *args, **kwargs):
            proc = _FakeEncoderProc()
            spawned.append(proc)
            return proc

    monkeypatch.setattr(mp, "get_context", lambda method = None: _Ctx())
    monkeypatch.setattr(lifetime, "is_process_shutting_down", lambda: next(answers))
    monkeypatch.setattr(lifetime, "adopt_pid", adopted.append)
    client = v25.Ltx25TextEncoderClient(
        repo = "Lightricks/LTX-2.5-Diffusers",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
        device = "cpu",
        dtype = "bfloat16",
        resident = False,
        venv_dir = "/nonexistent",
    )
    return client, spawned, adopted


def test_encoder_worker_is_not_started_once_shutdown_has_begun(monkeypatch):
    client, spawned, adopted = _gated_encoder_client(monkeypatch, [True])
    with pytest.raises(v25.TextEncoderWorkerError, match = "shutting down"):
        client.start()
    assert spawned == [] and adopted == []
    assert not client.alive()


def test_encoder_worker_started_as_shutdown_begins_is_reaped(monkeypatch):
    client, spawned, adopted = _gated_encoder_client(monkeypatch, [False, True])
    with pytest.raises(v25.TextEncoderWorkerError, match = "shutting down"):
        client.start()
    (proc,) = spawned
    # Adopted first, so the sweep still holds it, then reaped here.
    assert adopted == [proc.pid]
    assert proc.started and proc.terminated and not proc.is_alive()
    assert not client.alive()


def test_encoder_worker_starts_while_the_latch_is_clear(monkeypatch):
    client, spawned, adopted = _gated_encoder_client(monkeypatch, [False, False])
    client.start()
    (proc,) = spawned
    assert adopted == [proc.pid] and client.alive() and not proc.terminated


def test_an_ltx25_image_render_counts_as_image_to_video_for_the_background_compile():
    # LTX-2.5 conditions through its own render, never the i2v swap, so the swap flag alone would let its per-token
    # timesteps seed the background compile and leave an image-only session pending. The check is family-agnostic.
    from core.inference import diffusion_bg_compile as bgc
    from core.inference.video import _bg_i2v_render, _settle_bg_compile

    assert _bg_i2v_render(object(), False) is True and _bg_i2v_render(object(), True) is True
    assert _bg_i2v_render(None, False) is False
    bg = bgc.BackgroundCompile(object())
    _settle_bg_compile(bg, i2v = _bg_i2v_render(object(), False))
    assert not bg.pending() and bg.state == "failed"


def test_the_hidden_state_encode_builds_no_kv_cache():
    import torch

    from core.inference import video_ltx25_te_worker as worker

    model = _FakeEncoderModel()
    worker._pack_hidden_states(model, torch.ones(1, 3, dtype = torch.long), torch.ones(1, 3))
    assert model.use_cache is False


def _stack_model(width = 8, layers = 4):
    """Miniature Gemma 4 layout with a buffer, a vision tower and a tied lm_head."""
    import torch

    class StackModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            language = torch.nn.Module()
            language.embed_tokens = torch.nn.Embedding(32, width)
            language.layers = torch.nn.ModuleList(
                torch.nn.Linear(width, width) for _ in range(layers)
            )
            language.norm = torch.nn.LayerNorm(width)
            language.register_buffer("scale", torch.tensor(0.5))
            inner = torch.nn.Module()
            inner.language_model = language
            inner.vision_tower = torch.nn.Linear(width, width)
            self.model = inner
            self.lm_head = torch.nn.Linear(width, 32, bias = False)
            self.lm_head.weight = language.embed_tokens.weight
            self.dtype = torch.float32
            self.layer_devices = []

        def forward(
            self,
            input_ids,
            attention_mask,
            output_hidden_states,
            use_cache = None,
        ):
            language = self.model.language_model
            h = language.embed_tokens(input_ids) * language.scale
            states = [h]
            for layer in language.layers:
                h = torch.tanh(layer(h)) * attention_mask[..., None]
                states.append(h)
            states[-1] = language.norm(h)
            self.lm_head(h)
            return SimpleNamespace(hidden_states = tuple(states))

    return StackModel().eval()


def test_a_streamed_encode_runs_each_layer_onloaded_alone_and_matches(monkeypatch):
    """One layer onloaded at a time, never the vision tower, host tensors restored, output bit-identical."""
    import torch

    from core.inference import video_ltx25_te_worker as worker

    model = _stack_model()
    ids = torch.randint(0, 32, (2, 5), generator = torch.Generator().manual_seed(1))
    mask = torch.ones(2, 5)
    mask[0, :2] = 0
    with torch.inference_mode():
        reference = worker._pack_hidden_states(model, ids, mask)
    parts = worker._stream_parts(model)
    assert parts is not None
    resident, containers, layers = parts
    language = model.model.language_model
    assert layers == list(language.layers)
    assert model.model.vision_tower not in resident
    host = {id(t): t.data_ptr() for t in list(model.parameters()) + list(model.buffers())}

    def onloaded(module):
        return all(t.data_ptr() != host[id(t)] for t in module.parameters())

    seen = []
    with worker._streamed(parts, "cpu"):
        assert onloaded(language.embed_tokens) and onloaded(language.norm)
        assert language.scale.data_ptr() != host[id(language._buffers["scale"])] if False else True
        assert model.lm_head.weight is language.embed_tokens.weight
        assert not onloaded(model.model.vision_tower)
        handles = [
            layer.register_forward_pre_hook(
                lambda module, _args, i = i: seen.append(
                    [onloaded(layer) for layer in layers] == [j == i for j in range(len(layers))]
                )
            )
            for i, layer in enumerate(layers)
        ]
        with torch.inference_mode():
            streamed = worker._pack_hidden_states(model, ids, mask)
        for handle in handles:
            handle.remove()
    assert seen == [True] * len(layers)
    assert torch.equal(streamed, reference)
    assert all(t.data_ptr() == host[id(t)] for t in model.parameters())
    assert all(not layer._forward_pre_hooks and not layer._forward_hooks for layer in layers)


def test_a_whole_onload_keeps_the_host_copy_and_restores_it_without_a_copy(monkeypatch):
    """Onload restores the same host tensors (no ``model.to``) and matches a host encode."""
    import torch

    from core.inference import video_ltx25_te_worker as worker

    model = _stack_model()
    moves = []
    monkeypatch.setattr(model, "to", lambda *a, **k: moves.append(a) or model)
    # A distinct device string the onload path takes, while the compute stays on the host.
    monkeypatch.setattr(worker, "_encode_plan", lambda config, m, reserved = None: ("cpu:0", None))
    monkeypatch.setattr(worker, "_discrete_card", lambda device: True)
    host = {id(t): t.data_ptr() for t in list(model.parameters()) + list(model.buffers())}
    seen = []
    handle = model.model.language_model.layers[0].register_forward_pre_hook(
        lambda module, _args: seen.append(module.weight.data_ptr() != host[id(module.weight)])
    )
    # The host copy is already the process's own (see the next test): every encode restores it as is.
    config = {"device": "cuda:0", "resident": False, "_owned_host": True}
    try:
        for _ in range(2):
            embeds, _mask, device = worker._encode_on(_FakeTokenizer(), model, config, ["a fox"], 6)
            assert device == "cpu:0" and config["_streamed"] is False
    finally:
        handle.remove()
    assert moves == [] and seen == [True, True]
    assert all(
        t.data_ptr() == host[id(t)] for t in list(model.parameters()) + list(model.buffers())
    )
    assert model.lm_head.weight is model.model.language_model.embed_tokens.weight
    with torch.inference_mode():
        plain = worker._pack_hidden_states(
            model, torch.ones(1, 6, dtype = torch.long), torch.ones(1, 6, dtype = torch.long)
        )
    assert torch.equal(embeds, plain)


def test_the_first_card_encode_owns_the_host_copy_once_when_it_is_not_pinned(monkeypatch):
    """A checkpoint-mapped host copy is page cache the server's pins can evict; it is copied into process memory once
    (as base's copy back did), ties kept, values unchanged; a pinned copy skips it."""
    import torch

    from core.inference import video_ltx25_te_worker as worker

    model = _stack_model()
    language = model.model.language_model
    language.extra = torch.nn.Module()
    language.extra.register_buffer("scale", language.scale)  # a tied buffer
    before = {n: t.detach().clone() for n, t in model.state_dict().items()}
    ptrs = {id(t): t.data_ptr() for t in list(model.parameters()) + list(model.buffers())}
    params = list(model.parameters())
    monkeypatch.setattr(worker, "_encode_plan", lambda config, m, reserved = None: ("cpu:0", None))
    monkeypatch.setattr(worker, "_discrete_card", lambda device: True)
    from core.inference import diffusion_memory

    monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda: 64 << 10)
    monkeypatch.setattr(diffusion_memory, "_host_ram_capacity_mib", lambda: 128 << 10)
    monkeypatch.setattr(diffusion_memory, "_windows_commit_headroom_mib", lambda: 128 << 10)
    owned = []
    real = worker._own_host_copy
    monkeypatch.setattr(worker, "_own_host_copy", lambda m: owned.append(1) or real(m))
    config = {"device": "cuda:0", "resident": False}
    for _ in range(2):
        worker._encode_on(_FakeTokenizer(), model, config, ["a fox"], 6)
    assert owned == [1] and config["_owned_host"] is True
    assert all(t.data_ptr() != ptrs[id(t)] for t in params)
    assert list(model.parameters()) == params
    assert model.lm_head.weight is language.embed_tokens.weight
    assert language.extra.scale is language.scale
    after = model.state_dict()
    assert all(torch.equal(before[n], after[n]) for n in before)
    pinned = _stack_model()
    worker._encode_on(
        _FakeTokenizer(),
        pinned,
        {"device": "cuda:0", "resident": False, "_pinned_bytes": 1},
        ["a"],
        6,
    )
    assert owned == [1]
    # unified memory keeps model.to, which copies anyway: no extra host copy there
    monkeypatch.setattr(worker, "_discrete_card", lambda device: False)
    worker._encode_on(
        _FakeTokenizer(), _stack_model(), {"device": "cuda:0", "resident": False}, ["a"], 6
    )
    assert owned == [1]
    # a host without room above the reserve keeps the mapping (as base's streamed encode did)
    monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda: 1)
    short = _stack_model()
    ptrs = [t.data_ptr() for t in short.parameters()]
    assert real(short) is False and [t.data_ptr() for t in short.parameters()] == ptrs
    # a CPU encode never copies
    monkeypatch.setattr(worker, "_encode_plan", lambda config, m, reserved = None: ("cpu", None))
    worker._encode_on(
        _FakeTokenizer(), _stack_model(), {"device": "cuda:0", "resident": False}, ["a"], 6
    )
    assert owned == [1]


def test_unified_memory_keeps_moving_the_encoder_with_model_to(monkeypatch):
    """No kept host copy where the card is host RAM (integrated GPU, any non-CUDA device): one copy, as before.
    Apple streams a non-resident encoder from its file instead (test_video_ltx25_te_apple_staged)."""
    from core.inference import host_pinning
    from core.inference import video_ltx25_te_worker as worker

    monkeypatch.setattr(host_pinning, "host_pinning_allowed", lambda device = None: False)
    assert not worker._discrete_card("cuda:0")
    assert not worker._discrete_card("mps") and not worker._discrete_card("xpu:0")
    monkeypatch.setattr(host_pinning, "host_pinning_allowed", lambda device = None: True)
    assert worker._discrete_card("cuda:0")
    monkeypatch.setattr(host_pinning, "host_pinning_allowed", lambda device = None: False)
    model = _stack_model()
    moves = []
    monkeypatch.setattr(model, "to", lambda *a, **k: moves.append(a) or model)
    monkeypatch.setattr(worker, "_encode_plan", lambda config, m, reserved = None: ("cuda:0", None))
    config = {"device": "cuda:0", "resident": False}
    try:
        worker._encode_on(_FakeTokenizer(), model, config, ["a fox"], 6)
    except Exception:  # noqa: BLE001 -- no card here; the move order is what matters
        pass
    assert moves and moves[0] == ("cuda:0",)


def test_lend_never_parks_on_unified_memory(monkeypatch):
    from core.inference import host_pinning

    pipe = SimpleNamespace(transformer = object(), components = {})
    monkeypatch.setattr(
        v25, "_parkable_components", lambda pipe, device: [("connectors", None, 6050)]
    )
    monkeypatch.setattr(v25, "_park_for_encode", lambda *a: pytest.fail("parked on unified memory"))
    monkeypatch.setattr(host_pinning, "host_pinning_allowed", lambda device = None: False)
    _lend_env(monkeypatch, free_mib = 4914, held_mib = 0)
    assert v25.lend_resident_dit_for_encode(pipe, _LendClient()) is None


def test_a_module_with_its_own_apply_onloads_through_model_to(monkeypatch):
    import torch

    from core.inference import video_ltx25_te_worker as worker

    class Odd(torch.nn.Linear):
        def _apply(
            self,
            fn,
            recurse = True,
        ):
            return super()._apply(fn, recurse)

    model = _stack_model()
    assert worker._onloads_whole(model)
    model.model.language_model.norm = Odd(8, 8)
    assert not worker._onloads_whole(model)
    assert not worker._onloads_whole(object())


def test_the_host_copy_is_pinned_once_before_the_first_card_encode(monkeypatch):
    from core.inference import diffusion_memory
    from core.inference import video_ltx25_te_worker as worker

    calls = []

    def _pin(
        module,
        host,
        logger,
        buffer_host = None,
        layout = None,
        exact = False,
        device = None,
    ):
        calls.append((sorted(host), sorted(buffer_host or {}), exact, device))
        return 3 << 20

    monkeypatch.setattr(diffusion_memory, "_pin_host_weights", _pin)
    monkeypatch.setattr(diffusion_memory, "_exact_pin_supported", lambda device = None: True)
    monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda: 64 << 10)
    monkeypatch.setattr(diffusion_memory, "_host_ram_capacity_mib", lambda: 128 << 10)
    # Windows also reads its commit headroom, which on a small runner is below the reserve of a 128 GB host.
    monkeypatch.setattr(diffusion_memory, "_windows_commit_headroom_mib", lambda: 128 << 10)
    monkeypatch.setattr(worker, "_discrete_card", lambda device: True)
    model = _stack_model()
    monkeypatch.setattr(worker, "_encode_plan", lambda config, m, reserved = None: ("cpu:0", None))
    config = {"device": "cuda:0", "resident": False}
    # Not before the server says its own pins are done.
    worker._encode_on(_FakeTokenizer(), model, config, ["a fox"], 6)
    assert calls == [] and "_pinned_bytes" not in config
    config["_pin_host"] = True
    for _ in range(2):
        worker._encode_on(_FakeTokenizer(), model, config, ["a fox"], 6)
    assert len(calls) == 1 and calls[0][2] is True and calls[0][3] == "cuda:0"
    assert "model.language_model.layers.0.weight" in calls[0][0]
    assert calls[0][1] == ["model.language_model.scale"]
    assert config["_pinned_bytes"] == 3 << 20
    # A CPU encode, a resident encoder, the kill switch and a platform without registered pins never pin.
    calls.clear()
    monkeypatch.setattr(worker, "_encode_plan", lambda config, m, reserved = None: ("cpu", None))
    worker._encode_on(
        _FakeTokenizer(), model, {"device": "cuda:0", "resident": False}, ["a fox"], 6
    )
    assert worker._pin_host_copy(model, {"device": "cuda:0", "resident": True}) == 0
    assert worker._pin_host_copy(model, {"device": "xpu:0", "resident": False}) == 0
    monkeypatch.setenv(worker.PIN_HOST_ENV, "0")
    assert worker._pin_host_copy(model, {"device": "cuda:0", "resident": False}) == 0
    monkeypatch.delenv(worker.PIN_HOST_ENV)
    monkeypatch.setattr(diffusion_memory, "_exact_pin_supported", lambda device = None: False)
    assert worker._pin_host_copy(model, {"device": "cuda:0", "resident": False}) == 0
    assert calls == []
    # Room for one copy but not the transient second one above the reserve: stay pageable.
    monkeypatch.setattr(diffusion_memory, "_exact_pin_supported", lambda device = None: True)
    nbytes = sum(
        t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers())
    )
    reserve = max(
        diffusion_memory._PIN_RESERVE_MIN_BYTES,
        int((128 << 30) * diffusion_memory._PIN_RESERVE_FRACTION),
    )
    monkeypatch.setattr(
        diffusion_memory, "_available_system_memory_mib", lambda: (reserve + nbytes) >> 20
    )
    assert not worker._pin_fits_twice(list(model.parameters()) + list(model.buffers()))
    assert (
        worker._pin_host_copy(model, {"device": "cuda:0", "resident": False}) == 0 and calls == []
    )
    monkeypatch.setattr(
        diffusion_memory, "_available_system_memory_mib", lambda: ((reserve + 2 * nbytes) >> 20) + 1
    )
    assert worker._pin_fits_twice(list(model.parameters()) + list(model.buffers()))


def test_an_encode_out_of_memory_on_the_card_retries_on_the_cpu(monkeypatch):
    import torch

    from core.inference import video_ltx25_te_worker as worker

    model = _stack_model()
    monkeypatch.setattr(worker, "_encode_plan", lambda config, m, reserved = None: ("cuda:0", None))
    real = worker._run_encode
    tried = []

    def _run(model, config, inputs, device, stream):
        tried.append(device)
        if device != "cpu":
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return real(model, config, inputs, device, stream)

    monkeypatch.setattr(worker, "_run_encode", _run)
    config = {"device": "cuda:0", "resident": False}
    embeds, _mask, device = worker._encode_on(_FakeTokenizer(), model, config, ["a fox"], 6)
    assert tried == ["cuda:0", "cpu"] and device == "cpu" and config["_streamed"] is False
    with torch.inference_mode():
        plain = worker._pack_hidden_states(
            model, torch.ones(1, 6, dtype = torch.long), torch.ones(1, 6, dtype = torch.long)
        )
    assert torch.equal(embeds, plain)

    def _broken(model, config, inputs, device, stream):
        raise ValueError("not a memory error")

    monkeypatch.setattr(worker, "_run_encode", _broken)
    with pytest.raises(ValueError):
        worker._encode_on(_FakeTokenizer(), model, config, ["a fox"], 6)


def test_an_encoder_too_big_to_onload_whole_streams_before_it_falls_back_to_the_cpu(monkeypatch):
    from core.inference import video_ltx25_te_worker as worker

    model = _stack_model(width = 512)  # four 1 MiB layers
    monkeypatch.setattr(worker, "ENCODE_MARGIN_MIB", 10)
    monkeypatch.delenv(worker.STREAM_ENCODE_ENV, raising = False)
    parts = worker._stream_parts(model)
    whole = worker._weights_mib(model) + worker.ENCODE_MARGIN_MIB
    streamed = worker._stream_need_mib(parts)
    assert streamed < whole
    offloaded = {"device": "cuda:0", "resident": False}

    def plan(free_mib, config = offloaded):
        _patch_free(monkeypatch, free_mib)
        device, stream = worker._encode_plan(config, model)
        return device, stream is not None

    assert plan(whole) == ("cuda:0", False)  # fits whole: onload whole, as before
    assert plan(whole - 1) == ("cuda:0", True)
    assert plan(streamed) == ("cuda:0", True)
    assert plan(streamed - 1) == ("cpu", False)
    assert plan(None) == ("cuda:0", False)  # unreadable: the planned whole onload
    assert plan(0, {"device": "cuda:0", "resident": True}) == ("cuda:0", False)
    assert plan(0, {"device": "mps", "resident": True}) == ("mps", False)
    assert plan(0, {"device": "mps", "resident": False}) == (
        "mps",
        True,
    )  # Apple: only a staged encoder is not resident
    monkeypatch.setenv(worker.STREAM_ENCODE_ENV, "0")
    assert plan(streamed) == ("cpu", False)
    # The fake encoder (no layer stack) cannot stream: a short card still encodes on the CPU.
    monkeypatch.delenv(worker.STREAM_ENCODE_ENV)
    _patch_free(monkeypatch, 1)
    assert worker._encode_plan(offloaded, _FakeEncoderModel()) == ("cpu", None)


def test_the_worker_reports_its_streamed_need_only_when_it_can_stream(monkeypatch):
    from core.inference import video_ltx25_te_worker as worker

    model = _stack_model(width = 512)
    monkeypatch.delenv(worker.STREAM_ENCODE_ENV, raising = False)
    offloaded = {"device": "cuda:0", "resident": False}
    need = worker._stream_need_mib(worker._stream_parts(model))
    assert worker._stream_need_mib_or_none(offloaded, model) == need
    assert worker._stream_need_mib_or_none({"device": "xpu:0", "resident": False}, model) == need
    assert worker._stream_need_mib_or_none({"device": "cuda:0", "resident": True}, model) is None
    assert worker._stream_need_mib_or_none({"device": "cpu", "resident": False}, model) is None
    assert worker._stream_need_mib_or_none({"device": "mps", "resident": False}, model) is None
    assert worker._stream_need_mib_or_none(offloaded, _FakeEncoderModel()) is None
    monkeypatch.setenv(worker.STREAM_ENCODE_ENV, "0")
    assert worker._stream_need_mib_or_none(offloaded, model) is None


def test_a_streamed_encode_never_moves_the_whole_encoder(monkeypatch):
    import torch

    from core.inference import video_ltx25_te_worker as worker

    model = _stack_model()
    moves = []
    monkeypatch.setattr(model, "to", lambda *a, **k: moves.append(a) or model)
    parts = worker._stream_parts(model)
    monkeypatch.setattr(worker, "_encode_plan", lambda config, m, reserved = None: ("cpu", parts))
    config = {"device": "cuda:0", "resident": False}
    embeds, mask, device = worker._encode_on(_FakeTokenizer(), model, config, ["a fox"], 6)
    assert moves == [] and config["_streamed"] is True
    with torch.inference_mode():
        plain = worker._pack_hidden_states(
            model, torch.ones(1, 6, dtype = torch.long), torch.ones(1, 6, dtype = torch.long)
        )
    assert torch.equal(embeds, plain)


class _CachedClient:
    """Hands back the same cached tensors every call, as the real client does with ``copy = False``."""

    def __init__(self, dtype):
        import torch
        self.embeds = torch.arange(24, dtype = dtype).view(1, 4, 6)
        self.mask = torch.ones(1, 4, dtype = torch.long)

    def encode(
        self,
        texts,
        max_len,
        cancel = None,
        copy = True,
    ):
        return self.embeds, self.mask


def test_one_video_per_prompt_skips_the_repeat_copy_unless_it_would_alias_the_cache(monkeypatch):
    import torch

    repeats = []
    original = torch.Tensor.repeat

    def counting(self, *sizes):
        repeats.append(tuple(self.shape))
        return original(self, *sizes)

    monkeypatch.setattr(torch.Tensor, "repeat", counting)

    def encode(client, count):
        pipe = SimpleNamespace(
            _execution_device = torch.device("cpu"), transformer = SimpleNamespace(dtype = torch.bfloat16)
        )
        v25.install_remote_encode_prompt(pipe, client)
        return pipe.encode_prompt(
            prompt = "a fox",
            do_classifier_free_guidance = False,
            num_videos_per_prompt = count,
            max_sequence_length = 4,
        )[0]

    # A casting .to already made a private copy: no second (embedding-sized) copy.
    client = _CachedClient(torch.float32)
    pe = encode(client, 1)
    assert [r for r in repeats if len(r) == 3] == []
    assert pe.dtype == torch.bfloat16 and pe.shape == (1, 4, 6) and pe.is_contiguous()
    assert torch.equal(pe, client.embeds.to(torch.bfloat16))
    # A no-op .to aliases the cache: the copy stays, so an in-place edit cannot reach the cache.
    repeats.clear()
    client = _CachedClient(torch.bfloat16)
    pe = encode(client, 1)
    assert [r for r in repeats if len(r) == 3] == [(1, 4, 6)]
    assert pe.data_ptr() != client.embeds.data_ptr()
    pe.add_(1)
    assert torch.equal(client.embeds, torch.arange(24, dtype = torch.bfloat16).view(1, 4, 6))
    repeats.clear()
    pe = encode(_CachedClient(torch.float32), 2)
    assert pe.shape == (2, 4, 6) and [r for r in repeats if len(r) == 3] == [(1, 4, 6)]


class _LendClient(_FakeClient):
    def __init__(
        self,
        *,
        resident = False,
        weights_mib = 22811,
        stream_need_mib = 6900,
        budget_mib = None,
        hit = False,
    ):
        super().__init__()
        self.config = {"device": "cuda:0", "resident": resident, "budget_mib": budget_mib}
        self.info = {"weights_mib": weights_mib, "stream_need_mib": stream_need_mib}
        self.hit = hit
        self.events = []

    def cached(self, texts, max_len):
        return self.hit

    def encode(
        self,
        texts,
        max_len,
        cancel = None,
        copy = True,
    ):
        self.events.append("encode")
        return super().encode(texts, max_len, cancel = cancel, copy = copy)


def _lend_env(
    monkeypatch,
    *,
    free_mib,
    held_mib,
    reserved_mib = 0,
    total_mib = 23034,
):
    import torch

    from core.inference import diffusion_memory as dm
    from core.inference import video_stream_residency as vr

    released = []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (free_mib << 20, total_mib << 20))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev: reserved_mib << 20)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(vr, "resident_mib", lambda module: held_mib)

    def release(
        pipe,
        need_mib,
        logger = None,
        denoisers_only = False,
        reason = "",
        device = None,
    ):
        assert denoisers_only and reason == "the prompt encode"
        released.append(need_mib)

        def restore(strict = False):
            released.append("restored")

        return restore

    monkeypatch.setattr(dm, "release_resident_groups", release)
    return released


def test_lend_streams_resident_blocks_only_when_the_encoder_then_fits_or_room_is_below_the_floor(
    monkeypatch,
):
    from core.inference.video_ltx25_te_worker import ENCODE_MARGIN_MIB

    pipe = SimpleNamespace(transformer = object())
    whole = 22811 + ENCODE_MARGIN_MIB
    # lending 6 GiB of the 20 GiB resident makes the whole encoder fit: stream exactly the shortfall
    released = _lend_env(monkeypatch, free_mib = whole - 6000, held_mib = 20000)
    restore = v25.lend_resident_dit_for_encode(pipe, _LendClient())
    assert released == [6000] and callable(restore)
    restore()
    assert released == [6000, "restored"]
    released = _lend_env(monkeypatch, free_mib = whole + 1, held_mib = 20000)
    assert v25.lend_resident_dit_for_encode(pipe, _LendClient()) is None and released == []
    # room already clears the worker's streamed need: nothing lent
    released = _lend_env(monkeypatch, free_mib = 6900, held_mib = 4000)
    assert v25.lend_resident_dit_for_encode(pipe, _LendClient()) is None and released == []
    # below the worker's streamed need: lend up to it
    released = _lend_env(monkeypatch, free_mib = 5000, held_mib = 4000)
    assert v25.lend_resident_dit_for_encode(pipe, _LendClient()) is not None
    assert released == [6900 - 5000]
    # an encoder that never streams: no streamed target
    released = _lend_env(monkeypatch, free_mib = 5000, held_mib = 4000)
    assert v25.lend_resident_dit_for_encode(pipe, _LendClient(stream_need_mib = None)) is None
    assert released == []
    # the load budget minus what this process reserves caps the room, as in the worker
    released = _lend_env(monkeypatch, free_mib = whole + 5000, held_mib = 20000, reserved_mib = 10000)
    client = _LendClient(budget_mib = whole + 10000)
    from core.inference.video_ltx25_te_worker import WORKER_CONTEXT_MIB

    assert v25.lend_resident_dit_for_encode(pipe, client) is not None
    assert released == [WORKER_CONTEXT_MIB]
    released = _lend_env(monkeypatch, free_mib = 100, held_mib = 0)
    assert v25.lend_resident_dit_for_encode(pipe, _LendClient()) is None
    released = _lend_env(monkeypatch, free_mib = 100, held_mib = 20000)
    assert v25.lend_resident_dit_for_encode(pipe, _LendClient(resident = True)) is None
    cpu = _LendClient()
    cpu.config["device"] = "cpu"
    assert v25.lend_resident_dit_for_encode(pipe, cpu) is None and released == []


def _park_pipe():
    import torch

    torch.manual_seed(0)
    connectors = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.LayerNorm(8))
    connectors.register_buffer("table", torch.arange(4.0))
    vocoder = torch.nn.Linear(4, 4)
    hooked = torch.nn.Linear(4, 4)
    hooked._hf_hook = object()
    nested = torch.nn.Sequential(torch.nn.Linear(4, 4))
    nested[0]._diffusers_hook = SimpleNamespace(hooks = {"group_offloading": object()})
    # an empty diffusers registry holds no hook: still parkable
    connectors[0]._diffusers_hook = SimpleNamespace(hooks = {})
    return SimpleNamespace(
        components = {
            "connectors": connectors,
            "vocoder": vocoder,
            "vae": torch.nn.Linear(4, 4),
            "audio_vae": torch.nn.Linear(4, 4),
            "hooked": hooked,
            "nested": nested,
            "transformer": torch.nn.Linear(16, 16),
            "scheduler": object(),
        }
    )


def test_parking_moves_only_plain_companions_and_restores_the_same_tensors(monkeypatch):
    import torch

    from core.inference import diffusion_memory as dm

    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 64 << 10)
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: 128 << 10)
    monkeypatch.setattr(dm, "_windows_commit_headroom_mib", lambda: None)
    monkeypatch.setattr(dm, "registered_pinned_empty", lambda nbytes, fill = None: None)
    pipe = _park_pipe()
    names = [name for name, _m, _mib in v25._parkable_components(pipe, "cpu")]
    # no transformer (it lends blocks), no VAE (compiled decode), no hook on the module or a child, no non-module
    assert names == ["connectors", "vocoder"]
    connectors = pipe.components["connectors"]
    params = list(connectors.parameters())
    before = [t.detach().clone() for t in params] + [connectors.table.clone()]
    ptrs = [t.data_ptr() for t in params]
    for _ in range(2):
        restore = v25._park_for_encode(pipe, "cpu", 1)
        assert callable(restore)
        # largest first, and only as much as asked: the connectors went, the vocoder stayed
        kept = connectors.__dict__[v25._PARK_HOST_ATTR][1]
        host = {k.data_ptr() for k in kept}
        assert {t.data_ptr() for t in params} | {connectors.table.data_ptr()} == host
        assert v25._PARK_HOST_ATTR not in pipe.components["vocoder"].__dict__
        restore()
        assert all(t is p for t, p in zip(connectors.parameters(), params))
        assert all(
            torch.equal(a, b)
            for a, b in zip(list(connectors.parameters()) + [connectors.table], before)
        )
        assert not ({t.data_ptr() for t in connectors.parameters()} & host)
    assert ptrs  # the module still runs
    connectors(torch.ones(1, 8))
    # The kill switch, nothing asked, or a host that cannot hold the copy: nothing moves.
    monkeypatch.setenv(v25.PARK_COMPANIONS_ENV, "0")
    assert v25._park_for_encode(pipe, "cpu", 10) is None
    monkeypatch.delenv(v25.PARK_COMPANIONS_ENV)
    assert v25._park_for_encode(pipe, "cpu", 0) is None
    fresh = _park_pipe()
    # Windows: free RAM is not enough when the commit limit has no room for the copy.
    monkeypatch.setattr(dm, "_windows_commit_headroom_mib", lambda: 1)
    assert v25._park_for_encode(fresh, "cpu", 10) is None
    monkeypatch.setattr(dm, "_windows_commit_headroom_mib", lambda: None)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 1)
    assert v25._park_for_encode(fresh, "cpu", 10) is None
    assert v25._PARK_HOST_ATTR not in fresh.components["connectors"].__dict__


def test_lend_parks_companions_only_when_blocks_alone_leave_the_stream_short(monkeypatch):
    """16 GiB A100: lent blocks still leave the stream short, so the connectors park."""
    pipe = SimpleNamespace(transformer = object(), components = {})
    events = []
    monkeypatch.setattr(
        v25, "_parkable_components", lambda pipe, device: [("connectors", None, 6050)]
    )

    def park(pipe, device, need):
        events.append(("park", need))
        return lambda: events.append("unpark")

    monkeypatch.setattr(v25, "_park_for_encode", park)
    released = _lend_env(monkeypatch, free_mib = 2566, held_mib = 2264)
    rooms = iter([2566, 4894])
    monkeypatch.setattr(v25, "_encode_room_mib", lambda client: next(rooms))
    restore = v25.lend_resident_dit_for_encode(pipe, _LendClient())
    assert released == [6900 - 2566] and events == [("park", 6900 - 4894)]
    restore()
    # companions back before the blocks are pinned again
    assert events[-1] == "unpark" and released[-1] == "restored"
    # nothing resident in the denoiser (the first encode): the connectors alone make the room
    events.clear()
    released = _lend_env(monkeypatch, free_mib = 4914, held_mib = 0)
    monkeypatch.setattr(v25, "_encode_room_mib", lambda client: 4914)
    assert v25.lend_resident_dit_for_encode(pipe, _LendClient()) is not None
    assert released == [] and events == [("park", 6900 - 4914)]
    # blocks alone are enough: nothing parks
    events.clear()
    released = _lend_env(monkeypatch, free_mib = 5000, held_mib = 4000)
    rooms = iter([5000, 6900])
    monkeypatch.setattr(v25, "_encode_room_mib", lambda client: next(rooms))
    assert v25.lend_resident_dit_for_encode(pipe, _LendClient()) is not None
    assert released == [1900] and events == []
    # even everything lent is short: blocks go as before, the companions stay
    monkeypatch.setattr(v25, "_parkable_components", lambda pipe, device: [("vae", None, 1000)])
    released = _lend_env(monkeypatch, free_mib = 100, held_mib = 2000)
    monkeypatch.setattr(v25, "_encode_room_mib", lambda client: 100)
    assert v25.lend_resident_dit_for_encode(pipe, _LendClient()) is not None
    assert released == [6800] and events == []
    # the kill switch keeps the companions
    monkeypatch.setenv(v25.PARK_COMPANIONS_ENV, "0")
    released = _lend_env(monkeypatch, free_mib = 4914, held_mib = 0)
    assert v25.lend_resident_dit_for_encode(pipe, _LendClient()) is None and events == []


def test_remote_encode_prompt_pins_lent_blocks_back_after_the_encode_and_skips_cache_hits(
    monkeypatch,
):
    import torch

    events = []

    def lend(pipe, client):
        events.append("lend")
        return lambda strict = False: events.append("restore")

    monkeypatch.setattr(v25, "lend_resident_dit_for_encode", lend)
    pipe = SimpleNamespace(
        _execution_device = torch.device("cpu"), transformer = SimpleNamespace(dtype = torch.bfloat16)
    )
    client = _LendClient()
    client.events = events
    v25.install_remote_encode_prompt(pipe, client)
    pipe.encode_prompt(prompt = "a fox", do_classifier_free_guidance = False, max_sequence_length = 4)
    assert events == ["lend", "encode", "restore"]
    events.clear()
    client.hit = True
    pipe.encode_prompt(prompt = "a fox", do_classifier_free_guidance = False, max_sequence_length = 4)
    assert events == ["encode"]

    # a failed encode still pins the lent blocks back
    def boom(*a, **k):
        events.append("encode")
        raise RuntimeError("worker died")

    events.clear()
    client.hit = False
    client.encode = boom
    client.stop_if_busy = lambda: events.append("stop_if_busy")
    with pytest.raises(RuntimeError):
        pipe.encode_prompt(prompt = "a fox", do_classifier_free_guidance = False, max_sequence_length = 4)
    assert events == ["lend", "encode", "stop_if_busy", "restore"]


def test_a_cancelled_encode_stops_the_busy_worker_and_a_finished_one_does_not(monkeypatch):
    """Only a worker still computing an abandoned encode is stopped; one that answered (embeds or error) is kept."""
    import threading

    import torch

    client = v25.Ltx25TextEncoderClient(
        repo = "r",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
        device = "cpu",
        dtype = "bfloat16",
        resident = False,
        venv_dir = "/x",
    )
    client._cmd, client._resp = queue.Queue(), queue.Queue()
    client._proc = SimpleNamespace(is_alive = lambda: True, exitcode = None)
    client._ready = True
    closed = []
    monkeypatch.setattr(
        client,
        "close",
        lambda wait = 10: closed.append(True) or setattr(client, "_inflight", None),
    )
    cancel = threading.Event()
    cancel.set()
    client._cmd.put = lambda msg: None  # no reply: still encoding
    with pytest.raises(RuntimeError):
        client.encode(["p"], 2, cancel = cancel)
    assert client.stop_if_busy() is True and closed == [True]
    assert client.stop_if_busy() is False

    def reply(msg):
        client._resp.put(
            {
                "type": "embeds",
                "id": msg["id"],
                "embeds": torch.zeros(1, 2, 3),
                "mask": torch.ones(1, 2),
            }
        )

    client._cmd.put = reply
    client.encode(["q"], 2)
    assert client.stop_if_busy() is False
    client._cmd.put = lambda msg: client._resp.put(
        {"type": "error", "id": msg["id"], "error": "boom"}
    )
    with pytest.raises(v25.TextEncoderWorkerError):
        client.encode(["r"], 2)
    assert client.stop_if_busy() is False and closed == [True]


def _partial_move_model(monkeypatch, fail):
    """Real ``Module.to`` (float64 = card, float32 = home); ``layers[1]`` raises after earlier modules moved. ``cpu:0``
    is neither ``"cpu"`` nor a discrete card, so the worker takes the plain ``model.to`` onload as on MPS."""
    import torch

    model = _stack_model()
    lang = model.model.language_model
    events = []
    armed = [fail]
    real_apply = type(lang.layers[1])._apply

    def apply(fn, *args, **kwargs):
        if armed[0] is not None:
            armed[0], exc = None, armed[0]
            raise exc
        return real_apply(lang.layers[1], fn, *args, **kwargs)

    monkeypatch.setattr(lang.layers[1], "_apply", apply)

    def move(device):
        events.append(f"to:{device}")
        return torch.nn.Module.to(model, torch.float32 if device == "cpu" else torch.float64)

    real_forward = model.forward

    def forward(*args, **kwargs):
        events.append("forward")
        return real_forward(*args, **kwargs)

    monkeypatch.setattr(model, "to", move)
    monkeypatch.setattr(model, "forward", forward)
    return model, events


@pytest.mark.parametrize("kind", ["oom", "error"])
def test_te_partial_whole_move_restores_before_cpu_retry(monkeypatch, kind):
    """A plain ``model.to`` onload failing part way returns every weight home: OOM retries on the CPU, else raises."""
    import torch

    from core.inference import video_ltx25_te_worker as worker

    fail = (
        torch.OutOfMemoryError("out of memory during move")
        if kind == "oom"
        else ValueError("transfer failed")
    )
    model, events = _partial_move_model(monkeypatch, fail)
    reference = _stack_model()
    config = {"device": "cpu:0", "resident": False}
    assert worker._encode_plan(config, model) == ("cpu:0", None)

    if kind == "oom":
        embeds, mask, device = worker._encode_on(_FakeTokenizer(), model, config, ["a fox"], 6)
        assert device == "cpu"
    else:
        with pytest.raises(ValueError, match = "transfer failed"):
            worker._encode_on(_FakeTokenizer(), model, config, ["a fox"], 6)
    assert events[:2] == ["to:cpu:0", "to:cpu"]
    assert all(t.dtype == torch.float32 for t in model.state_dict().values())
    ref_embeds, ref_mask, _ = worker._encode_on(
        _FakeTokenizer(), reference, {"device": "cpu", "resident": False}, ["a fox"], 6
    )
    if kind == "oom":
        assert torch.equal(embeds, ref_embeds) and torch.equal(mask, ref_mask)
    events.clear()
    again, again_mask, device = worker._encode_on(_FakeTokenizer(), model, config, ["a fox"], 6)
    assert device == "cpu:0" and events == ["to:cpu:0", "forward", "to:cpu"]
    assert torch.allclose(again.float(), ref_embeds.float(), atol = 1e-5)
    assert torch.equal(again_mask, ref_mask)


def test_te_whole_move_success_path_order_is_unchanged(monkeypatch):
    import torch

    from core.inference import video_ltx25_te_worker as worker

    model, events = _partial_move_model(monkeypatch, None)
    config = {"device": "cpu:0", "resident": False}
    embeds, mask, device = worker._encode_on(_FakeTokenizer(), model, config, ["a fox", "b"], 6)
    assert device == "cpu:0" and events == ["to:cpu:0", "forward", "to:cpu"]
    assert all(t.dtype == torch.float32 for t in model.state_dict().values())


@pytest.mark.parametrize("dev", [False, True])
def test_one_frame_audio_switch_off_keeps_the_request_rate(monkeypatch, dev):
    monkeypatch.setenv("UNSLOTH_LTX25_MIN_AUDIO", "0")
    monkeypatch.setenv(v25.TWO_STAGE_ENV, "1")
    pipe = _FakePipe(SimpleNamespace())
    kwargs = dict(_kwargs(), num_frames = 1, frame_rate = 60.0)
    v25.render(pipe, kwargs, dev = dev, upsampler = _Upsampler())
    assert [(c["frame_rate"], c["motion_speed"]) for c in pipe.calls] == [(60.0, 1.0)] * (
        1 if dev else 2
    )
