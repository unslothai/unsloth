# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A folder above a local model says nothing about the model: not its memory price, variant, recipe or refusal. Hub ids
and a folder that is named after the model keep their answers."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from core.inference import diffusion as diff
from core.inference import diffusion_families as df
from core.inference import video as vid
from core.inference import video_families as vf
from core.inference import sd_cpp_args
from core.inference.diffusion_memory import estimate_image_runtime_mib
from core.inference.family_name_match import model_identity


def _fam(name):
    return next(f for f in df._FAMILIES if f.name == name)


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in (*value.keys(), *value.values()):
            yield from _strings(item)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            yield from _strings(item)


def _catalog_ids():
    ids = set()
    for fam in (*df._FAMILIES, *vf._FAMILIES):
        for field in dataclasses.fields(fam):
            ids.update(s for s in _strings(getattr(fam, field.name)) if s.count("/") == 1)
    return sorted(ids)


def test_every_hub_id_of_the_catalog_is_read_whole():
    ids = _catalog_ids()
    assert len(ids) > 50
    assert [i for i in ids if model_identity(i) != i] == []


def test_a_path_names_its_model_as_the_page_reads_it():
    fixture = Path(__file__).parent / "fixtures/model_path_identity.json"
    cases = json.loads(fixture.read_text(encoding = "utf-8"))
    assert [(p, model_identity(p)) for p, _ in cases] == [tuple(c) for c in cases]


def _price(
    repo,
    file = None,
    family = "qwen-image-2.1",
    base = "Qwen/Qwen-Image-2.1",
):
    hint = diff._image_variant_hint(family, file, repo, base)
    return estimate_image_runtime_mib(width = 1024, height = 1024, family = hint)


@pytest.mark.parametrize(
    "folder",
    [
        r"D:\photo editing\Qwen-Image-2.1",
        "/home/me/turbo downloads/Qwen-Image-2.1",
        "/data/edit/distilled/Qwen-Image-2.1/transformer",
        "~/edited/Qwen-Image-2.1",
    ],
)
def test_the_price_of_a_model_does_not_depend_on_where_it_lies(folder):
    want = _price("Qwen/Qwen-Image-2.1")
    assert _price(folder) == want
    assert _price(folder, "qwen-image-2.1-Q4_K_M.gguf") == want
    assert _price(folder, base = folder) == want


def test_a_folder_named_after_an_edit_or_turbo_model_keeps_its_price():
    z = ("z-image", "Tongyi-MAI/Z-Image")
    assert _price(r"D:\models\Z-Image-Turbo", None, *z) == _price(
        "Tongyi-MAI/Z-Image-Turbo", None, *z
    )
    assert _price("/models/Z-Image-Turbo/z.gguf", None, *z) < _price("/models/z.gguf", None, *z)
    assert df.comfy_flow_shift_for(_fam("qwen-image-edit"), "/m/Qwen-Image-Edit-2509") == 3.0


def test_the_recipe_follows_the_model_not_the_folder_above_it():
    edit = _fam("qwen-image-edit")
    path = "/data/qwen-image-edit-2509 and newer/Qwen-Image-Edit-2511"
    assert df.comfy_flow_shift_for(edit, path) == df.comfy_flow_shift_for(
        edit, "Qwen/Qwen-Image-Edit-2511"
    )
    flux = _fam("flux.1")
    path = "/data/flux1-schnell and dev/flux1-dev"
    assert df.transformer_config_overrides_for(flux, path) == df.transformer_config_overrides_for(
        flux, "black-forest-labs/FLUX.1-dev"
    )
    assert not df.transformer_variant_differs_from_base(flux, "black-forest-labs/FLUX.1-dev", path)


def test_a_klein_next_to_the_kv_or_the_9b_one_stays_itself():
    klein = _fam("flux.2-klein")
    path = "/data/FLUX.2-klein-9B-KV and others/FLUX.2-klein-4B"
    hub = "black-forest-labs/FLUX.2-klein-4B"
    assert df.family_pipeline_class(klein, path) == df.family_pipeline_class(klein, hub)
    assert df.named_variant_base(klein, path) == df.named_variant_base(klein, hub)
    assert df.sd_cpp_text_encoders_for(klein, path, "q4.gguf") == df.sd_cpp_text_encoders_for(
        klein, hub, "q4.gguf"
    )
    assert df.sd_cpp_text_encoders_for(klein, "/data/x/FLUX.2-klein-9B", "q4.gguf") != (
        df.sd_cpp_text_encoders_for(klein, hub, "q4.gguf")
    )


def test_a_refusal_needs_the_model_itself():
    assert df.excluded_model_reason("/data/HunyuanImage-3/FLUX.1-dev") is None
    assert df.excluded_model_reason("/data/HunyuanImage-3.0")
    assert vf.unsupported_video_checkpoint_reason("/data/Wan2.1-VACE-14B/LTX-2.3") is None
    assert vf.unsupported_video_checkpoint_reason("/data/Wan2.1-VACE-14B")
    assert vf.unsupported_video_checkpoint_reason(
        "/hub/models--Wan-AI--Wan2.1-VACE-14B-diffusers/snapshots/abc123"
    )
    ltx = next(f for f in vf._FAMILIES if f.name == "ltx-2")
    assert vf.video_checkpoint_refusal(ltx, "/data/ltx-video/renamed") is None
    assert vf.video_checkpoint_refusal(ltx, "/data/ltx-video")


def test_an_ltx2_file_is_not_taken_for_the_next_version():
    fam = next(f for f in vf._FAMILIES if f.name == "ltx-2")
    looks = vid.VideoBackend._pick_looks_like_ltx23
    assert not looks(fam, "/backup 2.3/ltx-2", "ltx-2-Q4_K_M.gguf", "gguf")
    assert looks(fam, "/backup/ltx-2.3", "ltx-Q4_K_M.gguf", "gguf")
    kwargs = vf.video_i2v_call_kwargs
    assert kwargs(fam, "/backup ltx-2.3/LTX-2") == kwargs(fam, "Lightricks/LTX-2")
    assert kwargs(fam, "/backup/LTX-2.3") == kwargs(fam, "Lightricks/LTX-2.3")


@pytest.mark.parametrize("engine", ["diffusers", "sd.cpp"])
def test_a_moss_sft_model_below_a_base_folder_stays_sft(engine):
    if engine == "diffusers":
        pytest.importorskip("diffusers")
        from core.inference.diffusion_moss_image import is_base_checkpoint as is_base
    else:
        is_base = sd_cpp_args.moss_is_base_checkpoint
    assert not is_base("/data/MOSS-Image-Base and SFT/MOSS-Image-SFT")
    assert is_base("/data/MOSS-Image-Base/transformer/model.safetensors")
    assert is_base("OpenMOSS-Team/MOSS-Image-Base")


def test_a_klein_of_unknown_size_takes_none_from_the_folder_above():
    from hub.services.models.gguf_variants import _variant_dependency_key
    assert ":unknown:" in _variant_dependency_key("/data/9b models/FLUX.2-klein", "q4.gguf")
    assert ":unknown:" not in _variant_dependency_key("/data/FLUX.2-klein-9B", "q4.gguf")
