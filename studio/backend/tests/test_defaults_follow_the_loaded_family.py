# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Steps and guidance come from the model that the load found, not from a second reading of its name."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.inference import diffusion as d
from core.inference import diffusion_families as df
from core.inference import video
from core.inference import video_families as vf

from ._whole_model_files import write_whole

_HEADERS = json.loads(
    (Path(__file__).parent / "fixtures" / "comfy_checkpoint_headers.json").read_text(
        encoding = "utf-8"
    )
)
A14B = "wan2.2_t2v_high_noise_14B_fp16.safetensors"
SMALL = "wan2.2_ti2v_5B_fp16.safetensors"


def _shapes(suffix):
    return next(v for k, v in _HEADERS.items() if k.endswith(suffix))["shapes"]


def _video_defaults(repo, name):
    fam, _by_header = video._resolve_load_family_with_source(repo, name, None)
    state = SimpleNamespace(
        family = fam,
        pipe = None,
        variant_id = None,
        gguf_filename = name,
        display_repo_id = None,
        repo_id = repo,
        base_repo = fam.base_repo,
    )
    return fam.name, video._generation_defaults(state)


@pytest.mark.parametrize(
    "header, name, family, want",
    [
        (A14B, "my_wan_high_noise.safetensors", "wan2.2-t2v-a14b", (20, 3.5)),
        (A14B, "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors", "wan2.2-t2v-a14b", (20, 3.5)),
        (A14B, "wan22_high_noise.safetensors", "wan2.2-t2v-a14b", (20, 3.5)),
        (A14B, "my_wan_high_noise_4steps.safetensors", "wan2.2-t2v-a14b", (4, 1.0)),
        (SMALL, "my_wan.safetensors", "wan2.2-ti2v-5b", (20, 5.0)),
        (SMALL, "wan2.2_t2v_A14B_mine.safetensors", "wan2.2-ti2v-5b", (20, 5.0)),
    ],
)
def test_a_wan_file_starts_with_the_recipe_of_its_header(tmp_path, header, name, family, want):
    write_whole(tmp_path / name, _shapes(header))
    assert _video_defaults(str(tmp_path), name) == (family, want)


@pytest.mark.parametrize(
    "repo, name",
    [
        (
            "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
            "split_files/diffusion_models/wan2.2_t2v_low_noise_14B_fp16.safetensors",
        ),
        ("bullerwins/Wan2.2-T2V-A14B-GGUF", "wan2.2_t2v_high_noise_14B_Q4_K_M.gguf"),
    ],
)
def test_the_published_a14b_files_start_at_guidance_3_5(repo, name):
    assert _video_defaults(repo, name) == ("wan2.2-t2v-a14b", (20, 3.5))


def test_every_video_family_has_the_same_recipe_under_its_own_name():
    for fam in vf._FAMILIES:
        if fam.name == "ltx-2.5":  # dev or distilled, by name
            continue
        want = (fam.default_steps, fam.default_guidance)
        assert vf.default_video_generation_params(fam.name, fallback = want, family = fam.name) == want
        assert vf.default_video_generation_params(fam.name, fallback = want) == want, fam.name


def _image_defaults(
    repo,
    name,
    family = None,
):
    fam = df.detect_family("", override = family) if family else df.detect_family_for_pick(repo, name)
    found = d._generation_defaults_for(repo, name, fam.base_repo, family = fam)
    return fam.name, found["steps"], found["guidance"]


@pytest.mark.parametrize(
    "header, name, want",
    [
        ("flux-2-klein-4b.safetensors", "flux1-dev-mine.safetensors", ("flux.2-klein", 4, 1.0)),
        ("diffusers/sdxl/UNet2DConditionModel", "krea_style_xl.safetensors", ("sdxl", 25, 7.0)),
        ("diffusers/sdxl/UNet2DConditionModel", "chroma_xl.safetensors", ("sdxl", 25, 7.0)),
        (
            "diffusers/sdxl/UNet2DConditionModel",
            "krea_xl_lightning_4step.safetensors",
            ("sdxl", 4, 0.0),
        ),
        ("flux1-dev.safetensors", "krea_look.safetensors", ("flux.1", 20, 3.5)),
    ],
)
def test_an_image_file_starts_with_the_recipe_of_its_header(tmp_path, header, name, want):
    write_whole(tmp_path / name, _shapes(header))
    assert _image_defaults(str(tmp_path), name) == want


@pytest.mark.parametrize(
    "repo, name, family, want",
    [
        ("DeepBeepMeep/Flux", "flux1-chroma_hd_bf16.safetensors", None, ("chroma", 26, 3.5)),
        (
            "someone/kontext-gguf",
            "my_flux1_edit-Q4_0.gguf",
            "flux.1-kontext",
            ("flux.1-kontext", 20, 2.5),
        ),
        ("someone/FLUX.1-gguf", "flux-krea-dev-Q4_K_M.gguf", "flux.1", ("flux.1", 20, 3.5)),
        # Nothing read the header of this Hub file: its own name is the better hint than its repo's.
        (
            "DeepBeepMeep/Ideogram4",
            "Ideogram4_6_bf16.safetensors",
            "ideogram-4",
            ("ideogram-4", 12, 1.0),
        ),
    ],
)
def test_a_hub_file_starts_with_the_recipe_of_its_family(repo, name, family, want):
    assert _image_defaults(repo, name, family) == want


def test_the_page_is_told_when_the_family_outranks_the_name(tmp_path):
    for name in ("krea_style_xl.safetensors", "my_sdxl.safetensors"):
        write_whole(tmp_path / name, _shapes("diffusers/sdxl/UNet2DConditionModel"))

    def told(name):
        state = SimpleNamespace(
            family = df.detect_family("sdxl"),
            gguf_filename = name,
            repo_id = str(tmp_path),
            base_repo = "stabilityai/stable-diffusion-xl-base-1.0",
        )
        return d.file_generation_defaults(state)

    recipe = {"steps": 25, "guidance": 7.0}
    assert told("krea_style_xl.safetensors") == {
        "generation_defaults": recipe,
        "generation_defaults_from_header": True,
    }
    assert told("my_sdxl.safetensors") == {
        "generation_defaults": recipe,
        "generation_defaults_from_header": False,
    }


def test_every_image_row_belongs_to_a_family():
    known = df._row_families()
    assert set(known) == {key for key, *_ in df._GENERATION_DEFAULTS}
    assert set(known.values()) == {fam.name for fam in df._FAMILIES}
    for fam in df._FAMILIES:
        row = df._generation_defaults_row(fam.base_repo, family = fam.name)
        assert row == df._generation_defaults_row(fam.base_repo) is not None, fam.name


class _Config(dict):
    __getattr__ = dict.get


def _part(kind = "Part", **config):
    part = type(kind, (), {})()
    part.config = _Config(config)
    return part


def _euler(shift, dynamic = False):
    return _part("FlowMatchEulerDiscreteScheduler", shift = shift, use_dynamic_shifting = dynamic)


def _folder(
    name,
    family,
    *,
    scheduler = None,
    transformer = (),
    is_distilled = None,
    pipeline = None,
    grid = None,
):
    """The state of a loaded pipeline folder. ``is_distilled``: as model_index.json has it."""
    fam = df.detect_family(family)
    config = {"sample_sigmas": grid} if grid else {}
    if family in ("flux.2-klein", "krea-2") and pipeline is None:
        config["is_distilled"] = bool(is_distilled)
    pipe = _part(pipeline or fam.pipeline_class, **config)
    pipe.transformer = _part(**dict(transformer))
    pipe.scheduler = scheduler or _euler(1.0, True)
    path = f"/models/{name}"
    return SimpleNamespace(
        family = fam,
        pipe = pipe,
        repo_id = path,
        base_repo = path,
        gguf_filename = None,
        picked_kind = None,
        loaded_model = d.loaded_model(pipe, fam, path, is_distilled),
    )


def _folder_defaults(state):
    found = d._state_generation_defaults(state)
    return found["steps"], found["guidance"], d._defaults_correct_the_name(state)


def test_a_folder_with_a_name_of_its_own_gets_the_recipe_of_its_family():
    for fam in df._FAMILIES:
        state = _folder("my-mix", fam.name)
        steps, guidance, _corrects = _folder_defaults(state)
        assert (steps, guidance) == df.default_generation_params(
            state.loaded_model.repo, family = fam.name
        )
        assert (steps, guidance) != (9, 0.0), fam.name


_LCM = "FlowMatchLCMScheduler"
_XL_TURBO = {
    "beta_start": 0.00085,
    "beta_end": 0.012,
    "beta_schedule": "scaled_linear",
    "num_train_timesteps": 1000,
    "prediction_type": "epsilon",
    "steps_offset": 1,
    "timestep_spacing": "trailing",
}
_GRID = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.3, 0.1]


@pytest.mark.parametrize(
    "family, configs, want",
    [
        ("flux.1", {"transformer": {"guidance_embeds": True}}, (20, 3.5)),
        ("flux.1", {"transformer": {"guidance_embeds": False}}, (4, 0.0)),
        ("flux.2-klein", {"is_distilled": True}, (4, 1.0)),
        ("flux.2-klein", {}, (20, 5.0)),
        ("flux.2-klein", {"pipeline": "Flux2KleinKVPipeline"}, (4, 1.0)),
        ("krea-2", {"is_distilled": True}, (8, 0.0)),
        ("krea-2", {"is_distilled": False}, (52, 3.5)),
        ("z-image", {"scheduler": _euler(3.0)}, (8, 0.0)),
        ("z-image", {"scheduler": _euler(6.0)}, (25, 3.0)),
        ("hidream-i1", {"scheduler": _part(_LCM, shift = 6.0)}, (28, 0.0)),
        ("hidream-i1", {"scheduler": _part(_LCM, shift = 3.0)}, (16, 0.0)),
        ("chroma", {"scheduler": _euler(1.0)}, (16, 1.0)),
        ("chroma", {"scheduler": _euler(3.0)}, (26, 3.5)),
        ("hunyuanimage-2.1", {"transformer": {"guidance_embeds": True}}, (8, 3.25)),
        ("qwen-image", {"scheduler": _euler(3.0)}, (4, 1.0)),
        ("qwen-image-2.1", {"grid": _GRID}, (8, 1.0)),
        (
            "sdxl",
            {"scheduler": _part("EulerAncestralDiscreteScheduler", **_XL_TURBO)},
            (1, 0.0),
        ),
        (
            "sdxl",
            {
                "scheduler": _part(
                    "EulerAncestralDiscreteScheduler",
                    **{**_XL_TURBO, "timestep_spacing": "leading"},
                )
            },
            (25, 7.0),
        ),
    ],
)
def test_the_configs_of_a_folder_tell_the_version(family, configs, want):
    assert _folder_defaults(_folder("my-mix", family, **configs)) == (*want, True)


@pytest.mark.parametrize(
    "name, family, configs, want",
    [
        # The name states the family only, or a version that no row knows.
        ("FLUX.2-klein-4B-Base", "flux.2-klein", {}, (20, 5.0, True)),
        ("flux.2-klein-anime", "flux.2-klein", {"is_distilled": False}, (20, 5.0, True)),
        ("krea-2-anime", "krea-2", {"is_distilled": False}, (52, 3.5, True)),
        ("z-image-anime", "z-image", {"scheduler": _euler(3.0)}, (8, 0.0, True)),
        ("hidreami1fast", "hidream-i1", {"scheduler": _part(_LCM, shift = 3.0)}, (16, 0.0, True)),
        ("krea_look_xl", "sdxl", {}, (25, 7.0, True)),
        # The name states the version, or the configs leave it open: as before.
        ("FLUX.2-klein-base-4B", "flux.2-klein", {}, (20, 5.0, False)),
        ("Flux.2-Klein-9B-sdnq", "flux.2-klein", {}, (4, 1.0, False)),
        ("Krea-2-Turbo-Diffusers", "krea-2", {}, (8, 0.0, False)),
        ("Z-Image-Turbo-FP8", "z-image", {"scheduler": _euler(6.0)}, (8, 0.0, False)),
        ("Z-Image-Base", "z-image", {"scheduler": _euler(3.0)}, (25, 3.0, False)),
        ("OpenFLUX.1", "flux.1", {"transformer": {"guidance_embeds": False}}, (20, 3.5, False)),
        ("sdxl-turbo", "sdxl", {}, (1, 0.0, False)),
        # A fast name keeps its steps, with the guidance of the model.
        ("krea-2-raw-6-step", "krea-2", {"is_distilled": False}, (6, 0.0, False)),
        ("juggernaut-lightning-4step", "sdxl", {}, (4, 0.0, False)),
        ("my-8step-klein-mix", "flux.2-klein", {"is_distilled": False}, (8, 1.0, True)),
    ],
)
def test_the_name_of_a_folder_against_its_configs(name, family, configs, want):
    assert _folder_defaults(_folder(name, family, **configs)) == want


def test_a_folder_of_flux_1_dev_gets_the_shift_and_no_negative_prompt_of_its_version():
    dev = _folder("my-mix", "flux.1", transformer = {"guidance_embeds": True})
    named = _folder("FLUX.1-dev", "flux.1", transformer = {"guidance_embeds": True})
    shift = df.comfy_flow_shift_for(dev.family, dev.loaded_model.repo)
    assert shift == df.comfy_flow_shift_for(named.family, named.repo_id) is not None
    assert d._state_shift_node(dev) == d._state_shift_node(named) == "flux"
    distilled = _folder("my-mix", "hunyuanimage-2.1", transformer = {"use_meanflow": True})
    assert d._default_negative_prompt(distilled) is None
    assert d._default_negative_prompt(_folder("my-mix", "hunyuanimage-2.1"))


@pytest.mark.parametrize(
    "name, gated, dynamic, want",
    [
        ("my-clips", True, False, (8, 1.0)),
        ("my-clips", True, True, vf.LTX23_DEV_DEFAULTS),
        ("my-clips", False, True, (40, 4.0)),
        ("LTX-2.3-anime", True, False, vf.LTX23_DEV_DEFAULTS),
        ("ltx-2-distilled", True, True, (8, 1.0)),
    ],
)
def test_an_ltx_folder_starts_with_the_recipe_of_its_version(name, gated, dynamic, want):
    from core.inference.video_ltx2 import ltx23_pipeline_identifier

    pipe = SimpleNamespace(
        transformer = _part(gated_attn = gated or None), scheduler = _euler(1.0, dynamic)
    )
    repo = f"/models/{name}"
    state = SimpleNamespace(
        family = vf.detect_video_family("ltx-2"),
        pipe = None,
        variant_id = ltx23_pipeline_identifier(pipe, None, repo),
        gguf_filename = None,
        display_repo_id = None,
        repo_id = repo,
        base_repo = repo,
    )
    assert video._generation_defaults(state) == want
