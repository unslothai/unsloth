# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import struct
from types import SimpleNamespace

import pytest

from core.inference import diffusion as d
from core.inference import diffusion_compat as compat
from core.inference.diffusion_families import detect_family, detect_family_for_pick
from core.inference.diffusion_file_recipe import apply_file_recipe

FOUR = "black-forest-labs/FLUX.2-klein-4B"
NINE = "black-forest-labs/FLUX.2-klein-9B"
NINE_BASE = "black-forest-labs/FLUX.2-klein-base-9B"
KLEIN = detect_family("", "flux.2-klein")


def _file(
    folder,
    name,
    width,
    prefix = "model.diffusion_model.",
    packed = 1,
):
    shapes = {
        f"{prefix}{key}": {"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]}
        for key, shape in (
            ("double_stream_modulation_img.lin.weight", [6 * width, width // packed]),
            ("single_stream_modulation.lin.weight", [3 * width, width]),
            ("img_in.weight", [width, 128]),
        )
    }
    raw = json.dumps(shapes).encode()
    folder.mkdir(parents = True, exist_ok = True)
    (folder / name).write_bytes(struct.pack("<Q", len(raw)) + raw)
    return str(folder), name


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    monkeypatch.setattr(compat, "_INNER_DIM_CACHE", {})
    monkeypatch.setattr(d, "_remember_companion_base", lambda *a: None)


@pytest.mark.parametrize(
    ("name", "width", "base"),
    [
        ("someMix_klein4_fp8.safetensors", 4096, NINE),
        ("someMix_Flux2Klein_v4_Base_fp8.safetensors", 4096, NINE_BASE),
        ("someMixF2K4b.safetensors", 3072, FOUR),
        ("flux-2-klein-9b.safetensors", 4096, NINE),
        ("flux-2-klein-base-9b.safetensors", 4096, NINE_BASE),
    ],
)
def test_a_file_gets_the_base_of_its_width(tmp_path, name, width, base):
    folder, name = _file(tmp_path / "diffusion_models", name, width)
    fam = detect_family_for_pick(folder, name)
    assert fam.name == "flux.2-klein"
    resolved = d._resolve_base_repo(folder, None, fam, None, name)
    assert resolved == base
    compat.assert_flux2_pick_compatible(fam, folder, name, resolved)


@pytest.mark.parametrize("width", [3072, 4096])
@pytest.mark.parametrize(
    ("name", "steps", "guidance"),
    [
        ("someMix_Flux2Klein_v4_Base_fp8.safetensors", 20, 5.0),
        ("flux.2-klein-mix-base.safetensors", 20, 5.0),
        ("klein-base-merge.safetensors", 20, 5.0),
        ("mix-base-turbo-8steps.safetensors", 8, 1.0),
        ("someMix_Flux2Klein_v4_fp8.safetensors", 4, 1.0),
        ("myDatabase_klein4.safetensors", 4, 1.0),
    ],
)
def test_a_file_made_from_the_undistilled_model_gets_its_steps_and_guidance(
    tmp_path, name, width, steps, guidance
):
    folder, name = _file(tmp_path / "base", name, width)
    base = d._resolve_base_repo(folder, None, KLEIN, None, name)
    found = d._generation_defaults_for(folder, name, base, family = KLEIN)
    assert found == {"steps": steps, "guidance": guidance}
    pipe = SimpleNamespace(config = {"is_distilled": "klein-base" not in base})
    pipe.register_to_config = pipe.config.update
    apply_file_recipe(pipe, KLEIN, base, name, None, folder)
    assert pipe.config["is_distilled"] is (steps == 4)


@pytest.mark.parametrize(
    ("folder", "name"),
    [
        ("someone/FLUX.2-klein-base-4B-GGUF", "flux-2-klein-4b-Q4_K.gguf"),
        ("/models/x", "klein-base/flux2-klein-4b.safetensors"),
    ],
)
def test_a_folder_called_base_does_not_change_a_distilled_file(folder, name):
    found = d._generation_defaults_for(folder, name, FOUR, family = KLEIN)
    assert found == {"steps": 4, "guidance": 1.0}


def test_a_packed_4_bit_layer_with_half_the_columns_still_names_the_size(tmp_path):
    folder, name = _file(tmp_path / "diffusion_models", "mix-9b-nvfp4.safetensors", 4096, packed = 2)
    assert compat.flux2_inner_dim_for_pick(folder, name) == 4096
    assert d._resolve_base_repo(folder, None, KLEIN, None, name) == NINE
    compat.assert_flux2_pick_compatible(KLEIN, folder, name, NINE)


def test_a_base_the_user_names_is_kept_and_a_wrong_one_is_refused_in_plain_words(tmp_path):
    folder, name = _file(tmp_path / "diffusion_models", "merge.safetensors", 4096)
    assert d._resolve_base_repo(folder, FOUR, KLEIN, None, name) == FOUR
    with pytest.raises(ValueError, match = "is a FLUX.2-klein-9B"):
        compat.assert_flux2_pick_compatible(KLEIN, folder, name, FOUR)


def test_a_hub_file_is_asked_once_and_an_unreadable_one_keeps_the_base(monkeypatch):
    asked = []

    class _Hub:
        def parse_safetensors_file_metadata(
            self,
            repo_id,
            filename,
            token = None,
        ):
            asked.append(filename)
            if "gone" in filename:
                raise OSError("offline")
            key = "double_stream_modulation_img.lin.weight"
            return SimpleNamespace(tensors = {key: SimpleNamespace(shape = [24576, 4096])})

    monkeypatch.setattr("huggingface_hub.HfApi", _Hub)
    monkeypatch.setattr(compat, "_local_gguf_path", lambda *a: None)
    monkeypatch.setattr(d, "_hf_base_model", lambda *a: "someone/an-untrusted-merge")
    for _ in range(3):
        assert d._resolve_base_repo("me/klein-mix", None, KLEIN, None, "mix.safetensors") == NINE
    assert asked == ["mix.safetensors"]
    assert d._resolve_base_repo("me/klein-mix", None, KLEIN, None, "gone.safetensors") == FOUR


def _cached(monkeypatch, tmp_path, width, live_width):
    folder, name = _file(
        tmp_path / "models--me--klein-9b-mix" / "snapshots" / "old", "m.safetensors", width
    )
    key = "double_stream_modulation_img.lin.weight"

    class _Hub:
        def parse_safetensors_file_metadata(self, *a, **k):
            return SimpleNamespace(
                tensors = {key: SimpleNamespace(shape = [6 * live_width, live_width])}
            )

    monkeypatch.setattr("huggingface_hub.HfApi", _Hub)
    monkeypatch.setattr(compat, "_local_gguf_path", lambda *a: f"{folder}/{name}")
    monkeypatch.setattr(compat, "_hub_revision", lambda *a: "new")
    return "me/klein-9b-mix", name


def test_an_old_cached_revision_does_not_overrule_the_file_the_hub_has_now(monkeypatch, tmp_path):
    repo, name = _cached(monkeypatch, tmp_path, 3072, 4096)
    assert compat.klein_base_for_pick(KLEIN, NINE, repo, name) == NINE
    monkeypatch.setattr(compat, "_hub_revision", lambda *a: "old")
    assert compat.klein_base_for_pick(KLEIN, NINE, repo, name) == FOUR


def test_a_cache_only_choice_reads_the_file_on_disk_and_never_asks_the_hub(monkeypatch, tmp_path):
    from core.inference import mlx_diffusion_backend as mlx

    repo, name = _cached(monkeypatch, tmp_path, 4096, 3072)
    monkeypatch.setattr(compat, "_hub_revision", lambda *a: pytest.fail("asked the Hub"))
    monkeypatch.setattr("hub.utils.companion_assets.read_companion_links", dict)
    assert compat.klein_base_for_pick(KLEIN, "", repo, name, allow_network = False) == NINE
    monkeypatch.setattr(mlx, "_named_mlx_base", lambda *a: None)
    base = mlx.resolve_variant_base(
        "me/mix", KLEIN, None, name, fallback = FOUR, local_files_only = True
    )
    assert base == NINE


def test_the_precision_check_judges_the_encoder_of_the_files_size(monkeypatch, tmp_path):
    folder, name = _file(tmp_path / "diffusion_models", "someMix.safetensors", 4096)
    seen = {}
    backend = d.DiffusionBackend.__new__(d.DiffusionBackend)
    monkeypatch.setattr(backend, "_target_for_ordinal", lambda *a: None, raising = False)
    monkeypatch.setattr(
        backend, "_assert_precision_for_target", lambda *a, **k: seen.update(k), raising = False
    )
    backend.assert_precision_available(
        KLEIN,
        model_kind = "single_file",
        text_encoder_quant = "int8",
        repo_id = folder,
        gguf_filename = name,
    )
    assert seen["base_repo"] == NINE
