# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What the On Device list says about a person's own picture and video files, and what a load says about a damaged one."""

import asyncio
import json
import struct
from pathlib import Path

import pytest

from core.inference import damaged_files as damaged
from core.inference import diffusion_content as dc
from core.inference.diffusion_comfy_components import ComponentFileError, validate_component_specs
from hub.services.models import local_inventory as inventory
from hub.utils import comfy_models

from ._whole_model_files import write_whole

_HEADERS = json.loads(
    (Path(__file__).parent / "fixtures" / "comfy_checkpoint_headers.json").read_text(
        encoding = "utf-8"
    )
)
_KREA2 = "Comfy-Org/Krea-2/diffusion_models/krea2_turbo_bf16.safetensors"
_WAN = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged/split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors"
_WAN_I2V = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged/split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp16.safetensors"
_FAMILIES = {
    "a": ("Comfy-Org/flux1-dev/flux1-dev.safetensors", "text-to-image", "flux.1"),
    "b": (
        "Comfy-Org/flux2-dev/split_files/diffusion_models/flux2_dev_fp8mixed.safetensors",
        "text-to-image",
        "flux.2-dev",
    ),
    "c": (
        "Comfy-Org/Qwen-Image_ComfyUI/split_files/diffusion_models/qwen_image_bf16.safetensors",
        "text-to-image",
        "qwen-image",
    ),
    "d": (
        "Comfy-Org/z_image_turbo/split_files/diffusion_models/z_image_turbo_bf16.safetensors",
        "text-to-image",
        "z-image",
    ),
    "e": (_KREA2, "text-to-image", "krea-2"),
    "f": (_WAN, "text-to-video", "wan2.2-ti2v-5b"),
    "g": ("Lightricks/LTX-2.3/ltx-2.3-22b-dev.safetensors", "text-to-video", "ltx-2"),
}


def _shapes(key: str) -> dict:
    row = _HEADERS[key]
    return row.get("shapes") or row


def _safetensors(path: Path, shapes: dict) -> Path:
    """Whole for the reader: every tensor is there, as one byte each."""
    header = {
        name: {"dtype": "BF16", "shape": shape, "data_offsets": [i, i + 1]}
        for i, (name, shape) in enumerate(shapes.items())
    }
    raw = json.dumps(header).encode()
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * len(shapes))
    return path


def _cut(path: Path, keep: float = 0.5) -> Path:
    raw = path.read_bytes()
    path.write_bytes(raw[: int(len(raw) * keep)])
    return path


@pytest.fixture
def listed(tmp_path, monkeypatch):
    files = tmp_path / "files"
    files.mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()
    sources = inventory._LocalInventorySources(empty, empty, empty, (), (), (), (), ())

    async def folders():
        return [{"path": str(files)}]

    monkeypatch.setattr(inventory, "_load_custom_folders", folders)

    def rows() -> dict:
        response = asyncio.run(inventory.list_local_models_response(str(empty), sources = sources))
        return {Path(row.path).name: row for row in response.models}

    return files, rows


def test_each_own_file_states_its_kind_its_family_and_its_size(listed):
    files, rows = listed
    for name, (key, _task, _family) in _FAMILIES.items():
        _safetensors(files / f"my-{name}.safetensors", _shapes(key))
    write_whole(files / "my-h-Q8_0.gguf", {"x.weight": [4, 32]}, "krea2")
    found = rows()
    for name, (_key, task, family) in _FAMILIES.items():
        row = found[f"my-{name}.safetensors"]
        assert (row.task, row.media_family, row.problem) == (task, family, None)
        assert row.size_bytes == (files / f"my-{name}.safetensors").stat().st_size
    row = found["my-h-Q8_0.gguf"]
    assert (row.task, row.media_family, row.problem) == ("text-to-image", "krea-2", None)


@pytest.mark.parametrize(
    "extra, family",
    [
        (["ref_time_in.in_layer.weight"], "flux.3-klein"),
        (["target_timestep_embedder.linear_1.weight"], "flux.3-klein"),
        ([], "flux.3-klein-base"),
    ],
)
def test_a_renamed_flux3_file_is_known_by_its_tensors(listed, extra, family):
    files, rows = listed
    keys = [
        "content_mode_blocks.image.0.attn_out.weight",
        "early_stream_modulations.image.linear.weight",
        "txt_mode_blocks.0.attn_out.weight",
        "single_stream_modulations.0.linear.weight",
        "emb_in.image.weight",
        "time_in.in_layer.weight",
        *extra,
    ]
    shapes = {key: [4, 32] for key in keys}
    _safetensors(files / "my-mix.safetensors", shapes)
    # Its architecture is only "flux", which was read as FLUX.1.
    write_whole(files / "my-mix-Q8_0.gguf", shapes, "flux")
    found = rows()
    for name in ("my-mix.safetensors", "my-mix-Q8_0.gguf"):
        assert (found[name].task, found[name].media_family) == ("text-to-image", family)


def test_a_damaged_own_file_says_so_in_the_list(listed):
    files, rows = listed
    _safetensors(files / "cut-in-data.safetensors", _shapes(_KREA2))
    raw = (files / "cut-in-data.safetensors").read_bytes()
    (files / "cut-in-data.safetensors").write_bytes(raw[:-10])
    _cut(write_whole(files / "cut-Q8_0.gguf", {"x.weight": [4, 32]}, "krea2"), 0.9)
    (files / "krea2-page.safetensors").write_bytes(b"<!DOCTYPE html>" * 40)
    found = rows()
    for name in ("cut-in-data.safetensors", "cut-Q8_0.gguf", "krea2-page.safetensors"):
        row = found[name]
        assert row.task == "text-to-image" and row.media_family == "krea-2"
        assert f"'{name}'" in row.problem and "Download or copy the file again" in row.problem
        assert str(files) not in row.problem


def test_a_model_of_no_known_family_is_listed_with_the_reason(listed):
    files, rows = listed
    _safetensors(files / "strange.safetensors", _shapes(_WAN_I2V))
    # A family in the name does not make it loadable.
    _safetensors(files / "flux1-dev-mix.safetensors", _shapes(_WAN_I2V))
    write_whole(files / "strange-Q8_0.gguf", {"x.weight": [4, 32]}, "sd3")
    found = rows()
    for name in ("strange.safetensors", "flux1-dev-mix.safetensors", "strange-Q8_0.gguf"):
        row = found[name]
        assert row.task == "image-diffusion-unsupported"
        assert "cannot run" in row.problem
    # What the loaders offer stays as it was.
    assert comfy_models.loose_diffusion_checkpoints(files) == []


def test_a_pipeline_folder_of_no_known_family_says_where_to_name_it(listed):
    files, rows = listed
    folder = files / "my-pipeline"
    (folder / "transformer").mkdir(parents = True)
    (folder / "model_index.json").write_text(
        json.dumps({"_class_name": "MyPipeline", "transformer": ["diffusers", "MyTransformer"]})
    )
    _safetensors(folder / "transformer" / "diffusion_pytorch_model.safetensors", {"a": [1]})
    row = rows()["my-pipeline"]
    assert row.task is None and row.media_family is None
    assert "are missing" in row.problem
    (folder / "transformer" / "config.json").write_text("{}")
    assert "under Family" in rows()["my-pipeline"].problem


def test_loras_encoders_and_chat_models_get_no_media_row(listed):
    files, rows = listed
    lora = next(key for key in sorted(_HEADERS) if "/loras/" in key)
    _safetensors(files / "my-style.safetensors", _shapes(lora))
    encoder = next(key for key in sorted(_HEADERS) if "/text_encoders/" in key)
    _safetensors(files / "my-encoder.safetensors", _shapes(encoder))
    write_whole(files / "chat-Q8_0.gguf", {"token_embd.weight": [4, 32]}, "llama")
    found = rows()
    assert set(found) == {"chat-Q8_0.gguf"}
    row = found["chat-Q8_0.gguf"]
    assert (row.task, row.media_family, row.problem) == ("text-generation", None, None)


@pytest.mark.parametrize("alignment", [32, 64])
def test_a_whole_gguf_is_never_called_damaged(tmp_path, alignment):
    shapes = {"a": [3, 5], "b": [7], "c": [2, 2, 9]}
    whole = write_whole(tmp_path / "whole.gguf", shapes, "krea2", alignment)
    assert damaged.damaged_file_reason(str(whole)) is None
    # Padding after the last tensor is optional.
    raw = whole.read_bytes()
    padding = -(2 * 2 * 9 * 4) % alignment
    whole.write_bytes(raw[: len(raw) - padding])
    assert damaged.damaged_file_reason(str(whole)) is None
    whole.write_bytes(raw[: len(raw) - padding - 1])
    assert "not complete" in damaged.damaged_file_reason(str(whole))


def test_the_size_check_agrees_with_the_safetensors_reader(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors import safe_open
    from safetensors.torch import save_file

    path = tmp_path / "own.safetensors"
    save_file({"a": torch.zeros(3, 5), "b": torch.zeros(7, dtype = torch.float16)}, str(path))
    raw = path.read_bytes()
    cases = [raw, raw[:-1], raw + b"\0", raw[:20], raw[:4], b"", b"<!DOCTYPE html>" * 9]
    for i, data in enumerate(cases):
        file = tmp_path / f"case-{i}.safetensors"
        file.write_bytes(data)
        try:
            with safe_open(str(file), framework = "pt") as handle:
                handle.keys()
            opens = True
        except Exception:  # noqa: BLE001 - any refusal
            opens = False
        assert (damaged.damaged_file_reason(str(file)) is None) is opens, i


def test_a_damaged_pick_is_refused_before_the_load_in_plain_words(tmp_path):
    _cut(_safetensors(tmp_path / "cut.safetensors", _shapes(_KREA2)), 0.99999)
    with pytest.raises(ValueError, match = r"'cut\.safetensors' is not complete") as caught:
        dc.assert_local_pick_is_dit(str(tmp_path), "cut.safetensors", "image")
    assert "deserializing" not in str(caught.value)
    with pytest.raises(ComponentFileError, match = r"'cut\.safetensors' is not complete"):
        validate_component_specs([str(tmp_path / "cut.safetensors")], None, model_path = None)


def test_a_failed_load_names_the_damaged_file(tmp_path):
    raw = RuntimeError(
        "Error while deserializing header: incomplete metadata, file not fully covered"
    )
    folder = tmp_path / "pipeline"
    _safetensors(folder / "vae" / "good.safetensors", {"a": [1]})
    _cut(_safetensors(folder / "transformer" / "bad.safetensors", {"a": [1], "b": [2]}), 0.99)
    assert "'bad.safetensors'" in damaged.damaged_load_message(raw, None, str(folder))
    # A file of the Hub cache is not named, but the message is still plain.
    assert "download it again" in damaged.damaged_load_message(raw, "org/model")
    assert damaged.damaged_load_message(RuntimeError("out of memory"), str(folder)) is None
    # The picked file itself is named whatever its reader said.
    (tmp_path / "empty.gguf").write_bytes(b"")
    said = damaged.damaged_load_message(RuntimeError("bad magic"), str(tmp_path / "empty.gguf"))
    assert "'empty.gguf' cannot be read" in said


def test_a_damaged_lora_is_named_in_plain_words(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from core.inference import diffusion_lora_files as lora_files
    from core.inference.diffusion_lora import LoraSelectionError

    def raw(*_args):
        raise RuntimeError("Error while deserializing header: incomplete metadata")

    monkeypatch.setattr(lora_files, "_load_adapter", raw)
    path = _cut(_safetensors(tmp_path / "my-style.safetensors", {"a": [1], "b": [2]}), 0.99)
    with pytest.raises(LoraSelectionError, match = r"'my-style\.safetensors' is not complete"):
        lora_files.load_adapter(object(), str(path), "my-style", "krea-2")


def test_a_download_that_still_runs_is_not_called_damaged(tmp_path, monkeypatch):
    # Studio writes blobs/<hash>.incomplete, and gives a file its name when it is whole.
    cache, empty = tmp_path / "hub", tmp_path / "empty"
    empty.mkdir()
    repo = cache / "models--me--Z-Image-Turbo"
    snapshot = repo / "snapshots" / ("a" * 40)
    (snapshot / "transformer").mkdir(parents = True)
    (repo / "blobs").mkdir()
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("a" * 40)
    (snapshot / "model_index.json").write_text(json.dumps({"_class_name": "ZImagePipeline"}))
    (snapshot / "transformer" / "config.json").write_text("{}")
    (repo / "blobs" / ("f" * 64 + ".incomplete")).write_bytes(b"\1" * 5000)

    async def no_folders():
        return []

    monkeypatch.setattr(inventory, "_load_custom_folders", no_folders)
    sources = inventory._LocalInventorySources(cache, empty, empty, (), (), (), (), ())
    response = asyncio.run(inventory.list_local_models_response(str(empty), sources = sources))
    (row,) = response.models
    assert (row.source, row.partial, row.problem) == ("hf_cache", True, None)
    dc.assert_local_pick_is_dit(str(snapshot), "not-here-yet.gguf", "image")


def test_files_of_a_few_bytes_are_refused_before_the_load(tmp_path):
    # What a failed download leaves behind; the loaded model would be unloaded for it.
    for i, data in enumerate((b"", b"Entry not found")):
        (tmp_path / f"m{i}.gguf").write_bytes(data)
        with pytest.raises(ValueError, match = rf"'m{i}\.gguf' cannot be read"):
            dc.assert_local_pick_is_dit(str(tmp_path), f"m{i}.gguf", "image")


def test_a_gguf_without_tensors_is_whole(tmp_path):
    # No room is needed up to where the data of a tensor would start.
    path = tmp_path / "words.gguf"
    path.write_bytes(struct.pack("<IIQQ", 0x46554747, 3, 0, 0))
    assert damaged.damaged_file_reason(str(path)) is None
