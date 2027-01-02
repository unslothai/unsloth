# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image GGUFs declare HunyuanVideo's ``hyvid``; their name, not the arch, decides the page."""

from __future__ import annotations

import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest

from core.inference.llama_cpp import LlamaCppBackend
from hub.services.models import catalog_classification as classification
from routes import models as models_route

_REPO = "unsloth/MiniMax-H3-Image-GGUF"
_GGUF = "minimax_h3_image_pruned-UD-Q4_K_XL.gguf"
_UNSUPPORTED = models_route._UNSUPPORTED_DIFFUSION_TASK


def _arch_gguf(path: Path, architecture: str) -> Path:
    def string(value: str) -> bytes:
        data = value.encode()
        return struct.pack("<Q", len(data)) + data

    path.parent.mkdir(parents = True, exist_ok = True)
    metadata = string("general.architecture") + struct.pack("<I", 8) + string(architecture)
    path.write_bytes(struct.pack("<IIQQ", 0x46554747, 3, 0, 1) + metadata)
    return path


@pytest.fixture
def buildable(monkeypatch):
    asked: list[tuple[str, str]] = []
    state = {"answer": True}

    def fake(family, *, model_kind):
        asked.append((family.name, model_kind))
        return state["answer"]

    monkeypatch.setattr(classification, "_family_buildable_for_listing", fake)
    return SimpleNamespace(asked = asked, state = state)


@pytest.mark.parametrize(
    "hints",
    [(_REPO, _GGUF), (None, _GGUF), (_REPO, "model.gguf"), ("MiniMax-H3-Image-GGUF",)],
    ids = ["repo-and-file", "file-only", "repo-only", "display-name"],
)
def test_a_hyvid_h3_image_gguf_lists_as_an_image_model(buildable, hints):
    assert models_route._arch_to_task("hyvid", hints) == "text-to-image"
    assert buildable.asked == [("minimax-h3-image", "gguf")]


def test_it_stays_unsupported_where_no_engine_can_build_the_family(buildable):
    buildable.state["answer"] = False
    assert models_route._arch_to_task("hyvid", (_REPO, _GGUF)) == _UNSUPPORTED


@pytest.mark.parametrize(
    "arch, hints",
    [
        ("hyvid", ("city96/HunyuanVideo-gguf", "hunyuan-video-t2v-720p-Q4_K_M.gguf")),
        ("hyvid", (None, "mystery-Q4_K_M.gguf")),
        ("sdxl", ("someone/sdxl-gguf", "sdxl-base-Q8_0.gguf")),
        ("hidream", ("unsloth/HiDream-I1-Full-GGUF", "hidream-i1-full-Q4_K_M.gguf")),
    ],
)
def test_other_unrunnable_archs_keep_their_label(buildable, arch, hints):
    assert models_route._arch_to_task(arch, hints) == _UNSUPPORTED
    assert buildable.asked == []


def test_the_h3_video_bundle_is_still_video(buildable):
    assert (
        models_route._arch_to_task(
            "hyvid", ("unsloth/MiniMax-H3-GGUF", "minimax_h3_fl2va-Q4_K_M.gguf")
        )
        == models_route._VIDEO_GEN_TASK
    )


def test_a_cached_repo_folder_of_hyvid_files_is_an_image_repo(tmp_path, buildable):
    repo_dir = tmp_path / "models--unsloth--MiniMax-H3-Image-GGUF" / "snapshots" / "abc"
    for quant in ("Q2_K", "UD-Q4_K_XL"):
        _arch_gguf(repo_dir / f"minimax_h3_image_pruned-{quant}.gguf", "hyvid")
    repo_info = SimpleNamespace(repo_id = _REPO, repo_path = str(repo_dir))
    assert models_route._repo_gguf_task(repo_info) == "text-to-image"


def test_a_local_hyvid_file_is_an_image_model(tmp_path, buildable):
    path = _arch_gguf(tmp_path / "h3" / _GGUF, "hyvid")
    model = SimpleNamespace(
        model_format = "gguf",
        path = str(path),
        model_id = None,
        display_name = _GGUF,
        id = str(path),
        source = "local",
    )
    assert models_route._local_model_task(model) == "text-to-image"


def _chat_refusal(tmp_path: Path, name: str, identifier: Optional[str]) -> str:
    gguf = _arch_gguf(tmp_path / name, "hyvid")
    backend = LlamaCppBackend()
    backend._model_identifier = identifier
    backend._read_gguf_metadata(str(gguf))
    message = backend._non_chat_gguf_refusal(str(gguf))
    assert message is not None
    return message


@pytest.mark.parametrize("identifier", [_REPO, None], ids = ["repo", "file-only"])
def test_a_chat_load_points_at_the_images_page(tmp_path, buildable, identifier):
    message = _chat_refusal(tmp_path, _GGUF, identifier)
    assert "Open it from the Images page" in message
    assert "cannot run this architecture at all" not in message


def test_a_chat_load_says_no_engine_builds_it_when_none_can(tmp_path, buildable):
    buildable.state["answer"] = False
    message = _chat_refusal(tmp_path, _GGUF, _REPO)
    assert "No image engine installed here can build this model family" in message


def test_a_hunyuan_video_chat_load_keeps_the_unrunnable_message(tmp_path, buildable):
    message = _chat_refusal(tmp_path, "hunyuan-video-Q4_K_M.gguf", "city96/HunyuanVideo-gguf")
    assert "cannot run this architecture at all" in message


@pytest.mark.parametrize(
    "answer, expected, identifier",
    [(True, "Use Unsloth's Images page", None), (False, "does not list it either", _REPO)],
)
def test_a_llama_server_start_failure_follows_the_family(buildable, answer, expected, identifier):
    buildable.state["answer"] = answer
    out = "error loading model: unknown model architecture: 'hyvid'"
    message = LlamaCppBackend._classify_llama_start_failure(out, f"/models/{_GGUF}", identifier)
    assert expected in message
    assert "cannot run this architecture at all" not in message


_IMAGE_TENSORS = {
    "blocks.0.attn.qkv_proj.weight": (5376, 21504),
    "token_refiner.blocks.0.attn.qkv_proj.weight": (5120, 15360),
    "video_patch_proj.weight": (96, 5376),
    "condition_proj.weight": (5376, 5120),
}
_VIDEO_TENSORS = {**_IMAGE_TENSORS, "audio_patch_proj.weight": (32, 5376)}
_RESHAPED = {"condition_proj.weight": ((256, 107520), (5376, 5120))}


def _listed(folder: Path) -> set:
    from hub.services.models import local_inventory

    out = set()
    for row in local_inventory._scan_custom_folder(folder):
        task, _audio = classification._local_model_classification(row)
        out.add((task, *classification.local_media_facts(row, task)))
    return out


@pytest.fixture
def hub(monkeypatch):
    from core.inference import diffusion_compat, diffusion_hub_evidence

    files, reads = {}, []

    def read(
        repo_id,
        filename,
        _token,
        *,
        max_bytes = None,
        **_k,
    ):
        reads.append(repo_id)
        return files[filename].open("rb").read(max_bytes)

    monkeypatch.setattr(diffusion_compat, "_read_gguf_header", read)
    monkeypatch.setattr(diffusion_hub_evidence, "_GGUF_HEADERS", {})
    monkeypatch.setattr(diffusion_hub_evidence, "_HEADER_VERDICTS", {})
    return SimpleNamespace(files = files, reads = reads)


def _images_page(repo: str, name: str):
    """The header read and the check that the download plan and the load share."""
    from core.inference.diffusion import DiffusionBackend
    from core.inference.diffusion_hub_evidence import prefetch_for_pick

    prefetch_for_pick(repo, name, None, None)
    return (
        DiffusionBackend().validate_load_request(repo, gguf_filename = name, model_kind = "gguf").name
    )


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
@pytest.mark.parametrize("arch", ["wan", "minimax_h3", "hyvid", "pig", None])
@pytest.mark.parametrize("name", ["MiniMax-H3-Image-AD-Q4_K.gguf", "My-Painter-Q4_K.gguf"])
def test_the_header_names_the_image_model(tmp_path, buildable, hub, name, arch, prefix):
    from core.inference.video import VideoBackend

    from .test_h3_gguf_file_names import _h3_gguf

    tensors = {prefix + k: v for k, v in _IMAGE_TENSORS.items()}
    hub.files[name] = path = _h3_gguf(tmp_path / name, arch, tensors)
    assert _listed(tmp_path) == {("text-to-image", "minimax-h3-image", None)}
    assert _images_page(str(tmp_path), name) == "minimax-h3-image"
    assert _images_page("someone/pictures", name) == "minimax-h3-image"
    assert hub.reads == ["someone/pictures"]
    with pytest.raises(ValueError, match = "load it from the Image page"):
        VideoBackend().validate_load_request(str(tmp_path), gguf_filename = name, model_kind = "gguf")
    if arch in ("wan", "minimax_h3", "hyvid"):
        assert "Images page" in LlamaCppBackend._classify_llama_start_failure(
            f"error loading model: unknown model architecture: '{arch}'", str(path), None
        )
        backend = LlamaCppBackend()
        backend._read_gguf_metadata(str(path))
        assert "Open it from the Images page" in backend._non_chat_gguf_refusal(str(path))


@pytest.mark.parametrize("name", ["MiniMax-H3-Image-Pruned-Q4_K_M.gguf", "My-Painter-Q4_K.gguf"])
def test_tensors_in_another_shape_are_refused_before_the_download(
    tmp_path, buildable, hub, monkeypatch, name
):
    from core.inference import gguf_header_facts
    from core.inference.diffusion import DiffusionBackend

    from .test_h3_gguf_file_names import _h3_gguf

    monkeypatch.setattr(gguf_header_facts, "ENGINES_WITHOUT_TRUE_SHAPES", ("-u12fa72a",))
    monkeypatch.setenv("UNSLOTH_SD_CPP_TAG", "master-982-0518b34-u12fa72a")
    hub.files[name] = path = _h3_gguf(tmp_path / name, "wan", _IMAGE_TENSORS, _RESHAPED)
    places = (str(tmp_path), "someone/MiniMax-H3-Image-GGUF", "someone/pictures")
    for repo in places:
        with pytest.raises(ValueError, match = "stores 1 of its tensors in another shape") as told:
            _images_page(repo, name)
        assert "MiniMaxAI/MiniMax-H3-Image" in str(told.value)
    with pytest.raises(ValueError, match = name):
        DiffusionBackend().validate_load_request(str(path), gguf_filename = None, model_kind = "gguf")
    ((task, family, problem),) = _listed(tmp_path)
    assert (task, family) == ("text-to-image", "minimax-h3-image")
    assert "in another shape" in problem

    monkeypatch.setattr(gguf_header_facts, "ENGINES_WITHOUT_TRUE_SHAPES", ())
    assert [_images_page(repo, name) for repo in places] == ["minimax-h3-image"] * len(places)
    assert _listed(tmp_path) == {("text-to-image", "minimax-h3-image", None)}

    monkeypatch.setattr(gguf_header_facts, "ENGINES_WITHOUT_TRUE_SHAPES", ("-u12fa72a",))
    monkeypatch.setenv("UNSLOTH_SD_CPP_TAG", "master-982-0518b34-u0000000")
    assert [_images_page(repo, name) for repo in places] == ["minimax-h3-image"] * len(places)
    assert _listed(tmp_path) == {("text-to-image", "minimax-h3-image", None)}


def test_our_own_repository_is_not_asked(hub):
    assert _images_page(_REPO, _GGUF) == "minimax-h3-image"
    assert hub.reads == []


@pytest.mark.parametrize("name", ["P-H3-Image-AD-Q4_K.gguf", "p-image-oss-Q4_K.gguf"])
def test_p_h3_image_is_another_model(tmp_path, buildable, hub, name):
    """It has the layers of the H3 video model, so only its name tells it."""
    from core.inference.diffusion_hub_evidence import prefetch_video_pick
    from core.inference.video import VideoBackend

    from .test_h3_gguf_file_names import _h3_gguf

    folder = tmp_path / "files"
    folder.mkdir()
    hub.files[name] = _h3_gguf(folder / name, "wan", _VIDEO_TENSORS)
    for repo in (str(folder), "someone/P-H3-Image-GGUF"):
        with pytest.raises(ValueError, match = "does not support yet"):
            _images_page(repo, name)
        prefetch_video_pick(repo, name, None, None)
        with pytest.raises(ValueError, match = "does not support yet"):
            VideoBackend().validate_load_request(repo, gguf_filename = name, model_kind = "gguf")
    assert hub.reads == []
    ((task, family, problem),) = _listed(folder)
    assert task == _UNSUPPORTED and family is None and "P-H3-Image" in problem


def test_renamed_file_in_p_h3_image_folder_and_chat_refusals(tmp_path, buildable, hub, monkeypatch):
    from core.inference import diffusion_families as df
    from core.inference.video import VideoBackend

    from .test_h3_gguf_file_names import _h3_gguf

    folder = tmp_path / "P-H3-Image-GGUF"
    folder.mkdir()
    name = "model-Q4_K.gguf"
    hub.files[name] = path = _h3_gguf(folder / name, "minimax_h3", _VIDEO_TENSORS)
    assert df.detect_family_for_pick("someone/P-H3-Image-GGUF", name) is None
    assert df.detect_family(str(path)) is None
    ((task, family, problem),) = _listed(folder)
    assert task == _UNSUPPORTED and family is None and "P-H3-Image" in problem
    assert (
        models_route._arch_to_task("minimax_h3", ("someone/P-H3-Image-GGUF", name)) == _UNSUPPORTED
    )

    backend = LlamaCppBackend()
    backend._model_identifier = "someone/P-H3-Image-GGUF"
    backend._read_gguf_metadata(str(path))
    assert "Video page does not list it either" in backend._non_chat_gguf_refusal(str(path))

    monkeypatch.setattr(df, "P_H3_IMAGE_NAMES", ())
    assert df.excluded_model_reason("someone/P-H3-Image-GGUF") is None
    assert (
        VideoBackend()
        .validate_load_request(str(folder), gguf_filename = name, model_kind = "gguf")
        .name
        == "minimax-h3"
    )


def test_h3_video_file_under_h3_image_name_is_never_image(tmp_path, buildable):
    from .test_h3_gguf_file_names import _h3_gguf

    folder = tmp_path / "MiniMax-H3-Image-GGUF"
    folder.mkdir()
    path = _h3_gguf(folder / "MiniMax-H3-Image-video.gguf", "wan", _VIDEO_TENSORS)
    assert (
        classification._gguf_file_task(path, ("someone/MiniMax-H3-Image-GGUF", path.name))
        != "text-to-image"
    )
    backend = LlamaCppBackend()
    backend._model_identifier = "someone/MiniMax-H3-Image-GGUF"
    backend._read_gguf_metadata(str(path))
    assert "Images page" not in backend._non_chat_gguf_refusal(str(path))
