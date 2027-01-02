# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import struct
import types
from pathlib import Path

import pytest

from ._sparse_file import extend_sparse

from core.inference import video as vid

from core.inference.media_model_index import MediaModelPick, expected_partition
from core.inference.video import VideoBackend
from core.inference.video_gguf_default import h3_default_file
from core.inference.video_minimax_h3 import h3_transformer_task
from hub.services.models import catalog_classification, local_inventory
from hub.utils.gguf import gguf_variant_key, is_h3_denoiser_variant_key
from utils.models.model_config import _gguf_variant_key

NAMES = {
    "minimax_h3_fl2va_pruned-Q4_K.gguf": "fl2va",
    "minimax_h3_ref2va-Q8_0.gguf": "ref2va",
    "MiniMax-H3-FL2VA-Pruned-Q4_K_M.gguf": "fl2va",
    "MiniMax-H3-REF2VA-Q4_K_M.gguf": "ref2va",
    "minimax-h3-ref2va-Q8_0.gguf": "ref2va",
    "Name-MiniMax-H3-FL2VA-Pruned-Q4_K_M-11.71GiB.gguf": "fl2va",
    "h3_ref2va_pruned_q4_0.gguf": "ref2va",
}
OTHERS = (
    "MiniMax-H3-Prompt-Rewriter-Qwen3.8-27B-FL2VA-Q4_K_M.gguf",
    "qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
    "MiniMax-H3-Image-Pruned-Q4_K_M.gguf",
    "minimax_h3_fl2vae-Q8_0.gguf",
)


def _string(value: str) -> bytes:
    return struct.pack("<Q", len(value.encode())) + value.encode()


_H3_TENSORS = {
    "blocks.0.attn.qkv_proj.weight": (5376, 21504),
    "blocks.0.adaln_proj.linear.weight": (8, 96768),
    "token_refiner.blocks.0.attn.qkv_proj.weight": (5120, 15360),
    "video_patch_proj.weight": (96, 5376),
    "audio_patch_proj.weight": (32, 5376),
    "adaln_t_table": (8, 1025),
}
_RESHAPED = {"condition_proj.weight": ((256, 56448), (5376, 2688)), "time.bias": ((96,), (96,))}


def _h3_gguf(
    path: Path,
    arch: str | None,
    tensors: dict = _H3_TENSORS,
    reshaped: dict = {},
) -> Path:
    tensors = {**tensors, **{name: stored for name, (stored, _true) in reshaped.items()}}
    values = (
        [_string("general.architecture") + struct.pack("<I", 8) + _string(arch)] if arch else []
    )
    values += [
        _string(f"comfy.gguf.orig_shape.{name}") + struct.pack(f"<IIQ{len(t)}i", 9, 5, len(t), *t)
        for name, (_stored, t) in reshaped.items()
    ]
    head = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(values)) + b"".join(values)
    offset = 0
    for name, shape in tensors.items():
        head += _string(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, 0, offset)
        offset += 4 * shape[0] * (shape[1] if len(shape) > 1 else 1)
    with path.open("wb") as handle:
        handle.write(head)
        extend_sparse(handle, (len(head) + 31) // 32 * 32 + offset)
    return path


@pytest.mark.parametrize("name, task", NAMES.items())
@pytest.mark.parametrize("arch", ["minimax_h3", "wan"])
def test_the_folder_lists_it_and_the_video_page_takes_it(tmp_path, name, task, arch):
    _h3_gguf(tmp_path / name, arch)
    family = VideoBackend().validate_load_request(
        str(tmp_path), gguf_filename = name, model_kind = "gguf"
    )
    assert family.name == "minimax-h3"
    assert h3_transformer_task(name) == task

    rows = local_inventory._scan_custom_folder(tmp_path)
    assert rows
    for row in rows:
        listed, _audio = catalog_classification._local_model_classification(row)
        assert listed == "text-to-video"
        assert catalog_classification.local_media_facts(row, listed) == ("minimax-h3", None)


@pytest.mark.parametrize("name, task", NAMES.items())
def test_every_place_reads_the_same_task(name, task):
    key = gguf_variant_key(name)
    assert is_h3_denoiser_variant_key(key)
    assert key == _gguf_variant_key(name)
    assert (
        expected_partition(MediaModelPick("owner/model", "owner/model", gguf_filename = name)) == task
    )
    assert h3_default_file([name], task) == name


@pytest.mark.parametrize("name", OTHERS)
def test_other_files_are_still_refused(tmp_path, name):
    _h3_gguf(tmp_path / name, "qwen3vl", {"blk.0.attn_q.weight": (64, 64)})
    with pytest.raises(ValueError):
        VideoBackend().validate_load_request(str(tmp_path), gguf_filename = name, model_kind = "gguf")


def test_a_missing_local_file_or_folder_is_named(tmp_path):
    name = "minimax_h3_fl2va-Q4_0.gguf"
    for folder, told in ((tmp_path, "is not a file under"), (tmp_path / "gone", "does not exist")):
        with pytest.raises(ValueError, match = told):
            VideoBackend().validate_load_request(str(folder), gguf_filename = name, model_kind = "gguf")


def test_the_chosen_mode_reaches_the_load_in_every_way(tmp_path, monkeypatch):
    import contextlib
    import threading

    from core.inference import sd_cpp_backend

    name = "Minimax-H3-Singularity-Q3_K_M.gguf"
    _h3_gguf(tmp_path / name, None)
    backend, modes = VideoBackend(), []
    monkeypatch.setattr(backend, "_run_load_h3_native", lambda **k: modes.append(k.get("h3_task")))
    backend.load_pipeline(str(tmp_path), gguf_filename = name, model_kind = "gguf", h3_task = "ref2va")
    assert modes == ["ref2va"]

    monkeypatch.setattr(vid, "h3_gguf_engine", lambda *a, **k: ("vulkan", "vulkan"))
    monkeypatch.setattr(vid, "_h3_vulkan_card_unproven", lambda _b: True)
    monkeypatch.setattr(vid, "_h3_vulkan_card_declined", False)
    monkeypatch.setattr(vid, "_h3_processor_refusal", lambda *_a: None)
    for what, answer in (
        ("ensure_h3_sd_cpp_binary", "sd-cli"),
        ("usable_or_recorded_failure", "sd-cli"),
        ("sd_cpp_accelerator_device_verdict", True),
        ("_installed_accelerator_of", "vulkan"),
        ("_tree_reader", contextlib.nullcontext()),
    ):
        monkeypatch.setattr(sd_cpp_backend, what, lambda *a, _answer = answer, **k: _answer)
    VideoBackend._run_load_h3_native(
        backend,
        fam = vid.detect_video_family("", override = "minimax-h3"),
        token = None,
        cancel_event = threading.Event(),
        repo_id = str(tmp_path),
        gguf_filename = name,
        h3_task = "ref2va",
    )
    assert modes[1:] == ["ref2va"]


def test_the_picker_marks_the_default_of_each_mode(monkeypatch):
    import asyncio

    from hub.services.models import gguf_variants

    names = [
        "MiniMax-H3-FL2VA-Q4_K_M.gguf",
        "MiniMax-H3-FL2VA-Q2_K.gguf",
        "MiniMax-H3-Ref2VA-Q4_K_M.gguf",
    ]
    rows = [
        types.SimpleNamespace(filename = n, downloaded = False, partial = False, task_default = False)
        for n in names
    ]

    async def scanned(*_a):
        return types.SimpleNamespace(response = types.SimpleNamespace(variants = rows))

    monkeypatch.setattr(gguf_variants, "_scanned_variants_answer", scanned)
    monkeypatch.setattr("core.inference.video_gguf_default._cached_names", lambda _r: [])
    asyncio.run(gguf_variants._listed_variants_answer("someone/MiniMax-H3-GGUF"))
    assert [r.task_default for r in rows] == [True, False, True]


def test_a_list_does_not_open_a_file_kept_only_online(tmp_path, monkeypatch):
    from core.inference.gguf_header_facts import header_facts
    from utils.paths import path_utils

    path = _h3_gguf(tmp_path / "minimax_h3_fl2va-Q4_0.gguf", None)
    monkeypatch.setattr(path_utils, "left_unread_in_a_list", lambda _p: True)
    assert header_facts(path) is None
    monkeypatch.undo()
    assert header_facts(path).family == "minimax-h3"


@pytest.mark.parametrize("arch", ["minimax_h3", "wan", "hyvid"])
def test_an_h3_image_gguf_lists_as_an_image_model(monkeypatch, arch):
    monkeypatch.setattr(
        catalog_classification, "_family_buildable_for_listing", lambda *_a, **_k: True
    )
    hints = ("owner/MiniMax-H3-Image-GGUF", "MiniMax-H3-Image-Pruned-Q4_K_M.gguf")
    assert catalog_classification._arch_to_task(arch, hints) == "text-to-image"


OPEN_NAMES = {
    "Minimax-H3-Singularity-Q3_K_M.gguf": None,
    "minimax_h3_hybrid_fl2va_ref2va_b25-49-Q4_0.gguf": None,
    "MiniMax-H3-FL2VA-Ref2VA-merged-Q4_0.gguf": None,
    "fast_omni_8step_pruned-Q3_K_M.gguf": None,
    "DiT-fl2va-IQ2_S.gguf": "fl2va",
    "minimax_h3_fl2v_turbo_4step-Q4_0.gguf": "fl2va",
    "Minimax-h3-Singularity-ref2va-v2-Pruned-Q3_K_M.gguf": "ref2va",
}


@pytest.fixture
def video_routes(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import routes.video as routes_video
    from auth.authentication import authenticated_via_api_key, get_current_subject
    from core.inference import diffusion_compat, diffusion_hub_evidence

    hub, reads, plans = {}, [], []

    def read(
        repo_id,
        filename,
        token,
        *,
        max_bytes = None,
        **_k,
    ):
        reads.append((repo_id, filename))
        path = hub.get((repo_id, filename))
        return path.open("rb").read(max_bytes) if path else b""

    monkeypatch.setattr(diffusion_compat, "_read_gguf_header", read)
    monkeypatch.setattr(diffusion_hub_evidence, "_GGUF_HEADERS", {})
    monkeypatch.setattr(vid, "assert_video_precision_available", lambda *a, **k: None)
    monkeypatch.setattr(vid.video_sd_cpp, "refuse_without_torch", lambda *a, **k: None)
    monkeypatch.setattr(
        vid.get_video_backend(),
        "download_plan",
        lambda *a, **k: plans.append(k) or {"entries": [], "total_bytes": 0},
        raising = False,
    )
    app = FastAPI()
    app.include_router(routes_video.router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "t"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    client = TestClient(app)

    def plan(repo, name, **more):
        body = {"model_path": str(repo), "gguf_filename": name, "model_kind": "gguf", **more}
        return client.post("/api/inference/video/download-plan", json = body)

    return types.SimpleNamespace(hub = hub, reads = reads, plans = plans, plan = plan)


@pytest.mark.parametrize("where", ["folder", "hub"])
@pytest.mark.parametrize("name, named", OPEN_NAMES.items())
def test_a_file_is_known_by_its_header_and_an_open_mode_is_asked(
    tmp_path, video_routes, name, named, where
):
    _h3_gguf(tmp_path / name, None)
    repo = str(tmp_path) if where == "folder" else "someone/clips"
    if where == "hub":
        video_routes.hub[(repo, name)] = tmp_path / name
    for asked in (None, "fl2va", "ref2va"):
        answer = video_routes.plan(repo, name, **({"h3_task": asked} if asked else {}))
        if named and asked not in (None, named):
            assert answer.status_code == 400 and f"{named} partition" in answer.text
            continue
        assert answer.status_code == 200, answer.text
        assert answer.json()["h3_task_open"] is (named is None and asked is None)
        assert h3_transformer_task(name, asked) == (named or asked or "fl2va")
    assert len(video_routes.reads) == (where == "hub")


@pytest.mark.parametrize("arch", ["wan", None])
@pytest.mark.parametrize("name", OPEN_NAMES)
def test_the_folder_lists_a_file_that_only_its_header_names(tmp_path, name, arch):
    _h3_gguf(tmp_path / name, arch)
    rows = local_inventory._scan_custom_folder(tmp_path)
    tasks = [catalog_classification._local_model_classification(row)[0] for row in rows]
    assert tasks and set(tasks) == {"text-to-video"}


_ENGINES_WITHOUT = ("-u948c5de", "-u12fa72a")


@pytest.mark.parametrize("where", ["folder", "hub"])
def test_tensors_in_another_shape_are_refused_before_the_download(
    tmp_path, video_routes, monkeypatch, where
):
    from core.inference import gguf_header_facts

    monkeypatch.setattr(gguf_header_facts, "ENGINES_WITHOUT_TRUE_SHAPES", _ENGINES_WITHOUT)
    monkeypatch.setenv("UNSLOTH_SD_CPP_TAG", "master-982-0518b34-u12fa72a")
    name = "minimax_h3_fl2va-Q4_0.gguf"
    _h3_gguf(tmp_path / name, "wan", reshaped = _RESHAPED)
    repo = str(tmp_path) if where == "folder" else "someone/MiniMax-H3-GGUF"
    if where == "hub":
        video_routes.hub[(repo, name)] = tmp_path / name
    answer = video_routes.plan(repo, name)
    assert answer.status_code == 400 and not video_routes.plans
    assert "stores 1 of its tensors in another shape" in answer.text
    assert "unsloth/MiniMax-H3-GGUF" in answer.text
    if where == "folder":
        for row in local_inventory._scan_custom_folder(tmp_path):
            family, problem = catalog_classification.local_media_facts(row, "text-to-video")
            assert family == "minimax-h3" and "in another shape" in problem

    monkeypatch.setenv("UNSLOTH_SD_CPP_TAG", "master-982-0518b34-u0000000")
    assert video_routes.plan(repo, name).status_code == 200


def test_only_an_engine_with_the_change_takes_tensors_in_another_shape(monkeypatch):
    from core.inference import gguf_header_facts as facts

    header = facts.GgufHeaderFacts("minimax-h3", reshaped = 3)

    def refused(tag):
        monkeypatch.setenv("UNSLOTH_SD_CPP_TAG", tag)
        return facts.reshaped_refusal("x.gguf", header, "") is not None

    monkeypatch.setattr(facts, "ENGINES_WITHOUT_TRUE_SHAPES", _ENGINES_WITHOUT)
    for tag in ("948c5de", "12fa72a", "12fa72a1"):
        assert refused(f"master-982-0518b34-u{tag}")
    assert refused("")
    assert not refused("master-982-0518b34-u0000000")
    monkeypatch.setattr(facts, "ENGINES_WITHOUT_TRUE_SHAPES", ())
    assert not refused("") and not refused("master-982-0518b34-u12fa72a")


def test_no_header_is_read_for_our_own_files_or_another_model(video_routes):
    from core.inference.diffusion_hub_evidence import prefetch_video_pick

    for repo, name in (
        ("unsloth/MiniMax-H3-GGUF", "minimax_h3_fl2va_pruned-Q4_K.gguf"),
        ("someone/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q4_0.gguf"),
        ("Comfy-Org/MiniMax-H3", "minimax_h3_fl2va_pruned_bf16.safetensors"),
    ):
        prefetch_video_pick(repo, name, None, None)
    prefetch_video_pick("someone/clips", "x-Q4_0.gguf", None, None, allow_network = False)
    assert video_routes.reads == []
    assert video_routes.plan("someone/x", "MiniMax-H3-FL2VA-Q4_0.gguf").status_code == 200
    assert video_routes.plan("someone/x", "clips-Q4_0.gguf").status_code == 400


def test_a_resident_file_with_an_open_name_serves_its_loaded_mode():
    from core.inference.media_model_index import partition_matches

    def pick(name):
        return MediaModelPick("owner/model", "owner/model", gguf_filename = name)

    for task in ("fl2va", "ref2va"):
        assert partition_matches({"h3_task": task}, pick("Minimax-H3-Singularity-Q3_K_M.gguf"))
    assert not partition_matches({"h3_task": "ref2va"}, pick("MiniMax-H3-FL2VA-Q4_0.gguf"))


@pytest.mark.parametrize("where", ["folder", "hub"])
def test_an_image_gguf_in_another_shape_is_refused_before_the_download(
    tmp_path, video_routes, monkeypatch, where
):
    from core.inference import diffusion_engine_router as router
    from core.inference import gguf_header_facts
    from core.inference.diffusion import DiffusionBackend
    from core.inference.diffusion_hub_evidence import prefetch_for_pick

    monkeypatch.setattr(gguf_header_facts, "ENGINES_WITHOUT_TRUE_SHAPES", _ENGINES_WITHOUT)
    monkeypatch.setenv("UNSLOTH_SD_CPP_TAG", "master-982-0518b34-u12fa72a")
    monkeypatch.setattr(router, "family_buildable_here", lambda *_a, **_k: True)
    name = "MiniMax-H3-Image-Pruned-Q4_0.gguf"
    image = {"video_patch_proj.weight": (96, 5376), "blocks.0.attn.qkv_proj.weight": (5376, 21504)}
    _h3_gguf(tmp_path / name, "wan", image, _RESHAPED)
    repo = str(tmp_path) if where == "folder" else "someone/MiniMax-H3-Image-GGUF"
    if where == "hub":
        video_routes.hub[(repo, name)] = tmp_path / name

    def validate():
        prefetch_for_pick(repo, name, None, None)
        return DiffusionBackend().validate_load_request(repo, gguf_filename = name, model_kind = "gguf")

    with pytest.raises(ValueError, match = "stores 1 of its tensors in another shape"):
        validate()
    monkeypatch.setenv("UNSLOTH_SD_CPP_TAG", "master-982-0518b34-u0000000")
    assert validate().name == "minimax-h3-image"
