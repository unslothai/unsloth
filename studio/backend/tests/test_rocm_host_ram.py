# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import importlib.util
import json
import struct
import types
from dataclasses import replace

import psutil
import pytest

torch = pytest.importorskip("torch")

from core.inference import (  # noqa: E402
    diffusion,
    diffusion_component_sizes as sizes,
    diffusion_families,
    diffusion_memory,
    diffusion_small_host,
    diffusion_transformer_quant as tq,
    host_pinning,
    media_offers,
    video_minimax_h3,
)
from core.inference.diffusion import DiffusionBackend  # noqa: E402
from core.inference.diffusion_device import resolve_diffusion_device_target  # noqa: E402
from utils import host_memory  # noqa: E402
from utils.hardware import hardware  # noqa: E402

GGUF, FULL = media_offers.GGUF, media_offers.FULL
ZIMAGE, KLEIN4 = "Tongyi-MAI/Z-Image-Turbo", "black-forest-labs/FLUX.2-klein-4B"
KLEIN9, FLUX1 = "black-forest-labs/FLUX.2-klein-9B", "black-forest-labs/FLUX.1-dev"
QWEN21, MOSS = "Qwen/Qwen-Image-2.1", "OpenMOSS-Team/MOSS-Image-SFT"
FLUX3 = "black-forest-labs/flux-3-image-klein"
# Not importorskip: the planner reads the source of the models only while diffusers is not imported.
needs_diffusers = pytest.mark.skipif(
    importlib.util.find_spec("diffusers") is None, reason = "needs diffusers"
)


@pytest.fixture
def pc(monkeypatch):
    for env in ("SMALL_HOST_ENV", "HOST_RAM_CHECK_ENV", "DOWNLOAD_FIRST_ENV", "HOST_RAM_LIMIT_ENV"):
        monkeypatch.delenv(getattr(diffusion_small_host, env), raising = False)
    monkeypatch.delenv("UNSLOTH_STUDIO_ROCM_BF16", raising = False)
    monkeypatch.setattr(diffusion_families, "family_selectable", lambda _fam: True)
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: True)

    def build(
        ram_gib: int,
        arch: str = "gfx1032",
        card_gib: int = 8,
        integrated: bool = False,
    ):
        card, ram = card_gib << 30, ram_gib * 1024
        card_properties = types.SimpleNamespace(
            name = "AMD Radeon", total_memory = card, gcnArchName = arch, is_integrated = integrated
        )
        monkeypatch.setattr(torch.version, "hip", "7.2.0", raising = False)
        monkeypatch.setattr(hardware, "DEVICE", hardware.DeviceType.CUDA)
        monkeypatch.setattr(hardware, "IS_ROCM", True)
        for name, answer in {
            "is_available": True,
            "device_count": 1,
            "current_device": 0,
            "is_bf16_supported": True,
            "get_device_name": "AMD Radeon",
            "get_device_properties": card_properties,
            "mem_get_info": (card - (1 << 30), card),
            "memory_allocated": 0,
            "memory_reserved": 0,
            "set_device": None,
            "empty_cache": None,
            "synchronize": None,
            "ipc_collect": None,
            "is_initialized": True,
            "reset_peak_memory_stats": None,
        }.items():
            monkeypatch.setattr(torch.cuda, name, lambda *_a, _answer = answer, **_k: _answer)
        monkeypatch.setattr(host_pinning, "device_integrated_status", lambda *_a: integrated)
        free = host_memory.ram_for_a_load_mib(ram)
        memory = types.SimpleNamespace(total = ram << 20, available = free << 20)
        monkeypatch.setattr(psutil, "virtual_memory", lambda: memory)
        monkeypatch.setattr(diffusion_memory, "_host_ram_capacity_mib", lambda: ram)
        monkeypatch.setattr(diffusion_memory, "_allocatable_host_memory_mib", lambda *_a: free)
        monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda: free)
        monkeypatch.setattr(diffusion_memory, "_windows_commit_headroom_mib", lambda: None)
        monkeypatch.setattr(video_minimax_h3, "h3_host_total_bytes", lambda: ram << 20)
        return resolve_diffusion_device_target()

    media_offers._models.cache_clear()
    yield build
    media_offers._models.cache_clear()


def _offers(target) -> dict:
    rows = media_offers.media_offers(target)
    return {model: row["offers"] for row in rows for model in row["models"]}


@pytest.fixture
def no_hub(monkeypatch):
    def unasked(*_a, **_k):
        raise AssertionError("an offer must not ask the Hub")

    monkeypatch.setattr(sizes, "component_sizes", unasked)


@pytest.mark.parametrize("arch, card_gib", [("gfx1032", 8), ("gfx1031", 12), ("gfx1030", 32)])
@pytest.mark.parametrize(
    "ram_gib, gguf_first, full_first",
    [
        pytest.param(
            16, (ZIMAGE, KLEIN4, QWEN21, MOSS), (KLEIN9, FLUX1, FLUX3), marks = needs_diffusers
        ),
        pytest.param(
            32, (KLEIN9, FLUX1, MOSS), (ZIMAGE, KLEIN4, QWEN21, FLUX3), marks = needs_diffusers
        ),
        (128, (), (ZIMAGE, KLEIN4, QWEN21, MOSS, KLEIN9, FLUX1, FLUX3)),
    ],
)
def test_the_gguf_leads_where_only_it_loads(
    pc, no_hub, monkeypatch, arch, card_gib, ram_gib, gguf_first, full_first
):
    target = pc(ram_gib, arch, card_gib)
    assert (target.backend, target.dtype) == ("rocm", torch.float16)
    offers = _offers(target)
    assert {m: offers[m.lower()] for m in gguf_first} == {m: [GGUF, FULL] for m in gguf_first}
    assert {m: offers[m.lower()] for m in full_first} == {m: [FULL, GGUF] for m in full_first}
    for free in (512, ram_gib * 1024 - 512):
        monkeypatch.setattr(
            diffusion_memory, "_allocatable_host_memory_mib", lambda *_a, _free = free: _free
        )
        assert _offers(target) == offers


@pytest.mark.parametrize(
    "arch, integrated", [("gfx1101", False), ("gfx1201", False), ("gfx1035", True)]
)
def test_other_radeons_keep_their_offers(pc, arch, integrated):
    offers = _offers(pc(16, arch, 16, integrated))
    for model in (ZIMAGE, KLEIN4, MOSS):
        assert offers[model.lower()][0] != GGUF, model


@pytest.mark.parametrize("nvidia", [False, True])
@pytest.mark.parametrize("ram_gib, refused", [(12, True), (16, False)])
def test_a_video_model_that_ram_refuses_is_marked(pc, monkeypatch, nvidia, ram_gib, refused):
    target = pc(ram_gib)
    if nvidia:
        monkeypatch.setattr(torch.version, "hip", None, raising = False)
        monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (7, 5))
        target = replace(target, backend = "cuda", vendor = "nvidia")
    rows = media_offers.media_offers(target)
    marked = {model for row in rows if row["refused"] for model in row["models"]}
    assert ("nvidia/cosmos3-edge" in marked) is refused
    assert not [model for model in marked if "gguf" in model or "wan2.2-ti2v" in model]


def _write(path, tensors: dict) -> None:
    header, offset = {}, 0
    for name, (dtype, mib) in tensors.items():
        size = mib << 20
        shape = [size // {"F32": 4, "BF16": 2, "F16": 2}[dtype]]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    text = json.dumps(header).encode()
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_bytes(struct.pack("<Q", len(text)) + text)


@pytest.fixture
def zimage_repo(tmp_path, monkeypatch):
    index = {
        "_class_name": "ZImagePipeline",
        "transformer": ["diffusers", "ZImageTransformer2DModel"],
        "text_encoder": ["transformers", "Qwen3Model"],
        "vae": ["diffusers", "AutoencoderKL"],
    }
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    _write(tmp_path / "transformer/diffusion_pytorch_model.safetensors", {"a": ("F32", 23470)})
    _write(tmp_path / "text_encoder/model.safetensors", {"b": ("BF16", 7672)})
    _write(tmp_path / "vae/diffusion_pytorch_model.safetensors", {"c": ("F32", 160)})
    monkeypatch.setattr(
        diffusion_families, "prefer_ungated_mirror", lambda *_a, **_k: str(tmp_path)
    )
    return tmp_path


def _before(
    repo = ZIMAGE,
    kind = "pipeline",
    **settings,
):
    backend = DiffusionBackend()
    return backend.precision_refusal_before_unload(
        diffusion_families.detect_family(ZIMAGE),
        repo,
        kind = kind,
        base_repo = ZIMAGE if kind == "gguf" else None,
        gguf_filename = "z-image-turbo-Q4_K_M.gguf" if kind == "gguf" else None,
        hf_token = None,
        **settings,
    )


def _load(repo, monkeypatch):
    diffusers = pytest.importorskip("diffusers")

    class Reading(Exception):
        pass

    def read(*_a, **_k):
        raise Reading

    monkeypatch.setattr(diffusers.DiffusionPipeline, "from_pretrained", classmethod(read))
    monkeypatch.setattr(diffusion, "prefer_ungated_mirror", lambda *_a, **_k: str(repo))
    try:
        DiffusionBackend().load_pipeline(ZIMAGE, model_kind = "pipeline", local_files_only = True)
    except Reading:
        return None
    except RuntimeError as refusal:
        return str(refusal)
    raise AssertionError("the load ended without an answer")


@needs_diffusers
@pytest.mark.parametrize("ram_gib, refused", [(16, True), (24, True), (32, False)])
def test_the_answer_before_the_download_is_the_answer_of_the_load(
    pc, zimage_repo, monkeypatch, ram_gib, refused
):
    pc(ram_gib)
    before = _before()
    assert (before is not None) is refused
    assert _before(transformer_quant = "none", text_encoder_quant = "none") == before
    assert _before("unsloth/Z-Image-Turbo-GGUF", "gguf") is None
    assert _load(zimage_repo, monkeypatch) == before
    if refused:
        assert before.startswith("Not enough system RAM to load this model")


@needs_diffusers
def test_a_gguf_whose_encoder_does_not_fit_is_refused_too(pc, zimage_repo):
    pc(12)
    assert "Not enough system RAM" in _before("unsloth/Z-Image-Turbo-GGUF", "gguf")
    pc(16)
    assert _before("unsloth/Z-Image-Turbo-GGUF", "gguf") is None


@pytest.mark.parametrize(
    "ram_gib, named", [pytest.param(16, True, marks = needs_diffusers), (8, False)]
)
def test_the_refusal_names_a_gguf_that_loads_here(pc, zimage_repo, ram_gib, named):
    pc(ram_gib)
    for repo, file in ((FLUX1, None), ("unsloth/FLUX.1-dev-GGUF", "flux1-dev-Q4_K_M.gguf")):
        _write(zimage_repo / "text_encoder_2/model.safetensors", {"d": ("BF16", 9083)})
        answer = DiffusionBackend()._rocm_ram_refusal(
            diffusion_families.detect_family(FLUX1),
            "gguf" if file else "pipeline",
            {"repo_id": repo, "base_repo": FLUX1, "gguf_filename": file},
        )
        assert answer.startswith("Not enough system RAM to load this model")
        assert ("pick FLUX.2 klein 4B as GGUF" in answer) is named
    assert "klein 4B" not in (_before() or "") or not named


def test_the_download_plan_says_it(pc, zimage_repo, monkeypatch):
    pc(16)
    for name in ("_dit_prequant_plan_source", "_te_prequant_plan_files", "_hosted_vae_plan_files"):
        answer = None if name == "_dit_prequant_plan_source" else {}
        monkeypatch.setattr(DiffusionBackend, name, lambda *_a, _answer = answer, **_k: _answer)
    monkeypatch.setattr(
        DiffusionBackend, "_estimate_download_bytes", staticmethod(lambda *_a, **_k: (0, []))
    )
    monkeypatch.setattr(diffusion, "_assert_base_repo_accessible", lambda *_a, **_k: None)
    plan = DiffusionBackend().download_plan
    full = plan(ZIMAGE, model_kind = "pipeline")
    assert "Not enough system RAM" in (full["incompatible_reason"] or "")
    assert not plan(ZIMAGE, model_kind = "pipeline", memory_verdict = False)["incompatible_reason"]


@needs_diffusers
def test_parts_that_the_cast_cache_holds_are_not_converted_again(pc, zimage_repo, monkeypatch):
    pc(16)
    monkeypatch.setattr(diffusion, "resolve_snapshot_dir", lambda *_a: str(zimage_repo))
    cached: list = ["transformer"]
    monkeypatch.setattr(diffusion, "_image_cast_cached", lambda *_a: cached)
    assert _before() is None
    cached.clear()
    assert _before() is not None


@needs_diffusers
def test_a_folder_with_fp16_files_is_not_refused(pc, zimage_repo, monkeypatch):
    """The load reads the .fp16 files as stored and converts nothing."""
    pc(16)
    assert _before(str(zimage_repo)) is not None
    vae, denoiser = (
        zimage_repo / f"{part}/diffusion_pytorch_model.fp16.safetensors"
        for part in ("vae", "transformer")
    )
    _write(vae, {"c": ("F16", 80)})
    _write(denoiser, {"a": ("F16", 11735)})
    _write(zimage_repo / "text_encoder/model.fp16.safetensors", {"b": ("F16", 7672)})
    assert _before(str(zimage_repo)) is None
    assert _load(zimage_repo, monkeypatch) is None


@pytest.mark.parametrize("env", ["HOST_RAM_CHECK_ENV", "SMALL_HOST_ENV"])
def test_the_switches_of_the_load_turn_it_off(pc, zimage_repo, monkeypatch, env):
    target = pc(16)
    monkeypatch.setenv(getattr(diffusion_small_host, env), "0")
    assert _before() is None
    assert _offers(target)[ZIMAGE.lower()] == [FULL, GGUF]


@pytest.mark.parametrize(
    "model, refused",
    [
        ("lodestones/Chroma1-HD", True),
        (FLUX3, False),
        ("ideogram-ai/ideogram-4-nf4", False),
    ],
)
def test_loaders_with_their_own_rule_are_not_asked(pc, zimage_repo, model, refused):
    pc(16)
    answer = DiffusionBackend()._rocm_ram_refusal(
        diffusion_families.detect_family(model), "pipeline", {"repo_id": model}
    )
    assert (answer is not None) is refused


def test_files_of_unknown_size_are_left_to_the_load(pc, monkeypatch):
    pc(16)
    monkeypatch.setattr(sizes, "component_sizes", lambda *_a, **_k: None)
    assert _before() is None
