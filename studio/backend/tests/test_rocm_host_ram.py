# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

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
        (16, (ZIMAGE, KLEIN4, QWEN21, MOSS), (KLEIN9, FLUX1, FLUX3)),
        (32, (KLEIN9, FLUX1, MOSS), (ZIMAGE, KLEIN4, QWEN21, FLUX3)),
        (128, (), (ZIMAGE, KLEIN4, QWEN21, MOSS, KLEIN9, FLUX1, FLUX3)),
    ],
)
def test_the_gguf_leads_where_only_it_loads(
    pc, no_hub, monkeypatch, arch, card_gib, ram_gib, gguf_first, full_first
):
    if card_gib > 8 and ram_gib == 16:
        # The engine without PyTorch draws these where the card holds the denoiser, and the text encoder after it.
        gguf_first, full_first = (*gguf_first, KLEIN9), (FLUX1, FLUX3)
        if card_gib > 12:
            gguf_first, full_first = (*gguf_first, FLUX1), (FLUX3,)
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


QWEN = "Qwen/Qwen-Image-2512"
FLUX1_GGUF = "unsloth/FLUX.1-dev-GGUF"
KLEIN9_GGUF = ("unsloth/FLUX.2-klein-9B-GGUF", "flux-2-klein-9b-Q4_K_M.gguf", KLEIN9)
QWEN_GGUF = ("unsloth/Qwen-Image-2512-GGUF", "qwen-image-2512-Q4_K_M.gguf", QWEN)
FLUX1_PICK = (FLUX1_GGUF, "flux1-dev-Q4_K_M.gguf", FLUX1)
Q4_MIB = {KLEIN9: 5411, QWEN: 12683, FLUX1: 7103}


@pytest.fixture
def engine_of(monkeypatch):
    """The engine that the plan and the load pick for a GGUF, by the two functions that the routes ask."""
    from core.inference import diffusion_engine_router as router, mac_native_route

    for env in ("DIFFUSION_ENGINE", "DIFFUSION_SD_CPP", "DIFFUSION_APU_NATIVE_WHEN_SHORT"):
        monkeypatch.delenv(f"UNSLOTH_{env}", raising = False)
    monkeypatch.setattr(router, "native_binary_installed", lambda **_k: True)
    monkeypatch.setattr(router, "off_torch_sd_cpp_device", lambda *_a: None)

    def pick(
        gguf,
        *,
        size_mib = None,
        engine = None,
        **settings,
    ):
        repo, file, base = gguf
        size = (size_mib or Q4_MIB[base]) << 20
        monkeypatch.setattr(mac_native_route, "_gguf_bytes", lambda *_a: size)
        fam = diffusion_families.detect_family(base)
        asked = {"model_kind": "gguf", "with_loras": bool(settings.get("with_loras"))}
        outgrows = mac_native_route.gguf_outgrows_torch(
            fam, repo, file, base_repo = base, **{**asked, **settings}
        )
        return router.predict_engine(
            fam, gguf_filename = file, engine = engine, outgrows_torch = outgrows, **asked
        )

    return pick


@pytest.mark.parametrize(
    "gguf, ram_gib, card_gib, engine, first",
    [
        (KLEIN9_GGUF, 16, 12, "sd_cpp", GGUF),
        # Neither the denoiser nor the text encoder fits the card.
        (KLEIN9_GGUF, 16, 8, "diffusers", FULL),
        # The RAM does not hold the text encoder while the card draws.
        (KLEIN9_GGUF, 12, 12, "diffusers", FULL),
        (FLUX1_PICK, 12, 16, "diffusers", FULL),
        (FLUX1_PICK, 16, 16, "sd_cpp", GGUF),
        # The card does not hold its text encoder, and the RAM not both.
        (FLUX1_PICK, 16, 12, "diffusers", FULL),
        (KLEIN9_GGUF, 32, 12, "diffusers", GGUF),  # PyTorch has the RAM.
        # The engine takes too much RAM for it.
        (QWEN_GGUF, 32, 16, "diffusers", FULL),
        (QWEN_GGUF, 48, 16, "diffusers", GGUF),
    ],
)
def test_a_gguf_that_pytorch_refuses_goes_to_the_other_engine(
    pc, engine_of, monkeypatch, gguf, ram_gib, card_gib, engine, first
):
    target = pc(ram_gib, "gfx1030", card_gib)
    # The RAM that is free right now does not change the engine.
    for free in (512, ram_gib * 1024 - 512):
        monkeypatch.setattr(
            diffusion_memory, "_allocatable_host_memory_mib", lambda *_a, _free = free: _free
        )
        assert engine_of(gguf) == engine
    assert _offers(target)[gguf[2].lower()][0] == first


def test_what_the_other_engine_cannot_do_stays_with_pytorch(pc, engine_of, monkeypatch):
    from core.inference import diffusion_engine_router as router

    target = pc(16, "gfx1031", 12)
    assert engine_of(KLEIN9_GGUF) == "sd_cpp"
    assert engine_of(KLEIN9_GGUF, engine = "diffusers") == "diffusers"
    assert engine_of(KLEIN9_GGUF, load_blocker = "a precision of PyTorch") == "diffusers"
    assert engine_of(KLEIN9_GGUF, size_mib = 9_500) == "diffusers"  # Q8_0
    # Also before the engine is installed.
    for installed in (True, False):
        monkeypatch.setattr(router, "native_binary_installed", lambda _i = installed, **_k: _i)
        assert not {"reference", "inpaint"} & set(diffusion.possible_workflows(KLEIN9_GGUF[0]))
        assert {"img2img", "inpaint", "outpaint"} < set(diffusion.possible_workflows(FLUX1_GGUF))
    monkeypatch.setenv("UNSLOTH_DIFFUSION_APU_NATIVE_WHEN_SHORT", "0")
    assert engine_of(KLEIN9_GGUF) == "diffusers"
    assert _offers(target)[KLEIN9.lower()] == [FULL, GGUF]
    assert {"reference", "inpaint"} < set(diffusion.possible_workflows(KLEIN9_GGUF[0]))


@pytest.mark.parametrize("arch, integrated", [("gfx1101", False), ("gfx1201", False)])
def test_radeons_with_bf16_keep_pytorch(pc, engine_of, arch, integrated):
    pc(16, arch, 16, integrated)
    assert engine_of(KLEIN9_GGUF) == "diffusers"


@pytest.mark.parametrize(
    "cards, picked, engine",
    [
        # (arch, GiB, integrated), the first one is the default card.
        ([("gfx1030", 16, False), ("gfx1032", 8, False)], 1, "diffusers"),
        ([("gfx1032", 8, False), ("gfx1030", 16, False)], 1, "sd_cpp"),
        ([("gfx1201", 16, False), ("gfx1030", 16, False)], 1, "sd_cpp"),
        ([("gfx1030", 16, False), ("gfx1201", 16, False)], 1, "diffusers"),
    ],
)
def test_the_picked_card_decides(pc, engine_of, monkeypatch, cards, picked, engine):
    from contextlib import contextmanager

    from core.inference import rocm_bf16

    pc(16)
    current = [0]

    def index(device = None):
        if device is None or isinstance(device, int):
            return current[0] if device is None else device
        return torch.device(device).index

    def properties(device = None):
        arch, gib, integrated = cards[index(device)]
        return types.SimpleNamespace(
            name = "AMD Radeon", total_memory = gib << 30, gcnArchName = arch, is_integrated = integrated
        )

    @contextmanager
    def on(device):
        before, current[0] = current[0], index(device)
        try:
            yield
        finally:
            current[0] = before

    monkeypatch.setattr(torch.cuda, "device", on)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(cards))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device = None: (cards[index(device)][1] << 30,) * 2
    )
    monkeypatch.setattr(
        rocm_bf16,
        "rocm_bf16_supported",
        lambda _torch, device = None: cards[index(device)][0] >= "gfx11",
    )
    assert engine_of(KLEIN9_GGUF, gpu_ordinal = picked) == engine


def test_a_failed_engine_start_asks_the_picked_card(monkeypatch):
    from core.inference import diffusion_engine_router as router

    monkeypatch.setattr(host_pinning, "rocm_is_integrated", lambda device = None: device == 1)
    assert router._torch_may_still_draw("rocm", None)
    assert not router._torch_may_still_draw("rocm", 1)


def test_the_tools_are_read_without_pytorch(monkeypatch):
    import sys

    without = types.SimpleNamespace(backend = "cpu", dtype = None, device = "cpu")
    monkeypatch.setattr(diffusion, "resolve_diffusion_device_target", lambda **_k: without)
    monkeypatch.setitem(sys.modules, "torch", None)
    assert "txt2img" in diffusion.possible_workflows(KLEIN9_GGUF[0])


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


def test_a_gguf_whose_encoder_does_not_fit_is_refused_too(pc, zimage_repo):
    pc(12)
    assert "Not enough system RAM" in _before("unsloth/Z-Image-Turbo-GGUF", "gguf")
    pc(16)
    assert _before("unsloth/Z-Image-Turbo-GGUF", "gguf") is None


@pytest.mark.parametrize(
    "ram_gib, switch, named", [(16, "0", True), (12, "1", True), (12, "0", False)]
)
def test_the_refusal_names_a_gguf_that_loads_here(
    pc, zimage_repo, monkeypatch, ram_gib, switch, named
):
    """FLUX.1 is refused in both files. At 12 GB only the engine without PyTorch draws the small model."""
    monkeypatch.setenv("UNSLOTH_DIFFUSION_APU_NATIVE_WHEN_SHORT", switch)
    pc(ram_gib, "gfx1031", 12)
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


def test_parts_that_the_cast_cache_holds_are_not_converted_again(pc, zimage_repo, monkeypatch):
    pc(16)
    monkeypatch.setattr(diffusion, "resolve_snapshot_dir", lambda *_a: str(zimage_repo))
    cached: list = ["transformer"]
    monkeypatch.setattr(diffusion, "_image_cast_cached", lambda *_a: cached)
    assert _before() is None
    cached.clear()
    assert _before() is not None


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
