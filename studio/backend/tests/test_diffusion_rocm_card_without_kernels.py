# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import sys
import types

import pytest

from core.inference import diffusion_device as dd
from core.inference import diffusion_multigpu as mg
from core.inference import host_pinning, media_locality
from utils.hardware import hardware as hw

GIB = 1024**3
ARCH_LIST = (
    "gfx1030 gfx1031 gfx1032 gfx1034 gfx1035 gfx1036 gfx1100 gfx1101 gfx1102 gfx1103".split()
)
RX_7600M_XT = ("AMD Radeon RX 7600M XT", "gfx1102", 8, False)
RX_6950_XT = ("AMD Radeon RX 6950 XT", "gfx1030", 16, False)
IGPU = ("AMD Radeon(TM) Graphics", "gfx1036", 24, True)
REPORTED = [RX_7600M_XT, RX_6950_XT, IGPU]


@pytest.fixture
def host(monkeypatch, tmp_path):
    for var in (
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
    ):
        monkeypatch.delenv(var, raising = False)

    def build(
        cards,
        packs,
        rocm = "7.14.0",
    ):
        torch = types.ModuleType("torch")
        torch.version = types.SimpleNamespace(hip = "7.14.60850", cuda = None)
        torch.__version__ = f"2.11.0+rocm{rocm}"
        torch.__file__ = str(tmp_path / "torch" / "__init__.py")
        pack_dir = tmp_path / "torch" / ".kpack"
        pack_dir.mkdir(parents = True)
        for arch in packs:
            (pack_dir / f"torch_{arch}.kpack").write_bytes(b"")
        torch.cuda = types.SimpleNamespace(
            is_available = lambda: True,
            device_count = lambda: len(cards),
            current_device = lambda: 0,
            get_arch_list = lambda: list(ARCH_LIST),
            get_device_properties = lambda o: types.SimpleNamespace(
                name = cards[o][0], gcnArchName = cards[o][1]
            ),
            mem_get_info = lambda o: (cards[o][2] * GIB, cards[o][2] * GIB),
        )
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setattr(hw, "DEVICE", hw.DeviceType.CUDA)
        monkeypatch.setattr(hw, "IS_ROCM", True)
        monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CUDA)
        monkeypatch.setattr(hw, "get_physical_gpu_count", lambda: len(cards))
        monkeypatch.setattr(hw, "get_parent_visible_gpu_ids", lambda: list(range(len(cards))))
        monkeypatch.setattr(dd, "_outgoing_vram_bytes", dict)
        monkeypatch.setattr(host_pinning, "device_integrated_status", lambda o = None: cards[o][3])

    return build


def test_automatic_load_moves_to_the_card_with_kernels(host):
    host(REPORTED, ["gfx1030"])
    assert dd.auto_cuda_ordinal_for_load() == 1
    assert dd.resolve_auto_cuda_ordinal() == 1
    assert media_locality.catalog_gpu_ranker()("diffusion", None) == 1
    dd.refuse_card_without_torch_kernels(1)


def test_the_route_plans_the_same_card(host):
    from routes import inference as routes

    host(REPORTED, ["gfx1030"])

    async def plan():
        assert await routes._selected_gpu_ordinal(None) == 1
        assert media_locality.planned_gpu_ordinal() == (True, 1)

    asyncio.run(plan())


def test_a_covered_first_card_wins_even_on_a_worker_pinned_elsewhere(host, monkeypatch):
    host(REPORTED, ["gfx1102"])
    monkeypatch.setattr(sys.modules["torch"].cuda, "current_device", lambda: 1)
    assert dd.auto_cuda_ordinal_for_load() == 0


def test_renumbered_torch_devices_need_no_physical_mapping(host, monkeypatch):
    host(REPORTED, ["gfx1030"])
    monkeypatch.setenv("GPU_DEVICE_ORDINAL", "2,0,1")
    assert hw.rocm_gpu_ids_without_torch_kernels() == set()
    assert dd.auto_cuda_ordinal_for_load() == 1
    with pytest.raises(ValueError, match = "gfx1102"):
        dd.refuse_card_without_torch_kernels(0)


def test_a_discrete_card_beats_an_integrated_one_with_more_memory(host):
    host(REPORTED, ["gfx1030", "gfx1036"])
    assert dd.auto_cuda_ordinal_for_load() == 1


def _system(monkeypatch, platform):
    monkeypatch.setattr(dd, "sys", types.SimpleNamespace(platform = platform))


def test_with_kernels_for_both_cards_the_one_with_more_free_memory_is_used(host, monkeypatch):
    _system(monkeypatch, "win32")
    host(REPORTED, ["gfx1030", "gfx1102"], rocm = "10.1.0")
    assert dd.auto_cuda_ordinal_for_load() == 1
    free = {0: 8 * GIB, 1: 2 * GIB, 2: 24 * GIB}
    monkeypatch.setattr(sys.modules["torch"].cuda, "mem_get_info", lambda o: (free[o], 16 * GIB))
    assert dd.auto_cuda_ordinal_for_load() == 0
    for picked in (0, 1):
        dd.refuse_card_without_torch_kernels(picked)


@pytest.mark.parametrize(
    "platform,cards,packs,expected",
    [
        ("linux", [RX_7600M_XT, RX_6950_XT], ["gfx1030", "gfx1102"], None),
        ("win32", [RX_7600M_XT, RX_6950_XT], ["gfx110x"], None),
        ("win32", [RX_6950_XT, RX_6950_XT], ["gfx1030", "gfx1102"], None),
        ("win32", [RX_7600M_XT, IGPU], ["gfx1030", "gfx1102"], 0),
    ],
    ids = ["linux", "a build without packs per card", "two of one kind", "one usable card"],
)
def test_the_first_card_stays_the_choice_for(host, monkeypatch, platform, cards, packs, expected):
    _system(monkeypatch, platform)
    host(cards, packs, rocm = "10.1.0")
    free = [2 * GIB, 16 * GIB]
    monkeypatch.setattr(sys.modules["torch"].cuda, "mem_get_info", lambda o: (free[o], 24 * GIB))
    assert dd.auto_cuda_ordinal_for_load() == expected


def test_before_rocm_10_1_a_card_of_another_arch_is_never_picked(host, monkeypatch):
    # These runtimes load the first covered card's pack for every card, so the larger 6950 XT would fault.
    _system(monkeypatch, "win32")
    host(REPORTED, ["gfx1030", "gfx1102"])
    free = {0: 2 * GIB, 1: 16 * GIB, 2: 24 * GIB}
    monkeypatch.setattr(sys.modules["torch"].cuda, "mem_get_info", lambda o: (free[o], 16 * GIB))
    assert hw.rocm_ordinals_on_another_arch_pack() == ("gfx1102", {1, 2})
    assert dd.auto_cuda_ordinal_for_load() == 0
    with pytest.raises(ValueError, match = "gfx1102 kernels"):
        dd.resolve_selected_cuda_ordinals([1])


def test_no_card_with_kernels_is_refused_with_the_fix(host):
    from core.inference.video import assert_video_precision_available

    host(REPORTED, ["gfx1100"])
    assert dd.auto_cuda_ordinal_for_load() is None
    with pytest.raises(ValueError) as refused:
        assert_video_precision_available(None, model_kind = "pipeline")
    message = str(refused.value)
    assert "AMD Radeon RX 7600M XT (gfx1102)" in message
    assert "kernels for gfx1100 only" in message
    assert "UNSLOTH_ROCM_GFX_ARCH=gfx1102" in message


@pytest.mark.parametrize("system,told", [("nt", True), ("posix", False)])
def test_the_refusal_says_that_windows_ignores_the_override(host, monkeypatch, system, told):
    host(REPORTED, ["gfx1030"])
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "11.0.0")
    monkeypatch.setattr(hw, "os", types.SimpleNamespace(name = system, environ = hw.os.environ))
    assert ("no effect on Windows" in hw.torch_kernels_refusal(0)) is told


def test_image_and_video_preflights_refuse_the_picked_card(host):
    from core.inference.diffusion import DiffusionBackend
    from core.inference.video import assert_video_precision_available

    host(REPORTED, ["gfx1030"])
    fam = types.SimpleNamespace(name = "any")
    with pytest.raises(ValueError, match = "gfx1102"):
        DiffusionBackend.assert_precision_available(
            DiffusionBackend.__new__(DiffusionBackend), fam, model_kind = "gguf", gpu_ordinal = 0
        )
    with pytest.raises(ValueError, match = "gfx1102"):
        assert_video_precision_available(fam, model_kind = "gguf", gpu_ordinal = 0)


def test_several_picked_cards_never_include_one_without_kernels(host):
    host([RX_6950_XT, RX_7600M_XT, RX_6950_XT], ["gfx1030"])
    assert dd.rank_cuda_ordinals([1, 2]) == [2, 1]
    selection, _why = mg.selection_and_reason(0, [0, 1, 2])
    assert selection.secondaries == (2,)
    assert any("cuda:1" in why and "no kernels" in why for _o, why in selection.excluded)


def test_an_unreadable_torch_build_changes_nothing(host, monkeypatch):
    host(REPORTED, ["gfx110x"])
    assert dd.auto_cuda_ordinal_for_load() is None
    dd.refuse_card_without_torch_kernels(None)
