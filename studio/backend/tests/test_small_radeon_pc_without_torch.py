# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from core.inference import (
    diffusion_device,
    diffusion_engine_router as router,
    diffusion_families,
    diffusion_memory as dm,
    diffusion_small_host,
    llama_cpp,
    sd_cpp_args,
    sd_cpp_backend,
    sd_cpp_multigpu,
    torch_free,
)
from utils.hardware import hardware

from .test_sd_cpp_backend import (
    _VRAM_REFUSAL,
    _FakeEngine,
    _gen_kwargs,
    _loaded_backend,
    _vram_refusal_backend,
)

CHIP = {"name": "AMD Radeon 780M Graphics", "gfx": "gfx1103", "dedicated_memory_bytes": 512 << 20}
CARD = {"name": "AMD Radeon RX 6400", "gfx": "gfx1034", "dedicated_memory_bytes": 4 << 30}
ARC = {"name": "Intel(R) Arc(TM) A380 Graphics", "dedicated_memory_bytes": 6 << 30}
OFFLOAD = ("--offload-to-cpu", "--clip-on-cpu", "--diffusion-fa", "--vae-tiling")
ON_THE_CHIP = ("--clip-on-cpu", "--params-backend", "te=cpu", "--diffusion-fa")


@pytest.fixture
def pc(monkeypatch):
    def make(
        ram_gb = 15.2,
        amd = (CHIP,),
        intel = (),
        engine = "vulkan",
        platform = "win32",
    ):
        for module in (dm, sd_cpp_backend):
            monkeypatch.setattr(
                module, "sys", SimpleNamespace(platform = platform, modules = sys.modules)
            )
        monkeypatch.setattr(
            dm, "_system_memory_mib", lambda: (int(ram_gb * 1024), int(ram_gb * 700))
        )
        monkeypatch.setattr(router, "image_install_accelerator", lambda _backend: engine)
        rows = {hardware._AMD_PCI_VENDOR_ID: amd, hardware._INTEL_PCI_VENDOR_ID: intel}
        monkeypatch.setattr(
            hardware,
            "_windows_amd_adapter_records_by_luid",
            lambda vendor, **_k: None if rows[vendor] is None else dict(enumerate(rows[vendor])),
        )

    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(torch_free, "_torch_spec", lambda: None)
    monkeypatch.setattr(
        diffusion_device,
        "resolve_diffusion_device_target",
        lambda *_a, **_k: SimpleNamespace(device = "cpu", backend = "cpu"),
    )
    monkeypatch.delenv(diffusion_families.SD_CPP_TEXT_ENCODER_QUANT_ENV, raising = False)
    return make


@pytest.mark.parametrize(
    "small, host",
    [
        (True, {}),
        (True, {"amd": ({"name": "AMD Radeon(TM) Graphics"},)}),
        (False, {"ram_gb": 31.2}),
        (False, {"ram_gb": 12, "amd": ({**CHIP, "dedicated_memory_bytes": 16 << 30},)}),
        (False, {"amd": (CARD,)}),
        (False, {"amd": (CHIP, CARD)}),
        (False, {"intel": (ARC,)}),
        (False, {"amd": (), "intel": (ARC,)}),
        (False, {"amd": None}),
        (False, {"intel": None}),
        (False, {"engine": "cuda"}),
        (False, {"engine": "cpu"}),
        (False, {"platform": "linux"}),
    ],
)
def test_a_16_gb_radeon_pc_gets_the_small_text_encoder(pc, small, host):
    pc(**host)
    assert dm.small_windows_radeon_pc() is small
    assert diffusion_families.sd_cpp_text_encoder_quant() == ("Q4_K_M" if small else None)


@pytest.mark.parametrize("vulkan, last", [(True, ("Q8_0", "BF16")), (False, ("Q8_0",))])
def test_offline_the_large_encoder_already_on_disk_still_loads(pc, monkeypatch, vulkan, last):
    pc()
    if not vulkan:
        monkeypatch.setattr(dm, "small_windows_radeon_pc", lambda: True)
        monkeypatch.setattr(dm, "vulkan_radeon_chip_dedicated_mib", lambda: None)
    names = diffusion_families.sd_cpp_text_encoder_cached_alternatives(
        "unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf", "llm"
    )
    assert names == tuple(f"Qwen3-4B-{tag}.gguf" for tag in last)


@pytest.mark.parametrize("host", [{"amd": ()}, {"intel": (ARC,)}, {"amd": (CHIP, CARD)}])
def test_other_pcs_answer_from_the_adapter_list_alone(pc, monkeypatch, host):
    pc(**host)
    asked = []
    monkeypatch.setattr(
        diffusion_device, "resolve_diffusion_device_target", lambda: asked.append("torch")
    )
    monkeypatch.setattr(router, "image_install_accelerator", lambda _b: asked.append("cards"))
    assert dm.small_windows_radeon_pc() is False
    assert asked == []


def test_a_failed_reading_keeps_the_plan(pc, monkeypatch):
    pc()

    def fails(_backend):
        raise OSError("no driver")

    monkeypatch.setattr(router, "image_install_accelerator", fails)
    assert dm.small_windows_radeon_pc() is False


def test_a_pytorch_that_is_not_imported_yet_keeps_the_plan(pc, monkeypatch):
    pc()
    monkeypatch.delitem(sys.modules, "torch")
    monkeypatch.setattr(torch_free, "_torch_spec", lambda: object())
    assert dm.small_windows_radeon_pc() is False


@pytest.fixture
def load(pc, monkeypatch):
    sizes = {"diffusion_model": 2484, "llm": 2382, "vae": 160}
    monkeypatch.setattr(sd_cpp_multigpu, "file_mib", lambda path: sizes.get(path, 0))
    monkeypatch.setattr(sd_cpp_backend, "_RAM_SETTLE_S", 0.0)
    monkeypatch.setattr(sd_cpp_args, "sd_cpp_supports_flag", lambda *_a: True)
    monkeypatch.setattr(sd_cpp_args, "sd_cpp_vae_tile_size_in_pixels", lambda _binary: True)
    monkeypatch.setattr(sd_cpp_args, "whole_vae_tiles", lambda *_a: ())
    monkeypatch.setattr(sd_cpp_args, "gpu_offload_maps_weights", lambda *_a: True)
    monkeypatch.setattr(diffusion_small_host, "host_commit_mib", lambda: None)
    monkeypatch.setattr(dm, "_apu_dedicated_mib", 0)

    def flags(
        ram = 11_500,
        chip = 7_700,
        offload = OFFLOAD,
        automatic = True,
        row = None,
        **host,
    ):
        pc(**host)
        monkeypatch.setattr(diffusion_small_host, "host_ram_mib", lambda: (15_564, ram))
        monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: ram)
        row = {"free_mib": chip, "is_igpu": True, "name": CHIP["name"], **(row or {})}
        monkeypatch.setattr(sd_cpp_backend, "_vulkan_card_row", lambda _binary: row)
        return sd_cpp_backend._with_mmap_when_ram_short(
            offload,
            sd_cpp_args.SdCppModelFiles(**{k: k for k in sizes}),
            "/x/sd-server",
            "vulkan",
            threading.Event(),
            "flux.2-klein",
            automatic = automatic,
        )

    return flags


@pytest.mark.parametrize(
    "tile, host",
    [
        ("768", {}),
        ("512", {"chip": 5_000}),
        ("512", {"ram": 8_500}),
        ("256", {"chip": 3_500}),
        ("1024", {"ram": 14_000, "chip": 12_000}),
    ],
)
def test_the_weights_have_no_second_copy_in_ram(load, tile, host):
    assert load(**host) == (*ON_THE_CHIP, "--vae-tiling", "--vae-tile-size", tile)


def test_on_linux_only_when_the_ram_is_short(load):
    host = {"platform": "linux", "ram_gb": 31.2}
    assert load(ram = 9_000, **host) == (
        *ON_THE_CHIP[:3],
        "--mmap",
        "--diffusion-fa",
        "--vae-tiling",
        "--vae-tile-size",
        "768",
    )
    assert load(ram = 14_000, **host) == OFFLOAD


@pytest.mark.parametrize(
    "host",
    [
        {"ram_gb": 31.2},
        {"row": {"is_igpu": False}},
        {"chip": 2_600},
        {"row": {"name": "Intel(R) Iris(R) Xe Graphics"}},
        {"automatic": False},
        {"offload": ("--offload-to-cpu", "--diffusion-fa", "--vae-tiling")},
    ],
)
def test_other_loads_keep_their_plan(load, host):
    assert load(**host) == host.get("offload", OFFLOAD)


@pytest.mark.parametrize(
    "cap, host",
    [
        ("6.09", {}),
        ("6.59", {"others": 513}),
        ("4.09", {"others": 3072}),
        (None, {"others": 512}),
        (None, {"others": None}),
        ("2.25", {"ram_gb": 7.5}),
        ("1.00", {"ram_gb": 3.8}),
        ("10.09", {"ram_gb": 23.2}),
        ("14.09", {"ram_gb": 31.2}),
        ("9.50", {"ram_gb": 15, "amd": ({**CHIP, "dedicated_memory_bytes": 4 << 30},)}),
        (None, {"amd": (CARD,)}),
        (None, {"platform": "linux"}),
        (None, {"offload": ON_THE_CHIP}),
        (None, {"offload": (*OFFLOAD, "--max-vram", "4.00")}),
        (None, {"options": frozenset()}),
        (None, {"env": "off"}),
        (None, {"device": "cpu"}),
    ],
)
def test_a_render_leaves_room_for_what_other_programs_hold(pc, monkeypatch, cap, host):
    held = host.pop("others", 1024)
    monkeypatch.setattr(
        llama_cpp, "_windows_amd_others_bytes", lambda: None if held is None else held << 20
    )
    monkeypatch.setenv(sd_cpp_args.GRAPH_CUT_EXPLICIT_BUDGET_ENV, host.pop("env", ""))
    options = host.pop("options", frozenset({"--max-vram"}))
    monkeypatch.setattr(sd_cpp_backend, "sd_cpp_graph_cut_options", lambda _binary: options)
    flags, device = host.pop("offload", OFFLOAD), host.pop("device", "vulkan")
    pc(**host)
    assert sd_cpp_backend._image_vram_cap("/x/sd-server", device, [], flags, None) == cap


def test_a_reading_that_hangs_sets_no_limit(pc, monkeypatch):
    pc()
    monkeypatch.setattr(sd_cpp_backend, "sd_cpp_graph_cut_options", lambda _binary: {"--max-vram"})
    monkeypatch.setattr(sd_cpp_backend, "_SHARED_GPU_READ_S", 0.05)
    release = threading.Event()
    monkeypatch.setattr(
        llama_cpp, "_windows_amd_others_bytes", lambda: release.wait(10) and 4096 << 20
    )
    monkeypatch.setattr(sd_cpp_backend, "_shared_gpu_reader", None)
    readers = lambda: [t for t in threading.enumerate() if t.name == "sd-cpp-gpu-memory"]
    try:
        for _ in range(3):
            assert sd_cpp_backend._shared_gpu_vram_cap("/x/sd-server", OFFLOAD) is None
        assert len(readers()) == 1
    finally:
        release.set()


def test_a_picture_too_large_for_the_limit_renders_without_it(monkeypatch):
    b, events = _vram_refusal_backend(
        monkeypatch, refusals = 1, planned_free_mib = {}, policy_flags = OFFLOAD, device = "vulkan"
    )
    b._state = replace(b._state, vram_cap = "1.00")
    for _ in range(2):
        assert len(b._generate_server(b._state, **_gen_kwargs())[0]) == 1
    assert [e[1] for e in events if e[0] == "start"] == [()]
    assert b._state.vram_cap is None


def test_a_picture_that_never_fits_still_ends_with_the_engines_error(monkeypatch):
    b, events = _vram_refusal_backend(
        monkeypatch, refusals = 9, planned_free_mib = {}, policy_flags = OFFLOAD, device = "vulkan"
    )
    b._state = replace(b._state, vram_cap = "1.00")
    with pytest.raises(RuntimeError, match = "failed during weight preparation") as err:
        b._generate_server(b._state, **_gen_kwargs())
    assert sd_cpp_args.LOW_VRAM_BUDGET_HINT not in str(err.value)
    assert len([e for e in events if e[0] == "start"]) == 1


@pytest.mark.parametrize("chat", [False, True])
def test_a_one_shot_picture_too_large_for_the_limit_renders_without_it(monkeypatch, chat):
    freed = []

    class Engine(_FakeEngine):
        def generate(self, *args, **kwargs):
            if "--max-vram" in (kwargs["offload"] or ()):
                self.refused = True
                raise RuntimeError(_VRAM_REFUSAL)
            if chat and not freed:
                raise RuntimeError(_VRAM_REFUSAL)
            return super().generate(*args, **kwargs)

    fake = Engine()
    b = _loaded_backend(engine = fake)
    b._state = replace(b._state, device = "vulkan", offload_flags = OFFLOAD, vram_cap = "1.00")
    monkeypatch.setattr(b, "_chat_made_room", lambda *_a: freed.append(1) is None)
    b.generate(prompt = "p", steps = 1, seed = 1)
    assert len(freed) == chat
    assert fake.refused and "--max-vram" not in fake.calls[-1][3]["offload"]
    assert b._state.vram_cap is None


def test_the_automatic_limit_does_not_blame_the_vram_budget_setting(monkeypatch):
    monkeypatch.setattr(sd_cpp_args, "is_vram_refusal_text", lambda _text: True)
    state = SimpleNamespace(vram_cap = "6.00", offload_flags = OFFLOAD, vram_fraction = None)
    hint = sd_cpp_args.LOW_VRAM_BUDGET_HINT
    for device, named in (("vulkan", False), ("cuda", True)):
        state.device = device
        shown = str(sd_cpp_backend._with_low_vram_budget_hint(state, RuntimeError("no")))
        assert (hint in shown) is named


def test_weights_that_do_not_fit_are_still_read_from_the_disk(load):
    assert load(ram = 6_000) == (*OFFLOAD, "--mmap")
