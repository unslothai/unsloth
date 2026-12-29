# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""On Windows shared-memory AMD GPUs, HIP 7.14 can read 0 free, so decodes ask Windows counters."""

import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import video_vae_untiled as U
from utils import host_memory
from utils.hardware import hardware as hw

MIB = 2**20
LUID = 0x15369
TOTAL = 78631 * MIB
USED = 50810 * MIB
CACHED = 4888 * MIB


class _Pdh:
    def __init__(self, dedicated, shared):
        self.values = {"Dedicated Usage": dedicated, "Shared Usage": shared}
        self.paths, self.closed = [], 0

    def PdhOpenQueryW(self, _source, _user, ref):
        ref._obj.value = 1
        return 0

    def PdhAddEnglishCounterW(self, _query, path, _user, ref):
        self.paths.append(path)
        ref._obj.value = len(self.paths)
        return 0

    def PdhCollectQueryData(self, _query):
        return 0

    def PdhCloseQuery(self, _query):
        self.closed += 1
        return 0

    def samples(self, _pdh, counter):
        value = self.values[self.paths[counter.value - 1].rsplit("\\", 1)[1]]
        return [] if value is None else [("luid_0x00000000_0x00015369_phys_0", float(value))]


@pytest.fixture
def apu(monkeypatch):
    import core.inference.diffusion_memory as dm

    box = types.SimpleNamespace(
        pdh = _Pdh(500 * MIB, USED - 500 * MIB), driver_free = 0, ram_mib = 47496, commit_mib = 58251
    )
    monkeypatch.setattr(hw.platform, "system", lambda: "Windows")
    monkeypatch.setattr(hw, "IS_ROCM", True)
    monkeypatch.setattr(hw, "_rocm_props_are_positively_unified", lambda props: True)
    monkeypatch.setattr(hw, "_rocm_windows_hip_adapter_ids", lambda ordinals, names: [(LUID, 1)])
    monkeypatch.setattr(hw, "_rocm_windows_pdh", lambda: box.pdh)
    monkeypatch.setattr(
        hw, "_rocm_windows_pdh_samples", lambda pdh, counter: box.pdh.samples(pdh, counter)
    )
    monkeypatch.setattr(host_memory, "system_available_mib", lambda: box.ram_mib)
    monkeypatch.setattr(host_memory, "windows_commit_mib", lambda: (box.commit_mib, 148631))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (box.driver_free, TOTAL))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(name = "Radeon 8060S")
    )
    monkeypatch.setattr(dm, "cuda_reusable_cache_bytes", lambda device = None: CACHED)
    monkeypatch.setattr(dm, "user_budget_reserve_bytes", lambda device, total: 0)
    return box


CUDA = torch.device("cuda", 0)


class _Vae:
    use_tiling = True

    def __init__(self):
        self.decoder = torch.nn.Conv3d(1, 1, 1).to(torch.bfloat16)

    def decode(
        self,
        z,
        return_dict = False,
    ):
        return "tiled" if self.use_tiling else "untiled"


def _decode_default_clip(monkeypatch, tmp_path):
    monkeypatch.setenv(U.PLAN_STORE_ENV, str(tmp_path / "plans.json"))
    monkeypatch.setattr(U, "_decode_device", lambda vae, z: CUDA)
    vae = _Vae()
    pipe = types.SimpleNamespace(vae = vae)
    assert U.install_untiled_decode(pipe, "ltx-2.5")
    return [vae.decode(torch.zeros(1, 128, 16, 22, 40, dtype = torch.bfloat16)) for _ in range(2)]


def test_the_default_ltx25_clip_decodes_untiled(apu, monkeypatch, tmp_path):
    assert _decode_default_clip(monkeypatch, tmp_path) == ["untiled", "untiled"]


@pytest.mark.parametrize(
    "case", ["linux", "discrete", "no_shared", "no_luid", "low_ram", "low_commit"]
)
def test_every_other_case_keeps_the_drivers_reading(apu, monkeypatch, tmp_path, case):
    if case == "linux":
        monkeypatch.setattr(hw.platform, "system", lambda: "Linux")
    elif case == "discrete":
        monkeypatch.setattr(hw, "_rocm_props_are_positively_unified", lambda props: False)
    elif case == "no_shared":  # past the carve-out the usage is all there: half an answer is none
        apu.pdh.values["Shared Usage"] = None
    elif case == "no_luid":
        monkeypatch.setattr(hw, "_rocm_windows_hip_adapter_ids", lambda ordinals, names: None)
    elif case == "low_ram":
        apu.ram_mib = 7000
    elif case == "low_commit":
        apu.commit_mib = 7000
    assert U.decode_free_bytes(CUDA) == U._free_bytes(CUDA) == CACHED
    assert _decode_default_clip(monkeypatch, tmp_path) == ["tiled", "tiled"]


def test_room_is_the_counters_less_the_guard(apu):
    assert hw.rocm_windows_apu_free_bytes(CUDA) == TOTAL - USED - TOTAL // 5
    assert U.decode_free_bytes(CUDA) == TOTAL - USED - TOTAL // 5 + CACHED
    assert apu.pdh.closed == 2
    assert apu.pdh.paths[:2] == [
        "\\GPU Adapter Memory(*luid_0x00000000_0x00015369*)\\Dedicated Usage",
        "\\GPU Adapter Memory(*luid_0x00000000_0x00015369*)\\Shared Usage",
    ]


def test_a_higher_driver_reading_stands(apu):
    apu.driver_free = 40000 * MIB
    assert U.decode_free_bytes(CUDA) == 40000 * MIB + CACHED


def test_a_decode_stays_in_memory_the_firmware_set_aside(apu, monkeypatch):
    """128 GB, half of it for the GPU: a picture is held to that half, the counters also see shared memory."""
    gib = 1024 * MIB
    monkeypatch.setattr(host_memory, "system_total_mib", lambda: 63 * 1024)
    records = {LUID: {"dedicated_memory_bytes": 64 * gib}}
    monkeypatch.setattr(hw, "_windows_amd_adapter_records_by_luid", lambda **kw: records)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (0, 96 * gib))
    apu.pdh.values = {"Dedicated Usage": 60 * gib, "Shared Usage": 0}
    apu.ram_mib = apu.commit_mib = 50 * 1024
    assert hw.rocm_windows_apu_own_memory(CUDA) == (4 * gib, 64 * gib)
    assert hw.rocm_windows_apu_free_bytes(CUDA) > 16 * gib
    assert U.decode_free_bytes(CUDA) == 4 * gib + CACHED


def test_only_decodes_ask_the_counters(apu):
    """The encoder's cache release (#25156) must still see a full card."""
    from core.inference.video_ltx25_te_worker import ENCODE_MARGIN_MIB, _encode_room_mib

    assert U._free_bytes(CUDA) == CACHED
    room = _encode_room_mib({"device": "cuda:0"})
    assert room is not None and room < ENCODE_MARGIN_MIB
    assert apu.pdh.paths == []


def test_the_real_ltx_decoder_takes_the_room(apu, monkeypatch, tmp_path):
    diffusers = pytest.importorskip("diffusers")
    if not hasattr(diffusers, "AutoencoderKLLTX2Video"):
        pytest.skip("diffusers without LTX-2")
    from core.inference import video_ltx2_vae_tiles as vt

    monkeypatch.setenv(U.PLAN_STORE_ENV, str(tmp_path / "plans.json"))
    monkeypatch.setattr(U, "_decode_device", lambda vae, z: CUDA)
    import core.inference.diffusion_memory as dm

    monkeypatch.setattr(dm, "cuda_reusable_cache_bytes", lambda device = None: 0)
    torch.manual_seed(0)
    vae = diffusers.AutoencoderKLLTX2Video(
        in_channels = 3,
        out_channels = 3,
        latent_channels = 8,
        block_out_channels = (8, 8, 8, 8),
        decoder_block_out_channels = (8, 16, 32),
        layers_per_block = (1, 1, 1, 1, 1),
        decoder_layers_per_block = (1, 1, 1, 1),
        spatial_compression_ratio = 32,
        temporal_compression_ratio = 8,
    ).eval()
    vae.enable_tiling()
    assert vt.install(vae)
    pipe = types.SimpleNamespace(vae = vae)
    assert U.install_untiled_decode(pipe, "ltx-2.5")
    z = torch.randn(1, 8, 2, 22, 38, generator = torch.Generator().manual_seed(1))
    with torch.no_grad():
        got = vae.decode(z, return_dict = False)[0]
        assert U.untiled_decode_stats(pipe)["untiled"] == 1
        monkeypatch.setattr(hw.platform, "system", lambda: "Linux")
        vae.decode(z, return_dict = False)
        assert U.untiled_decode_stats(pipe)["tiled"] == 1
        vae.use_tiling = False
        assert torch.equal(got, vae.decode(z, return_dict = False)[0])
