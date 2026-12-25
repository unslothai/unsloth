# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Ryzen AI Max PC with 128 GB whose firmware gives 96 GB to the GPU: Windows shows 31.8 GB of RAM, about 19 of them
free. Weights that go to the GPU take none of that RAM."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

import utils.hardware as uh  # noqa: E402
from core.inference import video_minimax_h3 as h3  # noqa: E402
from utils.hardware import hardware as hw  # noqa: E402

from .test_windows_rocm_igpu_cold_load import device, ring, _upload  # noqa: E402, F401 - fixtures

GIB = 1 << 30


@pytest.fixture
def pc(device, ring, monkeypatch):  # noqa: F811 - the fixtures above
    def make(
        set_aside_gib,
        used_gib = 0.2,
        readable = True,
    ):
        device("win32", integrated = True)
        monkeypatch.setattr(hw.platform, "system", lambda: "Windows")
        monkeypatch.setattr(hw, "IS_ROCM", True)
        monkeypatch.setattr(hw, "_rocm_props_are_positively_unified", lambda _p: True)
        monkeypatch.setattr(hw, "_rocm_windows_hip_adapter_ids", lambda *_a: [(7, 0)])
        record = {7: {"dedicated_memory_bytes": int(set_aside_gib * GIB)}}
        monkeypatch.setattr(hw, "_windows_amd_adapter_records_by_luid", lambda **_k: record)
        used = int(used_gib * GIB) if readable else None
        monkeypatch.setattr(hw, "_rocm_windows_adapter_memory_bytes", lambda _luid: used)
        monkeypatch.setattr(
            "core.inference.safetensors_pread.host_memory",
            lambda: (int(19 * GIB), int(31.8 * GIB)),
        )
        return ring

    return make


def _weights(monkeypatch, gib):
    from core.inference import safetensors_pread

    real = safetensors_pread.pressure_decision
    monkeypatch.setattr(safetensors_pread, "pressure_decision", lambda _n: real(int(gib * GIB)))
    from core.inference import diffusion_fast_load as fl

    room = fl._host_room_for
    monkeypatch.setattr(fl, "_host_room_for", lambda _n, *a: room(int(gib * GIB), *a))
    return torch.nn.Linear(8, 8)


@pytest.mark.parametrize(
    "set_aside, used, readable, fast",
    [
        (96, 0.2, True, True),
        (96, 90, True, False),  # another program's model is there: what is left goes to the RAM
        (0.5, 0.2, True, False),  # the usual setting: GPU memory is RAM
        (96, 0.2, False, False),
    ],
)
def test_weights_for_the_gpus_own_memory_upload_fast(
    pc, monkeypatch, set_aside, used, readable, fast
):
    calls = pc(set_aside, used, readable)
    _upload(_weights(monkeypatch, 13.3))
    assert bool(calls) is fast


def test_the_refused_int8_video_model_names_the_gguf_that_runs_there(monkeypatch):
    room = 20 * GIB
    cards = [{"vram_total_gb": 107.9}]
    monkeypatch.setattr(uh, "get_visible_gpu_utilization", lambda **_k: {"devices": cards})
    assert h3.h3_gguf_host_advice(room, False) == " Load the GGUF artifact instead."
    cards[0]["vram_total_gb"] = 16
    assert "does not fit" in h3.h3_gguf_host_advice(room, False)


@pytest.mark.parametrize("set_aside, limit_gib", [(96, 111.0), (0.5, 15.3)])
def test_an_offloaded_model_may_fill_the_gpus_own_memory(pc, monkeypatch, set_aside, limit_gib):
    """A memory mode chosen by hand: 19 GB of free RAM less 4 for the system, plus what is free of the GPU's own."""
    from core.inference import diffusion_memory as dm
    from core.inference import rocm_card_room

    pc(set_aside, used_gib = 0.2)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 19 * 1024)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_a: 0)
    monkeypatch.setattr(
        torch.cuda, "get_per_process_memory_fraction", lambda *_a: 1000.0, raising = False
    )
    seen = []
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda f, *_a: seen.append(f)
    )
    state = types.SimpleNamespace(offload_policy = "group", device = "cuda")
    with rocm_card_room.shared_ram_room(state):
        pass
    total_gib = torch.cuda.get_device_properties(0).total_memory / GIB
    assert seen[0] * total_gib == pytest.approx(limit_gib - (0.2 if set_aside > 1 else 0), abs = 0.05)
