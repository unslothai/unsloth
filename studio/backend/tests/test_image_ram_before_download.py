# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A card without bfloat16 gets the 16-bit files converted in RAM: a PC that cannot hold that is told before the download."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion, diffusion_component_sizes, diffusion_memory
from core.inference import diffusion_small_host as small_host
from core.inference import diffusion_transformer_quant as transformer_quant
from core.inference.diffusion_families import detect_family
from utils import host_memory

HIDREAM = "HiDream-ai/HiDream-I1-Fast"
GB = 1000**3


@pytest.fixture
def pc(monkeypatch):
    """What an image load answers before the download on a PC of so much RAM. Windows has no scratch file for the weights."""
    for name in (
        small_host.SMALL_HOST_ENV,
        small_host.HOST_RAM_CHECK_ENV,
        small_host.DOWNLOAD_FIRST_ENV,
    ):
        monkeypatch.delenv(name, raising = False)
    looked = []

    def of(
        ram_gib,
        used_gib = 4,
        *,
        base = HIDREAM,
        dtype = torch.float16,
        stored = "BF16",
        planned = None,
        spill_mib = None,
        returns_mib = 0,
        **settings,
    ):
        backend = diffusion.DiffusionBackend()
        target = types.SimpleNamespace(dtype = dtype, backend = "cuda", device = "cuda", ordinal = None)
        monkeypatch.setattr(backend, "_target_for_ordinal", lambda *_a: target)
        monkeypatch.setattr(backend, "_outgoing_host_mib", lambda: returns_mib)
        monkeypatch.setattr(backend, "_pipeline_planned_denoiser_scheme", lambda *_a, **_k: planned)
        monkeypatch.setattr(diffusion, "spill_capacity_mib", lambda: spill_mib)
        monkeypatch.setattr(diffusion_memory, "_host_ram_capacity_mib", lambda: ram_gib * 1024)
        monkeypatch.setattr(
            diffusion_memory,
            "_allocatable_host_memory_mib",
            lambda *_a: (ram_gib - used_gib) * 1024,
        )

        def sizes(repo, **_kwargs):
            looked.append(repo)
            size = diffusion_component_sizes.ComponentSize(
                "transformer", int(34.2 * GB), int(17.1 * GB), 0, ((stored, int(34.2 * GB)),)
            )
            return diffusion_component_sizes.ComponentSizes({"transformer": size})

        monkeypatch.setattr(diffusion_component_sizes, "component_sizes", sizes)
        monkeypatch.setattr(
            diffusion, "fp16_card_hosted_int8_plan_source", lambda *_a, **_k: "the hosted file"
        )
        monkeypatch.setattr(transformer_quant, "torch_is_rocm", lambda: False)
        monkeypatch.setattr(transformer_quant, "is_stubbed", lambda _name: False)
        monkeypatch.setattr(transformer_quant, "_capability", lambda _ordinal = None: (7, 5))
        return backend._pipeline_int8_ram_refusal(
            detect_family(base), {"repo_id": base, **settings}
        )

    of.looked = looked
    return of


def test_the_refusal_after_the_download_comes_before_it(pc):
    said = pc(16)
    assert "even the low-memory route needs about 18.9 GB" in said
    # The same rule decides once the files are here.
    after = small_host.decide_small_host(
        {
            "transformer": small_host.StoredComponent(
                "transformer", int(34.2 * GB) >> 20, "bfloat16"
            )
        },
        torch.float16,
        device = "cuda",
        host_total_mib = 16 * 1024,
        host_available_mib = 13 * 1024,
    )
    assert after.refuse == said


def test_what_loads_is_not_refused(pc):
    assert pc(24) is None
    assert pc.looked == []
    # Bfloat16 cards read the files as they are, Precision Off maps them, and a hosted INT8 file needs no conversion.
    assert pc(16, dtype = torch.bfloat16) is None
    assert pc(16, transformer_quant = "none") is None
    # The plan of a training asks about another load.
    assert pc(16, memory_verdict = False) is None
    assert pc(16, planned = "int8") is None
    assert pc(16, loras = [{"id": "x", "weight": 1.0}]) is None
    # Linux spills the converted weights to the disk.
    assert pc(16, spill_mib = 200 * 1024) is None
    assert pc.looked == []
    # Files stored in the card's own precision are not converted.
    assert pc(16, stored = "F16") is None
    assert pc.looked == [HIDREAM]


def test_ram_that_is_free_now_counts_and_ram_in_use_by_others_does_not_refuse(pc):
    assert pc(20, 10) is not None
    assert pc(20, 1) is None
    assert pc(20, 10, returns_mib = 9 * 1024) is None
    # 24 GB hold it once other programs are closed.
    assert pc(24, 12) is None


def test_ram_for_a_load():
    room = host_memory.ram_for_a_load_mib
    assert room(None) is None
    assert room(16384) == 13312 == room(16384, 8192)
    assert room(16384, 15000) == 15000
    assert room(16384, 40000) == 16384


@pytest.mark.parametrize(
    "base", ["Qwen/Qwen-Image-2.1", "black-forest-labs/FLUX.2-klein-4B", "Tongyi-MAI/Z-Image-Turbo"]
)
def test_a_card_that_reads_the_hosted_int8_file_is_not_refused(pc, base):
    assert pc(8, base = base) is None
    assert pc.looked == []
    # Speed off and low-memory mode convert the 16-bit files.
    assert pc(8, base = base, speed_mode = "off") is not None
    assert pc(8, base = base, memory_mode = "low_vram") is not None


def test_a_load_that_does_not_ask_the_rule_is_not_refused(pc, monkeypatch):
    monkeypatch.setenv(small_host.DOWNLOAD_FIRST_ENV, "0")
    assert pc(16) is None
