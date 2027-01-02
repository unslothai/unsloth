# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pictures on a DGX Spark without a CUDA PyTorch: nvidia-smi answers "[N/A]" for the memory, which is the RAM."""

import sys
from types import SimpleNamespace

import pytest

from core.inference import diffusion_memory as dm
from core.inference import sd_cpp_args as args_mod
from core.inference import sd_cpp_backend as bk
from core.inference import torch_free
from core.inference.llama_cpp import LlamaCppBackend
from utils import tegra
from utils.hardware import nvidia

GIB = 1 << 30
ON_THE_CARD = ("--diffusion-fa", "--vae-tiling", "--vae-tile-size", "1024")
ON_THE_PROCESSOR = (
    "--offload-to-cpu",
    "--clip-on-cpu",
    "--vae-on-cpu",
    "--diffusion-fa",
    "--vae-tiling",
)


@pytest.fixture(params = ["absent", "cpu"])
def place(request, monkeypatch, tmp_path):
    """(flags with the weights in RAM, flags with the model kept on the card or None): only the answers of nvidia-smi,
    the driver and the RAM are stand-ins."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_HOST_RAM_LIMIT_MIB", raising = False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(tegra, "is_tegra", lambda: False)
    monkeypatch.setattr(dm, "_windows_commit_headroom_mib", lambda: None)
    monkeypatch.setattr(args_mod, "sd_cpp_vae_tile_size_in_pixels", lambda _binary: True)
    monkeypatch.setattr(args_mod, "whole_vae_tiles", lambda *a, **k: ())
    monkeypatch.setattr(bk, "_cpu_vae_tile_size", lambda *a, **k: None)
    if request.param == "absent":
        monkeypatch.setitem(sys.modules, "torch", None)
        monkeypatch.setattr(torch_free, "_torch_spec", lambda: None)
    else:
        torch = pytest.importorskip("torch")
        if torch.version.cuda or getattr(torch.version, "hip", None):
            pytest.skip("needs a PyTorch without CUDA")
    sizes = {"diffusion_model": 6.5, "vae": 0.16, "llm": 7.5}
    files = SimpleNamespace(**dict.fromkeys((*bk._VIDEO_ONLY_FIELDS, "llm_vision")))
    for field in sizes:
        setattr(files, field, field)
    from core.inference import sd_cpp_multigpu

    monkeypatch.setattr(
        sd_cpp_multigpu, "file_mib", lambda path: int(sizes.get(path, 0) * 1024) if path else 0
    )

    def run(
        ram_gib,
        free_gib,
        smi,
        integrated = True,
    ):
        for cache in ("_INTEGRATED_CUDA_IDS", "_INTEGRATED_CUDA_POOL_MIB"):
            monkeypatch.setattr(LlamaCppBackend, cache, {})
        answers = {"index": "0", "name": "NVIDIA GB10", "uuid": "GPU-x", **smi}
        monkeypatch.setattr(
            nvidia,
            "query_rows",
            lambda fields, **_k: [[answers.get(f.strip(), "[N/A]") for f in fields.split(",")]],
        )
        monkeypatch.setattr(
            nvidia,
            "get_cuda_device_info",
            lambda: [("0000:0f:00.0", integrated, ram_gib * GIB, "NVIDIA GB10")],
        )
        monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: ram_gib * 1024)
        monkeypatch.setattr(dm, "_allocatable_host_memory_mib", lambda *_a: free_gib * 1024)
        flags = tuple(
            bk._offload_vae_flags(
                bk.OFFLOAD_MODEL, files, "sd-server", "cuda", None, family = "qwen-image-2.1"
            )
        )
        kept = bk._cuda_resident_flags(flags, files, "sd-server", "qwen-image-2.1", None)
        return flags, kept

    return run


def test_a_spark_draws_and_decodes_on_its_card_and_keeps_the_model_there(place):
    assert place(120, 110, {}) == (("--offload-to-cpu", *ON_THE_CARD), ON_THE_CARD)


def test_the_weights_in_ram_count_against_the_same_memory(place):
    # 16 GB hold the model once; beside the weights in RAM nothing is left for the card.
    assert place(120, 16, {}) == (ON_THE_PROCESSOR, None)
    flags, kept = place(120, 40, {})
    assert "--vae-on-cpu" not in flags and kept == ON_THE_CARD


def test_another_card_without_a_reading_stays_as_it_was(place):
    assert place(64, 60, {}, integrated = False) == (ON_THE_PROCESSOR, None)


def test_a_shared_card_that_nvidia_smi_gives_a_size_is_judged_by_it(place):
    # RTX Spark in WSL2: 64,000 MiB of its own beside 31 GB of RAM.
    smi = {"name": "NVIDIA RTX Spark N1X", "memory.total": "64000", "memory.used": "1126"}
    flags, kept = place(31, 18, smi)
    assert "--vae-on-cpu" not in flags and "--clip-on-cpu" not in flags
    assert (flags, kept) == place(31, 18, smi, integrated = False)


def test_a_card_with_its_own_memory_is_judged_by_that(place):
    smi = {"name": "NVIDIA GeForce RTX 3060", "memory.total": "12288", "memory.used": "500"}
    flags, kept = place(64, 60, smi, integrated = False)
    assert flags == ("--offload-to-cpu", *ON_THE_CARD) and kept is None
