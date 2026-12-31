# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen-Image's INT8 file keeps 27 GB in 16 bit. A 16 GB PC made 8-bit copies of them until Linux ended the server."""

from __future__ import annotations

import dataclasses
import types

import pytest

torch = pytest.importorskip("torch")

try:
    from .test_staged_torchao_stream import _fake_card, host  # noqa: F401
except ImportError:
    from test_staged_torchao_stream import _fake_card, host  # noqa: F401

import psutil
from core.inference import diffusion_memory as dm
from core.inference import diffusion_transformer_quant as tq
from core.inference.diffusion import DiffusionBackend
from core.inference.diffusion_families import detect_family
from utils import host_memory

QWEN = "Qwen/Qwen-Image-2512"
FLUX2 = "black-forest-labs/FLUX.2-dev"


@pytest.fixture
def pc(host, monkeypatch):  # noqa: F811
    def make(
        total,
        swap = 0,
        platform = "linux",
        available = None,
    ):
        host.update(platform = platform, total = total, available = available or total - 1_500)
        monkeypatch.setattr(dm.sys, "platform", platform)
        monkeypatch.setattr(
            psutil,
            "swap_memory",
            lambda: types.SimpleNamespace(total = swap << 20, free = swap << 20),
        )
        monkeypatch.setattr(host_memory, "cgroup_swap_allowance_bytes", lambda free, *a, **k: free)

    monkeypatch.setattr(dm, "_pin_available_mib", lambda free: free)
    return make


def _ask(
    monkeypatch,
    repo = QWEN,
    card_mib = 12_282,
    **pick,
):
    fam = _fake_card(monkeypatch, repo, card_mib)
    return DiffusionBackend().precision_refusal_before_unload(
        fam,
        repo,
        kind = "pipeline",
        base_repo = None,
        gguf_filename = None,
        hf_token = None,
        **{"transformer_quant": "int8", **pick},
    )


@pytest.mark.parametrize("quant", ["int8", "auto", None])
def test_a_pc_with_too_little_ram_hears_it_before_the_download(pc, monkeypatch, quant):
    pc(8_000, swap = 1_800)
    said = _ask(monkeypatch, transformer_quant = quant)
    assert said == (
        "Qwen-Image in INT8 needs 10.3 GB of free system memory with this graphics card, and this computer has 9.6 GB with swap. "
        "A GGUF build of the model needs less."
    )


def test_where_it_runs_nothing_is_said(pc, monkeypatch):
    pc(15_900)
    assert _ask(monkeypatch) is None
    pc(8_000, swap = 8_192)  # slow, not ended
    assert _ask(monkeypatch) is None
    pc(9_800, platform = "win32")
    assert _ask(monkeypatch) is None
    pc(9_800)
    assert _ask(monkeypatch, card_mib = 48_000) is None  # the card holds the denoiser
    assert _ask(monkeypatch, repo = FLUX2) is None  # reads its file as it is
    assert _ask(monkeypatch, transformer_prequant_path = "/my/file.safetensors") is None
    assert _ask(monkeypatch) is not None


@pytest.mark.parametrize("quant", ["int8", "fp8"])
def test_only_int8_chosen_for_a_gguf_makes_the_copies(pc, monkeypatch, quant):
    from core.inference import diffusion as dmod
    from core.inference.diffusion_auto_policy import estimate_dense_quant

    pc(9_800)
    fam = _fake_card(monkeypatch, QWEN, 12_282)
    monkeypatch.setattr(dm, "snapshot_device_memory", dmod.snapshot_device_memory)
    monkeypatch.setattr(
        dmod,
        "resolve_dense_quant_candidate",
        lambda **k: estimate_dense_quant(
            fam, k["requested"], base_repo = QWEN, prequant_available = True
        ),
    )
    for name, value in {
        "_hosted_prequant_reachable": True,
        "_gguf_offload_prequant_placement": ("cpu", None),
    }.items():
        monkeypatch.setattr(DiffusionBackend, name, lambda *a, _value = value, **k: _value)
    said = DiffusionBackend().precision_refusal_before_unload(
        fam,
        "unsloth/Qwen-Image-2512-GGUF",
        kind = "gguf",
        base_repo = QWEN,
        gguf_filename = "qwen-image-2512-Q4_K_M.gguf",
        hf_token = None,
        transformer_quant = quant,
    )
    assert bool(said) is (quant == "int8")
    assert said is None or said.endswith("Set Precision to Off to run the GGUF as it is.")


def test_the_card_that_is_asked_for_decides(pc, monkeypatch):
    from core.inference import diffusion as dmod

    pc(9_800)
    fam = _fake_card(monkeypatch, QWEN, 12_282)
    cards = {None: 12_282, 0: 12_282, 1: 48_000}

    target = DiffusionBackend()._target_for_ordinal(fam, None)

    def target_for(_self, _fam, ordinal):
        return dataclasses.replace(target, ordinal = ordinal)

    def memory(target):
        mib = cards[getattr(target, "ordinal", None)]
        return dm.DeviceMemory("cuda", "cuda", "discrete_vram", mib - 500, mib)

    monkeypatch.setattr(DiffusionBackend, "_target_for_ordinal", target_for)
    monkeypatch.setattr(dmod, "snapshot_device_memory", memory)

    def ask(ordinal):
        return DiffusionBackend().precision_refusal_before_unload(
            fam,
            QWEN,
            kind = "pipeline",
            base_repo = None,
            gguf_filename = None,
            hf_token = None,
            transformer_quant = "int8",
            gpu_ordinal = ordinal,
        )

    assert ask(0) and ask(1) is None


def test_the_switch_that_leaves_the_layers_in_the_file_is_not_refused(pc, monkeypatch):
    pc(9_800)
    monkeypatch.setenv(tq.INT8_TEXT_STREAM_ENV, "off")
    assert _ask(monkeypatch) is None


def test_the_room_is_free_ram_and_free_swap(pc, monkeypatch):
    pc(23_900, swap = 2_000, available = 9_000)
    assert dm.linux_host_room_mib() == (9_000, 2_000)
    assert dm.linux_host_room_mib(total = True) == (23_900, 2_000)
    # A container without swap does not get the swap of its machine.
    monkeypatch.setattr(host_memory, "cgroup_swap_allowance_bytes", lambda free, *a, **k: 0)
    assert dm.linux_host_room_mib() == (9_000, 0)
    monkeypatch.setattr(dm, "_allocatable_host_memory_mib", lambda: None)
    assert dm.linux_host_room_mib() is None
    pc(23_900, platform = "win32")
    assert dm.linux_host_room_mib() is None


def test_the_number_is_what_the_real_model_needs():
    diffusers = pytest.importorskip("diffusers")
    pytest.importorskip("torchao")
    with torch.device("meta"):
        model = diffusers.QwenImageTransformer2DModel().to(torch.bfloat16)
    baked = list(tq.exclude_tokens_for_scheme("int8", "qwen-image", baked = True))
    with tq.int8_text_stream_scope(True):
        copies, modulation = tq._runtime_quant_copies_mib(
            model, "int8", "qwen-image", baked, device = "meta"
        )
    assert modulation == 6_480
    assert copies == detect_family(QWEN).profile.int8_ram_copies_mib
    assert tq.runtime_quant_ram_mib("qwen-image") == copies + tq._RUNTIME_QUANT_RESERVE_MIB
