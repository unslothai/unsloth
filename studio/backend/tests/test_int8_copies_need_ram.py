# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen-Image's INT8 file keeps 27 GB in 16 bit. A 16 GB PC made 8-bit copies of them until Linux ended the server."""

from __future__ import annotations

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
@pytest.mark.parametrize("swap", [0, 2_048, 8_192])
def test_a_pc_with_too_little_ram_hears_it_before_the_download(pc, monkeypatch, quant, swap):
    pc(9_800, swap)
    said = _ask(monkeypatch, transformer_quant = quant)
    assert said == (
        "Qwen-Image in INT8 needs 10.3 GB of free system memory with this graphics card, and this computer has 9.6 GB. "
        "A GGUF build of the model needs less."
    )


def test_where_it_runs_nothing_is_said(pc, monkeypatch):
    pc(15_900)
    assert _ask(monkeypatch) is None
    pc(9_800, swap = 20_480)  # opened the file before too: slow, not ended
    assert _ask(monkeypatch) is None
    pc(9_800, platform = "win32")
    assert _ask(monkeypatch) is None
    pc(9_800)
    assert _ask(monkeypatch, card_mib = 48_000) is None  # the card holds the denoiser
    assert _ask(monkeypatch, repo = FLUX2) is None  # reads its file as it is
    assert _ask(monkeypatch, transformer_prequant_path = "/my/file.safetensors") is None
    assert _ask(monkeypatch) is not None


def test_the_switch_that_leaves_the_layers_in_the_file_is_not_refused(pc, monkeypatch):
    pc(9_800)
    monkeypatch.setenv(tq.INT8_TEXT_STREAM_ENV, "off")
    assert _ask(monkeypatch) is None


def test_the_load_asks_for_what_is_free_now(pc):
    need = tq.runtime_quant_ram_mib("qwen-image")
    pc(23_900, available = 9_000)
    assert dm.host_ram_short_of_mib(need) == 9_000 and dm.host_ram_short_of_mib(need, total = True) is None
    pc(23_900, available = need)
    assert dm.host_ram_short_of_mib(need) is None
    pc(23_900, available = 9_000, platform = "win32")
    assert dm.host_ram_short_of_mib(need) is None


def test_a_container_without_swap_does_not_count_the_swap_of_its_machine(pc, monkeypatch):
    pc(15_900, swap = 40_000)
    monkeypatch.setattr(host_memory, "cgroup_swap_allowance_bytes", lambda free, *a, **k: 0)
    assert dm.host_ram_short_of_mib(17_000, total = True) == 15_900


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
