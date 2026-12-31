# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows ended the whole server under a picture model that RAM plus page file could not hold, however it was streamed."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

try:
    from . import test_diffusion_pipeline_prequant as loads
    from .test_diffusion_pipeline_prequant import fake_runtime  # noqa: F401
    from .test_media_offers import card, h3_plans  # noqa: F401
    from .test_staged_torchao_stream import _fake_card, host  # noqa: F401
except ImportError:
    import test_diffusion_pipeline_prequant as loads
    from test_diffusion_pipeline_prequant import fake_runtime  # noqa: F401
    from test_media_offers import card, h3_plans  # noqa: F401
    from test_staged_torchao_stream import _fake_card, host  # noqa: F401

from core.inference import diffusion_fast_load, diffusion_windows_room, llama_cpp
from core.inference import diffusion as dmod
from core.inference import diffusion_memory as dm
from core.inference.diffusion import DiffusionBackend
from utils import host_memory

KLEIN = "black-forest-labs/FLUX.2-klein-4B"


@pytest.fixture
def pc(host, monkeypatch):  # noqa: F811
    """A PC with RAM, a page file that may grow, and what Studio and other programs hold."""
    monkeypatch.delenv(dm.WINDOWS_COMMIT_BLOCKS_ENV)

    def make(
        ram,
        pagefile = 0,
        growth = 0,
        others = 3_000,
        own = 2_700,
        unread = False,
        platform = "win32",
    ):
        host.update(platform = platform, total = ram, available = max(1_000, ram - others - own))
        total = ram + pagefile
        monkeypatch.setattr(dm.sys, "platform", platform)
        state = llama_cpp._WindowsPagefile("custom", growth, unread)
        for module, name, answer in (
            (host_memory, "windows_commit_mib", (total - others - own, total)),
            (llama_cpp, "_windows_pagefile_state", state),
            (llama_cpp, "_windows_total_ram_mib", ram),
            (diffusion_fast_load, "_commit_room_mib", total - others - own + growth),
            (diffusion_windows_room, "_own_mib", own),
        ):
            monkeypatch.setattr(module, name, lambda answer = answer: answer)

    return make


def _ask(
    monkeypatch,
    card_mib = 12_282,
    repo = KLEIN,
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


def _plan(monkeypatch, repo = KLEIN):
    fam = _fake_card(monkeypatch, repo, 12_282)
    backend = DiffusionBackend()
    plan = backend._seeded_pipeline_plan(
        "int8",
        backend._target_for_ordinal(fam, None),
        repo,
        fam,
        None,
        False,
        repo_id = repo,
        base_local_dir = None,
        fetch_base = None,
        device_memory_override = dm.DeviceMemory("cuda", "cuda", "discrete_vram", 11_782, 12_282),
    )
    return fam, plan


@pytest.mark.parametrize("quant", ["int8", "auto", None])
def test_the_limit_that_ended_the_server_is_refused_before_the_download(pc, monkeypatch, quant):
    pc(16_000, pagefile = 5_600)
    assert _ask(monkeypatch, transformer_quant = quant) == (
        "FLUX.2 Klein does not fit into the memory of this computer: it needs about 23.2 GB of RAM plus page file, which on Windows also back the memory "
        "of the graphics card. This computer has 15.6 GB of RAM and a page file of at most 5.5 GB. Enlarge the page file "
        "by at least 6 GB (Windows: Advanced system settings, Performance, Advanced, Virtual memory), or pick "
        "a smaller model."
    )


def test_only_measured_models_are_refused(pc, monkeypatch):
    pc(32_000)
    said = _ask(monkeypatch, repo = "black-forest-labs/FLUX.2-klein-9B")
    assert "This computer has 31.2 GB of RAM and no page file. Enlarge" in said
    # Most of its INT8 file stays on the disk.
    assert _ask(monkeypatch, repo = "Qwen/Qwen-Image-2512") is None


def test_nothing_is_refused_where_a_picture_was_drawn_or_the_limit_is_not_known(pc, monkeypatch):
    pc(16_000, pagefile = 7_748)
    assert _ask(monkeypatch) is None
    pc(16_000, pagefile = 1_000, growth = 6_748)  # a page file that still grows
    assert _ask(monkeypatch) is None
    pc(16_000, unread = True)
    assert _ask(monkeypatch) is None
    pc(16_000, platform = "linux")
    assert _ask(monkeypatch) is None
    pc(16_000)
    assert _ask(monkeypatch, card_mib = 48_000) is None  # was not measured
    assert _ask(monkeypatch) is not None
    monkeypatch.setenv(dm.WINDOWS_COMMIT_BLOCKS_ENV, "0")
    assert _ask(monkeypatch) is None


def test_between_both_limits_the_download_only_says_it_may_not_fit(pc, monkeypatch):
    pc(16_000, pagefile = 6_500)
    fam, plan = _plan(monkeypatch)
    assert diffusion_windows_room.refusal(fam, plan) is None
    assert diffusion_windows_room.notice(fam, plan).startswith("FLUX.2 Klein may not fit: ")
    pc(16_000, pagefile = 8_000)
    assert diffusion_windows_room.notice(fam, plan) is None


def test_before_the_load_other_programs_count_too(pc, monkeypatch):
    pc(16_000, pagefile = 9_000, others = 6_000)
    fam, plan = _plan(monkeypatch)
    assert diffusion_windows_room.refusal(fam, plan) is None
    with pytest.raises(
        RuntimeError, match = "other programs hold 5.9 GB. Close other programs, or enlarge"
    ):
        diffusion_windows_room.refuse_below_windows_limit(fam, plan)
    # What Studio itself still holds is not asked for twice.
    pc(16_000, pagefile = 9_000, others = 2_000, own = 9_000)
    diffusion_windows_room.refuse_below_windows_limit(fam, plan)


def test_an_answer_that_fails_stops_no_load(pc, monkeypatch):
    pc(16_000)
    fam, plan = _plan(monkeypatch)
    monkeypatch.setattr(diffusion_windows_room, "_own_mib", lambda: 1 / 0)
    diffusion_windows_room.refuse_below_windows_limit(fam, plan)


def test_the_load_asks_again_before_it_reads_the_weights(fake_runtime, monkeypatch):  # noqa: F811
    backend, spy = loads._load_backend(monkeypatch, offload = "group")
    monkeypatch.setattr(dmod, "torchao_offload_plan", lambda plan, _scheme, **_k: plan)
    asked = []

    def refuse(fam, _plan):
        asked.append(fam.name)
        raise RuntimeError("too little")

    monkeypatch.setattr(dmod, "refuse_below_windows_limit", refuse)
    with pytest.raises(RuntimeError, match = "too little"):
        loads._load(backend, _pipeline_prequant_planned = "int8")
    assert asked == ["z-image"] and spy.seeds == []


def test_the_offers_lead_with_the_gguf_where_the_first_build_is_refused(pc, card):  # noqa: F811
    models = ("black-forest-labs/flux.2-klein-4b", "tongyi-mai/z-image-turbo")

    def first():
        offers = card((8, 6), gib = 12)
        return [offers[model][0][0] for model in models]

    pc(130_000)
    assert first() == ["fast_fp8", "fast_fp8"]
    pc(16_000, unread = True)
    assert first() == ["fast_fp8", "fast_fp8"]
    pc(16_000)
    assert first() == ["gguf", "fast_fp8"]  # Z-Image was not measured
