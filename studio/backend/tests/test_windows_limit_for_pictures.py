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
    from .test_staged_torchao_stream import _fake_card, host  # noqa: F401
except ImportError:
    import test_diffusion_pipeline_prequant as loads
    from test_diffusion_pipeline_prequant import fake_runtime  # noqa: F401
    from test_staged_torchao_stream import _fake_card, host  # noqa: F401

from core.inference import diffusion as dmod
from core.inference import diffusion_fast_load, diffusion_windows_room, llama_cpp
from core.inference import diffusion_memory as dm
from core.inference.diffusion import DiffusionBackend
from utils import host_memory

KLEIN = "black-forest-labs/FLUX.2-klein-4B"
ZIMAGE = "Tongyi-MAI/Z-Image-Turbo"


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
        monkeypatch.setattr(diffusion_windows_room.time, "sleep", lambda _s: None)

    return make


def _ask(
    monkeypatch,
    card_mib = 12_282,
    repo = KLEIN,
    gguf = None,
    **pick,
):
    fam = _fake_card(monkeypatch, repo, card_mib)
    return DiffusionBackend().precision_refusal_before_unload(
        fam,
        repo,
        kind = "gguf" if gguf else "pipeline",
        base_repo = None,
        gguf_filename = gguf,
        hf_token = None,
        **{"transformer_quant": None if gguf else "int8", **pick},
    )


def _load_time(
    monkeypatch,
    build = "int8",
    repo = KLEIN,
    notices = None,
    now = True,
    **pick,
):
    """The question right before the weights are read, or the one of the download window."""
    fam = _fake_card(monkeypatch, repo, 12_282)
    asked = {"repo_id": repo, "_pipeline_prequant_planned": build, **pick}
    return DiffusionBackend()._windows_limit(fam, "pipeline", asked, now = now, notices = notices)


@pytest.mark.parametrize("quant", ["int8", "auto", None])
def test_the_limit_that_ended_the_server_is_refused_before_the_download(pc, monkeypatch, quant):
    pc(16_000, pagefile = 5_648)
    assert _ask(monkeypatch, transformer_quant = quant) == (
        "FLUX.2 klein 4B in INT8 does not fit into the memory of this computer: it needs about 22.8 GB of RAM plus page "
        "file, which on Windows also back the memory of the graphics card. This computer has 15.6 GB of RAM and a page "
        "file of at most 5.5 GB. Enlarge the page file by at least 5 GB (Windows: Advanced system settings, "
        "Performance, Advanced, Virtual memory)."
    )


@pytest.mark.parametrize(
    "repo, card_mib, pick, ends",
    [
        (KLEIN, 8_188, {}, 21_648),
        ("unsloth/FLUX.2-klein-4B", 12_282, {}, 21_648),
        (KLEIN, 24_564, {}, 18_951),
        (KLEIN, 12_282, {"_pipeline_prequant_planned": None}, 24_355),
        # What the download window sends for "Full model, 16-bit".
        (KLEIN, 12_282, {"transformer_quant": "none", "text_encoder_quant": "none"}, 24_355),
        ("unsloth/FLUX.2-klein-4B-GGUF", 12_282, {"gguf": "flux-2-klein-4b-Q4_K_M.gguf"}, 18_914),
        (ZIMAGE, 12_282, {}, 18_780),
        ("unsloth/Z-Image-Turbo-GGUF", 12_282, {"gguf": "z-image-turbo-Q4_K_M.gguf"}, 17_591),
    ],
)
def test_each_measured_build_is_refused_up_to_the_limit_that_ended_it(
    pc, monkeypatch, repo, card_mib, pick, ends
):
    pc(ends)
    assert "of RAM and no page file" in _ask(monkeypatch, card_mib, repo, **pick)
    pc(ends + 1)
    assert _ask(monkeypatch, card_mib, repo, **pick) is None


@pytest.mark.parametrize(
    "repo, card_mib, pick",
    [
        ("black-forest-labs/FLUX.2-klein-9B", 12_282, {}),
        ("Qwen/Qwen-Image-2512", 12_282, {}),
        (KLEIN, 32_607, {}),
        (KLEIN, 24_564, {"_pipeline_prequant_planned": None}),
        ("unsloth/FLUX.2-klein-4B-GGUF", 12_282, {"gguf": "flux-2-klein-4b-Q2_K.gguf"}),
        (KLEIN, 12_282, {"memory_mode": "low_vram"}),
        (KLEIN, 12_282, {"cpu_offload": True}),
        (KLEIN, 12_282, {"text_encoder_quant": "int8"}),
        (KLEIN, 12_282, {"loras": [("a", 1.0)]}),
        (KLEIN, 12_282, {"transformer_prequant_path": "/my/file.safetensors"}),
    ],
)
def test_what_was_not_measured_is_not_refused(pc, monkeypatch, repo, card_mib, pick):
    pc(8_000)
    assert _ask(monkeypatch, card_mib, repo, **pick) is None


def test_nothing_is_refused_where_the_limit_is_higher_or_not_known(pc, monkeypatch):
    pc(16_000, pagefile = 1_000, growth = 6_748)  # a page file that still grows
    assert _ask(monkeypatch) is None
    pc(16_000, unread = True)
    assert _ask(monkeypatch) is None
    pc(16_000, platform = "linux")
    assert _ask(monkeypatch) is None
    pc(16_000)
    assert _ask(monkeypatch) is not None
    monkeypatch.setenv(dm.WINDOWS_COMMIT_BLOCKS_ENV, "0")
    assert _ask(monkeypatch) is None


def test_between_both_limits_the_download_only_says_it_may_not_fit(pc, monkeypatch):
    for room, said in ((21_648, 0), (21_649, 1), (23_366, 1), (23_367, 0)):
        pc(room)
        notices = []
        refusal = _load_time(monkeypatch, notices = notices, now = False)
        assert (refusal is None, len(notices)) == (room > 21_648, said)
        assert not said or notices[0].startswith("FLUX.2 klein 4B in INT8 may not fit into")


def test_a_card_that_reads_the_hosted_int8_file_is_held_to_the_limit_of_int8(pc, monkeypatch):
    pc(22_000)
    assert "klein 4B in 16 bits does not fit" in _load_time(monkeypatch, None)
    monkeypatch.setattr(DiffusionBackend, "_fp16_hosted_int8_source", lambda *_a: "the hosted file")
    assert _load_time(monkeypatch, None, now = False) is None
    pc(21_000)
    assert "klein 4B in INT8 does not fit" in _load_time(monkeypatch, None)


def test_a_pc_that_fails_both_checks_gets_one_reason(pc, monkeypatch):
    pc(8_000)
    both = {"transformer_quant": None, "speed_mode": "off"}
    assert _ask(monkeypatch, **both).count("does not fit into the memory") == 1
    ram = "Not enough system RAM"
    monkeypatch.setattr(DiffusionBackend, "_pipeline_int8_ram_refusal", lambda *_a: ram)
    assert _ask(monkeypatch, **both) == ram


def test_the_size_is_that_of_the_chosen_card(pc, monkeypatch):
    import contextlib
    from dataclasses import replace

    current = [0]

    @contextlib.contextmanager
    def chosen(ordinal):
        before, current[0] = current[0], ordinal or 0
        yield
        current[0] = before

    monkeypatch.setattr(dmod, "diffusion_device_scope", chosen)
    pc(21_000)
    fam = _fake_card(monkeypatch, KLEIN, 12_282)
    card = dmod.snapshot_device_memory(None)
    cards = (card, replace(card, total_mib = 24_564))
    monkeypatch.setattr(dmod, "snapshot_device_memory", lambda _target: cards[current[0]])
    asked = {"repo_id": KLEIN, "_pipeline_prequant_planned": "int8"}
    said = [
        DiffusionBackend()._windows_limit(fam, "pipeline", {**asked, "gpu_ordinal": n})
        for n in (0, 1)
    ]
    assert said[0] is not None and said[1] is None


def test_before_the_load_other_programs_count_too(pc, monkeypatch):
    pc(16_000, pagefile = 9_000, others = 6_000)
    assert _load_time(monkeypatch, now = False) is None
    said = _load_time(monkeypatch)
    assert "of which other programs hold 5.9 GB. Close other programs, or enlarge the page" in said
    # What Studio itself still holds is not asked for twice.
    pc(16_000, pagefile = 9_000, others = 1_600, own = 9_000)
    assert _load_time(monkeypatch) is None


@pytest.mark.parametrize(
    "build, others, smaller",
    [
        ("int8", 4_000, "or pick the GGUF build Q4_K_M and set Speed to Off."),
        ("int8", 6_000, None),
        ("int8", 6_500, "or pick the GGUF build Q4_K_M."),
        (None, 1_000, "or set Precision to INT8."),
        (None, 3_000, None),
    ],
)
def test_a_smaller_build_is_named_only_where_it_was_seen_to_draw(
    pc, monkeypatch, build, others, smaller
):
    from core.inference import mac_native_route as route

    pc(16_000, pagefile = 9_000, others = others)
    monkeypatch.setattr(route, "windows_engine_allowed", lambda: True)
    said = _load_time(monkeypatch, build)
    assert said.endswith(smaller or "Virtual memory).")
    monkeypatch.setattr(route, "windows_engine_allowed", lambda: False)
    assert not _load_time(monkeypatch, build).endswith("or pick the GGUF build Q4_K_M.")


def test_memory_of_a_model_that_just_left_is_not_taken_for_other_programs(pc, monkeypatch):
    pc(16_000, pagefile = 9_000, others = 9_000)
    assert _load_time(monkeypatch) is not None
    waits = []

    def given_back(_seconds):
        waits.append(1)
        if len(waits) == 3:
            pc(16_000, pagefile = 9_000, others = 1_000)

    monkeypatch.setattr(diffusion_windows_room.time, "sleep", given_back)
    assert _load_time(monkeypatch) is None and len(waits) == 3


def test_own_memory_counts_the_card_and_a_child_that_cannot_be_read_refuses_nothing(
    pc, monkeypatch
):
    import psutil

    real_own = diffusion_windows_room._own_mib

    def program(private, error = None):
        def memory_info():
            if error is not None:
                raise error
            return types.SimpleNamespace(rss = 1 << 20, private = private << 20)

        return types.SimpleNamespace(memory_info = memory_info, children = lambda recursive: kids)

    kids = [program(6_000), program(0, psutil.NoSuchProcess(2))]
    monkeypatch.setattr(psutil, "Process", lambda: program(2_500))
    assert real_own() == 8_500
    pc(16_000, pagefile = 9_000, others = 9_000)
    monkeypatch.setattr(diffusion_windows_room, "_own_mib", real_own)
    kids[:] = [program(0)]
    assert _load_time(monkeypatch) is not None
    kids[:] = [program(0, psutil.AccessDenied(2))]
    assert _load_time(monkeypatch) is None


def test_an_answer_that_fails_stops_no_load(pc, monkeypatch):
    pc(16_000)
    monkeypatch.setattr(diffusion_windows_room, "_own_mib", lambda: 1 / 0)
    assert _load_time(monkeypatch) is None


def test_the_load_asks_again_before_it_reads_the_weights(fake_runtime, monkeypatch):  # noqa: F811
    backend, spy = loads._load_backend(monkeypatch)
    monkeypatch.setattr(dmod, "torchao_offload_plan", lambda plan, _scheme, **_k: plan)
    asked = []

    def short(
        _self,
        fam,
        kind,
        kwargs,
        *,
        now = False,
        notices = None,
    ):
        asked.append((fam.name, kind, kwargs["_pipeline_prequant_planned"], now))
        return "too little"

    monkeypatch.setattr(DiffusionBackend, "_windows_limit", short)
    with pytest.raises(RuntimeError, match = "too little"):
        loads._load(backend, _pipeline_prequant_planned = "int8")
    assert asked == [("z-image", "pipeline", "int8", True)] and spy.seeds == []


KLEIN_GGUF = ("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf")
ZIMAGE_GGUF = ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf")


@pytest.fixture
def engine(monkeypatch):
    """Which engine the download window and the load take for a GGUF."""
    from core.inference import diffusion_engine_router as router
    from core.inference import mac_native_route as route

    for name in (
        "UNSLOTH_DIFFUSION_ENGINE",
        "UNSLOTH_DIFFUSION_SD_CPP",
        "UNSLOTH_DIFFUSION_SD_CPP_DEVICE",
        route.WINDOWS_NATIVE_WHEN_SHORT_ENV,
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(router, "native_binary_installed", lambda **_: True)

    def ask(
        pick = KLEIN_GGUF,
        card_mib = 12_282,
        memory = "discrete_vram",
        engine = None,
        **options,
    ):
        fam = _fake_card(monkeypatch, pick[0], card_mib)
        target = DiffusionBackend()._target_for_ordinal(fam, None)
        for module in (router, route):
            monkeypatch.setattr(module, "resolve_diffusion_device_target", lambda **_: target)
        card = dm.DeviceMemory("cuda", "cuda", memory, card_mib - 500, card_mib)
        monkeypatch.setattr(dm, "snapshot_device_memory", lambda _target: card)
        outgrows = route.gguf_outgrows_torch(fam, *pick, model_kind = "gguf", **options)
        return router.predict_engine(
            fam,
            model_kind = "gguf",
            gguf_filename = pick[1],
            engine = engine,
            outgrows_torch = outgrows,
        )

    return ask


@pytest.mark.parametrize(
    "pick, card_mib, fails",
    [
        (KLEIN_GGUF, 8_188, 22_626),
        (KLEIN_GGUF, 12_282, 22_626),
        (KLEIN_GGUF, 16_376, 22_626),
        (ZIMAGE_GGUF, 8_188, 17_600),
        (ZIMAGE_GGUF, 10_240, 17_600),
        (ZIMAGE_GGUF, 12_282, 19_091),
        (ZIMAGE_GGUF, 16_376, 19_091),
    ],
)
def test_a_gguf_that_draws_nothing_in_pytorch_takes_the_other_engine(
    pc, engine, pick, card_mib, fails
):
    for limit, takes in (
        (8_899, "diffusers"),
        (8_900, "sd_cpp"),
        (fails, "sd_cpp"),
        (fails + 1, "diffusers"),
    ):
        pc(limit, others = 0)
        assert engine(pick, card_mib) == takes, limit


def test_what_other_programs_hold_counts(pc, engine):
    pc(24_000, others = 1_300)
    assert engine() == "diffusers"
    pc(24_000, others = 1_400)
    assert engine() == "sd_cpp"


def test_a_page_file_that_can_grow_keeps_pytorch(pc, engine):
    pc(15_900, pagefile = 1_024, growth = 32_000)
    assert engine() == "diffusers"


def test_what_was_not_measured_keeps_pytorch(pc, engine, monkeypatch):
    pc(18_000)
    assert engine() == "sd_cpp"
    assert engine((KLEIN_GGUF[0], "flux-2-klein-4b-Q8_0.gguf")) == "diffusers"
    assert engine(card_mib = 24_564) == "diffusers"
    assert engine(memory = "unified") == "diffusers"
    assert engine(memory_picked = True) == "diffusers"
    assert engine(engine = "diffusers") == "diffusers"
    monkeypatch.setenv("UNSLOTH_DIFFUSION_WINDOWS_NATIVE_WHEN_SHORT", "0")
    assert engine() == "diffusers"
    monkeypatch.delenv("UNSLOTH_DIFFUSION_WINDOWS_NATIVE_WHEN_SHORT")
    pc(18_000, platform = "linux")
    assert engine() == "diffusers"


def test_without_the_engine_pytorch_still_gets_the_load(pc, engine, monkeypatch):
    from core.inference import diffusion_engine_router as router

    pc(20_000)
    monkeypatch.setattr(router, "native_binary_installed", lambda **_: False)
    monkeypatch.setattr(router, "_install_allowed", lambda: False)
    assert engine() == "diffusers"


def test_without_the_int8_file_pytorch_runs_the_gguf_itself(pc, engine, monkeypatch):
    from core.inference import diffusion as dmod

    monkeypatch.setattr(dmod, "_uncached_prequant_repo", lambda *_a, **_k: "a hosted repo")
    pc(20_914, others = 0)
    assert engine() == "diffusers"
    pc(18_914, others = 0)
    assert engine() == "sd_cpp"


def test_the_int8_file_does_not_replace_a_gguf_where_it_would_end_the_server(pc):
    for pick, takes in ((KLEIN_GGUF, 22_626), (ZIMAGE_GGUF, 21_134)):
        for limit, card, answer in (
            (takes, 8_188, True),
            (takes, 16_376, True),
            (takes + 1, 8_188, False),
            (takes, 24_564, False),
            (takes, None, False),
        ):
            pc(limit, others = 0)
            assert diffusion_windows_room.int8_is_too_big(*pick, card) is answer
        assert not diffusion_windows_room.int8_is_too_big(pick[0], "a-Q8_0.gguf", 8_188)
    pc(18_000, platform = "linux")
    assert not diffusion_windows_room.int8_is_too_big(*KLEIN_GGUF, 8_188)


def test_speed_off_keeps_pytorch_where_it_was_seen_to_draw(pc, engine):
    pc(20_914, others = 0)
    assert engine() == "sd_cpp"
    assert engine(speed_mode = "off") == "diffusers"
    pc(18_914, others = 0)
    assert engine(speed_mode = "off") == "sd_cpp"
