# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An open Images or Video page on a Radeon runs the start checks the next load would pay for."""

from __future__ import annotations

import sys
import threading
import time
import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import page_checks_ahead as ahead
from core.inference import page_read_ahead


@pytest.fixture
def radeon(monkeypatch):
    calls: list = []
    monkeypatch.delenv(ahead.ENV, raising = False)
    monkeypatch.setattr(sys, "platform", "win32" if sys.platform == "win32" else "linux")
    monkeypatch.setattr(ahead, "_started", set())
    monkeypatch.setattr(ahead, "_is_radeon", lambda: True)
    monkeypatch.setattr(ahead, "_shares_the_pc_memory", lambda index: True)
    monkeypatch.setattr(page_read_ahead, "_busy", lambda: "")
    monkeypatch.setattr(page_read_ahead, "last_speed_off", lambda account = None: False)
    monkeypatch.setattr(
        page_read_ahead, "last_needed_no_checks", lambda account = None: False, raising = False
    )
    target = types.SimpleNamespace(device = "cuda", ordinal = 0, dtype = torch.bfloat16)
    monkeypatch.setattr(ahead, "_int8_card", lambda: target)
    from core.inference import (
        diffusion_attention,
        diffusion_bg_compile,
        diffusion_int8_gemm,
        diffusion_native_w8a8_rdna,
        diffusion_rocm_compile,
    )

    monkeypatch.setattr(diffusion_bg_compile, "start_triton_key", lambda logger = None: False)
    monkeypatch.setattr(diffusion_native_w8a8_rdna, "first_start", lambda device = None: True)
    monkeypatch.setitem(sys.modules, "bitsandbytes", types.ModuleType("bitsandbytes"))
    monkeypatch.setattr(
        diffusion_int8_gemm,
        "start_early_probe_prewarm",
        lambda index, **kw: calls.append("int8"),
    )
    monkeypatch.setattr(diffusion_int8_gemm, "_EARLY_AHEAD", set())
    monkeypatch.setattr(
        diffusion_attention,
        "rocm_sdpa_answer_ahead",
        lambda device, dtype: calls.append((device, dtype)),
    )
    monkeypatch.setattr(
        diffusion_rocm_compile,
        "rocm_block_compile_probe",
        lambda index: calls.append(("compile", index)),
    )
    return calls


def _settle():
    for thread in threading.enumerate():
        if thread.name == "unsloth-page-attention-check":
            thread.join(10)


def test_all_three_checks_run_once(radeon):
    finish = ahead.start_checks()
    _settle()
    assert sorted(map(str, radeon)) == sorted(map(str, ["int8", ("cuda:0", torch.bfloat16)]))
    finish()
    assert radeon[-1] == ("compile", 0)
    assert ahead.start_checks() is None


@pytest.mark.parametrize("case", ["shared memory", "own memory", "a load waits"])
def test_no_check_starts_before_the_bitsandbytes_library_is_loaded(
    radeon, monkeypatch, tmp_path, case
):
    # the real load_card_libraries, against a slow stand-in for the package
    monkeypatch.setattr(ahead, "_test_order", radeon, raising = False)
    (tmp_path / "bitsandbytes.py").write_text(
        "import time\n"
        "from core.inference import page_checks_ahead as ahead\n"
        "time.sleep(0.2)\n"
        "ahead._test_order.append('library')\n",
        encoding = "utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in [n for n in sys.modules if n.split(".")[0] == "bitsandbytes"]:
        monkeypatch.delitem(sys.modules, name)
    # Windows: Unsloth's stand-in answers for bitsandbytes before any folder is searched.
    finders = [f for f in sys.meta_path if not getattr(f, "_unsloth_bnb_shim", False)]
    monkeypatch.setattr(sys, "meta_path", finders)
    monkeypatch.setattr(ahead, "_shares_the_pc_memory", lambda index: case != "own memory")
    try:
        finish = ahead.start_checks(stop = lambda: case == "a load waits")
        _settle()
        if finish is not None:
            finish()
    finally:
        sys.modules.pop("bitsandbytes", None)
    assert radeon[0] == "library" and radeon.count("library") == 1
    assert len(radeon) == (4 if case == "shared memory" else 2)


def test_a_load_that_began_keeps_its_own_checks(radeon):
    begun = []
    finish = ahead.start_checks(stop = lambda: bool(begun))
    begun.append(1)
    finish()
    assert ("compile", 0) not in radeon


def test_a_load_in_the_first_moment_still_gets_the_attention_answer_early(radeon):
    assert ahead.start_checks(stop = lambda: True) is None
    _settle()
    assert radeon == [("cuda:0", torch.bfloat16)]


@pytest.mark.parametrize("why", ["switch", "no radeon", "busy", "speed off", "no int8 model"])
def test_skipped(radeon, monkeypatch, why):
    if why == "switch":
        monkeypatch.setenv(ahead.ENV, "0")
    elif why == "no radeon":
        monkeypatch.setattr(ahead, "_is_radeon", lambda: False)
    elif why == "busy":
        monkeypatch.setattr(page_read_ahead, "_busy", lambda: "chat needs the PC")
    elif why == "speed off":
        monkeypatch.setattr(page_read_ahead, "last_speed_off", lambda account = None: True)
    else:
        monkeypatch.setattr(ahead, "_int8_card", lambda: None)
    assert ahead.start_checks() is None
    _settle()
    assert radeon == []


@pytest.mark.parametrize("own_memory", [True, False])
@pytest.mark.parametrize("a_load_waits", [True, False])
def test_the_page_reads_tritons_files_for_the_key(radeon, monkeypatch, own_memory, a_load_waits):
    from core.inference import diffusion_bg_compile as bg

    monkeypatch.setattr(ahead, "_shares_the_pc_memory", lambda index: not own_memory)
    monkeypatch.setattr(bg, "start_triton_key", lambda logger = None: radeon.append("key"))
    ahead.start_checks(stop = lambda: a_load_waits)
    _settle()
    assert radeon[0] == "key" and radeon.count("key") == 1


def test_a_failing_check_never_reaches_the_page(radeon, monkeypatch):
    def boom():
        raise RuntimeError("x")

    monkeypatch.setattr(ahead, "_int8_card", boom)
    assert ahead.start_checks() is None


def test_a_load_waits_for_running_attention_children(monkeypatch):
    from core.inference import diffusion_attention as attn

    runs = []
    monkeypatch.setattr(attn, "_SDPA_CHILD_TURNS", {})
    stored: dict = {}

    def answer(device, dtype):
        if stored:
            return stored["a"]
        runs.append(device)
        time.sleep(0.2)
        stored["a"] = ("math", "flash")
        return stored["a"]

    monkeypatch.setattr(attn, "_rocm_sdpa_children_answer", answer)
    page = threading.Thread(target = attn.rocm_sdpa_answer_ahead, args = ("cuda:0", torch.bfloat16))
    page.start()
    time.sleep(0.05)
    assert attn._rocm_sdpa_children_stored("cuda:0", torch.bfloat16) == ("math", "flash")
    page.join()
    assert runs == ["cuda:0"]


def test_a_load_does_not_repeat_children_that_gave_no_answer(monkeypatch):
    from core.inference import diffusion_attention as attn

    runs = []
    monkeypatch.setattr(attn, "_SDPA_CHILD_TURNS", {})
    began, hang = threading.Event(), threading.Event()

    def answer(device, dtype):
        runs.append(device)
        began.set()
        hang.wait(10)
        return ()

    monkeypatch.setattr(attn, "_rocm_sdpa_children_answer", answer)
    page = threading.Thread(target = attn.rocm_sdpa_answer_ahead, args = ("cuda:0", torch.bfloat16))
    page.start()
    began.wait(10)
    threading.Timer(0.2, hang.set).start()
    assert attn._rocm_sdpa_children_stored("cuda:0", torch.bfloat16) == ()
    page.join()
    assert runs == ["cuda:0"]
    attn._rocm_sdpa_children_stored("cuda:0", torch.bfloat16)
    assert len(runs) == 2


@pytest.mark.parametrize("page_done", [True, False])
def test_the_load_adds_its_attention_builds_once(monkeypatch, page_done):
    from core.inference import diffusion_int8_attention, diffusion_native_w8a8_rdna
    from core.inference import diffusion_int8_gemm as gemm

    built = []
    release = threading.Event()
    earlier = threading.Thread(target = release.wait, args = (10,), daemon = True)
    earlier.start()
    monkeypatch.setattr(diffusion_native_w8a8_rdna, "rdna_triton_disabled", lambda: False)
    monkeypatch.setattr(
        diffusion_int8_attention, "prebuild_check_kernels", lambda *a: built.append(a[:3])
    )
    monkeypatch.setattr(gemm, "_EARLY_PREWARM", {} if page_done else {0: earlier})
    monkeypatch.setattr(gemm, "_EARLY_DONE", {0: ("rdna_parity",)} if page_done else {})
    monkeypatch.setattr(gemm, "_EARLY_STOP", {})
    monkeypatch.setattr(gemm, "_EARLY_AHEAD", {0})
    assert gemm._start_rdna_parity_prewarm(0, (32, 128))
    assert not gemm._start_rdna_parity_prewarm(0, (32, 128))
    thread = gemm._EARLY_PREWARM[0]
    if not page_done:
        thread.join(0.1)
        assert thread.is_alive()
    release.set()
    thread.join(10)
    assert not thread.is_alive() and built == [(0, 32, 128)]


def test_the_page_starts_the_checks_before_its_imports_and_ends_them_after(monkeypatch):
    from core.inference import diffusion_rocm_miopen_db
    from utils import host_memory, torch_warmup

    order: list = []
    monkeypatch.setattr(torch_warmup, "_media_load_started", False)
    monkeypatch.setattr(torch_warmup, "_media_stack_installed", lambda: True)
    monkeypatch.setattr(torch_warmup, "_a_local_model_would_load_through_diffusers", lambda: True)
    monkeypatch.setattr(torch_warmup, "join_background_warm", lambda timeout = None: True)
    monkeypatch.setattr(torch_warmup, "gate_torch_stack_import", lambda reason, log = None: True)
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: 32768)
    monkeypatch.setattr(page_read_ahead, "last_speed_off", lambda account = None: False)
    monkeypatch.setattr(diffusion_rocm_miopen_db, "warm_ahead", lambda **kw: order.append("conv"))
    monkeypatch.setattr(
        torch_warmup,
        "prewarm_diffusers_if_image_models_exist",
        lambda **kw: order.append("imports"),
    )

    def start(log, stop):
        order.append("start")
        return lambda: order.append("finish")

    monkeypatch.setattr(ahead, "start_checks", start)
    torch_warmup._warm_media_page()
    assert order == ["start", "imports", "conv", "finish"]


@pytest.mark.parametrize("radeon_here", [True, False])
def test_a_load_that_waits_for_the_page_gets_the_attention_check_on_a_radeon_only(
    monkeypatch, radeon_here
):
    from utils import host_memory, torch_warmup

    order: list = []
    monkeypatch.setattr(torch_warmup, "_media_load_started", True)
    monkeypatch.setattr(torch_warmup, "_media_stack_installed", lambda: True)
    monkeypatch.setattr(torch_warmup, "_a_local_model_would_load_through_diffusers", lambda: True)
    monkeypatch.setattr(torch_warmup, "join_background_warm", lambda timeout = None: True)
    monkeypatch.setattr(
        torch_warmup,
        "gate_torch_stack_import",
        lambda reason, log = None: order.append("gate") or True,
    )
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: 32768)
    monkeypatch.setattr(
        torch_warmup,
        "prewarm_diffusers_if_image_models_exist",
        lambda **kw: order.append("imports"),
    )
    monkeypatch.setattr(ahead, "radeon_loaded", lambda: radeon_here)
    monkeypatch.setattr(ahead, "start_checks", lambda log, stop: order.append(("checks", stop())))
    torch_warmup._warm_media_page()
    assert order == (["gate", ("checks", True)] if radeon_here else [])


def test_radeon_loaded_reads_the_torch_that_is_in(monkeypatch):
    monkeypatch.delenv(ahead.ENV, raising = False)
    monkeypatch.setattr(sys, "platform", "win32" if sys.platform == "win32" else "linux")
    version = types.SimpleNamespace(hip = "7.14", cuda = None)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(version = version, __version__ = "2.11.0+rocm7.14.0"),
    )
    assert ahead.radeon_loaded()
    monkeypatch.setenv(ahead.ENV, "0")
    assert not ahead.radeon_loaded()
    monkeypatch.delenv(ahead.ENV)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(
            version = types.SimpleNamespace(hip = None, cuda = "13.0"), __version__ = "2.11.0+cu130"
        ),
    )
    assert not ahead.radeon_loaded()


def test_a_card_with_its_own_memory_gets_the_attention_check_alone(radeon, monkeypatch):
    monkeypatch.setattr(ahead, "_shares_the_pc_memory", lambda index: False)
    assert ahead.start_checks() is None
    _settle()
    assert radeon == [("cuda:0", torch.bfloat16)]


def test_chat_that_begins_meanwhile_ends_the_checks(radeon, monkeypatch):
    from core.inference import diffusion_int8_gemm as gemm

    busy = [""]
    monkeypatch.setattr(page_read_ahead, "_busy", lambda: busy[0])
    monkeypatch.setattr(ahead, "_WATCH_S", 0.01)
    stopped = threading.Event()
    builds = threading.Thread(target = stopped.wait, args = (10,), daemon = True)

    def start(index, **kw):
        builds.start()
        gemm._EARLY_PREWARM[index] = builds
        gemm._EARLY_STOP[index] = stopped
        return True

    monkeypatch.setattr(gemm, "_EARLY_PREWARM", {})
    monkeypatch.setattr(gemm, "_EARLY_STOP", {})
    monkeypatch.setattr(gemm, "start_early_probe_prewarm", start)
    finish = ahead.start_checks()
    time.sleep(0.05)
    assert not stopped.is_set()
    busy[0] = "chat needs the PC"
    assert stopped.wait(5)
    for thread in threading.enumerate():
        if thread.name == "unsloth-page-checks-watch":
            thread.join(10)
    assert gemm._EARLY_PREWARM == {}  # a later load starts its own
    finish()
    assert ("compile", 0) not in radeon


def test_an_answering_chat_counts_as_busy(monkeypatch):
    from state import active_generations

    monkeypatch.setattr(page_read_ahead, "_training_needs_the_pc", lambda: False)
    monkeypatch.setattr(active_generations, "count", lambda *a, **kw: 0)
    before = ahead._busy()
    monkeypatch.setattr(active_generations, "count", lambda *a, **kw: 1)
    assert not before and ahead._busy()


def test_after_a_16_bit_model_the_page_checks_only_what_it_reads(radeon, monkeypatch):
    monkeypatch.setattr(page_read_ahead, "last_needed_no_checks", lambda account = None: True)
    assert ahead.start_checks() is None
    _settle()
    assert radeon == [("cuda:0", torch.bfloat16)]


def test_a_load_waits_for_the_compile_check(radeon, monkeypatch):
    """A compile saves and restores the default dtype, which from_pretrained changes process-wide."""
    from core.inference import diffusion_rocm_compile

    on = []
    monkeypatch.setattr(
        diffusion_rocm_compile,
        "rocm_block_compile_probe",
        lambda index: on.append(threading.current_thread()),
    )
    ahead.start_checks()()
    assert on == [threading.current_thread()]
