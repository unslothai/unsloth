# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An automatic image / video load picks its card before the loaded model leaves. Counted as used, the model on its way
out sent the next one to the other card: on a 24 GB + 12 GB PC every second model ran on the 12 GB card."""

from __future__ import annotations

import asyncio
import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_device as dd  # noqa: E402
from core.inference import gpu_arbiter as arb  # noqa: E402
from core.inference import gpu_residency as residency  # noqa: E402
from utils.hardware import hardware as hw  # noqa: E402

GIB = 1024**3
BIG, SMALL = 0, 1


@pytest.fixture
def pc(monkeypatch):
    """An RTX 3090 (card 0) and an RTX 3060 (card 1), both Ampere; ``used`` is what nvidia-smi reports in GiB."""
    from routes import inference as routes
    from utils.hardware import nvidia

    host = types.SimpleNamespace(
        used = [0.4, 0.3], total = [24.0, 12.0], torch = [0, 0], llama = None, engines = {}, mode = "off"
    )
    patch = monkeypatch.setattr

    def rows(_spec = None):
        devices = [
            {"index": i, "vram_total_gb": t, "vram_used_gb": u}
            for i, (t, u) in enumerate(zip(host.total, host.used))
        ]
        return {"available": True, "devices": devices}

    def target(*, ordinal = None):
        return dd.DiffusionDeviceTarget(
            device = "cuda",
            dtype = torch.bfloat16,
            backend = "cuda",
            vendor = "nvidia",
            supports_model_cpu_offload = True,
            supports_default_torch_compile = True,
            supports_pinned_transfer = True,
            ordinal = ordinal,
        )

    patch(nvidia, "get_compute_capabilities", lambda: {0: (8, 6), 1: (8, 6)})
    patch(hw, "IS_ROCM", False)
    patch(hw, "get_device", lambda: hw.DeviceType.CUDA)
    patch(hw, "get_parent_visible_gpu_ids", lambda: [0, 1])
    patch(hw, "_nvidia_mig_gpu_indices_or_none", lambda: set())
    patch(hw, "_cuda_instance_ids_active", lambda: False)
    patch(hw, "_cuda_order_matches_smi", lambda: True)
    patch(hw, "_integrated_cuda_rows", lambda ids: ({}, "index"))
    patch(hw, "_get_parent_visible_gpu_spec", lambda: {"numeric_ids": [0, 1]})
    patch(hw, "_smi_visible_utilization", rows)
    for module in (dd, D):
        patch(module, "resolve_diffusion_device_target", target)
    patch(dd, "auto_cuda_ranking_possible_cached", lambda: True)
    patch(dd, "_PINNED_AWAY_FROM_ZERO", False)
    patch(torch.cuda, "is_initialized", lambda: any(host.torch))
    patch(torch.cuda, "device_count", lambda: 2)
    patch(torch.cuda, "memory_reserved", lambda o = 0: host.torch[o])
    patch(
        torch.cuda,
        "mem_get_info",
        lambda o: (int((host.total[o] - host.used[o]) * GIB), int(host.total[o] * GIB)),
    )
    patch("utils.multi_model_settings.get_multi_model_mode", lambda: host.mode)
    patch(residency, "_media_engine", lambda owner: host.engines.get(owner))
    idle = types.SimpleNamespace(is_loaded = False)
    patch(routes, "get_llama_cpp_backend", lambda: host.llama or idle)
    patch(arb, "_owner", None)
    patch(arb, "_residents", {})
    monkeypatch.delenv("UNSLOTH_DIFFUSION_RANK_OUTGOING", raising = False)
    return host


def _load(host, owner, card, gib):
    """``owner``'s PyTorch model takes ``gib`` on ``card``."""
    host.torch[card] += int(gib * GIB)
    host.used[card] += gib
    host.engines[owner] = types.SimpleNamespace(_state = types.SimpleNamespace(pipe = object()))
    arb._owner = owner
    arb._residents[owner] = None


def _chat(host, card, gib):
    host.used[card] += gib
    host.llama = types.SimpleNamespace(is_loaded = True, gpu_footprint_gb = lambda: {card: gib})
    arb._owner = arb.CHAT
    arb._residents[arb.CHAT] = None


def _picked(gpu_ids = None):
    from routes import inference as routes
    return asyncio.run(routes._selected_gpu_ordinal(gpu_ids))


# VRAM in use on an RTX 3090 after a picture or clip (outputs of 2026-12-21): FLUX.3 klein, Qwen-Image-2.1, H3-Image.
@pytest.mark.parametrize("gib", [12.7, 19.6, 23.4])
@pytest.mark.parametrize("owner", [arb.DIFFUSION, arb.VIDEO])
def test_the_next_model_stays_on_the_big_card(pc, owner, gib):
    assert _picked() == BIG
    _load(pc, owner, BIG, gib)
    assert _picked() == BIG


def test_a_chat_model_that_leaves_does_not_send_the_load_to_the_small_card(pc):
    _chat(pc, BIG, 18.0)
    assert _picked() == BIG


def test_a_second_chat_model_kept_from_before_counts_once(pc, monkeypatch):
    from core.inference import model_slots

    _chat(pc, BIG, 10.0)
    pc.used[BIG] += 6.0
    kept = types.SimpleNamespace(is_loaded = True, gpu_footprint_gb = lambda: {BIG: 6.0})
    slots = [types.SimpleNamespace(llama = kept), types.SimpleNamespace(llama = pc.llama)]
    monkeypatch.setattr(model_slots, "slots", slots)
    freed = residency.media_load_frees_vram_mib()
    assert freed == {BIG: 16 * 1024 + residency._CUDA_CONTEXT_MIB}
    assert _picked() == BIG


@pytest.mark.parametrize("card", [0, 1])
@pytest.mark.parametrize("context", [0.2, 0.5])
def test_two_equal_cards_do_not_take_turns(pc, card, context):
    """The CUDA context the first load opened stays on its card."""
    pc.total = [16.0, 16.0]
    pc.used = [0.0, 0.0]
    pc.used[1 - card] = 1.0 if card else 0.0  # a desktop on card 0 sends the first load to card 1
    for gib in (9.0, 12.0, 9.0):
        assert (_picked() or 0) == card
        pc.used[card] -= pc.torch[card] / GIB
        pc.torch[card] = 0
        _load(pc, arb.DIFFUSION, card, gib)
        pc.used[card] = gib + context


def test_the_pick_reads_nvidia_smi_as_often_as_before(pc, monkeypatch):
    from utils.hardware import gpu_query

    calls = []
    rows = hw._smi_visible_utilization
    monkeypatch.setattr(
        hw, "_smi_visible_utilization", lambda s = None: calls.append("rows") or rows(s)
    )
    monkeypatch.setattr(gpu_query, "run_nvidia_smi", lambda *a, **k: calls.append("smi"))
    _load(pc, arb.DIFFUSION, BIG, 19.6)
    assert residency.media_load_frees_vram_mib() and calls == []
    assert _picked() == BIG and calls == ["rows"]


def test_a_failed_load_leaves_nothing_to_count(pc):
    arb._owner = arb.DIFFUSION
    arb._residents[arb.DIFFUSION] = None
    pc.engines[arb.DIFFUSION] = types.SimpleNamespace(_state = None)
    pc.used[BIG] += 18.0
    assert residency.media_load_frees_vram_mib() == {} and _picked() == SMALL


def test_a_native_image_server_counts_too(pc):
    pc.used[BIG] += 14.0
    server = types.SimpleNamespace(reclaimable_params_vram_gb = lambda card: {card: 14.0})
    state = types.SimpleNamespace(server = server, physical_gpu_id = BIG)
    pc.engines[arb.DIFFUSION] = types.SimpleNamespace(_state = state)
    arb._owner = arb.DIFFUSION
    arb._residents[arb.DIFFUSION] = None
    assert _picked() == BIG


def test_both_cards_picked_by_hand_rank_the_same_way(pc, monkeypatch):
    monkeypatch.setattr(dd, "resolve_selected_cuda_ordinals", lambda ids: sorted(ids))
    _load(pc, arb.DIFFUSION, BIG, 19.6)
    assert _picked([0, 1]) == BIG


def test_another_programs_memory_still_counts_as_used(pc):
    pc.used[BIG] += 18.0
    assert _picked() == SMALL
    _load(pc, arb.DIFFUSION, SMALL, 6.0)
    assert _picked() == SMALL


def test_the_document_embedder_stays_so_it_is_not_counted(pc, monkeypatch):
    from core.rag import embeddings

    def weight(device, gib):
        return types.SimpleNamespace(device = torch.device(device), nbytes = int(gib * GIB))

    weights = [weight("cuda:0", 8.0), weight("cpu", 2.0)]
    monkeypatch.setattr(
        embeddings, "_model", types.SimpleNamespace(parameters = lambda: iter(weights))
    )
    pc.total = [16.0, 16.0]
    pc.used[0] += 8.0
    pc.torch[0] = 8 * GIB
    _load(pc, arb.DIFFUSION, 0, 6.0)
    assert residency.media_load_frees_vram_mib() == {0: 6 * 1024 + residency._CUDA_CONTEXT_MIB}
    assert _picked() == 1


@pytest.mark.parametrize("mode", ["fit", "always"])
def test_a_model_that_may_stay_is_not_counted_as_free(pc, mode):
    pc.mode = mode
    _load(pc, arb.DIFFUSION, BIG, 19.6)
    assert residency.media_load_frees_vram_mib() == {}
    assert _picked() == SMALL


def test_nothing_loaded_or_nothing_known_ranks_by_what_is_free(pc, monkeypatch):
    assert residency.media_load_frees_vram_mib() == {}
    _chat(pc, BIG, 18.0)
    pc.llama.gpu_footprint_gb = lambda: None
    assert residency.media_load_frees_vram_mib() == {} and _picked() == SMALL

    def gone():
        raise RuntimeError("server exited")

    pc.llama.gpu_footprint_gb = gone
    assert residency.media_load_frees_vram_mib() == {} and _picked() == SMALL


def test_the_switch_ranks_as_before(pc, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_RANK_OUTGOING", "0")
    _load(pc, arb.DIFFUSION, BIG, 19.6)
    assert _picked() == SMALL


def test_the_images_page_loads_on_the_big_card_after_a_chat(pc, monkeypatch):
    """POST /images/load with the real route, arbiter and begin_load; only the worker's loading is left out."""
    import core.inference.diffusion_engine_router as router
    from core.inference import hub_replay
    from models.inference import DiffusionLoadRequest
    from routes import inference as routes

    backend, loads, evicted = D.DiffusionBackend(), [], []
    patch = monkeypatch.setattr
    patch(D, "get_diffusion_backend", lambda: backend)
    patch(router, "predict_engine", lambda *_a, **_k: "diffusers")
    patch(router, "active_engine_name", lambda: "diffusers")
    patch(router, "engine_for", lambda _name: backend)
    patch(router, "select_and_activate_engine", lambda *_a, **_k: backend)
    patch(router, "begin_load_on", lambda _engine, start: start())
    patch(router, "annotate_status", lambda status: status)
    patch(D.DiffusionBackend, "preflight_base_access", lambda *_a, **_k: None)
    patch(D.DiffusionBackend, "assert_precision_available", lambda *_a, **_k: None)
    patch(D.DiffusionBackend, "_run_load", lambda _self, **kw: loads.append(kw["gpu_ordinal"]))
    patch(hub_replay, "enabled", lambda: False)
    patch(routes, "_guard_diffusion_load_against_training", lambda: None)
    patch(routes, "_require_resolved_image_base_access", lambda *_a, **_k: None)
    patch("core.inference.diffusion_hub_evidence.prefetch_for_pick", lambda *_a, **_k: None)
    patch("core.inference.diffusion_compat.assert_pick_is_not_speech", lambda *_a, **_k: None)

    def evict_chat():
        evicted.append(list(loads))
        pc.used[BIG], pc.llama = 0.4, None

    monkeypatch.setitem(arb._EVICTORS, arb.CHAT, evict_chat)
    _chat(pc, BIG, 18.0)
    request = DiffusionLoadRequest(model_path = "Tongyi-MAI/Z-Image-Turbo", model_kind = "pipeline")
    asyncio.run(routes.load_diffusion_model_gated(request, "u"))
    for _ in range(200):
        if loads:
            break
        __import__("time").sleep(0.02)
    assert evicted == [[]]  # the chat model left before the load started
    assert loads == [BIG]
