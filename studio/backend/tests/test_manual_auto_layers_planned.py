# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Manual GPU memory without a layer count is Default on one GPU, and all GPUs on several (#28774)."""

import asyncio
import types

import pytest
from fastapi import HTTPException

from core.inference.llama_cpp import LlamaCppBackend
from core.inference.llama_server_args import MANUAL_AUTO_LAYERS_ENV, planned_gpu_memory_mode
from models.inference import EstimateMemoryRequest, LoadRequest, ValidateModelRequest
from routes import inference as route

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
REQUESTS = (LoadRequest, ValidateModelRequest, EstimateMemoryRequest)
CARD = {"index": 0, "shared_memory": False}
INTEGRATED = {"index": 1, "shared_memory": True}


@pytest.fixture(autouse = True)
def _one_probed_card(monkeypatch):
    """No page asked for the hardware yet, and the loader's own probe finds one GPU."""
    monkeypatch.delenv(MANUAL_AUTO_LAYERS_ENV, raising = False)
    monkeypatch.setitem(route.sys.modules, "main", types.SimpleNamespace(_system_gpu_cache = None))
    _probe(monkeypatch, [(0, 11000, 12288)])
    monkeypatch.setattr(route, "_probed_gpu_card_count", None)


def _probe(monkeypatch, rows):
    monkeypatch.setattr(
        LlamaCppBackend, "_get_gpu_memory", staticmethod(lambda binary = None, **_kw: rows)
    )


def _inventory(monkeypatch, devices, **extra):
    cached = (0.0, ({}, {"devices": devices, **extra}))
    monkeypatch.setitem(route.sys.modules, "main", types.SimpleNamespace(_system_gpu_cache = cached))


def _request(
    request_type,
    gpu_ids = None,
    **kw,
):
    if gpu_ids is not None:
        kw["selected_gpu_ids" if request_type is EstimateMemoryRequest else "gpu_ids"] = gpu_ids
    return request_type(model_path = REPO, **kw)


def _planned(request):
    return asyncio.run(route._plan_manual_auto_layers(request))


@pytest.mark.parametrize(
    "mode, layers, typed, planned",
    [
        ("manual", -1, None, "auto"),
        ("manual", None, None, "auto"),
        ("manual", -1, [], "auto"),
        ("manual", -1, ["--threads", "8"], "auto"),
        ("manual", -1, ["-ngl", "auto"], "auto"),
        ("manual", 20, ["-ngl", "-1"], "auto"),
        ("manual", 0, None, "manual"),
        ("manual", 20, None, "manual"),
        ("manual", -1, ["-ngl", "20"], "manual"),
        ("manual", -1, ["--gpu-layers=0"], "manual"),
        ("manual", -1, ["--n-gpu-layers", "all"], "manual"),
        ("manual", -1, ["-ngl", "many"], "manual"),
        ("auto", -1, None, "auto"),
        ("auto", 20, None, "auto"),
        (None, None, None, None),
    ],
)
def test_only_manual_without_a_layer_count_is_planned(mode, layers, typed, planned):
    assert planned_gpu_memory_mode(mode, layers, typed) == planned
    assert planned_gpu_memory_mode(mode, layers, typed, card_count = 1) == planned
    assert planned_gpu_memory_mode(mode, layers, typed, card_count = 2) == mode


@pytest.mark.parametrize("request_type", REQUESTS)
@pytest.mark.parametrize(
    "beside",
    [
        {},
        {"llama_extra_args": ["--threads", "8"]},
        {"tensor_parallel": True},
        {"n_cpu_moe": 12},
        {"tensor_split": [2.0, 1.0]},
        {"gpu_ids": [3]},
    ],
)
def test_one_gpu_gets_the_request_default_would_send(request_type, beside):
    beside = {k: v for k, v in beside.items() if k == "gpu_ids" or k in request_type.model_fields}
    manual = _planned(_request(request_type, gpu_memory_mode = "manual", **beside))
    default = _planned(_request(request_type, gpu_memory_mode = "auto", **beside))
    assert manual.gpu_memory_mode == "auto"
    assert manual.model_dump() == default.model_dump()
    assert manual.model_fields_set == default.model_fields_set


@pytest.mark.parametrize("request_type", REQUESTS)
@pytest.mark.parametrize(
    "devices, picked, planned",
    [
        ([CARD], None, "auto"),
        ([CARD, INTEGRATED], None, "auto"),
        ([INTEGRATED], None, "auto"),
        ([CARD] * 6, None, "manual"),
        ([CARD] * 6, [0, 1, 2, 3, 4, 5], "manual"),
        ([CARD] * 6, [0, 1], "manual"),
        ([CARD] * 6, [4], "auto"),
    ],
)
def test_several_gpus_keep_all_of_them(monkeypatch, request_type, devices, picked, planned):
    """Default takes the fewest GPUs that hold the model; Manual is how a user gets every one."""
    _inventory(monkeypatch, devices)
    request = _request(request_type, picked, gpu_memory_mode = "manual")
    assert _planned(request).gpu_memory_mode == planned
    if planned == "manual":
        assert _planned(request) is request


@pytest.mark.parametrize("listed", [None, {"devices": []}, {"devices": [CARD], "stale": True}])
@pytest.mark.parametrize(
    "rows, planned",
    [
        ([(0, 11000, 12288)], "auto"),
        ([(0, 11000, 12288), (1, 11000, 12288)], "manual"),
        ([(0, 11000, 12288), (1, 9000, 0)], "auto"),
        ([], "auto"),
    ],
)
def test_a_load_asks_the_cards_itself_when_the_page_has_not(monkeypatch, listed, rows, planned):
    if listed is not None:
        _inventory(monkeypatch, **listed)
    _probe(monkeypatch, rows)
    request = _request(LoadRequest, gpu_memory_mode = "manual")
    assert _planned(request).gpu_memory_mode == planned


@pytest.mark.parametrize("count, mode", [(0, "auto"), (1, "auto"), (2, "manual")])
def test_the_first_estimate_counts_the_cards_without_a_probe(monkeypatch, count, mode):
    """Two GPUs: the first price was that of a tensor split the load drops."""

    def no_probe(**_kw):
        pytest.fail("the estimate asked the driver for free memory")

    monkeypatch.setattr(LlamaCppBackend, "_get_gpu_memory", staticmethod(no_probe))
    monkeypatch.setattr(LlamaCppBackend, "_effective_gpu_count", staticmethod(lambda: count))
    request = _request(EstimateMemoryRequest, gpu_memory_mode = "manual", tensor_parallel = True)
    priced = asyncio.run(route._plan_manual_auto_layers(request, probe = False))
    assert priced.gpu_memory_mode == mode
    assert route._gpu_card_count(None) is None


def test_a_failing_probe_leaves_the_request_alone(monkeypatch):
    def failing(binary = None, **_kw):
        raise OSError("no driver")

    monkeypatch.setattr(LlamaCppBackend, "_get_gpu_memory", staticmethod(failing))
    request = _request(LoadRequest, gpu_memory_mode = "manual")
    assert _planned(request) is request


@pytest.mark.parametrize("request_type", REQUESTS)
@pytest.mark.parametrize("kw", [{"gpu_layers": 0}, {"gpu_layers": 20, "n_cpu_moe": 3}])
def test_a_layer_count_keeps_manual(request_type, kw):
    request = _request(request_type, gpu_memory_mode = "manual", **kw)
    assert _planned(request) is request


@pytest.mark.parametrize("request_type", REQUESTS)
def test_an_absent_mode_stays_absent(request_type):
    """A sent placement field drops the saved ones, so filling this one in would lose them."""
    assert "gpu_memory_mode" not in _planned(_request(request_type)).model_fields_set


@pytest.mark.parametrize("request_type", REQUESTS)
@pytest.mark.parametrize("off", ["0", "off", "False", " no "])
def test_the_switch_hands_the_load_to_llama_cpp_again(monkeypatch, request_type, off):
    monkeypatch.setenv(MANUAL_AUTO_LAYERS_ENV, off)
    request = _request(request_type, gpu_memory_mode = "manual")
    assert _planned(request) is request


@pytest.mark.parametrize("cards, mode", [(1, "auto"), (2, "manual")])
@pytest.mark.parametrize("path", ["load", "validate", "estimate"])
def test_every_route_applies_it(monkeypatch, path, cards, mode):
    _inventory(monkeypatch, [CARD] * cards)
    seen = []

    async def stop(request, **_kw):
        seen.append(request.gpu_memory_mode)
        raise HTTPException(status_code = 418)

    rule = route._plan_manual_auto_layers

    async def then_stop(request, **kw):
        await stop(await rule(request, **kw))

    monkeypatch.setattr(route, "_plan_manual_auto_layers", then_stop)
    request_type = {
        "load": LoadRequest,
        "validate": ValidateModelRequest,
        "estimate": EstimateMemoryRequest,
    }[path]
    request = _request(request_type, gpu_memory_mode = "manual")
    call = {
        "load": lambda: route._load_model_impl(request, None, "t"),
        "validate": lambda: route.validate_model(request, None, "t"),
        "estimate": lambda: route.estimate_memory(request, None, "t"),
    }[path]
    with pytest.raises(HTTPException) as caught:
        asyncio.run(call())
    assert caught.value.status_code == 418
    assert seen == [mode]


@pytest.mark.parametrize("info", [{"needed_gb": 14.0, "usable_gb": 3.0}, {"reason": "x"}])
def test_a_refusal_beside_training_reads_as_in_default(monkeypatch, info):
    """One GPU: Manual used to skip this check, so a refusal is new there and has to say what to do."""
    training = types.SimpleNamespace(is_training_active = lambda: True)
    monkeypatch.setattr("core.training.get_training_backend", lambda: training)
    monkeypatch.setattr(
        "routes.training_vram.can_load_chat_during_training", lambda **_kw: (False, info)
    )
    monkeypatch.setattr(route, "_estimate_gguf_required_gb", lambda *_a, **_k: 14.0)
    config = types.SimpleNamespace(identifier = REPO, is_gguf = True, gguf_file = None)
    placement = types.SimpleNamespace(
        requested_gpu_ids = None,
        resolved_gpu_ids = None,
        gpu_ids_are_vulkan_ordinals = False,
        diffusion_kind = False,
        native_required_gb = None,
        native_post_handoff_free_gb = None,
    )
    details = []
    for mode in ("auto", "manual"):
        request = _planned(_request(LoadRequest, gpu_memory_mode = mode))
        with pytest.raises(HTTPException) as caught:
            route._guard_chat_load_against_training(
                config, request, load_in_4bit = False, placement = placement
            )
        assert caught.value.status_code == 409
        details.append(caught.value.detail)
    assert details[0] == details[1]
    assert "training" in details[0] and "try again after training finishes" in details[0]


def test_the_status_count_is_the_rules_and_never_probes(monkeypatch):
    """A command line that attaches compares with this count; a poll must not start a probe."""
    assert route._gpu_card_count(None) is None
    assert route._gpu_card_count([1]) == 1
    assert _planned(_request(LoadRequest, gpu_memory_mode = "manual")).gpu_memory_mode == "auto"
    _probe(monkeypatch, None)
    assert route._gpu_card_count(None) == 1
    _inventory(monkeypatch, [CARD] * 2)
    assert route._gpu_card_count(None) == 2
    assert (
        "_gpu_card_count(llama_backend.requested_gpu_ids)\n"
        "                    if plans_manual_auto_layers()"
        in open(route.__file__, encoding = "utf-8").read()
    )


FLAGS = ["-ngl", "0", "--n-cpu-moe", "4", "--threads", "3"]


@pytest.fixture
def running_on_the_cpu(monkeypatch):
    backend = LlamaCppBackend()
    backend._extra_args = list(FLAGS)
    backend._requested_extra_args = list(FLAGS)
    backend._extra_args_source = (REPO, "UD-Q4_K_XL")
    backend._hf_repo = REPO
    backend._hf_variant = "UD-Q4_K_XL"
    monkeypatch.setattr(route, "get_llama_cpp_backend", lambda: backend)
    return backend


@pytest.mark.parametrize("request_type", (LoadRequest, ValidateModelRequest))
@pytest.mark.parametrize(
    "cards, sent, kept",
    [
        (1, {"gpu_memory_mode": "manual"}, ["--threads", "3"]),
        (1, {"gpu_memory_mode": "manual", "gpu_layers": -1}, ["--threads", "3"]),
        (2, {"gpu_memory_mode": "manual"}, ["--threads", "3"]),
        (1, {"gpu_memory_mode": "auto"}, FLAGS),
        (1, {}, FLAGS),
        (1, {"gpu_memory_mode": "manual", "llama_extra_args": ["-ngl", "auto"]}, ["-ngl", "auto"]),
    ],
)
def test_manual_drops_the_offload_flags_of_the_running_model(
    monkeypatch, running_on_the_cpu, request_type, cards, sent, kept
):
    _inventory(monkeypatch, [CARD] * cards)
    request = _planned(_request(request_type, gguf_variant = "UD-Q4_K_XL", **sent))
    config = types.SimpleNamespace(is_gguf = True, gguf_variant = "UD-Q4_K_XL")
    assert (
        route._resolve_inherited_extra_args(request, config, REPO, request.llama_extra_args) == kept
    )


@pytest.mark.parametrize("mode, stays", [("manual", False), ("auto", True)])
def test_the_running_model_is_not_kept_when_its_offload_flags_go(running_on_the_cpu, mode, stays):
    request = _planned(_request(LoadRequest, gpu_memory_mode = mode))
    intent = route._active_gguf_intent(
        request,
        running_on_the_cpu,
        model_identifier = REPO,
        chat_template_override = None,
        n_parallel = 1,
        native_grant_backed = False,
    )
    assert intent.extra_args == tuple(FLAGS if stays else ["--threads", "3"])
    assert intent.extra_args_inherited is stays
