# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import threading
import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_int8_attention as attn
from core.inference import diffusion_int8_gemm as gemm


@pytest.fixture
def card(monkeypatch):
    monkeypatch.delenv(attn.PREBUILD_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_INT8_ATTENTION_KERNEL", raising = False)
    monkeypatch.setattr(attn, "_PREBUILDS", {})
    monkeypatch.setattr(attn, "_is_rocm", lambda: False)
    monkeypatch.setattr(attn, "implementation", lambda index, head_dim: "cuda")
    monkeypatch.setattr(
        attn,
        "device_config",
        lambda index, head_dim, impl = None: {"bn": 128, "long_keys": 4608, "long": {"wpc": 8}},
    )
    built = []
    monkeypatch.setattr(
        attn,
        "_functions",
        lambda index, head_dim, config, sinks = False, fold = None, only_compile = False: (
            built.append((config, sinks)) if only_compile else failed.append("took the card")
        ),
    )
    told = []
    monkeypatch.setattr(
        attn,
        "logger",
        types.SimpleNamespace(info = lambda *a: told.append(a), debug = lambda *a: failed.append(a)),
    )
    failed = []
    yield built
    attn.end_prebuild()
    assert not failed
    if built:
        assert told and told[-1][1] == len(built)


def _wait(index = 0):
    held = attn._PREBUILDS.get(index)
    if held is not None:
        held[0].join(10)


def test_a_download_builds_every_kernel_the_model_asks_for(card):
    answers = [None, None, True]
    assert attn.prebuild_beside_download(
        0, "ZImageTransformer2DModel", lambda: answers.pop(0) if len(answers) > 1 else answers[0]
    )
    _wait()
    assert [sinks for _, sinks in card] == [False, True, False, True]
    assert all("long" not in config and "long_keys" not in config for config, _ in card)


def test_a_model_without_the_sink_path_does_not_build_it(card):
    assert "Krea2Transformer2DModel" not in attn.SINK_DITS
    assert attn.prebuild_beside_download(0, "Krea2Transformer2DModel", lambda: True)
    _wait()
    assert [sinks for _, sinks in card] == [False, False]


def test_nothing_is_built_without_a_download(card, monkeypatch):
    assert attn.prebuild_beside_download(0, "ZImageTransformer2DModel", lambda: False)
    _wait()
    monkeypatch.setattr(attn, "_PREBUILD_START_S", 0.0)
    assert attn.prebuild_beside_download(0, "ZImageTransformer2DModel", lambda: None)
    _wait()
    assert card == []


def test_it_stops_when_the_download_ends(card):
    answers = [True, True, False]
    attn.prebuild_beside_download(0, "ZImageTransformer2DModel", lambda: answers.pop(0))
    _wait()
    assert len(card) == 1


def test_a_build_beside_the_download_leaves_the_card_alone(monkeypatch):
    """Another model may take the card while a kernel is being compiled."""
    from core.inference import diffusion_int8_attention_cuda as kernels

    def card(*_args, **_kwargs):
        raise AssertionError("touched the card")

    compiled = []
    monkeypatch.setattr(attn, "_LOADED", {})
    monkeypatch.setattr(attn, "device_config", lambda *a: dict(attn.KERNEL_CONFIGS[(8, 9)][128]))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (8, 9))
    monkeypatch.setattr(torch.cuda, "device", card)
    monkeypatch.setattr(torch, "zeros", card)
    monkeypatch.setattr(kernels, "_load_image", card)
    monkeypatch.setattr(kernels, "binary", lambda cap, source, *a: compiled.append(source))
    for build in attn._cuda_builds(0, 128, True):
        build()
    assert set(compiled) == {kernels.KERNEL_SOURCE, kernels.QUANT_SOURCE}
    assert attn._LOADED == {}


def test_a_load_waits_for_the_running_kernel_only(card, monkeypatch):
    inside, go = threading.Event(), threading.Event()

    def build(*_args, **_kwargs):
        card.append(1)
        inside.set()
        go.wait(10)

    monkeypatch.setattr(attn, "_functions", build)
    monkeypatch.setattr(gemm, "_EARLY_PREWARM", {})
    attn.prebuild_beside_download(0, "ZImageTransformer2DModel", lambda: True)
    assert inside.wait(10)
    threading.Timer(0.1, go.set).start()
    gemm.join_early_probe_prewarm()
    assert card == [1] and attn._PREBUILDS == {}


def test_a_caller_that_holds_the_training_lock_is_not_blocked(card, monkeypatch):
    monkeypatch.setattr(gemm, "_EARLY_PREWARM", {})
    lock, asked = threading.Lock(), threading.Event()

    def downloading():
        asked.set()
        with lock:
            return True

    with lock:
        attn.prebuild_beside_download(0, "ZImageTransformer2DModel", downloading)
        helper = attn._PREBUILDS[0][0]
        assert asked.wait(10)
        ending = threading.Thread(target = gemm.join_early_probe_prewarm, daemon = True)
        ending.start()
        ending.join(5)
        assert not ending.is_alive()
    helper.join(10)
    assert card == []


def test_a_load_without_a_helper_does_not_ask_torch(monkeypatch):
    def asked():
        raise AssertionError("asked torch")

    monkeypatch.setattr(attn, "_PREBUILDS", {})
    monkeypatch.setattr(attn, "_thread_compiling", asked)
    attn.end_prebuild()


def test_a_second_caller_waits_for_the_same_kernel(card, monkeypatch):
    inside, go = threading.Event(), threading.Event()
    monkeypatch.setattr(
        attn, "_functions", lambda *a, **k: (card.append(1), inside.set(), go.wait(10))
    )
    attn.prebuild_beside_download(0, "ZImageTransformer2DModel", lambda: True)
    helper = attn._PREBUILDS[0][0]
    assert inside.wait(10)
    callers = [threading.Thread(target = attn.end_prebuild, daemon = True) for _ in range(2)]
    for caller in callers:
        caller.start()
        caller.join(0.3)
        assert caller.is_alive()
    go.set()
    for thread in (*callers, helper):
        thread.join(10)
        assert not thread.is_alive()
    assert card == [1] and attn._PREBUILDS == {}


@pytest.mark.parametrize("off", ["family", "switch", "kernel", "radeon", "other kernel"])
def test_where_it_starts_no_helper(card, monkeypatch, off):
    model = "ZImageTransformer2DModel"
    if off == "family":
        model = "UNet2DConditionModel"
    elif off == "switch":
        monkeypatch.setenv(attn.PREBUILD_ENV, "0")
    elif off == "kernel":
        monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_ATTENTION_KERNEL", "0")
    elif off == "radeon":
        monkeypatch.setattr(attn, "_is_rocm", lambda: True)
    else:
        monkeypatch.setattr(attn, "implementation", lambda index, head_dim: "triton")
    assert not attn.prebuild_beside_download(0, model, lambda: True)
    assert attn._PREBUILDS == {} and card == []


def test_the_head_dims_match_the_models(monkeypatch):
    import inspect

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    diffusers = pytest.importorskip("diffusers")
    for name, head_dim in attn.CUDA_PREBUILD_HEAD_DIMS.items():
        cls = getattr(diffusers, name, None)
        if cls is None or isinstance(cls, types.ModuleType):
            continue
        args = {k: v.default for k, v in inspect.signature(cls.__init__).parameters.items()}
        heads = args.get("num_attention_heads", args.get("n_heads"))
        assert (args.get("attention_head_dim") or args["dim"] // heads) == head_dim


def test_a_page_download_counts_only_when_it_is_this_model(monkeypatch):
    from core.inference import diffusion as D
    from hub.utils import download_registry

    refs = [types.SimpleNamespace(key = "Unsloth/Z-Image-Turbo-FP8::x", metadata = None)]
    monkeypatch.setattr(
        download_registry,
        "get_models_registry",
        lambda: types.SimpleNamespace(active_job_refs = lambda: refs),
    )
    assert D._picture_downloads(("unsloth/z-image-turbo-fp8",))
    assert not D._picture_downloads(("unsloth/flux-3-image-klein-FP8",))
