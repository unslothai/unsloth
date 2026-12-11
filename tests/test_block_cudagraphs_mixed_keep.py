# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Block CUDA graphs next to a partial gradient checkpointing keep: when some decoder layers keep their
activations (checkpoint_skip_layers "auto" with a VRAM budget smaller than the whole model) and the others
recompute them, graphed blocks either re-record every call (Qwen3-8B QLoRA on an RTX 5090, torch 2.14:
0.46 -> 3.7-5.3 s/step) or replay over outputs a later block still reads ("accessing tensor output of
CUDAGraphs that has been overwritten"). Only the recomputed layers replay graphs then (the default),
the kept layers run the compiled region without them; the reverse and a full graphs-off fallback stay
selectable. A run that keeps every layer, or recomputes every layer, graphs every block. Timing and the device checks are stubbed, so this runs on CPU."""

import importlib.util
import os
import sys

import pytest
import torch

_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "models"
)


def _load():
    spec = importlib.util.spec_from_file_location(
        "_ublock_compile_cg_mixed_keep", os.path.join(_DIR, "_block_compile.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


bc = _load()


@pytest.fixture(autouse = True)
def _block_env(monkeypatch):
    for key in (
        "UNSLOTH_BLOCK_COMPILE",
        "UNSLOTH_COMPILE_DISABLE",
        "UNSLOTH_FORCE_FLOAT32",
        "UNSLOTH_BLOCK_CUDAGRAPHS",
    ):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "auto")
    monkeypatch.setattr(bc, "_release_graph_pool", lambda: None)


def _harness(
    monkeypatch,
    forced = False,
    n = 4,
):
    calls = []

    def fake_compile(fn, **kwargs):
        tag = "graphs" if kwargs.get("options", {}).get("triton.cudagraphs") else "plain"

        def run(*args, **kw):
            calls.append(tag)
            return fn(*args, **kw)

        return run

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(bc, "_auto_static_reason", lambda layer, hs: None)
    # Launch-bound: auto would turn graphs on.
    monkeypatch.setattr(bc, "_auto_time", lambda call, device: (call(), 3e-3, 1e-3))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (40 * 2**30, 80 * 2**30))

    class KeepDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)
            self.gradient_checkpointing = True

        def forward(self, hidden_states, **kwargs):
            return self.proj(hidden_states)

    options = dict(bc._COMPILE_OPTIONS)
    if forced:
        monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "on")
        options["triton.cudagraphs"] = True
    bc._wrap(KeepDecoderLayer, options)
    layers = torch.nn.ModuleList([KeepDecoderLayer() for _ in range(n)]).train()
    return layers, calls


def _keep(layer):
    """What _utils._mark_layer_kept leaves behind: the flag reads False, the layer is marked kept."""
    layer.gradient_checkpointing = False
    layer.__dict__["_unsloth_skip_checkpoint"] = True


def _step(layers, calls):
    calls.clear()
    x = torch.randn(2, 16, 8, requires_grad = True)
    h = x
    for layer in layers:
        h = layer(h)
    h.sum().backward()
    return list(calls)


def _kinds(layers):
    return ["kept" if l.__dict__.get("_unsloth_skip_checkpoint") else "recompute" for l in layers]


@pytest.mark.parametrize("policy", ["kept", "recompute"])
def test_auto_graphs_only_one_kind_once_some_layers_keep_activations(monkeypatch, policy):
    monkeypatch.setattr(bc, "_MIXED_GRAPHS", policy)
    layers, calls = _harness(monkeypatch)
    _step(layers, calls)  # step 1: every layer recomputes, then the keep planner marks some
    _keep(layers[1])
    _keep(layers[3])
    for _ in range(6):
        out = _step(layers, calls)
    assert bc._CUDAGRAPH_STATE["auto"]["phase"] == "on"
    assert bc._CUDAGRAPH_STATE["off"] is None
    want = ["graphs" if k == policy else "plain" for k in _kinds(layers)]
    assert out == want


@pytest.mark.parametrize("policy", ["kept", "recompute"])
def test_forced_graphs_only_one_kind_once_the_keep_is_partial(monkeypatch, policy):
    monkeypatch.setattr(bc, "_MIXED_GRAPHS", policy)
    layers, calls = _harness(monkeypatch, forced = True)
    assert _step(layers, calls) == ["graphs"] * len(layers)
    _keep(layers[2])
    want = ["graphs" if k == policy else "plain" for k in _kinds(layers)]
    for _ in range(3):
        assert _step(layers, calls) == want
    assert bc._CUDAGRAPH_STATE["off"] is None


def test_policy_off_keeps_auto_graphs_off_once_some_layers_keep_activations(monkeypatch):
    monkeypatch.setattr(bc, "_MIXED_GRAPHS", "off")
    layers, calls = _harness(monkeypatch)
    _step(layers, calls)
    _keep(layers[1])
    _keep(layers[3])
    for _ in range(8):
        assert set(_step(layers, calls)) == {"plain"}
    auto = bc._CUDAGRAPH_STATE["auto"]
    assert auto["phase"] == "off" and "keep activations" in auto["why"]


def test_policy_off_turns_forced_graphs_off_once_the_keep_is_partial(monkeypatch):
    monkeypatch.setattr(bc, "_MIXED_GRAPHS", "off")
    layers, calls = _harness(monkeypatch, forced = True)
    assert _step(layers, calls) == ["graphs"] * len(layers)
    _keep(layers[2])
    _step(layers, calls)
    assert bc._CUDAGRAPH_STATE["off"] == "mixed keep"
    assert set(_step(layers, calls)) == {"plain"}


def test_auto_still_turns_graphs_on_when_every_layer_keeps(monkeypatch):
    layers, calls = _harness(monkeypatch)
    _step(layers, calls)
    for layer in layers:
        _keep(layer)
    for _ in range(6):
        out = _step(layers, calls)
    assert bc._CUDAGRAPH_STATE["auto"]["phase"] == "on"
    assert out == ["graphs"] * len(layers)


def test_auto_still_turns_graphs_on_when_every_layer_recomputes(monkeypatch):
    layers, calls = _harness(monkeypatch)
    for _ in range(6):
        out = _step(layers, calls)
    assert bc._CUDAGRAPH_STATE["auto"]["phase"] == "on"
    assert out == ["graphs"] * len(layers)


def test_forced_graphs_stay_on_when_every_layer_keeps(monkeypatch):
    layers, calls = _harness(monkeypatch, forced = True)
    _step(layers, calls)
    for layer in layers:
        _keep(layer)
    for _ in range(3):
        assert _step(layers, calls) == ["graphs"] * len(layers)
    assert bc._CUDAGRAPH_STATE["off"] is None


def test_eval_mode_layers_are_not_counted(monkeypatch):
    layers, calls = _harness(monkeypatch)
    _keep(layers[0])
    layers[1:].eval()
    assert not bc._checkpoint_keep_mixed(layers[0])
    assert not bc._checkpoint_keep_mixed(layers[1])
    layers.train()
    assert bc._checkpoint_keep_mixed(layers[1])


@pytest.mark.parametrize(
    "value, policy",
    [
        (None, "recompute"),
        ("kept", "kept"),
        ("recompute", "recompute"),
        ("off", "off"),
        ("bogus", "recompute"),
    ],
)
def test_policy_from_environment(monkeypatch, value, policy):
    try:
        if value is None:
            monkeypatch.delenv("UNSLOTH_BLOCK_CUDAGRAPHS_MIXED_KEEP", raising = False)
        else:
            monkeypatch.setenv("UNSLOTH_BLOCK_CUDAGRAPHS_MIXED_KEEP", value)
        assert _load()._MIXED_GRAPHS == policy
    finally:
        monkeypatch.delenv("UNSLOTH_BLOCK_CUDAGRAPHS_MIXED_KEEP", raising = False)
