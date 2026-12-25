# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Newer transformers mixers call causal_conv1d_forward, which reads causal_conv1d_fn from the modeling file. Unsloth's
compiled copy of that file imports only the first, so packing must look the second up where it is defined."""

import sys
import types

import pytest

torch = pytest.importorskip("torch")

try:
    import unsloth.utils.packing as packing
except ImportError:
    pytest.skip(
        reason = "unsloth.utils.packing cannot import on this host (no supported accelerator)",
        allow_module_level = True,
    )

MODELING = """
import torch

def _hub(implementation, applicable_params):
    def wrapper(*args, **kwargs):
        return implementation(*args, **{k: v for k, v in kwargs.items() if k in applicable_params})
    return wrapper

def _conv(x, weight, bias = None, activation = None, seq_idx = None):
    return x

def _scan(x, cu_seqlens = None):
    return x

causal_conv1d_fn = _hub(_conv, ("seq_idx",))
torch_chunk_gated_delta_rule = _hub(_scan, ("cu_seqlens",))

def causal_conv1d_forward(x, **kwargs):
    return causal_conv1d_fn(x, None, **kwargs)
"""
COMPILED = """
import torch
from modeling_new_mixer import causal_conv1d_forward, torch_chunk_gated_delta_rule

class NewMixerGatedDeltaNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1d = torch.nn.Conv1d(2, 2, 2, groups = 2)

    def forward(self, hidden_states, cache = None, attention_mask = None, **kwargs):
        x = causal_conv1d_forward(hidden_states, seq_idx = kwargs.get("seq_idx"))
        return torch_chunk_gated_delta_rule(x, cu_seqlens = kwargs.get("cu_seq_lens_q"))
"""


@pytest.fixture
def mixer(monkeypatch):
    spaces = {}
    for name, source in (("modeling_new_mixer", MODELING), ("compiled_new_mixer", COMPILED)):
        module = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, module)
        exec(source, module.__dict__)
        spaces[name] = module.__dict__
    assert "causal_conv1d_fn" not in spaces["compiled_new_mixer"]
    return spaces["compiled_new_mixer"]["NewMixerGatedDeltaNet"](), spaces["modeling_new_mixer"]


def test_the_conv_kernel_is_found_in_the_modeling_file(mixer):
    module, home = mixer
    assert packing._mixer_globals(module)["causal_conv1d_fn"] is home["causal_conv1d_fn"]
    assert packing._is_kwargs_mixer(module)
    assert packing._kwargs_kernels_available([module], recurrent_ids = {id(module)}) is None


def test_the_conv_call_is_seen_to_get_the_boundaries(mixer):
    module, home = mixer
    for namespace in packing._iter_mamba2_install_namespaces([module]):
        if namespace.get("__name__") in ("modeling_new_mixer", "compiled_new_mixer"):
            packing._install_kwargs_probes(namespace)
    packing._KWARGS_TRACE[0] = trace = []
    try:
        module(torch.zeros(1, 4, 2), seq_idx = torch.zeros(1, 4), cu_seq_lens_q = torch.tensor([0, 4]))
    finally:
        packing._KWARGS_TRACE[0] = None
    assert trace == [("causal_conv1d_fn", True), ("torch_chunk_gated_delta_rule", True)]


def test_a_copy_that_has_the_conv_kernel_is_read_as_before(mixer):
    module, home = mixer
    own = sys.modules["compiled_new_mixer"].__dict__
    own["causal_conv1d_fn"] = home["causal_conv1d_fn"]
    assert packing._mixer_globals(module) is own
