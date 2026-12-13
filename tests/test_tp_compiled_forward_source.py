# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Checks must follow a zoo-compiled forward's delegation, which plain CPU loads never produce."""

import importlib.util
import os
import pathlib
import subprocess
import sys
import textwrap

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.models import tp_native

COMPILED = textwrap.dedent(
    """
    import functools
    import torch


    def _disable(func):
        @functools.wraps(func)
        def forward(*args, **kwargs):
            return func(*args, **kwargs)
        return forward


    @_disable
    def FusedAttention_forward(self, hidden_states, **kwargs):
        qkv = self.qkv_proj(hidden_states)
        query_pos = self.config.num_attention_heads * self.head_dim
        query_states = qkv[..., :query_pos]
        key_states = qkv[..., query_pos : query_pos + self.num_key_value_heads * self.head_dim]
        value_states = qkv[..., query_pos + self.num_key_value_heads * self.head_dim :]
        return query_states + key_states.sum() + value_states.sum()


    class FusedAttention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv_proj = torch.nn.Linear(8, 16, bias = False)

        def forward(self, hidden_states, **kwargs):
            return FusedAttention_forward(self, hidden_states=hidden_states, **kwargs)


    class Unrelated(torch.nn.Module):
        def forward(self, hidden_states):
            return helper(self, hidden_states) + 1


    class ComputedArgument(torch.nn.Module):
        def forward(self, hidden_states):
            return helper(self, torch.softmax(hidden_states, dim = -1))


    class ComputedKeyword(torch.nn.Module):
        def forward(self, hidden_states):
            return helper(self, hidden_states = torch.softmax(hidden_states, dim = -1))


    def _bind(helper):
        def forward(self, hidden_states):
            return helper(self, hidden_states)
        return forward


    class ClosureBound(torch.nn.Module):
        forward = _bind(lambda self, hidden_states: hidden_states)


    def helper(self, hidden_states):
        return hidden_states
    """
)


@pytest.fixture
def compiled_module(tmp_path):
    path = tmp_path / "unsloth_compiled_module_fake.py"
    path.write_text(COMPILED)
    spec = importlib.util.spec_from_file_location("unsloth_compiled_module_fake", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fused_qkv_check_follows_a_compiled_delegating_forward(compiled_module):
    attn = compiled_module.FusedAttention()
    source = tp_native._forward_source(attn)
    assert "self.num_key_value_heads * self.head_dim" in source
    assert tp_native._GLOBAL_HEAD_READS.search(source)
    tp_native._check_fused_qkv_source(attn, "model.layers.0.self_attn", "qkv_proj")


def test_only_a_single_return_delegation_is_followed(compiled_module):
    source = tp_native._forward_source(compiled_module.Unrelated())
    assert "helper(self, hidden_states) + 1" in source


@pytest.mark.parametrize("name", ["ComputedArgument", "ComputedKeyword"])
def test_a_delegation_computing_an_argument_is_not_followed(compiled_module, name):
    # Following it would hide the softmax (a feature reduction) from the MLP check.
    source = tp_native._forward_source(getattr(compiled_module, name)())
    assert "torch.softmax" in source


def test_a_closure_bound_name_is_not_resolved_through_globals(compiled_module):
    source = tp_native._forward_source(compiled_module.ClosureBound())
    assert "return helper(self, hidden_states)" in source


def test_zoo_compiled_phi3_attention_passes_the_tp_plan(tmp_path):
    # Subprocess: the zoo compiler swaps transformers classes globally.
    script = textwrap.dedent(
        """
        import torch
        assert not torch.cuda.is_available()
        import unsloth
        from unsloth.models._utils import unsloth_compile_transformers
        from unsloth.models import tp_native
        import transformers.models.phi3.modeling_phi3 as mp
        before = mp.Phi3Attention.forward
        unsloth_compile_transformers(dtype = torch.float32, model_name = "x", model_types = ["phi3"],
                                     fast_residual_stream = False)
        model = mp.Phi3ForCausalLM(mp.Phi3Config(
            vocab_size = 128, hidden_size = 64, num_hidden_layers = 2, num_attention_heads = 4,
            num_key_value_heads = 2, intermediate_size = 96, max_position_embeddings = 128,
            pad_token_id = 0, bos_token_id = 1, eos_token_id = 2))
        attn = model.model.layers[0].self_attn
        if mp.Phi3Attention.forward is before:
            print("NOT_SWAPPED")
            raise SystemExit(0)
        print("SWAPPED True")
        source = tp_native._forward_source(attn)
        print("HEAD_READS", bool(tp_native._GLOBAL_HEAD_READS.search(source)))
        plan = tp_native.derive_tp_plan(model, 2)
        print("REGIONS", len(plan.regions))
        """
    )
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_NO_LOCAL_GPU = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "cache"),
        UNSLOTH_DISABLE_STATISTICS = "1",
        PYTHONPATH = os.pathsep.join(
            [
                str(pathlib.Path(__file__).resolve().parents[1]),
                os.environ.get("PYTHONPATH", ""),
            ]
        ),
    )
    env.pop("UNSLOTH_TP_SIZE", None)
    # conftest sets this; the child needs it unset.
    env.pop("UNSLOTH_DISABLE_CPU_FALLBACK", None)
    out = subprocess.run(
        [sys.executable, "-c", script],
        env = env,
        cwd = str(tmp_path),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    text = out.stdout + out.stderr
    assert out.returncode == 0, text[-4000:]
    if "NOT_SWAPPED" in text:
        pytest.skip(
            reason = "this unsloth_zoo leaves Phi3Attention.forward uncompiled, so there is no delegation to follow"
        )
    tail = text[-4000:]
    assert "SWAPPED True" in text and "HEAD_READS True" in text and "REGIONS 4" in text, tail
