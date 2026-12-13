# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tensor parallel's forward-source checks read the function a compiled forward delegates to.

On CUDA the zoo compiler swaps Phi3Attention.forward (and every other compiled class's forward) for a thin
`return Phi3Attention_forward(self, ...)` in unsloth_compiled_cache. The checks only saw that one line, so a
Phi3 / Phi-3.5 / Phi-4-mini load under UNSLOTH_TP_SIZE=2 died in from_pretrained ("does not slice the fused
'qkv_proj' by the key / value head count"), and the per-module config copy with local head counts that the
fused qkv split needs (self.config.num_attention_heads) was never made. CPU loads keep the transformers forward,
so CPU tests never saw it. CPU only."""

import importlib.util
import os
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
    assert tp_native._GLOBAL_HEAD_READS.search(source)  # the local config copy is made for it
    tp_native._check_fused_qkv_source(attn, "model.layers.0.self_attn", "qkv_proj")


def test_only_a_single_return_delegation_is_followed(compiled_module):
    # `return helper(self, x) + 1` is not a thin delegation: the forward's own source stays what the checks read.
    source = tp_native._forward_source(compiled_module.Unrelated())
    assert "helper(self, hidden_states) + 1" in source


def test_zoo_compiled_phi3_attention_passes_the_tp_plan(tmp_path):
    # The real zoo compiler, in its own process (it swaps transformers classes globally).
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
        print("SWAPPED", mp.Phi3Attention.forward is not before)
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
        # This tree's unsloth, not whatever the child would import first.
        PYTHONPATH = os.pathsep.join(
            [
                os.path.dirname(os.path.dirname(os.path.abspath(unsloth.__file__))),
                os.environ.get("PYTHONPATH", ""),
            ]
        ),
    )
    env.pop("UNSLOTH_TP_SIZE", None)
    # conftest's, for this process only: the child loads on CPU.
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
    if "SWAPPED False" in text:
        pytest.skip(
            reason = "this unsloth_zoo leaves Phi3Attention.forward uncompiled, so there is no delegation to follow"
        )
    assert out.returncode == 0, text[-4000:]
    tail = text[-4000:]
    assert "SWAPPED True" in text and "HEAD_READS True" in text and "REGIONS 4" in text, tail
