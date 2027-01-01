# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import types

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

transformers = pytest.importorskip("transformers")
try:
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
except Exception:  # pragma: no cover
    pytest.skip("transformers without Qwen3.5", allow_module_level = True)

import unsloth  # noqa: F401  (unsloth.models.rl holds the tree wrappers)
from unsloth.utils import prefix_grouper_hf as pghf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
assert os.path.abspath(pghf.__file__).startswith(ROOT), pghf.__file__


def _model():
    config = Qwen3_5TextConfig(
        vocab_size = 32,
        hidden_size = 32,
        intermediate_size = 48,
        num_hidden_layers = 2,
        layer_types = ["linear_attention", "full_attention"],
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 16,
        linear_num_value_heads = 2,
        linear_num_key_heads = 2,
        linear_key_head_dim = 16,
        linear_value_head_dim = 16,
        linear_conv_kernel_dim = 4,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return Qwen3_5ForCausalLM(config).eval()


def test_registered_hooks_keep_plain_calls_fullgraph_compilable():
    model = _model()
    if not pghf.enable_hf_prefix_seg_info(model, 2):
        pytest.skip("this transformers build is not eligible for the Qwen3.5 tree path")
    layer = model.model.layers[0].linear_attn
    assert layer._forward_pre_hooks and layer._forward_hooks

    def outer(x):
        return layer(hidden_states = x) + x

    x = torch.randn(1, 5, 32)
    expected = outer(x.clone().requires_grad_(True))
    torch._dynamo.reset()
    compiled = torch.compile(outer, backend = "eager", fullgraph = True)
    x_compiled = x.clone().requires_grad_(True)
    out = compiled(x_compiled)
    out.sum().backward()
    torch.testing.assert_close(out, expected)
    assert x_compiled.grad is not None
    torch._dynamo.reset()


def test_checkpoint_recompute_does_not_grow_dispatch_bookkeeping(monkeypatch):
    counts = {n: 0 for n in pghf._GDN_OP_NAMES}
    monkeypatch.setattr(pghf, "_tree_counts", lambda: counts)
    monkeypatch.setattr(pghf, "_tree_kwargs", lambda seg, device: {"tree_segment_parents": None})

    class Mixer(torch.nn.Module):
        def forward(self, hidden_states, **kwargs):
            for n in counts:
                counts[n] += 1
            return hidden_states.sin().cos()

    layer = Mixer()
    layer.register_forward_pre_hook(pghf._gdn_pre_hook, with_kwargs = True)
    layer.register_forward_hook(pghf._gdn_post_hook, with_kwargs = True)
    seg = types.SimpleNamespace(T = 8)
    for _ in range(4):
        x = torch.randn(1, 8, 4, requires_grad = True)
        out = torch.utils.checkpoint.checkpoint(layer, x, prefix_seg_info = seg, use_reentrant = False)
        out.sum().backward()
    pending = layer.__dict__.get("_unsloth_pg_tree_before")
    size = len(pending) if isinstance(pending, list) else int(pending is not None)
    assert size <= 1, f"{size} unfinished dispatch entries after 4 checkpointed steps"


@pytest.mark.parametrize(
    "capability, triton_version, use_trl",
    [
        ((9, 0), "3.6.0", False),
        ((9, 0), "3.7.0", False),
        ((9, 0), "3.4.0", False),
        ((9, 0), "3.3.1", True),
        ((9, 0), "3.7.1", True),
        ((10, 0), "3.6.0", True),
        ((8, 0), "3.6.0", True),
    ],
)
def test_trl_delta_rule_not_picked_where_its_backward_raises(
    monkeypatch, capability, triton_version, use_trl
):
    triton = pytest.importorskip("triton")
    monkeypatch.setattr(triton, "__version__", triton_version)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: capability)
    cached = getattr(pghf, "_trl_delta_rule_backward_broken", None)
    if cached is not None and hasattr(cached, "cache_clear"):
        cached.cache_clear()
    calls = []
    monkeypatch.setattr(pghf, "_use_trl_kernel", lambda tensor: True)
    monkeypatch.setattr(
        pghf, "_trl_tree_ops", lambda: (None, lambda *a, **k: calls.append("trl") or "trl")
    )
    monkeypatch.setattr(
        pghf,
        "torch_tree_chunk_gated_delta_rule",
        lambda *a, **k: calls.append("torch") or "torch",
    )
    try:
        pghf.tree_chunk_op(None, torch.zeros(1, 2, 1, 4))
    finally:
        if cached is not None and hasattr(cached, "cache_clear"):
            cached.cache_clear()
    assert calls == (["trl"] if use_trl else ["torch"])


@pytest.mark.parametrize("new_api", [True, False])
def test_trl_tree_ops_only_with_the_stock_op_first_api(monkeypatch, new_api):
    mod = types.ModuleType("trl.kernels.tree_gated_delta_rule")
    if new_api:
        mod.tree_causal_conv1d = (
            lambda conv, hidden_states, weight, bias = None, activation = None, **tree: None
        )
        mod.tree_chunk_gated_delta_rule = lambda chunk, query, key, value, g, beta, **tree: None
    else:
        mod.tree_causal_conv1d = lambda hidden_states, weight, bias, activation, tree, conv: None
        mod.tree_chunk_gated_delta_rule = (
            lambda q, k, v, g, beta, tree, use_qk_l2norm_in_kernel: None
        )
    package = types.ModuleType("trl.kernels")  # older TRL has none
    package.tree_gated_delta_rule = mod
    monkeypatch.setitem(__import__("sys").modules, "trl.kernels", package)
    monkeypatch.setitem(__import__("sys").modules, "trl.kernels.tree_gated_delta_rule", mod)
    pghf._trl_tree_ops.cache_clear()
    try:
        ops = pghf._trl_tree_ops()
    finally:
        pghf._trl_tree_ops.cache_clear()
    if new_api:
        assert ops == (mod.tree_causal_conv1d, mod.tree_chunk_gated_delta_rule)
    else:
        assert ops is None
