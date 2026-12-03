# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A 16-bit full finetune save of Inkling 2 writes each tensor in the released checkpoints' dtype. transformers keeps
the short convs, the router weight and the loop controllers in fp32 (vLLM refuses a float32 checkpoint tensor where
the release has bfloat16), while the release keeps the residual queries and the router bias in fp32 (a bf16 copy
loses trained precision). Both name forms are covered: the eager cast sees transformers' names, the per-shard cast
sees the checkpoint's."""

import ast
import importlib.util
import re
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_ROOT = Path(__file__).resolve().parents[1]

# Released Inkling-2-Mini / Inkling-2-Small safetensors headers (float tensors outside the experts).
_RELEASE = {
    "model.llm.attn_res.attn_queries.3": torch.float32,
    "model.llm.attn_res.mlp_queries.0": torch.float32,
    "model.llm.attn_res.output_query": torch.float32,
    "model.llm.middle_cycle_cross_pass_queries": torch.float32,
    "model.llm.middle_cycle_cross_pass_kv_queries": torch.float32,
    "model.llm.layers.4.mlp.gate.bias": torch.float32,
    "model.llm.layers.4.mlp.experts.w13_weight_amax": torch.float32,
    "model.llm.layers.4.mlp.experts.w2_weight_outer_scale_denominator": torch.float32,
    "model.llm.layers.4.mlp.gate.weight": torch.bfloat16,
    "model.llm.layers.4.attn.k_sconv.weight": torch.bfloat16,
    "model.llm.layers.4.attn.v_sconv.static_w": torch.bfloat16,
    "model.llm.layers.4.attn_sconv.weight": torch.bfloat16,
    "model.llm.layers.4.mlp_sconv.weight": torch.bfloat16,
    "model.llm.layers.8.controllers.attn.forget_weight": torch.bfloat16,
    "model.llm.layers.8.controllers.k.gain_weight": torch.bfloat16,
    "model.llm.layers.8.controllers.v.down_weight": torch.bfloat16,
    "model.llm.layers.4.attn.gate_attn.weight": torch.bfloat16,
    "model.llm.embed_norm.weight": torch.bfloat16,
    "model.visual.backbone.layers.0.mlp.c_fc.bias": torch.bfloat16,
}


def _inkling2():
    spec = importlib.util.spec_from_file_location(
        "_unsloth_inkling2_dtypes", _ROOT / "unsloth" / "models" / "inkling2.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cast(ink):
    tree = ast.parse((_ROOT / "unsloth" / "save.py").read_text(encoding = "utf-8"))
    nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_cast_state_dict_16bit"
    ]
    namespace = {
        "re": re,
        "torch": torch,
        "is_inkling2_config": ink.is_inkling2_config,
        "inkling2_release_dtype": ink.inkling2_release_dtype,
    }
    exec(compile(ast.Module(body = nodes, type_ignores = []), "<save>", "exec"), namespace)
    return namespace["_cast_state_dict_16bit"]


def test_checkpoint_names_get_the_release_dtypes():
    ink = _inkling2()
    for key, dtype in _RELEASE.items():
        assert ink.inkling2_release_dtype(key, torch.bfloat16) == dtype, key


@pytest.mark.parametrize("loop", [True, False])
def test_full_finetune_cast_writes_release_dtypes(loop):
    pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")
    from transformers import AutoModelForImageTextToText
    from transformers.models.inkling2.configuration_inkling2 import Inkling2Config
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig

    text = dict(
        vocab_size = 256,
        unpadded_vocab_size = 250,
        hidden_size = 32,
        num_hidden_layers = 12,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 16,
        swa_num_attention_heads = 2,
        swa_num_key_value_heads = 1,
        swa_head_dim = 16,
        d_rel = 4,
        rel_extent = 8,
        sliding_window_size = 4,
        n_routed_experts = 4,
        num_experts_per_tok = 2,
        moe_intermediate_size = 32,
    )
    vision = dict(
        model_type = "inkling2_vision",
        hidden_size = 16,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        projection_hidden_dim = 32,
        text_hidden_size = 32,
    )
    if loop:
        text.update(
            loop_layer_index_start = 6, loop_layer_index_end = 12, loop_num_passes = 2, loop_gate_rank = 4
        )
        config = Inkling2LoopConfig(text_config = text, vision_config = vision)
    else:
        config = Inkling2Config(text_config = text, vision_config = vision)
    model = AutoModelForImageTextToText.from_config(config, dtype = torch.bfloat16)
    state = model.state_dict()
    assert any(
        v.dtype == torch.float32 for k, v in state.items() if "sconv" in k
    )  # transformers keeps them fp32

    ink = _inkling2()
    saved = _cast(ink)(model, state, torch.bfloat16)
    fp32 = {k for k, v in saved.items() if v.is_floating_point() and v.dtype == torch.float32}
    expected = {k for k in state if re.search(r"(_input\.query|e_score_correction_bias)$", k)}
    assert expected and fp32 == expected
    for k, v in saved.items():
        if re.search(r"sconv|convolution|mlp\.gate\.weight|message_gate_proj|forget_gate_proj", k):
            assert v.dtype == torch.bfloat16, k
