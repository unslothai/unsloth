# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import ast
import contextlib
import copy
import math
import pathlib
import types

import pytest
import torch

LLAMA = pathlib.Path(__file__).resolve().parent.parent / "unsloth" / "models" / "llama.py"
ROPE_SCALING = LLAMA.with_name("_rope_scaling.py")

DIM = 8
MAX_POSITION = 1 << 17
ORIGINAL_MAX_POSITION = 4096
MAX_SEQ_LENGTH = 8192
CONFIG = dict(
    hidden_size = DIM,
    num_attention_heads = 1,
    num_key_value_heads = 1,
    max_position_embeddings = MAX_POSITION,
    original_max_position_embeddings = ORIGINAL_MAX_POSITION,
    rope_scaling = {
        "type": "longrope",
        "short_factor": [1.0, 1.25, 1.5, 2.0],
        "long_factor": [2.0, 4.0, 8.0, 16.0],
    },
)


class _CPUTorch:
    def __getattr__(self, name):
        return getattr(torch, name)

    def device(
        self,
        spec,
        index = None,
    ):
        if isinstance(spec, int) and not isinstance(spec, bool):
            return torch.device("cpu", spec)
        return torch.device(spec) if index is None else torch.device(spec, index)

    def empty(self, *args, **kwargs):
        kwargs["device"] = "cpu"
        return torch.empty(*args, **kwargs)


def _find(nodes, kind, name):
    node = next((n for n in nodes if isinstance(n, kind) and n.name == name), None)
    if node is None:
        pytest.fail(f"{name} is gone from llama.py; repoint this test rather than deleting it.")
    return node


def _llama():
    from transformers.utils import logging

    tree = ast.parse(LLAMA.read_text(encoding = "utf-8"))
    tree.body += ast.parse(ROPE_SCALING.read_text(encoding = "utf-8")).body
    names = [
        "_get_rope_theta",
        "_rope_scaling_as_dict",
        "_compute_config_rope_inv_freq",
        "_round_rope_size",
        "_PerDeviceRopeCache",
        "LlamaRotaryEmbedding",
        "LongRopeRotaryEmbedding",
    ]
    ns = {
        "torch": _CPUTorch(),
        "math": math,
        "contextlib": contextlib,
        "logger": logging.get_logger(__name__),
        "DEVICE_COUNT": 1,
        "DEVICE_TYPE_TORCH": "cpu",
        "get_current_device": lambda: 0,
        "is_bfloat16_supported": lambda: False,
    }
    body = [_find(tree.body, (ast.FunctionDef, ast.ClassDef), name) for name in names]
    exec(compile(ast.Module(body = body, type_ignores = []), str(LLAMA), "exec"), ns)
    return tree, ns


def _block(fn, test):
    return compile(
        ast.Module(
            body = [
                next(n for n in fn.body if isinstance(n, ast.If) and test in ast.unparse(n.test))
            ],
            type_ignores = [],
        ),
        str(LLAMA),
        "exec",
    )


def _unsloth_cos_sin(
    positions,
    packed,
    cp = 1,
    config = CONFIG,
    caller = None,
):
    from transformers import LlamaConfig

    tree, ns = _llama()
    caller = positions.shape[0] if caller is None else caller
    config = LlamaConfig(num_hidden_layers = 1, **copy.deepcopy(config))
    model = types.SimpleNamespace(
        config = config,
        model = types.SimpleNamespace(
            rotary_emb = ns["LlamaRotaryEmbedding"](config = config),
            layers = [types.SimpleNamespace(self_attn = types.SimpleNamespace())],
        ),
    )
    fast = _find(tree.body, ast.ClassDef, "FastLlamaModel")
    load = _block(_find(fast.body, ast.FunctionDef, "from_pretrained"), "model.model")
    exec(load, dict(ns, model = model, IS_ATTENTION_REFACTOR = True))
    rope = model.model.rotary_emb
    assert model.model.layers[0].self_attn.rotary_emb is rope

    seq_len = positions.shape[0]
    local = positions[: seq_len // cp]
    manager = types.SimpleNamespace(
        size = cp, full_position_ids = positions[None], position_bound = positions[:caller].amax()
    )
    forward = _block(
        _find(ast.walk(tree), ast.FunctionDef, "LlamaModel_fast_forward"), "IS_ATTENTION_REFACTOR"
    )
    scope = dict(
        ns,
        torch = torch,
        self = types.SimpleNamespace(
            rotary_emb = rope,
            max_seq_length = MAX_SEQ_LENGTH,
            config = types.SimpleNamespace(max_position_embeddings = MAX_POSITION),
        ),
        hidden_states = types.SimpleNamespace(device = torch.device("cpu", 0), dtype = torch.float16),
        seq_length_with_past = local.shape[0],
        position_ids = local[None] if packed else None,
        get_cp_manager = lambda: manager if cp > 1 else None,
        IS_ATTENTION_REFACTOR = True,
        IS_GRANITE = False,
    )
    exec(forward, scope)
    cos, sin = scope["position_embeddings"]
    assert cos.shape[0] >= seq_len
    return cos[local].float(), sin[local].float()


@pytest.mark.parametrize(
    "positions, packed",
    [
        (torch.arange(4098), False),
        (torch.arange(2048), False),
        (torch.cat([torch.arange(3000), torch.arange(3000)]), True),
    ],
    ids = ["long", "short", "packed"],
)
@pytest.mark.parametrize("cp", [1, 2], ids = ["nocp", "ulysses2"])
def test_longrope_checkpoint_matches_transformers_phi3(positions, packed, cp):
    from transformers import Phi3Config
    from transformers.models.phi3.modeling_phi3 import Phi3RotaryEmbedding

    cos, sin = _unsloth_cos_sin(positions, packed, cp)
    ref_cos, ref_sin = Phi3RotaryEmbedding(Phi3Config(**copy.deepcopy(CONFIG)))(
        torch.zeros(1, positions.shape[0], DIM), positions[None]
    )
    n = cos.shape[0]
    torch.testing.assert_close(cos, ref_cos[0, :n], atol = 2e-3, rtol = 0)
    torch.testing.assert_close(sin, ref_sin[0, :n], atol = 2e-3, rtol = 0)


def test_longrope_honours_explicit_head_dim():
    from transformers.models.llama.modeling_llama import LlamaConfig, LlamaRotaryEmbedding

    config = dict(CONFIG, hidden_size = 32, num_attention_heads = 2, head_dim = DIM)
    positions = torch.arange(4097)
    cos, sin = _unsloth_cos_sin(positions, False, config = config)
    ref_cos, ref_sin = LlamaRotaryEmbedding(LlamaConfig(**copy.deepcopy(config)))(
        torch.zeros(1, positions.shape[0], DIM), positions[None]
    )
    torch.testing.assert_close(cos, ref_cos[0], atol = 2e-3, rtol = 0)
    torch.testing.assert_close(sin, ref_sin[0], atol = 2e-3, rtol = 0)


@pytest.mark.parametrize("length", [2048, 4098], ids = ["short", "long"])
def test_longrope_honours_attention_factor(length):
    from transformers.models.llama.modeling_llama import LlamaConfig, LlamaRotaryEmbedding

    config = copy.deepcopy(CONFIG)
    config["rope_scaling"]["attention_factor"] = 2.0
    positions = torch.arange(length)
    cos, sin = _unsloth_cos_sin(positions, False, config = config)
    ref_cos, ref_sin = LlamaRotaryEmbedding(LlamaConfig(**copy.deepcopy(config)))(
        torch.zeros(1, length, DIM), positions[None]
    )
    torch.testing.assert_close(cos, ref_cos[0], atol = 4e-3, rtol = 0)
    torch.testing.assert_close(sin, ref_sin[0], atol = 4e-3, rtol = 0)


def test_longrope_cp_alignment_padding_stays_short():
    from transformers import Phi3Config
    from transformers.models.phi3.modeling_phi3 import Phi3RotaryEmbedding

    caller = torch.cat([torch.arange(1), torch.arange(4096)])
    positions = torch.cat([caller, torch.tensor([4096])])
    cos, sin = _unsloth_cos_sin(positions, True, cp = 2, caller = caller.shape[0])
    ref_cos, ref_sin = Phi3RotaryEmbedding(Phi3Config(**copy.deepcopy(CONFIG)))(
        torch.zeros(1, caller.shape[0], DIM), caller[None]
    )
    n = cos.shape[0]
    torch.testing.assert_close(cos, ref_cos[0, :n], atol = 2e-3, rtol = 0)
    torch.testing.assert_close(sin, ref_sin[0, :n], atol = 2e-3, rtol = 0)


def test_longrope_factor_only_config_keeps_transformers_scaling():
    from transformers.models.llama.modeling_llama import LlamaConfig, LlamaRotaryEmbedding

    config = copy.deepcopy(CONFIG)
    del config["original_max_position_embeddings"]
    config["max_position_embeddings"] = 32768
    config["rope_scaling"]["factor"] = 8.0
    positions = torch.arange(2048)
    cos, sin = _unsloth_cos_sin(positions, False, config = config)
    ref_cos, ref_sin = LlamaRotaryEmbedding(LlamaConfig(**copy.deepcopy(config)))(
        torch.zeros(1, 2048, DIM), positions[None]
    )
    torch.testing.assert_close(cos, ref_cos[0], atol = 4e-3, rtol = 0)
    torch.testing.assert_close(sin, ref_sin[0], atol = 4e-3, rtol = 0)
