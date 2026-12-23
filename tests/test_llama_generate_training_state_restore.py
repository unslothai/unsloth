# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""unsloth_fast_generate restores training mode and gradient checkpointing when generate() raises.

Reads llama.py: importing unsloth needs an accelerator, so the function runs against stubs."""

import ast
import contextlib
import inspect
import sys
import types
from pathlib import Path

import pytest
import torch

LLAMA = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "llama.py"
PKG = "_unsloth_generate_restore_pkg"


class _Block(torch.nn.Module):
    gradient_checkpointing = "unsloth"


class _Model(torch.nn.Module):
    def __init__(self, error = None):
        super().__init__()
        self.block = _Block()
        self.config = types.SimpleNamespace(eos_token_id = 0, max_position_embeddings = 16)
        self.error = error

    def forward(
        self,
        input_ids = None,
        logits_to_keep = None,
    ):
        pass

    def _old_generate(self, *args, **kwargs):
        if self.error is not None:
            raise self.error
        return "tokens"


class _FastLlamaModel:
    calls = []

    @staticmethod
    def for_inference(model):
        _FastLlamaModel.calls.append(("inference", None))
        model.eval()
        model.block.gradient_checkpointing = False

    @staticmethod
    def for_training(model, use_gradient_checkpointing = None):
        _FastLlamaModel.calls.append(("training", use_gradient_checkpointing))
        model.train()
        model.block.gradient_checkpointing = use_gradient_checkpointing


def _graphs(enabled = False, events = None):
    g = types.SimpleNamespace(EAGER_REDOS = 0, HELD = "_unsloth_decode_graphs_held")
    g.generate_scope = g.eager_scope = lambda: contextlib.nullcontext()
    g.plan_scope = lambda plan, **_kw: contextlib.nullcontext()
    g.enabled = lambda: enabled
    g.default_covers = lambda self: True
    g.decode_batch = lambda bsz, kwargs, gen_cfg: bsz
    g.short_call = lambda self, plan_len, prompt_len, bsz: False
    g.plan_call = lambda *a, **k: ("graph", "tok")
    g.start_generation = lambda plan_len: events.append("start") if events is not None else None
    g.end_generation = lambda: events.append("end") if events is not None else None
    g.record_need = lambda self, tok: None
    g.release_for_training = lambda self: (
        events.append("release_for_training") if events is not None else None
    )
    g.release = lambda self: events.append("release") if events is not None else None
    g.keep_only = lambda self, expected: None
    g.generate_with_fallback = lambda self, gen, graphs, args, kwargs, fold: gen(*args, **kwargs)
    return g


def _build_generate(
    monkeypatch,
    *,
    graphs = None,
    eval_state_fn = None,
    restore_eval_fn = None,
):
    pkg = types.ModuleType(PKG)
    pkg.__path__ = []
    gguf = types.ModuleType(PKG + ".gguf_packed")
    gguf.keep_gguf_int8_codes = lambda keep: contextlib.nullcontext()
    monkeypatch.setitem(sys.modules, PKG, pkg)
    monkeypatch.setitem(sys.modules, PKG + ".gguf_packed", gguf)
    _FastLlamaModel.calls = []
    src = LLAMA.read_text(encoding = "utf-8")
    fn = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.FunctionDef) and n.name == "unsloth_fast_generate"
    )
    ns = dict(
        __name__ = PKG + ".llama", __package__ = PKG, sys = sys, torch = torch,
        inspect = inspect, contextlib = contextlib, FastLlamaModel = _FastLlamaModel,
        _decode_graphs = graphs if graphs is not None else _graphs(),
        CACHE_KWARG_NAMES = ("past_key_values",), KV_CACHE_INCREMENT = 256,
        _get_dtype = lambda dtype: torch.bfloat16, dtype_from_config = lambda config: None,
        _set_generate_param = lambda kwargs, key, value, **_: kwargs.__setitem__(key, value),
        _ensure_cache_is_dynamic = lambda cache: cache,
        _generation_plan_len = lambda self, args, kwargs: 16,
        _generation_input_ids = lambda args, kwargs: kwargs.get("input_ids"),
        output_cache = lambda out: None,
        generation_checkpointing_mode = lambda model, refresh = False: "unsloth",
        eval_generate_state = eval_state_fn or (lambda model: None),
        restore_eval_generate_state = restore_eval_fn or (lambda *a, **k: None),
        fp8_lora_attached = lambda model: False,
        reattach_fp8_lora_on_train = lambda model: None,
        _get_inference_mode_context_manager = lambda model: torch.inference_mode(),
        DEVICE_TYPE_TORCH = "cpu", _lora_fold_generate = lambda *a, **k: contextlib.nullcontext(),
    )  # fmt: skip
    exec(compile(ast.Module([fn], []), str(LLAMA), "exec"), ns)
    return ns["unsloth_fast_generate"]


@pytest.fixture
def generate(monkeypatch):
    return _build_generate(monkeypatch)


@pytest.mark.parametrize(
    "error, kwargs",
    [
        (RuntimeError("CUDA out of memory"), {"max_new_tokens": 4}),
        (None, {"max_new_tokens": 64}),  # exceeds max_position_embeddings: ValueError
    ],
)
def test_training_state_restored_when_generate_raises(generate, error, kwargs):
    model = _Model(error).train()
    ids = torch.zeros(1, 4, dtype = torch.long)
    with pytest.raises(RuntimeError if error is not None else ValueError):
        generate(model, input_ids = ids, **kwargs)
    assert model.training and model.block.gradient_checkpointing == "unsloth"
    assert _FastLlamaModel.calls == [("inference", None), ("training", "unsloth")]


def test_training_state_restored_once_after_generate(generate):
    model = _Model().train()
    assert generate(model, input_ids = torch.zeros(1, 4, dtype = torch.long)) == "tokens"
    assert model.training and model.block.gradient_checkpointing == "unsloth"
    assert _FastLlamaModel.calls == [("inference", None), ("training", "unsloth")]


def test_eval_model_stays_in_eval_when_generate_raises(generate):
    model = _Model(RuntimeError("boom")).eval()
    with pytest.raises(RuntimeError):
        generate(model, input_ids = torch.zeros(1, 4, dtype = torch.long))
    assert not model.training
    assert _FastLlamaModel.calls == [("inference", None), ("training", "unsloth")]


def test_graphs_released_and_training_restored_when_generate_raises(monkeypatch):
    events = []
    gen = _build_generate(monkeypatch, graphs = _graphs(enabled = True, events = events))
    model = _Model(RuntimeError("boom")).train()
    with pytest.raises(RuntimeError):
        gen(model, input_ids = torch.zeros(1, 4, dtype = torch.long))
    assert events == ["start", "end", "release_for_training"]
    assert model.training and model.block.gradient_checkpointing == "unsloth"


def test_eval_state_restored_without_for_training_when_generate_raises(monkeypatch):
    sentinel = object()
    restored = []
    gen = _build_generate(
        monkeypatch,
        eval_state_fn = lambda model: sentinel,
        restore_eval_fn = lambda model, state, release_decode = True: restored.append(
            (state, release_decode)
        ),
    )
    model = _Model(RuntimeError("boom")).eval()
    with pytest.raises(RuntimeError):
        gen(model, input_ids = torch.zeros(1, 4, dtype = torch.long))
    assert restored == [(sentinel, False)]
    assert not model.training
    assert _FastLlamaModel.calls == [("inference", None)]
