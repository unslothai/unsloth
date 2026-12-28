# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The loss scores rollouts with the trainer's temperature over the full vocabulary."""

from __future__ import annotations

import ast
import copy
import functools
import inspect
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

RL_SOURCE = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl.py"
# generation_config.json of unsloth/<name>.
PUBLISHED = {
    "Qwen2.5-VL-7B-Instruct": dict(temperature = 1e-06, repetition_penalty = 1.05),
    "Qwen3-4B": dict(temperature = 0.6, top_k = 20, top_p = 0.95),
    "Qwen3-4B-Instruct-2507": dict(temperature = 0.7, top_k = 20, top_p = 0.8),
    "gemma-3-1b-it": dict(top_k = 64, top_p = 0.95),
    "gpt-oss-20b": dict(),
}


@contextmanager
def _trl_unwrap(model, *args, **kwargs):
    yield model


def _rollout_scope():
    tree = ast.parse(RL_SOURCE.read_text(encoding = "utf-8"))
    names = (
        "_generate_accepts_use_model_defaults",
        "_ban_rows_without_token",
        "_caller_sampling_only",
    )
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    patch_rl = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "PatchRL")
    body += [
        n
        for n in ast.walk(patch_rl)
        if isinstance(n, ast.FunctionDef) and n.name == "unsloth_unwrap_model_for_generation"
    ]
    namespace = {
        "contextmanager": contextmanager,
        "copy": copy,
        "functools": functools,
        "inspect": inspect,
        "torch": torch,
        "unwrap_model_for_generation": _trl_unwrap,
        "FastLanguageModel": SimpleNamespace(
            for_inference = lambda model: model.eval(),
            for_training = lambda model, use_gradient_checkpointing: model.train(),
        ),
        "_decode_graphs": SimpleNamespace(
            rl_generation = nullcontext, release_for_training = lambda model: None
        ),
    }
    exec(compile(ast.Module(body = body, type_ignores = []), str(RL_SOURCE), "exec"), namespace)
    return namespace["unsloth_unwrap_model_for_generation"]


def _model(**generation):
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    model = transformers.LlamaForCausalLM(config)
    with torch.no_grad():
        model.lm_head.weight.mul_(20)
    model.generation_config = transformers.GenerationConfig(
        do_sample = True, eos_token_id = 3, pad_token_id = 0, **generation
    )
    return model.train()


def _rollout(model, **sampling):
    settings = dict(temperature = 1.0, top_p = 1.0, top_k = None, min_p = None, repetition_penalty = 1.0)
    settings.update(sampling)
    config = transformers.GenerationConfig(
        max_new_tokens = 6,
        do_sample = True,
        pad_token_id = 0,
        bos_token_id = 1,
        eos_token_id = None,
        **settings,
    )
    ids = torch.arange(5, 13).view(2, 4)
    torch.manual_seed(1)
    with _rollout_scope()(model, None) as unwrapped, torch.no_grad():
        return unwrapped.generate(
            input_ids = ids,
            attention_mask = torch.ones_like(ids),
            generation_config = config,
            return_dict_in_generate = True,
            output_scores = True,
        )


@pytest.mark.parametrize("top_k", [None, 0], ids = ["top_k None (TRL to 0.26)", "top_k 0"])
@pytest.mark.parametrize("name", PUBLISHED)
def test_tokens_are_drawn_with_the_log_probs_the_loss_scores(name, top_k):
    model = _model(**PUBLISHED[name])
    published = model.generation_config.to_dict()
    out = _rollout(model, top_k = top_k)
    drawn = torch.stack(out.scores, 1).log_softmax(-1)
    with torch.no_grad():
        logits = model(input_ids = out.sequences).logits[:, 3:-1]
    ended = (out.sequences[:, 4:] == 3).long().cumsum(1) - (out.sequences[:, 4:] == 3).long() > 0
    torch.testing.assert_close(
        drawn[~ended],
        logits.log_softmax(-1)[~ended],
        rtol = 0,
        atol = 1e-4,
        msg = lambda m: f"{name}: {m}",
    )
    assert (
        model.generation_config.to_dict() == published
    ), "the checkpoint's own settings were changed"


def test_the_trainers_own_sampling_limits_are_kept():
    out = _rollout(_model(**PUBLISHED["Qwen3-4B"]), temperature = 0.5, top_k = 5)
    assert all(int(torch.isfinite(s).sum(-1).max()) == 5 for s in out.scores)


def test_end_token_still_comes_from_the_model():
    model = _model(**PUBLISHED["Qwen3-4B"])
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.weight[3] = 0
    out = _rollout(model, temperature = 1.0)
    rows = out.sequences[:, 4:].tolist()
    assert all(set(row[row.index(3) + 1 :]) <= {0} for row in rows if 3 in row)


@pytest.mark.parametrize("trainer_bans", [None, [7]], ids = ["tokenizer", "processor"])
def test_rows_without_a_token_are_never_sampled(trainer_bans):
    """With a processor TRL passes `suppress_tokens = [image_token_id]`."""
    tokenizer_utils = pytest.importorskip("unsloth_zoo.tokenizer_utils")
    model = _model()
    tokenizer_utils._suppress_padded_rows(model, 100, 128)
    with torch.no_grad():
        model.lm_head.weight[100:] *= 5
    own = model.generation_config.to_dict()
    out = _rollout(model, suppress_tokens = trainer_bans)
    for scores in out.scores:
        assert torch.isinf(scores[:, 100:]).all()
        assert bool(torch.isinf(scores[:, 7]).all()) == (trainer_bans is not None)
    assert int(out.sequences[:, 4:].max()) < 100
    assert trainer_bans in (None, [7]) and model.generation_config.to_dict() == own


@pytest.mark.parametrize("padded", [None, [100, 101]], ids = ["unpadded", "padded"])
@pytest.mark.parametrize("trainer_bans", [None, [7]], ids = ["tokenizer", "processor"])
def test_continuous_batching_gets_the_rows_without_a_token(trainer_bans, padded):
    model = _model()
    model.config.unsloth_vocab_pad_ids = padded
    seen = []
    original = model.generate_batch = lambda inputs, generation_config: seen.append(
        generation_config
    )
    config = transformers.GenerationConfig(suppress_tokens = trainer_bans)
    with _rollout_scope()(model, None) as unwrapped:
        unwrapped.generate_batch([[5, 6]], generation_config = config)
    assert (seen[0] is config) == (padded is None)
    assert (seen[0].suppress_tokens or []) == (trainer_bans or []) + (padded or [])
    assert config.suppress_tokens == trainer_bans and model.generate_batch is original
