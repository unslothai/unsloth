# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""generate() runs prompts uncompiled until enough batches have run to pay the compile back."""

import types

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

import unsloth  # noqa: F401
from unsloth.models import _prompt_compile, vision

if _prompt_compile.unsloth_eager_decode is None:
    pytest.skip("needs unsloth_zoo's unsloth_eager_decode", allow_module_level = True)

from unsloth_zoo.temporary_patches.utils import _eager_during_decode, eager_decode_active

LAYERS, WIDTH, PROMPT = 2, 32, 5
BATCH_WORK = 2 * PROMPT * LAYERS * WIDTH


@pytest.fixture
def model(monkeypatch):
    """A small model whose MLPs log (compiled or not, tokens) for each call of their compiled region."""
    monkeypatch.delenv("UNSLOTH_COMPILE_PROMPT", raising = False)
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = WIDTH,
        intermediate_size = 32,
        num_hidden_layers = LAYERS,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        max_position_embeddings = 64,
        pad_token_id = 0,
        eos_token_id = None,
    )
    model = LlamaForCausalLM(config).eval()
    model._old_generate = model.generate
    model.generate = types.MethodType(vision.unsloth_base_fast_generate, model)
    model.log, model.fail = [], []

    def region(mlp):
        plain = mlp.forward

        def run(kind, x):
            model.log.append((kind, x.shape[1]))
            if (kind, x.shape[1]) in model.fail:
                model.fail.clear()
                raise torch.OutOfMemoryError("CUDA out of memory (test)")
            return plain(x)

        return _eager_during_decode(lambda x: run("plain", x), lambda x: run("compiled", x))

    for layer in model.model.layers:
        layer.mlp.forward = region(layer.mlp)
    return model


def _run(
    model,
    rows,
    prompt = PROMPT,
    **kwargs,
):
    model.log.clear()
    ids = torch.arange(1, rows * prompt + 1).view(rows, prompt)
    kwargs = {"max_new_tokens": 3, "do_sample": False, **kwargs}
    out = model.generate(input_ids = ids, attention_mask = torch.ones_like(ids), **kwargs)
    assert not eager_decode_active() and not model._forward_hooks
    prompts = {kind for kind, tokens in model.log if tokens > 1}
    # A new token is not this rule's: it stays as it was.
    assert {kind for kind, tokens in model.log if tokens == 1} == {"compiled"}
    return prompts, out


def test_batches_compile_their_prompts_after_enough_of_them(model, monkeypatch):
    monkeypatch.setattr(_prompt_compile, "_COMPILE_AFTER", 2 * BATCH_WORK)
    runs = [_run(model, 2) for _ in range(4)]
    assert [kinds for kinds, _ in runs] == [{"plain"}, {"plain"}, {"compiled"}, {"compiled"}]
    assert all(torch.equal(out, runs[0][1]) for _, out in runs)


def test_one_prompt_never_compiles_and_does_not_count(model, monkeypatch):
    monkeypatch.setattr(_prompt_compile, "_COMPILE_AFTER", BATCH_WORK)
    assert all(_run(model, 1)[0] == {"plain"} for _ in range(4))
    assert _run(model, 2)[0] == {"plain"}
    assert _run(model, 2)[0] == {"compiled"}
    assert _run(model, 1)[0] == {"plain"}


@pytest.mark.parametrize(
    "kwargs", [{"num_return_sequences": 2, "do_sample": True}, {"num_beams": 2}]
)
def test_several_answers_to_one_prompt_are_a_batch(model, monkeypatch, kwargs):
    monkeypatch.setattr(_prompt_compile, "_COMPILE_AFTER", BATCH_WORK)
    assert [_run(model, 1, **kwargs)[0] for _ in range(2)] == [{"plain"}, {"compiled"}]


@pytest.mark.parametrize("flag, kind", [("1", "compiled"), ("0", "plain")])
def test_the_environment_variable_decides(model, monkeypatch, flag, kind):
    monkeypatch.setattr(_prompt_compile, "_COMPILE_AFTER", BATCH_WORK)
    monkeypatch.setenv("UNSLOTH_COMPILE_PROMPT", flag)
    assert all(_run(model, rows)[0] == {kind} for rows in (1, 2, 2, 2))


@pytest.mark.parametrize("rows", [1, 2])
def test_a_prompt_that_runs_out_of_memory_runs_again_compiled(model, rows):
    want = _run(model, rows)[1]
    model.fail.append(("plain", PROMPT))
    kinds, out = _run(model, rows)
    assert kinds == {"plain", "compiled"} and torch.equal(out, want)
    # That size and larger ones compile at once, smaller ones stay with the rule.
    assert _run(model, rows)[0] == {"compiled"}
    assert _run(model, rows, prompt = PROMPT + 1)[0] == {"compiled"}
    assert _run(model, rows, prompt = PROMPT - 1)[0] == {"plain"}


def test_running_out_of_memory_later_is_not_the_prompts_fault(model, monkeypatch):
    _run(model, 2)
    model.fail.append(("compiled", 1))
    with pytest.raises(torch.OutOfMemoryError):
        _run(model, 2)
    assert not eager_decode_active() and not model._forward_hooks
    assert _run(model, 2)[0] == {"plain"}


def test_no_prompt_compiles_after_running_out_of_memory_when_that_is_off(model, monkeypatch):
    monkeypatch.setenv("UNSLOTH_COMPILE_PROMPT", "0")
    model.fail.append(("plain", PROMPT))
    with pytest.raises(torch.OutOfMemoryError):
        _run(model, 2)
    assert "compiled" not in {kind for kind, _ in model.log}


def test_every_chunk_of_a_prompt_runs_uncompiled(model):
    kinds, _ = _run(model, 2, prompt = 8, prefill_chunk_size = 4)
    assert kinds == {"plain"}


def test_deepseek_v41_keeps_its_own_rule(model):
    model.config.model_type = "deepseek_v41_text"
    ids = torch.ones(2, 4, dtype = torch.long)
    assert not _prompt_compile.PromptPass(model, ids, {}).uncompiled
