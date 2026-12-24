# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Block compiled and checkpointed training returns the plain model's gradients in every step, family by family.

A graph that no longer fits its layer gives the right loss and wrong gradients, so only the gradients show it. Small
random models of the real classes, float32, Dynamo with a pass-through backend. Lengths repeat (graphs are reused) and
change (graphs are traced again), and an evaluation runs between two steps."""

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

_SMALL = dict(
    vocab_size = 64,
    hidden_size = 32,
    intermediate_size = 48,
    num_hidden_layers = 2,
    num_attention_heads = 2,
    num_key_value_heads = 1,
    head_dim = 16,
    pad_token_id = 0,
    bos_token_id = 1,
    eos_token_id = 2,
)
_MIXED = dict(layer_types = ["sliding_attention", "full_attention"], sliding_window = 8)
_HYBRID = dict(
    layer_types = ["linear_attention", "full_attention"],
    linear_num_key_heads = 2,
    linear_num_value_heads = 2,
    linear_key_head_dim = 16,
    linear_value_head_dim = 16,
)
_MOE = dict(num_experts = 4, num_experts_per_tok = 2, moe_intermediate_size = 24)

FAMILIES = {
    "llama": {},
    "mistral": dict(sliding_window = 8),
    "qwen3": {},
    "gemma3_text": _MIXED,
    "gemma4_text": dict(
        _MIXED,
        num_hidden_layers = 4,
        layer_types = ["sliding_attention", "full_attention"] * 2,
        num_kv_shared_layers = 2,
        vocab_size_per_layer_input = 64,
        hidden_size_per_layer_input = 8,
    ),
    "gemma3n_text": dict(
        _MIXED,
        num_hidden_layers = 4,
        layer_types = ["sliding_attention", "full_attention"] * 2,
        num_kv_shared_layers = 2,
        vocab_size_per_layer_input = 64,
        hidden_size_per_layer_input = 8,
        activation_sparsity_pattern = [0.0] * 4,
        laurel_rank = 4,
    ),
    "glm4": {},
    "qwen3_moe": dict(_MOE, decoder_sparse_step = 1),
    "qwen3_5_text": _HYBRID,
    "qwen4_moe_text": dict(_HYBRID, **_MOE, shared_expert_intermediate_size = 24),
    "glm4_moe": dict(
        n_routed_experts = 4,
        num_experts_per_tok = 2,
        moe_intermediate_size = 24,
        n_shared_experts = 1,
        first_k_dense_replace = 1,
        n_group = 1,
        topk_group = 1,
    ),
    "lfm2": dict(layer_types = ["conv", "full_attention"], block_auto_adjust_ff_dim = False),
}

_CHILD = r"""
import copy, functools, json, sys, time, traceback
import torch
import unsloth
from transformers import AutoConfig, AutoModelForCausalLM
from torch.utils.checkpoint import checkpoint
from unsloth.models import _block_compile as bc
from unsloth_zoo.gradient_checkpointing import unsloth_gradient_checkpoint

torch.set_num_threads(1)
real, graphs = torch.compile, []
bc._forced_float32 = lambda *args: False
CHECKPOINTS = {
    "reentrant": unsloth_gradient_checkpoint,
    "non_reentrant": functools.partial(checkpoint, use_reentrant = False),
}


def backend(gm, inputs):
    graphs.append(gm)
    return gm


def pass_through(fn, **kwargs):
    kept = {k: v for k, v in kwargs.items() if k in ("isolate_recompiles", "recompile_limit")}
    return real(fn, backend = backend, **kept)


def batches():
    for step, length in enumerate((9, 9, 12, 9)):
        ids = torch.randint(3, 64, (2, length), generator = torch.Generator().manual_seed(step))
        mask = torch.ones_like(ids)
        mask[1, 6:] = 0
        yield dict(input_ids = ids, attention_mask = mask, labels = ids.masked_fill(mask == 0, -100))


def gradients(model):
    out = []
    for step, batch in enumerate(batches()):
        if step == 3:
            with torch.no_grad():
                model.eval()(**batch, use_cache = False)
            model.train()
        model.zero_grad(set_to_none = True)
        model(**batch, use_cache = False).loss.backward()
        out.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
    return out


def error(found, plain):
    if found.keys() != plain.keys():
        return 1.0
    off = sum(float((found[n] - g).double().square().sum()) for n, g in plain.items())
    return (off / sum(float(g.double().square().sum()) for g in plain.values())) ** 0.5


def family(kind, options):
    torch.manual_seed(0)
    config = AutoConfig.for_model(kind, **options)
    config._attn_implementation = "sdpa"
    if kind == "gemma3n_text":
        from unsloth_zoo.temporary_patches import gemma3n

        gemma3n.patch_Gemma3nTextAttention_kv_sharing()
    model = AutoModelForCausalLM.from_config(config).float().train()
    plain, found = gradients(copy.deepcopy(model)), {}
    for name, function in CHECKPOINTS.items():
        torch._dynamo.reset()
        graphs.clear()
        copied = copy.deepcopy(model)
        copied._unsloth_forced_float32 = False
        available, torch.compile, torch.cuda.is_available = torch.cuda.is_available, pass_through, lambda: True
        try:
            wrapped = bc.patch_block_compile(copied)
        finally:
            torch.compile, torch.cuda.is_available = real, available
        layers = [layer for layer, _ in bc._layers(copied)]
        for layer in layers:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = function
        copied.enable_input_require_grads()
        errors = [error(a, b) for a, b in zip(gradients(copied), plain)]
        eager = sum(layer.__dict__.get("_unsloth_block_mode") == bc._OFF for layer in layers)
        found[name] = dict(errors = errors, graphs = len(graphs), eager = eager)
    return found


for kind, options in json.loads(sys.argv[1]).items():
    start = time.time()
    try:
        result = family(kind, options)
    except Exception as e:
        missing = isinstance(e, (KeyError, ValueError)) and kind in str(e)
        result = dict(missing = str(e)[:200]) if missing else dict(failed = traceback.format_exc()[-3000:])
    print("RESULT " + json.dumps([kind, result, round(time.time() - start, 1)]), flush = True)
"""


@pytest.fixture(scope = "module")
def results():
    # One process for all families: the import costs more than a family, and the wrapped classes stay out of this one.
    from unsloth.models import _block_compile

    if not _block_compile._torch_supported():
        pytest.skip("this torch is not block compiled")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE")
    }
    env.update(CUDA_VISIBLE_DEVICES = "", UNSLOTH_ALLOW_CPU = "1", UNSLOTH_FORCE_FLOAT32 = "0")
    families = {kind: {**_SMALL, **options} for kind, options in FAMILIES.items()}
    out = subprocess.run(
        [sys.executable, "-c", _CHILD, json.dumps(families)],
        capture_output = True,
        text = True,
        env = env,
    )
    lines = [line for line in out.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, out.stdout[-2000:] + out.stderr[-4000:]
    return {kind: found for kind, found, _ in map(json.loads, (line[7:] for line in lines))}


@pytest.mark.parametrize("kind", FAMILIES)
def test_gradients_equal_the_plain_model(results, kind):
    found = results[kind]
    if "missing" in found:
        pytest.skip(f"this transformers has no {kind}")
    assert "failed" not in found, found["failed"]
    for name, setting in found.items():
        assert setting["graphs"] and not setting["eager"], (name, setting)
        assert max(setting["errors"]) < 1e-3, (name, setting)
