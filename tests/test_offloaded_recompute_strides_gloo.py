# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Gemma 3n under DDP and Gemma 4 E2B over two pipeline stages, with compiled layers and offloaded gradient
checkpointing. Each layer gets a slice of one per-layer input. Offloading on several GPUs hands a recompute a dense copy
of it, the compiled layer took another graph than in the forward, and training stopped in the first backward."""

import os
import sys

import pytest
import torch
from packaging.version import Version

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _tiny_mm  # noqa: E402
import pp_gloo_train as script  # noqa: E402

# What a load on several GPUs sets up and a CPU load leaves out. The CPU has nothing to offload to: the hooks copy.
SEVERAL_GPUS = r"""
if cfg.get("several_gpus"):
    from unsloth.models import _block_compile as bc, vision
    slices = []
    def offloaded(x):
        if x.requires_grad and not x.is_contiguous():
            slices.append(1)
        return x.detach().clone(memory_format = torch.contiguous_format) if x.requires_grad else x.detach()
    vision._offload_activation_hooks = lambda owner = None: torch.autograd.graph.saved_tensors_hooks(offloaded, lambda x: x)
    installed = vision._install_non_reentrant_checkpoint(model, True)
    vision._bind_torch_checkpoint_funcs(model, installed)
    vision._wrap_gc_enable_non_reentrant(model, installed)
    available = torch.cuda.is_available
    torch.cuda.is_available = lambda: True
    try:
        assert bc.patch_block_compile(model)
    finally:
        torch.cuda.is_available = available
    import atexit
    def report():
        stats = bc.get_block_compile_stats().values()
        compiled, eager = (sum(s[k] for s in stats) for k in ("compiled", "fallback"))
        print("OFFLOADED SLICES", len(slices), compiled, eager, flush = True)
    atexit.register(report)
"""


def gemma3n(path):
    from transformers import Gemma3nForCausalLM, Gemma3nTextConfig

    os.unlink(os.path.join(path, "model.safetensors"))
    torch.manual_seed(0)
    config = Gemma3nTextConfig(
        vocab_size = 128,
        vocab_size_per_layer_input = 128,
        hidden_size = 32,
        hidden_size_per_layer_input = 8,
        intermediate_size = 64,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        sliding_window = 8,
        num_kv_shared_layers = 2,
        laurel_rank = 4,
        altup_num_inputs = 4,
        activation_sparsity_pattern = [0.0] * 4,
        layer_types = ["sliding_attention", "full_attention"] * 2,
        pad_token_id = 1,
        eos_token_id = 2,
        bos_token_id = 3,
        max_position_embeddings = 256,
    )
    Gemma3nForCausalLM(config).save_pretrained(path)


def gemma4_e2b(path):
    model = _tiny_mm.build("gemma4_e2b", lora = False, causal_lm = True)
    model.config.update(dict(pad_token_id = 1, eos_token_id = 2, bos_token_id = 3))
    model.generation_config.update(pad_token_id = 1, eos_token_id = 2, bos_token_id = 3)
    model.save_pretrained(path)


# Two padded rows per forward: one row alone has the same strides either way.
@pytest.mark.parametrize(
    "build, layout, trainer, rows",
    [
        pytest.param(gemma3n, "", "dpo", 2, id = "gemma3n-ddp"),
        pytest.param(gemma4_e2b, "pp=2", "sft", 8, id = "gemma4_e2b-stages"),
    ],
)
def test_layers_that_take_slices_train_with_offloaded_checkpointing(
    tmp_path, monkeypatch, build, layout, trainer, rows
):
    pytest.importorskip("trl")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("transformers.models." + build.__name__.split("_")[0])
    if tuple(int(x) for x in torch.__version__.split(".")[:2]) < (2, 13):
        pytest.skip("compiled layers over pipeline stages need torch 2.13")
    at = script.RUN.index("\ntrainer = ")
    monkeypatch.setattr(script, "RUN", script.RUN[:at] + SEVERAL_GPUS + script.RUN[at:])
    path = str(tmp_path / "model")
    script.checkpoint("llama", path)  # its tokenizer
    build(path)
    kw = dict(
        trainer = trainer, rows = 48, gc = True, args = dict(per_device_train_batch_size = rows, max_steps = 2)
    )
    plain = script.train(str(tmp_path), "plain", path, layout, 2, **kw)
    ranks = script.train(str(tmp_path), "ranks", path, layout, 2, several_gpus = True, **kw)
    # Below 5.6 Gemma 3n shares K/V through a finalizer dynamo cannot guard: its layers run eager.
    compiles = build is not gemma3n or Version(transformers.__version__) >= Version("5.6.0")
    offloaded = 0
    for rank, (res, want) in enumerate(zip(ranks, plain)):
        assert res["loss"] == pytest.approx(want["loss"], abs = 1e-4)
        for step, grads in want["grads"].items():
            # This small model's norms amplify rounding after an update.
            limit = 1e-2 if step else 1e-3
            script.close(res["grads"][step], grads, limit, f"rank {rank}, step {step}")
        log = (tmp_path / f"ranks.{rank}.log").read_text()
        slices, compiled, eager = map(int, log.split("OFFLOADED SLICES ")[1].split()[:3])
        offloaded += slices
        if compiles:
            assert compiled and not eager, log[-3000:]
    assert offloaded > 0
