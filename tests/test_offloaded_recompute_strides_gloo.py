# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Gemma 4 E2B over two pipeline stages with compiled layers and offloaded gradient checkpointing. Each layer gets a slice
of one per-layer input. Offloading on several GPUs hands a recompute a dense copy of it, the compiled layer took another
graph than in the forward, and training stopped in the first backward (CheckpointError)."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _tiny_mm  # noqa: E402
import pp_gloo_train as script  # noqa: E402

# What a load on several GPUs sets up and a CPU load leaves out. The CPU has nothing to offload to: the hooks copy.
SEVERAL_GPUS = r"""
if cfg.get("several_gpus"):
    from unsloth.models import _block_compile as bc, vision
    def offloaded(x):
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
    recomputes, relax = [], bc._relax_strict_dynamic
    def note(inputs):
        if torch._C._current_graph_task_id() != -1:
            recomputes.append(1)
        return relax(inputs)
    bc._relax_strict_dynamic = note
    import atexit
    atexit.register(lambda: print("RECOMPUTED COMPILED LAYERS", len(recomputes), flush = True))
"""


def test_layers_that_take_slices_train_with_offloaded_checkpointing(tmp_path, monkeypatch):
    pytest.importorskip("trl")
    pytest.importorskip("transformers.models.gemma4")
    if tuple(int(x) for x in torch.__version__.split(".")[:2]) < (2, 13):
        pytest.skip("compiled layers over pipeline stages need torch 2.13")
    at = script.RUN.index("\ntrainer = ")
    monkeypatch.setattr(script, "RUN", script.RUN[:at] + SEVERAL_GPUS + script.RUN[at:])
    path = str(tmp_path / "model")
    script.checkpoint("llama", path)  # its tokenizer
    model = _tiny_mm.build("gemma4_e2b", lora = False, causal_lm = True)
    model.config.update(dict(pad_token_id = 1, eos_token_id = 2, bos_token_id = 3))
    model.generation_config.update(pad_token_id = 1, eos_token_id = 2, bos_token_id = 3)
    model.save_pretrained(path)
    # Two padded rows per micro-batch: one row alone has the same strides either way.
    kw = dict(
        trainer = "sft", rows = 48, gc = True, args = dict(per_device_train_batch_size = 8, max_steps = 2)
    )
    plain = script.train(str(tmp_path), "plain", path, "pp=2", 2, **kw)
    ranks = script.train(str(tmp_path), "ranks", path, "pp=2", 2, several_gpus = True, **kw)
    for rank, (res, want) in enumerate(zip(ranks, plain)):
        assert res["loss"] == pytest.approx(want["loss"], abs = 1e-4)
        for step, grads in want["grads"].items():
            # This small model's norms amplify rounding after an update.
            limit = 1e-2 if step else 1e-3
            script.close(res["grads"][step], grads, limit, f"rank {rank}, step {step}")
        ran = (tmp_path / f"ranks.{rank}.log").read_text().split("RECOMPUTED COMPILED LAYERS ")[1]
        assert int(ran.split()[0]) > 0
