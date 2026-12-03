# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""One gloo rank for test_ddp_layerdrop_anchor.py: DDP(find_unused_parameters = True) over a layer-skipping
model whose micro-batch can drop every trainable layer while the loss keeps a graph through the inputs."""

from __future__ import annotations

import os
import types

from _ddp_comm_defaults_worker import load_defaults

# Layers each micro-batch keeps: [step][micro-batch] per rank. Step 1's synced micro-batch drops every layer on
# rank 0 (rank 1 keeps layer 0), step 2 runs normally, step 3 drops every layer on both ranks (synced).
PLANS = {
    0: [[[1], []], [[0], [0, 1]], [[1], []]],
    1: [[[1], [0]], [[0, 1], [1]], [[0], []]],
}
# No gradient accumulation: rank 0 drops every layer in step 2 while rank 1 keeps layer 0. Without the anchor
# rank 1's all-reduce pairs with rank 0's next step, so gradients go wrong silently before anything raises.
PLANS_NO_GA = {
    0: [[[0, 1]], [[]], [[0, 1]], [[0, 1]]],
    1: [[[0, 1]], [[0]], [[0, 1]], [[0, 1]]],
}
# Step 2: rank 0 drops every layer (anchored) while rank 1 keeps only layer 1, so layer 0 (the anchor) gets no
# gradient on any rank: one process leaves its grad None and AdamW does not step it.
PLANS_ANCHOR_UNUSED = {
    0: [[[0, 1]], [[]], [[0, 1]]],
    1: [[[0, 1]], [[1]], [[0, 1]]],
}
VOCAB, HIDDEN = 16, 8


def build():
    import torch
    from transformers.modeling_outputs import CausalLMOutput

    class LayerDropToy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(layerdrop = 0.5)
            self.embed = torch.nn.Embedding(VOCAB, HIDDEN)
            self.layers = torch.nn.ModuleList(torch.nn.Linear(HIDDEN, HIDDEN) for _ in range(2))
            self.head = torch.nn.Linear(HIDDEN, VOCAB)
            self.embed.weight.requires_grad_(False)
            self.head.requires_grad_(False)
            self.plan = []

        def forward(self, input_ids, labels):
            # PEFT's enable_input_require_grads: the embeddings' output carries a graph.
            hidden = self.embed(input_ids).requires_grad_()
            for i in self.plan.pop(0):
                hidden = hidden + self.layers[i](hidden)
            logits = self.head(hidden)
            loss = torch.nn.functional.cross_entropy(logits.view(-1, VOCAB), labels.view(-1))
            return CausalLMOutput(loss = loss, logits = logits)

    torch.manual_seed(0)
    return LayerDropToy()


def batch(rank, step, micro):
    import torch

    g = torch.Generator().manual_seed(1000 * rank + 10 * step + micro)
    ids = torch.randint(0, VOCAB, (2, 6), generator = g)
    return ids, torch.roll(ids, -1, 1)


def run_rank(
    rank,
    port,
    queue,
    anchor,
    plans = None,
):
    import torch
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
    torch.set_num_threads(1)
    import datetime

    plans = plans or PLANS
    out = {"grads": []}
    try:
        dist.init_process_group(
            "gloo", rank = rank, world_size = 2, timeout = datetime.timedelta(seconds = 30)
        )
        defaults = load_defaults()
        model = build()
        ddp = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters = True)
        if anchor:
            out["installed"] = defaults.install_ddp_skip_anchor(model)
        for step, plan in enumerate(plans[rank]):
            for micro, keep in enumerate(plan):
                model.plan.append(keep)
                ids, labels = batch(rank, step, micro)
                sync = micro == len(plan) - 1
                ctx = torch.enable_grad() if sync else ddp.no_sync()
                with ctx:
                    loss = ddp(input_ids = ids, labels = labels).loss / len(plan)
                    loss.backward()
            out["grads"].append(
                # Plain lists: tensors through a spawn queue need the sender alive.
                [None if p.grad is None else p.grad.tolist() for p in model.layers.parameters()]
            )
            model.zero_grad(set_to_none = True)
        out["anchored"] = defaults.DDP_SKIP_ANCHOR_STATS["anchored"]
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        queue.put((rank, out))
        if dist.is_initialized():
            dist.destroy_process_group()


def reference(plans = None):
    """One process: per step, each rank's micro-batch losses on its own, then the average of the two ranks."""
    import torch

    plans = plans or PLANS
    model = build()
    steps = []
    for step in range(len(plans[0])):
        per_rank = []
        for rank in range(2):
            model.zero_grad(set_to_none = True)
            plan = plans[rank][step]
            for micro, keep in enumerate(plan):
                model.plan.append(keep)
                ids, labels = batch(rank, step, micro)
                loss = model(input_ids = ids, labels = labels).loss / len(plan)
                if loss.requires_grad:
                    loss.backward()
            per_rank.append([p.grad for p in model.layers.parameters()])
        steps.append(
            [
                None
                if a is None and b is None
                else ((a if a is not None else 0) + (b if b is not None else 0)) / 2
                for a, b in zip(*per_rank)
            ]
        )
    return steps
