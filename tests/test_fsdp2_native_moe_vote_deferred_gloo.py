# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2, 2 gloo ranks, tiny Qwen3-MoE: the unused expert vote read back once per backward (deferred to an
autograd final callback) gives the same gradients, the same None gradients and the same counters as reading it back
in every MoE group's post_backward, with fewer host read backs. Covers expert use that changes between micro-batches
(a sharded gradient from an earlier micro-batch must survive) and no_sync gradient accumulation."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_layout_agree_gloo import _init, _spawn  # noqa: E402
from test_fsdp2_native_moe_unused_experts_gloo import REPO, _ids, _model  # noqa: E402
from test_fsdp2_native_units import _build, _load_native  # noqa: E402

# micro-batch -> rank -> routed experts (4 experts, top 2): expert 3 never routed, expert 2 only in micro-batch 0.
ROUTES = {0: {0: (0, 1), 1: (0, 2)}, 1: {0: (0, 1), 1: (0, 1)}}
COUNTERS = ("FSDP2_UNUSED_ZERO_FILLS", "FSDP2_UNUSED_SKIPPED", "FSDP2_UNUSED_VOTES")


def _route(model, rank, micro):
    for name, module in model.named_modules():
        if name.endswith("mlp.gate") and isinstance(module, torch.nn.Linear):

            def hook(mod, args, output):
                bias = torch.full((mod.out_features,), -30.0)
                bias[list(ROUTES[micro[0]][rank])] = 30.0
                return output + bias.to(output.dtype)

            module.register_forward_hook(hook)


def _run(native, lora, mode, rank):
    from torch.distributed.tensor import DTensor

    torch.manual_seed(0)
    model = _model(lora)
    native.shard_model(model, native.FSDP2Config(param_dtype = torch.float32))
    micro = [0]
    _route(model, rank, micro)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr = 1e-2, weight_decay = 0.1
    )
    before = {k: getattr(native, k)[0] for k in COUNTERS}
    reads = [0]
    tolist = torch.Tensor.tolist

    def counting_tolist(self):
        reads[0] += 1
        return tolist(self)

    grads = []
    for _ in range(2):
        for i in range(2):
            micro[0] = i
            ids = _ids(rank, i)
            ctx = (
                native._no_grad_sync(model) if mode == "no_sync" and i == 0 else torch.enable_grad()
            )
            with ctx:
                loss = model(input_ids = ids, labels = ids, use_cache = False).loss
                torch.Tensor.tolist = counting_tolist
                try:
                    loss.backward()
                finally:
                    torch.Tensor.tolist = tolist
        grads.append(
            {
                n: None
                if p.grad is None
                else (p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad).clone()
                for n, p in model.named_parameters()
                if p.requires_grad
            }
        )
        opt.step()
        opt.zero_grad(set_to_none = True)
    counts = {k: getattr(native, k)[0] - v for k, v in before.items()}
    return grads, counts, reads[0]


def _worker(rank, world, port, out, path):
    dist = _init(rank, world, port, {"UNSLOTH_FSDP2_GA_SYNC": "skip"})
    try:
        native = _load_native()
        res = {}
        for lora in (False, True):
            for mode in ("no_sync", "every_micro"):
                for defer in ("0", "1"):
                    os.environ["UNSLOTH_FSDP2_UNUSED_VOTE_DEFER"] = defer
                    res[(lora, mode, defer)] = _run(native, lora, mode, rank)
        if rank == 0:
            torch.save(res, path)
            out.put("ok")
    except Exception as exc:
        import traceback
        out.put({"error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"[:3000]})
    finally:
        dist.destroy_process_group()


def test_deferred_unused_vote_matches_eager_vote(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    model = _build(REPO, "AutoModelForCausalLM")
    if not isinstance(getattr(model.model.layers[0].mlp, "experts", None), torch.nn.ModuleList):
        pytest.skip(
            reason = "transformers 5.x: fused 3D experts always get a gradient, nothing to vote on"
        )
    path = str(tmp_path / "moe_vote_deferred.pt")
    payloads = _spawn(_worker, path)
    assert payloads == ["ok"], payloads
    res = torch.load(path)
    bad = []
    for lora in (False, True):
        for mode in ("no_sync", "every_micro"):
            eager_grads, eager_counts, eager_reads = res[(lora, mode, "0")]
            grads, counts, reads = res[(lora, mode, "1")]
            print("MOE_VOTE_DEFERRED", lora, mode, counts, "read backs", eager_reads, "->", reads)
            if counts != eager_counts:
                bad.append((lora, mode, "counters", eager_counts, counts))
            if not counts["FSDP2_UNUSED_SKIPPED"] or not counts["FSDP2_UNUSED_ZERO_FILLS"]:
                bad.append((lora, mode, "vote not engaged", counts))
            if not reads < eager_reads:
                bad.append((lora, mode, "read backs", eager_reads, reads))
            for step, (a, b) in enumerate(zip(eager_grads, grads)):
                assert a.keys() == b.keys()
                for n in a:
                    if (a[n] is None) != (b[n] is None) or (
                        a[n] is not None and not torch.equal(a[n], b[n])
                    ):
                        bad.append((lora, mode, step, n))
    assert not bad, bad[:10]
