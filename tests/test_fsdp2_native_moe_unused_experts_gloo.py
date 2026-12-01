# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 on a ModuleList mixture of experts (transformers 4.x Qwen3-MoE) whose routing differs
per rank: rank 0 routes every token to experts {0, 1}, rank 1 to {2, 3}. An unrouted expert gets no
gradient, so without zero gradients for unused parameters the ranks reduce-scatter different
parameter sets (an error, a hang or wrong sums). gloo CPU world of 2; gradients must match the
single process average of both ranks' losses, for full fine-tuning and LoRA, with and without
gradient accumulation."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_layout_agree_gloo import _init, _spawn  # noqa: E402
from test_fsdp2_native_units import _build, _load_native  # noqa: E402

REPO = "trl-internal-testing/tiny-Qwen3MoeForCausalLM"
EXPERTS = {0: (0, 1), 1: (2, 3)}  # rank -> the only experts its tokens reach
MICRO = 2


def _route(model, rank):
    """Bias each gate so this rank's tokens reach only EXPERTS[rank]."""
    handles = []
    for name, module in model.named_modules():
        if name.endswith("mlp.gate") and isinstance(module, torch.nn.Linear):
            bias = torch.full((module.out_features,), -30.0)
            bias[list(EXPERTS[rank])] = 30.0

            def hook(
                mod,
                args,
                output,
                bias = bias,
            ):
                return output + bias.to(output.dtype)

            handles.append(module.register_forward_hook(hook))
    assert handles, "no MoE gate found"
    return handles


def _model(lora):
    model = _build(REPO, "AutoModelForCausalLM")
    if lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                r = 4,
                lora_alpha = 8,
                lora_dropout = 0.0,
                target_modules = ["gate_proj", "up_proj", "down_proj"],
            ),
        )
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.normal_(0, 0.02, generator = g)
    return model


def _ids(rank, i):
    return torch.randint(3, 1000, (2, 8), generator = torch.Generator().manual_seed(100 * rank + i))


def _reference(lora, world):
    """One process: the mean over ranks of each rank's summed micro-batch losses."""
    model = _model(lora)
    for r in range(world):
        handles = _route(model, r)
        for i in range(MICRO):
            ids = _ids(r, i)
            (model(input_ids = ids, labels = ids, use_cache = False).loss / world).backward()
        for h in handles:
            h.remove()
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def _run(native, lora, fit, rank, world):
    from torch.distributed.tensor import DTensor

    os.environ["UNSLOTH_FSDP2_GA_SYNC"] = "skip"  # unused on one micro-batch, then the reduce
    model = _model(lora)
    native.shard_model(model, native.FSDP2Config(param_dtype = torch.float32, fit_layout = fit))
    _route(model, rank)
    for i in range(MICRO):
        ids = _ids(rank, i)
        ctx = native._no_grad_sync(model) if i < MICRO - 1 else torch.enable_grad()
        with ctx:
            model(input_ids = ids, labels = ids, use_cache = False).loss.backward()
    grads = {
        n: (p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad).clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }
    return grads, int(getattr(native, "FSDP2_UNUSED_ZERO_FILLS", [0])[0])


def _worker(rank, world, port, out, path):
    import datetime
    dist = _init(rank, world, port)
    try:
        native = _load_native()
        res = {}
        for lora, fit in ((False, False), (True, False), (True, True)):
            before = int(getattr(native, "FSDP2_UNUSED_ZERO_FILLS", [0])[0])
            grads, fills = _run(native, lora, fit, rank, world)
            res[(lora, fit)] = {
                "grads": grads,
                "fills": fills - before,
                "ref": _reference(lora, world),
            }
            dist.monitored_barrier(timeout = datetime.timedelta(seconds = 60))
        if rank == 0:
            torch.save(res, path)
            out.put("ok")
    except Exception as exc:
        out.put({"error": f"{type(exc).__name__}: {exc}"[:2000]})
    finally:
        dist.destroy_process_group()


def test_unrouted_experts_reduce_scatter_zeros(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    model = _build(REPO, "AutoModelForCausalLM")
    if not isinstance(getattr(model.model.layers[0].mlp, "experts", None), torch.nn.ModuleList):
        pytest.skip("transformers 5.x: fused 3D experts always get a (zero) gradient")
    path = str(tmp_path / "moe_unused.pt")
    payloads = _spawn(_worker, path)
    assert payloads == ["ok"], payloads
    res = torch.load(path)
    bad = []
    for key, r in res.items():
        ref, got = r["ref"], r["grads"]
        print("MOE_UNUSED", key, "params", len(ref), "zero fills", r["fills"])
        assert ref
        missing = sorted(set(ref) - set(got))
        if missing:
            bad.append((key, "no gradient", len(missing), missing[0]))
        for n in sorted(set(ref) & set(got)):
            if not torch.allclose(got[n], ref[n], rtol = 1e-4, atol = 1e-6):
                bad.append((key, n, (got[n] - ref[n]).abs().max().item()))
        for n in set(got) - set(ref):  # globally unused: a zero gradient, like fused experts
            if got[n].abs().max().item() != 0:
                bad.append((key, n, "nonzero for an expert no rank used"))
        if not r["fills"]:
            bad.append((key, "no zero fill engaged"))
    assert not bad, bad[:10]
