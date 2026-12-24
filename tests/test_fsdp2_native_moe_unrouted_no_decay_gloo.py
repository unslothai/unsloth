# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2, 2 gloo ranks, tiny Qwen3-MoE: experts no rank routes keep grad None, so AdamW with weight decay
leaves them untouched, as in one process. Before the MAX vote they were zero-filled and decayed every step."""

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
import test_fsdp2_native_moe_unused_experts_gloo as unused  # noqa: E402
from test_fsdp2_native_moe_unused_experts_gloo import MICRO, REPO, _ids, _model, _route  # noqa: E402
from test_fsdp2_native_units import _build, _load_native  # noqa: E402

STEPS = 2
# Expert 0 both ranks route, 1 and 2 one rank each, 3 no rank (the tiny model has 4 experts, top 2).
EXPERTS = {0: (0, 1), 1: (0, 2)}
unused.EXPERTS = EXPERTS
OPT = dict(lr = 1e-2, weight_decay = 0.1)


def _reference(lora, world):
    torch.manual_seed(0)
    model = _model(lora)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], **OPT)
    for _ in range(STEPS):
        for r in range(world):
            handles = _route(model, r)
            for i in range(MICRO):
                ids = _ids(r, i)
                (model(input_ids = ids, labels = ids, use_cache = False).loss / world).backward()
            for h in handles:
                h.remove()
        opt.step()
        opt.zero_grad(set_to_none = True)
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def _run(native, lora, rank):
    from torch.distributed.tensor import DTensor

    os.environ["UNSLOTH_FSDP2_GA_SYNC"] = "skip"
    torch.manual_seed(0)
    model = _model(lora)
    native.shard_model(model, native.FSDP2Config(param_dtype = torch.float32))
    _route(model, rank)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], **OPT)
    no_grad = []
    for _ in range(STEPS):
        for i in range(MICRO):
            ids = _ids(rank, i)
            ctx = native._no_grad_sync(model) if i < MICRO - 1 else torch.enable_grad()
            with ctx:
                model(input_ids = ids, labels = ids, use_cache = False).loss.backward()
        no_grad = sorted(
            n for n, p in model.named_parameters() if p.requires_grad and p.grad is None
        )
        opt.step()
        opt.zero_grad(set_to_none = True)
    weights = {
        n: (p.full_tensor() if isinstance(p, DTensor) else p).detach().clone()
        for n, p in model.named_parameters()
        if p.requires_grad
    }
    return weights, no_grad


def _worker(rank, world, port, out, path):
    import datetime
    dist = _init(rank, world, port)
    try:
        native = _load_native()
        res = {}
        for lora in (False, True):
            before = {
                k: int(getattr(native, k, [0])[0])
                for k in ("FSDP2_UNUSED_ZERO_FILLS", "FSDP2_UNUSED_SKIPPED", "FSDP2_UNUSED_VOTES")
            }
            weights, no_grad = _run(native, lora, rank)
            counts = {k: int(getattr(native, k, [0])[0]) - v for k, v in before.items()}
            res[lora] = {"weights": weights, "no_grad": no_grad, "counts": counts}
            if rank == 0:
                res[lora]["ref"] = _reference(lora, world)
            dist.monitored_barrier(timeout = datetime.timedelta(seconds = 60))
        if rank == 0:
            torch.save(res, path)
            out.put("ok")
    except Exception as exc:
        import traceback
        out.put({"error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"[:3000]})
    finally:
        dist.destroy_process_group()


def _unrouted(name):
    routed = {e for pair in EXPERTS.values() for e in pair}
    for part in name.split(".experts.")[1:]:
        index = part.split(".", 1)[0]
        if index.isdigit() and int(index) not in routed:
            return True
    return False


def test_globally_unrouted_experts_get_no_adamw_step(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    model = _build(REPO, "AutoModelForCausalLM")
    if not isinstance(getattr(model.model.layers[0].mlp, "experts", None), torch.nn.ModuleList):
        pytest.skip(
            reason = "transformers 5.x: fused 3D experts always get a gradient, nothing to vote on"
        )
    path = str(tmp_path / "moe_unrouted.pt")
    payloads = _spawn(_worker, path)
    assert payloads == ["ok"], payloads
    res = torch.load(path)
    bad = []
    for lora, r in res.items():
        ref, got = r["ref"], r["weights"]
        unrouted = sorted(n for n in ref if _unrouted(n))
        print("MOE_UNROUTED lora", lora, "params", len(ref), "unrouted", len(unrouted), r["counts"])
        assert unrouted, "the routing leaves no expert unrouted"
        assert set(ref) == set(got)
        for n in ref:
            if not torch.allclose(got[n], ref[n], rtol = 1e-4, atol = 1e-6):
                bad.append((lora, n, (got[n] - ref[n]).abs().max().item()))
        missing = sorted(set(unrouted) - set(r["no_grad"]))
        if missing:
            bad.append((lora, "unrouted with a gradient", len(missing), missing[0]))
        if not r["counts"]["FSDP2_UNUSED_SKIPPED"] or not r["counts"]["FSDP2_UNUSED_ZERO_FILLS"]:
            bad.append((lora, "vote not engaged", r["counts"]))
    assert not bad, bad[:10]
