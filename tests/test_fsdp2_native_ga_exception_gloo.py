# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2: a micro-batch that raises inside a gradient accumulation window (an out of memory
retry, a caught data error) must not leak its partial unsharded gradients into the next step.

gloo CPU world of 2, four micro-batches. Run A raises in the backward of micro-batch 2 (after the
upper blocks have accumulated their unsharded gradients, before the lower ones), catches it, calls
zero_grad and runs a clean step. Run B runs the same clean step on a fresh model. Gradients must
match, and no unsharded gradient may be held once the window is abandoned."""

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
from test_fsdp2_native_ga_sync_gloo import _unsharded_grad_bytes  # noqa: E402
from test_fsdp2_native_layout_agree_gloo import REPO_ID, _init, _spawn  # noqa: E402
from test_fsdp2_native_units import _build, _load_native  # noqa: E402

MICRO = 4
MODES = ("skip", "defer", "each", "auto")


class _Boom(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        raise RuntimeError("simulated out of memory in backward")


def _model(native, layout):
    torch.manual_seed(0)
    model = _build(REPO_ID, "AutoModelForCausalLM")
    if layout == "lora":
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(r = 4, lora_alpha = 8, target_modules = "all-linear"))
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.normal_(0, 0.02, generator = g)
    native.shard_model(
        model, native.FSDP2Config(param_dtype = torch.float32, fit_layout = layout == "lora")
    )
    return model


def _layers(model):
    for module in model.modules():
        if type(module).__name__.endswith("LlamaDecoderLayer"):
            yield module


def _micro(
    native,
    model,
    rank,
    i,
    last,
    boom = False,
):
    ids = torch.randint(3, 1000, (2, 16), generator = torch.Generator().manual_seed(100 * rank + i))
    handle = None
    if boom:
        first = next(iter(_layers(model)))

        def hook(module, args, output):
            if isinstance(output, tuple):
                return (_Boom.apply(output[0]), *output[1:])
            return _Boom.apply(output)

        handle = first.register_forward_hook(hook)
    try:
        ctx = torch.enable_grad() if last else native._no_grad_sync(model)
        with ctx:
            model(input_ids = ids, labels = ids, use_cache = False).loss.backward()
    finally:
        if handle is not None:
            handle.remove()


def _step(native, model, rank):
    for i in range(MICRO):
        _micro(native, model, rank, 10 + i, last = i == MICRO - 1)


def _grads(model):
    from torch.distributed.tensor import DTensor
    return {
        n: (p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad).clone()
        for n, p in model.named_parameters()
        if p.requires_grad and p.grad is not None
    }


def _run(native, layout, mode, boom_at, torch_reset):
    os.environ["UNSLOTH_FSDP2_GA_SYNC"] = mode
    native._TORCH_RESET_ITER_STATE = torch_reset  # False: the manual reset (torch < 2.13)
    resets = list(getattr(native, "FSDP2_GA_RESETS", [0]))
    rank = int(os.environ["RANK"])
    model = _model(native, layout)
    raised = False
    for i in range(MICRO):
        try:
            _micro(native, model, rank, i, last = i == MICRO - 1, boom = i == boom_at)
        except RuntimeError as exc:
            assert "simulated out of memory" in str(exc), exc
            raised = True
            break
    assert raised
    model.zero_grad(set_to_none = True)
    held = _unsharded_grad_bytes(model)
    _step(native, model, rank)
    after = _grads(model)
    fresh = _model(native, layout)
    _step(native, fresh, rank)
    engaged = getattr(native, "FSDP2_GA_RESETS", [0])[0] - resets[0]
    return {"held": held, "after": after, "fresh": _grads(fresh), "engaged": engaged}


def _worker(rank, world, port, out, path):
    dist = _init(rank, world, port)
    try:
        native = _load_native()
        res = {
            (layout, mode, boom_at, torch_reset): _run(native, layout, mode, boom_at, torch_reset)
            for layout in ("full", "lora")
            for mode in MODES
            for boom_at in (1, MICRO - 1)  # inside the no_sync window, and in the final backward
            for torch_reset in (True, False)
        }
        if rank == 0:
            torch.save(res, path)
            out.put("ok")
    except Exception as exc:
        import traceback
        out.put({"error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"})
    finally:
        dist.destroy_process_group()


def test_ga_exception_does_not_leak_partial_grads(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    path = str(tmp_path / "ga_exception.pt")
    payloads = _spawn(_worker, path)
    assert payloads == ["ok"], payloads
    res = torch.load(path)
    bad = []
    for key, r in res.items():
        print("GA_EXCEPTION", key, "held", r["held"], "resets", r["engaged"])
        if not r["engaged"]:
            bad.append((key, "no reset", 0))
        assert r["fresh"] and r["after"].keys() == r["fresh"].keys(), key
        if r["held"]:
            bad.append((key, "held", r["held"]))
        for n in r["fresh"]:
            if not torch.equal(r["after"][n], r["fresh"][n]):
                diff = (r["after"][n] - r["fresh"][n]).abs().max().item()
                bad.append((key, n, diff))
                break
    print("GA_EXCEPTION_BAD", bad)
    assert not bad, bad
