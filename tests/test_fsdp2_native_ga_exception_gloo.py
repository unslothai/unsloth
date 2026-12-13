# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2: a micro-batch raising inside a GA window must not leak partial unsharded grads.
Raise mid-window or in the final backward, catch, zero_grad, run a clean step; grads must equal the
same clean step on a fresh model."""

import copy
import importlib.util
import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402
import types  # noqa: E402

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


def _fast_grad_params():
    # Standalone: importing the unsloth_zoo package needs the real unsloth package, stubbed here.
    spec = importlib.util.find_spec("unsloth_zoo")
    path = os.path.join(os.path.dirname(spec.origin), "fast_grad_params.py") if spec else None
    if path is None or not os.path.exists(path):
        return None
    if "_ga_exception_fast_grad" not in sys.modules:
        mod_spec = importlib.util.spec_from_file_location("_ga_exception_fast_grad", path)
        module = importlib.util.module_from_spec(mod_spec)
        sys.modules["_ga_exception_fast_grad"] = module
        mod_spec.loader.exec_module(module)
    return sys.modules["_ga_exception_fast_grad"]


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
        # The loaders flag every model they return (instance zero_grad), shadowing the class patch.
        fast_grad = _fast_grad_params()
        if fast_grad is not None:
            assert fast_grad.enable_fast_grad_params(model)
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
    fresh_grads = _grads(fresh)
    engaged = getattr(native, "FSDP2_GA_RESETS", [0])[0] - resets[0]
    # zero_grad after clean steps must never reset.
    for m in (model, fresh):
        m.zero_grad(set_to_none = True)
    _step(native, model, rank)
    model.zero_grad(set_to_none = True)
    clean = getattr(native, "FSDP2_GA_RESETS", [0])[0] - resets[0] - engaged
    return {"held": held, "after": after, "fresh": fresh_grads, "engaged": engaged, "clean": clean}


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
        print("GA_EXCEPTION", key, "held", r["held"], "resets", r["engaged"], "clean", r["clean"])
        if r["engaged"] != 1:
            bad.append((key, "resets", r["engaged"]))
        if r["clean"]:
            bad.append((key, "clean resets", r["clean"]))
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


def test_loader_instance_zero_grad_still_resets_an_abandoned_window(monkeypatch):
    # unsloth_zoo's fast_grad_params binds an instance zero_grad on every model the loaders return; it shadows
    # the class-level patch, so the abandoned-window reset has to wrap it too.
    native = _load_native()

    class Root(torch.nn.Linear):
        pass

    model = Root(2, 2)
    inner = []

    def loader_zero_grad(self, *a, **k):
        inner.append(self)

    model.__dict__["zero_grad"] = types.MethodType(loader_zero_grad, model)
    setattr(model, native._NATIVE_FLAG, True)
    resets = []
    monkeypatch.setattr(native, "_iteration_dirty", lambda m: True)
    monkeypatch.setattr(native, "_reset_native_iteration", lambda m: resets.append(m))
    native._wrap_zero_grad(model)
    native._wrap_zero_grad(model)  # idempotent
    model.zero_grad()
    assert resets == [model] and inner == [model]
    # A deepcopy's zero_grad acts on the copy, never the original.
    clone = copy.deepcopy(model)
    clone.zero_grad()
    assert resets == [model, clone] and inner == [model, clone]
