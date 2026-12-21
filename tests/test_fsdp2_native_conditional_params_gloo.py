# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A trainable submodule some ranks skip, not named `experts.N`: ranks must still agree on the reduce-scatter."""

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
from test_fsdp2_native_units import _build, _load_native  # noqa: E402

REPO = "trl-internal-testing/tiny-Qwen3ForCausalLM"
MICRO = 2
USES = {0: (True, False), 1: (False, False)}


class _Adapter(torch.nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.adapter_proj = torch.nn.Linear(hidden, hidden, bias = False)
        self.unused_proj = torch.nn.Linear(hidden, hidden, bias = False)
        self.active = False

    def run(self, h):
        return h + self.adapter_proj(h) if self.active else h


def _model():
    model = _build(REPO, "AutoModelForCausalLM")
    hidden = model.config.hidden_size
    g = torch.Generator().manual_seed(3)
    for layer in model.model.layers:
        layer.gated = _Adapter(hidden)
        with torch.no_grad():
            for p in layer.gated.parameters():
                p.normal_(0, 0.02, generator = g)

        def hook(
            mod,
            args,
            output,
            layer = layer,
        ):
            return layer.gated.run(output)

        layer.mlp.register_forward_hook(hook)
    for n, p in model.named_parameters():
        p.requires_grad_(".gated." in n or "mlp.up_proj" in n)
    return model


def _set(model, on):
    for layer in model.model.layers:
        layer.gated.active = on


def _ids(rank, i):
    return torch.randint(3, 1000, (2, 8), generator = torch.Generator().manual_seed(100 * rank + i))


def _reference(world):
    model = _model()
    for r in range(world):
        for i in range(MICRO):
            _set(model, USES[r][i])
            ids = _ids(r, i)
            (model(input_ids = ids, labels = ids, use_cache = False).loss / world).backward()
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def _run(native, fit, rank, param_dtype):
    from torch.distributed.tensor import DTensor

    os.environ["UNSLOTH_FSDP2_GA_SYNC"] = "skip"
    model = _model()
    if param_dtype == "auto":
        model.config.torch_dtype = torch.bfloat16
        param_dtype = None
    native.shard_model(model, native.FSDP2Config(param_dtype = param_dtype, fit_layout = fit))
    for i in range(MICRO):
        _set(model, USES[rank][i])
        ids = _ids(rank, i)
        ctx = native._no_grad_sync(model) if i < MICRO - 1 else torch.enable_grad()
        with ctx:
            model(input_ids = ids, labels = ids, use_cache = False).loss.backward()
    return {
        n: (p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad).clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }


def _worker(
    rank,
    world,
    port,
    out,
    path,
    fit,
    dtype = "float32",
):
    import datetime
    dist = _init(rank, world, port)
    try:
        native = _load_native()
        grads = _run(native, fit, rank, dtype if dtype == "auto" else getattr(torch, dtype))
        dist.monitored_barrier(timeout = datetime.timedelta(seconds = 60))
        if rank == 0:
            torch.save({"grads": grads, "ref": _reference(world)}, path)
            out.put("ok")
    except Exception as exc:
        out.put({"rank": rank, "error": f"{type(exc).__name__}: {exc}"[:2000]})
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "fit,dtype",
    [
        (False, "float32"),
        (True, "float32"),
        (False, "float16"),
        (True, "float16"),
        (True, "auto"),
    ],
    ids = ["sharded", "fit", "sharded-fp16", "fit-fp16", "fit-bf16-config"],
)
def test_rank_conditional_adapter_reduce_scatter(tmp_path, fit, dtype):
    """fp16 cases: float32 weights under a float16 param_dtype; fit must not replicate the float32 base.
    fit-bf16-config: a bfloat16 config over float32 weights and masters keeps float32 compute."""
    half = dtype == "float16"
    pytest.importorskip("transformers")
    path = str(tmp_path / "cond.pt")
    payloads = _spawn(_worker, path, fit, dtype)
    assert payloads == ["ok"], payloads
    res = torch.load(path)
    ref, got = res["ref"], res["grads"]
    assert any("adapter_proj" in n for n in ref)
    assert not any("unused_proj" in n for n in ref)
    rtol, atol = (2e-2, 1e-3) if half else (1e-4, 1e-6)
    bad = []
    for n in sorted(ref):
        if n not in got:
            bad.append((n, "no gradient"))
        elif not torch.allclose(got[n], ref[n], rtol = rtol, atol = atol):
            bad.append((n, (got[n] - ref[n]).abs().max().item()))
    bad += [(n, "gradient for a module no rank ran") for n in set(got) - set(ref)]
    assert not bad, bad[:10]
