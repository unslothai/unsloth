# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DoRA under tensor parallelism: the losses, gradients and adapter of one process."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    from real_accelerator import hide_accelerators
    hide_accelerators()

import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_tp_kv_replicated_gloo as kv  # noqa: E402
from test_tp_native_gloo import (  # noqa: E402
    QLORA_SIZES,
    _batch,
    _check_parity,
    _quantize_layers,
    _save_checkpoint,
    _train,
    build,
    tpn,
)
from test_tp_native_oracle import LLAMA  # noqa: E402

DORA = {"use_dora": True}


def _norm_calls():
    calls = []
    reduce = tpn._all_reduce

    def counted(tensor, group):
        if tensor.dim() == 1:
            calls.append(tensor.numel())
        return reduce(tensor, group)

    tpn._all_reduce = counted
    return calls


def _case_qdora(rank, world, tmp, dtype, kv_heads):
    from peft import LoraConfig, get_peft_model
    from torch.distributed.device_mesh import init_device_mesh

    def make():
        sizes = {**QLORA_SIZES, "num_key_value_heads": kv_heads}
        model = _quantize_layers(build(LLAMA, sizes, lora = False, seed = 0), False)
        for module in model.modules():
            state = getattr(getattr(module, "weight", None), "quant_state", None)
            if state is not None:
                state.dtype = dtype
        torch.manual_seed(1)
        config = LoraConfig(
            r = 4, lora_alpha = 8, target_modules = "all-linear", init_lora_weights = False, use_dora = True
        )
        return get_peft_model(model, config).train()

    from unsloth.kernels.dora import patch_peft_dora_factored_norm

    assert patch_peft_dora_factored_norm()
    ref, model = make(), make()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"])
    ids = _batch(ref)
    calls = _norm_calls()
    out = {
        "ref": _train(ref, ids, 3, torch.nn.utils.clip_grad_norm_),
        "tp": _train(model, ids, 3, tpn.tp_clip_grad_norm_),
        "layers": len(model.base_model.model.model.layers),
    }
    out["trained"] = len(calls)
    with torch.no_grad():
        for _ in range(3):
            model(input_ids = ids, use_cache = False)
    out["evaluated"] = len(calls) - out["trained"]
    # Generation gathers the whole model again; the weights the norm has read must still know their layout.
    ask = dict(input_ids = ids[:1, :4], max_new_tokens = 4, do_sample = False, pad_token_id = 0)
    out["generated"] = [m.eval().generate(**ask).tolist() for m in (ref, model)]
    return out


def _case_compiled(rank, world, tmp, dtype):
    from torch.distributed.device_mesh import init_device_mesh

    ref = build(LLAMA, QLORA_SIZES, use_dora = True)
    model = build(LLAMA, QLORA_SIZES, use_dora = True)
    for m in (ref, model):
        for name, p in m.named_parameters():
            if name.endswith("base_layer.weight"):
                p.data = p.data.to(dtype)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"])
    ids = _batch(ref)
    layers = model.base_model.model.model.layers
    eager = model(input_ids = ids, labels = ids, use_cache = False).loss
    for layer in layers:
        layer.forward = torch.compile(layer.forward, backend = "aot_eager", fullgraph = True)
    tp = _train(model, ids, 3, tpn.tp_clip_grad_norm_)
    for layer in layers:
        del layer.forward
    again = build(LLAMA, QLORA_SIZES, use_dora = True)
    for name, p in again.named_parameters():
        if name.endswith("base_layer.weight"):
            p.data = p.data.to(dtype)
    tpn.apply_tensor_parallel(again, mesh["tp"])
    return {"eager": float(eager), "tp": tp, "ref": _train(again, ids, 3, tpn.tp_clip_grad_norm_)}


kv.CASES["qdora"] = _case_qdora
kv.CASES["compiled"] = _case_compiled


_run = kv._worker


def _worker(*args):
    _run(*args)  # spawned by this module's name, so that a rank knows the case above


def _spawn(*args, **kwargs):
    kv._worker = _worker
    try:
        return kv._spawn(*args, env = {"UNSLOTH_ALLOW_CPU": "1"}, **kwargs)  # imports unsloth.kernels
    finally:
        kv._worker = _run


@pytest.mark.parametrize(
    "arch,overrides",
    [("qwen3", None), ("llama_bias", None), ("phi3", None), ("llama", kv.KV1)],
)
def test_dora_matches_one_process(arch, overrides):
    results = _spawn("parity", arch = arch, overrides = overrides, lora_kwargs = DORA)
    _check_parity(
        results, 2, drift_rel = 5e-4
    )  # Adam at lr 1e-2 amplifies float32 noise from step 2 on
    assert any("lora_magnitude_vector" in name for name in results[0]["saved_tp"])


def test_dora_on_a_model_loaded_in_slices():
    """PEFT reads the magnitude from whole rows, which no rank holds after sharded_loading."""
    with tempfile.TemporaryDirectory() as ckpt:
        _save_checkpoint("llama", ckpt, {})
        results = _spawn("sharded_load", arch = "llama", ckpt = ckpt, lora_kwargs = DORA)
    _check_parity(results, 2, drift_rel = 5e-4)


@pytest.mark.skipif(not kv._bnb_cpu(), reason = "bitsandbytes not installed")
@pytest.mark.parametrize(
    "dtype,kv_heads", [(torch.float32, 2), (torch.bfloat16, 2), (torch.bfloat16, 1)]
)
def test_dora_on_4bit_weights_matches_one_process(dtype, kv_heads):
    for res in _spawn("qdora", dtype = dtype, kv_heads = kv_heads):
        assert res["generated"][0] == res["generated"][1]
        logits, grads, losses, norms = res["tp"]
        ref_logits, ref_grads, ref_losses, ref_norms = res["ref"]
        torch.testing.assert_close(logits, ref_logits, rtol = 1e-4, atol = 1e-4)
        assert set(grads) == set(ref_grads)
        assert sum("lora_magnitude_vector" in name for name in grads) == 7 * res["layers"]
        for name in ref_grads:
            torch.testing.assert_close(grads[name], ref_grads[name], rtol = 1e-3, atol = 1e-5, msg = name)
        assert losses == pytest.approx(ref_losses, rel = 1e-4)
        assert norms == pytest.approx(ref_norms, rel = 1e-3)
        if dtype is torch.bfloat16:
            # One small sum per o / down projection after each optimizer step, none while the adapter stays.
            assert res["evaluated"] <= 2 * res["layers"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dora_in_a_compiled_layer_matches_the_eager_one(dtype):
    for res in _spawn("compiled", dtype = dtype):
        logits, grads, losses, norms = res["tp"]
        ref_logits, ref_grads, ref_losses, ref_norms = res["ref"]
        assert losses == pytest.approx(ref_losses, rel = 1e-4) and res["eager"] == pytest.approx(
            losses[0], rel = 1e-5
        )
        for name in ref_grads:
            torch.testing.assert_close(grads[name], ref_grads[name], rtol = 1e-3, atol = 1e-5, msg = name)


def _raises(model, message):
    from unsloth.models import tp_dora

    proj = next(m for m in model.modules() if "lora_A" in m._modules)
    problem = tp_dora.refusal("q_proj", proj, proj.base_layer)
    assert problem is not None and message in problem, problem


def test_what_dora_cannot_do_names_the_way_out():
    model = build(LLAMA, {}, use_dora = True, lora_dropout = 0.1)
    _raises(model, "lora_dropout = 0")
    model = build(LLAMA, {}, use_dora = True)
    proj = next(m for m in model.modules() if "lora_A" in m._modules)
    proj.base_layer.weight.data = proj.base_layer.weight.data.to(torch.float8_e4m3fn)
    _raises(model, "load_in_4bit = True")
