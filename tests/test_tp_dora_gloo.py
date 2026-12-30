# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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
    from unsloth.kernels import dora

    with torch.no_grad():
        for _ in range(3):
            model(input_ids = ids, use_cache = False)
            out.setdefault("norms", []).append(dora.STATS["norm"])
    out["evaluated"] = len(calls) - out["trained"]
    # Generation gathers the whole model again; the weights the norm read must keep their layout.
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


def _case_one_rank_moves(rank, world, tmp):
    from torch.distributed.device_mesh import init_device_mesh

    def make(dtype):
        model = build(LLAMA, QLORA_SIZES, use_dora = True).train()
        for name, p in model.named_parameters():
            if name.endswith("base_layer.weight"):
                p.data = p.data.bfloat16().to(dtype)
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable({"use_reentrant": False})
        return model

    ref, model = make(torch.float32), make(torch.bfloat16)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"])
    held = []

    def move(layer, args):
        for module in layer.modules():
            weight = module._parameters.get("weight")
            if tpn._is_dtensor(weight) and not weight.requires_grad:
                held.append(weight._local_tensor.data)
                weight._local_tensor.data = held[-1].clone()

    if rank == 1:  # as offload_layers = "auto" does on the rank with less free memory
        for layer in model.base_model.model.model.layers:
            layer.register_forward_pre_hook(move)
    ids = _batch(ref)
    return {
        "ref": _train(ref, ids, 3, torch.nn.utils.clip_grad_norm_),
        "tp": _train(model, ids, 3, tpn.tp_clip_grad_norm_),
    }


def _case_slices(rank, world, tmp, ckpt):
    from peft import LoraConfig, PeftModel, get_peft_model
    from test_sharded_load_bnb4_gloo import _load
    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))["tp"]

    def fresh(model):
        torch.manual_seed(1)
        config = LoraConfig(
            r = 4, target_modules = "all-linear", init_lora_weights = False, use_dora = True
        )
        return get_peft_model(model, config).eval()

    def logits(model):
        with torch.no_grad():
            return model(input_ids = ids).logits

    ref = fresh(_load(ckpt))
    ids, saved = _batch(ref), os.path.join(tmp, f"adapter{rank}")
    ref.save_pretrained(saved)
    whole = {k: v.detach().clone() for k, v in ref.named_parameters() if "magnitude" in k}
    with tpn.sharded_loading(mesh):
        new, old = _load(ckpt), _load(ckpt)
    new, old = fresh(new), PeftModel.from_pretrained(old, saved, torch_device = "cpu").eval()
    try:
        new.save_pretrained(os.path.join(tmp, f"early{rank}"))
        refused = None
    except RuntimeError as e:
        refused = str(e)
    for model in (ref, new, old):
        tpn.apply_tensor_parallel(model, mesh)
    state = tpn.tp_full_state_dict(new, adapters_only = True)
    return {
        "refused": refused,
        "logits": [logits(model) for model in (ref, new, old)],
        "magnitudes": [(v, state[k]) for k, v in whole.items()],
    }


def _case_start(rank, world, tmp, ckpt, bits, dtype):
    """The magnitudes a new DoRA adapter starts with: one process, then a model loaded in slices."""
    from peft import LoraConfig, get_peft_model
    from test_sharded_load_bnb4_gloo import _load
    from torch.distributed.device_mesh import init_device_mesh
    from transformers import AutoModelForCausalLM

    from unsloth.kernels.dora import patch_peft_dora_factored_norm

    assert patch_peft_dora_factored_norm()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))["tp"]

    def fresh(model):
        torch.manual_seed(1)
        config = LoraConfig(r = 4, target_modules = "all-linear", use_dora = True)
        return get_peft_model(model, config).eval()

    if bits == 4:
        ref = _load(ckpt, dtype)
        with tpn.sharded_loading(mesh):
            model = _load(ckpt, dtype)
    else:
        kw = dict(torch_dtype = dtype, attn_implementation = "eager")
        ref = AutoModelForCausalLM.from_pretrained(ckpt, **kw)
        model = tpn.load_tensor_parallel(
            ckpt, mesh, loader = AutoModelForCausalLM.from_pretrained, **kw
        )
    ref, model = fresh(ref), fresh(model)
    tpn.apply_tensor_parallel(model, mesh)
    from unsloth.models import tp_dora

    scales = []
    for proj in [m for m in model.modules() if "_unsloth_tp_dora_group" in m.__dict__]:
        with torch.no_grad():
            norm = tp_dora._norm(proj, "default", proj._unsloth_tp_style, dtype, mesh.get_group())
        scales.append(tpn._local(tp_dora.magnitudes(proj)["default"].weight) / norm)
    state = tpn.tp_full_state_dict(model, adapters_only = True)
    return {
        "scales": scales,
        "pairs": [(v.detach(), state[k]) for k, v in ref.named_parameters() if "magnitude" in k],
    }


kv.CASES["start"] = _case_start
kv.CASES["slices"] = _case_slices
kv.CASES["qdora"] = _case_qdora
kv.CASES["one_rank_moves"] = _case_one_rank_moves
kv.CASES["compiled"] = _case_compiled


_run = kv._worker


def _worker(*args):
    _run(*args)  # spawned by this module's name, so that a rank knows the case above


def _spawn(*args, **kwargs):
    kv._worker = _worker
    try:
        return kv._spawn(*args, env = {"UNSLOTH_ALLOW_CPU": "1"}, **kwargs)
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
    with tempfile.TemporaryDirectory() as ckpt:
        _save_checkpoint("llama", ckpt, {})
        results = _spawn("sharded_load", arch = "llama", ckpt = ckpt, lora_kwargs = DORA)
    _check_parity(results, 2, drift_rel = 5e-4)


@pytest.mark.skipif(not kv._bnb_cpu(), reason = "bitsandbytes not installed")
@pytest.mark.parametrize("kv_heads", [None, 1])
def test_dora_on_4bit_slices_is_complete_before_the_first_step(kv_heads, monkeypatch, tmp_path):
    import test_sharded_load_bnb4_gloo as bnb4
    if kv_heads is not None:
        monkeypatch.setitem(bnb4.SIZES, "num_key_value_heads", kv_heads)
    for res in _spawn("slices", ckpt = bnb4.make_checkpoint("llama", str(tmp_path))):
        assert "cannot be saved yet" in res["refused"]
        assert res["magnitudes"]
        for whole, sliced in res["magnitudes"]:
            torch.testing.assert_close(sliced, whole, rtol = 1e-5, atol = 1e-6)
        ref, new, old = res["logits"]
        torch.testing.assert_close(new, ref, rtol = 1e-4, atol = 1e-4)
        torch.testing.assert_close(old, ref, rtol = 1e-4, atol = 1e-4)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("bits", [4, 16])
def test_a_new_dora_adapter_on_slices_changes_nothing(bits, dtype, tmp_path):
    # Each pass divides the magnitudes by a norm in the weight's dtype: rounded alike, the scale starts at 1.
    if bits == 4:
        if not kv._bnb_cpu():
            pytest.skip("bitsandbytes not installed")
        import test_sharded_load_bnb4_gloo as bnb4
        ckpt = bnb4.make_checkpoint("llama", str(tmp_path), dtype = dtype)
    else:
        ckpt = str(tmp_path)
        _save_checkpoint("llama", ckpt, {})
    for res in _spawn("start", ckpt = ckpt, bits = bits, dtype = dtype):
        assert res["scales"] and all(torch.equal(s, torch.ones_like(s)) for s in res["scales"])
        # As on one process, up to one rounding step where a norm lies between two numbers of the dtype.
        for one, tp in res["pairs"]:
            torch.testing.assert_close(
                tp.float(), one.float(), rtol = 2 * torch.finfo(dtype).eps, atol = 0
            )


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
        assert res["trained"] == res["evaluated"] == 3 * 2 * res["layers"]
        if dtype is torch.bfloat16 and kv_heads == 2:
            # The costly row norms are read once per adapter change, not per pass.
            assert res["norms"][0] == res["norms"][1] == res["norms"][2]


def test_a_rank_that_moves_its_weights_stays_in_step():
    for res in _spawn("one_rank_moves"):
        _, grads, losses, norms = res["tp"]
        _, ref_grads, ref_losses, ref_norms = res["ref"]
        assert losses == pytest.approx(ref_losses, rel = 1e-4)
        assert norms == pytest.approx(ref_norms, rel = 1e-3)
        for name in ref_grads:
            torch.testing.assert_close(grads[name], ref_grads[name], rtol = 1e-3, atol = 1e-5, msg = name)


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
