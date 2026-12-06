# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tensor parallel float8 projections through Unsloth's real FP8Linear, merged export and decode paths on a gloo
CPU world of 2 ranks: a gathered replica keeps every float8 attribute (block size), so _merge_lora and
fast_linear_forward read the same weights as one process for 64 x 64 and 128 x 128 blocks; unsupported
float8 dtypes, UE8M0 scales and trainable float8 bases are refused before the model changes; fused
per-channel scales come back in their original order from tp_full_state_dict."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import copy  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROJS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _unsloth():
    """The checkout's unsloth, CPU fallbacks for its float8 kernels (pre-sm89 dequantize route)."""
    sys.path.insert(0, REPO)
    # Spawned CPU ranks run Unsloth's CPU route (conftest disables it for the pytest process).
    os.environ.pop("UNSLOTH_DISABLE_CPU_FALLBACK", None)
    import unsloth  # noqa: F401
    import unsloth.kernels.fp8 as fp8

    fp8._fp8_kernel_unsupported = lambda tensor, kernel_dtype = None: not tensor.is_cuda
    import unsloth.models.tp_native as tpn

    assert os.path.dirname(tpn.__file__).startswith(os.path.join(REPO, "unsloth")), tpn.__file__
    return tpn


def _llama(seed = 0):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(
        hidden_size = 256,
        intermediate_size = 512,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        head_dim = 64,
        vocab_size = 128,
    )
    return LlamaForCausalLM(cfg).to(torch.bfloat16)


def _fp8_llama(
    block,
    weight_dtype = torch.float8_e4m3fn,
    scale_dtype = torch.float32,
    trainable = False,
):
    """Every decoder Linear -> Unsloth's FP8Linear with spatially varying block scales."""
    from unsloth.kernels.fp8 import FP8Linear

    model = _llama()
    for parent_name, parent in list(model.named_modules()):
        for name, child in list(parent.named_children()):
            if not isinstance(child, nn.Linear) or ".layers." not in f".{parent_name}.":
                continue
            q = FP8Linear(
                child.in_features,
                child.out_features,
                bias = False,
                block_size = block,
                activation_scheme = "dynamic",
            )
            q.weight = nn.Parameter(child.weight.detach().to(weight_dtype), requires_grad = trainable)
            grid = (-(-child.out_features // block[0]), -(-child.in_features // block[1]))
            scale = torch.linspace(0.05, 0.95, grid[0] * grid[1]).reshape(grid)
            q.weight_scale_inv = nn.Parameter(scale.to(scale_dtype), requires_grad = False)
            setattr(parent, name, q)
    return model


def _peft(model):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(7)  # the same LoRA factors in every copy
    model = get_peft_model(model, LoraConfig(r = 4, lora_alpha = 8, target_modules = _PROJS))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn_like(p) * 0.05)
    return model


def _projections(model):
    layer = model.base_model.model.model.layers[0]
    return {
        n: getattr(
            layer.self_attn if n.endswith(("q_proj", "k_proj", "v_proj", "o_proj")) else layer.mlp,
            n,
        )
        for n in _PROJS
    }


def _case_export(rank, world, block):
    """Merged export and decode after gather_replica, vs the same model run on one process."""
    tpn = _unsloth()
    from torch.distributed.device_mesh import init_device_mesh
    from unsloth.kernels.utils import fast_linear_forward
    from unsloth.models.tp_replica import gather_replica, release_replica
    from unsloth.save import _merge_lora

    base = _fp8_llama(block)
    ref, model = _peft(copy.deepcopy(base)), _peft(copy.deepcopy(base))
    ids = torch.arange(8).view(1, 8)
    with torch.no_grad():
        ref(input_ids = ids)  # the one-GPU forward tags its parameters as a trained model's are
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"])
    with torch.no_grad():
        model(input_ids = ids)
    gather_replica(model, "all", keep = True, what = "save")
    x = torch.randn(1, 3, 256, dtype = torch.bfloat16)
    merge_err, decode_err, decode_exc = {}, {}, {}
    with torch.inference_mode():
        for (name, p_ref), p_tp in zip(_projections(ref).items(), _projections(model).values()):
            W_ref = _merge_lora(p_ref, name, dtype = torch.float32)[0].float()
            W_tp = _merge_lora(p_tp, name, dtype = torch.float32)[0].float()
            merge_err[name] = float((W_ref - W_tp).abs().max() / W_ref.abs().max())
            xin = (
                x
                if p_ref.base_layer.in_features == 256
                else torch.randn(1, 3, 512, dtype = torch.bfloat16)
            )
            try:
                y_ref = fast_linear_forward(p_ref, xin).float()
                y_tp = fast_linear_forward(p_tp, xin).float()
                decode_err[name] = float((y_ref - y_tp).abs().max() / y_ref.abs().max())
            except Exception as e:
                decode_exc[name] = f"{type(e).__name__}: {e}"
    release_replica(model)
    return {"merge": merge_err, "decode": decode_err, "decode_exc": decode_exc}


def _refused(tpn, model, mesh):
    before = {n: (type(p), p.data_ptr()) for n, p in model.named_parameters()}
    try:
        tpn.apply_tensor_parallel(model, mesh)
        err = None
    except ValueError as e:
        err = str(e)
    after = {n: (type(p), p.data_ptr()) for n, p in model.named_parameters()}
    return err, before == after and not tpn.is_tensor_parallel(model)


def _case_refusals(rank, world):
    tpn = _unsloth()
    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))["tp"]
    out = {}
    for label, kwargs in {
        "e5m2": {"weight_dtype": torch.float8_e5m2},
        "e4m3fnuz": {"weight_dtype": torch.float8_e4m3fnuz},
        "ue8m0": {"scale_dtype": torch.float8_e8m0fnu},
    }.items():
        out[label] = _refused(tpn, _peft(_fp8_llama((64, 64), **kwargs)), mesh)
    # A raw (not LoRA-frozen) float8 model: its base weights require grad.
    out["trainable"] = _refused(tpn, _fp8_llama((64, 64), trainable = True), mesh)
    return out


def _case_channel_scales(rank, world):
    """Per-channel scales of fused projections, reshaped by a state_dict hook (compressed-tensors routing)."""
    tpn = _unsloth()
    from peft import LoraConfig, get_peft_model
    from torch.distributed.device_mesh import init_device_mesh
    from transformers import Phi3Config, Phi3ForCausalLM
    from unsloth.models.loader_utils import (
        _load_compressed_tensors_scale_shape,
        _save_compressed_tensors_scale_shape,
    )

    torch.manual_seed(0)
    cfg = Phi3Config(
        hidden_size = 128,
        intermediate_size = 256,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        vocab_size = 128,
        pad_token_id = 0,
    )
    model = Phi3ForCausalLM(cfg).to(torch.bfloat16)
    for m in model.modules():
        if isinstance(m, nn.Linear) and m is not model.lm_head:
            m.weight = nn.Parameter(m.weight.detach().to(torch.float8_e4m3fn), requires_grad = False)
            scale = torch.linspace(0.05, 0.95, m.out_features)
            m.register_parameter(
                "weight_scale", nn.Parameter(scale.view(-1, 1), requires_grad = False)
            )
            m._unsloth_ct_scale_shape = tuple(scale.shape)
            m._register_state_dict_hook(_save_compressed_tensors_scale_shape)
            m._register_load_state_dict_pre_hook(
                _load_compressed_tensors_scale_shape, with_module = True
            )
    config = LoraConfig(
        r = 4, lora_alpha = 8, target_modules = ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]
    )
    model = get_peft_model(model, config)
    ref = {
        k: v.detach().clone()
        for k, v in model.state_dict().items()
        if "weight_scale" in k or k.endswith("base_layer.weight")
    }
    tpn.apply_tensor_parallel(
        model, init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))["tp"]
    )
    state = tpn.tp_full_state_dict(model)
    err = {}
    for k, v in ref.items():
        got = state[k]
        assert got.shape == v.shape, (k, got.shape, v.shape)
        err[k] = (
            float((got.view(torch.uint8) != v.view(torch.uint8)).sum())
            if v.dtype == torch.float8_e4m3fn
            else float((got.float() - v.float()).abs().max())
        )
    return err


CASES = {"export": _case_export, "refusals": _case_refusals, "channel_scales": _case_channel_scales}


def _worker(rank, world, port, case, tmp, kwargs):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    finished = False
    try:
        res = CASES[case](rank, world, **kwargs)
        torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
        finished = True
    finally:
        dist.destroy_process_group()
    if finished:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def _spawn(
    case,
    world = 2,
    **kwargs,
):
    sys.path.insert(0, REPO)
    from tests._rendezvous_port import free_port

    ctx = multiprocessing.get_context("spawn")
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, case, tmp, kwargs))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        codes = [p.exitcode for p in procs]
        assert codes == [0] * world, f"rank exit codes {codes}"
        return [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(world)
        ]


@pytest.mark.parametrize("block", [(64, 64), (128, 128)], ids = ["block64", "block128"])
def test_tp2_fp8_merged_export_and_decode_match_one_process(block):
    for res in _spawn("export", 2, block = block):
        assert set(res["merge"]) == set(_PROJS)
        for name, err in res["merge"].items():
            assert err == 0.0, (name, err)
        assert not res["decode_exc"], res["decode_exc"]
        for name, err in res["decode"].items():
            assert err < 1e-2, (name, err)


def test_tp2_fp8_unsupported_formats_are_refused_before_sharding():
    for res in _spawn("refusals", 2):
        for label in ("e5m2", "e4m3fnuz"):
            err, unchanged = res[label]
            assert "float8_e4m3fn fp8 weights only" in (err or ""), (label, err)
            assert unchanged, label
        err, unchanged = res["ue8m0"]
        assert "UE8M0" in (err or "") and unchanged, err
        err, unchanged = res["trainable"]
        assert "cannot train the fp8 base" in (err or "") and unchanged, err


def test_tp2_fp8_fused_channel_scales_gather_in_order():
    for res in _spawn("channel_scales", 2):
        assert res and all(v == 0.0 for v in res.values()), res


def test_fp8_scheme_edge_cases():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_tp_native_oracle import tpn

    def base(out, inp, scale, block):
        m = nn.Linear(inp, out, bias = False)
        m.weight = nn.Parameter(m.weight.detach().to(torch.float8_e4m3fn), requires_grad = False)
        m.weight_scale_inv = nn.Parameter(scale, requires_grad = False)
        m.block_size = block
        return m

    # Per-tensor weight_scale_inv (block_size None), 0-D, (1,) or (1, 1), on a <= 128 x 128 projection.
    for scale in (torch.tensor(0.5), torch.ones(1), torch.ones(1, 1)):
        m = base(64, 128, scale, None)
        assert tpn._fp8_scheme("p", m, m.weight)[1] == "tensor"
    m = base(256, 128, torch.ones(4, 2), [64, 64])
    assert tpn._fp8_scheme("p", m, m.weight) == ("weight_scale_inv", "block", (64, 64))
    # tp = 1 splits nothing: a tail block is fine.
    m = base(64, 128, torch.ones(1, 1) * 2, [128, 128])
    proj = type("P", (), {"style": tpn.COLWISE, "parts": (64,)})()
    tpn._check_fp8("p", proj, m.weight, m, 1)
    # Gathered whole tensors get the module's block size, 128 x 128 stays untagged.
    m.__dict__["_unsloth_tp_fp8"] = ("weight_scale_inv", "block", (64, 64))
    t = torch.empty(1)
    tpn._tag_fp8_gathered(m, "weight_scale_inv", t)
    assert t.block_size == [64, 64]
    m.__dict__["_unsloth_tp_fp8"] = ("weight_scale_inv", "block", (128, 128))
    t = torch.empty(1)
    tpn._tag_fp8_gathered(m, "weight", t)
    assert getattr(t, "block_size", None) is None


def test_fp8_lm_head_is_not_vocab_sharded():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_tp_native_oracle import tpn

    model = _llama()
    head = model.lm_head
    head.weight = nn.Parameter(head.weight.detach().to(torch.float8_e4m3fn), requires_grad = False)
    head.weight_scale_inv = nn.Parameter(torch.ones(1, 2), requires_grad = False)
    why = tpn._vocab_head_refusal(model, head, model.model.embed_tokens, 2, [model])
    assert why == "a quantized or already distributed lm_head", why
