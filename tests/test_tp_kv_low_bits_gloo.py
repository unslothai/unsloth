# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tensor parallelism with fewer or uneven key / value heads than ranks on low precision bases (fp8 checkpoints,
packed MXFP4 / NVFP4 / GGUF, bitsandbytes 4-bit), 2 gloo ranks vs one process: k_proj / v_proj run on the rows
of the heads this rank's query heads read, codes and scales alike, and the gathered model is the original one."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

import pytest  # noqa: E402
import types  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_tp_packed4_gloo as packed4  # noqa: E402

LAYOUTS = {"one_head": (4, 1), "spread": (6, 3)}


def _model(kind, heads, kv_heads):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(
        hidden_size = 384,
        intermediate_size = 256,
        num_hidden_layers = 2,
        num_attention_heads = heads,
        num_key_value_heads = kv_heads,
        head_dim = 128,
        vocab_size = 128,
    )
    cfg._attn_implementation = "eager"
    model = LlamaForCausalLM(cfg).float()
    if kind.startswith("fp8"):
        import test_tp_fp8_gloo as fp8
        return fp8._fp8_layers(model, kind[4:], (32, 32))
    if kind == "bnb4":
        import bitsandbytes as bnb
        def make(child, g):
            q = bnb.nn.Linear4bit(
                child.in_features,
                child.out_features,
                bias = False,
                compute_dtype = torch.float32,
                quant_type = "nf4",
            )
            codes, state = bnb.functional.quantize_4bit(
                child.weight.data, blocksize = 64, quant_type = "nf4"
            )
            q.weight = bnb.nn.Params4bit(
                codes,
                requires_grad = False,
                quant_state = state,
                blocksize = 64,
                quant_type = "nf4",
                module = q,
                bnb_quantized = True,
            )
            return q

    else:
        build = {"mxfp4": packed4._mxfp4, "nvfp4": packed4._nvfp4}.get(kind) or packed4._gguf(kind)

        def make(child, g):
            return build(child.out_features, child.in_features, g)

    g = torch.Generator().manual_seed(1234)
    for parent_name, parent in list(model.named_modules()):
        for name, child in list(parent.named_children()):
            if type(child) is nn.Linear and ".layers." in f".{parent_name}.":
                setattr(parent, name, make(child, g))
    return model


def _bytes(t):
    return t.view(torch.uint8) if t.dtype.itemsize == 1 else t


def _nf4(model):
    return [m.weight for m in model.modules() if type(m).__name__ == "Linear4bit"]


def _decoded(weight):
    import bitsandbytes as bnb
    return bnb.functional.dequantize_4bit(weight.data, weight.quant_state)


def _case_kv(rank, world, kind, heads, kv_heads):
    tpn = packed4._unsloth()
    from torch.distributed.device_mesh import init_device_mesh
    from unsloth.kernels.utils import get_lora_parameters
    from unsloth.models.tp_replica import gather_replica, release_replica
    from unsloth.save import _merge_lora

    if kind.startswith("fp8"):
        import test_tp_fp8_gloo as fp8
        tpn._fp8_gemm = (
            fp8._oracle_gemm
        )  # CPU has no float8 GEMM: one dequantize oracle on both sides
    ref, model = (packed4._peft(_model(kind, heads, kv_heads)) for _ in range(2))
    before = {k: _bytes(v).clone() for k, v in ref.state_dict().items() if "base_layer" in k}
    if kind == "bnb4":
        before = {}  # tp_full_state_dict keeps 4-bit shards local; the gathered replica is compared below
    if kind.startswith("fp8"):  # routed FP8 layers bring an `_apply` of their own
        from unsloth.models.loader_utils import _unsloth_compressed_tensors_fp8_apply
        for module in model.modules():
            if (
                getattr(module, "weight", None) is not None
                and module.weight.dtype == torch.float8_e4m3fn
            ):
                module._apply = types.MethodType(_unsloth_compressed_tensors_fp8_apply, module)
    tpn.apply_tensor_parallel(
        model, init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))["tp"]
    )
    layers = lambda m: m.base_model.model.model.layers  # noqa: E731
    k = layers(model)[0].self_attn.k_proj
    rows = k.__dict__["_unsloth_tp_kv_rows"]
    first, again = get_lora_parameters(k), get_lora_parameters(k)
    local_rows = first[0].shape[0] if kind != "bnb4" else first[1].shape[0]
    held = layers(ref)[0].self_attn.k_proj.base_layer._parameters
    whole = held["weight_packed" if "weight_packed" in held else "weight"]
    codes = kind == "bnb4" or torch.equal(
        _bytes(first[0].data), _bytes(tpn._kv_rows(whole.data, rows))
    )
    model._apply(lambda t: t.clone())
    freed = (
        "_unsloth_tp_head_cache" not in k.base_layer.__dict__
    )  # a move leaves no picked rows behind
    generate = dict(input_ids = torch.tensor([[1, 2, 3]]), max_new_tokens = 4, do_sample = False)
    with torch.no_grad():
        # bitsandbytes repacks 4-bit weights for its CPU kernel on the first inference forward.
        same = kind == "bnb4" or torch.equal(
            model.generate(**generate, pad_token_id = 0), ref.generate(**generate, pad_token_id = 0)
        )
    ids = torch.randint(0, 128, (2, 9), generator = torch.Generator().manual_seed(3))
    state = tpn.tp_full_state_dict(model)
    out = {
        "styles": sorted({p.style for r in model._unsloth_tp_plan.regions for p in r.projs}),
        "rows": (local_rows, first[3].shape[0], rows[1] if type(rows) is tuple else rows.numel()),
        # The NVFP4 kernel caches are keyed on the scale tensor: the same object every call.
        "scale_kept": kind != "nvfp4" or first[1].scale is again[1].scale,
        "state": [n for n, t in before.items() if not torch.equal(_bytes(state[n]), t)],
        "generate": same,
        "codes": codes,
        "freed": freed,
    }
    if kind == "bnb4":
        gather_replica(model, "all", keep = True, what = "save")
        out["merge"] = max(
            float((_decoded(a) - _decoded(b)).abs().max())
            for a, b in zip(_nf4(ref), _nf4(model), strict = True)
        )
        release_replica(model)
    elif not kind.startswith("fp8"):
        gather_replica(model, "all", keep = True, what = "save")
        with torch.inference_mode():
            out["merge"] = max(
                float(
                    (
                        _merge_lora(a, n, dtype = torch.float32)[0]
                        - _merge_lora(b, n, dtype = torch.float32)[0]
                    )
                    .abs()
                    .max()
                )
                for i in range(2)
                for n in ("k_proj", "v_proj", "q_proj")
                for a, b in [(getattr(layers(m)[i].self_attn, n) for m in (ref, model))]
            )
        release_replica(model)
    # SGD: Adam turns the last bits of the tiny gradients of random blocks into visible steps.
    torch.optim.AdamW = lambda params, lr, foreach: torch.optim.SGD(params, lr = 1.0)
    out["ref"] = packed4._train(ref, ids, 3, torch.nn.utils.clip_grad_norm_, tpn)
    out["tp"] = packed4._train(model, ids, 3, tpn.tp_clip_grad_norm_, tpn)
    return out


def _pack_linear_attention(model):
    """Every Linear inside a Gated DeltaNet -> packed GGUF Q8_0 blocks; out_proj with the value heads interleaved in
    its stored columns, as Qwen3.5 GGUF files hold them."""
    from test_gguf_packed_lora import _blocks, ref
    from unsloth.models.gguf_packed import UnslothGGUFLinear

    seed = 0
    for name, module in list(model.named_modules()):
        if not name.endswith("linear_attn"):
            continue
        for child_name, child in list(module.named_children()):
            if type(child) is not torch.nn.Linear:
                continue
            seed += 1
            rows, columns = child.out_features, child.in_features
            permutation = None
            if child_name == "out_proj":
                order = torch.arange(columns).view(2, -1, module.head_v_dim)
                permutation = order.transpose(0, 1).reshape(-1)
            packed = UnslothGGUFLinear.from_packed(
                _blocks("Q8_0", rows, columns, seed, scale = 1e-3),
                ref.GGML_TYPE_IDS["Q8_0"],
                columns,
                rows,
                input_permutation = permutation,
                compute_dtype = torch.float32,
            )
            setattr(module, child_name, packed)
    return model


def _case_gdn(rank, world, kind):
    packed4._unsloth()  # the whole package first: test_tp_gdn_gloo would load tp_native without it
    packed4._gguf(kind)  # tests/_shared on sys.path
    import test_tp_gdn_gloo as gdn

    return gdn._case_parity(rank, world, None, "qwen3_5", four_bit = _pack_linear_attention)


packed4.CASES.update(kv = _case_kv, gdn = _case_gdn)


def _worker(*args):
    packed4._worker(*args)


@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize(
    "kind", ["fp8_block", "fp8_row", "fp8_tensor", "mxfp4", "nvfp4", "gguf_q8", "bnb4"]
)
def test_uneven_kv_heads_on_low_precision_match_one_process(kind, layout, monkeypatch):
    if kind == "bnb4":
        pytest.importorskip("bitsandbytes")
    monkeypatch.setattr(packed4, "_worker", _worker)
    heads, kv_heads = LAYOUTS[layout]
    for res in packed4._spawn("kv", 2, kind = kind, heads = heads, kv_heads = kv_heads):
        assert res["styles"] == ["colwise", "kv_replicated", "rowwise"]
        want = (
            128 if layout == "one_head" else 3 * 128
        )  # one row block per local query head when spread
        assert res["rows"] == (want, want, want)
        assert res["scale_kept"] and res["generate"] and res["codes"] and res["freed"]
        assert res["state"] == []
        assert res.get("merge", 0.0) == 0.0
        ref_logits, ref_grads, ref_losses, ref_norms = res["ref"]
        logits, grads, losses, norms = res["tp"]
        torch.testing.assert_close(logits, ref_logits, rtol = 1e-5, atol = 1e-5)
        assert set(grads) == set(ref_grads) and grads
        for name in ref_grads:
            # Per tensor: a runner's CPU kernels decide the last bits of single small entries.
            distance = float((grads[name] - ref_grads[name]).norm() / ref_grads[name].norm())
            assert distance < 1e-3, (name, distance)
        assert losses == pytest.approx(ref_losses, rel = 1e-4, abs = 1e-6)
        # The first step's: on random GGUF blocks a 1e-7 change of the adapter alone moves the second by 2%.
        assert norms[0] == pytest.approx(ref_norms[0], rel = 1e-4)


def test_gated_deltanet_on_packed_gguf_matches_one_process(monkeypatch):
    import test_tp_gdn_gloo as gdn

    if not gdn._available("qwen3_5"):
        pytest.skip("transformers has no qwen3_5_text")
    monkeypatch.setattr(packed4, "_worker", _worker)
    results = packed4._spawn("gdn", 2, kind = "gguf_q8")
    gdn._check(results, "qwen3_5", True)
    for (
        res
    ) in results:  # out_proj's stored columns mix the heads of both ranks: it alone is dequantized
        assert res["packed"] == ["in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z"]
