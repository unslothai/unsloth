# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""apply_tensor_parallel on packed 4-bit bases: Mxfp4PackedLinear (32-code blocks, e8m0 byte scales) and
Unsloth's NVFP4 layer (16-code groups, fp8 scales, a global scale), two codes per byte, and packed GGUF blocks
(gguf_packed = True). A gloo CPU world of 2
ranks runs Unsloth's own packed kernels (their CPU decode route) against the same model in one process: every
rank holds the bitwise slice of the codes and scales (whole rows column parallel, whole scale blocks row
parallel), the shard decodes to the slice of the full decode, and forward, LoRA gradients, the fused LoRA
kernels, generate, the merged export and the gathered state dict match the one-process model."""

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
    sys.path.insert(0, REPO)
    # Spawned CPU ranks run Unsloth's CPU route (conftest disables it for the pytest process).
    os.environ.pop("UNSLOTH_DISABLE_CPU_FALLBACK", None)
    import unsloth  # noqa: F401
    import unsloth.models.tp_native as tpn

    assert os.path.dirname(tpn.__file__).startswith(os.path.join(REPO, "unsloth")), tpn.__file__
    return tpn


def _llama(
    seed = 0,
    hidden = 128,
    intermediate = 256,
    head_dim = 32,
):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(
        hidden_size = hidden,
        intermediate_size = intermediate,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = head_dim,
        vocab_size = 128,
    )
    cfg._attn_implementation = "eager"
    return LlamaForCausalLM(cfg).float()


def _mxfp4(out_features, in_features, g):
    from unsloth.models.mxfp4_compressed_linear import make_mxfp4_packed_linear

    m = make_mxfp4_packed_linear(in_features, out_features, dtype = torch.float32)
    m.weight_packed.data.copy_(
        torch.randint(0, 256, (out_features, in_features // 2), generator = g, dtype = torch.uint8)
    )
    m.weight_scale.data.copy_(
        torch.randint(118, 123, (out_features, in_features // 32), generator = g, dtype = torch.uint8)
    )
    return m


def _nvfp4(
    out_features,
    in_features,
    g,
    scale_dtype = torch.float8_e4m3fn,
):
    from unsloth.models.loader_utils import (
        _UnslothNVFP4Linear,
        _unsloth_compressed_tensors_nvfp4_forward,
    )

    m = _UnslothNVFP4Linear.__new__(_UnslothNVFP4Linear)
    nn.Module.__init__(m)
    m.in_features, m.out_features = in_features, out_features
    codes = torch.randint(0, 256, (out_features, in_features // 2), generator = g, dtype = torch.uint8)
    scale = torch.rand((out_features, in_features // 16), generator = g) * 0.2 + 0.05
    m.weight_packed = nn.Parameter(codes, requires_grad = False)
    m.weight_scale = nn.Parameter(scale.to(scale_dtype), requires_grad = False)
    m.weight_global_scale = nn.Parameter(torch.tensor([16.0]), requires_grad = False)
    m.register_parameter("bias", None)
    m._unsloth_nvfp4_dtype = torch.float32
    m.forward = _unsloth_compressed_tensors_nvfp4_forward.__get__(m)
    return m


GGUF = {"gguf_q4k": "Q4_K", "gguf_q8": "Q8_0", "gguf_q6k": "Q6_K"}
# Block scales that give weights of an ordinary size: larger ones saturate the attention, and then the CPU's rounding
# decides the gradients.
_GGUF_SCALE = {"gguf_q4k": 1e-5, "gguf_q8": 1e-3, "gguf_q6k": 1e-5}


def _gguf(kind):
    here = os.path.join(REPO, "tests")
    for path in (here, os.path.join(here, "_shared")):
        if path not in sys.path:
            sys.path.insert(0, path)

    def make(out_features, in_features, g):
        from test_gguf_packed_lora import _blocks, ref
        from unsloth.models.gguf_packed import UnslothGGUFLinear

        seed = int(torch.randint(0, 1 << 30, (1,), generator = g))
        blocks = _blocks(GGUF[kind], out_features, in_features, seed, scale = _GGUF_SCALE[kind])
        return UnslothGGUFLinear.from_packed(
            blocks,
            ref.GGML_TYPE_IDS[GGUF[kind]],
            in_features,
            out_features,
            compute_dtype = torch.float32,
        )

    return make


def _packed_llama(kind, **shape):
    """Every decoder Linear -> a packed 4-bit layer with the same random codes and scales in every process."""
    if kind in GGUF:  # blocks of 256 inputs, half a row per rank
        shape = {"hidden": 512, "intermediate": 1024, "head_dim": 128, **shape}
    model = _llama(**shape)
    g = torch.Generator().manual_seed(1234)
    make = _mxfp4 if kind == "mxfp4" else _nvfp4 if kind == "nvfp4" else _gguf(kind)
    for parent_name, parent in list(model.named_modules()):
        for name, child in list(parent.named_children()):
            if type(child) is not nn.Linear or ".layers." not in f".{parent_name}.":
                continue
            setattr(parent, name, make(child.out_features, child.in_features, g))
    return model


def _peft(model):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(7)
    model = get_peft_model(model, LoraConfig(r = 4, lora_alpha = 8, target_modules = _PROJS))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_" in n and p.element_size() == 1:  # PEFT 0.18 follows a float8 base's dtype
                p.data = p.data.float()
            if "lora_B" in n:
                p.copy_(torch.randn_like(p) * 0.05)
    return model.train()


def _bases(model):
    return {
        n: m
        for n, m in model.named_modules()
        if "weight_packed" in m._parameters and n.endswith("base_layer")
    }


def _scale_bytes(m):
    """The scales beside the codes, as bytes; GGUF blocks carry theirs inside."""
    scale = m._parameters.get("weight_scale")
    return None if scale is None else scale.data


def _decode(base, packed, scale):
    if scale is None:
        from unsloth.models.gguf_packed import _effective_weight

        from unsloth.kernels import gguf_reference as ref

        elems, nbytes = ref.GGML_BLOCK[base.ggml_type]
        shape = (packed.shape[0], packed.shape[1] // nbytes * elems)
        return _effective_weight(packed, base.ggml_type, shape, torch.float64, None)
    if "weight_global_scale" in base._parameters:
        from unsloth.kernels.nvfp4 import nvfp4_dequantize

        gs = base.weight_global_scale
        gs = gs.to_local() if hasattr(gs, "to_local") else gs
        return nvfp4_dequantize(packed, scale, gs, torch.float64)
    from unsloth.models.mxfp4_compressed_linear import dequantize_mxfp4_packed

    return dequantize_mxfp4_packed(packed, scale, torch.float64)


def _packed_bytes(model, tpn):
    total = 0
    for m in _bases(model).values():
        for name, p in m._parameters.items():
            if p is not None and name != "bias":
                t = tpn._local(p)
                total += t.numel() * t.element_size()
    return total


def _train(model, ids, steps, clip, tpn):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr = 1e-2, foreach = False)
    losses, norms, grads, logits = [], [], None, None
    for step in range(steps):
        out = model(input_ids = ids, labels = ids, use_cache = False)
        out.loss.backward()
        if step == 0:
            logits = out.logits.detach().clone()
            grads = {
                n: tpn._full(p.grad, p).detach().clone()
                for n, p in model.named_parameters()
                if p.grad is not None
            }
        norms.append(float(clip(params, 1.0)))
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(out.loss))
    return logits, grads, losses, norms


def _case_parity(rank, world, kind):
    tpn = _unsloth()
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from unsloth.kernels.utils import fast_dequantize, get_lora_parameters, matmul_lora

    base = _packed_llama(kind)
    ref, model = _peft(copy.deepcopy(base)), _peft(copy.deepcopy(base))
    full = {
        n: (
            m.weight_packed.data.clone(),
            None if _scale_bytes(m) is None else _scale_bytes(m).clone(),
        )
        for n, m in _bases(model).items()
    }
    # The dequantize reference: a dense float32 copy of the decoded weights, the same LoRA factors.
    dense = copy.deepcopy(ref)
    for n, m in list(_bases(dense).items()):
        parent = dense.get_submodule(n.rsplit(".", 1)[0])
        lin = nn.Linear(m.in_features, m.out_features, bias = False)
        lin.weight = nn.Parameter(_decode(m, *full[n]).float(), requires_grad = False)
        parent.base_layer = lin
    bytes_before = _packed_bytes(model, tpn)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"])
    bytes_after = _packed_bytes(model, tpn)
    shard_err, kernel_err, lora_ok, styles, sharded = 0.0, 0.0, True, set(), 0
    g = torch.Generator().manual_seed(5)
    for region in model._unsloth_tp_plan.regions:
        for proj in region.projs:
            b = proj.module.base_layer
            name = next(n for n, m in model.named_modules() if m is b)
            P, S = full[name]
            col = proj.style == tpn.COLWISE
            styles.add(proj.style)
            sharded += (b.__dict__.get("_unsloth_tp_packed4") or tpn._local_base(b)) is not None
            dim = 0 if col else 1
            p_parts = proj.parts if col else (P.shape[1],)
            want_p = tpn.shard_slice(P, dim, p_parts, rank, world)
            local_p, local_s = tpn._local(b.weight_packed), None
            assert torch.equal(local_p, want_p), name
            if S is not None:
                s_parts = proj.parts if col else (S.shape[1],)
                want_s = tpn.shard_slice(S.view(torch.uint8), dim, s_parts, rank, world)
                local_s = tpn._local(b.weight_scale)
                assert torch.equal(local_s.view(torch.uint8), want_s), name
            want = tpn.shard_slice(
                _decode(b, P, S), dim, proj.parts if col else (b.in_features,), rank, world
            )
            shard_err = max(shard_err, float((_decode(b, local_p, local_s) - want).abs().max()))
            # What kernels.utils hands the fused LoRA kernels: the local codes with a local quant state.
            W, W_quant, A, B, s = get_lora_parameters(proj.module)
            lora_ok &= W.shape == want_p.shape and W_quant is not None
            # Same objects every call: the NVFP4 GEMM caches its swizzled scales on the scale tensor.
            W2, Q2 = get_lora_parameters(proj.module)[:2]
            lora_ok &= W2 is W and getattr(Q2, "scale", None) is getattr(W_quant, "scale", None)
            lora_ok &= torch.equal(
                fast_dequantize(W, W_quant).double(),
                want.to(fast_dequantize(W, W_quant).dtype).double(),
            )
            # matmul_lora on the shard vs the one-process projection: column = the slice of its output,
            # row = this rank's partial sum (all-reduced here).
            rp = ref.get_submodule(name.rsplit(".", 1)[0])
            x = torch.randn(3, rp.base_layer.in_features, generator = g)
            Wr, Qr, Ar, Br, sr = get_lora_parameters(rp)
            y_ref = matmul_lora(x, Wr, Qr, Ar, Br, sr)
            if col:
                y = matmul_lora(x, W, W_quant, A, B, s)
                y_ref = tpn.shard_slice(y_ref, 1, proj.parts, rank, world)
            else:
                xl = tpn.shard_slice(x, 1, (x.shape[1],), rank, world)
                y = matmul_lora(xl, W, W_quant, A, B, s)
                dist.all_reduce(y)
            kernel_err = max(kernel_err, float((y - y_ref).abs().max() / y_ref.abs().max()))
    prompt = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        generated = model.generate(
            input_ids = prompt, max_new_tokens = 4, do_sample = False, pad_token_id = 0
        )
        gen_ref = ref.generate(input_ids = prompt, max_new_tokens = 4, do_sample = False, pad_token_id = 0)
    ids = torch.randint(0, 128, (2, 9), generator = torch.Generator().manual_seed(3))
    with torch.no_grad():
        dense_logits = dense(input_ids = ids, use_cache = False).logits
    tp_res = _train(model, ids, 3, tpn.tp_clip_grad_norm_, tpn)
    return {
        "ref": _train(ref, ids, 3, torch.nn.utils.clip_grad_norm_, tpn),
        "tp": tp_res,
        "dense_err": float((tp_res[0] - dense_logits).abs().max() / dense_logits.abs().max()),
        "shard_err": shard_err,
        "kernel_err": kernel_err,
        "lora_ok": bool(lora_ok),
        "styles": styles,
        "sharded": sharded,
        "bytes": (bytes_before, bytes_after),
        "generate": torch.equal(generated, gen_ref),
    }


def _case_export(rank, world, kind):
    tpn = _unsloth()
    from torch.distributed.device_mesh import init_device_mesh
    from unsloth.models.tp_replica import gather_replica, release_replica
    from unsloth.save import _merge_lora

    base = _packed_llama(kind)
    ref, model = _peft(copy.deepcopy(base)), _peft(copy.deepcopy(base))
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"])
    ids = torch.arange(8).view(1, 8)
    with torch.no_grad():
        model(input_ids = ids)
    local_shapes = {n: tuple(tpn._local(m.weight_packed).shape) for n, m in _bases(model).items()}
    # The gathered state dict: every packed tensor bitwise the one-process one, all keys kept.
    state = tpn.tp_full_state_dict(model)
    ref_state = ref.state_dict()
    keys_ok = set(state) == set(ref_state)
    state_ok = all(
        torch.equal(
            state[k].view(torch.uint8) if state[k].dtype.itemsize == 1 else state[k],
            ref_state[k].view(torch.uint8) if ref_state[k].dtype.itemsize == 1 else ref_state[k],
        )
        for k in ref_state
        if "weight_packed" in k or "weight_scale" in k or "global_scale" in k
    )
    gather_replica(model, "all", keep = True, what = "save")
    merge_err = {}
    layers = lambda m: m.base_model.model.model.layers  # noqa: E731
    with torch.inference_mode():
        for i in range(2):
            for name in _PROJS:
                owner = "self_attn" if name in _PROJS[:4] else "mlp"
                p_ref = getattr(getattr(layers(ref)[i], owner), name)
                p_tp = getattr(getattr(layers(model)[i], owner), name)
                W_ref = _merge_lora(p_ref, name, dtype = torch.float32)[0].float()
                W_tp = _merge_lora(p_tp, name, dtype = torch.float32)[0].float()
                merge_err[f"{i}.{name}"] = float((W_ref - W_tp).abs().max() / W_ref.abs().max())
    release_replica(model)
    back = {n: tuple(tpn._local(m.weight_packed).shape) for n, m in _bases(model).items()}
    cached = [n for n, m in _bases(model).items() if "_unsloth_packed_state" in m.__dict__]
    with torch.no_grad():
        after = model(input_ids = ids).logits
        want = ref(input_ids = ids).logits
    return {
        "keys_ok": keys_ok,
        "state_ok": state_ok,
        "merge_err": merge_err,
        "shards_back": back == local_shapes,
        "cached": cached,
        "after_release_err": float((after - want).abs().max()),
    }


def _case_refusals(rank, world, kind):
    tpn = _unsloth()
    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    out = {}

    def attempt(key, model):
        before = {n: (type(p), p.data_ptr()) for n, p in model.named_parameters()}
        try:
            tpn.apply_tensor_parallel(model, mesh["tp"])
            out[key] = None
        except ValueError as e:
            out[key] = str(e)
        after = {n: (type(p), p.data_ptr()) for n, p in model.named_parameters()}
        out[key + "_unchanged"] = before == after and not tpn.is_tensor_parallel(model)

    # down_proj: in / tp is not a whole number of scale blocks (MXFP4 160 -> 80, NVFP4 144 -> 72, GGUF
    # 768 -> 384).
    wide = {"mxfp4": 160, "nvfp4": 144}.get(kind, 768)
    attempt("misaligned", _peft(_packed_llama(kind, intermediate = wide)))
    if kind in GGUF:
        return out
    model = _peft(_packed_llama(kind))
    m = model.base_model.model.model.layers[0].mlp.up_proj.base_layer
    m.weight_scale = nn.Parameter(m.weight_scale.data[:, :-1].clone(), requires_grad = False)
    attempt("bad_scale", model)
    if kind == "nvfp4":  # float scales can be trainable; e8m0 bytes cannot
        model = _peft(_packed_llama(kind))
        model.base_model.model.model.layers[
            0
        ].mlp.up_proj.base_layer.weight_global_scale.requires_grad_(True)
        attempt("trainable", model)
    return out


CASES = {"parity": _case_parity, "export": _case_export, "refusals": _case_refusals}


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
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 300)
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
    if kwargs.get("kind") in GGUF:
        pytest.importorskip("triton")  # unsloth.models.gguf_packed imports the kernels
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
            p.join(900)
        codes = [p.exitcode for p in procs]
        assert codes == [0] * world, f"rank exit codes {codes}"
        return [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(world)
        ]


@pytest.mark.parametrize("kind", ["mxfp4", "nvfp4", *GGUF])
def test_tp2_packed4_lora_matches_one_process(kind):
    for res in _spawn("parity", 2, kind = kind):
        ref_logits, ref_grads, ref_losses, ref_norms = res["ref"]
        logits, grads, losses, norms = res["tp"]
        assert res["sharded"] == 14  # 7 projections x 2 layers
        assert res["styles"] == {"colwise", "rowwise"}
        assert res["shard_err"] == 0.0
        assert res["lora_ok"]
        assert res["kernel_err"] < 1e-5, res["kernel_err"]
        assert res["generate"]
        before, after = res["bytes"]
        # Codes and scales split in two; only the 4-byte NVFP4 global scales are replicated.
        assert after <= before / 2 * 1.01, (before, after)
        assert res["dense_err"] < 1e-5, res["dense_err"]
        torch.testing.assert_close(logits, ref_logits, rtol = 1e-5, atol = 1e-5)
        assert set(grads) == set(ref_grads) and grads
        for name in ref_grads:
            # Per tensor: a runner's CPU kernels decide the last bits of single small entries.
            distance = float((grads[name] - ref_grads[name]).norm() / ref_grads[name].norm())
            assert distance < 1e-3, (name, distance)
        # Adam (lr 1e-2) turns the last bits of the GGUF model's tiny gradients into 3e-5 on the second loss.
        assert losses == pytest.approx(ref_losses, rel = 1e-4 if kind in GGUF else 1e-5, abs = 1e-6)
        assert norms == pytest.approx(ref_norms, rel = 1e-4 if kind in GGUF else 1e-5)


@pytest.mark.parametrize("kind", ["mxfp4", "nvfp4", *GGUF])
def test_tp2_packed4_export_round_trip(kind):
    for res in _spawn("export", 2, kind = kind):
        assert res["keys_ok"] and res["state_ok"]
        assert res["merge_err"] and max(res["merge_err"].values()) == 0.0, res["merge_err"]
        assert res["shards_back"]
        assert res["cached"] == []
        assert res["after_release_err"] < 1e-5


@pytest.mark.parametrize("kind", ["mxfp4", "nvfp4"])
def test_tp2_packed4_refusals_leave_the_model_untouched(kind):
    for res in _spawn("refusals", 2, kind = kind):
        assert "row sharding would split scale blocks" in (res["misaligned"] or ""), res[
            "misaligned"
        ]
        assert "weight_scale" in (res["bad_scale"] or ""), res["bad_scale"]
        keys = ["misaligned", "bad_scale"]
        if kind == "nvfp4":
            assert "freeze it" in (res["trainable"] or ""), res["trainable"]
            keys.append("trainable")
        for key in keys:
            assert res[key + "_unchanged"], key


@pytest.mark.parametrize("kind", list(GGUF))
def test_tp2_gguf_refuses_a_split_block(kind):
    for res in _spawn("refusals", 2, kind = kind):
        # Q8_0 blocks hold 32 inputs: 768 / 2 = 384 splits on one.
        if kind == "gguf_q8":
            assert res["misaligned"] is None
            continue
        assert "row sharding would split blocks" in (res["misaligned"] or ""), res["misaligned"]
        assert res["misaligned_unchanged"]


@pytest.mark.parametrize("kind", ["mxfp4", "nvfp4"])
def test_packed4_lm_head_is_not_vocab_sharded(kind):
    tpn = _unsloth()
    model = _llama()
    g = torch.Generator().manual_seed(0)
    make = _mxfp4 if kind == "mxfp4" else _nvfp4
    model.lm_head = make(model.config.vocab_size, model.config.hidden_size, g)
    why = tpn._vocab_head_refusal(
        model, model.lm_head, model.model.embed_tokens, 2, tpn._tp_chain(model)
    )
    assert why == "a quantized or already distributed lm_head", why
