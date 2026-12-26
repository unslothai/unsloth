# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""apply_tensor_parallel on float8 checkpoint weights (block, per-row and per-tensor scales), gloo CPU world
of 2 ranks vs the same model in one process. CPU has no float8 GEMM, so both sides run one dequantize-then-
matmul oracle for the base GEMM (tp_native._fp8_gemm); what is proven here is that every rank holds whole
scale blocks cut exactly where its weight shard is, so the sharded forward and the LoRA backward match the
one-process model, and that each rank keeps about 1 / tp of the float8 weight bytes."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import LLAMA, _batch, build, tpn  # noqa: E402

_E4M3_MAX = 448.0
SIZES = {
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
}


def _dequant(W, scale, block):
    """float64 W * scale, expanding block / row / tensor scales (the oracle both sides share)."""
    W = W.to(torch.float64)
    s = scale.to(torch.float64)
    if s.numel() == 1:
        return W * s.reshape(())
    if s.shape[1] == 1 and block is None:
        return W * s
    s = s.repeat_interleave(block[0], 0)[: W.shape[0]].repeat_interleave(block[1], 1)[
        :, : W.shape[1]
    ]
    return W * s


def _oracle_gemm(x, W, scale):
    block = getattr(scale, "block_size", None) or getattr(W, "block_size", None)
    return F.linear(x.to(torch.float64), _dequant(W, scale, block)).to(x.dtype)


class FP8Linear(torch.nn.Linear):
    """A frozen float8 checkpoint Linear: weight codes plus weight_scale_inv (block) or weight_scale."""

    def forward(self, x):
        name = "weight_scale_inv" if "weight_scale_inv" in self._parameters else "weight_scale"
        scale = getattr(self, name)
        if self.block_size is not None:
            scale.block_size = list(self.block_size)
        out = tpn._fp8_gemm(x, self.weight, scale)
        return out if self.bias is None else out + self.bias.to(out.dtype)


def _quantize(w, kind, block):
    w = w.double()
    if kind == "tensor":
        scale = (w.abs().max() / _E4M3_MAX).reshape(1)
        full = scale
    elif kind == "row":
        scale = w.abs().amax(1, keepdim = True) / _E4M3_MAX
        full = scale
    else:
        o, i = w.shape
        grid = w.reshape(o // block[0], block[0], i // block[1], block[1])
        scale = grid.abs().amax((1, 3)) / _E4M3_MAX
        full = scale.repeat_interleave(block[0], 0).repeat_interleave(block[1], 1)
    codes = (w / full).to(torch.float8_e4m3fn)
    return codes, scale.float()


def _fp8_layers(model, kind, block):
    """Every decoder Linear -> FP8Linear with the same codes and scales in every process."""
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if type(child) is not torch.nn.Linear or ".layers." not in f".{name}.":
                continue
            q = FP8Linear(child.in_features, child.out_features, bias = child.bias is not None)
            codes, scale = _quantize(child.weight.data, kind, block)
            q.weight = torch.nn.Parameter(codes, requires_grad = False)
            q.register_parameter(
                "weight_scale_inv" if kind == "block" else "weight_scale",
                torch.nn.Parameter(scale, requires_grad = False),
            )
            q.block_size = list(block) if kind == "block" else None
            if child.bias is not None:
                q.bias = child.bias
            setattr(module, child_name, q)
    return model


def _fp8_model(
    kind,
    block = (32, 32),
    seed = 0,
):
    from peft import LoraConfig, get_peft_model

    model = _fp8_layers(build(LLAMA, SIZES, lora = False, seed = seed), kind, block)
    torch.manual_seed(seed + 1)
    config = LoraConfig(r = 4, lora_alpha = 8, target_modules = "all-linear", init_lora_weights = False)
    return get_peft_model(model, config).train()


def _train(model, ids, steps, clip):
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


def _fp8_bytes(model):
    """Bytes of float8 codes and their scales this process holds (local shards after tensor parallel)."""
    total = 0
    for m in model.modules():
        if isinstance(m, FP8Linear):
            for name, p in m._parameters.items():
                if name == "weight" or "scale" in name:
                    t = tpn._local(p)
                    total += t.numel() * t.element_size()
    return total


def _case_parity(rank, world, kind):
    from torch.distributed.device_mesh import init_device_mesh

    tpn._fp8_gemm = _oracle_gemm  # CPU: one dequantize oracle on both sides
    ref, model = _fp8_model(kind), _fp8_model(kind)
    block = (32, 32) if kind == "block" else None
    full = {}
    for n, m in model.named_modules():
        if isinstance(m, FP8Linear):
            name = "weight_scale_inv" if kind == "block" else "weight_scale"
            full[n] = (m.weight.data.clone(), getattr(m, name).data.clone())
    bytes_before = _fp8_bytes(model)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"])
    bytes_after = _fp8_bytes(model)
    # Every rank's codes and scales are exactly the slice of the one-process ones, and dequantize to the slice.
    shard_err, lora_scale_ok, styles = 0.0, True, set()
    for region in model._unsloth_tp_plan.regions:
        for proj in region.projs:
            base = proj.module.base_layer
            name = next(n for n, m in model.named_modules() if m is base)
            W, s = full[name]
            col = proj.style == tpn.COLWISE
            styles.add(proj.style)
            dim = 0 if col else 1
            parts = proj.parts if col else (W.shape[1],)
            want_w = tpn.shard_slice(W.view(torch.uint8), dim, parts, rank, world)
            local_w = tpn._local(base.weight).view(torch.uint8)
            assert torch.equal(local_w, want_w), name
            local_s = tpn._fp8_local_scale(base)
            if kind == "block":
                grid = tuple(p // block[0] for p in parts) if col else (s.shape[1],)
                want_s = tpn.shard_slice(s, dim, grid, rank, world)
            elif kind == "row" and col:
                want_s = tpn.shard_slice(s, 0, parts, rank, world)
            else:
                want_s = s
            assert torch.equal(local_s, want_s), (name, local_s.shape, want_s.shape)
            deq = _dequant(tpn._local(base.weight), local_s, block)
            want = tpn.shard_slice(_dequant(W, s, block), dim, parts, rank, world)
            shard_err = max(shard_err, float((deq - want).abs().max()))
            # The fused LoRA kernels read the local scale as the weight's quant state.
            W_l, W_quant, *_ = tpn._tp_lora_parameters(proj.module)
            lora_scale_ok &= W_quant is not None and torch.equal(W_quant, want_s)
            lora_scale_ok &= W_l.shape == want_w.shape
    generated = model.generate(
        input_ids = torch.zeros(1, 2, dtype = torch.long), max_new_tokens = 2, pad_token_id = 0
    )
    gen_ref = ref.generate(
        input_ids = torch.zeros(1, 2, dtype = torch.long), max_new_tokens = 2, pad_token_id = 0
    )
    ids = _batch(ref)
    return {
        "ref": _train(ref, ids, 3, torch.nn.utils.clip_grad_norm_),
        "tp": _train(model, ids, 3, tpn.tp_clip_grad_norm_),
        "shard_err": shard_err,
        "lora_scale_ok": bool(lora_scale_ok),
        "styles": styles,
        "bytes": (bytes_before, bytes_after),
        "generate": torch.equal(generated, gen_ref),
    }


def _case_refusals(rank, world):
    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    out = {}
    # 64-row blocks: k_proj / v_proj (64 rows) leave 32 rows per rank, half a block.
    model = _fp8_model("block", block = (64, 64))
    before = {n: (type(p), p.data_ptr()) for n, p in model.named_parameters()}
    try:
        tpn.apply_tensor_parallel(model, mesh["tp"])
        out["misaligned"] = None
    except ValueError as e:
        out["misaligned"] = str(e)
    after = {n: (type(p), p.data_ptr()) for n, p in model.named_parameters()}
    out["unchanged"] = before == after and not tpn.is_tensor_parallel(model)
    # A float8 weight whose scale layout matches no supported scheme (a column grid).
    model = _fp8_model("row")
    m = model.base_model.model.model.layers[0].mlp.up_proj.base_layer
    m.weight_scale = torch.nn.Parameter(torch.ones(1, m.in_features), requires_grad = False)
    try:
        tpn.apply_tensor_parallel(model, mesh["tp"])
        out["bad_scale"] = None
    except ValueError as e:
        out["bad_scale"] = str(e)
    # INT8 full finetuning: its layers would run in 16-bit on the shards.
    model = build(LLAMA, SIZES)
    model.base_model.model.model.layers[0].mlp.up_proj.base_layer.__class__ = type(
        "Int8TrainingLinear", (torch.nn.Linear,), {}
    )
    try:
        tpn.apply_tensor_parallel(model, mesh["tp"])
        out["int8_full"] = None
    except ValueError as e:
        out["int8_full"] = str(e)
    # A 16-bit weight with a leftover weight_scale_inv shards as on main (its forward ignores the scale).
    model = build(LLAMA, SIZES)
    m = model.base_model.model.model.layers[0].mlp.up_proj.base_layer
    m.weight_scale_inv = torch.nn.Parameter(torch.ones(1), requires_grad = False)
    tpn.apply_tensor_parallel(model, mesh["tp"])
    out["bf16_scale_inv"] = tpn.is_tensor_parallel(model)
    return out


CASES = {"parity": _case_parity, "refusals": _case_refusals}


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


@pytest.mark.parametrize("kind", ["block", "row", "tensor"])
def test_tp2_fp8_lora_matches_one_process(kind):
    for res in _spawn("parity", 2, kind = kind):
        ref_logits, ref_grads, ref_losses, ref_norms = res["ref"]
        logits, grads, losses, norms = res["tp"]
        assert res["shard_err"] == 0.0
        assert res["lora_scale_ok"]
        assert res["styles"] == {tpn.COLWISE, tpn.ROWWISE}
        assert res["generate"]
        before, after = res["bytes"]
        # Codes split in two; replicated per-row / per-tensor scales of row projections are a few bytes.
        assert after <= before / 2 * 1.1, (before, after)
        torch.testing.assert_close(logits, ref_logits, rtol = 1e-5, atol = 1e-5)
        assert set(grads) == set(ref_grads) and grads
        for name in ref_grads:
            torch.testing.assert_close(grads[name], ref_grads[name], rtol = 1e-4, atol = 1e-6, msg = name)
        assert losses == pytest.approx(ref_losses, rel = 1e-5, abs = 1e-6)
        assert norms == pytest.approx(ref_norms, rel = 1e-5)


def test_tp2_fp8_refusals_leave_the_model_untouched():
    for res in _spawn("refusals", 2):
        assert "column sharding would split weight_scale_inv blocks" in (res["misaligned"] or "")
        assert res["unchanged"]
        assert "only per-tensor, per-row (out, 1) and block" in (res["bad_scale"] or "")
        assert "INT8 full finetuning" in (res["int8_full"] or "")
        assert res["bf16_scale_inv"]
