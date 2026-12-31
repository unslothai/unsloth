# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A row shard scales by its own maximum, so tp 2 rounds unlike one process."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import copy  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

pytest.importorskip("torchao.float8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_gloo import _free_port, _import_checkout_unsloth  # noqa: E402

LAYERS, PROJS = 2, 7


def _model(layers = LAYERS, hidden = 128):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size = 256,
        hidden_size = hidden,
        intermediate_size = 2 * hidden,
        num_hidden_layers = layers,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = hidden // 4,
        tie_word_embeddings = False,
    )
    config._attn_implementation = "eager"
    return Qwen3ForCausalLM(config).to(torch.bfloat16)


def _lora(model):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(1)
    config = LoraConfig(r = 8, lora_alpha = 16, target_modules = "all-linear", init_lora_weights = False)
    return get_peft_model(model, config)


def _tensor_mm(a, b, scale_a, scale_b, out_dtype, fast_accum):
    return ((a.float() * scale_a) @ (b.float() * scale_b)).to(out_dtype)


def _fp8_on_the_cpu(rowwise):
    """No fp8 GEMM on CPU: dequantize + matmul, with the real quantizers and routing."""
    from unsloth.kernels import fp8_lora

    fp8_lora._MIN_ROWS = 0
    fp8_lora._scaling_for = lambda device: "row" if rowwise else "tensor"
    fp8_lora._rowwise_ok = lambda dtype, device: rowwise
    fp8_lora._rowwise_scaled_mm = fp8_lora._scaled_mm = _tensor_mm
    fp8_lora.reset_fp8_lora_stats()
    return fp8_lora.FP8_LORA_STATS


def _step(model, ids, tpn):
    model.train()
    loss = model(input_ids = ids, labels = ids, use_cache = False).loss
    loss.backward()
    grads = {
        n: tpn._full(p.grad, p).detach().float().clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }
    model.zero_grad(set_to_none = True)
    return float(loss), grads


def swap_first_layer(model, layers, tpn):
    from torch.multiprocessing.reductions import StorageWeakRef
    from unsloth.models.layout_offload import swap_tensor_parallel_shards

    shards = [tpn._frozen_local(p) for p in layers[0].parameters() if not p.requires_grad]
    shards = [t for t in shards if t.dim() == 2]
    left = [StorageWeakRef(t.untyped_storage()) for t in shards]
    host = [t.clone() for t in shards]
    for t in shards:
        t.data = t.new_empty(0)
    swap_tensor_parallel_shards(model, layers, [0])
    freed = all(ref.expired() for ref in left)
    for t, h in zip(shards, host):
        t.data = h
    return freed


def _moves(tp, ids, tpn, f8, stats):
    from torch.multiprocessing.reductions import StorageWeakRef

    layers = tp.base_model.model.model.layers
    old = StorageWeakRef(tpn._local(layers[1].mlp.down_proj.base_layer.weight).untyped_storage())
    tp._apply(lambda t: t.clone())
    out = {"move_freed": old.expired()}
    stats["fwd"] = stats["fwd_16bit"] = 0
    out["moved"], out["moved_fwd"] = _step(tp, ids, tpn), stats["fwd"]
    out["swap_freed"] = swap_first_layer(tp, layers, tpn)
    stats["fwd"] = 0
    out["swapped"], out["swapped_fwd"] = _step(tp, ids, tpn), stats["fwd"]
    layers.__dict__["_unsloth_block_swap"] = types.SimpleNamespace(indices = [0])
    for module in layers[0].modules():
        module.__dict__.pop(
            tpn._LOCAL_BASE, None
        )  # as when the swap came first: none is made over an evicted shard
    out["again"] = len(f8.enable_fp8_lora(tp, f8.FP8_LORA_RECIPE, allow_cpu = True))
    out["none_made"] = not any(tpn._LOCAL_BASE in m.__dict__ for m in layers[0].modules())
    out["bases"] = len(f8._fp8_lora_owner(tp).__dict__["_unsloth_fp8_lora_bases"])
    return out


def _exact(mesh):
    """The MLP output writing the first token's huge activation must stay 16-bit under INT8 LoRA."""
    from unsloth.kernels import int8_lora
    from unsloth.models import float8_training as f8
    from unsloth.models import tp_native as tpn

    int8_lora.min_hidden = lambda device = None: 0
    layers, spike = 16, 3
    out = {"want": [f"layers.{spike}.mlp.down_proj"]}
    for probed_first in (True, False):
        model = _model(layers, hidden = 512)
        with torch.no_grad():
            model.model.layers[spike].mlp.down_proj.weight.mul_(3000.0)
        model = _lora(model)
        for name, p in model.named_parameters():
            if "lora_B" in name:
                torch.nn.init.zeros_(p)
        if probed_first:
            f8.int8_exact_linears(model)
        tpn.apply_tensor_parallel(model, mesh)
        converted = f8.enable_fp8_lora(model, f8.INT8_LORA_RECIPE, allow_cpu = True)
        names = {n for n, m in model.named_modules() if hasattr(m, "lora_A")}
        out[probed_first] = [n[n.index("layers.") :] for n in names - set(converted)]
        assert len(converted) == PROJS * layers - 1
    return out


def _small_updates(mesh):
    """How much of a small LoRA reaches the output of a shard whose base load_in_8bit = "int8" made."""
    from unsloth.kernels import int8_lora
    from unsloth.models import float8_training as f8
    from unsloth.models import tp_native as tpn

    def product(
        x,
        wq,
        ws,
        delta = None,
    ):
        out = x.float() @ int8_lora.dequantize_weight(wq, ws, torch.float32).t()
        return (out if delta is None else out + delta.float()).to(x.dtype)

    int8_lora.min_hidden = lambda device = None: 0
    int8_lora._MIN_ROWS = 0
    int8_lora.int8_lora_fwd = product  # no int8 GEMM on CPU
    model = _lora(_model(hidden = 512)).train()
    tpn.apply_tensor_parallel(model, mesh)
    assert len(f8.enable_fp8_lora(model, f8.INT8_LORA_RECIPE, allow_cpu = True)) == LAYERS * PROJS
    out = {}
    for name in ("self_attn.q_proj", "mlp.down_proj"):
        layer = model.get_submodule(f"base_model.model.model.layers.0.{name}")
        A, B = (tpn._local(lora["default"].weight) for lora in (layer.lora_A, layer.lora_B))
        gen = torch.Generator().manual_seed(4)
        x = torch.randn(1, 2048, A.shape[1], generator = gen).to(torch.bfloat16)
        with torch.no_grad():
            size = B.clone()
            B.zero_()
            base = tpn._tp_projection_compute(layer, x).float()
            B.copy_(size.sign() * 1e-5)
            term = layer.scaling["default"] * (x.float() @ A.float().t()) @ B.float().t()
            got = tpn._tp_projection_compute(layer, x).float()
        out[name] = float(((got - base) * term).sum() / term.square().sum())
    return out


def _case(rank, world, kind):
    from torch.distributed.device_mesh import init_device_mesh
    from unsloth.models import float8_training as f8
    from unsloth.models import tp_native as tpn
    from unsloth.models.tp_replica import gather_replica, release_replica

    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))["tp"]
    if kind == "int8_exact":
        return _exact(mesh)
    if kind == "int8_small":
        return _small_updates(mesh)
    ids = torch.randint(0, 256, (2, 13), generator = torch.Generator().manual_seed(3))
    full = kind.startswith("float8")
    exact = _model() if full else _lora(_model())
    one, tp = copy.deepcopy(exact), copy.deepcopy(exact)
    calls, stats = [], None
    if full:
        from torchao.float8 import Float8LinearConfig
        from torchao.float8 import float8_linear as fl

        forward = fl.Float8Linear.forward

        def counted(self, x):
            calls.append(tuple(self.weight.shape))
            return forward(self, x)

        fl.Float8Linear.forward = counted
        config = Float8LinearConfig(emulate = True)
        keep = lambda m, name: "lm_head" not in name  # noqa: E731
        for model in (one, tp):
            f8.convert_model_to_float8_training(
                model, config, size_filter = False, check_hardware = False, module_filter_fn = keep
            )
        if kind == "float8_subclass":
            renamed = type("MyFp8Linear", (fl.Float8Linear,), {})
            for module in tp.modules():
                if isinstance(module, fl.Float8Linear):
                    module.__class__ = renamed
    else:
        stats = _fp8_on_the_cpu(kind == "fp8_lora_row")
        f8.enable_fp8_lora(one, f8.FP8_LORA_RECIPE, allow_cpu = True)
        if kind == "fp8_lora_tensor":  # attached to the whole weights before the cut
            f8.enable_fp8_lora(tp, f8.FP8_LORA_RECIPE, allow_cpu = True)
    tpn.apply_tensor_parallel(tp, mesh)
    if not full:
        converted = f8.enable_fp8_lora(tp, f8.FP8_LORA_RECIPE, allow_cpu = True)
        assert len(converted) == LAYERS * PROJS, converted
    res = {"exact": _step(exact, ids, tpn), "one": _step(one, ids, tpn)}
    calls.clear()
    if stats is not None:
        for key in stats:
            stats[key] = 0
    res["tp"] = _step(tp, ids, tpn)
    res["calls"], res["stats"] = len(calls), None if stats is None else dict(stats)
    if not full:
        # What the fused LoRA kernels get: this rank's 16-bit shard with fp8 codes of the same shape.
        from unsloth.kernels.utils import get_lora_parameters

        proj = tp.base_model.model.model.layers[0].mlp.down_proj
        W, state, *_ = get_lora_parameters(proj)
        assert W.shape == (128, 128) and state.w8.shape == W.shape and state._unsloth_fp8_dgrad
    want = {k: v for k, v in exact.state_dict().items() if "lora_" not in k}
    state = tpn.tp_full_state_dict(tp)
    res["saved_exact"] = all(torch.equal(state[k], v) for k, v in want.items())
    gather_replica(tp, "all", keep = True, what = "save")
    with torch.no_grad():
        tp.eval(), exact.eval(), one.eval()
        whole = (one if full else exact)(input_ids = ids, use_cache = False).logits
        res["replica_err"] = float((tp(input_ids = ids, use_cache = False).logits - whole).abs().max())
    release_replica(tp)
    res["again"] = _step(tp, ids, tpn)
    if not full:
        res["moves"] = _moves(tp, ids, tpn, f8, stats)
    return res


def _worker(rank, world, port, tmp, kind):
    import datetime

    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        UNSLOTH_FP8_LORA_FUSED_OPS = "0",
    )
    torch.set_num_threads(2)
    error = _import_checkout_unsloth()
    if error is not None:
        torch.save({"skip": error}, os.path.join(tmp, f"result_{rank}.pt"))
        return
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 300)
    )
    try:
        torch.save(_case(rank, world, kind), os.path.join(tmp, f"result_{rank}.pt"))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _distance(got, want):
    assert set(got) == set(want) and got
    a = torch.cat([got[k].double().flatten() for k in sorted(want)])
    b = torch.cat([want[k].double().flatten() for k in sorted(want)])
    return float((a - b).norm() / b.norm())


def _run(kind):
    with tempfile.TemporaryDirectory() as tmp:
        ctx = multiprocessing.get_context("spawn")
        port = _free_port()
        procs = [ctx.Process(target = _worker, args = (r, 2, port, tmp, kind)) for r in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        assert [p.exitcode for p in procs] == [0, 0]
        results = [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False) for r in range(2)
        ]
    if "skip" in results[0]:
        pytest.skip(f"import unsloth failed on this host: {results[0]['skip']}")
    return results


@pytest.mark.parametrize(
    "kind", ["fp8_lora_row", "fp8_lora_tensor", "float8_training", "float8_subclass"]
)
def test_tp2_low_precision_training_is_no_further_from_16_bit(kind):
    for res in _run(kind):
        alone, split = (_distance(res[k][1], res["exact"][1]) for k in ("one", "tp"))
        print(kind, "distance to 16 bit: one process", alone, "tp 2", split)
        assert alone > 1e-3, "fp8 did not run in one process"
        assert 1e-3 < split <= 1.15 * alone, (split, alone)
        assert res["tp"][0] == pytest.approx(res["exact"][0], rel = 1e-2)
        assert _distance(res["again"][1], res["tp"][1]) < 1e-6  # the shards are back after a gather
        if kind.startswith("float8"):
            assert res["calls"] == LAYERS * PROJS, res["calls"]
        else:
            stats = res["stats"]
            assert stats["fwd"] == LAYERS * PROJS and stats["dgrad"] > 0, stats
            assert stats["fwd_16bit"] == stats["dgrad_16bit"] == 0, stats
            moves = res["moves"]
            assert moves["move_freed"] and moves["swap_freed"] and moves["none_made"]
            assert moves["moved_fwd"] == LAYERS * PROJS
            assert _distance(moves["moved"][1], res["tp"][1]) < 1e-6
            assert moves["swapped_fwd"] == moves["again"] == moves["bases"] == (LAYERS - 1) * PROJS
            assert 1e-3 < _distance(moves["swapped"][1], res["exact"][1]) <= split
        assert res["saved_exact"]
        assert res["replica_err"] == 0.0


def test_tp2_int8_lora_keeps_the_same_layer_in_16_bit_as_one_gpu():
    for res in _run("int8_exact"):
        assert res[True] == res[False] == res["want"]


def test_tp2_int8_lora_keeps_small_updates():
    for res in _run("int8_small"):
        assert all(0.9 < share < 1.1 for share in res.values()), res
