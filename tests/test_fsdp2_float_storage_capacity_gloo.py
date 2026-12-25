# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""test_fsdp2_absmax_shard_gloo's harness on 2 gloo ranks with short-byte bfloat16 weights (see _LAYERS)."""

import importlib.util
import os
from pathlib import Path

import pytest
import torch

_HERE = Path(__file__).resolve().parent
_LAYERS = ((129, 129, True), (129, 129, False), (129, 256, True))


def _absmax_harness():
    spec = importlib.util.spec_from_file_location(
        "_unsloth_absmax_harness", _HERE / "test_fsdp2_absmax_shard_gloo.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._LAYERS = _LAYERS
    return module


harness = _absmax_harness()


def _byte_dequant(bnb):
    out = []
    for i, (in_f, out_f, nested) in enumerate(_LAYERS):
        torch.manual_seed(10 + i)  # _Lora4bit's seed: the same init draws, then the weight
        bnb.nn.Linear4bit(in_f, out_f, bias = False, compress_statistics = nested, quant_type = "nf4")
        w = bnb.nn.Params4bit(
            torch.randn(out_f, in_f) * 0.05,
            requires_grad = False,
            compress_statistics = nested,
            quant_type = "nf4",
            quant_storage = torch.uint8,
            blocksize = 64,
        ).to("cpu")
        out.append(bnb.functional.dequantize_4bit(w.data, w.quant_state))
    return out


def _guarded_case(rank, world_size, guard):
    from transformers import BitsAndBytesConfig

    import bitsandbytes

    shim = bool(getattr(bitsandbytes, "__unsloth_shim__", False))
    bnb = harness._bnb(shim)
    q = harness._load("fsdp2_qlora")
    out = {}
    if guard:
        # Explicit bf16 storage: the automatic choice is covered in test_fsdp2_float_storage_capacity.py.
        config = BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_quant_storage = torch.bfloat16)
        q.set_fsdp2_quant_storage(config, torch.bfloat16)
        out["guarded"] = getattr(bnb.functional.quantize_4bit, "_unsloth_packed_capacity", False)
    try:
        model = harness._model(bnb)
    except Exception as error:
        out["build_error"] = f"{type(error).__name__}: {error}"
        return out
    out["storage"] = [str(layer.base.weight.dtype) for layer in model]
    out["byte_storage_dequant_bitwise"] = [
        torch.equal(
            bnb.functional.dequantize_4bit(l.base.weight.data, l.base.weight.quant_state), ref
        )
        for l, ref in zip(model, _byte_dequant(bnb))
    ]
    out.update(harness._case(rank, world_size, shim))
    return out


def _worker(rank, world_size, port, guard, queue):
    try:
        os.environ.update(
            MASTER_ADDR = "127.0.0.1",
            MASTER_PORT = str(port),
            RANK = str(rank),
            WORLD_SIZE = str(world_size),
        )
        import torch.distributed as dist

        dist.init_process_group("gloo", rank = rank, world_size = world_size)
        result = _guarded_case(rank, world_size, guard)
        queue.put((rank, result))
        dist.destroy_process_group()
    except BaseException as error:
        import traceback
        queue.put((rank, {"error": f"{type(error).__name__}: {error}\n{traceback.format_exc()}"}))


def _run(guard, world_size = 2):
    from tests._rendezvous_port import free_port
    port = free_port()
    return harness._spawn(_worker, [(r, world_size, port, guard) for r in range(world_size)], False)


_SAME = (
    "steps_changed_loss",
    "losses_bitwise",
    "grads_bitwise",
    "single_loss_bitwise",
    "single_grads_close",
    "save_left_shards",
    "after_save_loss_bitwise",
    "dcp_keys_equal",
    "dcp_absmax_equal",
    "dcp_rewrite_changed",
    "dcp_restore_bitwise",
    "dcp_resume_bitwise",
    "dcp_offload_ok",
)


def test_short_packed_weights_shard_save_and_resume():
    bnb = pytest.importorskip("bitsandbytes")
    q = harness._load("fsdp2_qlora")
    # Unsloth's stand-in allocates enough by itself: no guard, the same results.
    needs_guard = not getattr(bnb, "__unsloth_shim__", False)
    if needs_guard and not q._quantize_4bit_underallocates():
        pytest.skip(f"bitsandbytes {bnb.__version__} sizes float storage itself")
    if not q.float_storage_survives_wrap(native = True):
        pytest.skip("this torch's FSDP2 upcasts float packed storage")
    results = _run(guard = True)
    all_true = [True] * len(_LAYERS)
    for rank, r in results.items():
        assert r["guarded"] == needs_guard and r["storage"] == ["torch.bfloat16"] * len(_LAYERS), r
        assert r["byte_storage_dequant_bitwise"] == all_true, r
        assert r["dequant_bitwise"] == all_true and r["single_dequant_bitwise"] == all_true, r
        for key in _SAME:
            assert r[key], (key, r)
    writer = results[0]
    assert writer["save_keys_equal"] and writer["save_bytes_equal"], writer
    assert writer["reload_dequant_bitwise"] == all_true, writer


def test_without_the_guard_the_release_cannot_build_them():
    bnb = pytest.importorskip("bitsandbytes")
    if getattr(bnb, "__unsloth_shim__", False):
        pytest.skip("Unsloth's stand-in sizes its own storage")
    if not harness._load("fsdp2_qlora")._quantize_4bit_underallocates():
        pytest.skip(f"bitsandbytes {bnb.__version__} sizes float storage itself")
    results = _run(guard = False)
    assert all("build_error" in r for r in results.values()), results
