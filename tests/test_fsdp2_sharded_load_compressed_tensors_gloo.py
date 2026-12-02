# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 sharded loading of a pre-quantized compressed-tensors checkpoint (NVFP4 codes + FP8 row
scales, FP8 channel weights + 16-bit scales), on a gloo CPU world of 2: each rank keeps only its dim-0 rows
of the codes and row scales as transformers sets them (global scales whole), the rows are byte-equal to the
full load's, the NVFP4 codes stay FSDP2 shards (never gathered whole), the FP8 layers decompressed after the
load become their dense weight's rows, and LoRA trains exactly like a full load + shard_model."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts
    os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

pytest.importorskip("compressed_tensors")
transformers = pytest.importorskip("transformers")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))
import test_sharded_load_bnb4_gloo as bnb4  # noqa: E402

try:
    from transformers import core_model_loading as _core_model_loading
except ImportError:
    _core_model_loading = None
if not hasattr(_core_model_loading, "set_param_for_module"):
    pytest.skip(
        "transformers without core_model_loading.set_param_for_module (4.x) keeps the full load",
        allow_module_level = True,
    )

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _route_on_cpu(lu):
    """The production NVFP4 route checks the codes sit on a GPU; the same checks minus the device here."""
    original = lu._nvfp4_module_routable

    def routable(module):
        packed = getattr(module, "weight_packed", None)
        if isinstance(packed, torch.Tensor) and packed.device.type == "cpu":
            scale = getattr(module, "weight_scale", None)
            gs = getattr(module, "weight_global_scale", None)
            return (
                type(module) is torch.nn.Linear
                and packed.dtype == torch.uint8
                and packed.dim() == 2
                and isinstance(scale, torch.Tensor)
                and scale.dtype == torch.float8_e4m3fn
                and tuple(scale.shape) == (packed.shape[0], packed.shape[1] * 2 // 16)
                and isinstance(gs, torch.Tensor)
                and gs.numel() == 1
                and "weight" not in module._parameters
            )
        return original(module)

    lu._nvfp4_module_routable = routable


def _load(ckpt):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(
        ckpt, dtype = torch.bfloat16, attn_implementation = "eager", device_map = {"": "cpu"}
    )


def _prepare(lu, model):
    from peft import LoraConfig, get_peft_model

    lu._prepare_compressed_tensors_model(model)
    nvfp4 = sum(type(m).__name__ == "_UnslothNVFP4Linear" for m in model.modules())
    torch.manual_seed(0)
    model = get_peft_model(
        model, LoraConfig(r = 4, lora_alpha = 8, target_modules = TARGETS, init_lora_weights = "gaussian")
    )
    return model, nvfp4


def _rows_of(model):
    return {
        n: p.detach().clone()
        for n, p in model.named_parameters()
        if n.endswith(("weight_packed", "weight_scale", ".weight")) and "lora_" not in n
    }


def _case_ct(
    rank,
    world,
    tmp,
    ckpt,
    nvfp4_kernels = "1",
):
    import importlib

    # "0": NVFP4 layers are not routed either, so the whole model is decompressed after the load.
    os.environ["UNSLOTH_COMPRESSED_TENSORS_NVFP4_KERNELS"] = nvfp4_kernels

    from test_fsdp2_native_sharded_load_gloo import _train
    from test_fsdp2_native_units import _load_native
    from torch.distributed.tensor import DTensor
    from unsloth_models_loader import load_models_module

    native = _load_native()
    loading = importlib.import_module("unsloth.models.fsdp2_load")
    lu = load_models_module("loader_utils")
    _route_on_cpu(lu)
    config = native.FSDP2Config(param_dtype = torch.bfloat16, device = "cpu")

    whole = _load(ckpt)
    whole_rows = {
        n: p.detach().clone()
        for n, p in whole.named_parameters()
        if n.endswith(("weight_packed", "weight_scale", "weight"))
    }
    whole, whole_nvfp4 = _prepare(lu, whole)
    native.shard_model(whole, config)

    with loading.fsdp2_sharded_loading() as state:
        model = _load(ckpt)
    stats = dict(model.__dict__.get("_unsloth_fsdp2_load_stats", {}))
    kept, equal = 0, []
    for n, p in model.named_parameters():
        info = getattr(p, loading._PRELOAD, None)
        if info is None or not n.endswith(("weight_packed", "weight_scale", "weight")):
            continue
        start, stop = info["rows"]
        want = whole_rows[n][start:stop]
        kept += 1
        equal.append(
            (
                n,
                str(p.dtype),
                tuple(info["shape"]) == tuple(whole_rows[n].shape)
                and torch.equal(p.detach().view(torch.uint8), want.view(torch.uint8)),
            )
        )
    packed_full = sum(
        v.numel() * v.element_size() for n, v in whole_rows.items() if n.endswith("weight_packed")
    )
    unsharded = None
    try:
        model(input_ids = torch.zeros((1, 3), dtype = torch.long))
    except RuntimeError as exc:
        unsharded = str(exc)
    model, nvfp4 = _prepare(lu, model)
    native.shard_model(model, config)
    packed_local, packed_dtensors = 0, 0
    for n, p in model.named_parameters():
        if n.endswith("weight_packed"):
            local = p.to_local() if isinstance(p, DTensor) else p
            packed_local += local.numel() * local.element_size()
            packed_dtensors += isinstance(p, DTensor)
    ids = torch.randint(0, 100, (2, 7), generator = torch.Generator().manual_seed(1))
    return {
        "models": len(state["models"]),
        "stats": stats,
        "kept": kept,
        "equal": equal,
        "unsharded": unsharded,
        "nvfp4": (nvfp4, whole_nvfp4),
        "packed_bytes": (packed_local, packed_full),
        "packed_dtensors": packed_dtensors,
        "full": _train(native, whole, ids),
        "sharded": _train(native, model, ids),
    }


def _worker(rank, world, port, case, tmp, kwargs):
    import torch.distributed as dist

    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    torch.set_num_threads(2)
    dist.init_process_group("gloo", rank = rank, world_size = world)
    try:
        res = globals()[f"_case_{case}"](rank, world, tmp, **kwargs)
    except BaseException as exc:  # a rank must report, not vanish
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-4000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


def _spawn(
    case,
    world = 2,
    **kwargs,
):
    ctx = multiprocessing.get_context("spawn")
    port = bnb4._free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, case, tmp, kwargs))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(900)
        return [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            if os.path.exists(os.path.join(tmp, f"result_{r}.pt"))
            else None
            for r in range(world)
        ]


@pytest.fixture(scope = "module")
def checkpoint():
    import _nvfp4_fixtures as fx
    directory = tempfile.mkdtemp(prefix = "ct_sharded_load_")
    try:
        fx.build(directory, "qwen3")
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors = True)


@pytest.mark.parametrize("nvfp4_kernels", ["1", "0"])
def test_fsdp2_sharded_loading_keeps_compressed_tensors_rows_and_trains_like_a_full_load(
    checkpoint, nvfp4_kernels
):
    results = _spawn("ct", 2, ckpt = checkpoint, nvfp4_kernels = nvfp4_kernels)
    routed = nvfp4_kernels == "1"
    for rank, res in enumerate(results):
        assert res is not None and "error" not in res, (rank, res)
        assert res["models"] == 1
        assert res["stats"].get("prequantized") is True, res["stats"]
        # Codes + row scales of 14 quantized Linears, the 16-bit rows of the rest (embedding).
        assert res["kept"] >= 20, res["kept"]
        assert all(ok for _, _, ok in res["equal"]), [e for e in res["equal"] if not e[2]]
        assert "shard it first" in (res["unsharded"] or ""), res["unsharded"]
        assert res["nvfp4"] == ((3, 3) if routed else (0, 0)), res["nvfp4"]
        local, full = res["packed_bytes"]
        if routed:
            # The NVFP4 codes are FSDP2 shards: half the bytes per rank, never gathered whole.
            assert res["packed_dtensors"] == 3, res["packed_dtensors"]
            assert local * 2 == full, (local, full)
        else:
            assert res["packed_dtensors"] == 0 and local == 0, res["packed_bytes"]
        assert res["sharded"] == res["full"], (rank, res["sharded"], res["full"])


def _ct_linear(
    out_f,
    in_f,
    params,
    block = None,
):
    import types

    module = torch.nn.Linear(in_f, out_f, bias = False, device = "meta")
    del module._parameters["weight"]
    for name, (shape, dtype) in params.items():
        module.register_parameter(
            name, torch.nn.Parameter(torch.empty(shape, dtype = dtype), requires_grad = False)
        )
    module.quantization_scheme = types.SimpleNamespace(
        weights = types.SimpleNamespace(block_structure = block)
    )
    return module


def test_ct_rows_plan_cuts_rows_and_keeps_scalars_and_unaligned_blocks_whole():
    from test_fsdp2_native_units import _load_native
    import importlib

    _load_native()
    loading = importlib.import_module("unsloth.models.fsdp2_load")
    f8, u8 = torch.float8_e4m3fn, torch.uint8
    nvfp4 = _ct_linear(
        64,
        64,
        {
            "weight_packed": ((64, 32), u8),
            "weight_scale": ((64, 4), f8),
            "weight_global_scale": ((1,), torch.float32),
            "input_global_scale": ((1,), torch.float32),
        },
    )
    assert loading._ct_rows_plan(nvfp4, 2, 1) == {
        "weight_packed": (32, 64),
        "weight_scale": (32, 64),
    }
    channel = _ct_linear(
        48, 64, {"weight": ((48, 64), f8), "weight_scale": ((48, 1), torch.bfloat16)}
    )
    assert loading._ct_rows_plan(channel, 3, 2) == {"weight": (32, 48), "weight_scale": (32, 48)}
    # A per-tensor scale is reshaped per row by the FP8 route after the load: the module stays whole.
    tensor = _ct_linear(64, 64, {"weight": ((64, 64), f8), "weight_scale": ((1,), torch.float32)})
    assert loading._ct_rows_plan(tensor, 2, 0) == {}
    # Block FP8 (128 x 128): only when every rank's rows start and end on a block edge.
    aligned = _ct_linear(
        512, 256, {"weight": ((512, 256), f8), "weight_scale": ((4, 2), torch.float32)}, [128, 128]
    )
    assert loading._ct_rows_plan(aligned, 2, 1) == {"weight": (256, 512), "weight_scale": (2, 4)}
    unaligned = _ct_linear(
        640, 256, {"weight": ((640, 256), f8), "weight_scale": ((5, 2), torch.float32)}, [128, 128]
    )
    assert loading._ct_rows_plan(unaligned, 2, 0) == {}
    assert loading._ct_rows_plan(torch.nn.Linear(4, 4), 2, 0) is None
