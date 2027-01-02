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

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_env_gloo import _spawn  # noqa: E402
from test_tp_native_gloo import _import_checkout_unsloth, _raised, _Rows, _trainer_args  # noqa: E402


def _case_dp_average(rank, world, tmp):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    from unsloth.models import tp_native

    dist.init_process_group("gloo")
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("dp",))
    one, both, none, frozen = (torch.nn.Parameter(torch.zeros(3)) for _ in range(4))
    frozen.requires_grad_(False)
    one.grad = torch.full((3,), 4.0) if rank == 0 else None
    both.grad = torch.full((3,), float(rank + 1))
    tp_native._dp_average([one, both, none, frozen], mesh["dp"])
    return {
        "one": one.grad.tolist(),
        "both": both.grad.tolist(),
        "none": none.grad,
        "frozen": frozen.grad,
    }


def _case_dp_average_dtypes(rank, world, tmp):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    from unsloth.models import tp_native

    dist.init_process_group("gloo")
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("dp",))
    torch.manual_seed(rank)
    out, params = {}, {}
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        big = torch.nn.Parameter(torch.zeros(4, dtype = dtype))
        big.grad = torch.tensor([40000.0, 40000.0 if rank else 30000.0, 1e-3, -6e4], dtype = dtype)
        noise = torch.nn.Parameter(torch.zeros(64, dtype = dtype))
        noise.grad = (torch.randn(64) * 10.0 ** torch.randint(-6, 4, (64,))).to(dtype)
        params[dtype] = (big, noise)
        reference = []
        for p in (big, noise):
            g = p.grad.clone()
            dist.all_reduce(g)
            reference.append(g.div_(world))
        out[str(dtype)] = {"reference": reference}
    tp_native._dp_average([p for pair in params.values() for p in pair], mesh["dp"])
    for dtype, pair in params.items():
        out[str(dtype)]["got"] = [p.grad.clone() for p in pair]
        out[str(dtype)]["dtype"] = [p.grad.dtype for p in pair]
    return out


def _case_dp_average_buckets(rank, world, tmp):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    from unsloth.models import ep_native, tp_native

    dist.init_process_group("gloo")
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("dp",))
    torch.manual_seed(rank)
    params, reference = [], []
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for shape in ((3,), (5, 4), (40,), (7,), (2, 3)):
            p = torch.nn.Parameter(torch.zeros(shape, dtype = dtype))
            g = (torch.randn(shape[::-1]) * 2e4).to(dtype)
            p.grad = g.t() if g.dim() == 2 else g  # 2-D: a non-contiguous gradient
            params.append(p)
            want = p.grad.float() if dtype == torch.float16 else p.grad.clone()
            dist.all_reduce(want)
            reference.append(want.div_(world).to(dtype))
    calls = []
    all_reduce = dist.all_reduce

    def counting(tensor, *args, **kwargs):
        calls.append(tensor.numel())
        return all_reduce(tensor, *args, **kwargs)

    copies = []
    foreach_copy = torch._foreach_copy_

    def counting_copy(dst, src, *args, **kwargs):
        copies.append(len(dst))
        return foreach_copy(dst, src, *args, **kwargs)

    grads = [p.grad for p in params]
    ep_native._REPLICA_BUCKET_BYTES, dist.all_reduce = 64, counting
    torch._foreach_copy_ = counting_copy
    try:
        tp_native._dp_average(params, mesh["dp"])
    finally:
        dist.all_reduce, torch._foreach_copy_ = all_reduce, foreach_copy
    return {
        "foreach_copies": copies,
        "grads_kept": all(p.grad is g for p, g in zip(params, grads)),
        "equal": [torch.equal(p.grad, want) for p, want in zip(params, reference)],
        "dtypes": [p.grad.dtype == want.dtype for p, want in zip(params, reference)],
        "reduces": len(calls) - 1,  # the first one is the has-gradient vote
    }


def _case_accelerate_fsdp(rank, world, tmp, ckpt):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from unsloth.models import tp_env
    from unsloth.models._utils import patch_gradient_accumulation_fix

    patch_gradient_accumulation_fix(transformers.Trainer)
    model = tp_env.tensor_parallel_env_load(
        lambda name, load_in_4bit = True: AutoModelForCausalLM.from_pretrained(
            name, torch_dtype = torch.float32
        )
    )(ckpt, load_in_4bit = False)
    model = get_peft_model(model, LoraConfig(r = 4, target_modules = "all-linear"))
    data = _Rows([torch.arange(9)] * 8)
    return {
        "refused": _raised(
            lambda: transformers.Trainer(
                model = model, args = _trainer_args(tmp, 2), train_dataset = data
            )
        )
    }


def _case_model_init(
    rank,
    world,
    tmp,
    ckpt,
    hooked,
    with_model = False,
    import_only = False,
):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from unsloth.models import tp_env, tp_native
    from unsloth.models._utils import patch_gradient_accumulation_fix

    if not import_only:
        patch_gradient_accumulation_fix(transformers.Trainer)

    def load(name, load_in_4bit = True):
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype = torch.float32)
        if (
            hooked and import_only
        ):  # FastLanguageModel.from_pretrained installs the wrapper after loading
            patch_gradient_accumulation_fix(transformers.Trainer)
        return model

    def peft(model):
        return get_peft_model(model, LoraConfig(r = 4, target_modules = "all-linear"))

    if hooked:
        load = tp_env.tensor_parallel_env_load(load)
        peft = tp_env.tensor_parallel_env_peft(peft)
    built = []

    def model_init():
        model = peft(load(ckpt, load_in_4bit = False))
        built.append(tp_native.is_tensor_parallel(model))
        return model

    data = _Rows([torch.arange(9)] * 8)
    trainer = []
    if import_only:

        def run():
            trainer.append(
                transformers.Trainer(
                    model_init = model_init, args = _trainer_args(tmp, 2), train_dataset = data
                )
            )
            trainer[0].train()

        refused = _raised(run)
    elif (
        with_model
    ):  # transformers 4.x accepts both (FutureWarning) and train() rebuilds from model_init
        model = peft(load(ckpt, load_in_4bit = False))

        def run():
            trainer.append(
                transformers.Trainer(
                    model = model,
                    model_init = model_init,
                    args = _trainer_args(tmp, 2),
                    train_dataset = data,
                )
            )
            trainer[0].train()

        refused = _raised(run)
    else:
        refused = _raised(
            lambda: trainer.append(
                transformers.Trainer(
                    model_init = model_init, args = _trainer_args(tmp, 2), train_dataset = data
                )
            )
        )
    return {
        "refused": refused,
        "built": built,
        "is_tp": bool(trainer) and tp_native.is_tensor_parallel(trainer[0].model),
    }


def _case_prebuilt_optimizer(
    rank,
    world,
    tmp,
    ckpt,
    kwargs_params = False,
):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from unsloth.models import tp_native
    from unsloth.models._utils import patch_gradient_accumulation_fix

    patch_gradient_accumulation_fix(transformers.Trainer)
    model = AutoModelForCausalLM.from_pretrained(ckpt, torch_dtype = torch.float32)
    torch.manual_seed(1)
    model = get_peft_model(
        model, LoraConfig(r = 4, target_modules = "all-linear", init_lora_weights = False)
    )
    params = [p for p in model.parameters() if p.requires_grad]
    extra = {}
    if kwargs_params is None:
        pass
    elif kwargs_params:
        extra["optimizer_cls_and_kwargs"] = (torch.optim.AdamW, {"params": params, "lr": 1e-2})
    else:
        extra["optimizers"] = (torch.optim.AdamW(params, lr = 1e-2), None)
    trainer = []

    def run():
        trainer.append(
            transformers.Trainer(
                model = model,
                args = _trainer_args(tmp, 2, max_steps = 2),
                train_dataset = _Rows([torch.arange(9)] * 8),
                **extra,
            )
        )
        before = {
            n: (p.full_tensor() if hasattr(p, "full_tensor") else p).detach().clone()
            for n, p in trainer[0].model.named_parameters()
            if p.requires_grad
        }
        trainer[0].train()
        after = {
            n: (p.full_tensor() if hasattr(p, "full_tensor") else p).detach().clone()
            for n, p in trainer[0].model.named_parameters()
            if p.requires_grad
        }
        trainer.append(max((after[n] - before[n]).abs().max().item() for n in before))

    refused = _raised(run)
    return {
        "refused": refused,
        "max_update": trainer[1] if len(trainer) > 1 else None,
        "is_tp": bool(trainer) and tp_native.is_tensor_parallel(trainer[0].model),
    }


def test_dp_average_matches_ddp_for_gradients_on_some_replicas():
    for res in _spawn(_case_dp_average, 2):
        assert res["one"] == [2.0] * 3 and res["both"] == [1.5] * 3, res
        assert res["none"] is None and res["frozen"] is None, res


def test_dp_average_caps_buckets_and_matches_per_tensor_mean():
    for res in _spawn(_case_dp_average_buckets, 2):
        assert all(res["equal"]) and all(res["dtypes"]), res
        # An uncapped flatten makes one buffer per dtype (3 all-reduces); a 64-byte cap must split them.
        assert res["reduces"] > 3, res
        assert res["foreach_copies"] and min(res["foreach_copies"]) > 1 and res["grads_kept"], res


def test_dp_average_keeps_fp16_finite_and_bf16_fp32_unchanged():
    results = _spawn(_case_dp_average_dtypes, 2)
    for res in results:
        fp16 = res[str(torch.float16)]
        big, noise = fp16["got"]
        assert fp16["dtype"] == [torch.float16] * 2
        assert torch.isfinite(big).all() and torch.isfinite(noise).all(), big
        assert big.tolist() == [40000.0, 35008.0, 0.0010004043579101562, -6e4], big.tolist()
        assert not torch.isfinite(fp16["reference"][0]).all()
        for dtype in (torch.bfloat16, torch.float32):
            entry = res[str(dtype)]
            assert entry["dtype"] == [dtype] * 2
            for got, want in zip(entry["got"], entry["reference"]):
                assert torch.equal(got, want), (dtype, got, want)
    for a, b in zip(results[0][str(torch.float16)]["got"], results[1][str(torch.float16)]["got"]):
        assert torch.equal(a, b)


def test_env_tp_x_accelerate_fsdp_is_refused():
    env = {"UNSLOTH_TP_SIZE": "2", "UNSLOTH_FSDP2": "1", "ACCELERATE_USE_FSDP": "true"}
    for res in _spawn(_case_accelerate_fsdp, 4, env):
        assert "needs Unsloth's native FSDP2" in (res["refused"] or ""), res


@pytest.mark.parametrize("hooked", [False, True], ids = ["plain", "unsloth_loaders"])
def test_env_tp_model_init_is_refused(hooked):
    for res in _spawn(_case_model_init, 2, {"UNSLOTH_TP_SIZE": "2"}, hooked = hooked):
        assert "UNSLOTH_TP_SIZE=2" in (res["refused"] or ""), res
        assert "model_init" in res["refused"] and res["built"] == [], res


def test_env_tp_model_and_model_init_is_refused():
    for res in _spawn(_case_model_init, 2, {"UNSLOTH_TP_SIZE": "2"}, hooked = False, with_model = True):
        assert res["refused"] is not None and res["built"] == [], res
        assert "model_init" in res["refused"], res


def _pipelining_step_outputs():
    try:
        import inspect

        from torch.distributed.pipelining import ScheduleGPipe
    except Exception:
        return False
    return "return_outputs" in inspect.signature(ScheduleGPipe.step).parameters


@pytest.mark.skipif(not _pipelining_step_outputs(), reason = "UNSLOTH_PP_SIZE needs torch >= 2.10")
@pytest.mark.parametrize("import_only", [False, True], ids = ["patched", "plain_import"])
@pytest.mark.parametrize("hooked", [False, True], ids = ["plain", "unsloth_loaders"])
def test_env_pp_model_init_is_refused(hooked, import_only):
    for res in _spawn(
        _case_model_init, 2, {"UNSLOTH_PP_SIZE": "2"}, hooked = hooked, import_only = import_only
    ):
        assert "UNSLOTH_PP_SIZE=2 (pipeline parallel)" in (res["refused"] or ""), res
        assert "unset UNSLOTH_PP_SIZE." in res["refused"], res
        assert "model_init" in res["refused"] and res["built"] == [], res


@pytest.mark.parametrize("hooked", [False, True], ids = ["plain", "unsloth_loaders"])
def test_env_tp_model_init_is_refused_after_plain_import(hooked):
    env = {"UNSLOTH_TP_SIZE": "2"}
    for res in _spawn(_case_model_init, 2, env, hooked = hooked, import_only = True):
        assert "UNSLOTH_TP_SIZE=2" in (res["refused"] or ""), res
        assert "model_init" in res["refused"] and res["built"] == [], res


@pytest.mark.parametrize(
    "kwargs_params", [False, True], ids = ["optimizers", "optimizer_cls_and_kwargs"]
)
def test_env_tp_prebuilt_optimizer_on_an_unsharded_model_is_refused(kwargs_params):
    for res in _spawn(
        _case_prebuilt_optimizer, 2, {"UNSLOTH_TP_SIZE": "2"}, kwargs_params = kwargs_params
    ):
        assert "UNSLOTH_TP_SIZE=2" in (res["refused"] or ""), res
        assert "optimizers = (optimizer" in res["refused"], res


def test_env_tp_trainer_built_optimizer_on_an_unsharded_model_trains():
    for res in _spawn(_case_prebuilt_optimizer, 2, {"UNSLOTH_TP_SIZE": "2"}, kwargs_params = None):
        assert res["refused"] is None and res["is_tp"], res
        assert res["max_update"] > 0, res
