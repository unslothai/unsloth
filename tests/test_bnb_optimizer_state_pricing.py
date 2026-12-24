# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope = "module")
def mods():
    af = _load("_test_bnb_pricing_auto_fit", "unsloth/optimizers/auto_fit.py")
    perf = _load("_test_bnb_pricing_fsdp2_perf", "unsloth/models/fsdp2_perf.py")
    S = _load("_test_bnb_pricing_state_size", "unsloth/optimizers/state_size.py")
    return af, perf, S


class _Model(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.embed = torch.nn.Embedding(64, 128, dtype = dtype)
        self.up = torch.nn.Linear(128, 64, bias = True, dtype = dtype)
        self.odd = torch.nn.Linear(16, 300, bias = False, dtype = dtype)
        self.big = torch.nn.Linear(512, 256, bias = False, dtype = dtype)
        self.norm = torch.nn.LayerNorm(16, dtype = dtype)


_OPTIMS = {
    "adamw_8bit": ("AdamW8bit", {}),
    "adamw_bnb_8bit": ("AdamW8bit", {}),
    "paged_adamw_8bit": ("PagedAdamW8bit", {}),
    "paged_adamw_32bit": ("PagedAdamW32bit", {}),
    "lion_8bit": ("Lion8bit", {}),
    "paged_lion_8bit": ("PagedLion8bit", {}),
    "lion_32bit": ("Lion32bit", {}),
    "paged_lion_32bit": ("PagedLion32bit", {}),
    "ademamix_8bit": ("AdEMAMix8bit", {}),
    "paged_ademamix_8bit": ("PagedAdEMAMix8bit", {}),
    "ademamix": ("AdEMAMix", {"optim_bits": 32}),
    "rmsprop_bnb_8bit": ("RMSprop8bit", {}),
    "rmsprop_bnb_32bit": ("RMSprop32bit", {}),
}


def _real_state(name, model):
    bnb = pytest.importorskip("bitsandbytes")
    cls_name, kwargs = _OPTIMS[name]
    cls = getattr(bnb.optim, cls_name, None)
    if cls is None:
        pytest.skip(reason = f"this bitsandbytes build has no {cls_name}")
    manager = bnb.optim.GlobalOptimManager.get_instance()
    manager.initialize()  # overrides are keyed by id(p): drop the previous model's
    if "8bit" in name:
        manager.register_module_override(model.embed, "weight", {"optim_bits": 32})
    try:
        opt = cls(model.parameters(), lr = 1e-4, **kwargs)
        for p in model.parameters():
            p.grad = torch.full_like(p, 1e-3)
        opt.step()
    except (RuntimeError, NotImplementedError) as error:
        pytest.skip(reason = f"{cls_name} cannot step on CPU in this bitsandbytes build ({error})")
    finally:
        manager.initialize()
    shared = {
        v.data_ptr()
        for st in opt.state.values()
        for k, v in st.items()
        if k.startswith("qmap") and torch.is_tensor(v)
    }
    # Code maps are shared, not per-weight state: at most two distinct tensors.
    assert len(shared) <= 2, shared
    return {
        id(p): sum(
            v.numel() * v.element_size()
            for k, v in st.items()
            if torch.is_tensor(v) and v.ndim > 0 and not k.startswith("qmap")
        )
        for p, st in opt.state.items()
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("name", list(_OPTIMS))
def test_planned_state_equals_the_real_bitsandbytes_state(mods, name, dtype):
    af, perf, S = mods
    torch.manual_seed(0)
    model = _Model(dtype)
    params = list(model.parameters())
    real = _real_state(name, model)
    # CPU bitsandbytes never pages: compare the full layout (paged_on_host is False).
    fn = S.state_bytes_fn(name, model)
    for n, p in model.named_parameters():
        assert fn(p) == real[id(p)], (name, n, fn(p), real[id(p)])
    per_element = perf.optimizer_state_bytes(model, name)
    assert sum(per_element(p) * p.numel() for p in params) == sum(real.values())
    planned = af._state_bytes(name, None, params, model)
    if "paged" in name:
        # auto_fit charges only the GPU part: the 131072-element weight's states are paged, its absmax is not.
        big = model.big.weight
        states = {"lion": 1, "ademamix": 3}.get(name.split("_")[1], 2)
        paged = states * big.numel() * (1 if "8bit" in name else 4)
        assert planned == sum(real.values()) - paged, (name, planned, sum(real.values()))
    else:
        assert planned == sum(real.values()), (name, planned, sum(real.values()))


def test_state_counts_per_family(mods):
    _, _, S = mods
    w = torch.nn.Parameter(torch.zeros(1024, 1024, dtype = torch.bfloat16))
    n, scales = w.numel(), (1024 * 1024 // 256) * 4
    assert S.state_bytes_fn("lion_8bit")(w) == n + scales
    assert S.state_bytes_fn("adamw_8bit")(w) == 2 * (n + scales)
    assert S.state_bytes_fn("ademamix_8bit")(w) == 3 * (n + scales)
    assert S.state_bytes_fn("ademamix")(w) == 12 * n
    assert S.state_bytes_fn("paged_ademamix_32bit")(w) == 12 * n
    assert S.state_bytes_fn("lion_32bit")(w) == 4 * n
    assert S.state_bytes_fn("paged_lion_8bit", paged_on_host = True)(w) == scales
    assert S.state_bytes_fn("paged_adamw_32bit", paged_on_host = True)(w) == 0
    for other in (
        "adamw_torch",
        "adamw_torch_fused",
        "galore_adamw_8bit",
        "adamw_torch_8bit",
        "rmsprop",
    ):
        assert S.bnb_layout(other) is None, other


def test_fsdp2_shard_keeps_the_full_weights_precision(mods):
    """A 6144-element weight on two ranks: 3072-element shards stay 8-bit, as fsdp2_bnb_optim decides on the full size."""
    _, _, S = mods
    w = torch.nn.Parameter(torch.zeros(6144, 1))
    per_rank = 2 * (3072 + 12 * 4)
    assert S.state_bytes_fn("adamw_8bit", world = 2)(w) == 2 * per_rank
    assert (
        S.state_bytes_fn("adamw_8bit", world = 2)(torch.nn.Parameter(torch.zeros(2048, 1)))
        == 2 * 8 * 1024
    )


class _PlanArgs:
    def __init__(self, optim):
        self.gradient_accumulation_steps = 1
        self.world_size = 1
        self.n_gpu = 1
        self.fp16 = True
        self.optim = optim
        self.optim_args = None
        self.max_grad_norm = 1.0
        self.per_device_train_batch_size = 1
        self.max_length = 512


class _PlanTrainer:
    def __init__(
        self,
        optim = "adamw_8bit",
        custom = None,
    ):
        self.args = _PlanArgs(optim)
        self.optimizer_cls_and_kwargs = custom


def _plan_model():
    # float16 weights under 100000 elements: no stochastic rounding, nothing paged to the host.
    return torch.nn.Sequential(
        *[torch.nn.Linear(256, 256, bias = False, dtype = torch.float16) for _ in range(4)]
    )


def _plan(af, monkeypatch, **kw):
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP", "0")
    return af.plan_auto_fit(_PlanTrainer(**kw), _plan_model(), usable_bytes = 0)


@pytest.mark.parametrize(
    "name, twin",
    [("lion_32bit", "rmsprop_bnb_32bit"), ("ademamix", "paged_ademamix_32bit")],
)
def test_bitsandbytes_steps_weight_by_weight_without_a_foreach_temporary(
    mods, monkeypatch, name, twin
):
    """bitsandbytes updates one weight at a time: lion_32bit / ademamix hold no moment-sized foreach temporary,
    so they plan exactly like a same-state twin whose label already said bitsandbytes."""
    af, _, _ = mods
    plan, ref = _plan(af, monkeypatch, optim = name), _plan(af, monkeypatch, optim = twin)
    assert plan["states"] == ref["states"] > 0
    assert plan["standard"] == ref["standard"], (plan["standard"], ref["standard"])
    assert plan["in_backward"] == ref["in_backward"]


def _bnb_cls(name):
    return type(name, (), {"__module__": "bitsandbytes.optim.optimizer"})


@pytest.mark.parametrize(
    "cls_name, kwargs, same_as",
    [
        ("AdEMAMix", {"optim_bits": 8}, "ademamix_8bit"),
        ("Lion", {"optim_bits": 8, "is_paged": True}, "paged_lion_8bit"),
        ("AdamW", {"optim_bits": 8}, "adamw_8bit"),
        ("AdamW", {"optim_bits": 32}, "adamw_bnb_32bit"),
        ("AdamW8bit", {"is_paged": True}, "paged_adamw_8bit"),
        ("RMSprop", {"optim_bits": 8}, "rmsprop_bnb_8bit"),
    ],
)
def test_custom_bitsandbytes_kwargs_set_precision_and_paging(
    mods, monkeypatch, cls_name, kwargs, same_as
):
    """optimizer_cls_and_kwargs with a base bitsandbytes class (how the Trainer builds them): optim_bits and is_paged
    decide the layout, as they do for the optimizer."""
    af, _, S = mods
    custom = _plan(af, monkeypatch, custom = (_bnb_cls(cls_name), kwargs))
    named = _plan(af, monkeypatch, optim = same_as)
    assert custom["states"] == named["states"], (custom["states"], named["states"])
    assert custom["standard"] == named["standard"]
    w = torch.nn.Parameter(torch.zeros(1024, 1024))
    big = S.state_bytes_fn(cls_name.lower() + " bnb", options = kwargs, paged_on_host = True)(w)
    assert big == S.state_bytes_fn(same_as, paged_on_host = True)(w)
