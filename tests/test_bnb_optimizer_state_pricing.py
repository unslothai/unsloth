# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The memory planners (optimizers/auto_fit.py, models/fsdp2_perf.py) price bitsandbytes optimizer state per family:
Lion keeps one state, Adam / AdamW two and AdEMAMix three, 8-bit or float32, with embeddings and weights under
min_8bit_size in float32. Each estimate must equal the per-weight state a real bitsandbytes step allocates on CPU
(the code maps are one shared tensor per optimizer, not charged per weight)."""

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
        self.embed = torch.nn.Embedding(
            64, 128, dtype = dtype
        )  # 8192: kept in 32 bits by the Trainer
        self.up = torch.nn.Linear(128, 64, bias = True, dtype = dtype)  # 8192 + a 64-element bias
        self.odd = torch.nn.Linear(16, 300, bias = False, dtype = dtype)  # 4800: a partial absmax block
        self.big = torch.nn.Linear(512, 256, bias = False, dtype = dtype)  # 131072: paged when paged
        self.norm = torch.nn.LayerNorm(16, dtype = dtype)


# Trainer optim name -> (bitsandbytes class, kwargs), as transformers' get_optimizer_cls_and_kwargs builds them.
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
    if "8bit" in name:  # the Trainer's 32-bit override for nn.Embedding under 8-bit bitsandbytes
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
    # One code map per state, shared by every weight on the device.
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
    # CPU bitsandbytes never pages: compare the device-resident layout.
    fn = S.state_bytes_fn(name, model)
    for n, p in model.named_parameters():
        assert fn(p) == real[id(p)], (name, n, fn(p), real[id(p)])
    per_element = perf.optimizer_state_bytes(model, name)
    assert sum(per_element(p) * p.numel() for p in params) == sum(real.values())
    planned = af._state_bytes(name, None, params, model)
    if "paged" in name:
        # auto_fit charges only what stays on the GPU: the 131072-element weight's states are paged, its absmax
        # is not.
        big = model.big.weight
        states = {"lion": 1, "ademamix": 3}.get(name.split("_")[1], 2)
        paged = states * big.numel() * (1 if "8bit" in name else 4)
        assert planned == sum(real.values()) - paged, (name, planned, sum(real.values()))
    else:
        assert planned == sum(real.values()), (name, planned, sum(real.values()))


def test_state_counts_per_family(mods):
    """One 8-bit Lion state is half an 8-bit AdamW's and a third of AdEMAMix's; 32-bit AdEMAMix keeps 12 B."""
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
