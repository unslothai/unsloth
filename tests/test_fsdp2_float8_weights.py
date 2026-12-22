# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")
fsdp = pytest.importorskip("torch.distributed.fsdp")
MixedPrecisionPolicy = getattr(fsdp, "MixedPrecisionPolicy", None)
if MixedPrecisionPolicy is None or not hasattr(torch, "float8_e4m3fn"):
    pytest.skip(
        reason = "needs torch with FSDP2 MixedPrecisionPolicy and float8 dtypes",
        allow_module_level = True,
    )

from unsloth.models import fsdp2  # noqa: E402

F8 = torch.float8_e4m3fn


class _FP8Linear(torch.nn.Module):
    """Mirrors unsloth/kernels/fp8.py patched_forward."""

    def __init__(self):
        super().__init__()
        w = torch.randn(8, 8) * 0.01
        scale = w.abs().max() / 448
        self.weight = torch.nn.Parameter((w / scale).to(F8), requires_grad = False)
        self.weight_scale_inv = torch.nn.Parameter(scale.reshape(1, 1), requires_grad = False)

    def forward(self, x):
        if self.weight.dtype != F8:
            return torch.nn.functional.linear(x, self.weight.to(x.dtype))
        return x @ (self.weight.float() * self.weight_scale_inv).to(x.dtype).t()


def _fp8_lora():
    torch.manual_seed(0)
    model = torch.nn.Sequential(_FP8Linear(), torch.nn.Linear(8, 8, bias = False))
    torch.nn.init.zeros_(model[1].weight)
    return model


def _accelerator(policy, mixed_precision = "bf16"):
    plugin = types.SimpleNamespace(
        fsdp_version = 2, mixed_precision_policy = policy, cpu_ram_efficient_loading = False
    )
    return types.SimpleNamespace(
        state = types.SimpleNamespace(fsdp_plugin = plugin), mixed_precision = mixed_precision
    )


def _policy():
    return MixedPrecisionPolicy(param_dtype = torch.bfloat16, reduce_dtype = torch.float32)


def test_frozen_upcast_refuses_float8_instead_of_dropping_the_scale():
    model = _fp8_lora()
    x = torch.randn(2, 8)
    before = model(x)
    with pytest.raises(RuntimeError, match = "float8"):
        fsdp2.unify_frozen_dtypes(_accelerator(_policy()), model, frozen_checked = True)
    assert model[0].weight.dtype == F8
    assert torch.equal(model(x), before)


@pytest.mark.parametrize("frozen_checked", [True, False])
def test_accelerate_prepare_hook_refuses_float8_before_wrapping(monkeypatch, frozen_checked):
    import accelerate.accelerator as accelerator_module

    calls = []

    def original(accelerator, model, *args, **kwargs):
        calls.append(model)
        return model

    monkeypatch.setattr(accelerator_module, "fsdp2_prepare_model", original)
    monkeypatch.setattr(fsdp2, "_fsdp2_checks_frozen_dtypes", lambda: frozen_checked)
    assert fsdp2.install_fsdp2_prepare_hook()
    model = _fp8_lora()
    with pytest.raises(RuntimeError, match = "float8"):
        accelerator_module.fsdp2_prepare_model(_accelerator(_policy()), model)
    assert not calls
    assert model[0].weight.dtype == F8


def test_float8_kept_when_nothing_casts_it():
    fsdp2.refuse_float8_weights(_accelerator(None, "no"), _fp8_lora(), frozen_checked = False)


def test_models_without_float8_are_not_refused():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4).to(torch.bfloat16), torch.nn.Linear(4, 4))
    model[0].requires_grad_(False)
    fsdp2.refuse_float8_weights(_accelerator(_policy()), model, frozen_checked = True)
    assert fsdp2.unify_frozen_dtypes(_accelerator(_policy()), model, frozen_checked = True) is True


def test_accelerate_prepare_hook_refuses_float8_under_the_policy_it_installs(monkeypatch):
    # mixed_precision="no" + bf16/float32 trainables: the bf16 gather policy is installed after the first check;
    # the refusal must leave the model and plugin as they were.
    import accelerate.accelerator as accelerator_module

    calls = []

    def original(accelerator, model, *args, **kwargs):
        calls.append(accelerator.state.fsdp_plugin.mixed_precision_policy)
        return model

    monkeypatch.setattr(accelerator_module, "fsdp2_prepare_model", original)
    monkeypatch.setattr(fsdp2, "_fsdp2_checks_frozen_dtypes", lambda: False)
    assert fsdp2.install_fsdp2_prepare_hook()
    model = torch.nn.Sequential(_FP8Linear(), torch.nn.Linear(8, 8), torch.nn.Linear(8, 8))
    model[1].to(torch.bfloat16)
    accelerator = _accelerator(None, "no")
    with pytest.raises(RuntimeError, match = "float8"):
        accelerator_module.fsdp2_prepare_model(accelerator, model)
    assert not calls
    assert model[0].weight.dtype == F8
    assert model[1].weight.dtype == torch.bfloat16
    assert accelerator.state.fsdp_plugin.mixed_precision_policy is None
