# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""float8_training = 'int8' for full finetuning: request resolution, registry entry and in-place conversion
(CPU), plus the GEMMs against a bfloat16 reference and under torch.compile on a CUDA GPU."""

import pytest
import torch

from real_accelerator import has_real_cuda
from unsloth import precision as P
from unsloth.models import float8_training as f8t


def test_int8_resolves_to_its_recipe():
    for name in ("int8", "INT8", " int8_rotated_full "):
        assert f8t.resolve_float8_training(name) == "int8_rotated_full"
    # The fp8 names and gates are untouched.
    assert f8t.FLOAT8_TRAINING_RECIPES == ("tensorwise",)
    assert f8t.resolve_float8_training(True) == "tensorwise"


def test_registry_entry():
    r = P.get_recipe("int8_rotated_full")
    assert r.kind == "float8_training" and r.modes == ("full",) and r.compile == "opaque"
    assert r.wgrad.low_precision is False  # the weight gradient stays 16-bit
    assert r.gate("rocm").status == "refused" and r.gate("rocm").reason
    for gpu in ("sm80", "sm120"):
        assert r.gate(gpu).status == "explicit" and r.gate(gpu).evidence
    # Opt-in only: no GPU runs it by default or under float8_training = True.
    assert all(g.status != "named" for g in r.gates.values())


def test_lora_refuses_the_full_finetuning_name():
    with pytest.raises(ValueError, match = "full finetuning recipe"):
        f8t.resolve_fp8_lora("int8")


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [
                torch.nn.ModuleDict(
                    {
                        "q_proj": torch.nn.Linear(256, 256, bias = False),
                        "k_proj": torch.nn.Linear(256, 128, bias = True),
                        "gate": torch.nn.Linear(
                            256, 128, bias = False
                        ),  # router name: never converted
                        "narrow": torch.nn.Linear(256, 64, bias = False),  # under one 128-row tile
                        "odd_in": torch.nn.Linear(200, 256, bias = False),  # no 128 rotation block
                    }
                )
                for _ in range(2)
            ]
        )
        self.lm_head = torch.nn.Linear(256, 512, bias = False)

    def get_output_embeddings(self):
        return self.lm_head


def test_conversion_swaps_only_eligible_linears(monkeypatch):
    from unsloth.kernels.int8_training import Int8TrainingLinear

    monkeypatch.setattr(f8t, "_int8_training_refusal", lambda device: None)
    model = _Tiny().to(torch.bfloat16)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    converted = f8t.convert_model_to_float8_training(model, "int8")
    assert sorted(converted) == sorted(
        f"layers.{i}.{n}" for i in range(2) for n in ("q_proj", "k_proj")
    )
    assert model._unsloth_float8_linears == converted
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            assert (type(module) is Int8TrainingLinear) == (name in converted), name
    # Same parameters, same state dict: saving and the optimizer see plain Linears.
    after = model.state_dict()
    assert after.keys() == before.keys()
    assert all(torch.equal(after[k], before[k]) for k in before)
    # Off the GPU (and below 2048 rows) the layer is exactly nn.Linear.
    x = torch.randn(3, 5, 256, dtype = torch.bfloat16)
    layer = model.layers[0]["k_proj"]
    torch.testing.assert_close(
        layer(x), torch.nn.functional.linear(x, layer.weight, layer.bias), rtol = 0, atol = 0
    )


def test_conversion_refuses_where_it_cannot_run():
    model = _Tiny().to(torch.bfloat16)  # on the CPU
    with pytest.raises(RuntimeError, match = "float8_training = 'int8' cannot run here"):
        f8t.convert_model_to_float8_training(model, "int8")
    assert not any(
        type(m).__name__ == "Int8TrainingLinear" for m in model.modules()
    ), "nothing is converted when refused"


_GPU = (
    has_real_cuda() and torch.version.hip is None and torch.cuda.get_device_capability() >= (8, 0)
)


@pytest.mark.gpu
@pytest.mark.skipif(not _GPU, reason = "needs an NVIDIA GPU with int8 tensor cores")
@pytest.mark.parametrize("compiled", [False, True])
def test_gemms_match_bf16_and_engage(compiled):
    from unsloth.kernels import int8_training as IT

    torch.manual_seed(0)
    M, K, N = 4096, 1024, 768
    ref = torch.nn.Linear(K, N, bias = True, device = "cuda", dtype = torch.bfloat16)
    layer = torch.nn.Linear(K, N, bias = True, device = "cuda", dtype = torch.bfloat16)
    layer.load_state_dict(ref.state_dict())
    layer.__class__ = IT.Int8TrainingLinear
    fn = torch.compile(layer, fullgraph = True) if compiled else layer
    x = torch.randn(2, M // 2, K, device = "cuda", dtype = torch.bfloat16)
    dy = torch.randn(2, M // 2, N, device = "cuda", dtype = torch.bfloat16)
    x1 = x.clone().requires_grad_()
    x2 = x.clone().requires_grad_()
    IT.reset_int8_training_stats()
    y = fn(x1)
    y.backward(dy)
    y_ref = ref(x2)
    y_ref.backward(dy)
    assert IT.INT8_TRAINING_STATS == {"fwd": 1, "dgrad": 1}

    def rel(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm()).item()

    assert rel(y, y_ref) < 2e-2
    assert rel(x1.grad, x2.grad) < 2e-2
    # The weight gradient is the same 16-bit GEMM on the same activations.
    torch.testing.assert_close(layer.weight.grad, ref.weight.grad, rtol = 1e-2, atol = 1e-3)
    torch.testing.assert_close(layer.bias.grad, ref.bias.grad, rtol = 1e-2, atol = 1e-3)


def test_first_call_can_be_compiled(monkeypatch):
    # The block compile usually makes the first call: the custom ops must already be registered by then.
    from unsloth.kernels import int8_training as IT

    monkeypatch.setattr(
        IT,
        "_fwd_impl",
        lambda x, w: (x @ w.t(), torch.zeros_like(w, dtype = torch.int8), torch.ones(w.shape[0])),
    )
    monkeypatch.setattr(IT, "_dgrad_impl", lambda dy, wq, ws: dy @ wq.to(dy.dtype))
    torch._dynamo.reset()
    x = torch.randn(64, 128, requires_grad = True)
    w = torch.randn(128, 128, requires_grad = True)
    y = torch.compile(lambda x, w: IT._linear_op(x, w)[0], fullgraph = True)(x, w)
    y.sum().backward()
    torch.testing.assert_close(y, x @ w.t())
    torch.testing.assert_close(w.grad, torch.ones(64, 128).t().mm(x))
