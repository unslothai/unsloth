# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
import torch

from real_accelerator import has_real_cuda
from unsloth import precision as P
from unsloth.models import float8_training as f8t


def test_int8_resolves_to_its_recipe():
    for name in ("int8", "INT8", " int8_rotated_full "):
        assert f8t.resolve_float8_training(name) == "int8_rotated_full"
    assert f8t.FLOAT8_TRAINING_RECIPES == ("tensorwise",)
    assert f8t.resolve_float8_training(True) == "tensorwise"


def test_registry_entry():
    r = P.get_recipe("int8_rotated_full")
    assert r.kind == "float8_training" and r.modes == ("full",) and r.compile == "opaque"
    assert r.wgrad.low_precision is False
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
                        "narrow": torch.nn.Linear(256, 64, bias = False),
                        "odd_in": torch.nn.Linear(200, 256, bias = False),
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
    after = model.state_dict()
    assert after.keys() == before.keys()
    assert all(torch.equal(after[k], before[k]) for k in before)
    # CPU takes the F.linear fallback: exactly nn.Linear.
    x = torch.randn(3, 5, 256, dtype = torch.bfloat16)
    layer = model.layers[0]["k_proj"]
    torch.testing.assert_close(
        layer(x), torch.nn.functional.linear(x, layer.weight, layer.bias), rtol = 0, atol = 0
    )


def test_conversion_refuses_where_it_cannot_run():
    model = _Tiny().to(torch.bfloat16)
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


def test_outlier_rows_keep_a_16bit_gemm(monkeypatch):
    from unsloth.kernels import int8_training as IT

    monkeypatch.setattr(IT._i8, "quantize_rotated_rows", lambda t: (t, t.abs().amax(1)))
    monkeypatch.setattr(
        IT._i8, "_mm", lambda xq, xs, wq, ws, d, dt: torch.zeros(xq.shape[0], wq.shape[0], dtype = dt)
    )
    x = torch.randn(128, 64)
    x[[5, 77]] *= 100  # attention-sink rows
    w = torch.randn(32, 64)
    monkeypatch.setattr(IT, "_HP_ROWS_DIV", 64)  # 128 // 64 = 2 rows
    y = IT._fwd_impl(x, w)[0]
    torch.testing.assert_close(y[[5, 77]], x[[5, 77]] @ w.t())
    assert y.abs().sum() == y[[5, 77]].abs().sum()
    monkeypatch.setattr(IT, "_HP_ROWS_DIV", 0)
    assert IT._fwd_impl(x, w)[0].abs().sum() == 0


def test_conversion_follows_accelerate_hooks(monkeypatch):
    # A device_map dispatch hook keeps the bound forward as _old_forward; it must run the int8 class.
    from accelerate.hooks import ModelHook, add_hook_to_module
    from unsloth.kernels.int8_training import Int8TrainingLinear

    monkeypatch.setattr(f8t, "_int8_training_refusal", lambda device: None)
    model = _Tiny().to(torch.bfloat16)
    hooked = model.layers[0]["q_proj"]
    add_hook_to_module(hooked, ModelHook())
    f8t.convert_model_to_float8_training(model, "int8")
    assert type(hooked) is Int8TrainingLinear
    assert hooked._old_forward.__func__ is Int8TrainingLinear.forward
    assert "_old_forward" not in model.layers[0]["k_proj"].__dict__


def test_float32_master_weights(monkeypatch):
    # float16 full finetuning keeps float32 master weights: the GEMMs run in the activation dtype, the grad stays float32.
    from unsloth.kernels import int8_training as IT

    seen = []
    monkeypatch.setattr(
        IT._i8,
        "quantize_rotated_rows",
        lambda t: (seen.append(t.dtype) or t, t.float().abs().amax(1)),
    )
    monkeypatch.setattr(IT._i8, "_mm", lambda xq, xs, wq, ws, d, dt: xq.mm(wq.t()).to(dt))
    monkeypatch.setattr(IT, "_dgrad_impl", lambda dy, wq, ws: dy.mm(wq.to(dy.dtype)))
    x = torch.randn(64, 128, dtype = torch.bfloat16, requires_grad = True)
    w = torch.randn(256, 128, dtype = torch.float32, requires_grad = True)
    y = IT._linear_op(x, w)[0]
    assert y.dtype == torch.bfloat16 and seen == [torch.bfloat16, torch.bfloat16]
    y.float().sum().backward()
    assert w.grad.dtype == torch.float32 and x.grad.dtype == torch.bfloat16
    torch.testing.assert_close(
        w.grad, torch.ones(64, 256).t().mm(x.detach().float()), rtol = 1e-2, atol = 1e-2
    )
    layer = torch.nn.Linear(128, 256)
    assert IT.eligible_linear(layer) is None


def _no_bfloat16(monkeypatch):
    from unsloth.models import loader
    monkeypatch.setattr(loader, "is_bfloat16_supported", lambda *a, **k: False)
    return loader


def test_float32_load_without_bfloat16_is_refused_before_any_load(monkeypatch):
    # dtype = torch.float32 on a GPU without bfloat16 trains in float32 without autocast: every
    # Int8TrainingLinear would take F.linear while the load still reported int8 layers.
    loader = _no_bfloat16(monkeypatch)
    with pytest.raises(ValueError, match = "float32 without autocast"):
        loader.FastModel.from_pretrained(
            model_name = "unsloth/does-not-exist",
            full_finetuning = True,
            float8_training = "int8",
            dtype = torch.float32,
        )


def test_forced_float32_family_without_bfloat16_is_refused_before_weights_load(
    monkeypatch, tmp_path
):
    import json

    loader = _no_bfloat16(monkeypatch)
    config = {
        "architectures": ["Gemma3ForCausalLM"],
        "model_type": "gemma3_text",
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_hidden_layers": 1,
        "head_dim": 128,
        "vocab_size": 512,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match = "cannot run in float16"):
        loader.FastModel.from_pretrained(
            model_name = str(tmp_path), full_finetuning = True, float8_training = "int8"
        )


_FAMILY_ENV = (
    "UNSLOTH_MODEL_NAME",
    "UNSLOTH_DISABLE_STATIC_GENERATION",
    "UNSLOTH_FORCE_CUSTOM_DTYPE",
    "UNSLOTH_FORCE_FLOAT32",
)


def test_forced_float32_refusal_leaves_no_family_env_behind(monkeypatch, tmp_path):
    # A refused load returns no model, so the next load in the process must not inherit
    # UNSLOTH_FORCE_FLOAT32 = "1" (FastLanguageModel never resets it) or the family's name.
    import json
    import os

    loader = _no_bfloat16(monkeypatch)
    for name in _FAMILY_ENV:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_MODEL_NAME", "previous")
    config = {
        "architectures": ["Gemma3ForCausalLM"],
        "model_type": "gemma3_text",
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_hidden_layers": 1,
        "head_dim": 128,
        "vocab_size": 512,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    before = {name: os.environ.get(name) for name in _FAMILY_ENV}
    with pytest.raises(ValueError, match = "cannot run in float16"):
        loader.FastModel.from_pretrained(
            model_name = str(tmp_path), full_finetuning = True, float8_training = "int8"
        )
    assert {name: os.environ.get(name) for name in _FAMILY_ENV} == before


def test_language_model_4bit_config_compute_dtype_is_not_a_float32_request(monkeypatch):
    # BitsAndBytesConfig(load_in_4bit = True) defaults bnb_4bit_compute_dtype to float32. FastModel
    # called directly reads that as no dtype request; the FastLanguageModel delegation must agree.
    from transformers import BitsAndBytesConfig

    loader = _no_bfloat16(monkeypatch)
    seen = []

    class _Stop(Exception):
        pass

    def _capture(float8_training, **kwargs):
        seen.append(kwargs.get("user_float32", False))
        raise _Stop

    monkeypatch.setattr(loader, "refuse_int8_training_in_float32", _capture)
    for entry in (loader.FastModel, loader.FastLanguageModel):
        with pytest.raises(_Stop):
            entry.from_pretrained(
                model_name = "unsloth/does-not-exist",
                full_finetuning = True,
                float8_training = "int8",
                quantization_config = BitsAndBytesConfig(load_in_4bit = True),
            )
    assert seen == [False, False]


def test_float32_refusal_only_without_bfloat16():
    refuse = f8t.refuse_int8_training_in_float32
    # A float32 load on a bfloat16 GPU trains under bfloat16 autocast, which runs the int8 GEMMs.
    refuse("int8_rotated_full", supports_bfloat16 = True, user_float32 = True, forced_float32 = True)
    # Without bfloat16, a float16 load keeps float32 masters under float16 autocast: allowed.
    refuse("int8_rotated_full", supports_bfloat16 = False)
    # Other recipes are untouched.
    refuse("tensorwise", supports_bfloat16 = False, user_float32 = True, forced_float32 = True)
    with pytest.raises(ValueError):
        refuse("int8_rotated_full", supports_bfloat16 = False, user_float32 = True)
