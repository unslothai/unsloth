# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest
import torch

pytest.importorskip("compressed_tensors")
pytest.importorskip("peft")
pytest.importorskip("triton")

from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme, QuantizationStatus
from compressed_tensors.quantization.lifecycle import forward as ct_forward
from compressed_tensors.quantization.quant_scheme import PRESET_SCHEMES
from peft import LoraConfig, get_peft_model

from unsloth.kernels import fast_lora, fp8_lora, input_rounding
from unsloth.kernels.swiglu import _DWf_DW_dfg_traced
from unsloth.kernels.utils import fast_linear_forward

INT8 = dict(num_bits = 8, type = "int", strategy = "token", symmetric = True, dynamic = True)
FP8 = dict(num_bits = 8, type = "float", strategy = "token", symmetric = True, dynamic = True)
INT4 = dict(INT8, num_bits = 4)
GROUP = dict(type = "float", strategy = "group", symmetric = True, dynamic = True)
MXFP4 = dict(GROUP, num_bits = 4, group_size = 32, scale_dtype = "torch.uint8")
MXFP8 = dict(GROUP, num_bits = 8, group_size = 32, scale_dtype = "torch.uint8")
FP8_BLOCK = dict(GROUP, num_bits = 8, group_size = 64)
STATIC_INT8 = dict(num_bits = 8, type = "int", strategy = "tensor", symmetric = True, dynamic = False)
STATIC_FP8 = dict(STATIC_INT8, type = "float")
ASYMMETRIC = dict(INT8, symmetric = False)
FUSED = {
    "int8": INT8,
    "int4": INT4,
    "fp8": FP8,
    "mxfp4": MXFP4,
    "mxfp8": MXFP8,
    "fp8_block": FP8_BLOCK,
    "static_int8": STATIC_INT8,
    "static_fp8": STATIC_FP8,
}
SCALES = {"outer": 0.031, "inner": 0.017}
WEIGHTS = dict(num_bits = 8, type = "int", strategy = "channel", symmetric = True, dynamic = False)


def quantized(
    linear,
    args,
    scale = SCALES["outer"],
    output = None,
):
    linear.weight.requires_grad_(False)
    linear.quantization_scheme = QuantizationScheme(
        targets = ["Linear"],
        weights = QuantizationArgs(**WEIGHTS),
        input_activations = None if args is None else QuantizationArgs(**args),
        output_activations = None if output is None else QuantizationArgs(**output),
    )
    linear.quantization_status = QuantizationStatus.COMPRESSED
    if args is not None and args["dynamic"] is False:
        linear.register_buffer("input_scale", torch.tensor([scale], dtype = linear.weight.dtype))
        linear.register_buffer("input_zero_point", torch.zeros(1, dtype = torch.int8))
    if hasattr(ct_forward, "set_forward_quantized"):
        ct_forward.set_forward_quantized(linear)
    else:  # its name in older compressed-tensors
        ct_forward.wrap_module_forward_quantized(linear, linear.quantization_scheme)
    return linear


@pytest.fixture(autouse = True)
def _every_format_and_no_card(monkeypatch):
    monkeypatch.setattr(input_rounding, "_ENABLED", True)
    monkeypatch.setattr(fast_lora, "swiglu_DWf_DW_dfg_kernel", _DWf_DW_dfg_traced)


class Block(torch.nn.Module):
    def __init__(
        self,
        args,
        output = None,
    ):
        super().__init__()
        torch.manual_seed(0)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj"):
            setattr(self, name, torch.nn.Linear(64, 128 if name[0] in "gu" else 64, bias = False))
        self.down_proj = torch.nn.Linear(128, 64, bias = False)
        self.act_fn = torch.nn.functional.silu
        self.to(torch.bfloat16)
        if args != "plain":
            for name, linear in list(self.named_children()):
                quantized(linear, args, SCALES["inner" if name == "down_proj" else "outer"], output)

    def forward(self, x):
        return x


def lora_block(
    args,
    dropout = 0.0,
    **kwargs,
):
    names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    block = Block(args, **kwargs)
    config = LoraConfig(r = 4, lora_alpha = 8, target_modules = names, lora_dropout = dropout)
    model = get_peft_model(block, config)
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in sorted(model.named_parameters()):
            if "lora_" in name:
                p.data = torch.randn(p.shape, generator = generator).to(torch.bfloat16) * 0.1
    return model.base_model.model


def data(rows = 6):
    generator = torch.Generator().manual_seed(2)
    x = torch.randn(2, rows, 64, generator = generator) * torch.logspace(-1, 1, rows)[:, None]
    return x.to(torch.bfloat16).requires_grad_()


def mlp(block, x):
    return fast_lora.apply_lora_mlp_swiglu(block, x)


def qkv(block, x):
    return torch.cat([y.view(-1, 64) for y in fast_lora.apply_lora_qkv(block, x)])


def o(block, x):
    return fast_lora.apply_lora_o(block, x)


def reference(block, x, which):
    if which is mlp:
        return block.down_proj(block.act_fn(block.gate_proj(x)) * block.up_proj(x))
    if which is qkv:
        return torch.cat(
            [getattr(block, n)(x).view(-1, 64) for n in ("q_proj", "k_proj", "v_proj")]
        )
    return block.o_proj(x)


def run(function, block, x):
    x = x.detach().clone().requires_grad_()
    out = function(block, x)
    weight = torch.linspace(-1, 1, out.numel()).view(out.shape).to(out.dtype)
    (out * weight).sum().backward()
    grads = {n: p.grad.float() for n, p in block.named_parameters() if p.grad is not None}
    block.zero_grad()
    return out.detach().float(), {"x": x.grad.float(), **grads}


def close(
    a,
    b,
    tolerance = 0.03,
):
    return float((a - b).norm() / b.norm().clamp_min(1e-6)) < tolerance


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32], ids = str)
@pytest.mark.parametrize("name", FUSED)
def test_the_rounding_is_the_one_of_compressed_tensors(name, dtype):
    base = quantized(torch.nn.Linear(128, 8, bias = False, dtype = dtype), FUSED[name])
    x = torch.randn(4, 200, 128, generator = torch.Generator().manual_seed(0))
    x = (x * torch.logspace(-7, 3, 200, base = 2)[:, None]).to(dtype)
    x[0, 0] = 0
    x[1, :, :32] = 0
    x[2, 3] = 1.0
    x[2, 4, 0] = 0.75
    rounding = input_rounding.input_rounding(base)
    assert rounding
    if name == "mxfp8" and "MXFP8" not in PRESET_SCHEMES:
        pytest.skip("this compressed-tensors has no MXFP8")
    try:
        args = base.quantization_scheme.input_activations
        theirs = ct_forward.forward_quantize(base, x, "input", args)
    except AssertionError:
        pytest.skip("this compressed-tensors rounds MX groups in bfloat16 and float32 only")
    ours = input_rounding.apply_rounding(rounding, x)
    assert ours.dtype == dtype and not torch.equal(ours, x)
    torch.testing.assert_close(ours, theirs, rtol = 0, atol = 0)


@pytest.mark.parametrize("dropout", [0.0, 0.1])
@pytest.mark.parametrize("which", [mlp, qkv, o])
@pytest.mark.parametrize("name", FUSED)
def test_fused_training_computes_what_the_checkpoint_computes(name, which, dropout):
    x, block = data(), lora_block(FUSED[name], dropout)
    torch.manual_seed(5)
    want, want_grads = run(lambda b, v: reference(b, v, which), block, x)
    calls = []
    for linear in block.modules():
        if hasattr(linear, "lora_A"):
            linear.register_forward_hook(lambda *a: calls.append(1))
    torch.manual_seed(5)
    got, grads = run(which, block, x)
    assert not calls, "the slow path ran"
    assert close(got, want)
    assert set(grads) == set(want_grads)
    for key in grads:
        assert close(grads[key], want_grads[key], 0.06), key
    plain = lora_block("plain", dropout)
    torch.manual_seed(5)
    assert not close(run(which, plain, x)[0], want, 0.0005), "the test cannot see the rounding"


@pytest.mark.parametrize("which", [mlp, qkv, o])
@pytest.mark.parametrize("args, output", [(ASYMMETRIC, None), (INT8, INT8)])
def test_other_roundings_run_the_checkpoints_own_forward(args, output, which):
    x, block = data(), lora_block(args, output = output)
    want, want_grads = run(lambda b, v: reference(b, v, which), block, x)
    got, grads = run(which, block, x)
    torch.testing.assert_close(got, want)
    for key in want_grads:
        torch.testing.assert_close(grads[key], want_grads[key])


@pytest.mark.parametrize("rows", [1, 6])
@pytest.mark.parametrize("args", [*FUSED.values(), ASYMMETRIC], ids = [*FUSED, "asymmetric"])
def test_answers_read_the_rounded_input(args, rows):
    block, x = lora_block(args), data(rows)
    with torch.no_grad():
        want = block.q_proj(x).float()
        assert close(fast_linear_forward(block.q_proj, x).float(), want)
        out = torch.empty_like(x)
        assert fast_linear_forward(block.q_proj, x, out = out) is out and close(out.float(), want)


@pytest.mark.parametrize("dropout", [0.0, 0.1])
@pytest.mark.parametrize("rows", [1, 6])
def test_answers_add_the_lora_in_the_order_of_training(rows, dropout):
    block, x = lora_block(MXFP4, dropout).eval(), data(rows)
    with torch.no_grad():
        assert torch.equal(fast_linear_forward(block.o_proj, x), o(block, x))


@pytest.mark.parametrize("name", FUSED)
def test_answers_pass_gradients_and_tangents_straight_through(name):
    block, plain, x = lora_block(FUSED[name]), lora_block("plain"), data()
    _, want = run(lambda b, v: b.q_proj(v), plain, x)
    _, got = run(lambda b, v: fast_linear_forward(b.q_proj, v), block, x)
    assert close(got["x"], want["x"])
    tangent = torch.ones_like(x)
    with torch.no_grad(), torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(x.detach(), tangent)
        out = torch.autograd.forward_ad.unpack_dual(fast_linear_forward(block.q_proj, dual)).tangent
        assert close(out.float(), plain.q_proj(tangent).float())


@pytest.mark.parametrize("args", ["plain", None])
def test_other_models_get_the_same_kernel_arguments(args, monkeypatch):
    seen = []
    monkeypatch.setattr(fast_lora, "_apply", lambda f, *a: seen.append((f, len(a))) or a[0])
    block, x = lora_block(args), data()
    fast_lora.apply_lora_mlp_swiglu(block, x)
    fast_lora.apply_lora_o(block, x)
    monkeypatch.setattr(
        fast_lora, "_apply", lambda f, *a: seen.append((f, len(a))) or (a[0], a[0], a[0])
    )
    fast_lora.apply_lora_qkv(block, x)
    assert seen == [(fast_lora.LoRA_MLP, 24), (fast_lora.LoRA_W, 6), (fast_lora.LoRA_QKV, 21)]
    for linear in block.modules():
        if hasattr(linear, "lora_A"):
            assert input_rounding.input_rounding(linear.base_layer) is None


@pytest.mark.parametrize("args", [INT8, ASYMMETRIC], ids = ["fused", "own"])
def test_a_quantized_base_rounds_and_gives_the_forward_back(args):
    base, x = quantized(torch.nn.Linear(64, 64, bias = False, dtype = torch.bfloat16), args), data()
    own = base.__dict__["forward"]
    want = base(x)
    want.sum().backward()
    state = types.SimpleNamespace(
        _use_fp8 = lambda x: False, offloaded = False, restore = lambda module: False
    )
    fp8_lora.keep_rounding_forward(base, state)
    base.__dict__["_unsloth_fp8_lora"] = state
    base.forward = types.MethodType(fp8_lora._fp8_base_forward, base)
    y = data()
    got = base(y)
    got.sum().backward()
    assert torch.equal(got, want) and torch.equal(y.grad, x.grad)
    fp8_lora.detach_fp8_lora_base(base)
    assert base.__dict__["forward"] is own and torch.equal(base(x), want)


def test_a_rounded_output_gets_no_quantized_base():
    base = quantized(torch.nn.Linear(64, 64, bias = False, dtype = torch.bfloat16), INT8, output = INT8)
    assert "output" in fp8_lora.eligible_base(base)


@pytest.mark.parametrize("which", [mlp, qkv, o])
@pytest.mark.parametrize("name", ["int8", "mxfp4", "static_fp8"])
def test_torch_compile_gives_the_same(name, which):
    block, x = lora_block(FUSED[name]), data()
    want, want_grads = run(which, block, x)
    torch._dynamo.reset()
    got, grads = run(torch.compile(which, backend = "aot_eager"), block, x)
    assert close(got, want, 0.02)
    for key in grads:
        assert close(grads[key], want_grads[key], 0.03), key


@pytest.mark.parametrize(
    "args, reason",
    [(INT8, "activation_rounding"), (ASYMMETRIC, "activation_rounding"), (None, "bf16")],
)
def test_the_lora_is_not_folded_into_a_base_that_rounds(args, reason):
    from unsloth.models._lora_fold_generate import fold_refusal
    model = get_peft_model(Block(args), LoraConfig(r = 4, target_modules = ["o_proj"]))
    assert fold_refusal(model)[0] == reason


@pytest.mark.parametrize("args, declines", [(INT8, True), (ASYMMETRIC, True), (None, False)])
def test_grouped_experts_leave_the_rounding_to_each_projection(args, declines):
    from unsloth.models.ep_expert_lists import _fake_quantized
    assert _fake_quantized([Block(args)], ["gate_proj", "down_proj"]) is declines


@pytest.mark.parametrize("args, before", [(INT8, False), (None, None)])
def test_a_layer_that_is_still_packed_waits_for_its_own_forward(args, before):
    base = quantized(torch.nn.Linear(64, 64, bias = False, dtype = torch.bfloat16), args)
    weight = base._parameters.pop("weight")
    assert input_rounding.input_rounding(base) is before
    base.weight = weight
    assert bool(input_rounding.input_rounding(base)) is (args is not None)


@pytest.mark.parametrize("which", [mlp, qkv, o])
@pytest.mark.parametrize("name", FUSED)
def test_a_first_step_that_is_compiled_runs_the_fused_kernels(name, which):
    block, x = lora_block(FUSED[name]), data()
    input_rounding.prepare_input_rounding(block)
    slow = []
    for linear in block.modules():
        if hasattr(linear, "lora_A"):
            linear.forward = lambda *a, **k: slow.append(1) or torch.zeros(1)
            if not name.startswith("static"):
                linear.base_layer.__dict__.pop(input_rounding._CACHE)
    torch._dynamo.reset()
    out, _ = run(torch.compile(which, backend = "aot_eager"), block, x)
    assert not slow and out.numel() > 1


@pytest.mark.parametrize("which", [mlp, qkv, o])
@pytest.mark.parametrize("args", [*FUSED.values(), ASYMMETRIC], ids = [*FUSED, "asymmetric"])
def test_nothing_rounds_by_default(args, which, monkeypatch):
    monkeypatch.setattr(input_rounding, "_ENABLED", False)
    block, plain, x = lora_block(args), lora_block("plain"), data()
    got, grads = run(which, block, x)
    want, want_grads = run(which, plain, x)
    assert torch.equal(got, want) and all(torch.equal(grads[k], want_grads[k]) for k in want_grads)
    assert torch.equal(fast_linear_forward(block.q_proj, x), fast_linear_forward(plain.q_proj, x))
    base, state = block.q_proj.base_layer, types.SimpleNamespace()
    fp8_lora.keep_rounding_forward(base, state)
    assert not vars(state) and fp8_lora.eligible_base(base) is None


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("name", FUSED)
def test_the_note_names_the_switch_once_for_mxfp4(name, enabled, monkeypatch, capsys):
    monkeypatch.setattr(input_rounding, "_ENABLED", enabled)
    monkeypatch.setattr(input_rounding, "_NOTED", [False])
    monkeypatch.delenv("RANK", raising = False)
    block = lora_block(FUSED[name])
    for p in block.parameters():
        p.requires_grad_(False)
    input_rounding.prepare_input_rounding(block)
    assert "Unsloth" not in capsys.readouterr().out, "no training, no note"
    block.q_proj.lora_A["default"].weight.requires_grad_(True)
    input_rounding.prepare_input_rounding(block)
    input_rounding.prepare_input_rounding(block)
    noted = capsys.readouterr().out.count("UNSLOTH_LORA_ACTIVATION_ROUNDING=1 before training")
    assert noted == (name == "mxfp4" and not enabled)
