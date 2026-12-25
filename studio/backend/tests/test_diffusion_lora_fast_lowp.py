# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The eager DiT LoRA fast path over a frozen W8A8 int8 / fp8 base (FrozenInt8Linear / FrozenFp8Linear).

The trainer swaps those bases in after add_adapter, so every LoraLinear.base_layer is one of them. The base keeps
its own kernel; only the LoRA branch takes the fast path, which must stay bit-identical to PEFT's.
CPU only: bf16 autocast on CPU drives the same code as CUDA autocast, and both frozen GEMMs run on CPU."""

import copy
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from peft import LoraConfig, inject_adapter_in_model  # noqa: E402

from core.inference.diffusion_torchao_patches import install_peft_torchao_dispatch_guard  # noqa: E402
from core.training import diffusion_lora_fast as fl  # noqa: E402
from core.training.diffusion_frozen_fp8 import FrozenFp8Linear, convert_frozen_fp8  # noqa: E402
from core.training.diffusion_frozen_int8 import FrozenInt8Linear, convert_frozen_int8  # noqa: E402

# peft imports a class torchao 0.18 removed.
install_peft_torchao_dispatch_guard()

BF16 = torch.bfloat16


def _cpu_scaled_mm_ok() -> bool:
    try:
        a = torch.zeros(16, 16).to(torch.float8_e4m3fn)
        one = torch.ones((), dtype = torch.float32)
        torch._scaled_mm(a, a.t(), scale_a = one, scale_b = one, out_dtype = BF16)
        return True
    except Exception:  # noqa: BLE001
        return False


def _skip_without_fp8_gemm(kind):
    if kind == "fp8" and not _cpu_scaled_mm_ok():
        pytest.skip("no CPU fp8 GEMM here")


KINDS = {
    "int8_w8a8": (FrozenInt8Linear, convert_frozen_int8),
    "fp8": (FrozenFp8Linear, convert_frozen_fp8),
}


class _Block(torch.nn.Module):
    """fp32 LayerNorm output into two LoRA linears (an input cast), a bf16 product into the third (no cast)."""

    def __init__(
        self,
        d = 64,
        h = 96,
    ):
        super().__init__()
        self.q = torch.nn.Linear(d, h, bias = True)
        self.k = torch.nn.Linear(d, h, bias = False)
        self.o = torch.nn.Linear(h, d, bias = True)

    def forward(self, x):
        n = torch.nn.functional.layer_norm(x, (x.shape[-1],))
        return x + self.o(torch.nn.functional.gelu(self.q(n)) * self.k(n))


def _model(
    kind,
    alpha = 16,
    seed = 0,
):
    """LoRA attached first, then the base swapped for the frozen low-precision linear, as the trainer does."""
    torch.manual_seed(seed)
    model = inject_adapter_in_model(
        LoraConfig(
            r = 8,
            lora_alpha = alpha,
            lora_dropout = 0.0,
            target_modules = ["q", "k", "o"],
            init_lora_weights = "gaussian",
        ),
        _Block().to(BF16),
    )
    gen = torch.Generator().manual_seed(seed + 1)
    for name, p in model.named_parameters():
        is_lora = "lora_" in name
        p.requires_grad_(is_lora)
        if is_lora:
            p.data = p.data.float()
            if "lora_B" in name:
                # PEFT zero-inits B; a nonzero B exercises every gradient path.
                p.data = torch.randn(p.shape, generator = gen) * 0.05
    cls, convert = KINDS[kind]
    done, failed = convert(model, [f"{n}.base_layer" for n in ("q", "k", "o")])
    assert (done, failed) == (3, 0)
    assert all(type(getattr(model, n).base_layer) is cls for n in ("q", "k", "o"))
    return model


def _run(
    model,
    x,
    ckpt = False,
):
    xx = x.clone().requires_grad_(True)
    with torch.autocast("cpu", dtype = BF16):
        if ckpt:
            y = torch.utils.checkpoint.checkpoint(model, xx, use_reentrant = False)
        else:
            y = model(xx)
    y.float().pow(2).mean().backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return y.detach(), xx.grad.detach().clone(), grads


def _assert_identical(a, b):
    ya, gxa, ga = a
    yb, gxb, gb = b
    assert ya.dtype == yb.dtype and torch.equal(ya, yb)
    assert gxa.dtype == gxb.dtype and torch.equal(gxa, gxb)
    assert set(ga) == set(gb) and len(ga) == 6
    for n in ga:
        assert ga[n].dtype == torch.float32 and torch.equal(ga[n], gb[n]), n


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_install_patches_lora_linears_over_frozen_lowp_bases(kind):
    model = _model(kind)
    assert fl.install_fast_lora(model) == 3
    assert fl.fast_lora_lowp_layers(model) == {kind: 3}
    # The base keeps its own module and kernel: only the LoRA wrapper is patched.
    assert all(
        "_unsloth_orig_forward" not in getattr(model, n).base_layer.__dict__
        for n in ("q", "k", "o")
    )
    assert fl.uninstall_fast_lora(model) == 3
    assert fl.fast_lora_lowp_layers(model) == {}


@pytest.mark.parametrize("kind", sorted(KINDS))
@pytest.mark.parametrize("rows", [4, 64])  # int8: below / above torch._int_mm's 17-row floor
@pytest.mark.parametrize("in_dtype", [torch.float32, BF16])
@pytest.mark.parametrize("alpha", [8, 16])  # scaling 1.0 skips the multiply
def test_bit_identical_to_peft_forward_and_backward(kind, rows, in_dtype, alpha):
    _skip_without_fp8_gemm(kind)
    x = torch.randn(1, rows, 64, generator = torch.Generator().manual_seed(rows)).to(in_dtype)
    peft_model = _model(kind, alpha = alpha)
    fast_model = copy.deepcopy(peft_model)
    assert fl.install_fast_lora(fast_model) == 3
    before = fl.STATS["calls"]
    fast = _run(fast_model, x)
    assert fl.STATS["calls"] - before == 3
    _assert_identical(fast, _run(peft_model, x))


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_training_steps_and_checkpoint_recompute_match_peft(kind):
    """Loss, LoRA grads and weights after AdamW steps with gradient checkpointing: bit-equal to PEFT."""
    _skip_without_fp8_gemm(kind)
    xs = [torch.randn(2, 16, 64, generator = torch.Generator().manual_seed(i)) for i in range(3)]
    peft_model = _model(kind)
    fast_model = copy.deepcopy(peft_model)
    assert fl.install_fast_lora(fast_model) == 3
    runs = []
    for model in (peft_model, fast_model):
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr = 1e-2)
        hooks = fl.attach_training_hooks(opt, None)
        losses = []
        fallback = fl.STATS["fallback"]
        for x in xs:
            opt.zero_grad(set_to_none = True)
            with torch.autocast("cpu", dtype = BF16):
                y = torch.utils.checkpoint.checkpoint(model, x, use_reentrant = False)
            loss = y.float().pow(2).mean()
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        for h in hooks:
            h.remove()
        assert fl.STATS["fallback"] == fallback
        runs.append(
            (
                torch.stack(losses),
                {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad},
            )
        )
    (lp, wp), (lf, wf) = runs
    assert torch.equal(lp, lf)
    assert set(wp) == set(wf)
    for n in wp:
        assert torch.equal(wp[n], wf[n]), n


def test_kill_switch_keeps_peft_on_lowp_bases(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_FAST_LORA_LOWP", "0")
    assert fl.fast_lora_enabled() and not fl.fast_lora_lowp_enabled()
    model = _model("int8_w8a8")
    assert fl.install_fast_lora(model) == 0
    assert fl.fast_lora_lowp_layers(model) == {}
    # A dense base is unaffected by the lowp switch.
    dense = inject_adapter_in_model(
        LoraConfig(r = 4, target_modules = ["q", "k", "o"]), _Block().to(BF16)
    )
    assert fl.install_fast_lora(dense) == 3
    monkeypatch.setenv("UNSLOTH_DIFFUSION_FAST_LORA", "0")
    assert not fl.fast_lora_lowp_enabled()


def test_fp32_island_base_stays_on_peft():
    from core.training.diffusion_dit_fp16 import make_fp32_island

    model = _model("int8_w8a8")
    make_fp32_island(model.q.base_layer, "cpu")
    assert fl.install_fast_lora(model) == 2
    assert fl.fast_lora_lowp_layers(model) == {"int8_w8a8": 2}
    assert "_unsloth_orig_forward" not in model.q.__dict__


def test_unknown_base_type_with_a_frozen_name_is_skipped():
    model = _model("int8_w8a8")

    class FrozenInt8Linear(torch.nn.Module):  # same name, not Studio's class
        def forward(self, x):
            return x

    model.q.base_layer = FrozenInt8Linear()
    assert fl.install_fast_lora(model) == 2
