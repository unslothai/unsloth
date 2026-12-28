# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""NemoChonk's fused steps: the values and gradients of the separate operations, and when they are left alone."""

import os
import sys
import types

import pytest
import torch
from real_accelerator import has_real_cuda

pytest.importorskip("transformers.modeling_layers")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import unsloth  # noqa: E402,F401
import _nemochonk_reference as reference  # noqa: E402

from unsloth.models.nemochonk import frozen_experts, fused_steps, modeling  # noqa: E402
from unsloth.models.nemochonk.configuration import config_from_params  # noqa: E402


def _config():
    params = reference.params()
    params["vocab_size"] = 256
    config = config_from_params(params)
    config = modeling.NemoChonkConfig(**config) if isinstance(config, dict) else config
    config.unsloth_experts_format = None
    return config


def _layer(
    config,
    block,
    dtype,
    device = "cpu",
):
    torch.manual_seed(3)
    layer = modeling.NemoChonkDecoderLayer(config, config.blocks.index(block)).to(device, dtype)
    for name, param in layer.named_parameters():
        spread = 0.02 if param.dim() > 1 and "qkv_conv" not in name else 0.4
        value = torch.randn(param.shape, generator = torch.Generator().manual_seed(len(name)))
        param.data = (value * spread + float(param.dim() == 1)).to(device, dtype)
        param.requires_grad_(name.endswith("_proj.weight") and "experts.g" not in name)
    return layer.train()


def _run(layer, x, mask):
    layer.zero_grad(set_to_none = True)
    x = x.detach().requires_grad_()
    out = layer(x, mask)
    pull = torch.randn(out.shape, generator = torch.Generator().manual_seed(9)).to(out)
    out.backward(pull)
    grads = {n: p.grad.clone() for n, p in layer.named_parameters() if p.grad is not None}
    return out.detach(), {"input": x.grad.clone(), **grads}


def _blocks():
    return sorted({b for b in _config().blocks})


@pytest.mark.parametrize("block", _blocks())
@pytest.mark.parametrize("padded", [False, True])
def test_fused_layer_equals_the_separate_operations(monkeypatch, block, padded):
    config = _config()
    layer = _layer(config, block, torch.float64)
    x = torch.randn(2, 9, 1, config.hidden_size, dtype = torch.float64)
    x = x.expand(-1, -1, config.num_residual_streams, -1)
    mask = None
    if padded:
        mask = torch.ones(2, 9, dtype = torch.long)
        mask[0, :4] = 0
        mask[1, 7:] = 0
    want, want_grads = _run(layer, x, mask)
    before = modeling.NEMOCHONK_STATS["fused_steps"]
    monkeypatch.setattr(
        modeling, "fused", lambda x, *frozen: not any(p.requires_grad for p in frozen)
    )
    got, grads = _run(layer, x, mask)
    assert modeling.NEMOCHONK_STATS["fused_steps"] == before + 1
    torch.testing.assert_close(got, want, rtol = 1e-10, atol = 1e-12)
    assert grads.keys() == want_grads.keys()
    for name in grads:
        torch.testing.assert_close(grads[name], want_grads[name], rtol = 1e-9, atol = 1e-11, msg = name)


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("grad", [False, True])
@pytest.mark.parametrize("switch", ["1", "0"])
def test_when_a_layer_takes_the_kernels(monkeypatch, cached, grad, switch):
    config, asked, taken = _config(), [], []
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_FUSED_GENERATE", switch)
    monkeypatch.setattr(modeling, "fused", lambda x, *frozen: asked.append(len(frozen)) or True)
    for name in ("write_streams", "fused_relu2"):
        step = getattr(modeling, name)
        monkeypatch.setattr(
            modeling, name, lambda *a, step = step, name = name: taken.append(name) or step(*a)
        )
    cache = modeling.NemoChonkCache(len(config.blocks)) if cached else None
    on = not cached or (switch == "1" and not grad)
    x = torch.randn(1, 6, config.num_residual_streams, config.hidden_size, dtype = torch.float64)
    for i, block in enumerate(config.blocks):
        layer = _layer(config, block, torch.float64)
        layer.self_attn.layer_idx = i
        asked.clear(), taken.clear()
        with torch.set_grad_enabled(grad):
            x = layer(x, None, cache)
        relu2 = {"E": 2, "-": 1}.get(block[-1], 0) if len(block) == 2 else 0
        want = ["fused_relu2"] * relu2 + ["write_streams"] * len(block) if on else []
        assert sorted(taken) == want and (on or not asked), block
    assert not modeling._FUSED.get()
    asked.clear()
    layer.attn_streams.write(x, x[:, :, 0])
    modeling.clamped_relu2(x, 16.0)
    assert not asked  # called without a layer


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("static", [False, True])
def test_generate_with_fused_steps_equals_the_separate_operations(monkeypatch, padded, static):
    """A prompt, then one, one and three more tokens over the kept cache."""
    from unsloth.models.nemochonk.static_cache import static_supported

    if static and not static_supported():
        pytest.skip("this transformers has no fixed-size cache for the model")
    config = _config()
    torch.manual_seed(0)
    model = modeling.NemoChonkModel(config).to(torch.float64).eval()
    for name, param in model.named_parameters():
        param.requires_grad_(False)
        if "logit" in name or "qkv_conv" in name or name.endswith("bias"):
            param.copy_(
                torch.randn(param.shape, generator = torch.Generator().manual_seed(len(name)))
            )
    x = torch.randn(2, 12, config.hidden_size, dtype = torch.float64)
    mask = torch.ones(2, 12, dtype = torch.long)
    mask[0, :3] = 0 if padded else 1

    def run():
        cache = None
        if static:
            from transformers import StaticCache
            cache = StaticCache(config = config, max_cache_len = 16)
        out, start = [], 0
        for end in (7, 8, 9, 12):
            with torch.no_grad():
                y = model(
                    inputs_embeds = x[:, start:end],
                    attention_mask = mask[:, :end],
                    past_key_values = cache,
                    use_cache = True,
                )
            cache = cache if static else modeling.output_cache(y)
            out.append(y.last_hidden_state)
            start = end
        return torch.cat(out, dim = 1)

    want = run()
    before = modeling.NEMOCHONK_STATS["fused_steps"]
    monkeypatch.setattr(modeling, "fused", lambda x, *frozen: True)
    got = run()
    assert modeling.NEMOCHONK_STATS["fused_steps"] == before + 4 * len(config.blocks)
    keep = mask.bool()
    torch.testing.assert_close(got[keep], want[keep], rtol = 1e-9, atol = 1e-11)


def test_streams_written_twice_give_every_read_its_own_gradient():
    x = torch.randn(1, 4, 3, 6, dtype = torch.float64, requires_grad = True)
    reads = [
        (torch.randn(3, dtype = torch.float64), torch.randn(6, dtype = torch.float64)) for _ in "ab"
    ]
    fn = lambda x: fused_steps.read_streams(x, reads, 1e-5)
    assert torch.autograd.gradcheck(fn, (x,))
    for used in range(3):  # one output alone, the others without a gradient
        x.grad = None
        fn(x)[used].sum().backward()
        only = x.grad
        x.grad = None
        out = fn(x)
        sum((y * float(i == used)).sum() for i, y in enumerate(out)).backward()
        torch.testing.assert_close(only, x.grad)


def test_every_step_passes_gradcheck():
    double = dict(dtype = torch.float64)
    sizes, weight = (2, 3, 4, 2), torch.randn(2 * (4 * 4 + 2 * 3), 4, **double)
    qkv = [torch.randn(2, 5, n, requires_grad = True, **double) for n in (8, 24, 12)]
    assert torch.autograd.gradcheck(lambda *x: fused_steps.mix_qkv(*x, weight, sizes), qkv)
    out, gate = (torch.randn(*s, requires_grad = True, **double) for s in ((2, 15, 2, 2), (2, 5, 4)))
    norm = torch.randn(4, **double)
    assert torch.autograd.gradcheck(lambda *x: fused_steps.gated_norm(*x, norm, 1e-5), (out, gate))
    streams, update = (
        torch.randn(*s, requires_grad = True, **double) for s in ((2, 5, 3, 4), (2, 5, 4))
    )
    logits = torch.randn(3, **double), torch.randn(3, **double)
    step = lambda *x: fused_steps.write_streams(*x, *logits, 0.1)
    assert torch.autograd.gradcheck(step, (streams, update))
    assert torch.autograd.gradcheck(lambda x: fused_steps.fused_relu2(x, 16.0), (update,))


def test_left_alone_off_a_card_and_with_a_trained_norm(monkeypatch):
    frozen = torch.nn.Parameter(torch.ones(4), requires_grad = False)
    x = torch.ones(1, 2, 3, 4, dtype = torch.bfloat16)
    assert not fused_steps.fused(x, frozen)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(fused_steps, "_kernels_ok", lambda index, dtype: True)
    assert fused_steps.fused(x, frozen)
    assert not fused_steps.fused(x.float(), frozen)
    assert not fused_steps.fused(x, torch.nn.Parameter(torch.ones(4)))
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_FUSED_STEPS", "0")
    assert not fused_steps.fused(x, frozen)


@pytest.mark.parametrize(
    "rocm, arch, capability, takes",
    [
        (False, None, 8, True),
        (False, None, 7, False),
        (True, "gfx1201", 12, True),
        (True, "gfx1201:xnack-", 12, True),
        (True, "gfx1200", 12, False),
        (True, "gfx1151", 11, False),
        (True, None, 12, False),
    ],
)
def test_which_cards_take_the_kernels(monkeypatch, rocm, arch, capability, takes):
    monkeypatch.setattr(frozen_experts, "triton", object())
    monkeypatch.setattr(frozen_experts, "is_rocm_torch", lambda _torch: rocm)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (capability, 0))
    card = types.SimpleNamespace(**({} if arch is None else {"gcnArchName": arch}))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: card)
    assert frozen_experts.kernels_fit(0) == takes


def _on_a_card_with_the_kernels():
    return has_real_cuda() and frozen_experts.kernels_fit(0)


@pytest.mark.gpu
@pytest.mark.skipif(not _on_a_card_with_the_kernels(), reason = "needs a card with the kernels")
@pytest.mark.parametrize("block", _blocks())
def test_the_kernels_are_at_least_as_close_to_float32_as_the_separate_operations(
    monkeypatch, block
):
    """Summed over eight inputs: on a single one either side can be the closer by chance."""
    assert fused_steps._kernels_ok(0, torch.bfloat16)
    config = _config()
    errors = {"1": 0.0, "0": 0.0}
    for seed in range(8):
        torch.manual_seed(seed)
        x = torch.randn(2, 64, 1, config.hidden_size, device = "cuda", dtype = torch.bfloat16)
        x = x.expand(-1, -1, config.num_residual_streams, -1)
        layer = _layer(config, block, torch.bfloat16, "cuda")
        before = modeling.NEMOCHONK_STATS["fused_steps"]
        grads = {}
        for switch in errors:
            monkeypatch.setenv("UNSLOTH_NEMOCHONK_FUSED_STEPS", switch)
            grads[switch] = _run(layer, x, None)[1]
        assert modeling.NEMOCHONK_STATS["fused_steps"] == before + 1
        exact = _run(layer.float(), x.float(), None)[1]
        for switch, g in grads.items():
            errors[switch] += sum(
                float((g[n].float() - exact[n]).norm() / exact[n].norm()) for n in exact
            )
    print(block, "error to float32: fused", errors["1"], "separate", errors["0"])
    assert errors["1"] < 1.1 * errors["0"]


@pytest.mark.gpu
@pytest.mark.skipif(not _on_a_card_with_the_kernels(), reason = "needs a card with the kernels")
@pytest.mark.parametrize("block", _blocks())
def test_the_kernels_are_as_close_to_float32_with_a_cache(monkeypatch, block):
    """A prompt of 32 tokens, then 32 single ones."""
    config = _config()
    x = torch.randn(2, 64, config.num_residual_streams, config.hidden_size, device = "cuda")

    def run(dtype):
        layer = _layer(config, block, dtype, "cuda")
        layer.self_attn.layer_idx = 0
        cache = modeling.NemoChonkCache(1)
        parts = [x[:, :32], *x[:, 32:].split(1, dim = 1)]
        with torch.no_grad():
            return torch.cat([layer(p.to(dtype), None, cache) for p in parts], dim = 1).float()

    before = modeling.NEMOCHONK_STATS["fused_steps"]
    fused = run(torch.bfloat16)
    assert modeling.NEMOCHONK_STATS["fused_steps"] == before + 33
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_FUSED_GENERATE", "0")
    separate, exact = run(torch.bfloat16), run(torch.float32)
    assert modeling.NEMOCHONK_STATS["fused_steps"] == before + 33
    error = lambda y: float((y - exact).norm() / exact.norm())
    print(block, "error to float32: fused", error(fused), "separate", error(separate))
    assert error(fused) <= 1.1 * error(separate) + 1e-4
