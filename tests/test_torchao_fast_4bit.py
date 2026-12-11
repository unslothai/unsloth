# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""unsloth/optimizers/torchao_fast_4bit.py without a GPU: the torch reference of the Triton launch reproduces
torchao's own 4-bit AdamW step (codes and scales equal, weights within float32 rounding), torchao's maps are what
the kernel's binary search assumes, and CPU weights / the kill switch keep torchao's step (chunked or not)."""

import importlib.util
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao.optim")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, rel))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fast = _load("_unsloth_torchao_fast_4bit", "unsloth/optimizers/torchao_fast_4bit.py")
chunked = _load("_unsloth_torchao_chunked_step_t4", "unsloth/optimizers/torchao_chunked_step.py")


def test_torchao_4bit_maps_are_sorted_16_entries():
    from torchao.optim.subclass_4bit import OptimState4bit
    for signed in (True, False):
        qmap = OptimState4bit.zeros(4096, signed, 128).qmap
        assert qmap.numel() == 16 and qmap.dtype == torch.float32
        assert bool((qmap[1:] > qmap[:-1]).all())


@pytest.mark.parametrize("shape", [(256, 64), (128, 384), (8192,)])
def test_reference_matches_torchao_step(shape):
    from torchao.optim import AdamW4bit

    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(shape) * 0.05)
    q = p.detach().clone()
    opt = AdamW4bit([p], lr = 1e-3, weight_decay = 0.01)
    view = None
    for step in range(1, 13):
        g = torch.randn(shape) * 10.0 ** (-(step % 3))
        p.grad = g.clone()
        opt.step()
        st = opt.state[p]
        assert type(st["exp_avg"]).__name__ == "OptimState4bit"
        if view is None:
            view = {
                "m_codes": torch.zeros_like(st["exp_avg"].codes),
                "m_scale": torch.zeros_like(st["exp_avg"].scale),
                "m_qmap": st["exp_avg"].qmap,
                "v_codes": torch.zeros_like(st["exp_avg_sq"].codes),
                "v_scale": torch.zeros_like(st["exp_avg_sq"].scale),
                "v_qmap": st["exp_avg_sq"].qmap,
            }
        t = torch.tensor(float(step))
        lr = opt.param_groups[0]["lr"]
        fast.reference_step(
            q, g, view, float(lr), float(lr * 0.01), 0.9, 0.999, 1e-8,
            float(1 - 0.9**t), float((1 - 0.999**t).sqrt()),
        )  # fmt: skip
        assert torch.equal(st["exp_avg"].codes, view["m_codes"])
        assert torch.equal(st["exp_avg_sq"].codes, view["v_codes"])
        torch.testing.assert_close(st["exp_avg"].scale, view["m_scale"], rtol = 1e-6, atol = 0)
        torch.testing.assert_close(st["exp_avg_sq"].scale, view["v_scale"], rtol = 1e-6, atol = 0)
        torch.testing.assert_close(p.detach(), q, rtol = 0, atol = 1e-7)


def _run(
    steps,
    hook,
    env = "1",
    chunk = False,
):
    from torchao.optim import AdamW4bit

    os.environ["UNSLOTH_TORCHAO_FAST_4BIT"] = env
    torch.manual_seed(0)
    big = torch.nn.Parameter(torch.randn(64, 256) * 0.02)
    small = torch.nn.Parameter(torch.ones(1024))
    opt = AdamW4bit([big, small], lr = 1e-3, weight_decay = 0.01)
    if chunk:
        assert chunked.chunk_torchao_low_bit_step(opt) is True
    if hook:
        assert fast.fast_torchao_4bit_step(opt) is True
        assert fast.fast_torchao_4bit_step(opt) is False
        assert "_unsloth_torchao_fast_4bit_step" in vars(opt)
    g = torch.Generator().manual_seed(1)
    for _ in range(steps):
        big.grad = torch.randn(big.shape, generator = g)
        small.grad = torch.randn(small.shape, generator = g)
        opt.step()
    return big.detach().clone(), small.detach().clone(), opt


@pytest.mark.parametrize("env", ["1", "0"])
@pytest.mark.parametrize("chunk", [False, True])
def test_cpu_weights_and_kill_switch_keep_torchao_step(monkeypatch, env, chunk):
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1")
    monkeypatch.setenv("UNSLOTH_TORCHAO_CHUNK_ELEMENTS", "4096")
    before = dict(fast.STATS)
    ref_big, ref_small, _ = _run(3, hook = False)
    big, small, opt = _run(3, hook = True, env = env, chunk = chunk)
    assert torch.equal(big, ref_big) and torch.equal(small, ref_small)
    assert fast.STATS["fast_steps"] == before["fast_steps"]
    assert fast.STATS["torchao_steps"] == before["torchao_steps"] + 3
    assert type(opt.state[opt.param_groups[0]["params"][0]]["exp_avg"]).__name__ == "OptimState4bit"


def test_only_torchao_4bit_adam_is_hooked():
    from torchao.optim import AdamW8bit, AdamW4bit

    p = torch.nn.Parameter(torch.zeros(4096))
    assert fast.fast_torchao_4bit_step(AdamW8bit([p])) is False
    assert fast.fast_torchao_4bit_step(torch.optim.AdamW([p])) is False
    assert fast.fast_torchao_4bit_step(AdamW4bit([p], block_size = 256)) is False
    assert fast.fast_torchao_4bit_step(None) is False
