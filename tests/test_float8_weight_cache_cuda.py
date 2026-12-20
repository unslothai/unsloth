# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

from __future__ import annotations

import copy
import importlib.util

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(importlib.util.find_spec("torchao") is None, reason = "require torchao"),
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
        reason = "require a GPU with tensorwise fp8 training (CC >= 9.0)",
    ),
]

from unsloth.models import float8_training as f8t  # noqa: E402

GA = 3
LAYERS = 2


def _config(recipe = "tensorwise"):
    from torchao.float8 import Float8LinearConfig
    return Float8LinearConfig.from_recipe_name(recipe)


def _mlp():
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(256, 512, bias = False),
        torch.nn.GELU(),
        torch.nn.Linear(512, 256, bias = True),
    ).to("cuda", torch.bfloat16)


@pytest.fixture
def weight_casts(monkeypatch):
    from torchao.float8 import float8_linear
    from torchao.float8.float8_training_tensor import GemmInputRole

    count = [0]
    original = float8_linear.hp_tensor_to_float8_dynamic

    def counted(*args, **kwargs):
        if kwargs.get("gemm_input_role") is GemmInputRole.WEIGHT:
            count[0] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(float8_linear, "hp_tensor_to_float8_dynamic", counted)
    return count


def _train(
    model,
    steps,
    fused,
    casts = None,
):
    opt = torch.optim.AdamW(model.parameters(), lr = 1e-2, fused = fused)
    gen = torch.Generator(device = "cuda").manual_seed(1)
    out = []
    for _ in range(steps):
        before = casts[0] if casts is not None else 0
        losses = []
        for _ in range(GA):
            x = torch.randn(4, 64, 256, device = "cuda", dtype = torch.bfloat16, generator = gen)
            with torch.no_grad():
                model(x)
            loss = model(x).float().square().mean() / GA
            loss.backward()
            losses.append(loss.detach().clone())
        grads = [p.grad.clone() for p in model.parameters()]
        opt.step()
        opt.zero_grad(set_to_none = True)
        weights = [p.detach().clone() for p in model.parameters()]
        out.append((losses, grads, weights, (casts[0] - before) if casts is not None else None))
    return out


@pytest.mark.parametrize("fused", [False, True])
def test_one_weight_cast_per_step_and_bitwise(monkeypatch, weight_casts, fused):
    reference = _mlp()
    cached = copy.deepcopy(reference)
    monkeypatch.setenv("UNSLOTH_FLOAT8_WEIGHT_CACHE", "0")
    f8t.convert_model_to_float8_training(reference, _config(), size_filter = False)
    want = _train(reference, 3, fused, weight_casts)
    from unsloth.models import _float8_weight_cache as cache

    monkeypatch.setenv("UNSLOTH_FLOAT8_WEIGHT_CACHE", "1")
    f8t.convert_model_to_float8_training(cached, _config(), size_filter = False)
    monkeypatch.setitem(cache._STATE, "steps", 0)  # as in a fresh process
    got = _train(cached, 3, fused, weight_casts)
    for step, ((wl, wg, ww, wc), (gl, gg, gw, gc)) in enumerate(zip(want, got)):
        assert all(torch.equal(a, b) for a, b in zip(wl, gl)), step
        assert all(torch.equal(a, b) for a, b in zip(wg, gg)), step
        assert all(torch.equal(a, b) for a, b in zip(ww, gw)), step
        # torchao: forward, replay and backward each cast every weight.
        assert wc == 3 * GA * LAYERS
        assert gc == (3 * GA * LAYERS if step == 0 else LAYERS), (step, gc)


def test_kill_switch_and_scope(monkeypatch):
    from torchao.float8.float8_linear import Float8Linear
    from unsloth.models import _float8_weight_cache as cache

    for mode in (None, "0"):  # opt-in: off unless set
        if mode is None:
            monkeypatch.delenv("UNSLOTH_FLOAT8_WEIGHT_CACHE", raising = False)
        else:
            monkeypatch.setenv("UNSLOTH_FLOAT8_WEIGHT_CACHE", mode)
        model = _mlp()
        f8t.convert_model_to_float8_training(model, _config(), size_filter = False)
        assert all(type(m) is Float8Linear for m in model if isinstance(m, Float8Linear))
    monkeypatch.setenv("UNSLOTH_FLOAT8_WEIGHT_CACHE", "auto")
    model = _mlp()
    f8t.convert_model_to_float8_training(model, _config(), size_filter = False)
    layers = [m for m in model if isinstance(m, Float8Linear)]
    assert len(layers) == LAYERS and all(type(m) is cache.UnslothCachedFloat8Linear for m in layers)
    # Rowwise weight scaling is not one tensor for forward and backward: torchao's own path.
    model = _mlp()
    assert cache.install_float8_weight_cache(model) == 0
    from torchao.float8 import convert_to_float8_training

    convert_to_float8_training(model, config = _config("rowwise"))
    assert cache.install_float8_weight_cache(model) == 0


def test_eval_inplace_write_and_compile(monkeypatch, weight_casts):
    from unsloth.models import _float8_weight_cache as cache

    monkeypatch.setenv("UNSLOTH_FLOAT8_WEIGHT_CACHE", "1")
    model = _mlp()
    f8t.convert_model_to_float8_training(model, _config(), size_filter = False)
    _train(model, 2, False)
    layer = model[0]
    assert cache._ENTRY in layer.__dict__
    # An in-place write under no_grad (load_state_dict, a manual edit) bumps the version: cast again.
    x = torch.randn(4, 64, 256, device = "cuda", dtype = torch.bfloat16)
    with torch.no_grad():
        layer.weight.mul_(0.5)
        before = weight_casts[0]
        y = layer(x)
    assert weight_casts[0] == before + 1
    monkeypatch.setenv("UNSLOTH_FLOAT8_WEIGHT_CACHE", "0")
    with torch.no_grad():
        assert torch.equal(y, layer(x))
    monkeypatch.setenv("UNSLOTH_FLOAT8_WEIGHT_CACHE", "1")
    model.eval()
    with torch.no_grad():
        model(x)
    assert all(cache._ENTRY not in m.__dict__ for m in model)
    model.train()
    compiled = torch.compile(model, fullgraph = True)
    compiled(x.requires_grad_()).float().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_moving_the_model_releases_the_cache(monkeypatch):
    from unsloth.models import _float8_weight_cache as cache

    monkeypatch.setenv("UNSLOTH_FLOAT8_WEIGHT_CACHE", "1")
    model = _mlp()
    f8t.convert_model_to_float8_training(model, _config(), size_filter = False)
    _train(model, 2, False)
    assert cache._ENTRY in model[0].__dict__
    held = cache.float8_weight_cache_stats()["bytes"]
    mine = sum(cache._nbytes(m.__dict__[cache._ENTRY]) for m in model if cache._ENTRY in m.__dict__)
    model.cpu()
    assert all(cache._ENTRY not in m.__dict__ for m in model)
    assert cache.float8_weight_cache_stats()["bytes"] == held - mine


def _convert(model, monkeypatch, mode):
    monkeypatch.setenv("UNSLOTH_FLOAT8_WEIGHT_CACHE", mode)
    f8t.convert_model_to_float8_training(model, _config(), size_filter = False)
    return model


def _run(
    model,
    optimizer,
    steps,
    arm = None,
    ga = GA,
):
    gen = torch.Generator(device = "cuda").manual_seed(1)
    out = []
    for _ in range(steps):
        for _ in range(ga):
            x = torch.randn(4, 64, 256, device = "cuda", dtype = torch.bfloat16, generator = gen)
            with torch.no_grad():
                model(x)
            loss = model(x).float().square().mean() / ga
            if arm is None:
                loss.backward()
            else:
                with arm():
                    loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none = True)
        out.append([p.detach().clone() for p in model.parameters()])
    return out


@pytest.mark.skipif(importlib.util.find_spec("bitsandbytes") is None, reason = "require bitsandbytes")
def test_bitsandbytes_adamw8bit_updates_are_seen(monkeypatch):
    """bitsandbytes' 8-bit AdamW writes weights without a version bump; the step count still invalidates the cache."""
    import bitsandbytes as bnb
    from unsloth.models import _float8_weight_cache as cache

    reference = _mlp()
    cached = copy.deepcopy(reference)
    _convert(reference, monkeypatch, "0")
    want = _run(reference, bnb.optim.AdamW8bit(reference.parameters(), lr = 1e-2), 4)
    _convert(cached, monkeypatch, "1")
    monkeypatch.setitem(cache._STATE, "steps", 0)
    hits = cache.STATS["hits"]
    got = _run(cached, bnb.optim.AdamW8bit(cached.parameters(), lr = 1e-2), 4)
    assert cache.STATS["hits"] > hits
    assert not all(torch.equal(a, b) for a, b in zip(want[0], want[-1]))
    for step, (w, g) in enumerate(zip(want, got)):
        assert all(torch.equal(a, b) for a, b in zip(w, g)), step


def test_in_backward_optimizer_is_never_cached(monkeypatch):
    """Hooked weights (in-backward optimizers) keep torchao's cast: nothing written in backward is read stale."""
    from unsloth.models import _float8_weight_cache as cache
    from unsloth.optimizers import auto_fit as af

    reference = _mlp()
    cached = copy.deepcopy(reference)
    _convert(reference, monkeypatch, "0")
    opt = af.InBackwardOptimizer(torch.optim.AdamW(reference.parameters(), lr = 1e-2), batch_bytes = 0)
    want = _run(reference, opt, 3, opt.armed, ga = 1)
    _convert(cached, monkeypatch, "1")
    monkeypatch.setitem(cache._STATE, "steps", 0)
    opt = af.InBackwardOptimizer(torch.optim.AdamW(cached.parameters(), lr = 1e-2), batch_bytes = 0)
    fills = cache.STATS["fills"]
    got = _run(cached, opt, 3, opt.armed, ga = 1)
    assert cache.STATS["fills"] == fills
    for step, (w, g) in enumerate(zip(want, got)):
        assert all(torch.equal(a, b) for a, b in zip(w, g)), step

    # Flip: if a hooked weight were cached, a rewrite in backward without a version bump would be read stale.
    model = _convert(_mlp(), monkeypatch, "1")
    layer = model[0]
    monkeypatch.setitem(cache._STATE, "steps", 5)
    x = torch.randn(4, 64, 256, device = "cuda", dtype = torch.bfloat16)

    def rewrite(p):
        p.data.mul_(0.5)

    layer.weight.register_post_accumulate_grad_hook(rewrite)
    layer(x).float().sum().backward()
    with torch.no_grad():
        y = layer(x)
    monkeypatch.setenv("UNSLOTH_FLOAT8_WEIGHT_CACHE", "0")
    with torch.no_grad():
        assert torch.equal(y, layer(x))


def test_off_under_torch_distributed(monkeypatch, tmp_path):
    import torch.distributed as dist
    from unsloth.models import _float8_weight_cache as cache

    model = _convert(_mlp(), monkeypatch, "1")
    monkeypatch.setitem(cache._STATE, "steps", 5)
    dist.init_process_group("gloo", init_method = f"file://{tmp_path}/pg", rank = 0, world_size = 1)
    try:
        fills = cache.STATS["fills"]
        _run(model, torch.optim.AdamW(model.parameters(), lr = 1e-2), 1)
        assert cache.STATS["fills"] == fills
    finally:
        dist.destroy_process_group()
