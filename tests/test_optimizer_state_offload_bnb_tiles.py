# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""bitsandbytes 32-bit state (the nn.Embedding override under 8-bit optimizers) steps in element ranges."""

import importlib.util
import os

import pytest
import torch
from real_accelerator import has_real_cuda

bnb = pytest.importorskip("bitsandbytes")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
needs_cuda = pytest.mark.skipif(not has_real_cuda(), reason = "needs CUDA")

# Under the 16 MiB fp32 Lion state and the 32 MiB AdamW state of the 8192 x 512 embedding.
_CAP = 8 << 20


def _module():
    path = os.path.join(_ROOT, "unsloth", "optimizers", "state_offload.py")
    spec = importlib.util.spec_from_file_location("_unsloth_state_offload_bnb_tiles", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Model(torch.nn.Module):
    # Overridden embedding first (tiled), an 8-bit Linear, then a second overridden embedding whose
    # (group, position) override shifts once ranges take the first one's place.
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(8192, 512)
        self.proj = torch.nn.Linear(512, 512)
        self.extra = torch.nn.Embedding(64, 512)
        self.head = torch.nn.Linear(512, 256)

    def forward(self, x):
        h = self.embed(x) + self.extra(x % 64)
        return self.head(torch.nn.functional.gelu(self.proj(h)))


@pytest.fixture(autouse = True)
def _fresh_manager():
    manager = bnb.optim.GlobalOptimManager.get_instance()
    manager.initialize()
    yield
    manager.initialize()


def _override(model):
    manager = bnb.optim.GlobalOptimManager.get_instance()
    for module in model.modules():
        if isinstance(module, torch.nn.Embedding):
            manager.register_module_override(module, "weight", {"optim_bits": 32})


def _make(cls, device):
    torch.manual_seed(0)
    model = _Model().to(device)
    _override(model)
    return model, cls(model.parameters(), lr = 1e-3, weight_decay = 0.01, optim_bits = 8)


def _batches(steps):
    g = torch.Generator(device = "cuda").manual_seed(1)
    return [torch.randint(0, 8192, (8, 64), device = "cuda", generator = g) for _ in range(steps)]


def _run(
    cls,
    offload,
    steps = 4,
):
    model, optimizer = _make(cls, "cuda")
    offloader = _module().offload_optimizer_state(optimizer, chunk_bytes = _CAP) if offload else None
    peaks = []
    for x in _batches(steps):
        model(x).float().pow(2).mean().backward()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        optimizer.step()
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() - before)
        optimizer.zero_grad(set_to_none = True)
    return model, optimizer, offloader, peaks


def _state(optimizer, model):
    out = []
    for p in model.parameters():
        for key, value in sorted(optimizer.state[p].items()):
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().clone()
            out.append((key, value))
    return out


# How transformers builds adamw_8bit (and lion_8bit): the base classes with optim_bits = 8.
_CLASSES = [bnb.optim.AdamW, bnb.optim.Lion]


@needs_cuda
@pytest.mark.parametrize("overlap", ["1", "0"])
@pytest.mark.parametrize("cls", _CLASSES)
def test_ranges_match_the_unoffloaded_step(monkeypatch, cls, overlap):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_OVERLAP", overlap)
    ref, ref_opt, _, _ = _run(cls, offload = False)
    got, got_opt, offloader, peaks = _run(cls, offload = True)
    assert offloader.tiled_steps == 4
    for a, b in zip(ref.parameters(), got.parameters()):
        assert torch.equal(a, b)
    sa, sb = _state(ref_opt, ref), _state(got_opt, got)
    assert [k for k, _ in sa] == [k for k, _ in sb]
    for (_, a), (_, b) in zip(sa, sb):
        assert torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b
    # The overrides survive the ranges: both embeddings fp32, the Linear weights 8-bit.
    assert got_opt.state[got.embed.weight]["state1"].dtype == torch.float32
    assert got_opt.state[got.extra.weight]["state1"].dtype == torch.float32
    assert got_opt.state[got.proj.weight]["state1"].dtype == torch.uint8
    assert got_opt.state[got.embed.weight]["step"] == 4
    assert set(got_opt.state) == set(got.parameters())
    assert all(e[0] in set(got.parameters()) for e in offloader.buffers)
    assert all(
        v.device.type == "cpu"
        for s in got_opt.state.values()
        for v in s.values()
        if isinstance(v, torch.Tensor) and v.numel() > 256
    )
    # 16-32 MiB of fp32 embedding state, staged no more than the cap at a time.
    assert max(peaks) <= _CAP + (8 << 20), [p >> 20 for p in peaks]
    assert offloader.saved_overrides is None


@needs_cuda
def test_kill_switch_stages_the_weight_whole(monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_TILE", "0")
    _, _, offloader, peaks = _run(bnb.optim.AdamW, offload = True)
    assert offloader.tiled_steps == 0
    assert max(peaks) >= 32 << 20


@needs_cuda
def test_resume_mid_training_matches_an_uninterrupted_run(monkeypatch):
    module = _module()
    ref, ref_opt, _, _ = _run(bnb.optim.AdamW, offload = False)
    batches = _batches(4)

    def train(model, optimizer, xs):
        for x in xs:
            model(x).float().pow(2).mean().backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none = True)

    model, optimizer = _make(bnb.optim.AdamW, "cuda")
    first = module.offload_optimizer_state(optimizer, chunk_bytes = _CAP)
    train(model, optimizer, batches[:2])
    assert first.tiled_steps == 2
    saved = optimizer.state_dict()
    weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    del model, optimizer, first
    bnb.optim.GlobalOptimManager.get_instance().initialize()

    resumed, optimizer = _make(bnb.optim.AdamW, "cuda")
    resumed.load_state_dict(weights)
    second = module.offload_optimizer_state(optimizer, chunk_bytes = _CAP)
    optimizer.load_state_dict(saved)
    train(resumed, optimizer, batches[2:])
    torch.cuda.synchronize()
    assert second.tiled_steps == 2
    for a, b in zip(ref.parameters(), resumed.parameters()):
        assert torch.equal(a, b)


def test_eligibility_on_cpu():
    module = _module()
    _, adamw = _make(bnb.optim.AdamW, "cpu")
    assert module._tileable_optimizer(adamw)
    lamb = bnb.optim.LAMB8bit([torch.nn.Parameter(torch.zeros(8))], lr = 1e-3)
    assert not module._tileable_optimizer(lamb)
    if hasattr(bnb.optim, "AdEMAMix8bit"):
        ademamix = bnb.optim.AdEMAMix8bit([torch.nn.Parameter(torch.zeros(8))], lr = 1e-3)
        assert not module._tileable_optimizer(ademamix)
    adamw.check_overrides()
    p = adamw.param_groups[0]["params"][0]
    config = adamw.get_config(0, 0, adamw.param_groups[0])
    assert module._bnb_32bit_keys(adamw, p, config) == ["state1", "state2"]
    # Per-weight overrides that read a whole-weight norm keep the weight whole.
    assert module._bnb_32bit_keys(adamw, p, {**config, "percentile_clipping": 5}) is None
    assert module._bnb_32bit_keys(adamw, p, {**config, "max_unorm": 1.0}) is None
    big = adamw.param_groups[0]["params"][1]
    assert module._bnb_32bit_keys(adamw, big, adamw.get_config(0, 1, adamw.param_groups[0])) is None


def test_overrides_follow_the_ranges_and_come_back_on_cpu():
    module = _module()
    model, optimizer = _make(bnb.optim.AdamW, "cpu")
    optimizer.check_overrides()
    group = optimizer.param_groups[0]
    original = list(group["params"])
    bits = lambda: [
        optimizer.get_config(0, i, group)["optim_bits"] for i in range(len(group["params"]))
    ]
    before = bits()
    # embed.weight (32), proj.weight, proj.bias, extra.weight (32), head.weight, head.bias
    assert before == [32, 8, 8, 32, 8, 8]
    views = [model.embed.weight.detach().view(-1)[a : a + 1024] for a in range(0, 3072, 1024)]
    standins = {model.embed.weight: (views, {})}
    offloader = module._StateOffloader(optimizer, chunk_bytes = 1)
    saved = [(group, original)]
    group["params"] = views + original[1:]
    offloader._remap_bnb_overrides(optimizer, standins, saved)
    assert bits() == [32, 32, 32, 8, 8, 32, 8, 8]
    offloader._tile_out(optimizer, {}, saved)
    assert group["params"] == original
    assert bits() == before
    manager = bnb.optim.GlobalOptimManager.get_instance()
    assert all(id(v) not in manager.pid2config for v in views)
