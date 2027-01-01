# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import gc
import inspect
import weakref

import pytest
import torch

from core.inference import diffusion_memory as dm
from core.inference import diffusion_pinned_arena as arena_mod


@pytest.fixture
def unpinned_slabs(monkeypatch):
    requests = []

    def alloc(nbytes):
        requests.append(nbytes)
        return torch.empty(nbytes, dtype = torch.uint8)

    monkeypatch.setattr(arena_mod, "_alloc_slab", alloc)
    return requests


def _weights():
    # Per-tensor pinning rounds 3072x12288 bf16 (72 MiB) up to 128 MiB.
    return [
        torch.zeros(3072, 12288, dtype = torch.bfloat16),
        torch.zeros(12288, 3072, dtype = torch.bfloat16),
        torch.zeros(3072, dtype = torch.bfloat16),
        torch.zeros(9216, 3072, dtype = torch.bfloat16),
        torch.zeros(7, dtype = torch.float32),
    ]


def test_estimate_matches_the_arena_it_replays(unpinned_slabs):
    weights = _weights() * 3
    payload = sum(w.numel() * w.element_size() for w in weights)
    assert arena_mod.packable_bytes(weights) == payload
    arena = arena_mod.PinnedArena(slab_bytes = 1 << 28, expected_bytes = payload)
    for w in weights:
        arena.pin(w)
    assert arena_mod.arena_reserved_bytes(weights, slab_bytes = 1 << 28) == arena.reserved_bytes
    per_tensor = sum(arena_mod._pow2_ceil(w.numel() * w.element_size()) for w in weights)
    assert arena.reserved_bytes < per_tensor
    assert arena.reserved_bytes < payload * 1.15
    assert all(n & (n - 1) == 0 for n in unpinned_slabs)  # the host allocator rounds no slab


def test_a_small_module_does_not_reserve_a_whole_slab(unpinned_slabs):
    weights = [torch.zeros(1000, 1000) for _ in range(9)]  # 36 MB, per-tensor 4 MiB each
    payload = arena_mod.packable_bytes(weights)
    arena = arena_mod.PinnedArena(expected_bytes = payload)
    for w in weights:
        arena.pin(w)
    assert payload <= arena.reserved_bytes <= payload * 1.25
    assert arena.reserved_bytes == arena_mod.arena_reserved_bytes(weights)
    assert (
        arena_mod.PinnedArena()._take(16).untyped_storage().nbytes() == arena_mod.DEFAULT_SLAB_BYTES
    )


def test_estimate_prices_unpackable_tensors_per_tensor():
    t = torch.zeros(300, 500).t()  # not contiguous: the arena hands it to pin_memory()
    assert arena_mod.arena_reserved_bytes([t]) == arena_mod._pow2_ceil(t.numel() * 4)
    assert arena_mod.arena_reserved_bytes([torch.zeros(0)]) == 0


def test_tensors_off_the_host_and_the_card_are_priced_per_tensor():
    t = torch.empty(300, 500, device = "meta")
    assert arena_mod.packable_bytes([t]) == 0
    assert arena_mod.arena_reserved_bytes([t]) == arena_mod._pow2_ceil(t.numel() * 4)


def test_module_pin_mib_follows_the_kill_switch(monkeypatch):
    net = torch.nn.Sequential(*(torch.nn.Linear(3072, 3000, bias = False) for _ in range(8)))
    per_tensor = dm._module_host_mib(net)
    packed = dm._module_pin_mib(net)
    payload_mib = sum(p.numel() * p.element_size() for p in net.parameters()) / 2**20
    assert payload_mib <= packed < per_tensor
    monkeypatch.setenv(arena_mod.PIN_ARENA_ENV, "0")
    assert dm._module_pin_mib(net) == per_tensor


def _recording_apply(calls):
    from diffusers.hooks import group_offloading as go
    def apply(module, **kwargs):
        calls.append(kwargs)
        module._copies = {
            p: go.ModuleGroup._to_cpu(p, kwargs.get("low_cpu_mem_usage", False))
            for p in module.parameters()
        }

    return apply


@pytest.mark.parametrize(
    "kwargs, packed",
    [
        ({"use_stream": True, "low_cpu_mem_usage": False}, True),
        ({"use_stream": True}, True),  # diffusers' default pins up front
        ({"use_stream": True, "low_cpu_mem_usage": True}, False),
        ({"use_stream": False, "low_cpu_mem_usage": False}, False),
    ],
)
def test_packed_apply_packs_only_an_up_front_pin(monkeypatch, unpinned_slabs, kwargs, packed):
    pytest.importorskip("diffusers.hooks.group_offloading")
    from diffusers.hooks import group_offloading as go

    stock = go.ModuleGroup.__dict__["_to_cpu"]
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda *a, **k: True)
    if not packed:
        # Stub the stock pin so no CUDA is needed.
        monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self.clone())
    calls = []
    net = torch.nn.Linear(64, 32)
    dm._apply_group_offloading_packed(_recording_apply(calls), net, dict(kwargs))
    assert calls == [kwargs]
    assert go.ModuleGroup.__dict__["_to_cpu"] is stock
    if packed:
        payload = sum(p.numel() * p.element_size() for p in net.parameters())
        assert net._unsloth_pin_arena_bytes[0] == payload
        for p, copy in net._copies.items():
            assert p.data_ptr() == copy.data_ptr()
    else:
        assert not hasattr(net, "_unsloth_pin_arena_bytes")
        assert not unpinned_slabs


@pytest.mark.parametrize("text", ["HIP error: out of memory", "HIP error: hipErrorOutOfMemory"])
def test_a_lock_refused_half_way_leaves_the_rest_in_ordinary_ram(monkeypatch, text):
    pytest.importorskip("diffusers.hooks.group_offloading")
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda *a, **k: True)
    slabs = []

    def alloc(nbytes):
        if slabs:
            raise RuntimeError(text)
        slabs.append(nbytes)
        return torch.empty(nbytes, dtype = torch.uint8)

    def refuse(self, *args):
        raise RuntimeError(text)

    monkeypatch.setattr(arena_mod, "_alloc_slab", alloc)
    monkeypatch.setattr(torch.Tensor, "pin_memory", refuse)
    net = torch.nn.Sequential(*(torch.nn.Linear(300, 500, bias = False) for _ in range(5)))
    before = [(lin.weight.data_ptr(), lin.weight.detach().clone()) for lin in net]
    dm._apply_group_offloading_packed(
        _recording_apply([]), net, {"use_stream": True, "low_cpu_mem_usage": False}
    )
    moved = [lin.weight.data_ptr() != ptr for lin, (ptr, _w) in zip(net, before)]
    assert moved[0] and not moved[-1]
    assert all(torch.equal(lin.weight, w) for lin, (_ptr, w) in zip(net, before))


def test_packed_apply_respects_integrated_gpus(monkeypatch, unpinned_slabs):
    pytest.importorskip("diffusers.hooks.group_offloading")
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda *a, **k: False)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self.clone())
    calls = []
    net = torch.nn.Linear(16, 16)
    dm._apply_group_offloading_packed(
        _recording_apply(calls), net, {"use_stream": True, "low_cpu_mem_usage": False}
    )
    assert not unpinned_slabs
    assert not hasattr(net, "_unsloth_pin_arena_bytes")


class _OnCard(torch.Tensor):
    """A weight that reports the card; its values are readable here."""

    device = property(lambda self: torch.device("cuda", 0))


def test_weights_that_already_sit_on_the_card_go_into_the_slabs(monkeypatch, unpinned_slabs):
    """An edit hooks a model that is whole on the card: each weight used to be pinned on its own, rounded up."""
    pytest.importorskip("diffusers.hooks.group_offloading")
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda *a, **k: True)
    alone = []

    def pin_alone(self):
        alone.append(arena_mod._pow2_ceil(self.numel() * self.element_size()))
        return torch.empty(self.shape, dtype = self.dtype)

    monkeypatch.setattr(torch.Tensor, "pin_memory", pin_alone)
    net = torch.nn.Sequential(*(torch.nn.Linear(300, 500, bias = False) for _ in range(5)))
    for lin in net:
        card = lin.weight.detach().clone().as_subclass(_OnCard)
        lin.weight = torch.nn.Parameter(card)
    before = [lin.weight.data_ptr() for lin in net]
    dm._apply_group_offloading_packed(
        _recording_apply([]), net, {"use_stream": True, "low_cpu_mem_usage": False}
    )
    assert alone == []
    payload = sum(p.numel() * p.element_size() for p in net.parameters())
    assert net._unsloth_pin_arena_bytes[0] == payload
    assert sum(unpinned_slabs) < len(net) << 20  # what the pins one by one take
    for p, copy in net._copies.items():
        assert type(copy) is torch.Tensor and not copy.requires_grad
        assert torch.equal(copy, p.as_subclass(torch.Tensor))
    assert [lin.weight.data_ptr() for lin in net] == before  # still on the card
    assert dm._module_pin_mib(net) < sum(
        arena_mod._pow2_ceil(p.numel() * p.element_size()) for p in net.parameters()
    ) / (1 << 20)


def test_a_stop_during_the_copy_from_the_card_frees_the_slabs(monkeypatch):
    go = pytest.importorskip("diffusers.hooks.group_offloading")
    from core.inference.diffusion_load_stop import load_stop_scope

    monkeypatch.setattr(dm, "host_pinning_allowed", lambda *a, **k: True)
    stock = go.ModuleGroup.__dict__["_to_cpu"]
    slabs, checks = [], []

    def alloc(nbytes):
        slab = torch.empty(nbytes, dtype = torch.uint8)
        slabs.append(weakref.ref(slab))
        return slab

    def check():
        checks.append(1)
        if len(checks) == 3:
            raise RuntimeError("stopped")

    monkeypatch.setattr(arena_mod, "_alloc_slab", alloc)
    net = torch.nn.Sequential(*(torch.nn.Linear(64, 64, bias = False) for _ in range(5)))
    for lin in net:
        lin.weight = torch.nn.Parameter(lin.weight.detach().as_subclass(_OnCard))
    with load_stop_scope(check), pytest.raises(RuntimeError, match = "stopped") as stop:
        dm._apply_group_offloading_packed(
            _recording_apply([]), net, {"use_stream": True, "low_cpu_mem_usage": False}
        )
    del stop
    gc.collect()
    assert len(checks) == 3 and slabs and all(ref() is None for ref in slabs)
    assert go.ModuleGroup.__dict__["_to_cpu"] is stock


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA card")
def test_a_model_on_the_card_streams_the_same_bits_from_its_slabs(monkeypatch):
    from diffusers.hooks import apply_group_offloading

    monkeypatch.setattr(dm, "host_pinning_allowed", lambda *a, **k: True)
    torch.manual_seed(0)
    net = torch.nn.Sequential(*(torch.nn.Linear(256, 256) for _ in range(6))).cuda()
    x = torch.randn(2, 256, device = "cuda")
    want = net(x)
    dm._apply_group_offloading_packed(
        apply_group_offloading,
        net,
        {
            "onload_device": torch.device("cuda"),
            "offload_device": torch.device("cpu"),
            "offload_type": "leaf_level",
            "use_stream": True,
            "record_stream": True,
            "low_cpu_mem_usage": False,
        },
    )
    assert net._unsloth_pin_arena_bytes[0] == sum(p.nbytes for p in net.parameters())
    assert all(torch.equal(net(x), want) for _ in range(2))


def test_every_up_front_group_offload_apply_goes_through_the_arena():
    sources = {
        name: inspect.getsource(getattr(dm, name))
        for name in (
            "_apply_group_offload",
            "_apply_streaming_offload",
            "stream_text_encoders_onto",
        )
    }
    for name, src in sources.items():
        assert "_apply_group_offloading_packed(" in src, name
        assert "_streamed_pin_plan(" in src, name
        plan = src[src.index("_streamed_pin_plan(") :][:400]
        assert "_module_host_mib(m)" not in plan, name
    from core.inference import diffusion as d

    assert "_apply_group_offloading_packed(" in inspect.getsource(d._offload_controlnet_module)


@pytest.mark.parametrize(
    "cap_kib, packed",
    [(0, ()), (512, (1, 2)), (900, (1, 2, 5)), (1024, (1, 2, 4, 5))],
)
def test_klein_stream_pins_prefer_both_streams_then_decode_restore(unpinned_slabs, cap_kib, packed):
    go = pytest.importorskip("diffusers.hooks.group_offloading")
    x = torch.randn(2, 256)
    groups = []
    for resident in (True, False, False, True, True, False):
        layer = torch.nn.Linear(256, 256, bias = False)
        group = go.ModuleGroup(
            [layer],
            torch.device("cpu"),
            torch.device("cpu"),
            layer,
            stream = object(),
            record_stream = True,
            low_cpu_mem_usage = True,
        )
        group._unsloth_resident = resident
        if resident:
            layer.weight.data = layer.weight.detach().clone()
        groups.append(group)

    def pointers(g):
        param, src = next(iter(g.cpu_param_dict.items()))
        return param.data_ptr(), src.data_ptr()

    expected = [g.modules[0](x).detach() for g in groups]
    before = [pointers(g) for g in groups]
    dm._pin_rocm_klein_groups(groups[:3], groups[3:], cap_kib << 10)
    assert sum(unpinned_slabs) <= cap_kib << 10
    for i, g in enumerate(groups):
        live, host = pointers(g)
        assert (host != before[i][1]) == (i in packed)
        assert live == (before[i][0] if g._unsloth_resident else host)
        g.offload_()
        assert pointers(g) == (host, host)
        assert torch.equal(g.modules[0](x), expected[i])


def test_klein_stream_pins_scope(monkeypatch):
    from types import SimpleNamespace
    from core.inference import rocm_bf16

    dit = type("Flux2Transformer2DModel", (torch.nn.Module,), {"inner_dim": 3072})()
    enc = type("Qwen3ForCausalLM", (torch.nn.Module,), {"dtype": torch.bfloat16})()
    pipe = SimpleNamespace(transformer = dit, text_encoder = enc)
    device = torch.device("cuda:2")
    monkeypatch.setattr(dm.sys, "platform", "linux")
    monkeypatch.setattr(dm, "is_rocm_torch", lambda _: True)
    monkeypatch.setattr(dm, "_denoiser_is_dense_bf16", lambda _: True)
    monkeypatch.setattr(
        rocm_bf16, "_device_gfx_arch", lambda _, i: "gfx1200" if i == 2 else "gfx1151"
    )
    assert dm._rocm_klein_stream_pins(pipe, device)
    assert not dm._rocm_klein_stream_pins(pipe, torch.device("cuda:0"))
    monkeypatch.setenv("UNSLOTH_ROCM_KLEIN_STREAM_PINS", "0")
    assert not dm._rocm_klein_stream_pins(pipe, device)
