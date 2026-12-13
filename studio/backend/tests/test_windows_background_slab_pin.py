# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Native Windows background pins pack into power-of-two slabs instead of one rounded torch pin per tensor (CPU)."""

import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_memory as mem
import core.inference.diffusion_pinned_arena as arena_mod


def _pow2(n):
    return 1 << max(0, (int(n) - 1).bit_length())


class _Pins:
    """Counts host bytes the pinned allocator would hand out: per-tensor pins round up, slabs are powers of two."""

    def __init__(self, monkeypatch):
        self.per_tensor = 0
        self.per_tensor_calls = 0
        self.slabs = 0
        pins = self

        def _pin_memory(t, *a, **k):
            pins.per_tensor += _pow2(t.numel() * t.element_size())
            pins.per_tensor_calls += 1
            return t.clone()

        def _alloc_slab(nbytes):
            assert nbytes == _pow2(nbytes)
            pins.slabs += nbytes
            return torch.empty(nbytes, dtype = torch.uint8)

        monkeypatch.setattr(torch.Tensor, "pin_memory", _pin_memory)
        monkeypatch.setattr(arena_mod, "_alloc_slab", _alloc_slab)

    @property
    def total(self):
        return self.per_tensor + self.slabs


def _groups(n_groups = 4):
    # Wan-like block shapes: 3 x (3072 x 3072) + 2 x (3072 x 1000) bf16 + a bias; per-tensor pow2 wastes ~60%
    torch.manual_seed(0)
    groups, params = [], []
    for _ in range(n_groups):
        cpu = {}
        for shape in (
            (3072, 3072),
            (3072, 3072),
            (3072, 3072),
            (3072, 1000),
            (1000, 3072),
            (3072,),
        ):
            p = torch.nn.Parameter(torch.randn(shape).to(torch.bfloat16), requires_grad = False)
            cpu[p] = p.data
            params.append(p)
        groups.append(types.SimpleNamespace(cpu_param_dict = cpu))
    return groups, params


def _payload(params):
    return sum(p.numel() * p.element_size() for p in params)


def _pin(
    monkeypatch,
    platform,
    env = None,
):
    monkeypatch.setattr(mem.sys, "platform", platform)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_BACKGROUND_PIN_SLABS", raising = False)
    if env is not None:
        monkeypatch.setenv(env[0], env[1])
    monkeypatch.setattr(mem, "_bump_placement_epoch", lambda: None)
    pins = _Pins(monkeypatch)
    groups, params = _groups()
    before = [p.detach().clone() for p in params]
    pinner = mem._GroupPinner(
        types.SimpleNamespace(), groups, torch.device("cpu"), None, fast = False
    )
    pinner._run()
    return pins, groups, params, before, pinner


def test_windows_background_pin_takes_about_the_weight_bytes(monkeypatch):
    pins, groups, params, before, pinner = _pin(monkeypatch, "win32")
    payload = _payload(params)
    assert pins.per_tensor_calls == 0
    # slabs: the tail shrinks to the largest power of two under what is left, so waste stays a few percent
    assert pins.total <= payload * 1.05, (pins.total, payload)
    assert pinner.pinned == payload


def test_windows_background_pin_keeps_every_value_and_repoints_the_parameters(monkeypatch):
    pins, groups, params, before, _ = _pin(monkeypatch, "win32")
    for g in groups:
        for p, host in g.cpu_param_dict.items():
            assert p.data_ptr() == host.data_ptr()
    for p, b in zip(params, before):
        assert torch.equal(p.detach(), b)


def test_the_kill_switch_restores_one_pin_per_tensor(monkeypatch):
    pins, _, params, before, pinner = _pin(
        monkeypatch, "win32", ("UNSLOTH_DIFFUSION_BACKGROUND_PIN_SLABS", "0")
    )
    assert pins.slabs == 0 and pins.per_tensor_calls == len(params)
    assert pinner.arena is None
    for p, b in zip(params, before):
        assert torch.equal(p.detach(), b)


def test_the_pin_arena_switch_also_restores_per_tensor_pins(monkeypatch):
    pins, _, params, _, _ = _pin(monkeypatch, "win32", (arena_mod.PIN_ARENA_ENV, "0"))
    assert pins.slabs == 0 and pins.per_tensor_calls == len(params)


def test_linux_non_registered_background_pins_are_unchanged(monkeypatch):
    pins, _, params, _, _ = _pin(monkeypatch, "linux")
    assert pins.slabs == 0 and pins.per_tensor_calls == len(params)


def test_a_tensor_subclass_keeps_its_own_pin(monkeypatch):
    class Sub(torch.Tensor):
        pass

    monkeypatch.setattr(mem.sys, "platform", "win32")
    monkeypatch.setattr(mem, "_bump_placement_epoch", lambda: None)
    monkeypatch.setattr(mem, "_gguf_parameter_class", lambda: Sub)
    pins = _Pins(monkeypatch)
    plain = torch.nn.Parameter(torch.randn(256, 256), requires_grad = False)
    sub = torch.randn(300, 300).as_subclass(Sub)
    key = torch.nn.Parameter(torch.empty(0), requires_grad = False)
    group = types.SimpleNamespace(cpu_param_dict = {plain: plain.data, key: sub})
    pinner = mem._GroupPinner(
        types.SimpleNamespace(), [group], torch.device("cpu"), None, fast = False
    )
    pinner._run()
    assert pins.per_tensor_calls == 1
    assert pins.slabs == 256 * 256 * 4
    assert group.cpu_param_dict[plain].data_ptr() == plain.data_ptr()


def _tied_net():
    # 3 x 18 MiB linears plus an embedding tied into two submodules (UMT5's shared / embed_tokens): 6 + 2 x 16 MiB
    net = torch.nn.Module()
    net.lins = torch.nn.ModuleList(torch.nn.Linear(3072, 3072, bias = False) for _ in range(3))
    net.shared = torch.nn.Embedding(4096, 2048)
    net.embed = torch.nn.Embedding(4096, 2048)
    net.embed.weight = net.shared.weight
    return net.to(torch.bfloat16)


def test_a_windows_deferred_pin_is_priced_at_slab_bytes(monkeypatch):
    net = _tied_net()
    monkeypatch.setattr(mem.sys, "platform", "win32")
    slab = mem._deferred_pin_mib(net)
    # 3 x 18 + 2 x 16 = 86 MiB of copies the groups make, packed into a 64 and a 32 MiB slab
    assert slab == 96, slab
    assert slab < mem._module_host_mib(net)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_BACKGROUND_PIN_SLABS", "0")
    assert mem._deferred_pin_mib(net) == mem._module_host_mib(net)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_BACKGROUND_PIN_SLABS")
    monkeypatch.setattr(mem.sys, "platform", "linux")
    assert mem._deferred_pin_mib(net) == mem._module_host_mib(net)


def test_a_tied_weight_is_priced_once_per_owning_submodule(monkeypatch):
    net = _tied_net()
    monkeypatch.setattr(mem.sys, "platform", "win32")
    untied = _tied_net()
    untied.embed.weight = torch.nn.Parameter(untied.shared.weight.detach().clone())
    assert mem._deferred_pin_mib(net) == mem._deferred_pin_mib(untied)


def test_a_gguf_weight_is_priced_at_its_own_power_of_two_pin(monkeypatch):
    class FakeGGUF(torch.nn.Parameter):
        pass

    net = torch.nn.Module()
    net.lin = torch.nn.Linear(3072, 3072, bias = False).to(torch.bfloat16)
    net.q = torch.nn.Module()
    net.q.weight = FakeGGUF(torch.zeros(9 << 20, dtype = torch.uint8), requires_grad = False)
    monkeypatch.setattr(mem.sys, "platform", "win32")
    monkeypatch.setattr(mem, "_gguf_parameter_class", lambda: FakeGGUF)
    # the 18 MiB linear packs into a 32 MiB slab; the 9 MiB GGUF weight pins alone at 16 MiB
    assert mem._deferred_pin_mib(net) == 32 + 16


def test_the_video_pin_plan_reads_the_slab_price_on_windows(monkeypatch):
    # 7000 + 8000 MiB priced per tensor misses a 13000 MiB budget; packed (4400 + 5000) every module pins
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from test_diffusion_memory import _background_pin_calls

    monkeypatch.setattr(mem.sys, "platform", "win32")
    monkeypatch.setattr(mem, "_deferred_pin_mib", lambda m: packed.get(getattr(m, "name", ""), 0))
    sizes = {"transformer": 7000, "text_encoder": 8000, "text_encoder_2": 500}
    packed = {"transformer": 4400, "text_encoder": 5000, "text_encoder_2": 400}
    usage, deferred = _background_pin_calls(
        monkeypatch, sizes, 13_000, stream_text_encoders = True, background_pin = True
    )
    assert deferred == ["transformer", "text_encoder", "text_encoder_2"], (usage, deferred)
