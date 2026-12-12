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


def _gguf_groups(n = 6):
    """Wan-like GGUF blocks: a Q4_K and a Q8_0 projection of random bytes plus a plain bf16 norm per group."""
    q = pytest.importorskip("gguf").GGMLQuantizationType
    cls = pytest.importorskip("diffusers.quantizers.gguf.utils").GGUFParameter
    g = torch.Generator().manual_seed(0)
    groups, weights = [], []
    for _ in range(n):
        cpu = {}
        for quant, cols in ((q.Q4_K, 144 * 12), (q.Q8_0, 34 * 96)):
            raw = torch.randint(0, 256, (384, cols), dtype = torch.uint8, generator = g)
            w = cls(raw, requires_grad = False, quant_type = quant)
            cpu[w] = w.data
            weights.append(w)
        norm = torch.nn.Parameter(
            torch.randn(3072, generator = g).to(torch.bfloat16), requires_grad = False
        )
        cpu[norm] = norm.data
        groups.append(types.SimpleNamespace(cpu_param_dict = cpu))
    return groups, weights, cls


def _run_gguf_pin(monkeypatch, platform, env):
    groups, weights, cls = _gguf_groups()
    before = {
        id(w): (w.as_tensor().clone(), w.quant_type, tuple(w.quant_shape), tuple(w.shape))
        for w in weights
    }
    monkeypatch.setattr(mem.sys, "platform", platform)
    monkeypatch.delenv(mem.BACKGROUND_PIN_SLABS_ENV, raising = False)
    monkeypatch.delenv(arena_mod.PIN_ARENA_ENV, raising = False)
    if env is None:
        monkeypatch.delenv(mem.BACKGROUND_GGUF_SLABS_ENV, raising = False)
    else:
        monkeypatch.setenv(mem.BACKGROUND_GGUF_SLABS_ENV, env)
    monkeypatch.setattr(mem, "_bump_placement_epoch", lambda: None)
    pins = _Pins(monkeypatch)
    worker = mem._GroupPinner(None, groups, torch.device("cpu"))
    worker._run()
    return groups, weights, cls, before, pins, worker


@pytest.mark.parametrize("env", [None, "1"])
def test_windows_gguf_background_pins_pack_bytes_and_keep_quant_metadata(monkeypatch, env):
    from diffusers.quantizers.gguf.utils import dequantize_gguf_tensor

    groups, weights, cls, before, pins, worker = _run_gguf_pin(monkeypatch, "win32", env)
    payload = sum(w.nbytes for w in weights)
    assert worker.gguf_arena is not None
    assert worker.pinned == payload + 6 * 3072 * 2
    per_weight = sum(_pow2(w.nbytes) for w in weights)
    assert worker.gguf_arena.reserved_bytes < per_weight
    # The bf16 norms pack into the plain slabs: no per-tensor torch pin at all.
    assert pins.per_tensor_calls == 0
    offsets = []
    for group in groups:
        for w in [t for t in group.cpu_param_dict if type(t) is cls]:
            host = group.cpu_param_dict[w]
            raw, quant, quant_shape, shape = before[id(w)]
            assert type(host) is cls
            assert (
                host.quant_type == quant
                and tuple(host.quant_shape) == quant_shape
                and tuple(host.shape) == shape
            )
            assert host.dtype == torch.uint8 and not host.requires_grad
            assert torch.equal(host.as_tensor(), raw)
            # The module weight now reads the slab view, and dequant reads exactly the original blocks.
            assert w.data_ptr() == host.data_ptr()
            ref = dequantize_gguf_tensor(cls(raw.clone(), requires_grad = False, quant_type = quant))
            got = dequantize_gguf_tensor(w)
            assert got.shape == ref.shape and torch.equal(
                got.view(torch.uint8), ref.view(torch.uint8)
            )
            offsets.append(host.storage_offset())
    assert any(o > 0 for o in offsets)  # packed views, not one allocation per weight


def test_windows_gguf_slabs_off_switch_restores_per_weight_pins(monkeypatch):
    groups, weights, cls, before, pins, worker = _run_gguf_pin(monkeypatch, "win32", "0")
    assert worker.gguf_arena is None
    assert pins.per_tensor_calls == len(weights)
    assert pins.per_tensor == sum(_pow2(w.nbytes) for w in weights)
    for group in groups:
        for w in [t for t in group.cpu_param_dict if type(t) is cls]:
            host = group.cpu_param_dict[w]
            assert host.quant_type == before[id(w)][1] and torch.equal(
                host.as_tensor(), before[id(w)][0]
            )


def test_gguf_pins_off_windows_stay_per_tensor(monkeypatch):
    groups, weights, cls, before, pins, worker = _run_gguf_pin(monkeypatch, "linux", None)
    assert worker.arena is None and worker.gguf_arena is None
    assert pins.slabs == 0
    assert pins.per_tensor_calls == len(weights) + len(groups)


def test_windows_gguf_slabs_need_a_saving(monkeypatch):
    groups, weights, cls = _gguf_groups()
    monkeypatch.setattr(mem.sys, "platform", "win32")
    monkeypatch.delenv(mem.BACKGROUND_GGUF_SLABS_ENV, raising = False)
    one = types.SimpleNamespace(cpu_param_dict = {weights[0]: weights[0].data})
    assert mem._background_gguf_arena([one]) is None  # a single weight: nothing to pack
    assert mem._background_gguf_arena(groups) is not None
    groups[0].cpu_param_dict[weights[1]].quant_type = None
    assert mem._background_gguf_arena(groups) is None  # unknown quant: keep the stock pin
