# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""A denoiser that stays whole on the card is not page-locked during the load, only what later leaves the card."""

import contextlib
import functools
import types

import pytest

torch = pytest.importorskip("torch")
with contextlib.suppress(Exception):
    import torchao.quantization  # noqa: F401 - before _env says Linux: its import asks the platform

from core.inference import diffusion_fast_load as fast_load
from core.inference import diffusion_memory as dm
from core.inference import diffusion_offload_prefetch as op
from core.inference import diffusion_pinned_arena as pinned_arena

PATHS = ("streaming", "group")


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for name in (
        dm.WHOLE_DENOISER_UNLOCKED_ENV,
        dm.STAGED_TORCHAO_STREAM_ENV,
        dm.PARTIAL_DENOISER_PIN_ENV,
        dm.GROUP_OFFLOAD_PIN_ENV,
        dm.LATE_DENOISER_PIN_ENV,
        dm.STREAMING_PREFETCH_ENV,
        op.ASYNC_PREFETCH_ENV,
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(dm.sys, "platform", "linux")
    monkeypatch.setattr(dm, "_is_wsl2", lambda: False)
    monkeypatch.setattr(dm, "_is_wsl2_nvidia", lambda: False)
    monkeypatch.setattr(dm, "is_rocm_torch", lambda torch: False)
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda device = None: True)
    monkeypatch.setattr(dm, "_fast_pin_supported", lambda device = None: True)
    monkeypatch.setattr(dm, "trim_host_heap_after_load", lambda logger = None: True)
    monkeypatch.setattr(dm, "wsl2_pin_headroom", contextlib.nullcontext)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)


class _Block(torch.nn.Module):
    """Just over 1 MiB."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(1030, 520).to(torch.bfloat16))

    def forward(self, x):
        return x


class _Net(torch.nn.Module):
    def __init__(self, blocks = 4):
        super().__init__()
        self.head = torch.nn.Parameter(torch.randn(64, 64))
        self.blocks = torch.nn.ModuleList(_Block() for _ in range(blocks))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def _int8(net):
    quant = pytest.importorskip("torchao.quantization")
    net.blocks = torch.nn.ModuleList(
        torch.nn.Linear(1030, 1030, bias = False).to(torch.bfloat16) for _ in net.blocks
    )
    try:
        quant.quantize_(net, quant.Int8DynamicActivationInt8WeightConfig(version = 2))
    except Exception as exc:  # noqa: BLE001 - torchao without the v2 int8 tensor
        pytest.skip(f"int8 v2 quantisation unavailable: {exc}")
    if type(net.blocks[0].weight).__name__ != "Int8Tensor":
        pytest.skip("this torchao does not produce Int8Tensor")
    return net


class _Stream:
    def __init__(self, *a, **k):
        pass

    wait_event = wait_stream = lambda self, other: None
    synchronize = lambda self: None


class _Host:
    """The fake driver: which memory is locked, and what was staged onto the card."""

    def __init__(
        self,
        monkeypatch,
        budget_mib = 1 << 20,
    ):
        self.locked, self.keep, self.staged = set(), [], []

        def lock(src):
            copied = src.clone()
            self.locked.add(copied.data_ptr())
            self.keep.append(copied)
            return copied

        def is_pinned(tensor, *args, **kwargs):
            return all(
                t.device.type == "cpu" and t.data_ptr() in self.locked
                for t in op._plain_leaves(tensor)
            )

        @contextlib.contextmanager
        def fast_upload(
            modules,
            device,
            *,
            logger = None,
        ):
            self.staged.append([t for m in modules for t in m.parameters()])
            yield len(self.staged[-1])

        def pin(arena, tensor):
            if dm._packed_wrapper(tensor):
                names, ctx = tensor.__tensor_flatten__()
                inner = {name: lock(getattr(tensor, name)) for name in names}
                return type(tensor).__tensor_unflatten__(inner, ctx, tensor.size(), tensor.stride())
            return lock(tensor)

        monkeypatch.setattr(dm, "registered_host_copy", lock)
        monkeypatch.setattr(torch.Tensor, "is_pinned", is_pinned)
        monkeypatch.setattr(pinned_arena.PinnedArena, "pin", pin)
        monkeypatch.setattr(fast_load, "fast_upload", fast_upload)
        monkeypatch.setattr(dm, "_pin_budget_mib", lambda *a, **k: budget_mib)
        monkeypatch.setattr(dm, "_PARTIAL_PIN_MIN_MIB", 1)


def _config(net):
    from diffusers.hooks import group_offloading as go
    return go._get_top_level_group_offload_hook(net).config


def _place(monkeypatch, net, resident_mib, path):
    hooks = pytest.importorskip("diffusers.hooks")
    pipe = types.SimpleNamespace(components = {"transformer": net}, transformer = net)
    real_apply, real_keep, asked = hooks.apply_group_offloading, dm._keep_groups_resident, []

    @functools.wraps(real_apply)
    def apply(module, **kwargs):
        asked.append(kwargs)
        cpu = torch.device("cpu")
        real_apply(
            module,
            onload_device = cpu,
            offload_device = cpu,
            offload_type = kwargs["offload_type"],
            num_blocks_per_group = kwargs["num_blocks_per_group"],
        )
        _config(module).low_cpu_mem_usage = kwargs["low_cpu_mem_usage"]
        for group in dm._offload_groups(module):
            if getattr(group, "offload_leader", None) is module:
                continue
            group.stream, group.record_stream = _Stream(), True
            group.cpu_param_dict = {
                t: group._to_cpu(t, kwargs["low_cpu_mem_usage"]) for t in op._group_tensors(group)
            }

    monkeypatch.setattr(hooks, "apply_group_offloading", apply)
    monkeypatch.setattr(
        dm,
        "_keep_groups_resident",
        lambda m, room, onload, *a, **k: real_keep(m, room, "cpu", *a, **k),
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: _Stream())
    if path == "streaming":
        dm._apply_streaming_offload(pipe, "cuda", None, resident_transformer_mib = resident_mib)
    else:
        assert dm._apply_group_offload(pipe, "cuda", None, resident_transformer_mib = resident_mib)
    return pipe, asked


def _groups(net):
    return [next(g for g in dm._offload_groups(net) if b in g.modules) for b in net.blocks]


def _locked_blocks(net):
    return [
        i
        for i, (g, b) in enumerate(zip(_groups(net), net.blocks))
        if g.cpu_param_dict[b.weight].is_pinned()
    ]


def _on_card(net):
    return [bool(getattr(g, "_unsloth_resident", False)) for g in _groups(net)]


def _value(weight):
    return (weight.dequantize() if hasattr(weight, "dequantize") else weight.detach()).clone()


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("kind", ("bf16", "int8"))
def test_a_whole_denoiser_is_staged_to_the_card_and_not_locked(monkeypatch, path, kind):
    host = _Host(monkeypatch)
    net = _int8(_Net()) if kind == "int8" else _Net()
    pipe, asked = _place(monkeypatch, net, 100, path)
    assert asked[0]["use_stream"] is True and asked[0]["low_cpu_mem_usage"] is True
    assert _on_card(net) == [True] * 4
    assert (
        len(host.staged) == 1 and len(host.staged[0]) >= 5
    )  # four blocks and the top-level weight
    dm.finish_background_pins(pipe)
    assert _locked_blocks(net) == [] and not host.locked


@pytest.mark.parametrize("path", PATHS)
def test_the_part_each_prompt_moves_out_is_locked_after_the_load(monkeypatch, path):
    _Host(monkeypatch)
    net = _Net()
    pipe, _asked = _place(monkeypatch, net, 100, path)
    setattr(pipe, dm._ENCODE_SURPLUS_ATTR, 2)
    dm.finish_background_pins(pipe)
    assert _locked_blocks(net) == [2, 3]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("kind", ("bf16", "int8"))
def test_a_request_that_moves_blocks_out_locks_them_first(monkeypatch, path, kind):
    _Host(monkeypatch)
    net = _int8(_Net()) if kind == "int8" else _Net()
    want = [_value(b.weight) for b in net.blocks]
    pipe, _asked = _place(monkeypatch, net, 100, path)
    dm.finish_background_pins(pipe)
    restore = dm.release_resident_groups(pipe, 2, None, reason = "a larger picture")
    assert _on_card(net) == [True, True, False, False]
    assert _locked_blocks(net) == [2, 3]
    assert all(b.weight.is_pinned() for b in net.blocks[2:])
    assert all(torch.equal(_value(b.weight), w) for b, w in zip(net.blocks[2:], want[2:]))
    before = [g.cpu_param_dict[b.weight] for g, b in zip(_groups(net), net.blocks)]
    restore()
    assert _on_card(net) == [True] * 4
    dm.release_resident_groups(pipe, 2, None, reason = "a larger picture")
    after = [g.cpu_param_dict[b.weight] for g, b in zip(_groups(net), net.blocks)]
    assert all(a is b for a, b in zip(before, after))  # locked once


def test_the_top_level_weights_are_locked_when_all_leaves(monkeypatch):
    _Host(monkeypatch)
    net = _Net()
    pipe, _asked = _place(monkeypatch, net, 100, "streaming")
    asked = []
    monkeypatch.setattr(
        dm, "_pin_top_level_group", lambda module, logger, device = None: asked.append(1) or True
    )
    top = dm._offload_groups(net)[0]
    top._unsloth_top_no_copy_back = True  # what the placement leaves on a CUDA device
    dm.release_resident_groups(pipe, 2, None)
    assert not asked
    dm.release_resident_groups(pipe, 100, None)
    assert asked == [1]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("budget_mib, locks", ((1 << 20, True), (1, False)))
def test_groups_built_again_for_a_lora_are_locked_where_ram_allows(
    monkeypatch, path, budget_mib, locks
):
    _Host(monkeypatch, budget_mib = budget_mib)
    net = _Net()
    _place(monkeypatch, net, 100, path)
    assert _config(net).low_cpu_mem_usage is not locks


def test_short_ram_leaves_the_moved_blocks_unlocked(monkeypatch):
    _Host(monkeypatch, budget_mib = 1)
    net = _Net()
    pipe, _asked = _place(monkeypatch, net, 100, "streaming")
    dm.release_resident_groups(pipe, 3, None)
    assert _locked_blocks(net) == [] and _on_card(net)[-1] is False


def test_without_a_pin_after_the_load_a_block_that_did_not_fit_is_locked_at_once(monkeypatch):
    """Windows, when another program took memory between the plan and the move."""
    _Host(monkeypatch)
    monkeypatch.setattr(dm, "_fast_pin_supported", lambda device = None: False)
    net = _Net()
    real = dm._groups_that_fit
    monkeypatch.setattr(dm, "_groups_that_fit", lambda *a: real(*a)[:-1])
    _place(monkeypatch, net, 100, "streaming")
    assert _on_card(net) == [True, True, True, False]
    assert _locked_blocks(net) == [3]


@pytest.mark.parametrize("case", ("partly", "switch", "wsl2", "rocm", "forced", "gguf"))
def test_everything_else_keeps_its_lock_during_the_load(monkeypatch, case):
    net = _Net()
    resident = 100
    if case == "partly":
        resident = 2
    elif case == "switch":
        monkeypatch.setenv(dm.WHOLE_DENOISER_UNLOCKED_ENV, "0")
    elif case == "wsl2":
        monkeypatch.setattr(dm, "_is_wsl2", lambda: True)
    elif case == "rocm":
        monkeypatch.setattr(dm, "is_rocm_torch", lambda torch: True)
    elif case == "forced":
        monkeypatch.setenv(dm.GROUP_OFFLOAD_PIN_ENV, "1")
    elif case == "gguf":
        monkeypatch.setattr(dm, "_gguf_parameter_class", lambda: torch.nn.Parameter)
    assert dm._mark_whole_denoisers([net], resident, torch.device("cuda")) is False
    assert not getattr(net, dm._LOCK_WHEN_MOVED_ATTR, False)
