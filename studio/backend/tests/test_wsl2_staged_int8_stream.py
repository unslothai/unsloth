# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""WSL2 pins streamed weights like native Linux, within its own share of the VM's RAM; what it refuses to pin streams
through the prefetcher's window. Read as capped near 1 GiB, every 8 to 16 GB NVIDIA card loaded the bf16 image model."""

from __future__ import annotations

import builtins
import contextlib
import copy
import functools
import gc
import io
import threading
import types
import weakref
from unittest import mock

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion as dmod
from core.inference import diffusion_memory as dm
from core.inference import diffusion_offload_prefetch as op
from core.inference import diffusion_pinned_arena as pinned_arena
from core.inference.diffusion_auto_policy import estimate_dense_quant
from core.inference.diffusion_denoiser_prequant import PIPELINE_SEED_DECLINED
from core.inference.diffusion_device import DiffusionDeviceTarget
from core.inference.diffusion_families import detect_family_for_pick

SWITCH = "UNSLOTH_DIFFUSION_STAGED_TORCHAO_STREAM"
WSL2 = "Linux version 6.6.114.1-microsoft-standard-WSL2 (gcc 11.2.0) #1 SMP"
NATIVE = "Linux version 6.8.0-149-generic (buildd@lcy02) #1 SMP"


def _kernel(monkeypatch, version):
    real_open = builtins.open

    def fake_open(path, *args, **kwargs):
        if str(path) == "/proc/version":
            return io.StringIO(version)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for name in (
        SWITCH,
        dm.GROUP_OFFLOAD_PIN_ENV,
        dm.STREAMING_PREFETCH_ENV,
        op.ASYNC_PREFETCH_ENV,
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.delenv(dm.WSL2_PIN_STREAMED_ENV, raising = False)
    monkeypatch.setattr(dm, "_WSL2_PIN_REFUSED", threading.Event())
    monkeypatch.setattr(dm, "_WSL2_VIDEO_LOAD", threading.Event())
    monkeypatch.setattr(dm.sys, "platform", "linux")
    monkeypatch.setattr(dm, "is_rocm_torch", lambda torch: False)


def _refuse_pins():
    assert dm.wsl2_pin_refused(RuntimeError("CUDA error: out of memory"))


def _auto_pick(
    model,
    card_mib,
    host_total_mib = 31_800,
    host_free_mib = 24_000,
):
    """The denoiser Auto plans before any download: the real planner on faked card and host readings."""
    fam = detect_family_for_pick(model, None, None)
    target = DiffusionDeviceTarget(
        device = "cuda",
        dtype = torch.bfloat16,
        backend = "cuda",
        vendor = "nvidia",
        supports_model_cpu_offload = True,
        supports_default_torch_compile = True,
        supports_pinned_transfer = True,
    )
    memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", card_mib - 500, card_mib)
    backend = dmod.DiffusionBackend()
    source = types.SimpleNamespace(kind = "repo", repo = "x", filename = "y", path = None)
    with contextlib.ExitStack() as stack:
        for owner, name, value in (
            (backend, "_target_for_ordinal", lambda *a, **k: target),
            (dmod, "dense_transformer_supported", lambda t: True),
            (dmod, "_pipeline_quant_uncompilable_reason", lambda *a, **k: None),
            (dmod, "_auto_keeps_bf16_reason", lambda *a, **k: None),
            (dmod, "_planned_quant_scheme", lambda *a, **k: "int8"),
            (dmod, "start_probe_table_prewarm", lambda *a, **k: None),
            (dmod, "join_probe_table_prewarm", lambda *a, **k: None),
            (dmod, "snapshot_device_memory", lambda t: memory),
            (dmod, "denoiser_prequant_source", lambda *a, **k: source),
            (dmod, "_is_local_cache_entry", lambda s: False),
            (dmod, "_prequant_bakes_auto_accumulate", lambda s: False),
            (
                dmod,
                "resolve_dense_quant_candidate",
                lambda **k: estimate_dense_quant(
                    fam, "int8", base_repo = model, prequant_available = True
                ),
            ),
            (dm, "_system_memory_mib", lambda: (host_total_mib, host_free_mib)),
            (dm, "_available_system_memory_mib", lambda: host_free_mib),
            (dm, "_cgroup_memory_limit_mib", lambda: None),
            (dm, "_cgroup_available_memory_mib", lambda: None),
            (dm, "_installed_torchao_version", lambda: (0, 18)),
            (dm, "_installed_diffusers_version", lambda: (0, 43)),
            (dm, "_int8_tensor_pinnable", lambda: True),
        ):
            stack.enter_context(mock.patch.object(owner, name, value))
        return backend._pipeline_planned_denoiser_scheme(
            fam,
            base = model,
            kind = "pipeline",
            transformer_quant = "int8",
            speed_mode = None,
            repo_id = model,
        )


MODELS = (
    "Tongyi-MAI/Z-Image-Turbo",
    "black-forest-labs/flux-3-image-klein",
    "Qwen/Qwen-Image-2.1-Turbo",
    "krea/Krea-2-Turbo",
)


@pytest.mark.parametrize("refused", (False, True))
@pytest.mark.parametrize("card_mib", (8_188, 12_282, 16_376))
@pytest.mark.parametrize("model", MODELS)
def test_auto_keeps_the_hosted_int8_denoiser_on_wsl2(monkeypatch, model, card_mib, refused):
    _kernel(monkeypatch, WSL2)
    if refused:
        _refuse_pins()
    assert _auto_pick(model, card_mib) == "int8"


def test_native_linux_and_the_kill_switches_keep_their_pick(monkeypatch):
    model = "Qwen/Qwen-Image-2.1-Turbo"
    _kernel(monkeypatch, NATIVE)
    assert _auto_pick(model, 12_282) == "int8"
    _kernel(monkeypatch, WSL2)
    monkeypatch.setenv(SWITCH, "0")
    assert _auto_pick(model, 12_282) == "int8"
    monkeypatch.setenv(dm.WSL2_PIN_STREAMED_ENV, "0")
    assert _auto_pick(model, 12_282) == PIPELINE_SEED_DECLINED


@pytest.mark.parametrize("version, free, partial", [(NATIVE, 11_200, True), (WSL2, 12_200, False)])
def test_only_native_linux_plans_a_pin_of_the_streamed_part(monkeypatch, version, free, partial):
    """A 16 GB PC that cannot pin the whole denoiser: native Linux pins the part that streams, WSL2 stages it."""
    _kernel(monkeypatch, version)
    monkeypatch.setattr(dm, "_fast_pin_supported", lambda device = None: True)
    planned = []
    real = dmod.torchao_survives_plan

    def record(plan, scheme, **kwargs):
        planned.append(dm.torchao_offload_plan(plan, scheme, **kwargs))
        return real(plan, scheme, **kwargs)

    monkeypatch.setattr(dmod, "torchao_survives_plan", record)
    assert _auto_pick("Qwen/Qwen-Image-2.1-Turbo", 12_282, 15_700, free) == "int8"
    assert dm.plan_pins_streamed_part(planned[-1]) is partial


@pytest.mark.parametrize("staged", [True, False])
def test_a_wsl2_vm_without_room_for_the_host_copy_streams_the_mapped_file(monkeypatch, staged):
    # Krea-2's int8 blocks (13.8 GB) in a 16 GB VM: as on native Linux with that much free RAM
    _kernel(monkeypatch, WSL2)
    monkeypatch.setenv(SWITCH, "1" if staged else "0")
    want = "int8" if staged else PIPELINE_SEED_DECLINED
    assert _auto_pick("krea/Krea-2-Turbo", 12_282, 15_700, 12_000) == want


def _int8_net(blocks = 4, width = 64):
    quant = pytest.importorskip("torchao.quantization")
    torch.manual_seed(0)
    net = torch.nn.Module()
    net.blocks = torch.nn.ModuleList(
        torch.nn.Linear(width, width, bias = False).to(torch.bfloat16) for _ in range(blocks)
    )
    try:
        quant.quantize_(net, quant.Int8DynamicActivationInt8WeightConfig(version = 2))
    except Exception as exc:  # noqa: BLE001 - torchao without the v2 int8 tensor
        pytest.skip(f"int8 v2 quantisation unavailable: {exc}")
    if type(net.blocks[0].weight).__name__ != "Int8Tensor":
        pytest.skip("this torchao does not produce Int8Tensor")
    dm._freeze_torchao_weights(net)

    def forward(x):
        for block in net.blocks:
            x = block(x)
        return x

    net.forward = forward
    return net


def _host_pointer(param):
    return op._plain_leaves(param)[0].data_ptr()


def _kwargs(offload_type):
    return {
        "offload_type": offload_type,
        "use_stream": True,
        "non_blocking": True,
        "record_stream": True,
        "low_cpu_mem_usage": True,
    }


def test_int8_denoiser_blocks_keep_the_copy_stream(monkeypatch):
    net = _int8_net()
    _kernel(monkeypatch, WSL2)
    _refuse_pins()
    asked = _kwargs("block_level")
    assert dm._torchao_group_offload_kwargs(net, dict(asked), [0]) == asked
    # a leaf-level text encoder has no block prefetcher: unchanged
    assert dm._torchao_group_offload_kwargs(net, _kwargs("leaf_level"), [0])["use_stream"] is False
    monkeypatch.setenv(SWITCH, "0")
    assert dm._torchao_group_offload_kwargs(net, dict(asked), [0])["use_stream"] is False


@pytest.mark.parametrize("case", ("prefetch_off", "pins_off", "rocm", "windows"))
def test_staging_needs_the_block_prefetcher_and_a_pinned_window(monkeypatch, case):
    _kernel(monkeypatch, WSL2)
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda device = None: True)
    if case == "prefetch_off":
        monkeypatch.setenv(op.ASYNC_PREFETCH_ENV, "0")
    elif case == "pins_off":
        monkeypatch.setenv(dm.GROUP_OFFLOAD_PIN_ENV, "0")
    elif case == "rocm":
        monkeypatch.setattr(dm, "is_rocm_torch", lambda torch: True)
    elif case == "windows":
        monkeypatch.setattr(dm.sys, "platform", "win32")
        monkeypatch.setenv(dm.WINDOWS_PIN_STREAMED_ENV, "0")
    assert dm.torchao_stream_staged() is False


def test_native_linux_pins_before_the_placement_where_ram_allows(monkeypatch):
    """Both kernels may stage, but only WSL2 leaves a denoiser that fits host RAM unpinned."""
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda device = None: True)
    _kernel(monkeypatch, NATIVE)
    assert dm.torchao_stream_staged() is True and dm._wsl2_stages_int8() is False
    _kernel(monkeypatch, WSL2)
    assert dm._wsl2_stages_int8() is True


class _Stream:
    def __init__(self, *a, **k):
        pass

    wait_event = wait_stream = lambda self, other: None
    synchronize = lambda self: None


class _Event:
    def __init__(self, *a, **k):
        pass

    record = lambda self, stream = None: None
    query = lambda self: False  # the card never catches up on its own: staging must wait for it
    synchronize = lambda self: None


def _fake_card(monkeypatch):
    _kernel(monkeypatch, WSL2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "Stream", _Stream)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: _Stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda device = None: True)
    dm.install_group_offload_buffer_restore()  # as every offload apply does first: an unpinned weight keeps a host copy


def _hook_blocks(net, kwargs):
    """diffusers refuses a stream on a CPU device: give its groups what this apply asks for."""
    hooks = pytest.importorskip("diffusers.hooks")
    cpu = torch.device("cpu")

    def apply(module, **asked):
        hooks.apply_group_offloading(
            module,
            onload_device = cpu,
            offload_device = cpu,
            offload_type = "block_level",
            num_blocks_per_group = 1,
        )
        stream = _Stream()
        for group in dm._offload_groups(module):
            group.stream, group.record_stream = stream, True
            group.cpu_param_dict = {
                t: group._to_cpu(t, asked["low_cpu_mem_usage"]) for t in op._group_tensors(group)
            }

    dm._apply_group_offloading_packed(apply, net, kwargs)
    assert op.install_group_prefetch(net, "cuda", depth = 1) == len(net.blocks)
    pf = op.module_prefetcher(net)
    pf.device = cpu
    return pf


def _resident_output(net, x):
    with torch.no_grad():
        for block in copy.deepcopy(net).blocks:
            x = block(x)
    return x


def test_staged_int8_blocks_render_the_resident_output(monkeypatch):
    """Real torchao int8 weights and diffusers hooks on a fake card (CPU): every block is staged through the
    prefetcher's window from an unpinned host copy, and the output is bit-identical to the unhooked module."""
    net = _int8_net()
    x = torch.randn(2, 64, dtype = torch.bfloat16)
    want = _resident_output(net, x)
    staged = []
    real_pin = torch.Tensor.pin_memory

    def pin_memory(self, *args, **kwargs):
        if op._inner(self):
            return real_pin(self, *args, **kwargs)  # torchao's own op pins the inner tensors
        staged.append(self.numel() * self.element_size())
        return self.clone()

    _fake_card(monkeypatch)
    _refuse_pins()
    monkeypatch.setattr(torch.Tensor, "pin_memory", pin_memory)
    kwargs = dm._torchao_group_offload_kwargs(net, _kwargs("block_level"), [0])
    assert kwargs["use_stream"] is True and kwargs["low_cpu_mem_usage"] is True
    pf = _hook_blocks(net, kwargs)
    host = {id(p): _host_pointer(p) for p in net.parameters()}
    with torch.no_grad():
        for _ in range(3):
            assert torch.equal(net(x), want)
    assert pf.stats["copies"] >= 12 and len(staged) >= 12
    assert 0 < pf.peak_staged_bytes <= pf.window
    # every block left the card again: its weight reads the host copy it was loaded with
    assert {id(p): _host_pointer(p) for p in net.parameters()} == host


class _Pinned(np.ndarray):
    """A pinned allocation of the fake driver; weak references tell when the last tensor let go of it."""


@pytest.mark.parametrize("fits", (0, 1, 2, 4))
def test_a_refusal_at_any_block_renders_the_same_and_leaves_nothing_pinned(monkeypatch, fits):
    """The driver pins ``fits`` of four int8 blocks, then refuses: the load and three forwards still end with the
    resident output, staging has the headroom, and dropping the model gives back every pinned byte."""
    net = _int8_net()
    x = torch.randn(2, 64, dtype = torch.bfloat16)
    want = _resident_output(net, x)
    block = 8192  # one arena slab below: 64 x 64 int8 codes, scales and alignment
    live, refused = {}, []
    limit = 2 * block + fits * block
    real_empty, real_pin = torch.empty, torch.Tensor.pin_memory

    def allocate(n):
        if sum(live.values()) + n > limit:
            refused.append(n)
            raise RuntimeError("CUDA error: out of memory")
        raw = np.zeros(n, np.uint8).view(_Pinned)
        live[id(raw)] = n
        weakref.finalize(raw, live.pop, id(raw))
        return torch.from_numpy(raw)

    def empty(
        *size,
        pin_memory = False,
        **kwargs,
    ):
        return allocate(int(size[0])) if pin_memory else real_empty(*size, **kwargs)

    def pin_memory(self, *args, **kwargs):
        if op._inner(self):
            return real_pin(self, *args, **kwargs)
        out = allocate(self.numel() * self.element_size()).view(self.dtype).view(self.shape)
        return out.copy_(self)

    _fake_card(monkeypatch)
    monkeypatch.setattr(dm, "_WSL2_PIN_HEADROOM_BYTES", 2 * block)
    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.Tensor, "pin_memory", pin_memory)
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda pageable = False: 1 << 20)
    monkeypatch.setattr(pinned_arena, "DEFAULT_SLAB_BYTES", block)
    monkeypatch.setattr(
        pinned_arena.pinned_arena_for_group_offload.__wrapped__,
        "__kwdefaults__",
        {
            "enabled": None,
            "slab_bytes": block,
            "expected_bytes": None,
        },
    )
    kwargs = dm._torchao_group_offload_kwargs(net, _kwargs("block_level"), [0])
    assert kwargs["use_stream"] is True and kwargs["low_cpu_mem_usage"] is False
    _hook_blocks(net, kwargs)
    assert bool(refused) is (fits < 4) and dm._pinned_memory_capped() is (fits < 4)
    assert sum(live.values()) <= fits * block  # the headroom is free again
    at_load = len(refused)
    with torch.no_grad():
        for _ in range(3):
            assert torch.equal(net(x), want)
    assert len(refused) == at_load  # staging never hit the limit
    op.end_cross_forward(types.SimpleNamespace(transformer = net))
    del net
    gc.collect()
    assert not live


def _streaming_offload(monkeypatch, net, resident_mib):
    """Studio's own entry point, not diffusers directly, on a fake card ("meta"). Returns the pipe and what it asked."""
    hooks = pytest.importorskip("diffusers.hooks")
    pipe = types.SimpleNamespace(components = {"transformer": net}, transformer = net)
    real_apply, real_keep, asked = hooks.apply_group_offloading, dm._keep_groups_resident, []

    class Stream:
        wait_event = wait_stream = lambda self, other: None
        synchronize = lambda self: None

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
        for group in dm._offload_groups(module):
            group.stream, group.record_stream = Stream(), True
            group.cpu_param_dict = {
                t: group._to_cpu(t, kwargs["low_cpu_mem_usage"]) for t in op._group_tensors(group)
            }

    _kernel(monkeypatch, WSL2)
    monkeypatch.setattr(hooks, "apply_group_offloading", apply)
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda device = None: True)
    monkeypatch.setattr(
        dm,
        "_keep_groups_resident",
        lambda m, room, onload, *a, **k: real_keep(m, room, "meta", *a, **k),
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: Stream())
    dm._apply_streaming_offload(pipe, "cuda", None, resident_transformer_mib = resident_mib)
    return pipe, asked


def _where(net):
    return [op._plain_leaves(b.weight)[0].device.type for b in net.blocks]


def test_resident_int8_blocks_return_to_ram_through_the_streaming_offload(monkeypatch):
    """The int8 blocks left on the card keep an unpinned host copy, so the prompt encode gets that memory back."""
    net = _int8_net()
    host = {id(p): _host_pointer(p) for p in net.parameters()}
    _kernel(monkeypatch, WSL2)
    _refuse_pins()
    pipe, asked = _streaming_offload(monkeypatch, net, 100)
    assert asked[0]["use_stream"] is True and asked[0]["low_cpu_mem_usage"] is True
    assert set(_where(net)) == {"meta"}
    dm.release_resident_groups(pipe, 1, None, reason = "the prompt encode")
    assert {id(p): _host_pointer(p) for p in net.parameters()} == host


@pytest.mark.parametrize(
    "resident,encode_mib,budget_mib,want",
    (
        (4, 0, 1 << 20, []),  # every block stays on the card: nothing is read from RAM again
        (4, 2, 1 << 20, [2, 3]),  # two of them leave for each prompt encode
        (2, 0, 1 << 20, [2, 3]),  # two stream on every step
        (2, 1, 1 << 20, [1, 2, 3]),
        (0, 0, 1 << 20, [0, 1, 2, 3]),
        (2, 1, 3, [2, 3]),  # room for two: the ones copied on every step first
        (0, 0, 0, []),
    ),
)
def test_only_int8_blocks_that_leave_the_card_pin(
    monkeypatch, resident, encode_mib, budget_mib, want
):
    """Pinned RAM only buys speed for a block that is copied again. A block is just over 1 MiB."""
    net = _int8_net(width = 1030)
    weights = [b.weight.dequantize().clone() for b in net.blocks]
    pinned = set()

    def host_copy(src):
        copied = src.clone()
        pinned.add(copied.data_ptr())
        keep.append(copied)
        return copied

    def is_pinned(self, *args, **kwargs):
        return all(
            t.device.type == "cpu" and t.data_ptr() in pinned for t in op._plain_leaves(self)
        )

    keep = []
    monkeypatch.setattr(dm, "registered_host_copy", host_copy)
    monkeypatch.setattr(torch.Tensor, "is_pinned", is_pinned)
    monkeypatch.setattr(dm, "_fast_pin_supported", lambda device = None: True)
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda pageable = False: budget_mib)
    monkeypatch.setattr(dm, "_PARTIAL_PIN_MIN_MIB", 1)
    monkeypatch.setattr(dm, "trim_host_heap_after_load", lambda logger = None: True)
    monkeypatch.setattr(dm, "wsl2_pin_headroom", contextlib.nullcontext)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    pipe, asked = _streaming_offload(monkeypatch, net, resident and resident + 1)
    assert asked[0]["low_cpu_mem_usage"] is True and _where(net).count("meta") == resident
    setattr(pipe, dm._ENCODE_SURPLUS_ATTR, encode_mib)
    dm.finish_background_pins(pipe)
    groups = [next(g for g in dm._offload_groups(net) if b in g.modules) for b in net.blocks]
    copies = [g.cpu_param_dict[b.weight] for g, b in zip(groups, net.blocks)]
    assert [i for i, c in enumerate(copies) if c.is_pinned()] == want
    dm.release_resident_groups(
        pipe, 100, None
    )  # every block back in RAM, from whichever copy it has
    assert set(_where(net)) == {"cpu"}
    assert [i for i, b in enumerate(net.blocks) if b.weight.is_pinned()] == want
    assert all(torch.equal(b.weight.dequantize(), w) for b, w in zip(net.blocks, weights))


def test_native_linux_pins_int8_blocks_up_front_as_before(monkeypatch):
    net = _int8_net()
    _kernel(monkeypatch, NATIVE)
    assert dm._pins_int8_later(net) is False
    assert dm._late_denoiser_pin_enabled(net, True) is False
    _kernel(monkeypatch, WSL2)
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda device = None: True)
    assert dm._pins_int8_later(net) is True
    monkeypatch.setenv(SWITCH, "0")
    assert dm._pins_int8_later(net) is False


@pytest.mark.parametrize(
    "total,free,want",
    (
        (62_600, 60_000, 25_040),
        (62_600, 45_000, 23_090),
        (15_700, 12_000, 6_280),
        (15_700, 6_000, 505),
        (15_700, 5_000, 0),
    ),
)
def test_wsl2_pins_within_its_share_of_the_vm(monkeypatch, total, free, want):
    for name, value in (
        ("_host_ram_capacity_mib", total),
        ("_available_system_memory_mib", free),
        ("_cgroup_memory_limit_mib", None),
    ):
        monkeypatch.setattr(dm, name, lambda v = value: v)
    _kernel(monkeypatch, NATIVE)
    native = dm._pin_budget_mib()
    _kernel(monkeypatch, WSL2)
    assert dm._pinned_memory_capped() is False
    assert dm._pin_budget_mib() == want
    assert want == 0 or free - want >= 0.35 * total  # stays available: NumPy gets slow below it
    assert dm._pin_budget_mib(pageable = True) == native


def test_wsl2_share_counts_what_is_already_locked(monkeypatch):
    """The denoiser pins, then the text encoder reads the budget again: both together stay within the share."""
    total, free = 62_600, [60_000]
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: total)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: free[0])
    monkeypatch.setattr(dm, "_cgroup_memory_limit_mib", lambda: None)
    monkeypatch.setattr(dm, "_REGISTERED_HOST_BYTES", {})
    torch_pinned = [0]
    monkeypatch.setattr(
        torch.cuda,
        "host_memory_stats",
        lambda: {"allocated_bytes.current": torch_pinned[0] << 20},
        raising = False,
    )
    _kernel(monkeypatch, WSL2)
    assert dm._pin_budget_mib() == 25_040
    dm._REGISTERED_HOST_BYTES[1] = 15_000 << 20
    torch_pinned[0] = 5_000
    free[0] -= 20_000
    assert dm._pin_budget_mib() == 5_040
    dm._REGISTERED_HOST_BYTES[2] = 9_000 << 20
    assert dm._pin_budget_mib() == 0
    _kernel(monkeypatch, NATIVE)
    assert dm._pin_budget_mib() == 40_000 - 9_390
    _kernel(monkeypatch, WSL2)
    monkeypatch.setattr(dm, "is_rocm_torch", lambda torch: True)
    assert dm._pin_budget_mib() == 40_000 - 9_390


def test_a_registered_buffer_is_counted_until_it_is_released(monkeypatch):
    cudart = types.SimpleNamespace(cudaHostRegister = lambda *a: 0, cudaHostUnregister = lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device = None: None)
    monkeypatch.setattr(dm, "_REGISTERED_HOST_BYTES", {})
    copied = dm.registered_host_copy(torch.zeros(3 << 20, dtype = torch.uint8))
    assert sum(dm._REGISTERED_HOST_BYTES.values()) == 3 << 20
    del copied
    gc.collect()
    assert not dm._REGISTERED_HOST_BYTES


def test_a_refused_pin_keeps_the_weight_pageable_on_wsl2_only(monkeypatch):
    """WSL2 answers "out of memory" long before RAM is full on some PCs: the load goes on with a pageable copy."""
    hooks = pytest.importorskip("diffusers.hooks")
    from core.inference.diffusion_pinned_arena import pinned_arena_for_group_offload

    def refuse(self, *a, **k):
        raise RuntimeError("CUDA error: out of memory")

    monkeypatch.setattr(torch.Tensor, "pin_memory", refuse)
    monkeypatch.setattr(torch, "empty", lambda *a, **k: refuse(None))
    group = hooks.group_offloading.ModuleGroup
    x = torch.arange(8.0)
    _kernel(monkeypatch, NATIVE)
    with pinned_arena_for_group_offload(enabled = True), pytest.raises(RuntimeError):
        group._to_cpu(x, False)
    with pytest.raises(RuntimeError):
        op._pin_or_pageable(x)
    _kernel(monkeypatch, WSL2)
    with pinned_arena_for_group_offload(enabled = True):
        assert torch.equal(group._to_cpu(x, False), x)
    assert dm._pinned_memory_capped() is True
    assert op._pin_or_pageable(x) is x


@pytest.mark.parametrize("video", [False, True])
def test_video_loads_keep_the_pageable_streaming_on_wsl2(monkeypatch, video):
    _kernel(monkeypatch, WSL2)
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: 64_000)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 60_000)
    monkeypatch.setattr(dm, "_pin_available_mib", lambda available: available)
    dm.wsl2_pins_for(video = video)
    assert dm._pinned_memory_capped() is video
    # a video keeps the budget main reads (15% reserve); an image load gets WSL2's own share
    assert dm._pin_budget_mib() == (60_000 - 9_600 if video else 25_600)
    assert dm._pins_int8_later(_int8_net()) is not video
    # what an image load would pick is planned before it starts, maybe with a video still loaded
    assert dm.torchao_stream_staged()


def test_native_linux_ignores_the_video_switch(monkeypatch):
    _kernel(monkeypatch, NATIVE)
    dm.wsl2_pins_for(video = True)
    assert not dm._pinned_memory_capped()


@pytest.mark.parametrize("version, pins", [(WSL2, False), (NATIVE, True)])
def test_the_ltx25_encoder_worker_is_a_video_load_too(monkeypatch, version, pins):
    from core.inference import video_ltx25_te_worker as worker

    _kernel(monkeypatch, version)
    # a new process: nothing has set the switch there
    monkeypatch.setattr(
        dm, "_exact_pin_supported", lambda device = None: not dm._pinned_memory_capped()
    )
    monkeypatch.setattr(worker, "_pin_fits_twice", lambda tensors, widened = 0: True)
    monkeypatch.setattr(dm, "_pin_host_weights", lambda *args, **kwargs: 7)
    model = torch.nn.Linear(4, 4)
    assert worker._pin_host_copy(model, {"device": "cuda:0", "resident": False}) == (
        7 if pins else 0
    )


def test_the_load_entries_set_the_switch(monkeypatch):
    from core.inference import video as vmod

    class Stop(Exception):
        pass

    calls = []

    def record(video):
        calls.append(video)
        raise Stop

    monkeypatch.setattr(dm, "wsl2_pins_for", record)
    with pytest.raises(Stop):
        vmod.VideoBackend()._run_load(_load_token = 1)
    with pytest.raises(Stop):
        vmod.VideoBackend().load_pipeline("Wan-AI/Wan2.2-TI2V-5B-Diffusers", local_files_only = True)
    with pytest.raises(Stop):
        dmod.DiffusionBackend().load_pipeline("Qwen/Qwen-Image", local_files_only = True)
    assert calls == [True, True, False]
