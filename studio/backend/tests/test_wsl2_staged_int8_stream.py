# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""WSL2 caps pinned host memory, so no int8 denoiser could stream there and every 8 to 16 GB NVIDIA card loaded the
bf16 one, twice the bytes over the same unpinned stream."""

from __future__ import annotations

import builtins
import contextlib
import copy
import functools
import io
import types
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion as dmod
from core.inference import diffusion_memory as dm
from core.inference import diffusion_offload_prefetch as op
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
    monkeypatch.setattr(dm.sys, "platform", "linux")
    monkeypatch.setattr(dm, "is_rocm_torch", lambda torch: False)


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


@pytest.mark.parametrize("card_mib", (8_188, 12_282, 16_376))
@pytest.mark.parametrize("model", MODELS)
def test_auto_keeps_the_hosted_int8_denoiser_on_wsl2(monkeypatch, model, card_mib):
    _kernel(monkeypatch, WSL2)
    assert _auto_pick(model, card_mib) == "int8"


def test_native_linux_and_the_kill_switch_keep_their_pick(monkeypatch):
    model = "Qwen/Qwen-Image-2.1-Turbo"
    _kernel(monkeypatch, NATIVE)
    assert _auto_pick(model, 12_282) == "int8"
    _kernel(monkeypatch, WSL2)
    monkeypatch.setenv(SWITCH, "0")
    assert _auto_pick(model, 12_282) == PIPELINE_SEED_DECLINED


def test_a_wsl2_vm_without_room_for_the_host_copy_keeps_its_pick(monkeypatch):
    # Krea-2's int8 blocks (13.8 GB) in a 16 GB VM: same answer as native Linux with that much free RAM
    _kernel(monkeypatch, WSL2)
    assert _auto_pick("krea/Krea-2-Turbo", 12_282, 15_700, 12_000) == PIPELINE_SEED_DECLINED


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
    asked = _kwargs("block_level")
    assert dm._torchao_group_offload_kwargs(net, dict(asked), [0]) == asked
    # a leaf-level text encoder has no block prefetcher: unchanged
    assert dm._torchao_group_offload_kwargs(net, _kwargs("leaf_level"), [0])["use_stream"] is False
    monkeypatch.setenv(SWITCH, "0")
    assert dm._torchao_group_offload_kwargs(net, dict(asked), [0])["use_stream"] is False


@pytest.mark.parametrize("case", ("prefetch_off", "pins_off", "rocm", "windows", "native"))
def test_only_wsl2_with_the_block_prefetcher_stages(monkeypatch, case):
    _kernel(monkeypatch, NATIVE if case == "native" else WSL2)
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


def test_staged_int8_blocks_render_the_resident_output(monkeypatch):
    """Real torchao int8 weights and diffusers hooks on a fake card (CPU): every block is staged through the
    prefetcher's window from an unpinned host copy, and the output is bit-identical to the unhooked module."""
    hooks = pytest.importorskip("diffusers.hooks")
    net = _int8_net()
    ref = copy.deepcopy(net)
    ref.forward = lambda x, _r = ref: [x := b(x) for b in _r.blocks][-1]
    x = torch.randn(2, 64, dtype = torch.bfloat16)
    with torch.no_grad():
        want = ref(x)

    class Stream:
        def __init__(self, *a, **k):
            pass

        wait_event = wait_stream = lambda self, other: None
        synchronize = lambda self: None

    class Event:
        def __init__(self, *a, **k):
            pass

        record = lambda self, stream = None: None
        query = lambda self: False  # the card never catches up on its own: staging must wait for it
        synchronize = lambda self: None

    staged = []
    real_pin = torch.Tensor.pin_memory

    def pin_memory(self, *args, **kwargs):
        if op._inner(self):
            return real_pin(self, *args, **kwargs)  # torchao's own op pins the inner tensors
        staged.append(self.numel() * self.element_size())
        return self.clone()

    _kernel(monkeypatch, WSL2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: Stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.Tensor, "pin_memory", pin_memory)
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda device = None: True)
    cpu = torch.device("cpu")
    kwargs = dm._torchao_group_offload_kwargs(net, _kwargs("block_level"), [0])
    assert kwargs["use_stream"] is True and kwargs["low_cpu_mem_usage"] is True

    def apply(module, **asked):
        # diffusers refuses a stream on a CPU device: give its groups what this apply asks for
        hooks.apply_group_offloading(
            module,
            onload_device = cpu,
            offload_device = cpu,
            offload_type = "block_level",
            num_blocks_per_group = 1,
        )
        stream = Stream()
        for group in dm._offload_groups(module):
            group.stream, group.record_stream = stream, True
            group.cpu_param_dict = {
                t: group._to_cpu(t, asked["low_cpu_mem_usage"]) for t in op._group_tensors(group)
            }

    dm.install_group_offload_buffer_restore()  # as every offload apply does first: an unpinned weight keeps a host copy
    dm._apply_group_offloading_packed(apply, net, kwargs)
    assert op.install_group_prefetch(net, "cuda", depth = 1) == 4
    pf = op.module_prefetcher(net)
    pf.device = cpu
    host = {id(p): _host_pointer(p) for p in net.parameters()}
    with torch.no_grad():
        for _ in range(3):
            assert torch.equal(net(x), want)
    assert pf.stats["copies"] >= 12 and len(staged) >= 12
    assert 0 < pf.peak_staged_bytes <= pf.window
    # every block left the card again: its weight reads the host copy it was loaded with
    assert {id(p): _host_pointer(p) for p in net.parameters()} == host


def test_resident_int8_blocks_return_to_ram_through_the_streaming_offload(monkeypatch):
    """Studio's own entry point, not diffusers directly: the int8 blocks it leaves on the card keep an unpinned host
    copy, so the prompt encode gets that card memory back. "meta" stands in for the card."""
    hooks = pytest.importorskip("diffusers.hooks")
    net = _int8_net()
    host = {id(p): _host_pointer(p) for p in net.parameters()}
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
    dm._apply_streaming_offload(pipe, "cuda", None, resident_transformer_mib = 100)
    assert asked[0]["use_stream"] is True and asked[0]["low_cpu_mem_usage"] is True
    assert {op._plain_leaves(p)[0].device.type for p in net.parameters()} == {"meta"}
    dm.release_resident_groups(pipe, 1, None, reason = "the prompt encode")
    assert {id(p): _host_pointer(p) for p in net.parameters()} == host
