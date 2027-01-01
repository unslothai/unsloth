# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys
import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_memory as dm

_STREAM_ENV = "UNSLOTH_VIDEO_STREAM_RUN_ONCE_COMPANIONS"
_GROUP_ENV = "UNSLOTH_VIDEO_GROUP_RUN_ONCE_COMPANIONS"


@pytest.fixture(autouse = True)
def _envs(monkeypatch):
    monkeypatch.delenv(_STREAM_ENV, raising = False)
    monkeypatch.delenv(_GROUP_ENV, raising = False)


class LTX2TextConnectors(torch.nn.Module):
    def __init__(self, mib):
        super().__init__()
        self.layers = torch.nn.ModuleList([_linear(2) for _ in range(mib // 2)])
        self.moved_to = []

    def to(self, *args, **kwargs):
        self.moved_to.append(args)
        return self


class _Recorded(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.inner = module
        self.moved_to = []

    def to(self, *args, **kwargs):
        self.moved_to.append(args)
        return self


def _linear(mib):
    return torch.nn.Linear(1024, mib * 512, bias = False).to(torch.bfloat16)


class _DiT(torch.nn.Module):
    def to(self, *args, **kwargs):
        return self


def _pipe(connector_mib = 6):
    dit = _DiT()
    dit.blocks = torch.nn.ModuleList([_linear(2) for _ in range(4)])
    pipe = types.SimpleNamespace()
    pipe.transformer = dit
    pipe.connectors = LTX2TextConnectors(connector_mib)
    pipe.vae = _Recorded(_linear(3))
    pipe.components = {
        "transformer": dit,
        "connectors": pipe.connectors,
        "vae": pipe.vae,
        "scheduler": object(),
    }
    return pipe


def _plan(
    policy,
    te = False,
    stream_transformer = True,
):
    return types.SimpleNamespace(
        offload_policy = policy,
        stream_text_encoders = te,
        stream_transformer = stream_transformer,
        device_memory = types.SimpleNamespace(backend = "cuda"),
    )


@pytest.mark.parametrize("te", [False, True])
def test_group_floor_counts_the_connectors_resident_until_their_hooks_say_otherwise(
    monkeypatch, te
):
    import core.inference.video as video

    pipe = _pipe()
    # Before placement they count as resident: streaming needs the host to pin them.
    assert video._video_offload_vram_floor_mib(pipe, _plan("group", te = te)) == 3 + 6 + 4
    assert video._video_offload_vram_floor_mib(pipe, _plan("group", te = te), phase = "decode") == 3 + 6
    # Hooked: VAE 3 + DiT window (2x2 MiB), with the connectors streamed.
    monkeypatch.setattr(video, "_video_group_hooked", lambda module: module is not pipe.vae)
    assert video._video_offload_vram_floor_mib(pipe, _plan("group", te = te), applied = True) == 3 + 4
    assert (
        video._video_offload_vram_floor_mib(
            pipe, _plan("group", te = te), applied = True, phase = "decode"
        )
        == 3
    )


def test_resident_dit_group_plan_keeps_the_connectors_resident():
    from core.inference.video import _video_offload_vram_floor_mib
    pipe = _pipe()
    assert (
        _video_offload_vram_floor_mib(pipe, _plan("group", te = True, stream_transformer = False))
        == 8 + 3 + 6
    )


def test_applied_floor_counts_connectors_that_refused_their_hooks_as_resident(monkeypatch):
    import core.inference.video as video

    pipe = _pipe()
    # only the DiT carries group-offload hooks: the connectors stayed resident
    monkeypatch.setattr(video, "_video_group_hooked", lambda module: module is pipe.transformer)
    assert video._video_offload_vram_floor_mib(pipe, _plan("group"), applied = True) == 3 + 6 + 4
    monkeypatch.setattr(video, "_video_group_hooked", lambda module: module is not pipe.vae)
    assert video._video_offload_vram_floor_mib(pipe, _plan("group"), applied = True) == 3 + 4


def _stub_group(
    monkeypatch,
    budget_mib,
    *,
    defer = False,
):
    pytest.importorskip("diffusers.hooks")
    calls = []
    deferred = []

    def apply_group_offloading(
        module,
        onload_device = None,
        offload_device = None,
        offload_type = None,
        num_blocks_per_group = None,
        use_stream = False,
        non_blocking = False,
        record_stream = False,
        low_cpu_mem_usage = False,
    ):
        calls.append((module, offload_type, low_cpu_mem_usage, use_stream))

    monkeypatch.setattr(
        sys.modules["diffusers.hooks"], "apply_group_offloading", apply_group_offloading
    )
    monkeypatch.delenv(dm.GROUP_OFFLOAD_PIN_ENV, raising = False)
    for name, value in (
        ("host_pinning_allowed", True),
        ("_pinned_memory_capped", False),
        ("_pin_top_level_group", True),
        ("_any_layer_split", False),
        ("_background_pin_enabled", defer),
        ("_video_exact_pins", False),
        ("_encoder_background_pin_wanted", False),
        ("_late_denoiser_pin_enabled", False),
    ):
        monkeypatch.setattr(dm, name, lambda *a, _v = value, **k: _v)
    for name in (
        "install_group_offload_buffer_restore",
        "install_group_offload_hooks_eager",
        "install_group_pin_wait",
        "install_group_prefetch",
        "_skip_top_level_copy_back",
        "_pin_vision_embedding_device",
    ):
        monkeypatch.setattr(dm, name, lambda *a, **k: None)
    monkeypatch.setattr(
        dm,
        "_apply_group_offloading_packed",
        lambda apply, module, kwargs, logger: apply(module, **kwargs),
    )
    monkeypatch.setattr(
        dm, "_defer_pinning", lambda pipe, module, *a, **k: deferred.append(module) or True
    )
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: budget_mib)
    return calls, deferred


def _hooks(calls):
    return {id(m): (t, low, stream) for m, t, low, stream in calls}


def test_group_offload_streams_the_connectors_pinned_when_they_fit(monkeypatch):
    calls, _ = _stub_group(monkeypatch, 1 << 20)
    pipe = _pipe()
    assert dm._apply_group_offload(pipe, "cuda", None)
    hooked = _hooks(calls)
    assert hooked[id(pipe.transformer)][0] == "block_level"
    assert hooked[id(pipe.connectors)] == ("leaf_level", False, True)
    assert pipe.connectors.moved_to == []
    assert pipe.vae.moved_to


@pytest.mark.parametrize("defer", [False, True])
def test_group_offload_keeps_the_connectors_resident_when_host_ram_is_short(monkeypatch, defer):
    # The 8 MiB DiT pins under this budget, but the 6 MiB connectors would not.
    calls, deferred = _stub_group(monkeypatch, 9, defer = defer)
    pipe = _pipe()
    if defer:
        pipe._unsloth_background_pin_request = True
        monkeypatch.setattr(dm, "_BACKGROUND_PIN_REQUEST_ATTR", "_unsloth_background_pin_request")
    assert dm._apply_group_offload(pipe, "cuda", None)
    assert id(pipe.connectors) not in _hooks(calls)
    assert all(m is not pipe.connectors for m in deferred)
    assert pipe.connectors.moved_to


@pytest.mark.parametrize("budget", [9, 1 << 20])
def test_a_plan_that_needs_their_room_streams_the_connectors_with_any_ram(monkeypatch, budget):
    calls, _ = _stub_group(monkeypatch, budget)
    pipe = _pipe()
    assert dm._apply_group_offload(pipe, "cuda", None, stream_companions_unpinned = True)
    pinned = budget > 9
    assert _hooks(calls)[id(pipe.connectors)] == ("leaf_level", not pinned, pinned)
    assert pipe.connectors.moved_to == []

    from core.inference.video import _video_offload_vram_floor_mib

    plan = _plan("group")
    plan.estimates = {dm.STREAM_COMPANIONS_UNPINNED_KEY: 1}
    assert _video_offload_vram_floor_mib(pipe, plan) == 3 + 4
    assert _video_offload_vram_floor_mib(pipe, plan, phase = "decode") == 3


def test_connectors_that_cannot_be_pinned_after_all_stream_unpinned(monkeypatch):
    calls, _ = _stub_group(monkeypatch, 1 << 20)
    pipe = _pipe()
    real = dm._apply_group_offloading_packed

    def packed(apply, module, kwargs, logger):
        if module is pipe.connectors:
            raise RuntimeError("refused")
        return real(apply, module, kwargs, logger)

    monkeypatch.setattr(dm, "_apply_group_offloading_packed", packed)
    monkeypatch.setattr(dm, "_remove_group_offload_hooks", lambda module: None)
    assert dm._apply_group_offload(pipe, "cuda", None, stream_companions_unpinned = True)
    assert _hooks(calls)[id(pipe.connectors)] == ("leaf_level", True, False)
    assert pipe.connectors.moved_to == []


@pytest.mark.parametrize("oom_first", [False, True])
def test_the_plan_hands_the_flag_to_the_placement(monkeypatch, oom_first):
    given = []

    def apply(pipe, device, logger, **kwargs):
        given.append(kwargs)
        if oom_first and len(given) == 1:
            dm._set_group_offload_failure(pipe, torch.cuda.OutOfMemoryError("CUDA out of memory"))
            return False
        return True

    monkeypatch.setattr(dm, "_apply_group_offload", apply)
    monkeypatch.setattr(dm, "_rocm_setup_oom_host_refusal", lambda *a: None)
    # The real one needs diffusers, which the backend tests in CI do not have.
    returned = []
    monkeypatch.setattr(
        dm, "_return_module_tensors", lambda module, device: returned.append(module)
    )
    pipe = _pipe()
    plan = dm.plan_diffusion_memory(
        target = types.SimpleNamespace(device = "cuda", supports_model_cpu_offload = True),
        device_memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", 7488, 8188),
        model_dense_mib = 32000,
        runtime_headroom_mib = 4096,
        requested_mode = "low_vram",
    )
    plan.estimates[dm.STREAM_COMPANIONS_UNPINNED_KEY] = 1
    dm.apply_memory_plan(pipe, plan, device = "cuda")
    assert len(given) == 1 + oom_first
    assert returned == [pipe.transformer] * oom_first
    assert all(k["stream_companions_unpinned"] for k in given)


def test_group_offload_defers_the_connector_pin_with_the_background_pins(monkeypatch):
    calls, deferred = _stub_group(monkeypatch, 1 << 20, defer = True)
    pipe = _pipe()
    pipe._unsloth_background_pin_request = True
    monkeypatch.setattr(dm, "_BACKGROUND_PIN_REQUEST_ATTR", "_unsloth_background_pin_request")
    assert dm._apply_group_offload(pipe, "cuda", None)
    assert _hooks(calls)[id(pipe.connectors)][:2] == ("leaf_level", True)
    assert any(m is pipe.connectors for m in deferred)


@pytest.mark.parametrize("why", ["group_switch", "stream_switch", "resident_dit", "no_stream"])
def test_connectors_stay_resident_off_the_streamed_dit_group_tier(monkeypatch, why):
    calls, _ = _stub_group(monkeypatch, 1 << 20)
    kwargs = {}
    if why == "group_switch":
        monkeypatch.setenv(_GROUP_ENV, "0")
    elif why == "stream_switch":
        monkeypatch.setenv(_STREAM_ENV, "0")
    elif why == "resident_dit":
        kwargs = dict(stream_text_encoders = True, stream_transformer = False)
    else:
        # integrated GPU: no copy stream, moving them frees nothing
        monkeypatch.setattr(dm, "host_pinning_allowed", lambda *a, **k: False)
    pipe = _pipe()
    dm._apply_group_offload(pipe, "cuda", None, **kwargs)
    assert all(m is not pipe.connectors for m, *_ in calls)
    assert pipe.connectors.moved_to


def test_a_connector_hook_failure_keeps_them_resident(monkeypatch):
    calls, _ = _stub_group(monkeypatch, 1 << 20)
    pipe = _pipe()
    real = dm._apply_group_offloading_packed

    def packed(apply, module, kwargs, logger):
        if module is pipe.connectors:
            raise RuntimeError("refused")
        return real(apply, module, kwargs, logger)

    monkeypatch.setattr(dm, "_apply_group_offloading_packed", packed)
    monkeypatch.setattr(dm, "_remove_group_offload_hooks", lambda module: None)
    assert dm._apply_group_offload(pipe, "cuda", None)
    assert pipe.connectors.moved_to


def test_calibration_key_separates_streamed_and_resident_connectors(monkeypatch):
    import core.inference.video as video

    pipe = _pipe()
    monkeypatch.setattr(video, "_video_group_hooked", lambda module: True)
    streamed = video._video_calibration_companions(pipe)
    monkeypatch.setattr(video, "_video_group_hooked", lambda module: False)
    resident = video._video_calibration_companions(pipe)
    assert streamed == {"run_once_companions": "streamed"}
    assert resident == {"run_once_companions": "resident"}
    from core.inference.video_stream_residency import calibration_key

    assert calibration_key("ltx-2.5", "r", "group", "cuda:0", **streamed) != calibration_key(
        "ltx-2.5", "r", "group", "cuda:0", **resident
    )


def test_calibration_key_is_unchanged_without_run_once_companions():
    import inspect

    import core.inference.video as video

    pipe = _pipe()
    del pipe.components["connectors"]
    assert video._video_calibration_companions(pipe) == {}
    assert "**_video_calibration_companions(state.pipe)" in inspect.getsource(video)
