# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Resident video VAE decodes untiled when it fits, tiled otherwise, and falls back to tiled on OOM."""

import threading
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from core.inference import video_vae_untiled as U


class FakeVAE:
    def __init__(
        self,
        oom_untiled = False,
        dtype = torch.float16,
        error = None,
    ):
        self.error = error
        self.decoder = torch.nn.Conv3d(1, 1, 1).to(dtype)
        self.use_tiling = True
        self.calls = []
        self.oom_untiled = oom_untiled

    def decode(
        self,
        z,
        return_dict = False,
    ):
        self.calls.append(self.use_tiling)
        if not self.use_tiling and self.error is not None:
            raise self.error
        if not self.use_tiling and self.oom_untiled:
            raise torch.cuda.OutOfMemoryError("fake")
        return ("tiled" if self.use_tiling else "untiled",)


def _pipe(vae):
    return types.SimpleNamespace(vae = vae)


WAN = "wan2.2-ti2v-5b"
Z = torch.zeros(1, 48, 31, 44, 80)


def test_untiled_when_it_fits(monkeypatch):
    vae = FakeVAE()
    monkeypatch.setattr(U, "_free_bytes", lambda device: 100 * 2**30)
    assert U.install_untiled_decode(_pipe(vae), WAN)
    assert vae.decode(Z, return_dict = False) == ("untiled",)
    assert vae.use_tiling is True
    assert vae.decode._unsloth_untiled_stats == {
        "untiled": 1,
        "tiled": 0,
        "wide": 0,
        "oom_fallback": 0,
        "paired": 0,
    }


def test_tiled_when_it_does_not_fit(monkeypatch):
    vae = FakeVAE()
    need = U.untiled_decode_bytes(WAN, tuple(Z.shape))
    monkeypatch.setattr(U, "_free_bytes", lambda device: need)
    assert U.install_untiled_decode(_pipe(vae), WAN)
    assert vae.decode(Z) == ("tiled",)
    assert vae.calls == [True]


def test_tiled_when_memory_unreadable(monkeypatch):
    vae = FakeVAE()
    monkeypatch.setattr(U, "_free_bytes", lambda device: None)
    U.install_untiled_decode(_pipe(vae), WAN)
    assert vae.decode(Z) == ("tiled",)


def test_oom_falls_back_to_tiled(monkeypatch):
    vae = FakeVAE(oom_untiled = True)
    monkeypatch.setattr(U, "_free_bytes", lambda device: 100 * 2**30)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    U.install_untiled_decode(_pipe(vae), WAN)
    assert vae.decode(Z) == ("tiled",)
    assert vae.calls == [False, True]
    assert vae.use_tiling is True
    assert vae.decode._unsloth_untiled_stats["oom_fallback"] == 1


def test_not_installed_for_unmeasured_family_or_untiled_vae_or_env(monkeypatch):
    assert not U.install_untiled_decode(_pipe(FakeVAE()), "hunyuanvideo-1.5")
    vae = FakeVAE()
    vae.use_tiling = False
    assert not U.install_untiled_decode(_pipe(vae), WAN)
    monkeypatch.setenv(U.UNTILED_ENV, "0")
    assert not U.install_untiled_decode(_pipe(FakeVAE()), WAN)


def test_install_is_idempotent(monkeypatch):
    vae = FakeVAE()
    monkeypatch.setattr(U, "_free_bytes", lambda device: 100 * 2**30)
    assert U.install_untiled_decode(_pipe(vae), WAN)
    first = vae.decode
    assert U.install_untiled_decode(_pipe(vae), WAN)
    assert vae.decode is first


def test_estimate_scales_with_latent_area_and_output_frames():
    a = U.untiled_decode_bytes(WAN, (1, 48, 31, 44, 80))
    b = U.untiled_decode_bytes(WAN, (1, 48, 5, 44, 80))
    c = U.untiled_decode_bytes(WAN, (1, 48, 31, 88, 80))
    assert c == 2 * a
    # 121 -> 17 frames: only the RGB output (held twice) shrinks.
    assert a - b == 2 * 3 * (121 - 17) * 704 * 1280 * 2
    long = U.untiled_decode_bytes(WAN, (1, 48, 256, 44, 80))
    assert long - b >= 10 * 2**30 - 2 * 3 * 17 * 704 * 1280 * 2
    assert U.untiled_decode_bytes("nope", (1, 48, 31, 44, 80)) is None


def test_fp32_decoder_needs_twice_the_fp16_estimate(monkeypatch):
    # Wan's untiled fp32 decode peaks ~2x fp16, so an fp16-sized gate must not go untiled.
    fp16_gate = U.untiled_decode_bytes(WAN, tuple(Z.shape)) * U._MARGIN + U._MARGIN_BYTES
    monkeypatch.setattr(U, "_free_bytes", lambda device: int(fp16_gate) + 1)
    half, full = FakeVAE(), FakeVAE(dtype = torch.float32)
    U.install_untiled_decode(_pipe(half), WAN)
    U.install_untiled_decode(_pipe(full), WAN)
    assert half.decode(Z) == ("untiled",)
    assert full.decode(Z) == ("tiled",)
    assert U.untiled_decode_bytes(WAN, tuple(Z.shape), itemsize = 4) == 2 * U.untiled_decode_bytes(
        WAN, tuple(Z.shape)
    )


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("HIP out of memory. Tried to allocate 2.00 GiB"),
        RuntimeError("compile failed"),
    ],
)
def test_wrapped_or_backend_oom_falls_back_other_errors_raise(monkeypatch, error):
    if error.args[0] == "compile failed":
        error.__cause__ = torch.cuda.OutOfMemoryError("inner")
    vae = FakeVAE(error = error)
    monkeypatch.setattr(U, "_free_bytes", lambda device: 100 * 2**30)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    U.install_untiled_decode(_pipe(vae), WAN)
    assert vae.decode(Z) == ("tiled",)
    assert vae.use_tiling is True


def test_non_oom_error_raises_and_restores_tiling(monkeypatch):
    vae = FakeVAE(error = ValueError("bad latent"))
    monkeypatch.setattr(U, "_free_bytes", lambda device: 100 * 2**30)
    U.install_untiled_decode(_pipe(vae), WAN)
    with pytest.raises(ValueError):
        vae.decode(Z)
    assert vae.use_tiling is True


def test_estimate_that_ran_out_of_memory_is_not_retried_untiled(monkeypatch):
    vae = FakeVAE(oom_untiled = True)
    monkeypatch.setattr(U, "_free_bytes", lambda device: 100 * 2**30)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    U.install_untiled_decode(_pipe(vae), WAN)
    assert vae.decode(Z) == ("tiled",)
    assert vae.decode(Z) == ("tiled",)
    assert vae.calls == [False, True, True]
    assert vae.decode._unsloth_untiled_stats["oom_fallback"] == 1
    vae.decode(torch.zeros(1, 48, 2, 44, 80))
    assert vae.calls[-2:] == [False, True]


def test_wrapper_survives_a_compile_fallback_replacing_the_slot(monkeypatch):
    # _guard_compiled_decode writes its eager decode back into vae.decode when the compile fails mid-call.
    vae = FakeVAE()
    monkeypatch.setattr(U, "_free_bytes", lambda device: 100 * 2**30)
    eager = vae.decode

    def compiled_then_fails(z, *args, **kwargs):
        vae.decode = eager
        return eager(z, *args, **kwargs)

    vae.decode = compiled_then_fails
    U.install_untiled_decode(_pipe(vae), WAN)
    wrapper = vae.decode
    assert wrapper(Z) == ("untiled",)
    assert vae.decode is wrapper
    assert vae.decode(Z) == ("untiled",)


def test_free_bytes_does_not_count_graph_held_cache(monkeypatch):
    torch = pytest.importorskip("torch")
    import core.inference.diffusion_memory as dm

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1000 * 2**20, 0))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: 600 * 2**20)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: 0)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(dm, "user_budget_reserve_bytes", lambda device, total: 0)
    monkeypatch.setattr(dm, "_graph_held_cache_bytes", lambda device = None: 500 * 2**20)
    assert U._free_bytes(torch.device("cuda", 0)) == 1100 * 2**20


def test_free_bytes_on_a_cpu_host_reads_usable_host_ram(monkeypatch):
    import core.inference.diffusion_memory as dm

    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device = None: pytest.fail("no CUDA read for a CPU decode")
    )
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 40 * 1024)
    assert U._free_bytes(torch.device("cpu")) == 40 * 2**30
    assert U._free_bytes("cpu") == 40 * 2**30
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: None)
    assert U._free_bytes(torch.device("cpu")) is None


def test_cpu_decode_untiled_only_when_host_ram_fits(monkeypatch):
    import core.inference.diffusion_memory as dm

    z = torch.zeros(1, 48, 2, 32, 56)  # Wan2.2 896x512, 5 frames
    need = U.untiled_decode_bytes(WAN, tuple(z.shape), itemsize = 4)
    gate_mib = int((need * U._MARGIN + U._MARGIN_BYTES) / 2**20)
    monkeypatch.setenv(
        U.STICKY_PLAN_ENV, "0"
    )  # the gate itself, per call (a kept plan would repeat the first)
    vae = FakeVAE(dtype = torch.float32)
    U.install_untiled_decode(_pipe(vae), WAN)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: gate_mib + 1)
    assert vae.decode(z) == ("untiled",)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: gate_mib - 1)
    assert vae.decode(z) == ("tiled",)
    assert vae.use_tiling is True


def test_cpu_allocator_refusal_falls_back_to_tiled(monkeypatch):
    monkeypatch.setattr(U, "_free_bytes", lambda device: 100 * 2**30)
    err = RuntimeError(
        "[enforce fail at alloc_cpu.cpp:121] DefaultCPUAllocator: not enough memory: you tried to allocate 9663676416 bytes."
    )
    vae = FakeVAE(error = err)
    U.install_untiled_decode(_pipe(vae), WAN)
    assert vae.decode(Z) == ("tiled",)
    assert vae.calls == [False, True]
    assert vae.use_tiling is True


@pytest.mark.parametrize(
    "err",
    [
        RuntimeError(
            "[enforce fail at alloc_cpu.cpp:127] err == 0. DefaultCPUAllocator: can't allocate memory: you tried to "
            "allocate 9663676416 bytes. Error code 12 (Cannot allocate memory)"
        ),
        RuntimeError("decode failed"),
    ],
    ids = ["posix_enomem", "wrapped"],
)
def test_posix_cpu_allocator_refusal_falls_back_to_tiled(monkeypatch, err):
    if str(err) == "decode failed":
        err.__cause__ = RuntimeError(
            "DefaultCPUAllocator: can't allocate memory: you tried to allocate 1 bytes."
        )
    monkeypatch.setattr(U, "_free_bytes", lambda device: 100 * 2**30)
    vae = FakeVAE(error = err)
    U.install_untiled_decode(_pipe(vae), WAN)
    assert vae.decode(Z) == ("tiled",)
    assert vae.calls == [False, True]
    assert vae.use_tiling is True


class _RefusingVAE(FakeVAE):
    def decode(
        self,
        z,
        return_dict = False,
    ):
        self.calls.append(self.use_tiling)
        if not self.use_tiling:
            torch.empty(
                2**60, dtype = torch.uint8
            )  # past any address space: the real allocator refuses
        return ("tiled",)


def test_real_cpu_allocator_refusal_falls_back_to_tiled(monkeypatch):
    monkeypatch.setattr(U, "_free_bytes", lambda device: 100 * 2**30)
    vae = _RefusingVAE()
    U.install_untiled_decode(_pipe(vae), WAN)
    assert vae.decode(Z) == ("tiled",)
    assert vae.calls == [False, True]


def test_unrelated_runtime_error_still_raises(monkeypatch):
    monkeypatch.setattr(U, "_free_bytes", lambda device: 100 * 2**30)
    vae = FakeVAE(error = RuntimeError("shape mismatch"))
    U.install_untiled_decode(_pipe(vae), WAN)
    with pytest.raises(RuntimeError, match = "shape mismatch"):
        vae.decode(Z)


class CpuOffload:
    def __init__(
        self,
        prev_model,
        vae,
        fail = False,
    ):
        self.prev_module_hook = types.SimpleNamespace(model = prev_model)
        self.vae = vae
        self.fail = fail
        self.calls = 0

    def pre_forward(self, module, *args, **kwargs):
        self.calls += 1
        if self.fail:
            raise RuntimeError("hook")
        self.prev_module_hook.model.to_empty(device = "cpu")
        return args, kwargs


class HookedVAE(FakeVAE):
    def parameters(self):
        return self.decoder.parameters()

    def decode(
        self,
        z,
        return_dict = False,
    ):
        self._hf_hook.pre_forward(self)
        return super().decode(z, return_dict = return_dict)


def _offloaded_pipe(fail = False):
    denoiser = torch.nn.Linear(4, 4, device = "meta")  # "on the card": any non-host device
    vae = HookedVAE()
    vae._hf_hook = CpuOffload(denoiser, vae, fail = fail)
    need = U.untiled_decode_bytes(WAN, tuple(Z.shape))
    big = int(need * U._MARGIN + U._MARGIN_BYTES) + 2**30

    def free(device):
        resident = next(denoiser.parameters()).device.type != "cpu"
        return big - 8 * 2**30 if resident else big

    return vae, denoiser, free


def test_fit_check_reads_free_memory_after_the_denoiser_offload(monkeypatch):
    vae, denoiser, free = _offloaded_pipe()
    monkeypatch.setattr(U, "_free_bytes", free)
    assert U.install_untiled_decode(_pipe(vae), WAN)
    assert vae.decode(Z) == ("untiled",)
    assert next(denoiser.parameters()).device.type == "cpu"
    # once here, then the decode's own hook call (which finds everything in place)
    assert vae._hf_hook.calls == 2
    assert vae.calls == [False]


def test_fit_check_offload_kill_switch_reads_before_the_hook(monkeypatch):
    monkeypatch.setenv(U.FREE_AFTER_OFFLOAD_ENV, "0")
    vae, _denoiser, free = _offloaded_pipe()
    monkeypatch.setattr(U, "_free_bytes", free)
    assert U.install_untiled_decode(_pipe(vae), WAN)
    assert vae.decode(Z) == ("tiled",)
    assert vae._hf_hook.calls == 1


def test_fit_check_skips_the_hook_once_offloaded_and_survives_a_failing_hook(monkeypatch):
    vae, denoiser, free = _offloaded_pipe()
    denoiser.to_empty(device = "cpu")
    vae.decoder = vae.decoder.to("meta")  # the VAE already on the card
    assert U.run_offload_hook_first(vae) is False
    assert vae._hf_hook.calls == 0
    failing, _d, free = _offloaded_pipe(fail = True)
    assert U.run_offload_hook_first(failing) is False
    plain = FakeVAE()
    assert U.run_offload_hook_first(plain) is False


def _measured_room(
    monkeypatch,
    capability = (12, 0),
    rocm = False,
    platform = "linux",
    wsl2 = False,
):
    from core.inference import diffusion_memory, rocm_bf16

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: capability)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda t: rocm)
    monkeypatch.setattr(U.sys, "platform", platform)
    monkeypatch.setattr(diffusion_memory, "_is_wsl2", lambda: wsl2)


CUDA = types.SimpleNamespace(type = "cuda", index = 0)


def test_wan22_5b_asks_for_its_measured_peak_on_an_rtx_card(monkeypatch):
    # RTX 5060 Ti 16 GB, 1280x704x121: 11630 MiB reserved; 13808 MiB are free on an RTX 4070 Ti Super.
    _measured_room(monkeypatch)
    need = U.untiled_decode_bytes(WAN, tuple(Z.shape))
    asked = U._needed_bytes(WAN, need, tuple(Z.shape), 2, CUDA) >> 20
    assert 11630 + 512 <= asked <= 13151  # what a 16 GB card with only the VAE on it has left
    assert int(need * U._MARGIN + U._MARGIN_BYTES) >> 20 > 13808


@pytest.mark.parametrize(
    "kw,itemsize,env",
    [
        ({"platform": "win32"}, 2, None),
        ({"wsl2": True}, 2, None),
        ({"rocm": True}, 2, None),
        ({"capability": (7, 5)}, 2, None),
        ({}, 4, None),
        ({}, 2, "0"),
    ],
)
def test_unmeasured_setups_keep_the_generic_allowance(monkeypatch, kw, itemsize, env):
    _measured_room(monkeypatch, **kw)
    if env is not None:
        monkeypatch.setenv(U.MEASURED_MARGIN_ENV, env)
    assert U._needed_bytes(WAN, 2**30, tuple(Z.shape), itemsize, CUDA) == int(
        2**30 * U._MARGIN + U._MARGIN_BYTES
    )


@pytest.mark.parametrize(
    "shape,measured",
    [
        ((1, 48, 31, 44, 80), True),
        ((1, 48, 31, 80, 44), True),
        ((1, 48, 11, 30, 52), True),
        ((1, 48, 32, 44, 80), False),
        ((1, 48, 61, 30, 52), False),
        ((1, 48, 31, 46, 80), False),
        ((2, 48, 31, 44, 80), False),
    ],
)
def test_a_clip_past_the_measured_ones_keeps_the_generic_allowance(monkeypatch, shape, measured):
    _measured_room(monkeypatch)
    generic = int(2**30 * U._MARGIN + U._MARGIN_BYTES)
    assert (U._needed_bytes(WAN, 2**30, shape, 2, CUDA) < generic) is measured


def test_only_wan22_5b_has_a_measured_allowance(monkeypatch):
    _measured_room(monkeypatch)
    assert set(U._MEASURED_MARGIN) == {WAN}


def test_a_tiled_plan_kept_under_the_generic_allowance_is_picked_anew(monkeypatch, tmp_path):
    monkeypatch.setenv(U.PLAN_STORE_ENV, str(tmp_path / "plans.json"))
    _measured_room(monkeypatch)
    monkeypatch.setattr(U, "_decode_device", lambda vae, z: CUDA)
    monkeypatch.setattr(U, "_plan_key", lambda *a: "card|shape")
    monkeypatch.setattr(U, "_plan_budget", lambda pipe, device: 13151 * 2**20)
    monkeypatch.setattr(U, "_free_bytes", lambda device: 13808 * 2**20)

    def decode():
        vae = FakeVAE()
        assert U.install_untiled_decode(_pipe(vae), WAN)
        return vae.decode(Z, return_dict = False)

    monkeypatch.setenv(U.MEASURED_MARGIN_ENV, "0")
    assert decode() == ("tiled",)
    monkeypatch.delenv(U.MEASURED_MARGIN_ENV)
    assert decode() == ("untiled",)
    monkeypatch.setenv(U.MEASURED_MARGIN_ENV, "0")
    assert decode() == ("tiled",)  # and the switch finds its own plan again


def test_running_out_of_memory_under_the_measured_allowance_still_decodes_tiled(monkeypatch):
    _measured_room(monkeypatch)
    monkeypatch.setattr(U, "_decode_device", lambda vae, z: CUDA)
    monkeypatch.setattr(U, "_plan_key", lambda *a: None)
    monkeypatch.setattr(U, "_free_bytes", lambda device: 13808 * 2**20)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    vae = FakeVAE(oom_untiled = True)
    assert U.install_untiled_decode(_pipe(vae), WAN)
    assert vae.decode(Z, return_dict = False) == ("tiled",)
    assert vae.decode._unsloth_untiled_stats["oom_fallback"] == 1


def test_the_measured_need_is_checked_against_the_memory_free_at_decode_time(monkeypatch, tmp_path):
    monkeypatch.setenv(U.PLAN_STORE_ENV, str(tmp_path / "plans.json"))
    _measured_room(monkeypatch)
    monkeypatch.setattr(U, "_decode_device", lambda vae, z: CUDA)
    monkeypatch.setattr(U, "_plan_key", lambda *a: "card|shape")
    monkeypatch.setattr(U, "_plan_budget", lambda pipe, device: 13151 * 2**20)
    asked = U._needed_bytes(
        WAN, U.untiled_decode_bytes(WAN, tuple(Z.shape)), tuple(Z.shape), 2, CUDA
    )
    free = [asked]
    monkeypatch.setattr(U, "_free_bytes", lambda device: free[0])
    vae = FakeVAE()
    assert U.install_untiled_decode(_pipe(vae), WAN)
    assert vae.decode(Z, return_dict = False) == ("untiled",)
    free[0] = asked - 2**20  # another program took memory: the card size has not changed
    assert vae.decode(Z, return_dict = False) == ("tiled",)
    free[0] = asked  # and gave it back: the kept plan runs again
    assert vae.decode(Z, return_dict = False) == ("untiled",)
    assert vae.decode._unsloth_untiled_stats["oom_fallback"] == 0


def test_a_card_that_already_decoded_whole_keeps_its_free_memory_check(monkeypatch, tmp_path):
    monkeypatch.setenv(U.PLAN_STORE_ENV, str(tmp_path / "plans.json"))
    _measured_room(monkeypatch)
    monkeypatch.setattr(U, "_decode_device", lambda vae, z: CUDA)
    monkeypatch.setattr(U, "_plan_key", lambda *a: "card|shape")
    monkeypatch.setenv(U.PAIR_FRAMES_ENV, "0")
    need = U.untiled_decode_bytes(WAN, tuple(Z.shape))
    monkeypatch.setattr(U, "_plan_budget", lambda pipe, device: 20 * 2**30)
    monkeypatch.setattr(U, "_free_bytes", lambda device: need + 2**20)
    assert need + 2**20 < U._needed_bytes(WAN, need, tuple(Z.shape), 2, CUDA)
    for env in ("0", "1"):
        monkeypatch.setenv(U.MEASURED_MARGIN_ENV, env)
        vae = FakeVAE()
        assert U.install_untiled_decode(_pipe(vae), WAN)
        assert vae.decode(Z, return_dict = False) == ("untiled",)


@pytest.mark.parametrize(
    "card_mib,smi_mib,way",
    [
        (13151, 13820, "untiled"),
        (
            13151,
            11004,
            "tiled",
        ),  # torch still reports 13808 MiB: another program's memory is not in it
        (13151, None, "tiled"),  # nvidia-smi unreadable: the generic allowance, as before
        (
            22000,
            11004,
            "untiled",
        ),  # this card decoded whole before: its own check, nvidia-smi not asked
    ],
)
def test_windows_counts_what_other_programs_hold(monkeypatch, tmp_path, card_mib, smi_mib, way):
    from core.inference import diffusion_device, diffusion_memory

    monkeypatch.setenv(U.PLAN_STORE_ENV, str(tmp_path / "plans.json"))
    monkeypatch.setenv(U.PAIR_FRAMES_ENV, "0")
    _measured_room(monkeypatch, platform = "win32")
    monkeypatch.setattr(U, "_decode_device", lambda vae, z: CUDA)
    monkeypatch.setattr(U, "_plan_key", lambda *a: "card|shape")
    monkeypatch.setattr(U, "_plan_budget", lambda pipe, device: card_mib * 2**20)
    monkeypatch.setattr(U, "_free_bytes", lambda device: 13808 * 2**20)
    asked = []
    monkeypatch.setattr(
        diffusion_device,
        "smi_free_total_mib",
        lambda ordinal, unreserved: asked.append((ordinal, unreserved)) or (smi_mib, 16311),
    )
    monkeypatch.setattr(diffusion_memory, "cuda_reusable_cache_bytes", lambda device: 0)
    monkeypatch.setattr(diffusion_memory, "user_budget_reserve_bytes", lambda device, total: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: types.SimpleNamespace(total_memory = 16311 * 2**20),
    )
    vae = FakeVAE()
    assert U.install_untiled_decode(_pipe(vae), WAN)
    assert vae.decode(Z, return_dict = False) == (way,)
    assert asked == ([] if card_mib == 22000 else [(0, True)])
    assert U._WINDOWS_FREE.get() is None  # one decode's reading is not used for the next


def test_a_short_windows_reading_is_not_kept_for_later_clips(monkeypatch, tmp_path):
    monkeypatch.setenv(U.PLAN_STORE_ENV, str(tmp_path / "plans.json"))
    monkeypatch.setenv(U.PAIR_FRAMES_ENV, "0")
    _measured_room(monkeypatch, platform = "win32")
    monkeypatch.setattr(U, "_decode_device", lambda vae, z: CUDA)
    monkeypatch.setattr(U, "_plan_key", lambda *a: "card|shape")
    monkeypatch.setattr(U, "_free_bytes", lambda device: 13808 * 2**20)
    held = [None]
    monkeypatch.setattr(U, "_windows_free_bytes", lambda device: held[0])
    for budget in (13151 * 2**20, None):
        monkeypatch.setattr(U, "_plan_budget", lambda pipe, device: budget)
        (tmp_path / "plans.json").unlink(missing_ok = True)
        for mib, way in ((11004, "tiled"), (None, "tiled"), (13820, "untiled"), (11004, "tiled")):
            held[0] = None if mib is None else mib * 2**20
            vae = FakeVAE()  # a new process: only the stored plan is left
            assert U.install_untiled_decode(_pipe(vae), WAN)
            assert vae.decode(Z, return_dict = False) == (way,)


def test_a_hanging_nvidia_smi_holds_up_one_decode_for_a_moment_only(monkeypatch):
    from core.inference import diffusion_device

    release, asked = threading.Event(), []

    def hang(ordinal, unreserved):
        asked.append(ordinal)
        release.wait(30)
        return 13820, 16311

    monkeypatch.setattr(U, "_SMI_WAIT_S", 0.05)
    monkeypatch.setattr(U, "_smi_reader", None)
    monkeypatch.setattr(diffusion_device, "smi_free_total_mib", hang)
    assert U._smi_free_mib(0) is None
    assert U._smi_free_mib(0) is None
    assert asked == [0]  # the hanging read is not joined by a second one
    release.set()
    U._smi_reader.join(30)
    monkeypatch.setattr(U, "_SMI_WAIT_S", 30)
    assert U._smi_free_mib(0) == 13820


def test_windows_reads_no_free_memory_for_other_families(monkeypatch):
    _measured_room(monkeypatch, platform = "win32")
    monkeypatch.setattr(U, "_windows_free_bytes", lambda device: pytest.fail("read"))
    monkeypatch.setattr(U, "_free_bytes", lambda device: 100 * 2**30)
    vae = FakeVAE()
    assert U.install_untiled_decode(_pipe(vae), "wan2.2-t2v-a14b")
    assert vae.decode(torch.zeros(1, 16, 5, 16, 16), return_dict = False) == ("untiled",)


@pytest.mark.parametrize("fail_at", [1, 2, 4])
def test_a_whole_decode_that_runs_out_midway_gives_the_tiled_frames(monkeypatch, fail_at):
    """Another program takes the memory while the clip decodes in one piece: the clip comes out of the same tiles as
    before the measured allowance, bit for bit, with nothing of the failed attempt left in the causal cache."""
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    from test_video_vae_wan_pair_frames import _tiny_wan

    _measured_room(monkeypatch)
    monkeypatch.setattr(U, "_decode_device", lambda vae, z: CUDA)
    monkeypatch.setattr(U, "_plan_key", lambda *a: None)
    monkeypatch.setattr(U, "_decoder_itemsize", lambda vae: 2)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setenv(U.PAIR_FRAMES_ENV, "0")
    z = torch.randn(1, 4, 5, 24, 40, generator = torch.Generator().manual_seed(1))
    need = U.untiled_decode_bytes(WAN, tuple(z.shape), itemsize = 2)
    generic = int(need * U._MARGIN + U._MARGIN_BYTES)
    assert U._needed_bytes(WAN, need, tuple(Z.shape), 2, CUDA) < generic
    monkeypatch.setattr(U, "_free_bytes", lambda device: generic - 2**20)

    def decode(fail_at = None):
        vae = _tiny_wan("wan2.2-5b")
        vae.enable_tiling()
        assert U.install_untiled_decode(_pipe(vae), WAN)
        whole, forward = [0], vae.decoder.forward

        def failing(*args, **kwargs):
            if not vae.use_tiling:
                whole[0] += 1
                if whole[0] == fail_at:
                    raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return forward(*args, **kwargs)

        monkeypatch.setattr(vae.decoder, "forward", failing)
        with torch.no_grad():
            return vae.decode(z).sample, vae, whole[0]

    monkeypatch.setenv(U.MEASURED_MARGIN_ENV, "0")
    before, vae, whole = decode()
    assert whole == 0 and vae._unsloth_untiled_stats["tiled"] == 1
    wide = vae._unsloth_untiled_stats["wide"]
    monkeypatch.delenv(U.MEASURED_MARGIN_ENV)
    after, vae, whole = decode(fail_at)
    stats = vae._unsloth_untiled_stats
    assert whole == fail_at and stats["oom_fallback"] == 1 and stats["untiled"] == 0
    assert stats["wide"] == wide == 1
    assert torch.equal(after, before)
    assert vae.use_tiling and all(c is None for c in vae._feat_map)
