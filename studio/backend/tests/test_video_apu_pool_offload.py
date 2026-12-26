# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import types

import pytest

import core.inference.diffusion_memory as dm
import core.inference.video as V
from core.inference.diffusion_device import DiffusionDeviceTarget
from core.inference.diffusion_memory import DeviceMemory, UnifiedMemoryShortfallError
from .test_diffusion_apu_pool_offload import OVERRIDE, SWITCH, _pc
from .test_diffusion_apu_pool_windows import SHARE, STILL_REFUSED, _windows_pc
from .test_video_backend import fake_runtime  # noqa: F401 - fixture

GIB = 1024
GB = 1000**3
WAN_5B = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
LTX_25 = "Lightricks/LTX-2.5-Diffusers"


def _target(
    monkeypatch,
    device = "cuda",
    backend = "rocm",
    vendor = "amd",
):
    import torch

    target = DiffusionDeviceTarget(
        device = device,
        dtype = torch.bfloat16,
        backend = backend,
        vendor = vendor,
        supports_model_cpu_offload = device == "cuda",
        supports_default_torch_compile = False,
        supports_pinned_transfer = False,
        ordinal = 0 if device == "cuda" else None,
    )
    monkeypatch.setattr(V, "resolve_diffusion_device_target", lambda **_k: target)
    return target


def _load(
    monkeypatch,
    tmp_path,
    *,
    denoiser_gib = 2.0,
    backend = None,
):
    _target(monkeypatch)
    ckpt = tmp_path / "wan2.2-ti2v-5b-Q8_0.gguf"
    ckpt.write_bytes(b"gguf")
    monkeypatch.setattr(V, "estimate_gguf_resident_mib", lambda _mib: int(denoiser_gib * GIB))
    monkeypatch.setattr(V.VideoBackend, "_resolve_checkpoint_path", lambda self, *a, **k: ckpt)
    plans = []

    def apply(pipe, plan, *a, **k):
        plans.append(plan)
        return plan.offload_policy, bool(plan.vae_tiling)

    monkeypatch.setattr(V, "apply_memory_plan", apply)
    backend = backend or V.VideoBackend()
    status = backend.load_pipeline(
        str(tmp_path),
        gguf_filename = ckpt.name,
        base_repo = WAN_5B,
        family_override = "wan2.2-ti2v-5b",
        model_kind = "gguf",
        text_encoder_quant = "none",
        local_files_only = True,
    )
    return status, plans


def test_a_video_model_past_the_gpu_half_loads_from_the_other_half(
    fake_runtime, monkeypatch, tmp_path
):
    _pc(monkeypatch, ram_gib = 32)
    status, plans = _load(monkeypatch, tmp_path)
    assert status["loaded"] is True and status["offload_policy"] != "none"
    assert plans[-1].device_memory.memory_kind == "discrete_vram"
    assert dm._APU_POOL_CARD.get() is None


def test_a_video_model_that_fits_is_planned_once_and_stays_on_the_gpu(
    fake_runtime, monkeypatch, tmp_path
):
    _pc(monkeypatch, ram_gib = 64)
    status, plans = _load(monkeypatch, tmp_path)
    assert status["loaded"] is True and status["offload_policy"] == "none"
    assert len(plans) == 1 and plans[0].device_memory.memory_kind == "unified_memory"


@pytest.mark.parametrize(
    "pc",
    [
        dict(ram_gib = 32, ram_free_gib = 18),
        dict(ram_gib = 16, pool_gib = 15.5),
        dict(ram_gib = 32, platform = "win32"),
        dict(ram_gib = 32, rocm = False),
    ],
    ids = ["too little RAM", "the whole RAM is the GPU's", "Windows", "NVIDIA shared memory"],
)
def test_the_refusal_stands(fake_runtime, monkeypatch, tmp_path, pc):
    _pc(monkeypatch, **pc)
    with pytest.raises(UnifiedMemoryShortfallError, match = "unified memory") as caught:
        _load(monkeypatch, tmp_path)
    assert type(caught.value) is UnifiedMemoryShortfallError


def test_windows_loads_from_the_other_half_as_images_do(fake_runtime, monkeypatch, tmp_path):
    _windows_pc(monkeypatch, ram_free_gib = 29, commit_gib = 40)
    status, plans = _load(monkeypatch, tmp_path)
    assert status["loaded"] is True and status["offload_policy"] != "none"
    card = plans[-1].device_memory
    # the part of the shared memory that Windows really lets the GPU use, not the driver's larger number
    assert (card.memory_kind, card.free_mib, card.total_mib) == (
        "discrete_vram",
        SHARE - 180,
        SHARE,
    )
    assert dm._APU_POOL_CARD.get() is None


@pytest.mark.parametrize("why", STILL_REFUSED)
def test_windows_keeps_the_refusal(fake_runtime, monkeypatch, tmp_path, why):
    _windows_pc(monkeypatch, **{"ram_free_gib": 29, "commit_gib": 40, **STILL_REFUSED[why]})
    with pytest.raises(UnifiedMemoryShortfallError, match = "unified memory"):
        _load(monkeypatch, tmp_path)


def test_the_windows_switch_restores_the_refusal(fake_runtime, monkeypatch, tmp_path):
    monkeypatch.setenv(dm.APU_POOL_WINDOWS_VIDEO_ENV, "0")
    _windows_pc(monkeypatch, ram_free_gib = 29, commit_gib = 40)
    with pytest.raises(UnifiedMemoryShortfallError, match = "unified memory"):
        _load(monkeypatch, tmp_path)


def test_a_video_load_that_windows_lets_through_is_unchanged(fake_runtime, monkeypatch, tmp_path):
    _windows_pc(monkeypatch, total = 36915, share = (30500, 31576), ram_free_gib = 58)
    status, plans = _load(monkeypatch, tmp_path)
    assert status["offload_policy"] == "none" and len(plans) == 1
    assert plans[0].device_memory.memory_kind == "unified_memory"


def test_a_64_gb_windows_pc_hears_before_the_download_what_loads(monkeypatch, sizes):
    def ask(ram_free_gib):
        _windows_pc(
            monkeypatch,
            total = 36915,
            share = (30576, 31576),
            ram_free_gib = ram_free_gib,
            commit_gib = ram_free_gib + 4,
        )
        _target(monkeypatch)
        plan = V.replans_video_on_apu_pool(lambda: False)(
            lambda _self: (
                _early("ltx-2.5", LTX_25, kind = "gguf", file_gb = 16.0),
                dm.apu_pool_is_card(),
            )
        )
        return plan(None)

    assert ask(58) == (None, True)
    message, _as_card = ask(40)
    assert "'ltx-2.5' needs about" in message


@pytest.mark.parametrize(
    "repo, gguf, refused",
    [
        ("Lightricks/LTX-2", None, True),
        ("Wan-AI/Wan2.1-T2V-14B-Diffusers", None, True),
        ("Wan-AI/Wan2.2-T2V-A14B-Diffusers", None, True),
        ("unsloth/LTX-2.3-GGUF", "distilled-1.1/ltx-2.3-22b-distilled-1.1-Q4_K_M.gguf", False),
        ("unsloth/LTX-2.5-GGUF", "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf", True),
        (WAN_5B, None, False),
    ],
)
@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_an_unmeasured_or_too_large_model_keeps_its_refusal_on_windows(
    monkeypatch, platform, repo, gguf, refused
):
    monkeypatch.setattr(dm.sys, "platform", platform)
    seen = []
    load = V.replans_video_on_apu_pool(V._keeps_the_windows_refusal)(
        lambda _self, repo_id, **_k: seen.append(dm._APU_POOL_CARD.get())
    )
    load(None, repo, gguf_filename = gguf)
    assert seen == [None if refused and platform == "win32" else False]


@pytest.mark.parametrize(
    "free_gib, replaced_gib, loads", [(60, 0, True), (38, 0, False), (38, 20, True)]
)
def test_a_linux_pc_with_little_free_ram_hears_it_before_the_download(
    monkeypatch, sizes, free_gib, replaced_gib, loads
):
    """The load judges the free RAM too; the model it replaces is gone by then."""
    _pc(monkeypatch, ram_gib = 64, pool_gib = 24, ram_free_gib = free_gib)
    _target(monkeypatch)
    monkeypatch.setattr(V.VideoBackend, "_outgoing_host_mib", lambda *_a: replaced_gib * GIB)
    ask = V.replans_video_on_apu_pool(lambda: False)(
        lambda _self: _early("ltx-2.5", LTX_25, kind = "gguf", file_gb = 16.0)
    )
    assert (ask(None) is None) is loads


def test_a_clip_on_such_a_windows_pc_stays_inside_the_gpus_share(
    fake_runtime, monkeypatch, tmp_path
):
    """Past the share Windows ends the process instead of reporting an error."""
    import torch

    from core.inference import host_pinning

    share, total = 4 * GIB, 16 * GIB
    _windows_pc(monkeypatch, total = total, share = (share, share), ram_free_gib = 29, commit_gib = 40)
    backend = V.VideoBackend()
    status, _plans = _load(monkeypatch, tmp_path, backend = backend)
    assert status["offload_policy"] != "none"
    monkeypatch.setattr(host_pinning, "rocm_is_integrated", lambda *_a: True)
    device = types.SimpleNamespace(type = "cuda", index = None)
    monkeypatch.setattr(torch, "device", lambda *_a: device, raising = False)
    fractions = []
    for name, value in (
        ("memory_reserved", lambda *_a: 2 << 30),
        ("get_per_process_memory_fraction", lambda *_a: 1.0),
        ("set_per_process_memory_fraction", lambda f, *_a: fractions.append(f)),
    ):
        monkeypatch.setattr(torch.cuda, name, value, raising = False)
    clip = backend.generate(prompt = "a clip", width = 256, height = 256, num_frames = 9, fps = 8)
    assert clip["num_frames"] == 9
    assert fractions == [6 / 16, 1.0]  # 2 GB held and 4 free, although 23 GB of RAM could go


@pytest.mark.parametrize(
    "share, free_gib",
    [((10 * GIB, 31 * GIB), 30), ((2 * GIB, 31 * GIB), 23), (None, 23)],
    ids = ["windows_counts_once", "other_programs_hold_the_rest", "no_reading"],
)
def test_a_clip_counts_the_loaded_model_once(monkeypatch, share, free_gib):
    """The Windows driver takes 20 GiB of weights twice from a 43 GiB pool: 3 GiB free, 10 by Windows' own counter."""
    cuda = types.SimpleNamespace(
        mem_get_info = lambda *_a: (3 * GIB << 20, 43 * GIB << 20),
        memory_reserved = lambda *_a: 20 * GIB << 20,
    )
    monkeypatch.setattr(
        "utils.hardware.trusted_mem_get_info", lambda *_a, **_k: cuda.mem_get_info()
    )
    monkeypatch.setattr("utils.hardware.rocm_windows_apu_own_memory", lambda *_a: None)
    monkeypatch.setattr(dm, "windows_apu_share_mib", lambda *_a, **_k: share)
    monkeypatch.setattr(V, "_user_reserve_bytes", lambda *_a: 0)
    available = V._request_available_bytes(types.SimpleNamespace(type = "cuda", index = 0), cuda)
    assert available == free_gib * GIB << 20


def test_the_switch_restores_the_refusal(fake_runtime, monkeypatch, tmp_path):
    _pc(monkeypatch, ram_gib = 32)
    monkeypatch.setenv(SWITCH, "0")
    with pytest.raises(UnifiedMemoryShortfallError):
        _load(monkeypatch, tmp_path)


def test_load_anyway_keeps_todays_way(fake_runtime, monkeypatch, tmp_path):
    _pc(monkeypatch, ram_gib = 32)
    monkeypatch.setenv(OVERRIDE, "1")
    status, plans = _load(monkeypatch, tmp_path)
    assert status["offload_policy"] == "none"
    assert plans[-1].device_memory.memory_kind == "unified_memory"


def _early(
    fam_name,
    base,
    *,
    kind = "pipeline",
    file_gb = 0.0,
    hub_gb = 0.0,
    **kw,
):
    fam = V._detect_load_family(base, None, fam_name)
    te, _ = V.video_te_quant_request(fam, None, base = base, speed_mode = None)
    return V.VideoBackend()._shortfall_before_download(
        fam,
        kind = kind,
        base = base,
        scheme = kw.get("scheme"),
        checkpoint_bytes = int(file_gb * GB),
        transformer_bytes = int(hub_gb * GB),
        text_encoder_quant = te,
        memory_mode = None,
        gpu_ordinal = None,
        hf_token = None,
        ltx25_dev = False,
    )


@pytest.fixture
def sizes(monkeypatch):
    import core.inference.diffusion_component_sizes as cs
    import core.inference.diffusion_te_prequant as te

    monkeypatch.setattr(cs, "video_components_gb", lambda fam, *_a, **_k: fam.bf16_components_gb)
    scale = {"ltx-2.5": 0.55, "ltx-2": 0.65, "wan2.2-ti2v-5b": 0.65, "wan2.1-t2v-14b": 0.65}
    monkeypatch.setattr(te, "te_prequant_budget_scale", lambda fam, **_k: scale.get(fam.name, 1.0))


@pytest.mark.parametrize(
    "ram_gib, pick",
    [
        (64, dict(fam_name = "wan2.2-ti2v-5b", base = WAN_5B, hub_gb = 20.0)),
        (96, dict(fam_name = "wan2.1-t2v-14b", base = "Wan-AI/Wan2.1-T2V-14B-Diffusers", hub_gb = 57.2)),
        (96, dict(fam_name = "ltx-2.5", base = LTX_25, kind = "gguf", file_gb = 14.0)),
    ],
    ids = ["Wan 5B stored in float32", "Wan 14B stored in float32", "LTX-2.5 GGUF"],
)
def test_a_load_that_fits_is_not_judged_by_its_download_size(monkeypatch, sizes, ram_gib, pick):
    """The Hub's float32 shards are twice what the load holds."""
    _pc(monkeypatch, ram_gib = ram_gib)
    _target(monkeypatch)
    judged = []
    monkeypatch.setattr(V, "apu_pool_takes", lambda plan, **_k: judged.append(plan) or True)
    assert _early(**pick) is None
    assert not judged


def _desktop(monkeypatch, ram_gib, held_gib):
    import utils.hardware as hardware

    pool = ram_gib // 2 * GIB
    free = pool - int(held_gib * GIB)
    monkeypatch.setattr(hardware, "trusted_mem_get_info", lambda *_a: (free << 20, pool << 20))


@pytest.mark.parametrize(
    "ram_gib, desktop_gib, refused, second_run",
    [(32, 1, True, False), (64, 1, False, False), (64, 2.8, False, False), (64, 9, False, True)],
)
def test_a_gguf_gets_its_answer_before_the_download(
    monkeypatch, sizes, ram_gib, desktop_gib, refused, second_run
):
    _pc(monkeypatch, ram_gib = ram_gib)
    _desktop(monkeypatch, ram_gib, desktop_gib)
    _target(monkeypatch)
    ask = dm.replans_on_apu_pool(
        lambda: (_early("ltx-2.5", LTX_25, kind = "gguf", file_gb = 14.0), dm.apu_pool_is_card())
    )
    message, as_card = ask()
    assert (message is not None) is refused
    assert as_card is second_run


def test_a_denoiser_stored_in_fp8_is_judged_by_its_file(monkeypatch, sizes):
    base = "nvidia/Cosmos3-Nano-FP8"
    _pc(monkeypatch, ram_gib = 32)
    _target(monkeypatch)
    plans = []
    monkeypatch.setattr(V, "apu_pool_takes", lambda plan, **_k: plans.append(plan) or True)
    _early("cosmos3-nano", base, hub_gb = 17.0)
    assert plans[0].estimates["model_dense_mib"] < 19 * GIB  # 30 GB in bf16


def test_a_reserve_that_shrinks_with_free_ram_is_no_refusal(monkeypatch, sizes):
    """The reserve is 10% of the pool now, 20% when the whole pool is counted as free."""
    _pc(monkeypatch, ram_gib = 128, pool_gib = 62, ram_free_gib = 73)
    import utils.hardware as hardware

    monkeypatch.setattr(
        hardware, "trusted_mem_get_info", lambda *_a: ((59 * GIB) << 20, (62 * GIB) << 20)
    )
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: 74 * GIB)
    _target(monkeypatch)
    pick = dict(fam_name = "ltx-2.5", base = LTX_25, kind = "gguf", file_gb = 29.0)
    now = dm.snapshot_device_memory(V.resolve_diffusion_device_target())
    assert dm._safe_device_budget_mib(dm.unified_capacity_memory(now)) < dm._safe_device_budget_mib(
        now
    )
    assert _early(**pick) is None


@pytest.mark.parametrize("held_gib, second_run", [(40, False), (0, True)])
def test_the_model_a_load_replaces_does_not_send_it_beside_the_pool(
    monkeypatch, sizes, held_gib, second_run
):
    """The app's own last load is freed before the next; another program's memory is not."""
    import utils.hardware as hardware

    _pc(monkeypatch, ram_gib = 96, ram_free_gib = 56)
    monkeypatch.setattr(
        hardware, "trusted_mem_get_info", lambda *_a: ((8 * GIB) << 20, (48 * GIB) << 20)
    )
    _target(monkeypatch)
    monkeypatch.setattr(V.VideoBackend, "_outgoing_device_mib", lambda *_a: held_gib * GIB)
    ask = dm.replans_on_apu_pool(
        lambda: (_early("ltx-2.5", LTX_25, kind = "gguf", file_gb = 19.0), dm.apu_pool_is_card())
    )
    assert ask() == (None, second_run)


def _mac(
    monkeypatch,
    gib,
    *,
    working_set_gib = None,
    in_use_gib = 2,
):
    _target(monkeypatch, device = "mps", backend = "mps", vendor = "apple")
    working_set = None if working_set_gib is None else int(working_set_gib * GIB)
    monkeypatch.setattr(dm, "_system_memory_mib", lambda: (gib * GIB, (gib - in_use_gib) * GIB))
    monkeypatch.setattr(dm, "_metal_working_set_mib", lambda: (working_set, 0))
    monkeypatch.setattr(dm, "_cgroup_memory_limit_mib", lambda: None)


@pytest.mark.parametrize("gib, refused", [(24, True), (48, False)])
def test_a_mac_hears_before_the_download(monkeypatch, sizes, gib, refused):
    """48 GB: the encoder streams from its file, which only the load itself decides."""
    _mac(monkeypatch, gib)
    message = _early("ltx-2.5", LTX_25, kind = "gguf", file_gb = 14.0)
    assert (message is not None) is refused


@pytest.fixture
def mac_sizes(monkeypatch, sizes):
    """No hosted Wan encoder for Macs: it loads in bf16."""
    import core.inference.diffusion_te_prequant as te
    monkeypatch.setattr(
        te, "te_prequant_budget_scale", lambda fam, **_k: 0.55 if fam.name == "ltx-2.5" else 1.0
    )


# (family, base, GGUF's GB, Mac, GiB its GPU may use)
_JUST_TOO_LARGE = [
    ("ltx-2.5", LTX_25, 14.0, 36, 27),
    ("ltx-2.5", LTX_25, 8.5, 32, 21.3),
    ("wan2.2-ti2v-5b", WAN_5B, 3.43, 24, 16),
]


@pytest.mark.parametrize("name, base, file_gb, gib, working_set_gib", _JUST_TOO_LARGE)
def test_a_mac_counts_what_macos_and_studio_hold(
    monkeypatch, mac_sizes, name, base, file_gb, gib, working_set_gib
):
    _mac(monkeypatch, gib, working_set_gib = working_set_gib, in_use_gib = 4)
    assert _early(name, base, kind = "gguf", file_gb = file_gb) is not None


@pytest.mark.parametrize("name, base, file_gb, gib, working_set_gib", _JUST_TOO_LARGE)
def test_a_mac_with_enough_free_memory_now_is_never_refused(
    monkeypatch, mac_sizes, name, base, file_gb, gib, working_set_gib
):
    _mac(monkeypatch, gib, working_set_gib = working_set_gib, in_use_gib = 0)
    assert _early(name, base, kind = "gguf", file_gb = file_gb) is None


def test_a_size_that_cannot_be_known_is_no_refusal(monkeypatch, sizes):
    _mac(monkeypatch, 16)
    assert _early("ltx-2.5", LTX_25, kind = "gguf", file_gb = 0) is None
    assert _early("ltx-2.5", LTX_25, kind = "single_file", file_gb = 42.0) is None
    assert _early("ltx-2.5", LTX_25) is None  # offline: no listing to size the denoiser from
    assert _early("ltx-2.5", LTX_25, hub_gb = 42.0) is not None

    def broken(*_a, **_k):
        raise RuntimeError("no sizes")

    monkeypatch.setattr(V, "_video_seed_plan", broken)
    assert _early("ltx-2.5", LTX_25, kind = "gguf", file_gb = 14.0) is None


@pytest.mark.parametrize(
    "ram_gib, desktop_gib, loads", [(32, 1, []), (64, 1, [False]), (64, 9, [True])]
)
def test_the_pages_load_downloads_only_what_it_can_hold(
    monkeypatch, sizes, ram_gib, desktop_gib, loads
):
    _pc(monkeypatch, ram_gib = ram_gib)
    _desktop(monkeypatch, ram_gib, desktop_gib)
    _target(monkeypatch)
    name = "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf"
    fetched, loaded = [], []

    def estimate(self, *_a, planned_files, **_k):
        planned_files[V._FETCH_CHECKPOINT] = V._PlannedFetch(
            "unsloth/LTX-2.5-GGUF", None, ((name, "k", 14 * GB),)
        )
        return 36 * GB

    def fetch(_repo, file, *_a, **_k):
        fetched.append(file)
        return "/nowhere/" + file

    monkeypatch.setattr(V.VideoBackend, "_estimate_download_bytes", estimate)
    monkeypatch.setattr(V, "_assert_pick_is_not_speech", lambda *a, **k: None)
    monkeypatch.setattr("utils.hf_xet_fallback.hf_hub_download_with_xet_fallback", fetch)
    monkeypatch.setattr(V, "_reuse_video_snapshot_files", lambda *a, **k: None)
    monkeypatch.setattr(V.VideoBackend, "_plan_partials", lambda self, *a, **k: {})
    monkeypatch.setattr(V.VideoBackend, "_fetch_te_prequant", lambda self, *a, **k: ())
    monkeypatch.setattr(V.VideoBackend, "_predownload_base", lambda self, *a, **k: None)
    monkeypatch.setattr(
        V.VideoBackend, "load_pipeline", lambda self, **k: loaded.append(dm.apu_pool_is_card())
    )
    backend = V.VideoBackend()
    backend._load_token = 3
    backend._loading = types.SimpleNamespace(
        base_repo = None, asset_repos = (), expected_bytes = None, error = None, error_code = None
    )
    backend._run_load(
        repo_id = "unsloth/LTX-2.5-GGUF",
        gguf_filename = name,
        model_kind = "gguf",
        _load_token = 3,
    )
    if loads:
        assert loaded == loads and fetched == [name] and backend._loading is None
    else:
        assert not loaded and not fetched
        assert backend._loading.error_code == dm.UNIFIED_OVERSIZE_REFUSAL_CODE


@pytest.mark.parametrize("ram_free_gib, policy", [(61, "group"), (90, "model")])
def test_a_whole_component_moves_only_where_the_ram_holds_it_twice(
    monkeypatch, ram_free_gib, policy
):
    """The GPU's copy is RAM too, beside the copy kept for the next clip."""
    _pc(monkeypatch, ram_gib = 64, ram_free_gib = ram_free_gib)
    _target(monkeypatch)
    token = dm._APU_POOL_CARD.set(True)
    try:
        plan = dm.MemoryPlan(
            requested_mode = "auto",
            offload_policy = "group",
            vae_tiling = False,
            vae_slicing = False,
            device_memory = DeviceMemory("cuda", "cuda", "discrete_vram", 31 * GIB, 32 * GIB),
            estimates = {
                "safe_device_budget_mib": 28900,
                "model_dense_mib": 36238,
                "runtime_headroom_mib": 7839,
                "base_overhead_mib": 2048,
            },
        )
        out = V._video_prefer_whole_module(
            plan,
            denoiser_mib = 14018,
            text_encoder_mib = 12493,
            vae_mib = 8773,
            runtime_mib = 7839,
            resident_mib = 954,
        )
    finally:
        dm._APU_POOL_CARD.reset(token)
    assert out.offload_policy == policy


@pytest.mark.parametrize("free_gib, takes", [(66, True), (50, False)])
def test_auto_takes_the_hosted_int8_file_where_the_ram_holds_it(
    monkeypatch, sizes, free_gib, takes
):
    _pc(monkeypatch, ram_gib = 72, pool_gib = 32, ram_free_gib = free_gib)
    target = _target(monkeypatch)
    monkeypatch.setattr(V, "_video_hosted_read_dit_gb", lambda *a, **k: 23.5)
    monkeypatch.setattr(V, "video_family_prequant_resident_gb", lambda *a, **k: 23.5)
    monkeypatch.setattr(V, "_video_unified_int8_first", lambda *a, **k: False)
    fam = V._detect_load_family(LTX_25, None, None)
    ask = dict(target = target, kind = "pipeline", base = LTX_25, transformer_quant = None, speed_mode = None)
    assert V._video_unified_auto_int8(fam, **ask) is False  # outside a load that can plan twice
    token = dm._APU_POOL_CARD.set(False)
    try:
        assert V._video_unified_auto_int8(fam, **ask) is takes
    finally:
        dm._APU_POOL_CARD.reset(token)


def test_minimax_h3_keeps_its_own_way(monkeypatch):
    _pc(monkeypatch, ram_gib = 128, pool_gib = 32)
    memory = DeviceMemory("cuda", "cuda", "unified_memory", 31 * GIB, 32 * GIB)
    plan = types.SimpleNamespace(
        device_memory = memory,
        estimates = {"model_dense_mib": 60 * GIB, "runtime_headroom_mib": 8 * GIB},
    )
    assert dm.apu_pool_offload_fits(plan, "wan2.2-t2v-a14b") is True
    assert dm.apu_pool_offload_fits(plan, "minimax-h3") is False


@pytest.mark.parametrize("integrated", [True, False])
def test_blocks_stay_streamed_where_the_gpu_shares_the_ram(monkeypatch, integrated):
    from core.inference import host_pinning, video_stream_residency

    monkeypatch.setattr(host_pinning, "rocm_is_integrated", lambda _d: integrated)
    applies = video_stream_residency.applies(
        "ltx-2.5", is_moe = False, offload_policy = "group", device = "cuda:0", memory_mode = "auto"
    )
    assert applies is not integrated


@pytest.mark.parametrize("integrated", [True, False])
def test_the_last_clips_cache_is_given_back_before_a_new_prompt(monkeypatch, integrated):
    """The encoder is another process, so PyTorch's cached memory is not free for it."""
    import torch

    from core.inference import host_pinning, video_ltx25

    monkeypatch.setattr(host_pinning, "rocm_is_integrated", lambda _d: integrated)
    monkeypatch.setattr(host_pinning, "host_pinning_allowed", lambda _d = None: False)
    emptied = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    client = types.SimpleNamespace(config = {"device": "cuda:0", "resident": False}, info = {})
    pipe = types.SimpleNamespace(transformer = torch.nn.Linear(2, 2))
    assert video_ltx25._lend_for_encode(pipe, client) is None
    assert bool(emptied) is integrated


@pytest.mark.parametrize("integrated", [True, False])
def test_the_encoder_goes_back_to_its_file_view(monkeypatch, integrated):
    """No copy from the GPU into new RAM after each prompt."""
    import torch

    from core.inference import host_pinning, video_ltx25_te_worker as worker

    monkeypatch.setattr(host_pinning, "rocm_is_integrated", lambda _d: integrated)
    monkeypatch.setattr(worker, "_discrete_card", lambda _d: False)
    assert worker._shares_ram("cuda:0") is integrated
    assert worker._shares_ram("cpu") is False
    restored, moved = [], []

    class Onload:
        def __init__(self, _device):
            pass

        def add(self, modules):
            pass

        def restore(self):
            restored.append(1)

    monkeypatch.setattr(worker, "_Onload", Onload)
    monkeypatch.setattr(worker, "_onloads_whole", lambda _m: True)
    monkeypatch.setattr(worker, "_forward_to_host", lambda *a, **k: (1, 2))
    monkeypatch.setattr(worker, "_empty_accelerator_cache", lambda _d: None)
    model = torch.nn.Linear(2, 2)
    monkeypatch.setattr(model, "to", lambda d: moved.append(str(d)))
    config = {"device": "cuda:0", "resident": False, "_owned_host": True, "_shared_host": True}
    worker._run_encode_on(model, config, None, "cuda:0", None)
    assert bool(restored) is integrated
    assert bool(moved) is not integrated
