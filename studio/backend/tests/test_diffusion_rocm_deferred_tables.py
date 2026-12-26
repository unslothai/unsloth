# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Deferred Speed=Auto ROCm image loads on gfx1151 keep TunableOp + MIOpen db + Windows conv warm-up (no GPU)."""

from __future__ import annotations

import json
import os
import sys
import threading
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from core.inference import diffusion as dmod  # noqa: E402
from core.inference import diffusion_rocm_miopen_db as md  # noqa: E402
from core.inference import diffusion_rocm_tunableop as rt  # noqa: E402
from core.inference import diffusion_rocm_weight_pitch as wp  # noqa: E402
from core.inference import diffusion_speed as ds  # noqa: E402
from core.inference.diffusion import DiffusionBackend  # noqa: E402
from core.inference.diffusion_device import DiffusionDeviceTarget  # noqa: E402
from utils.hardware import hardware  # noqa: E402

STACK = {
    "arch": "gfx1151",
    "torch": "2.11.0+rocm7.14.0",
    "hip": "7.14.60850",
    "miopen": "3005002",
    "platform": "win32",
}
DB_NAME = "gfx1151_20.HIP.3_5_2_cd957402"
VALIDATORS = (
    ("PT_VERSION", "2.11.0"),
    ("HIP_VERSION", "714"),
    ("HIPBLASLT_VERSION", "100401-cd957402"),
    ("GCN_ARCH_NAME", "gfx1151"),
    ("ROCBLAS_VERSION", "5.5.0.cd957402"),
)


class _FakeTunable:
    def __init__(self) -> None:
        self.enabled = False
        self.tuning = False
        self.calls: list = []
        self.filename = "default.csv"
        self.iterations = 100
        self.duration = 100

    def is_enabled(self) -> bool:
        return self.enabled

    def tuning_is_enabled(self) -> bool:
        return self.tuning

    def get_filename(self) -> str:
        return self.filename

    def get_max_tuning_iterations(self) -> int:
        return self.iterations

    def get_max_tuning_duration(self) -> int:
        return self.duration

    def enable(self, v: bool = True) -> None:
        self.enabled = bool(v)
        self.calls.append(("enable", bool(v)))

    def tuning_enable(self, v: bool = True) -> None:
        self.tuning = bool(v)
        self.calls.append(("tuning", bool(v)))

    def set_filename(
        self,
        name: str,
        insert_device_ordinal: bool = False,
    ) -> None:
        self.filename = name

    def set_max_tuning_duration(self, ms: int) -> None:
        self.duration = ms

    def set_max_tuning_iterations(self, n: int) -> None:
        self.iterations = n

    def read_file(self, name: str | None = None) -> bool:
        self.calls.append(("read", name))
        return True

    def get_results(self) -> tuple:
        return (
            (
                "GemmTunableOp_BFloat16_TN",
                "tn_3072_4096_3072_ld_3072_3072_3072",
                "Gemm_Hipblaslt_821",
                2.35,
            ),
        )

    def get_validators(self) -> tuple:
        return VALIDATORS


class _FakeDenoiser(nn.Module):
    _repeated_blocks = ("FakeBlock",)

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4, dtype = torch.bfloat16)

    def forward(self, x):
        return self.proj(x)


class _FakePipe:
    def __init__(self) -> None:
        self.transformer = _FakeDenoiser()
        self.vae = nn.Conv2d(4, 4, 3, padding = 1, dtype = torch.bfloat16)

    def to(self, _device):
        return self

    def enable_vae_tiling(self) -> None:
        pass

    def enable_vae_slicing(self) -> None:
        pass

    def __call__(
        self,
        *,
        prompt = None,
        negative_prompt = None,
        callback_on_step_end = None,
        guidance_scale = None,
        **kwargs,
    ):
        n = kwargs.get("num_images_per_prompt", 1)
        return types.SimpleNamespace(images = [object() for _ in range(n)])


class _FakeFlux2KleinPipeline:
    @classmethod
    def from_pretrained(cls, _base, **_kwargs):
        return _FakePipe()


class _FakeFlux2Transformer:
    @classmethod
    def from_single_file(cls, _path, **_kwargs):
        return _FakeDenoiser()


def _join_warm() -> None:
    for t in threading.enumerate():
        if t.name == md.WARM_THREAD:
            t.join(5)


@pytest.fixture
def rocm_win_gfx1151(monkeypatch, tmp_path):
    """Simulated Windows 11 Strix Halo (gfx1151) host with shipped MIOpen db + hipBLASLt GEMM table."""
    fake_tunable = _FakeTunable()
    for name in (
        "enable",
        "tuning_enable",
        "set_filename",
        "set_max_tuning_duration",
        "set_max_tuning_iterations",
        "read_file",
        "get_results",
        "get_validators",
        "is_enabled",
        "tuning_is_enabled",
        "get_filename",
        "get_max_tuning_iterations",
        "get_max_tuning_duration",
    ):
        monkeypatch.setattr(torch.cuda.tunable, name, getattr(fake_tunable, name))

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(rt.platform, "system", lambda: "Windows")
    # Detection caches its answer for the process: a fake card must not reach later test files.
    monkeypatch.setattr(hardware, "DEVICE", hardware.DeviceType.CPU)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a, **_k: None)
    monkeypatch.setattr(rt, "is_rocm_torch", lambda _t: True)
    monkeypatch.setattr(md, "is_rocm_torch", lambda _t: True)
    monkeypatch.setattr(rt, "_arch", lambda device = None: "gfx1151")
    monkeypatch.setattr(md, "_arch", lambda device = None: "gfx1151")
    monkeypatch.setattr(wp, "_arch", lambda device = None: "gfx1151")
    monkeypatch.setattr(rt, "_device_count", lambda _t: 1)
    monkeypatch.setattr(md, "_device_count", lambda _t: 1)
    monkeypatch.setattr(rt, "_prime", lambda _t: None)
    monkeypatch.setattr(md, "current_stack", lambda arch: dict(STACK, arch = arch))

    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("UNSLOTH_DIFFUSION_COMPILE_CACHE_DIR", str(cache_dir))
    for k in [
        k
        for k in list(os.environ)
        if k.startswith(("MIOPEN_", "PYTORCH_TUNABLEOP_", "UNSLOTH_DIFFUSION_ROCM_"))
    ] + ["HIPBLASLT_WORKSPACE_SIZE", "CUBLASLT_WORKSPACE_SIZE"]:
        monkeypatch.delenv(k, raising = False)

    # Shipped MIOpen db directory matching STACK.
    shipped_db_root = tmp_path / "shipped_miopen"
    db_dir = shipped_db_root / "gfx1151_torch2.11.0_hip714_win_wan22ti2v5b"
    db_dir.mkdir(parents = True)
    db_files = []
    for kind in ("ufdb", "udb"):
        f = db_dir / f"{DB_NAME}.{kind}.txt"
        f.write_text(f"{kind}-record=Solver:1.0\n", encoding = "utf-8")
        db_files.append(f.name)
    (db_dir / md.MANIFEST).write_text(
        json.dumps({"stack": STACK, "files": db_files, "measured": "test"}),
        encoding = "utf-8",
    )
    monkeypatch.setattr(md, "_DB_DIR", shipped_db_root)

    # Shipped TunableOp GEMM table matching VALIDATORS on Windows.
    tables_dir = tmp_path / "shipped_gemm"
    tables_dir.mkdir(parents = True)
    table_path = tables_dir / "gfx1151_torch2.11.0_hip714_qwenimage21_flux3klein_1024.csv"
    lines = [f"Validator,{k},{v}" for k, v in VALIDATORS]
    lines.append(
        "GemmTunableOp_BFloat16_TN,tn_3072_4096_3072_ld_3072_3072_3072,Gemm_Hipblaslt_821,2.35"
    )
    table_path.write_text("\n".join(lines) + "\n", encoding = "utf-8")
    monkeypatch.setattr(rt, "_TABLE_DIR", tables_dir)

    warm: list = []
    monkeypatch.setattr(md, "_WARM", {"started": False})
    monkeypatch.setattr(md, "_warm_conv", lambda device: warm.append(device))

    # Minimal CPU stubs for DiffusionBackend.load_pipeline -> generate -> unload on real torch.
    rocm_target = DiffusionDeviceTarget(
        device = "cuda",
        dtype = torch.bfloat16,
        backend = "rocm",
        vendor = "amd",
        supports_model_cpu_offload = True,
        supports_default_torch_compile = False,
        supports_pinned_transfer = False,
        supports_float64 = True,
        ordinal = 0,
    )
    monkeypatch.setattr(
        DiffusionBackend, "_resolve_device_target", lambda self, *a, **k: rocm_target
    )
    monkeypatch.setattr(DiffusionBackend, "_state_device_target", lambda self, *a, **k: rocm_target)
    real_generator = torch.Generator

    class _CpuGenerator:
        def __new__(cls, device = None):
            return real_generator("cpu")

    monkeypatch.setattr(torch, "Generator", _CpuGenerator)
    monkeypatch.setattr(dmod, "compile_eligible", lambda *a, **k: True)
    monkeypatch.setattr(dmod.compile_cache, "begin", lambda **k: None)
    monkeypatch.setattr(dmod, "clear_gpu_cache", lambda: None)
    monkeypatch.setattr(ds, "_compile_repeated_blocks", lambda *a, **k: True)
    monkeypatch.setattr(ds, "_vae_channels_last", lambda *a, **k: False)
    monkeypatch.setattr(dmod, "te_prequant_pipe_kwargs", lambda *a, **k: {})

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.Flux2KleinPipeline = _FakeFlux2KleinPipeline
    fake_diffusers.Flux2Transformer2DModel = _FakeFlux2Transformer
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    repo_dir = tmp_path / "flux2_klein_4b"
    (repo_dir / "transformer").mkdir(parents = True)
    (repo_dir / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "Flux2KleinPipeline",
                "transformer": ["diffusers", "Flux2Transformer2DModel"],
            }
        ),
        encoding = "utf-8",
    )
    (repo_dir / "transformer" / "config.json").write_text("{}", encoding = "utf-8")
    (repo_dir / "transformer" / "diffusion_pytorch_model.safetensors").write_bytes(b"weights")

    rt._STATE["owners"].clear()
    rt._STATE.update(
        active = False,
        depth = 0,
        written = 0,
        file = None,
        last_key = None,
        tune = False,
        snapshot = None,
        train = False,
    )
    md._STATE["owners"].clear()
    md._STATE.update(active = False, path = None, snapshot = md._UNSET, db = None)
    yield types.SimpleNamespace(
        repo_dir = repo_dir,
        table_path = table_path,
        fake_tunable = fake_tunable,
        warm = warm,
        cache_dir = cache_dir,
    )
    _join_warm()
    rt._STATE["owners"].clear()
    rt._STATE.update(
        active = False,
        depth = 0,
        written = 0,
        file = None,
        last_key = None,
        tune = False,
        snapshot = None,
        train = False,
    )
    md._STATE["owners"].clear()
    md._STATE.update(active = False, path = None, snapshot = md._UNSET, db = None)


def test_deferred_rocm_auto_load_keeps_startup_miopen_db_warms_windows_conv_and_reads_gemm_table(
    rocm_win_gfx1151,
):
    # Backend startup seeds MIOPEN_USER_DB_PATH before any conv runs (#23480).
    assert md.seed_process() is True
    seeded_db = os.environ.get(md.USER_DB_ENV)
    assert seeded_db and md.is_active()

    backend = DiffusionBackend()
    status = backend.load_pipeline(
        str(rocm_win_gfx1151.repo_dir),
        gguf_filename = None,
        family_override = "flux.2-klein",
    )
    _join_warm()

    # Load stays on the deferred profile (`off` until render 3), while keeping both ROCm tables active.
    assert status["speed_mode"] == "off"
    assert status["resolved"]["speed_mode"]["value"] == "deferred"
    assert md.is_active() is True
    assert os.environ.get(md.USER_DB_ENV) == seeded_db
    assert rocm_win_gfx1151.warm == ["cuda"]
    assert rt.is_active() is True
    assert rocm_win_gfx1151.fake_tunable.enabled is True
    assert rocm_win_gfx1151.fake_tunable.tuning is False
    assert ("read", str(rocm_win_gfx1151.table_path)) in rocm_win_gfx1151.fake_tunable.calls

    # The weights are padded at the first render and not again at the third.
    denoiser = backend._state.pipe.transformer
    assert denoiser.__dict__.get(wp._HOOK_ATTR), "padding is not armed at the load"

    # Renders 1 & 2 stay eager with the tables active; render 3 engages the deferred compile profile.
    backend.generate(prompt = "img1", steps = 4)
    backend.generate(prompt = "img2", steps = 4)
    assert backend.status()["speed_mode"] == "off"
    assert rt.is_active() is True and md.is_active() is True

    backend.generate(prompt = "img3", steps = 4)
    assert backend.status()["speed_mode"] == "default"
    assert rt.is_active() is True and md.is_active() is True
    assert "rocm_weight_pitch" in backend.status()["speed_optims"]

    # Unloading releases the pipeline's TunableOp claim, while _STARTUP_OWNER keeps MIOPEN_USER_DB_PATH for Wan 2.2.
    backend.unload()
    assert rt.is_active() is False
    assert md.is_active() is True
    assert os.environ.get(md.USER_DB_ENV) == seeded_db


def test_explicit_speed_off_load_still_uninstalls_both_rocm_tables(rocm_win_gfx1151):
    prior_pipe = _FakePipe()
    assert md.seed_process() is True
    assert rt.install_for_pipe(prior_pipe) is True
    assert md.is_active() and rt.is_active()

    backend = DiffusionBackend()
    status = backend.load_pipeline(
        str(rocm_win_gfx1151.repo_dir),
        gguf_filename = None,
        family_override = "flux.2-klein",
        speed_mode = "off",
    )
    _join_warm()

    assert status["speed_mode"] == "off"
    assert status["resolved"]["speed_mode"]["value"] == "off"
    assert md.is_active() is False
    assert md.USER_DB_ENV not in os.environ
    assert rocm_win_gfx1151.warm == []
    assert rt.is_active() is False
    assert rocm_win_gfx1151.fake_tunable.enabled is False
    assert wp._HOOK_ATTR not in backend._state.pipe.transformer.__dict__
    backend.unload()


def test_rocm_auto_eager_kill_switch_restores_deferred_off_uninstall(rocm_win_gfx1151, monkeypatch):
    monkeypatch.setenv(ds.ROCM_AUTO_EAGER_ENV, "0")
    assert md.seed_process() is True

    backend = DiffusionBackend()
    status = backend.load_pipeline(
        str(rocm_win_gfx1151.repo_dir),
        gguf_filename = None,
        family_override = "flux.2-klein",
    )
    _join_warm()

    assert status["resolved"]["speed_mode"]["value"] == "deferred"
    assert md.is_active() is False
    assert rocm_win_gfx1151.warm == []
    assert rt.is_active() is False
    assert wp._HOOK_ATTR not in backend._state.pipe.transformer.__dict__
    backend.unload()


def test_unmeasured_rocm_arch_and_cuda_keep_deferred_off_untouched(monkeypatch):
    seen: list = []
    monkeypatch.delenv(ds.ROCM_AUTO_EAGER_ENV, raising = False)
    monkeypatch.setattr(rt, "_arch", lambda device = None: "gfx1100")
    monkeypatch.setattr(
        rt,
        "install_for_pipe",
        lambda pipe, device = None, logger = None: seen.append("rt_install"),
    )
    monkeypatch.setattr(rt, "uninstall", lambda pipe = None: seen.append("rt_uninstall"))
    monkeypatch.setattr(
        md,
        "install_for_pipe",
        lambda pipe, device = None, logger = None: seen.append("md_install"),
    )
    monkeypatch.setattr(md, "uninstall", lambda pipe = None: seen.append("md_uninstall"))
    monkeypatch.setattr(md, "start_conv_warmup", lambda device = None, logger = None: False)

    pipe = types.SimpleNamespace(transformer = nn.Linear(2, 2), vae = None)
    rocm_other = types.SimpleNamespace(
        backend = "rocm", device = "cuda", dtype = torch.bfloat16, ordinal = 0
    )
    ds.apply_speed_optims(
        pipe, rocm_other, is_gguf = False, family = None, speed_mode = "off", deferred = True
    )
    assert seen == ["rt_uninstall", "md_uninstall"]

    seen.clear()
    cuda = types.SimpleNamespace(backend = "cuda", device = "cuda", dtype = torch.bfloat16, ordinal = 0)
    ds.apply_speed_optims(pipe, cuda, is_gguf = False, family = None, speed_mode = "off", deferred = True)
    assert seen == []
