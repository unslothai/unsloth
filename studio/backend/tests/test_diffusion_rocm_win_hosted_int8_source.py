# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows ROCm stubs torchao, but the native reader still reads ConvRot files with plain safetensors."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from core import _torchao_stub  # noqa: E402
from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_denoiser_prequant as DP  # noqa: E402
from core.inference import diffusion_native_hosted as NH  # noqa: E402
from core.inference import diffusion_prequant as pq  # noqa: E402
from core.inference import diffusion_rocm_hosted_int8 as RH  # noqa: E402
from core.inference import diffusion_transformer_quant as tq  # noqa: E402
from core.inference import prequant_legacy_int8, rocm_bf16  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402
from core.inference.diffusion_memory import OFFLOAD_NONE  # noqa: E402

KLEIN = ("black-forest-labs/flux-3-image-klein", "flux.3-klein")
QWEN21 = ("Qwen/Qwen-Image-2.1", "qwen-image-2.1")
GPU_BF16 = types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16, ordinal = 0)
CONVROT = "flux-3-image-klein-INT8-ConvRot.safetensors"


def _fam(pair = KLEIN):
    fam = detect_family(pair[0], override = pair[1])
    assert fam is not None and fam.name == pair[1]
    return fam


def _stub_torchao(monkeypatch):
    stub = types.ModuleType("torchao")
    stub._unsloth_stub = _torchao_stub._STUB_SENTINEL
    monkeypatch.setitem(sys.modules, "torchao", stub)
    assert _torchao_stub.is_stubbed("torchao")


@pytest.fixture
def win_rocm(monkeypatch):
    _stub_torchao(monkeypatch)
    # Cached per process: an earlier test may have asked with the real torchao.
    monkeypatch.setattr(prequant_legacy_int8, "_SUPPORTED", None)
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: True)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: "gfx1151")
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda ordinal = None: True)
    monkeypatch.setattr(tq, "_rdna_compile_tier_proven", lambda target: True)
    monkeypatch.setattr(D, "compile_eligible", lambda *a, **k: True)
    monkeypatch.setenv(pq.HEADER_PROBE_ENV, "0")
    for env in (
        getattr(pq, "NATIVE_CONVROT_READ_ENV", "UNSLOTH_ROCM_HOSTED_INT8_NO_TORCHAO"),
        RH.ROCM_IMAGE_HOSTED_INT8_ENV,
        "UNSLOTH_NATIVE_INT8_ACT",
        "UNSLOTH_NATIVE_INT8_ROT",
        "UNSLOTH_DIFFUSION_INT8_CONVROT",
    ):
        monkeypatch.delenv(env, raising = False)


@pytest.mark.parametrize("scheme", ["int8", None])
def test_stubbed_torchao_reads_a_convrot_file_only_inside_the_native_scope(win_rocm, scheme):
    assert pq.restricted_prequant_load_supported(scheme, CONVROT) is False
    with pq.native_convrot_read():
        assert pq.restricted_prequant_load_supported(scheme, CONVROT) is True
    assert pq.restricted_prequant_load_supported(scheme, CONVROT) is False


@pytest.mark.parametrize(
    "scheme, name",
    [
        ("int8", "flux-3-image-klein-INT8.safetensors"),
        ("int8", "flux-3-image-klein-INT8-ConvRot-ComfyUI.safetensors"),
        ("fp8", "flux-3-image-klein-FP8-ConvRot.safetensors"),
        ("nvfp4", CONVROT),
    ],
)
def test_other_files_and_schemes_keep_the_torchao_answer(win_rocm, scheme, name):
    with pq.native_convrot_read():
        assert pq.restricted_prequant_load_supported(scheme, name) is False


def test_kill_switch_restores_the_torchao_answer(win_rocm, monkeypatch):
    monkeypatch.setenv(pq.NATIVE_CONVROT_READ_ENV, "0")
    with pq.native_convrot_read():
        assert pq.restricted_prequant_load_supported("int8", CONVROT) is False


def test_an_inactive_scope_changes_nothing(win_rocm):
    with pq.native_convrot_read(False):
        assert pq.restricted_prequant_load_supported("int8", CONVROT) is False


@pytest.mark.parametrize("scheme", ["int8", "fp8", "nvfp4", None])
@pytest.mark.parametrize(
    "name", [CONVROT, "x-INT8.safetensors", "x-INT8-ConvRot.pt", "x-FP8-ConvRot.safetensors"]
)
def test_a_real_torchao_answers_the_same_in_and_out_of_the_scope(monkeypatch, scheme, name):
    if _torchao_stub.is_stubbed("torchao"):
        monkeypatch.delitem(sys.modules, "torchao")
    outside = pq.restricted_prequant_load_supported(scheme, name)
    with pq.native_convrot_read():
        assert pq.restricted_prequant_load_supported(scheme, name) == outside


def _scope_active(target, scheme) -> bool:
    with RH.rocm_native_read_scope(target, scheme):
        return pq._NATIVE_CONVROT_READ.get()


def test_scope_opens_only_for_an_int8_seed_on_a_card_without_a_torchao_dense_path(
    win_rocm, monkeypatch
):
    assert _scope_active(GPU_BF16, "int8") is True
    assert _scope_active(GPU_BF16, "INT8") is True
    for scheme in ("fp8", "nvfp4", "auto", None, "__declined__"):
        assert _scope_active(GPU_BF16, scheme) is False, scheme
    assert _scope_active(None, "int8") is False
    assert _scope_active(types.SimpleNamespace(device = "cpu", dtype = torch.bfloat16), "int8") is False
    assert _scope_active(types.SimpleNamespace(device = "mps", dtype = torch.bfloat16), "int8") is False


def test_scope_stays_shut_on_nvidia(monkeypatch):
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)
    assert _scope_active(GPU_BF16, "int8") is False


@pytest.mark.parametrize("pair", [KLEIN, QWEN21])
def test_denoiser_source_is_found_on_windows_rocm_inside_the_scope(win_rocm, pair):
    fam = _fam(pair)
    assert DP.denoiser_prequant_source(fam, "int8", base_repo = pair[0]) is None
    with RH.rocm_native_read_scope(GPU_BF16, "int8"):
        source = DP.denoiser_prequant_source(fam, "int8", base_repo = pair[0])
    assert source is not None and source.kind == "repo"
    assert RH.rocm_convrot_source(source).filename.endswith("-INT8-ConvRot.safetensors")


def _planner(plan):
    calls = []

    def seeded(scheme, *a, **k):
        calls.append(scheme)
        return plan

    return types.SimpleNamespace(_seeded_pipeline_plan = seeded, calls = calls)


def test_planner_seeds_the_hosted_file_on_windows_rocm(win_rocm, monkeypatch):
    monkeypatch.setattr(
        D,
        "snapshot_device_memory",
        lambda target: D.DeviceMemory(
            backend = "rocm", device = "cuda", memory_kind = "unified_memory", total_mib = 1000, free_mib = 10
        ),
    )
    planner = _planner(types.SimpleNamespace(offload_policy = OFFLOAD_NONE))
    got = D.DiffusionBackend._rocm_hosted_int8_seed(
        planner,
        _fam(),
        GPU_BF16,
        raw = "int8",
        kind = "pipeline",
        speed_mode = None,
        memory_mode = None,
        cpu_offload = False,
        base = KLEIN[0],
        repo_id = KLEIN[0],
        fetch_base = KLEIN[0],
        transformer_prequant_path = None,
        local_files_only = False,
        text_encoder_quant = None,
    )
    assert got == tq.TQ_INT8 and planner.calls == [tq.TQ_INT8]


def _plan_entry(monkeypatch, target, listing):
    siblings = [types.SimpleNamespace(rfilename = n, size = 7) for n in listing]
    monkeypatch.setattr(
        D.hub_reachability, "model_info", lambda *a, **k: types.SimpleNamespace(siblings = siblings)
    )
    planner = types.SimpleNamespace(
        _target_for_ordinal = lambda fam, ordinal: target,
        _prequant_source_hub_entry = D.DiffusionBackend._prequant_source_hub_entry,
    )
    kwargs = {
        "_pipeline_prequant_planned": tq.TQ_INT8,
        "base_repo": QWEN21[0],
        "transformer_quant": "int8",
    }
    entry = D.DiffusionBackend._dit_prequant_plan_source(
        planner, _fam(QWEN21), "pipeline", None, kwargs
    )
    return entry[1] if entry else None


LISTING = (
    "Qwen-Image-2.1-INT8-ConvRot-ComfyUI.safetensors",
    "Qwen-Image-2.1-INT8-ConvRot.safetensors",
)


def test_download_plan_stages_the_convrot_file_on_windows_rocm(win_rocm, monkeypatch):
    assert _plan_entry(monkeypatch, GPU_BF16, LISTING) == "Qwen-Image-2.1-INT8-ConvRot.safetensors"


def test_download_plan_stays_empty_without_the_convrot_file(win_rocm, monkeypatch):
    assert _plan_entry(monkeypatch, GPU_BF16, ("Qwen-Image-2.1-INT8.safetensors",)) is None


@pytest.fixture
def qwen21_int8_on_disk(win_rocm, monkeypatch, tmp_path):
    from core.inference import diffusion_device, diffusion_rocm_compile, diffusion_speed

    monkeypatch.delenv(RH.ROCM_IMAGE_HOSTED_INT8_AUTO_ENV, raising = False)
    target = types.SimpleNamespace(
        **vars(GPU_BF16), backend = "rocm", supports_default_torch_compile = True
    )
    repo = tmp_path / "models--unsloth--Qwen-Image-2.1-FP8"
    commit = "a" * 40
    path = repo / "snapshots" / commit / "Qwen-Image-2.1-INT8-ConvRot.safetensors"
    path.parent.mkdir(parents = True)
    path.write_bytes(b"x")
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(commit)
    monkeypatch.setattr(pq, "_twin_cache_roots", lambda _dir: [str(tmp_path)])
    monkeypatch.setattr(diffusion_device, "resolve_diffusion_device_target", lambda *a: target)
    monkeypatch.setattr(diffusion_speed, "torch_compile_runtime_available", lambda: True)
    monkeypatch.setattr(diffusion_rocm_compile, "rocm_block_compile_known", lambda *a: None)
    return path


def test_the_model_list_reads_hosted_int8_as_the_load_does(qwen21_int8_on_disk):
    assert pq.cached_prequant_stands_in(QWEN21[0])
    assert not pq._NATIVE_CONVROT_READ.get()
    qwen21_int8_on_disk.unlink()
    assert not pq.cached_prequant_stands_in(QWEN21[0])


@pytest.mark.parametrize(
    "case",
    [
        "compile fails",
        "no compiler",
        "other card",
        "nvidia",
        "switched off",
        "switched off for Automatic",
    ],
)
def test_the_model_list_leaves_out_hosted_int8_the_load_would_not_read(
    qwen21_int8_on_disk, monkeypatch, case
):
    from core.inference import diffusion_rocm_compile, diffusion_speed
    if case == "compile fails":
        monkeypatch.setattr(diffusion_rocm_compile, "rocm_block_compile_known", lambda *a: False)
    elif case == "no compiler":
        monkeypatch.setattr(diffusion_speed, "torch_compile_runtime_available", lambda: False)
    elif case == "other card":
        monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: "gfx1030")
    elif case == "nvidia":
        monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    elif case == "switched off":
        monkeypatch.setenv(RH.ROCM_IMAGE_HOSTED_INT8_ENV, "0")
    else:
        monkeypatch.setenv(RH.ROCM_IMAGE_HOSTED_INT8_AUTO_ENV, "0")
    assert not pq.cached_prequant_stands_in(QWEN21[0])


def test_reader_resolves_its_file_inside_the_scope(win_rocm, monkeypatch, tmp_path):
    seen = []
    path = tmp_path / CONVROT
    path.write_bytes(b"")

    def resolve(*a, **k):
        seen.append(pq._NATIVE_CONVROT_READ.get())
        return str(path)

    monkeypatch.setattr(pq, "_resolve_checkpoint_path", resolve)
    monkeypatch.setattr(NH, "load_native_from_hosted", lambda *a, **k: types.SimpleNamespace())
    source = pq.PrequantSource(
        kind = "repo", location = "unsloth/flux-3-image-klein-FP8", filename = CONVROT
    )
    assert RH.load_rocm_hosted_transformer(_fam(), object, KLEIN[0], source) is not None
    assert seen == [True]
    assert pq._NATIVE_CONVROT_READ.get() is False


@pytest.mark.parametrize(
    "target, scheme, expect",
    [
        (GPU_BF16, "int8", True),
        (GPU_BF16, "fp8", False),
        (None, "int8", False),
    ],
)
def test_pipe_kwargs_seed_opens_the_scope_for_a_rocm_int8_seed(
    win_rocm, monkeypatch, target, scheme, expect
):
    seen = []
    monkeypatch.setattr(
        DP,
        "_denoiser_prequant_pipe_kwargs",
        lambda *a, **k: seen.append(pq._NATIVE_CONVROT_READ.get()) or {},
    )
    assert (
        DP.denoiser_prequant_pipe_kwargs(
            _fam(), KLEIN[0], scheme = scheme, dtype = torch.bfloat16, device = "cuda", target = target
        )
        == {}
    )
    assert seen == [expect]
