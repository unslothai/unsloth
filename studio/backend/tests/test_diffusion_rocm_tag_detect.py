# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""AMD SDK / Radeon torch wheels leave ``torch.version.hip`` unset and carry the ROCm tag only in ``__version__``.

Studio's device target already reads them as ROCm (``rocm_bf16.is_rocm_torch``), but the diffusion and video fast-path
gates read ``torch.version.hip`` directly, so on such a wheel the ROCm-only paths (fused FLUX RoPE, VAE attention
chunking, Qwen-Image-2.1 query chunks) declined and the NVIDIA-only ones (render thread, NVENC, NVFP4, int8 GEMM)
treated the AMD card as NVIDIA. Every gate now goes through the one tag-aware helper.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

torch = pytest.importorskip("torch")

INFERENCE = _BACKEND / "core" / "inference"
# Mentions that are not gates: a cache key / label recording the build, and comments or docstrings.
_ALLOWED = {
    "diffusion_probe_cache.py",  # records str(torch.version.hip) in a cache key
    "diffusion_measured_peaks.py",  # labels the toolkit version
}


@pytest.fixture
def amd_sdk_wheel(monkeypatch):
    """torch as an AMD SDK wheel reports itself: no version.hip, no version.cuda, the tag in __version__."""
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch.version, "cuda", None, raising = False)
    monkeypatch.setattr(torch, "__version__", "2.11.0+rocm7.13.0", raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sys, "platform", "linux")
    for env in (
        "UNSLOTH_DIFFUSION_FUSED_ROPE",
        "UNSLOTH_DIFFUSION_RENDER_THREAD",
        "UNSLOTH_DIFFUSION_VAE_ATTN_CHUNK",
    ):
        monkeypatch.delenv(env, raising = False)
    return torch


def test_fused_flux_rope_switch_is_on_for_a_tag_only_rocm_wheel(amd_sdk_wheel):
    from core.inference import diffusion_rocm_fused as rf

    assert rf._is_rocm() is True
    assert rf._is_nvidia_linux() is False
    assert rf._switch_on(rf.FUSED_ROPE_ENV) is True


def test_vae_canvas_graph_replicas_see_a_tag_only_rocm_wheel(amd_sdk_wheel):
    from core.inference import diffusion_vae_canvas as vc
    assert vc._is_rocm() is True


def test_vae_canvas_rocm_check_does_not_fall_back_on_a_cuda_build(monkeypatch):
    from core.inference import diffusion_vae_canvas as vc

    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", "2.11.0+cu130", raising = False)
    assert vc._is_rocm() is False


def test_render_thread_stays_off_on_a_tag_only_rocm_wheel(amd_sdk_wheel):
    from core.inference import diffusion_render_thread as rt
    assert rt.enabled() is False


def test_vae_attention_chunking_installs_on_a_tag_only_rocm_wheel(amd_sdk_wheel):
    from core.inference import diffusion_vae_attn_chunked as vc
    vae = SimpleNamespace(modules = lambda: iter(()))
    assert vc.wants_install(vae, SimpleNamespace(backend = "rocm")) is True


def test_nvidia_only_paths_decline_on_a_tag_only_rocm_wheel(amd_sdk_wheel, monkeypatch):
    from core.inference import (
        diffusion_compile_config,
        diffusion_flux2_rope,
        diffusion_nvfp4_install,
        diffusion_render_thread,
        video_nvenc,
    )

    monkeypatch.setenv(video_nvenc.ENCODER_ENV, "nvenc")
    assert video_nvenc.nvenc_gpu() is None
    assert diffusion_compile_config._device_capability() is None
    assert diffusion_flux2_rope.wanted(torch.float16, "cuda") is False
    reason = diffusion_nvfp4_install._host_refusal("cuda")
    assert reason is not None and "ROCm" in reason
    assert diffusion_render_thread.enabled() is False


def test_flux3_rope_runs_on_a_tag_only_rocm_wheel_under_the_rocm_switch(amd_sdk_wheel, monkeypatch):
    """FLUX.3's eager RoPE kernel runs on ROCm like FLUX.1 / FLUX.2 (diffusion_rocm_fused), off with its switch."""
    from core.inference import diffusion_flux3_rope

    monkeypatch.setattr(diffusion_flux3_rope, "_kernel", lambda: (lambda x, cos, sin: None))
    monkeypatch.delenv("UNSLOTH_DIFFUSION_FUSED_ROPE", raising = False)
    assert diffusion_flux3_rope.wanted("cuda") is True
    monkeypatch.setenv("UNSLOTH_DIFFUSION_FUSED_ROPE", "0")
    assert diffusion_flux3_rope.wanted("cuda") is False


def test_cuda_build_keeps_the_nvidia_answers(monkeypatch):
    """The helper must not read a CUDA build as ROCm: same gates, NVIDIA identity."""
    from core.inference import diffusion_render_thread as rt
    from core.inference import diffusion_rocm_fused as rf

    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch.version, "cuda", "13.0", raising = False)
    monkeypatch.setattr(torch, "__version__", "2.13.0+cu130", raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("UNSLOTH_DIFFUSION_RENDER_THREAD", raising = False)
    assert rf._is_rocm() is False
    assert rf._is_nvidia_linux() is True
    assert rt.enabled() is True


def _is_version_lookup(node: ast.AST) -> bool:
    """``torch.version`` or ``getattr(torch, "version", ...)``."""
    if isinstance(node, ast.Attribute):
        return node.attr == "version"
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == "version"
    )


def _raw_hip_reads(path: Path) -> list[int]:
    """Lines of ``torch.version.hip`` / ``getattr(torch.version, "hip", ...)`` reads in code (not comments)."""
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    # Inside an f-string, or stringified straight into a dict value ({"hip": str(torch.version.hip)}), the
    # read labels a cache key or stack fingerprint with the build string; it gates nothing.
    labels = {id(n) for js in ast.walk(tree) if isinstance(js, ast.JoinedStr) for n in ast.walk(js)}
    for d in ast.walk(tree):
        if isinstance(d, ast.Dict):
            for value in d.values:
                if (
                    isinstance(value, ast.Call)
                    and isinstance(value.func, ast.Name)
                    and value.func.id == "str"
                    and len(value.args) == 1
                ):
                    labels.update(id(n) for n in ast.walk(value.args[0]))
    lines = []
    for node in ast.walk(tree):
        if id(node) in labels:
            continue
        if isinstance(node, ast.Attribute) and node.attr == "hip":
            base = node.value
            if isinstance(base, ast.Attribute) and base.attr == "version":
                lines.append(node.lineno)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == "hip"
            and _is_version_lookup(node.args[0])
        ):
            lines.append(node.lineno)
    return sorted(set(lines))


@pytest.mark.parametrize(
    "source, reads",
    [
        ('stack = {"hip": str(getattr(torch.version, "hip", None))}', []),
        ('stack = {"hip": str(torch.version.hip)}', []),
        ('key = f"hip={torch.version.hip}"', []),
        ('if str(torch.version.hip) != "None":\n    pass', [1]),
        ('stack = {"hip": torch.version.hip}', [1]),
        ('rocm = bool(getattr(torch.version, "hip", None))', [1]),
    ],
)
def test_raw_hip_reads_tells_labels_from_gates(tmp_path, source, reads):
    path = tmp_path / "diffusion_x.py"
    path.write_text(source, encoding = "utf-8")
    assert _raw_hip_reads(path) == reads


def test_no_diffusion_or_video_gate_reads_version_hip_directly():
    offenders = {}
    for path in sorted(INFERENCE.glob("*.py")):
        if not path.name.startswith(("diffusion", "video")) or path.name in _ALLOWED:
            continue
        lines = _raw_hip_reads(path)
        if lines:
            offenders[path.name] = lines
    assert offenders == {}, (
        "use core.inference.rocm_bf16.is_rocm_torch(torch): AMD SDK / Radeon wheels leave torch.version.hip "
        f"unset. Raw reads: {offenders}"
    )


def test_the_detector_sees_every_spelling_of_a_hip_read(tmp_path):
    src = tmp_path / "gates.py"
    src.write_text(
        "def a(torch):\n    return torch.version.hip\n"
        "def b(torch):\n    return getattr(torch.version, 'hip', None)\n"
        "def c(torch):\n    return getattr(getattr(torch, 'version', None), 'hip', None)\n"
        "def d(torch):\n    return f\"hip{getattr(torch.version, 'hip', None)}\"\n",
        encoding = "utf-8",
    )
    assert _raw_hip_reads(src) == [2, 4, 6]


@pytest.mark.parametrize("arch, want", [("gfx1100", False), ("gfx1151", True)])
def test_fp16_wan_fused_kernels_take_the_rocm_gate_on_a_tag_only_rocm_wheel(
    amd_sdk_wheel, monkeypatch, arch, want
):
    # a tag-only wheel is ROCm: only the measured gfx1151 + Triton 3.6 / 3.8+ stack fuses, independent of the host GPU
    from core.inference import video_wan_fused

    monkeypatch.setattr(video_wan_fused, "_kernels", lambda: {"stub": True})
    monkeypatch.setattr(video_wan_fused, "disabled", lambda: False)
    monkeypatch.setattr(video_wan_fused, "_gfx_arch", lambda *_a: arch)
    monkeypatch.setattr(video_wan_fused, "_device_index", lambda _d: 0)
    monkeypatch.setattr(video_wan_fused, "_triton_version", lambda: (3, 8))
    monkeypatch.delenv(video_wan_fused.WAN_FUSED_ROCM_ENV, raising = False)
    video_wan_fused._rocm_card_ok.cache_clear()
    try:
        assert video_wan_fused.wanted(torch.float16, "cuda") is want
    finally:
        video_wan_fused._rocm_card_ok.cache_clear()
