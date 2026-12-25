# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image int8 on ROCm RDNA (``diffusion_minimax_h3_image_rdna``): the hosted INT8-ConvRot DiT read with
plain safetensors as native W8A8 Linears, the scheme / refusal answers on ROCm (Linux and the Windows torchao stub),
Auto on a measured RDNA card, the kill switches, and NVIDIA / CPU untouched. CPU only: the card, the ROCm build and the
RDNA kernel probe are faked, the DiT is the tiny H3-Image one and the hosted file is written here in the hosted layout
(curve AdaLN, ConvRot codes, float32 row scales, zero points)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
for p in (_BACKEND, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")
pytest.importorskip("accelerate")
pytest.importorskip("safetensors")

from core.inference import diffusion_minimax_h3_image as h3i  # noqa: E402
from core.inference import diffusion_minimax_h3_image_rdna as R  # noqa: E402
from core.inference import diffusion_native_w8a8_rdna as rdna  # noqa: E402
from core.inference import diffusion_prequant as prequant  # noqa: E402
from core.inference import rocm_bf16  # noqa: E402

GROUP = 16
REPO = "MiniMaxAI/MiniMax-H3-Image"
KILL_ENVS = (
    R.H3_IMAGE_RDNA_ENV,
    R.H3_IMAGE_RDNA_AUTO_ENV,
    R.H3_IMAGE_RDNA_GFX1201_ENV,
    "UNSLOTH_H3_IMAGE_RDNA_STREAM",
    "UNSLOTH_NATIVE_INT8_ACT",
    rdna.RDNA_TRITON_ENV,
    "UNSLOTH_ROCM_IMAGE_HOSTED_INT8",
    "UNSLOTH_DIFFUSION_INT8_CONVROT",
    h3i.QUANT_CONDITIONING_ENV,
)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_SOURCE_RESIZE", "0")
    for env in KILL_ENVS:
        monkeypatch.delenv(env, raising = False)


def _fake_rocm(
    monkeypatch,
    arch = "gfx1151",
    probe = True,
    calls = None,
):
    """A ROCm build with one card of ``arch`` whose RDNA kernel probe answers ``probe``."""
    import core._torchao_stub as stub

    monkeypatch.setattr(torch.version, "hip", "7.2.0", raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(stub, "torch_is_rocm", lambda: True)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda torch_: True)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda torch_, ordinal: arch)
    # ROCm reports the gfx version through the capability API
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev = None: (11, 5))

    def prepare(device = None):
        if calls is not None:
            calls.append(device)
        return probe

    monkeypatch.setattr(rdna, "prepare", prepare)


def _fake_nvidia(monkeypatch, cap = (8, 9)):
    import core._torchao_stub as stub

    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(stub, "torch_is_rocm", lambda: False)
    # a ROCm wheel names itself in torch.__version__ too (the AMD CI host runs this file)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda torch_: False)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda torch_, ordinal: "")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev = None: cap)
    monkeypatch.setattr(rdna, "prepare", lambda device = None: pytest.fail("RDNA probe on NVIDIA"))


def _stub_torchao(monkeypatch, stubbed):
    from core.inference import diffusion_precision
    monkeypatch.setattr(diffusion_precision, "torchao_quantize_importable", lambda: not stubbed)


# ── reason + kill switches ──


def test_the_reason_on_a_measured_rdna_card(monkeypatch):
    calls = []
    _fake_rocm(monkeypatch, calls = calls)
    assert R.rdna_h3_image_w8a8_reason("cuda:0", torch.bfloat16) == R.RDNA_H3_IMAGE_W8A8_REASON
    assert R.rdna_h3_image_w8a8_reason("cuda", None) == R.RDNA_H3_IMAGE_W8A8_REASON
    # the probe runs on the load's own card
    assert calls and torch.device(calls[0]) == torch.device("cuda:0")


@pytest.mark.parametrize(
    "env, value",
    [
        (R.H3_IMAGE_RDNA_ENV, "0"),
        ("UNSLOTH_NATIVE_INT8_ACT", "0"),
        (rdna.RDNA_TRITON_ENV, "0"),
        ("UNSLOTH_ROCM_IMAGE_HOSTED_INT8", "0"),
        ("UNSLOTH_DIFFUSION_INT8_CONVROT", "0"),
    ],
)
def test_every_kill_switch_drops_the_reason_before_the_probe(monkeypatch, env, value):
    calls = []
    _fake_rocm(monkeypatch, calls = calls)
    monkeypatch.setenv(env, value)
    assert R.rdna_h3_image_w8a8_reason("cuda:0", torch.bfloat16) is None
    assert calls == []


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1200", "gfx942", ""])
def test_unmeasured_archs_keep_the_old_answer(monkeypatch, arch):
    _fake_rocm(monkeypatch, arch = arch)
    assert R.rdna_h3_image_w8a8_reason("cuda:0", torch.bfloat16) is None


@pytest.mark.parametrize("stubbed", [False, True], ids = ["linux", "windows_stub"])
def test_gfx1201_reads_the_hosted_dit_on_the_rdna_kernels(monkeypatch, stubbed):
    # R9700 32 GB: the int8 DiT (21.9 GB) + VAE stay resident; off this route Auto ran torchao's per-Linear _int_mm
    calls = []
    _fake_rocm(monkeypatch, arch = "gfx1201", calls = calls)
    _stub_torchao(monkeypatch, stubbed)
    assert R.rdna_h3_image_w8a8_reason("cuda:0", torch.bfloat16) == R.RDNA_H3_IMAGE_W8A8_REASON
    assert calls and torch.device(calls[0]) == torch.device("cuda:0")
    got, why = h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 33.8, hosted_int8 = True)
    assert (got, why) == ("int8", R.RDNA_H3_IMAGE_AUTO_REASON)
    assert h3i._rdna_auto_may_apply(None, "cuda") is True
    # H3 video keeps its gfx1151-only gate
    assert R.rdna_card_ready("cuda:0", torch.bfloat16, probe = False) is False


@pytest.mark.parametrize("stubbed", [False, True], ids = ["linux", "windows_stub"])
def test_the_gfx1201_kill_switch_restores_the_fit_pick(monkeypatch, stubbed):
    calls = []
    _fake_rocm(monkeypatch, arch = "gfx1201", calls = calls)
    _stub_torchao(monkeypatch, stubbed)
    monkeypatch.setenv(R.H3_IMAGE_RDNA_GFX1201_ENV, "0")
    assert R.rdna_h3_image_w8a8_reason("cuda:0", torch.bfloat16) is None
    got, why = h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 33.8, hosted_int8 = True)
    assert why != R.RDNA_H3_IMAGE_AUTO_REASON
    assert got == (None if stubbed else "int8")
    assert h3i._rdna_auto_may_apply(None, "cuda") is False
    assert calls == []
    # gfx1151 is unaffected by the switch
    _fake_rocm(monkeypatch, arch = "gfx1151")
    assert R.rdna_h3_image_w8a8_reason("cuda:0", torch.bfloat16) == R.RDNA_H3_IMAGE_W8A8_REASON


def test_a_failed_kernel_probe_an_fp16_load_or_a_cpu_target_has_no_reason(monkeypatch):
    _fake_rocm(monkeypatch, probe = False)
    assert R.rdna_h3_image_w8a8_reason("cuda:0", torch.bfloat16) is None
    _fake_rocm(monkeypatch)
    assert R.rdna_h3_image_w8a8_reason("cuda:0", torch.float16) is None
    assert R.rdna_h3_image_w8a8_reason("cpu", torch.bfloat16) is None


def test_nvidia_never_probes_the_rdna_kernels(monkeypatch):
    _fake_nvidia(monkeypatch)
    assert R.rdna_h3_image_w8a8_reason("cuda:0", torch.bfloat16) is None


def test_a_raising_probe_reads_as_no_reason(monkeypatch):
    _fake_rocm(monkeypatch)

    def boom(device = None):
        raise RuntimeError("probe died")

    monkeypatch.setattr(rdna, "prepare", boom)
    assert R.rdna_h3_image_w8a8_reason("cuda:0", torch.bfloat16) is None


# ── scheme answers ──


def test_explicit_int8_on_a_windows_rocm_card_needs_no_torchao(monkeypatch):
    _fake_rocm(monkeypatch)
    _stub_torchao(monkeypatch, True)
    assert h3i.resolve_dit_scheme("int8", device = "cuda", vram_gb = 100.0) == (
        "int8",
        "int8 requested",
    )
    assert h3i.explicit_scheme_refusal("int8", "cuda") is None
    assert h3i.resolve_dit_scheme("fp8", device = "cuda", vram_gb = 100.0)[0] is None
    assert h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 100.0)[0] is None
    assert h3i.explicit_scheme_refusal("fp8", "cuda") is not None


def test_the_torchao_stub_keeps_refusing_int8_without_the_rdna_route(monkeypatch):
    _fake_rocm(monkeypatch, arch = "gfx1100")
    _stub_torchao(monkeypatch, True)
    assert h3i.resolve_dit_scheme("int8", device = "cuda", vram_gb = 100.0)[0] is None
    assert "torchao" in h3i.explicit_scheme_refusal("int8", "cuda")


def test_preflight_never_runs_the_allocating_probe(monkeypatch):
    """Preflight runs before eviction: a probe there could OOM on the old model's memory. The load probes."""
    calls = []
    _fake_rocm(monkeypatch, probe = False, calls = calls)
    _stub_torchao(monkeypatch, True)
    assert h3i.explicit_scheme_refusal("int8", "cuda") is None
    assert h3i.resolve_dit_scheme("int8", device = "cuda", vram_gb = 100.0)[0] == "int8"
    assert calls == []


@pytest.mark.parametrize("stubbed", [False, True], ids = ["linux", "windows_stub"])
@pytest.mark.parametrize("vram", [120.0, 107.1])
def test_auto_takes_int8_w8a8_by_default_on_gfx1151(monkeypatch, stubbed, vram):
    _fake_rocm(monkeypatch)
    _stub_torchao(monkeypatch, stubbed)
    assert R.RDNA_H3_IMAGE_AUTO_MEASURED is True
    got, why = h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = vram, hosted_int8 = True)
    assert (got, why) == ("int8", R.RDNA_H3_IMAGE_AUTO_REASON)
    assert (
        h3i.resolve_dit_scheme("auto", device = "cuda", vram_gb = vram, hosted_int8 = True)[0] == "int8"
    )
    assert h3i.resolve_dit_scheme("int8", device = "cuda", vram_gb = vram) == ("int8", "int8 requested")
    assert h3i.resolve_dit_scheme("bf16", device = "cuda", vram_gb = vram, hosted_int8 = True)[0] is None


@pytest.mark.parametrize("stubbed", [False, True], ids = ["linux", "windows_stub"])
def test_auto_opt_out_keeps_the_bf16_pick_on_gfx1151(monkeypatch, stubbed):
    _fake_rocm(monkeypatch)
    _stub_torchao(monkeypatch, stubbed)
    monkeypatch.setenv(R.H3_IMAGE_RDNA_AUTO_ENV, "0")
    got, why = h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 120.0, hosted_int8 = True)
    assert got is None and "RDNA" not in why
    assert h3i._rdna_auto_may_apply(None, "cuda") is False


def test_auto_under_the_stub_without_the_route_keeps_bf16(monkeypatch):
    _fake_rocm(monkeypatch, probe = False)
    _stub_torchao(monkeypatch, True)
    assert h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 120.0, hosted_int8 = True)[0] is None
    _fake_rocm(monkeypatch)
    monkeypatch.setenv(R.H3_IMAGE_RDNA_ENV, "0")
    assert h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 120.0, hosted_int8 = True)[0] is None


def test_the_auto_opt_in_takes_the_hosted_int8_file(monkeypatch):
    _fake_rocm(monkeypatch)
    _stub_torchao(monkeypatch, False)
    monkeypatch.setenv(R.H3_IMAGE_RDNA_AUTO_ENV, "1")
    got, why = h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 120.0, hosted_int8 = True)
    assert got == "int8" and why == R.RDNA_H3_IMAGE_AUTO_REASON
    # no reachable hosted file (a LoRA, a local folder, offline without it): the fit-based bf16 pick
    assert h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 120.0)[0] is None
    monkeypatch.setenv(R.H3_IMAGE_RDNA_ENV, "0")
    assert h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 120.0, hosted_int8 = True)[0] is None


def test_auto_follows_the_measured_flag(monkeypatch):
    _fake_rocm(monkeypatch)
    _stub_torchao(monkeypatch, False)
    monkeypatch.setattr(R, "RDNA_H3_IMAGE_AUTO_MEASURED", True)
    assert h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 120.0, hosted_int8 = True)[0] == "int8"
    monkeypatch.setenv(R.H3_IMAGE_RDNA_AUTO_ENV, "0")
    assert h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 120.0, hosted_int8 = True)[0] is None


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1101", "gfx1200", "gfx942", "gfx90a"])
@pytest.mark.parametrize("stubbed", [False, True], ids = ["linux", "windows_stub"])
def test_auto_on_an_unmeasured_rocm_card_keeps_the_fit_pick(monkeypatch, arch, stubbed):
    calls = []
    _fake_rocm(monkeypatch, arch = arch, calls = calls)
    _stub_torchao(monkeypatch, stubbed)
    assert h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 120.0, hosted_int8 = True)[0] is None
    if not stubbed:
        assert (
            h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 16.0, hosted_int8 = True)[0] == "int8"
        )
    assert h3i._rdna_auto_may_apply(None, "cuda") is False
    assert calls == []


@pytest.mark.parametrize("cap", [(7, 5), (8, 0), (8, 9), (12, 0)])
def test_nvidia_answers_are_unchanged(monkeypatch, cap):
    pytest.importorskip("torchao")
    _fake_nvidia(monkeypatch, cap)
    _stub_torchao(monkeypatch, False)
    for hosted in (False, True):
        auto = h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 95.0, hosted_int8 = hosted)
        assert auto == h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 95.0)
        assert auto[0] == "int8" and "RDNA" not in auto[1]
    assert h3i.resolve_dit_scheme("int8", device = "cuda", vram_gb = 95.0) == ("int8", "int8 requested")


def test_nvidia_with_the_stub_still_refuses_int8(monkeypatch):
    _fake_nvidia(monkeypatch)
    _stub_torchao(monkeypatch, True)
    assert h3i.resolve_dit_scheme("int8", device = "cuda", vram_gb = 95.0)[0] is None
    assert "torchao" in h3i.explicit_scheme_refusal("int8", "cuda")


def test_the_download_plan_follows_the_auto_choice_on_a_measured_rdna_card(monkeypatch):
    _fake_rocm(monkeypatch)
    _stub_torchao(monkeypatch, False)
    monkeypatch.setattr(h3i, "_planning_budgets", lambda dev, reclaimable = 0.0: (120.0, 120.0))
    assert h3i.planned_dit_scheme(None, "cuda") == "int8"
    assert h3i.planned_dit_scheme("int8", "cuda") == "int8"
    assert h3i.planned_dit_scheme("bf16", "cuda") is None
    monkeypatch.setenv(R.H3_IMAGE_RDNA_AUTO_ENV, "0")
    assert h3i.planned_dit_scheme(None, "cuda") is None


# ── the hosted file read as native W8A8 Linears ──


def _hadamard(group):
    from core.inference.diffusion_convrot import build_convrot_hadamard
    return build_convrot_hadamard(group, device = "cpu", dtype = torch.float32)


def _quantised_fqns(model):
    return sorted(
        n
        for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear)
        and n.startswith(("context_embedder", "token_refiner.", "transformer_blocks."))
        and "adaln_proj" not in n
    )


def _write_hosted(
    path,
    base,
    *,
    group = GROUP,
    family = None,
    zero = 0,
    seed = 0,
):
    """The tiny DiT as the hosted INT8-ConvRot file: codes in the rotated basis, float32 [out, 1] scales, zero
    points, curve AdaLN, float32 embedders / heads, bf16 elsewhere, Studio's unsloth_metadata."""
    import _minimax_h3_image_tiny as tiny
    from safetensors.torch import save_file

    from core.inference.diffusion_convrot import (
        CONVROT_KIND,
        ROTATION_FQNS_KEY,
        ROTATION_GROUP_KEY,
        ROTATION_KEY,
    )

    meta = {
        "base_model_id": base,
        "family": family or h3i.H3_IMAGE_FAMILY_NAME,
        "scheme": "int8",
        "quant_backend": "torchao",
        "component": "transformer",
        "adaln_form": "curve",
        "curve_dim": 8,
        "curve_grid": 17,
        "adaln_out_dtype": "bfloat16",
        "torch_dtype": "bfloat16",
        ROTATION_KEY: CONVROT_KIND,
        ROTATION_GROUP_KEY: group,
    }
    cfg = h3i.transformer_config_from_native(tiny.TINY_TRANSFORMER_NATIVE)
    torch.manual_seed(seed)
    model = h3i.transformer_class()(**cfg).eval()
    h3i.h3_image_prepare_prequant_model()(model, meta)
    tiny.randomize(model, seed)
    with torch.no_grad():
        model.time_embedder.table.normal_(0, 1.0)
    fp32 = ("proj_in.", "time_embedder.", "pdd_proj_out.", "norm_out.linear.")
    state = {}
    for k, v in model.state_dict().items():
        keep32 = k.startswith(fp32) or ".adaln_proj.linear." in k
        state[k] = v.detach().to(torch.float32 if keep32 else torch.bfloat16).contiguous()
    modules = dict(model.named_modules())
    rotated, ref = [], {}
    h = _hadamard(group)
    for fqn in _quantised_fqns(model):
        w = state.pop(fqn + ".weight").float()
        out_f, in_f = w.shape
        if in_f % group == 0:
            w = (w.reshape(out_f, -1, group) @ h.T).reshape(out_f, -1)
            rotated.append(fqn)
        scale = w.abs().amax(dim = 1, keepdim = True).clamp(min = 1e-12) / 127.0
        codes = (w / scale).round().clamp(-127, 127).to(torch.int8)
        state[fqn + "._weight_qdata"] = codes.contiguous()
        state[fqn + "._weight_scale"] = scale.to(torch.float32).contiguous()
        state[fqn + "._weight_zero_point"] = torch.full((out_f, 1), zero, dtype = torch.int8)
        ref[fqn] = (codes, scale.reshape(-1), modules[fqn].bias)
    meta[ROTATION_FQNS_KEY] = rotated
    save_file(state, str(path), metadata = {"unsloth_metadata": json.dumps(meta)})
    return ref, rotated


@pytest.fixture
def release(tmp_path):
    import _minimax_h3_image_tiny as tiny

    root = tmp_path / "release"
    tiny.make_tiny_release(root)
    return root


def _read(
    monkeypatch,
    root,
    path,
    base = None,
):
    monkeypatch.setattr(R, "_resolve_hosted_path", lambda *a, **k: str(path))
    monkeypatch.setattr(
        prequant,
        "_load_transformer_config",
        lambda cls, *a, **k: cls.load_config(str(root), subfolder = "transformer"),
    )
    return R.load_h3_image_rdna_transformer(
        base or str(root),
        device = "cpu",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
    )


def test_the_hosted_file_reads_as_native_w8a8_blocks_and_a_dense_conditioning_path(
    monkeypatch, release, tmp_path
):
    from core.inference.diffusion_convrot import is_rotated_linear

    path = tmp_path / "MiniMax-H3-Image-INT8-ConvRot.safetensors"
    ref, rotated = _write_hosted(path, str(release))
    monkeypatch.setattr("core.inference.diffusion_convrot.DEFAULT_CONVROT_GROUPSIZE", GROUP)
    model = _read(monkeypatch, release, path)
    assert model is not None
    assert model._unsloth_runtime_quant == "int8" and model._unsloth_prequant_path == str(path)
    modules = dict(model.named_modules())
    blocks = [f for f in ref if f.startswith("transformer_blocks.")]
    conditioning = [f for f in ref if not f.startswith("transformer_blocks.")]
    assert blocks and conditioning and rotated
    for fqn in blocks:
        m = modules[fqn]
        codes, scale, _bias = ref[fqn]
        assert type(m).__name__ == "NativeWeightOnlyLinear"
        assert m.act_int8 and m.rot_group == (GROUP if fqn in rotated else 0)
        # the stored codes and float32 scales, unchanged (nothing quantised at load)
        assert torch.equal(m.weight_q, codes)
        assert torch.equal(m.weight_scale.view(torch.float32), scale)
    for fqn in conditioning:
        m = modules[fqn]
        codes, scale, _bias = ref[fqn]
        assert isinstance(m, torch.nn.Linear) and m.weight.dtype == torch.bfloat16
        assert is_rotated_linear(m) == (fqn in rotated)
        want = (codes.float() * scale[:, None]).to(torch.bfloat16)
        assert torch.equal(m.weight, want)
    # what the file keeps dense keeps its stored precision
    assert model.proj_in.weight.dtype == torch.float32
    assert model.transformer_blocks[0].adaln_proj.linear.weight.dtype == torch.float32
    assert model.transformer_blocks[0].norm1.weight.dtype == torch.bfloat16
    assert not any(t.device.type == "meta" for t in (*model.parameters(), *model.buffers()))


def test_a_native_block_linear_computes_the_rotated_dequantised_product(
    monkeypatch, release, tmp_path
):
    path = tmp_path / "MiniMax-H3-Image-INT8-ConvRot.safetensors"
    ref, rotated = _write_hosted(path, str(release))
    monkeypatch.setattr("core.inference.diffusion_convrot.DEFAULT_CONVROT_GROUPSIZE", GROUP)
    model = _read(monkeypatch, release, path)
    fqn = next(f for f in rotated if f.startswith("transformer_blocks."))
    m = model.get_submodule(fqn)
    codes, scale, _bias = ref[fqn]
    x = torch.randn(7, m.in_features, generator = torch.Generator().manual_seed(3)).to(torch.bfloat16)
    from core.inference.diffusion_convrot import rotate_convrot_activation

    xr = rotate_convrot_activation(x.float(), _hadamard(GROUP), GROUP)
    want = xr @ (codes.float() * scale[:, None]).T
    got = m(x).float()
    assert torch.allclose(got, want, rtol = 2e-2, atol = 2e-2)


@pytest.mark.parametrize(
    "case",
    ["family", "group", "base", "zero_point", "kill"],
)
def test_a_file_that_is_not_the_build_is_refused(monkeypatch, release, tmp_path, case):
    path = tmp_path / "MiniMax-H3-Image-INT8-ConvRot.safetensors"
    _write_hosted(
        path,
        "someone/H3-finetune" if case == "base" else str(release),
        family = "minimax-h3" if case == "family" else None,
        zero = 1 if case == "zero_point" else 0,
    )
    if case != "group":
        monkeypatch.setattr("core.inference.diffusion_convrot.DEFAULT_CONVROT_GROUPSIZE", GROUP)
    if case == "kill":
        # the reader itself is reached only through the reason; an unreadable file stays None
        path.write_bytes(b"not a safetensors file")
    assert _read(monkeypatch, release, path) is None


def test_no_reachable_hosted_file_reads_nothing(monkeypatch, release):
    monkeypatch.setattr(R, "_resolve_hosted_path", lambda *a, **k: None)
    assert (
        R.load_h3_image_rdna_transformer(
            str(release), device = "cpu", hf_token = None, cache_dir = None, local_files_only = True
        )
        is None
    )


# ── the pipeline load takes it ──


def _pipeline(
    monkeypatch,
    release,
    tmp_path,
    *,
    reason,
    torchao = True,
    quant = "int8",
    torchao_loads = None,
    hub_lookups = None,
    resolve = None,
):
    import _minimax_h3_image_tiny as tiny

    te = tiny.make_text_encoder(tiny.make_tokenizer_and_processor(tmp_path / "tok")[0])
    path = tmp_path / "MiniMax-H3-Image-INT8-ConvRot.safetensors"
    _write_hosted(path, REPO)
    monkeypatch.setattr("core.inference.diffusion_convrot.DEFAULT_CONVROT_GROUPSIZE", GROUP)
    monkeypatch.setattr(R, "_resolve_hosted_path", lambda *a, **k: str(path))
    monkeypatch.setattr(
        prequant,
        "_load_transformer_config",
        lambda cls, *a, **k: cls.load_config(str(release), subfolder = "transformer"),
    )
    monkeypatch.setattr(h3i, "_hub_files", lambda *a, **k: release)
    hub_lookups = [] if hub_lookups is None else hub_lookups
    monkeypatch.setattr(
        h3i, "_hosted_int8_reachable", lambda *a, **k: hub_lookups.append(1) or True
    )
    monkeypatch.setattr(h3i, "_rdna_reason", lambda device, dtype = None: reason)
    monkeypatch.setattr(
        h3i,
        "resolve_dit_scheme",
        resolve
        or (lambda req, **k: ("int8", "int8 requested") if req == "int8" else (None, "bf16")),
    )
    _stub_torchao(monkeypatch, not torchao)
    torchao_loads = [] if torchao_loads is None else torchao_loads
    monkeypatch.setattr(
        h3i,
        "load_hosted_prequant_transformer",
        lambda *a, **k: torchao_loads.append(1),
    )
    pipe = h3i.load_minimax_h3_image_pipeline(
        REPO, device = "cpu", text_encoder = te, transformer_quant = quant
    )
    return pipe, torchao_loads


def test_the_pipeline_load_reads_the_hosted_file_natively_and_renders(
    monkeypatch, release, tmp_path
):
    pipe, torchao_loads = _pipeline(
        monkeypatch, release, tmp_path, reason = R.RDNA_H3_IMAGE_W8A8_REASON
    )
    report = pipe._unsloth_h3_report.as_dict()
    assert report["layout"] == "hosted_native_w8a8_rdna" and report["transformer_quant"] == "int8"
    assert R.RDNA_H3_IMAGE_W8A8_REASON in report["transformer_quant_reason"]
    assert torchao_loads == []
    natives = [
        m for m in pipe.transformer.modules() if type(m).__name__ == "NativeWeightOnlyLinear"
    ]
    assert natives and not any(
        type(m).__name__ == "H3ImageRowPad" for m in pipe.transformer.modules()
    )
    image = pipe(
        prompt = "a red fox", width = 64, height = 64, num_inference_steps = 2, output_type = "pt"
    ).images
    assert torch.isfinite(image).all()


def test_without_the_reason_the_pipeline_keeps_the_torchao_hosted_load(
    monkeypatch, release, tmp_path
):
    monkeypatch.setattr(
        R, "load_h3_image_rdna_transformer", lambda *a, **k: pytest.fail("RDNA read")
    )

    def dense(*a, **k):
        raise RuntimeError("dense shards")

    # the stand-in torchao loader returns nothing, so the load moves on to the dense shards (stopped here)
    monkeypatch.setattr(h3i, "load_h3_image_transformer", dense)
    torchao_loads: list = []
    with pytest.raises(RuntimeError, match = "dense shards"):
        _pipeline(monkeypatch, release, tmp_path, reason = None, torchao_loads = torchao_loads)
    assert torchao_loads == [1]


def test_a_stub_torchao_load_whose_hosted_read_fails_says_so(monkeypatch, release, tmp_path):
    monkeypatch.setattr(R, "load_h3_image_rdna_transformer", lambda *a, **k: None)
    torchao_loads: list = []
    with pytest.raises(RuntimeError, match = "no torchao"):
        _pipeline(
            monkeypatch,
            release,
            tmp_path,
            reason = R.RDNA_H3_IMAGE_W8A8_REASON,
            torchao = False,
            torchao_loads = torchao_loads,
        )
    assert torchao_loads == []


@pytest.mark.parametrize(
    "platform, opt_in, quant, lookup",
    [
        ("nvidia", "1", None, False),
        ("nvidia", "1", "int8", False),
        ("rocm", None, None, True),
        ("rocm", "0", None, False),
        ("rocm", "1", "int8", False),
        ("rocm", "1", "bf16", False),
        ("rocm", "1", None, True),
        ("rocm", "1", "auto", True),
    ],
)
def test_the_hosted_int8_hub_lookup_runs_only_for_a_rocm_auto(
    monkeypatch, platform, opt_in, quant, lookup
):
    (_fake_rocm if platform == "rocm" else _fake_nvidia)(monkeypatch)
    _stub_torchao(monkeypatch, stubbed = False)
    if opt_in is not None:
        monkeypatch.setenv(R.H3_IMAGE_RDNA_AUTO_ENV, opt_in)
    assert h3i._rdna_auto_may_apply(quant) is lookup


def test_an_nvidia_pipeline_load_makes_no_hosted_int8_hub_lookup(monkeypatch, release, tmp_path):
    _fake_nvidia(monkeypatch)
    monkeypatch.setenv(R.H3_IMAGE_RDNA_AUTO_ENV, "1")
    hub_lookups: list = []
    _pipeline(
        monkeypatch,
        release,
        tmp_path,
        reason = R.RDNA_H3_IMAGE_W8A8_REASON,
        quant = None,
        hub_lookups = hub_lookups,
    )
    assert hub_lookups == []


def test_an_oom_in_the_kernel_probe_is_not_remembered(monkeypatch):
    import core._torchao_stub as stub

    monkeypatch.setattr(stub, "torch_is_rocm", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "7.2.0", raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda torch_: True)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda torch_, ordinal: "gfx1151")
    monkeypatch.setattr(rdna, "_triton_version_ok", lambda: True)
    monkeypatch.setattr(rdna, "_kernels", lambda: object())
    monkeypatch.setattr(rdna, "_ops", lambda: type("Ops", (), {"rotq": None, "mm": None})())
    monkeypatch.setitem(rdna._STATE, "devices", {})
    monkeypatch.setitem(rdna._STATE, "on", {})
    runs = []

    def probe(device):
        runs.append(device)
        if len(runs) == 1:
            raise torch.cuda.OutOfMemoryError("HIP out of memory")
        return None

    monkeypatch.setattr(rdna, "_probe", probe)
    dev = torch.device("cuda", 0)
    assert rdna.prepare(dev) is False
    assert rdna.prepare(dev) is True
    assert len(runs) == 2


def test_the_no_torchao_reader_opt_out_turns_the_route_off_under_the_stub(monkeypatch):
    import core._torchao_stub as stub

    calls = []
    _fake_rocm(monkeypatch, calls = calls)
    monkeypatch.setenv("UNSLOTH_ROCM_HOSTED_INT8_NO_TORCHAO", "0")
    monkeypatch.setattr(stub, "is_stubbed", lambda name: name == "torchao")
    assert R.rdna_h3_image_w8a8_reason("cuda:0", torch.bfloat16) is None
    assert calls == []
    # with a real torchao the switch governs nothing here
    monkeypatch.setattr(stub, "is_stubbed", lambda name: False)
    assert R.rdna_h3_image_w8a8_reason("cuda:0", torch.bfloat16) == R.RDNA_H3_IMAGE_W8A8_REASON


def test_an_opted_in_auto_without_the_route_keeps_the_fit_pick(monkeypatch, release, tmp_path):
    """Auto took int8 for the native route; an fp16 load or a failed probe drops it, so the fit pick stands."""
    monkeypatch.setattr(
        R, "load_h3_image_rdna_transformer", lambda *a, **k: pytest.fail("RDNA read")
    )
    monkeypatch.setattr(h3i, "_auto_scheme_by_fit", lambda *a, **k: (None, "auto: bf16 fits"))
    torchao_loads: list = []
    pipe, _ = _pipeline(
        monkeypatch,
        release,
        tmp_path,
        reason = None,
        quant = None,
        torchao_loads = torchao_loads,
        resolve = lambda req, **k: ("int8", R.RDNA_H3_IMAGE_AUTO_REASON),
    )
    report = pipe._unsloth_h3_report.as_dict()
    assert report["transformer_quant"] == "bf16"
    assert report["transformer_quant_reason"] == "auto: bf16 fits"
    assert torchao_loads == []


def test_an_empty_rotation_manifest_is_refused(monkeypatch, release, tmp_path):
    path = tmp_path / "MiniMax-H3-Image-INT8-ConvRot.safetensors"
    _write_hosted(path, str(release))
    monkeypatch.setattr("core.inference.diffusion_convrot.DEFAULT_CONVROT_GROUPSIZE", GROUP)
    assert _read(monkeypatch, release, path) is not None
    from safetensors import safe_open
    from safetensors.torch import save_file
    from core.inference.diffusion_convrot import ROTATION_FQNS_KEY

    with safe_open(str(path), "pt") as f:
        header = dict(f.metadata())
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    for key, value in list(header.items()):
        if value.startswith("{") and ROTATION_FQNS_KEY in value:
            meta = json.loads(value)
            meta[ROTATION_FQNS_KEY] = []
            header[key] = json.dumps(meta)
    save_file(tensors, str(path), metadata = header)
    assert _read(monkeypatch, release, path) is None


@pytest.mark.parametrize("local, lora", [(True, False), (False, True)])
def test_preflight_refuses_what_the_rdna_route_cannot_read_under_the_stub(
    monkeypatch, tmp_path, local, lora
):
    _fake_rocm(monkeypatch)
    _stub_torchao(monkeypatch, True)
    repo = str(tmp_path) if local else REPO
    if lora:  # merged into the hosted file, unless that is switched off
        assert h3i.explicit_scheme_refusal("int8", "cuda", repo_id = REPO, has_lora = True) is None
        monkeypatch.setenv("UNSLOTH_DIFFUSION_HOSTED_INT8_LORA", "0")
    assert "torchao" in h3i.explicit_scheme_refusal("int8", "cuda", repo_id = repo, has_lora = lora)
    assert h3i.explicit_scheme_refusal("int8", "cuda", repo_id = REPO) is None


def test_a_forced_streamed_placement_plans_without_the_native_route(monkeypatch):
    _fake_rocm(monkeypatch)
    _stub_torchao(monkeypatch, False)
    monkeypatch.setenv(R.H3_IMAGE_RDNA_AUTO_ENV, "1")
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_RDNA_STREAM", "0")
    seen = []
    monkeypatch.setattr(
        h3i, "resolve_dit_scheme", lambda req, **k: seen.append(k["hosted_int8"]) or ("int8", "x")
    )
    monkeypatch.setattr(h3i, "_planning_budgets", lambda dev, r = 0.0: (120.0, 200.0))
    monkeypatch.setenv(h3i.PLACEMENT_ENV, "stream")
    h3i.planned_dit_scheme(None, "cuda")
    monkeypatch.setenv(h3i.PLACEMENT_ENV, "resident")
    h3i.planned_dit_scheme(None, "cuda")
    assert seen == [False, True]


# ── recheck fixes ──


def test_the_native_linears_probe_the_load_card_not_card_zero(monkeypatch, release, tmp_path):
    """The stand-in Linears are meta, so each native Linear probes the current card: on a second ROCm card that
    must be the load's card, else ``_rdna`` stays False there and the shared QKV quant never serves."""
    from core.inference import diffusion_native_quant as dq

    path = tmp_path / "MiniMax-H3-Image-INT8-ConvRot.safetensors"
    _write_hosted(path, str(release))
    monkeypatch.setattr("core.inference.diffusion_convrot.DEFAULT_CONVROT_GROUPSIZE", GROUP)
    _fake_rocm(monkeypatch)
    current = [0]

    class _Card:
        def __init__(self, dev):
            self.index = torch.device(dev).index

        def __enter__(self):
            self.prev, current[0] = current[0], self.index
            return self

        def __exit__(self, *exc):
            current[0] = self.prev
            return False

    monkeypatch.setattr(torch.cuda, "device", _Card)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    probed = []

    def prepare(device = None):
        # as rdna.prepare: no device means the current card; card 0 is not an RDNA card, card 1 is
        index = current[0] if device is None else torch.device(device).index
        probed.append(index)
        return index == 1

    monkeypatch.setattr(rdna, "prepare", prepare)
    monkeypatch.setattr(rdna, "shape_supported", lambda i, o, g: True)
    real = dq.native_linear_class()
    built = []

    class NativeWeightOnlyLinear(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            built.append(self)

    monkeypatch.setattr(dq, "native_linear_class", lambda: NativeWeightOnlyLinear)
    monkeypatch.setattr(R, "_resolve_hosted_path", lambda *a, **k: str(path))
    monkeypatch.setattr(
        prequant,
        "_load_transformer_config",
        lambda cls, *a, **k: cls.load_config(str(release), subfolder = "transformer"),
    )
    # the upload to cuda:1 cannot run on this CPU host; the Linears are built before it
    R.load_h3_image_rdna_transformer(
        str(release), device = "cuda:1", hf_token = None, cache_dir = None, local_files_only = True
    )
    assert built and probed
    assert set(probed) == {1}
    assert all(m._rdna for m in built)
    assert current[0] == 0


def test_the_download_plan_never_runs_the_allocating_probe(monkeypatch):
    """The download plan runs before eviction: the opted-in Auto answers without the kernel probe there."""
    calls = []
    _fake_rocm(monkeypatch, calls = calls)
    _stub_torchao(monkeypatch, False)
    monkeypatch.setattr(h3i, "_planning_budgets", lambda dev, reclaimable = 0.0: (120.0, 120.0))
    monkeypatch.setenv(R.H3_IMAGE_RDNA_AUTO_ENV, "1")
    assert h3i.planned_dit_scheme(None, "cuda") == "int8"
    assert calls == []
    # the load's own answer still probes
    assert h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 120.0, hosted_int8 = True)[0] == "int8"
    assert len(calls) == 1


def test_the_torchao_stub_looks_up_the_hosted_int8_file_for_auto(monkeypatch):
    calls = []
    _fake_rocm(monkeypatch, calls = calls)
    _stub_torchao(monkeypatch, True)
    assert h3i._rdna_auto_may_apply(None) is True
    assert h3i._rdna_auto_may_apply(None, "cuda") is True
    assert calls == []
    assert h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 100.0, hosted_int8 = True)[0] == "int8"
    _stub_torchao(monkeypatch, False)
    assert h3i._rdna_auto_may_apply(None, "cuda") is True


@pytest.mark.parametrize("placement", ["stream", "sequential"])
def test_preflight_refuses_a_forced_streamed_int8_under_the_stub(monkeypatch, placement):
    """When UNSLOTH_H3_IMAGE_RDNA_STREAM=0 pins the RDNA route to resident placements, under the stub a forced
    streamed int8 is refused before eviction and the hosted download, not inside the load."""
    _fake_rocm(monkeypatch)
    _stub_torchao(monkeypatch, True)
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_RDNA_STREAM", "0")
    monkeypatch.setenv(h3i.PLACEMENT_ENV, placement)
    why = h3i.explicit_scheme_refusal("int8", "cuda", repo_id = REPO)
    assert why is not None and "resident" in why and placement in why
    # a resident placement, or a real torchao, keeps the old answers
    monkeypatch.setenv(h3i.PLACEMENT_ENV, "resident")
    assert h3i.explicit_scheme_refusal("int8", "cuda", repo_id = REPO) is None
    monkeypatch.setenv(h3i.PLACEMENT_ENV, placement)
    _stub_torchao(monkeypatch, False)
    assert h3i.explicit_scheme_refusal("int8", "cuda", repo_id = REPO) is None


def test_a_stub_load_that_streams_names_the_placement(monkeypatch, release, tmp_path):
    """With UNSLOTH_H3_IMAGE_RDNA_STREAM=0 a streamed placement drops the RDNA route; under the stub the load says
    that, not an unreadable file."""
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_RDNA_STREAM", "0")
    monkeypatch.setattr(
        R, "load_h3_image_rdna_transformer", lambda *a, **k: pytest.fail("RDNA read")
    )
    import dataclasses

    real_plan = h3i.plan_placement
    # this CPU host plans resident whatever is forced: a tight card streams the DiT
    monkeypatch.setattr(
        h3i,
        "plan_placement",
        lambda **k: dataclasses.replace(real_plan(**k), placement = h3i.PLACE_STREAM),
    )
    torchao_loads: list = []
    with pytest.raises(RuntimeError, match = "need a resident DiT") as err:
        _pipeline(
            monkeypatch,
            release,
            tmp_path,
            reason = R.RDNA_H3_IMAGE_W8A8_REASON,
            torchao = False,
            torchao_loads = torchao_loads,
        )
    assert "no torchao" in str(err.value)
    # Refusal must come before the 33 GB hosted torchao read
    assert torchao_loads == []


@pytest.mark.parametrize("torchao", [True, False], ids = ["linux", "windows_stub"])
def test_an_auto_pick_whose_hosted_read_fails_keeps_the_fit_pick(
    monkeypatch, release, tmp_path, torchao
):
    monkeypatch.setattr(R, "load_h3_image_rdna_transformer", lambda *a, **k: None)
    monkeypatch.setattr(h3i, "_auto_scheme_by_fit", lambda *a, **k: (None, "auto: bf16 fits"))
    torchao_loads: list = []
    pipe, _ = _pipeline(
        monkeypatch,
        release,
        tmp_path,
        reason = R.RDNA_H3_IMAGE_W8A8_REASON,
        quant = None,
        torchao = torchao,
        torchao_loads = torchao_loads,
        resolve = lambda req, **k: ("int8", R.RDNA_H3_IMAGE_AUTO_REASON),
    )
    report = pipe._unsloth_h3_report.as_dict()
    assert report["transformer_quant"] == "bf16"
    assert report["transformer_quant_reason"] == "auto: bf16 fits"
    assert torchao_loads == []


def test_an_explicit_int8_whose_hosted_read_fails_keeps_the_torchao_build(
    monkeypatch, release, tmp_path
):
    monkeypatch.setattr(R, "load_h3_image_rdna_transformer", lambda *a, **k: None)
    torchao_loads: list = []
    try:
        pipe, _ = _pipeline(
            monkeypatch,
            release,
            tmp_path,
            reason = R.RDNA_H3_IMAGE_W8A8_REASON,
            torchao_loads = torchao_loads,
        )
    except Exception:  # noqa: BLE001 - the at-load torchao build may need a real card; the attempt is the point
        pipe = None
    assert torchao_loads == [1]
    if pipe is not None:
        assert pipe._unsloth_h3_report.as_dict()["transformer_quant"] == "int8"


def test_other_families_keep_their_rocm_auto_tables():
    """The H3-Image Auto rung is family-local: the shared ROCm AUTO and explicit W8A8 tables stay as they are."""
    from core.inference import diffusion_transformer_quant as dtq
    from core.inference.diffusion_rocm_hosted_int8 import ROCM_IMAGE_HOSTED_INT8_ARCHS

    assert sorted(dtq._FAMILY_RDNA_AUTO_W8A8) == [
        "flux.3-klein",
        "krea-2",
        "moss-image",
        "moss-image-base",
        "qwen-image",
        "qwen-image-2.1",
        "z-image",
    ]
    assert "minimax-h3-image" not in dtq._FAMILY_RDNA_AUTO_W8A8
    assert sorted(dtq._FAMILY_RDNA_EXPLICIT_W8A8) == [
        "flux.3-klein",
        "flux.3-klein-base",
        "krea-2",
        "ltx-2.5",
        "z-image",
    ]
    assert ROCM_IMAGE_HOSTED_INT8_ARCHS == frozenset({"gfx1151"})


@pytest.mark.parametrize("site", ["read_fails", "streamed"])
@pytest.mark.parametrize("torchao", [True, False], ids = ["linux", "windows_stub"])
def test_an_auto_fallback_whose_fit_pick_is_int8(monkeypatch, release, tmp_path, site, torchao):
    """bf16 does not stay resident either: with torchao the fit pick stands (base behavior); under the stub Auto
    loads a bf16 DiT, never a refusal for an int8 the user did not ask for."""
    import dataclasses

    monkeypatch.setattr(
        h3i, "_auto_scheme_by_fit", lambda *a, **k: ("int8", "auto: bf16 does not fit")
    )
    if site == "read_fails":
        monkeypatch.setattr(R, "load_h3_image_rdna_transformer", lambda *a, **k: None)
    else:
        monkeypatch.setenv("UNSLOTH_H3_IMAGE_RDNA_STREAM", "0")
        monkeypatch.setattr(
            R, "load_h3_image_rdna_transformer", lambda *a, **k: pytest.fail("RDNA read")
        )
        real_plan = h3i.plan_placement
        monkeypatch.setattr(
            h3i,
            "plan_placement",
            lambda **k: dataclasses.replace(real_plan(**k), placement = h3i.PLACE_STREAM),
        )
    torchao_loads: list = []
    try:
        pipe, _ = _pipeline(
            monkeypatch,
            release,
            tmp_path,
            reason = R.RDNA_H3_IMAGE_W8A8_REASON,
            quant = None,
            torchao = torchao,
            torchao_loads = torchao_loads,
            resolve = lambda req, **k: ("int8", R.RDNA_H3_IMAGE_AUTO_REASON),
        )
    except RuntimeError as exc:  # torchao arm: the mocked torchao read returns nothing
        assert torchao, exc
        assert torchao_loads == [1]
        return
    report = pipe._unsloth_h3_report.as_dict()
    if torchao:
        assert torchao_loads == [1]
    else:
        assert torchao_loads == []
        assert report["transformer_quant"] == "bf16"
        assert report["transformer_quant_reason"] == "torchao unavailable: bf16"


@pytest.mark.parametrize("stubbed", [False, True], ids = ["linux", "windows_stub"])
@pytest.mark.parametrize("budget", [24.0, 32.0])
def test_a_small_budget_plans_no_hosted_int8_under_the_stub(monkeypatch, stubbed, budget):
    """With UNSLOTH_H3_IMAGE_RDNA_STREAM=0 a streamed int8 DiT under the stub falls back to the bf16 shards, so the
    plan must not fetch the hosted file; with torchao the fit pick reads that file anyway."""
    _fake_rocm(monkeypatch)
    _stub_torchao(monkeypatch, stubbed)
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_RDNA_STREAM", "0")
    monkeypatch.setattr(h3i, "_planning_budgets", lambda dev, reclaimable = 0.0: (budget, budget))
    assert h3i.planned_dit_scheme(None, "cuda") == (None if stubbed else "int8")
    monkeypatch.setattr(h3i, "_planning_budgets", lambda dev, reclaimable = 0.0: (120.0, 120.0))
    assert h3i.planned_dit_scheme(None, "cuda") == "int8"
