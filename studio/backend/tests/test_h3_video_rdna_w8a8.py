# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 (video) int8 on ROCm RDNA (``video_minimax_h3_rdna``): the hosted INT8-ConvRot denoiser read with plain
safetensors as native W8A8 Linears, the explicit-int8 preflight on a measured RDNA card (was an HTTP 409), the kill
switches, Auto's int8 pick on a measured RDNA card (opt-out UNSLOTH_H3_VIDEO_RDNA_AUTO=0), and NVIDIA / other
families untouched. CPU only: the card, the ROCm build and the RDNA kernel probe are
faked, the denoiser is the tiny random H3 video one and the hosted file is written here in the hosted layout (curve
AdaLN, ConvRot codes, bf16 [out, 1] row scales, no zero points, float32 embedders / heads)."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
for p in (_BACKEND, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
pytest.importorskip("transformers")
pytest.importorskip("accelerate")
pytest.importorskip("safetensors")

from core.inference import diffusion_native_w8a8_rdna as rdna  # noqa: E402
from core.inference import diffusion_prequant as prequant  # noqa: E402
from core.inference import rocm_bf16  # noqa: E402
from core.inference import video as V  # noqa: E402
from core.inference import video_minimax_h3_rdna as R  # noqa: E402

GROUP = 16
BASE = "MiniMaxAI/MiniMax-H3"
KILL_ENVS = (
    R.H3_VIDEO_RDNA_ENV,
    "UNSLOTH_NATIVE_INT8_ACT",
    rdna.RDNA_TRITON_ENV,
    "UNSLOTH_ROCM_IMAGE_HOSTED_INT8",
    "UNSLOTH_DIFFUSION_INT8_CONVROT",
)
GFX1201_ENV = "UNSLOTH_H3_VIDEO_RDNA_GFX1201"
H3 = SimpleNamespace(name = "minimax-h3", modular_workflow = "fl2va", label = "MiniMax-H3")


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for env in KILL_ENVS + (GFX1201_ENV, R.H3_VIDEO_RDNA_AUTO_ENV):
        monkeypatch.delenv(env, raising = False)


def _target(ordinal = 0, dtype = None):
    return SimpleNamespace(
        device = "cuda", ordinal = ordinal, dtype = dtype or torch.bfloat16, backend = "cuda"
    )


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
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda torch_: False)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda torch_, ordinal: "")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev = None: cap)
    monkeypatch.setattr(rdna, "prepare", lambda device = None: pytest.fail("RDNA probe on NVIDIA"))


# -- the route's reason and kill switches --


def test_the_reason_on_a_measured_rdna_card(monkeypatch):
    calls: list = []
    _fake_rocm(monkeypatch, calls = calls)
    assert R.rdna_h3_video_w8a8_reason(H3, _target(1), "int8") == R.RDNA_H3_VIDEO_W8A8_REASON
    # the probe runs on the load's own card, not card 0
    assert [str(c) for c in calls] == ["cuda:1"]
    assert V._h3_video_rdna_int8_reason(H3, _target(), "int8") == R.RDNA_H3_VIDEO_W8A8_REASON


@pytest.mark.parametrize("env", KILL_ENVS)
def test_every_kill_switch_drops_the_reason(monkeypatch, env):
    _fake_rocm(monkeypatch)
    monkeypatch.setenv(env, "0")
    assert R.rdna_h3_video_w8a8_reason(H3, _target(), "int8") is None


@pytest.mark.parametrize("requested", [None, "auto", "none", "fp8", "bf16"])
def test_only_an_explicit_int8_takes_the_route(monkeypatch, requested):
    _fake_rocm(monkeypatch, calls = [])
    assert R.rdna_h3_video_w8a8_reason(H3, _target(), requested) is None
    assert V._h3_video_rdna_int8_reason(H3, _target(), requested) is None


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1200", "gfx942"])
def test_unmeasured_archs_keep_the_old_answer(monkeypatch, arch):
    _fake_rocm(monkeypatch, arch = arch)
    assert R.rdna_h3_video_w8a8_reason(H3, _target(), "int8") is None


def test_a_failed_probe_an_fp16_load_a_cpu_target_or_another_family_has_no_reason(monkeypatch):
    _fake_rocm(monkeypatch, probe = False)
    assert R.rdna_h3_video_w8a8_reason(H3, _target(), "int8") is None
    # preflight never runs the allocating probe: the load asks again with it
    assert R.rdna_h3_video_w8a8_reason(H3, _target(), "int8", probe = False) is not None
    _fake_rocm(monkeypatch)
    assert R.rdna_h3_video_w8a8_reason(H3, _target(dtype = torch.float16), "int8") is None
    assert R.rdna_h3_video_w8a8_reason(H3, SimpleNamespace(device = "cpu"), "int8") is None
    for name in ("minimax-h3-image", "ltx-2", "wan"):
        assert R.rdna_h3_video_w8a8_reason(SimpleNamespace(name = name), _target(), "int8") is None


def test_nvidia_never_probes_the_rdna_kernels(monkeypatch):
    _fake_nvidia(monkeypatch)
    assert R.rdna_h3_video_w8a8_reason(H3, _target(), "int8") is None


def test_a_raising_probe_reads_as_no_reason(monkeypatch):
    _fake_rocm(monkeypatch)

    def boom(device = None):
        raise RuntimeError("probe crashed")

    monkeypatch.setattr(rdna, "prepare", boom)
    assert R.rdna_h3_video_w8a8_reason(H3, _target(), "int8") is None


# -- preflight: an explicit int8 H3 video load on ROCm --


def _preflight(target, quant = "int8"):
    return V._assert_video_precision_for_target(
        H3, target, model_kind = "pipeline", transformer_quant = quant, text_encoder_quant = None
    )


def test_preflight_admits_explicit_int8_on_a_measured_rdna_card(monkeypatch):
    _fake_rocm(monkeypatch, calls = (calls := []))
    _preflight(_target())
    assert calls == []  # preflight never touches the card


@pytest.mark.parametrize("kill", [R.H3_VIDEO_RDNA_ENV, rdna.RDNA_TRITON_ENV])
def test_preflight_still_refuses_with_the_route_off(monkeypatch, kill):
    _fake_rocm(monkeypatch)
    monkeypatch.setenv(kill, "0")
    with pytest.raises(RuntimeError, match = "NVIDIA tensor-core paths"):
        _preflight(_target())


def test_preflight_on_an_unmeasured_rocm_card_still_refuses(monkeypatch):
    _fake_rocm(monkeypatch, arch = "gfx1100")
    with pytest.raises(RuntimeError, match = "NVIDIA tensor-core paths"):
        _preflight(_target())


def test_preflight_on_nvidia_is_unchanged(monkeypatch):
    """The CUDA answer comes from the torchao rule, before and after: the RDNA route is never asked."""
    _fake_nvidia(monkeypatch)
    asked: list = []
    monkeypatch.setattr(
        R, "rdna_h3_video_w8a8_reason", lambda *a, **k: asked.append(a) or pytest.fail("asked")
    )
    monkeypatch.setattr(V, "dense_transformer_supported", lambda target: True)
    monkeypatch.setattr(V, "select_transformer_quant_scheme", lambda *a, **k: "int8")
    _preflight(_target())
    monkeypatch.setattr(V, "select_transformer_quant_scheme", lambda *a, **k: None)
    with pytest.raises(RuntimeError):
        _preflight(_target())
    assert asked == []


# -- the loader takes the route only for an explicit int8 on the RDNA card --


def _h3_load_tree():
    tree = ast.parse((_BACKEND / "core/inference/video.py").read_text(encoding = "utf-8"))
    return next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_load_h3_modular_pipeline"
    )


def test_the_h3_loader_reads_the_hosted_file_natively_only_under_the_reason():
    load = _h3_load_tree()
    src = ast.unparse(load)
    assert "load_h3_video_rdna_transformer(" in src
    reason = next(
        n
        for n in ast.walk(load)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "rdna_reason" for t in n.targets)
    )
    text = ast.unparse(reason.value)
    # an explicit pick, or Auto's RDNA pick (below), and the load-time ask runs the kernel probe
    assert "auto_fallback_scheme is None" in text
    assert "_h3_video_rdna_int8_reason(fam, umem_target, scheme, probe=True)" in text
    branch = next(
        n
        for n in ast.walk(load)
        if isinstance(n, ast.If) and "rdna_reason is not None" in ast.unparse(n.test)
    )
    body = ast.unparse(branch)
    assert "load_h3_video_rdna_transformer(" in ast.unparse(branch.body)
    # the torchao build stays the other branch, unchanged
    assert "load_prequantized_transformer(" in ast.unparse(branch.orelse)
    assert "subfolder=denoiser_component" in body
    # built on the host like the torchao seed: H3's placement (resident, pinned or streamed) moves it once
    assert "device='cpu'" in ast.unparse(branch.body)


# -- the hosted file read as native W8A8 Linears --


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
    *,
    base = BASE,
    family = "minimax-h3",
    group = GROUP,
    zero = None,
    seed = 0,
):
    """The tiny H3 video denoiser as the hosted INT8-ConvRot file: codes in the rotated basis, bf16 [out, 1] scales,
    curve AdaLN, float32 embedders / heads / audio projections, bf16 elsewhere, Studio's unsloth_metadata."""
    import _minimax_h3_image_tiny as itiny
    import _minimax_h3_video_tiny as tiny
    from safetensors.torch import save_file

    from core.inference.diffusion_convrot import (
        CONVROT_KIND,
        ROTATION_FQNS_KEY,
        ROTATION_GROUP_KEY,
        ROTATION_KEY,
    )
    from core.inference.video_minimax_h3_adaln import h3_prepare_prequant_model

    meta = {
        "base_model_id": base,
        "family": family,
        "scheme": "int8",
        "quant_backend": "torchao",
        "adaln_form": "curve",
        "curve_dim": 8,
        "curve_grid": 17,
        "adaln_dtype": "float32",
        "adaln_out_dtype": "bfloat16",
        "torch_dtype": "bfloat16",
        "transformer_class": "MiniMaxH3Transformer3DModel",
        ROTATION_KEY: CONVROT_KIND,
        ROTATION_GROUP_KEY: group,
    }
    torch.manual_seed(seed)
    model = diffusers.MiniMaxH3Transformer3DModel(**tiny.TINY_TRANSFORMER).eval()
    h3_prepare_prequant_model()(model, meta)
    itiny.randomize(model, seed)
    fp32 = (
        "proj_in.",
        "proj_out.",
        "audio_proj_in.",
        "audio_proj_out.",
        "time_embedder.",
        "norm_out.linear.",
    )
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
        scale = (w.abs().amax(dim = 1, keepdim = True).clamp(min = 1e-12) / 127.0).to(torch.bfloat16)
        codes = (w / scale.float()).round().clamp(-127, 127).to(torch.int8)
        state[fqn + "._weight_qdata"] = codes.contiguous()
        state[fqn + "._weight_scale"] = scale.contiguous()
        if zero is not None:
            state[fqn + "._weight_zero_point"] = torch.full((out_f, 1), zero, dtype = torch.int8)
        ref[fqn] = (codes, scale.float().reshape(-1), modules[fqn].bias)
    meta[ROTATION_FQNS_KEY] = rotated
    save_file(state, str(path), metadata = {"unsloth_metadata": json.dumps(meta)})
    return ref, rotated


@pytest.fixture(scope = "module")
def release(tmp_path_factory):
    from _minimax_h3_video_tiny import make_tiny_h3_video_release
    return make_tiny_h3_video_release(tmp_path_factory.mktemp("h3v_rdna") / "release")


def _source(name = "MiniMax-H3-INT8-ConvRot.safetensors"):
    return prequant.PrequantSource(
        kind = "repo",
        location = "unsloth/MiniMax-H3-FP8",
        filename = name,
        fallback_filenames = ("MiniMax-H3-INT8-ConvRot.pt",),
        declared_filenames = ("MiniMax-H3-INT8-ConvRot.pt",),
    )


def _read(
    monkeypatch,
    release,
    path,
    source = None,
    subfolder = "transformer",
):
    resolved: list = []

    def resolve(src, *a, **k):
        resolved.append((src, prequant._NATIVE_CONVROT_READ.get()))
        return str(path)

    monkeypatch.setattr(prequant, "_resolve_checkpoint_path", resolve)
    monkeypatch.setattr("core.inference.diffusion_convrot.DEFAULT_CONVROT_GROUPSIZE", GROUP)
    model = R.load_h3_video_rdna_transformer(
        diffusers.MiniMaxH3Transformer3DModel,
        BASE,
        source or _source(),
        config_source = str(release),
        subfolder = subfolder,
        device = "cpu",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
    )
    return model, resolved


def test_the_hosted_file_reads_as_native_w8a8_linears(monkeypatch, release, tmp_path):
    path = tmp_path / "MiniMax-H3-INT8-ConvRot.safetensors"
    ref, rotated = _write_hosted(path)
    model, resolved = _read(monkeypatch, release, path)
    assert model is not None
    assert model._unsloth_runtime_quant == "int8" and model._unsloth_prequant_path == str(path)
    # only the ConvRot safetensors build is fetched, inside the native-read scope (the Windows torchao stub)
    ((src, scoped),) = resolved
    assert src.filename == "MiniMax-H3-INT8-ConvRot.safetensors" and src.fallback_filenames == ()
    assert scoped is True
    modules = dict(model.named_modules())
    assert {f.split(".")[0] for f in ref} == {
        "context_embedder",
        "token_refiner",
        "transformer_blocks",
    }
    assert rotated
    for fqn, (codes, scale, _bias) in ref.items():
        m = modules[fqn]
        # every quantised Linear, the conditioning path included, as the torchao build runs it
        assert type(m).__name__ == "NativeWeightOnlyLinear"
        assert m.act_int8 and m.rot_group == (GROUP if fqn in rotated else 0)
        assert torch.equal(m.weight_q, codes)  # the stored codes, nothing quantised at load
        assert torch.equal(m.weight_scale.view(torch.float32), scale)
    # what the file keeps dense keeps its stored precision; the curve AdaLN is installed
    assert model.proj_in.weight.dtype == torch.float32
    assert model.audio_proj_in.weight.dtype == torch.float32
    assert model.transformer_blocks[0].adaln_proj.linear.weight.dtype == torch.float32
    assert model.transformer_blocks[0].norm1.weight.dtype == torch.bfloat16
    assert hasattr(model.time_embedder, "table")
    assert not any(t.device.type == "meta" for t in (*model.parameters(), *model.buffers()))


def test_a_native_linear_computes_the_rotated_dequantised_product(monkeypatch, release, tmp_path):
    path = tmp_path / "MiniMax-H3-INT8-ConvRot.safetensors"
    ref, rotated = _write_hosted(path)
    model, _ = _read(monkeypatch, release, path)
    from core.inference.diffusion_convrot import rotate_convrot_activation

    for fqn in (
        next(f for f in rotated if f.startswith("transformer_blocks.")),
        "context_embedder",
    ):
        m = model.get_submodule(fqn)
        codes, scale, bias = ref[fqn]
        x = torch.randn(7, m.in_features, generator = torch.Generator().manual_seed(3)).to(
            torch.bfloat16
        )
        xr = rotate_convrot_activation(x.float(), _hadamard(GROUP), GROUP)
        want = xr @ (codes.float() * scale[:, None]).T
        if bias is not None:
            want = want + m.bias.float()
        got = m(x).float()
        assert torch.allclose(got, want, rtol = 3e-2, atol = 3e-2), fqn


def test_a_lora_side_branch_attaches_to_the_native_linears(monkeypatch, release, tmp_path):
    pytest.importorskip("peft")
    from safetensors.torch import save_file

    from core.inference import video_lora

    path = tmp_path / "MiniMax-H3-INT8-ConvRot.safetensors"
    ref, _ = _write_hosted(path)
    model, _ = _read(monkeypatch, release, path)
    attn = model.transformer_blocks[0].attn
    x = torch.randn(5, attn.to_q.in_features, generator = torch.Generator().manual_seed(4)).to(
        torch.bfloat16
    )
    base = {n: getattr(attn, n)(x).float() for n in ("to_q", "to_k", "to_v")}
    gen = torch.Generator().manual_seed(5)
    a = torch.randn(4, attn.to_q.in_features, generator = gen) * 0.1
    b = torch.randn(3 * attn.to_q.out_features, 4, generator = gen) * 0.1
    lora = tmp_path / "lora.safetensors"
    save_file(
        {
            "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": a,
            "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": b,
        },
        str(lora),
    )
    # each read of a native layer's weight rebuilds all of it: 20 reads per layer made a real load 20 minutes long
    reads, rebuild = [], type(attn.to_q).dequantized_weight
    monkeypatch.setattr(
        type(attn.to_q),
        "dequantized_weight",
        lambda self, dtype: reads.append(1) or rebuild(self, dtype),
    )
    assert video_lora.attach_side_branch_(model, [(str(lora), 0.5)], family = "minimax-h3") == 3
    assert not reads
    assert attn.to_q.lora_A[video_lora.SIDE_BRANCH_ADAPTER].weight.dtype == torch.bfloat16
    out = attn.to_q.out_features
    for i, n in enumerate(("to_q", "to_k", "to_v")):
        layer = getattr(attn, n)
        assert type(layer.get_base_layer()).__name__ == "NativeWeightOnlyLinear"
        # the stored codes are never rewritten
        assert torch.equal(
            layer.get_base_layer().weight_q, ref[f"transformer_blocks.0.attn.{n}"][0]
        )
        want = base[n] + (x.float() @ a.t()) @ b[out * i : out * (i + 1)].t() * 0.5
        assert torch.allclose(layer(x).float(), want, atol = 2e-2, rtol = 2e-2), n


@pytest.mark.parametrize("case", ["family", "base", "group", "zero_point", "garbage"])
def test_a_file_that_is_not_the_build_is_refused(monkeypatch, release, tmp_path, case):
    path = tmp_path / "MiniMax-H3-INT8-ConvRot.safetensors"
    _write_hosted(
        path,
        family = "minimax-h3-image" if case == "family" else "minimax-h3",
        base = "someone/H3-finetune" if case == "base" else BASE,
        group = 64 if case == "group" else GROUP,
        zero = 1 if case == "zero_point" else None,
    )
    if case == "garbage":
        path.write_bytes(b"not a safetensors file")
    model, _ = _read(monkeypatch, release, path)
    assert model is None


def test_a_source_without_a_convrot_safetensors_build_reads_nothing(monkeypatch, release, tmp_path):
    path = tmp_path / "MiniMax-H3-INT8-ConvRot.safetensors"
    _write_hosted(path)
    only_pickle = prequant.PrequantSource(
        kind = "repo", location = "unsloth/MiniMax-H3-FP8", filename = "MiniMax-H3-INT8-ConvRot.pt"
    )
    model, resolved = _read(monkeypatch, release, path, source = only_pickle)
    assert model is None and resolved == []


def test_the_reference_partition_reads_its_own_config(monkeypatch, release, tmp_path):
    path = tmp_path / "MiniMax-H3-Ref2VA-INT8-ConvRot.safetensors"
    _write_hosted(path)
    asked: list = []
    real = prequant._load_transformer_config

    def config(
        cls,
        base,
        token,
        cache,
        ckpt,
        subfolder = "transformer",
        **k,
    ):
        asked.append((base, subfolder))
        return real(cls, base, token, cache, ckpt, "transformer", **k)

    monkeypatch.setattr(prequant, "_load_transformer_config", config)
    model, _ = _read(
        monkeypatch,
        release,
        path,
        source = _source("MiniMax-H3-Ref2VA-INT8-ConvRot.safetensors"),
        subfolder = "transformer_ref",
    )
    assert model is not None
    assert asked == [(str(release), "transformer_ref")]


# -- the download plan: under the torchao stub the route still stages the hosted file, not the 66 GB dense shards --


def _verified(monkeypatch, *, restricted):
    calls: list = []
    backend = V.VideoBackend.__new__(V.VideoBackend)
    monkeypatch.setattr(prequant, "restricted_prequant_load_supported", lambda *a, **k: restricted)
    monkeypatch.setattr(
        V.VideoBackend, "_denoiser_prequant_covered", lambda self, *a, **k: True, raising = False
    )

    def cached(
        self,
        fam,
        tq,
        base,
        task,
        online = False,
        hf_token = None,
        readable = None,
        gpu_ordinal = None,
    ):
        calls.append(readable)
        return "unsloth/MiniMax-H3-FP8"

    monkeypatch.setattr(V.VideoBackend, "_denoiser_prequant_cached_repo", cached, raising = False)
    monkeypatch.setattr(V, "resolve_diffusion_device_target", lambda **k: _target())
    ok = backend._denoiser_prequant_verified(H3, "int8", BASE, None, None, local_files_only = True)
    return ok, calls


def test_the_plan_stages_the_convrot_file_without_torchao_on_the_route(monkeypatch):
    _fake_rocm(monkeypatch, calls = (probes := []))
    ok, calls = _verified(monkeypatch, restricted = False)
    assert ok is True
    # only the ConvRot safetensors name counts, as for the other torchao-free native reads
    (readable,) = calls
    assert readable("MiniMax-H3-INT8-ConvRot.safetensors") and not readable(
        "MiniMax-H3-INT8-ConvRot.pt"
    )
    assert probes == []  # planning never runs the allocating probe


def test_without_the_route_the_stub_keeps_the_dense_shards(monkeypatch):
    _fake_rocm(monkeypatch)
    monkeypatch.setenv(R.H3_VIDEO_RDNA_ENV, "0")
    ok, calls = _verified(monkeypatch, restricted = False)
    assert ok is False and calls == []


def test_a_real_torchao_plan_is_unchanged(monkeypatch):
    _fake_nvidia(monkeypatch)
    ok, calls = _verified(monkeypatch, restricted = True)
    assert ok is True and calls == [None]


def test_the_route_with_real_torchao_still_plans_only_the_convrot_file(monkeypatch):
    _fake_rocm(monkeypatch)
    ok, calls = _verified(monkeypatch, restricted = True)
    (readable,) = calls
    assert ok is True and not readable("MiniMax-H3-INT8-ConvRot.pt")


def _sources(monkeypatch):
    from core.inference import video_denoiser_prequant

    monkeypatch.setattr(prequant, "resolve_prequant_source", lambda *a, **k: _source())
    monkeypatch.setattr(video_denoiser_prequant, "hosted_denoiser_refused", lambda *a, **k: False)
    monkeypatch.setattr(V, "resolve_diffusion_device_target", lambda **k: _target())
    return V.VideoBackend._denoiser_prequant_source_list(H3, "int8", BASE)


def test_the_planned_and_fetched_source_drops_the_pickle_twin_on_the_route(monkeypatch):
    # a verified cached .pt twin would otherwise be fetched, then the RDNA read downloads the safetensors unplanned
    _fake_rocm(monkeypatch)
    (src,) = _sources(monkeypatch)
    assert list(prequant.candidate_filenames_of(src)) == ["MiniMax-H3-INT8-ConvRot.safetensors"]


def test_off_the_route_the_planned_source_keeps_its_pickle_twin(monkeypatch):
    _fake_nvidia(monkeypatch)
    (src,) = _sources(monkeypatch)
    assert "MiniMax-H3-INT8-ConvRot.pt" in prequant.candidate_filenames_of(src)


# -- Auto (an unset precision) on a measured RDNA card takes the route; everywhere else Auto's rules are unchanged --


def _auto(monkeypatch, *, torchao_ok):
    from core.inference.video_families import detect_video_family

    fam = detect_video_family(BASE)
    monkeypatch.setattr(prequant, "restricted_prequant_load_supported", lambda *a, **k: torchao_ok)
    monkeypatch.setattr(prequant, "torchao_group_offload_supported", lambda: torchao_ok)
    monkeypatch.setattr(V, "video_family_prequant_available", lambda *a, **k: True)
    return V._h3_auto_denoiser_scheme(
        fam,
        target = _target(),
        dtype = torch.bfloat16,
        device = "cuda",
        te_scheme = "int8",
        task = "fl2va",
        base_repo = BASE,
        free_reader = lambda device: 200 * 1024**3,
    )


def test_auto_takes_int8_on_a_measured_rdna_card_without_torchao(monkeypatch):
    _fake_rocm(monkeypatch, calls = (probes := []))
    assert _auto(monkeypatch, torchao_ok = False) == "int8"
    assert probes == []  # planning never runs the allocating probe
    assert R.rdna_h3_video_auto_reason(H3, _target()) == R.RDNA_H3_VIDEO_AUTO_REASON


@pytest.mark.parametrize(
    "env", [R.H3_VIDEO_RDNA_AUTO_ENV, R.H3_VIDEO_RDNA_ENV, rdna.RDNA_TRITON_ENV]
)
def test_the_auto_opt_out_and_kill_switches_keep_autos_old_answer(monkeypatch, env):
    _fake_rocm(monkeypatch)
    monkeypatch.setenv(env, "0")
    # the old rules: no torchao reader, no hosted int8 for Auto
    assert _auto(monkeypatch, torchao_ok = False) is None
    assert R.rdna_h3_video_auto_reason(H3, _target()) is None


def test_auto_on_an_unmeasured_rocm_card_keeps_the_old_answer(monkeypatch):
    _fake_rocm(monkeypatch, arch = "gfx1100")
    assert _auto(monkeypatch, torchao_ok = False) is None


def test_auto_on_nvidia_is_unchanged(monkeypatch):
    _fake_nvidia(monkeypatch)
    assert _auto(monkeypatch, torchao_ok = True) == "int8"
    assert _auto(monkeypatch, torchao_ok = False) is None
    assert R.rdna_h3_video_auto_reason(H3, _target()) is None


def test_the_h3_loader_reads_natively_for_autos_rdna_pick():
    load = _h3_load_tree()
    reason = next(
        n
        for n in ast.walk(load)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "rdna_reason" for t in n.targets)
    )
    text = ast.unparse(reason.value)
    assert "_h3_video_rdna_auto_reason(fam, umem_target, dtype) is not None" in text


def test_gfx1201_reads_the_hosted_denoiser_on_the_rdna_kernels(monkeypatch):
    calls: list = []
    _fake_rocm(monkeypatch, arch = "gfx1201", calls = calls)
    assert R.rdna_h3_video_w8a8_reason(H3, _target(1), "int8") == R.RDNA_H3_VIDEO_W8A8_REASON
    assert [str(c) for c in calls] == ["cuda:1"]  # the kernels' parity probe still gates the load
    assert (
        V._h3_video_rdna_auto_reason(H3, _target(), torch.bfloat16) == R.RDNA_H3_VIDEO_AUTO_REASON
    )
    assert (
        V._h3_video_rdna_int8_reason(H3, _target(), "int8", probe = True)
        == R.RDNA_H3_VIDEO_W8A8_REASON
    )
    # Windows: no torchao reader
    assert _auto(monkeypatch, torchao_ok = False) == "int8"
    _preflight(_target())


def test_the_gfx1201_kill_switch_restores_the_old_answers(monkeypatch):
    calls: list = []
    _fake_rocm(monkeypatch, arch = "gfx1201", calls = calls)
    monkeypatch.setenv(GFX1201_ENV, "0")
    assert R.rdna_h3_video_w8a8_reason(H3, _target(), "int8") is None
    assert V._h3_video_rdna_auto_reason(H3, _target(), torch.bfloat16) is None
    assert _auto(monkeypatch, torchao_ok = False) is None
    assert _auto(monkeypatch, torchao_ok = True) == "int8"  # Linux: the torchao build, as before
    with pytest.raises(RuntimeError, match = "NVIDIA tensor-core paths"):
        _preflight(_target())
    assert calls == []
    # gfx1151 does not read the switch
    _fake_rocm(monkeypatch, arch = "gfx1151")
    assert R.rdna_h3_video_w8a8_reason(H3, _target(), "int8") == R.RDNA_H3_VIDEO_W8A8_REASON


def test_gfx1201_still_needs_the_parity_probe_and_bf16(monkeypatch):
    _fake_rocm(monkeypatch, arch = "gfx1201", probe = False)
    assert R.rdna_h3_video_w8a8_reason(H3, _target(), "int8") is None
    _fake_rocm(monkeypatch, arch = "gfx1201")
    assert R.rdna_h3_video_w8a8_reason(H3, _target(dtype = torch.float16), "int8") is None
