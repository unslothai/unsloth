# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Krea-2's hosted int8 file is unrotated: the load rotates it, and its prompt layers take unquantised inputs."""

from __future__ import annotations

import logging

import pytest

torch = pytest.importorskip("torch")

try:
    from ._torchao_installed import needs_torchao
except ImportError:
    from _torchao_installed import needs_torchao

import core.inference.diffusion_prequant as pq
import core.inference.diffusion_transformer_quant as tq
from core.inference.diffusion_convrot import CONVROT_ATTR, is_rotated_linear
from core.inference.diffusion_families import detect_family

try:
    import core.inference.diffusion_convrot_hosted as hosted
except ImportError:  # main has no such module: the tests below fail on what the load returns
    hosted = None

pytestmark = needs_torchao
BASE = "krea/Krea-2-Turbo"
CONFIG = dict(
    in_channels = 16,
    num_layers = 2,
    attention_head_dim = 128,
    num_attention_heads = 4,
    num_key_value_heads = 4,
    intermediate_size = 1024,
    timestep_embed_dim = 64,
    text_hidden_dim = 512,
    num_text_layers = 3,
    text_num_attention_heads = 4,
    text_num_key_value_heads = 4,
    text_intermediate_size = 1024,
    num_layerwise_text_blocks = 1,
    num_refiner_text_blocks = 1,
)


def _model_class():
    cls = getattr(pytest.importorskip("diffusers"), "Krea2Transformer2DModel", None)
    if cls is None:
        pytest.skip("diffusers without Krea2Transformer2DModel")
    return cls


def _dense():
    torch.manual_seed(0)
    model = _model_class()(**CONFIG).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 2 and "scale_shift" not in name:
                p.normal_(0.0, p.shape[1] ** -0.5)
        # the measured shape of a Krea-2 activation: a few channels far above the rest
        for name, module in model.named_modules():
            if name.endswith((".norm1", ".norm2")) or name == "txt_in.norm":
                module.weight[:3] = 60.0
    return model


def _inputs():
    g = torch.Generator().manual_seed(1)
    ids = torch.zeros(20 + 36, 3)
    ids[20:, 1] = torch.arange(6).repeat_interleave(6)
    ids[20:, 2] = torch.arange(6).repeat(6)
    return dict(
        hidden_states = torch.randn(1, 36, 16, generator = g),
        encoder_hidden_states = torch.randn(1, 20, 3, 512, generator = g),
        timestep = torch.tensor([0.7]),
        position_ids = ids,
        return_dict = False,
    )


@pytest.fixture
def build(monkeypatch, tmp_path):
    """The hosted file as published (plain int8, bf16 scales), read through the call a model load makes."""
    from torchao.quantization import quantize_

    from core.inference.prequant_safetensors import save_prequant_safetensors

    dense = _dense()
    stored = _dense()
    for name, p in stored.named_parameters():
        if "norm" not in name:  # the published file: norms in float32, the rest in bf16
            p.data = p.data.to(torch.bfloat16)
    exclude = tq.exclude_tokens_for_scheme("int8", "krea-2")
    quantize_(
        stored,
        tq._make_quant_config("int8"),
        filter_fn = tq.make_filter_fn(512, exclude_name_tokens = exclude),
    )
    path = str(tmp_path / "Krea-2-Turbo-INT8.safetensors")
    save_prequant_safetensors(
        path,
        fmt = pq.PREQUANT_FORMAT,
        state_dict = stored.state_dict(),
        metadata = {
            "scheme": "int8",
            "base_model_id": BASE,
            "min_features": 512,
            "exclude_name_tokens": list(exclude),
            "family": "krea-2",
            "torch_dtype": "bfloat16",
        },
    )
    monkeypatch.setattr(pq, "_resolve_checkpoint_path", lambda *a, **k: path)
    monkeypatch.setattr(pq, "hosted_prequant_refusal", lambda *a, **k: None)
    monkeypatch.setattr(pq, "_load_transformer_config", lambda *a, **k: dict(dense.config))
    for name in (tq.INT8_CONVROT_ENV, "UNSLOTH_DIFFUSION_INT8_ROTATE_HOSTED"):
        monkeypatch.delenv(name, raising = False)
    if hosted is not None:
        monkeypatch.setattr(hosted, "_work_device", lambda model, device: torch.device("cpu"))

    def load(**kwargs):
        from core.inference.diffusion_denoiser_prequant import denoiser_prequant_pipe_kwargs
        out = denoiser_prequant_pipe_kwargs(
            detect_family(BASE),
            BASE,
            scheme = "int8",
            dtype = torch.bfloat16,
            device = "cpu",
            logger = logging.getLogger("test"),
            **kwargs,
        )
        return out["transformer"]

    load.dense = dense
    load.path = path
    return load


def _error(model, dense):
    x = _inputs()
    half = {k: v.to(torch.bfloat16) if k.endswith("hidden_states") else v for k, v in x.items()}
    with torch.no_grad():
        want, got = dense(**x)[0], model(**half)[0].float()
    return float((got - want).norm() / want.norm())


def test_a_load_of_the_hosted_file_is_far_closer_to_the_dense_model(build, monkeypatch):
    new = _error(build(), build.dense)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_ROTATE_HOSTED", "0")
    published = _error(build(), build.dense)
    print(f"error to the dense model: {new:.4f} rotated, {published:.4f} as published")
    assert new < 0.5 * published, (new, published)


def test_the_load_rotates_the_blocks_and_leaves_the_prompt_inputs_alone(build):
    model = build()
    rotated = {n for n, m in model.named_modules() if is_rotated_linear(m)}
    parts = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_gate", "attn.to_out.0")
    parts += ("ff.gate", "ff.up", "ff.down")
    assert rotated == {f"transformer_blocks.{i}.{p}" for i in range(2) for p in parts}
    prompt = [
        m.weight
        for n, m in model.named_modules()
        if n.startswith(("text_fusion.", "txt_in."))
        and type(getattr(m, "weight", None)).__name__ == "Int8Tensor"
    ]
    assert len(prompt) == 18 and all(w.act_quant_kwargs is None for w in prompt)
    assert getattr(model, CONVROT_ATTR)["linears"] == 16


def test_a_second_load_gives_the_same_weights_and_never_writes_to_the_file(build, monkeypatch):
    import core.inference.diffusion_memory as dm

    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 64000)
    mapped = []
    read = pq._load_prequant_checkpoint
    monkeypatch.setattr(
        pq,
        "_load_prequant_checkpoint",
        lambda *a, **k: mapped.append(bool(k.get("mmap"))) or read(*a, **k),
    )
    # Linux maps a host-placed file that is copied off before the first render
    monkeypatch.setattr("sys.platform", "linux")
    with open(build.path, "rb") as f:
        before = f.read()
    loads = [build(placement_device = "cpu", host_copy_follows = True) for _ in range(2)]
    assert mapped == [True, True]
    first, second = (
        {n: m.weight for n, m in model.named_modules() if is_rotated_linear(m)} for model in loads
    )
    assert len(first) == 16 and first.keys() == second.keys()
    for name, w in first.items():
        assert torch.equal(w.qdata, second[name].qdata)
        assert torch.equal(w.scale, second[name].scale)
    with open(build.path, "rb") as f:
        assert f.read() == before


def test_the_fused_int8_kernels_still_recognise_the_rotated_layers(build):
    from core.inference.diffusion_int8_gemm import _eligible
    kinds = [_eligible(m) for m in build().modules() if is_rotated_linear(m)]
    assert len(kinds) == 16 and all(
        k[:2] == ("v2", 256) and k[2].dtype == torch.float32 for k in kinds
    )


@pytest.mark.parametrize("name", ["UNSLOTH_DIFFUSION_INT8_ROTATE_HOSTED", tq.INT8_CONVROT_ENV])
def test_the_switches_keep_the_file_as_published(build, monkeypatch, name):
    monkeypatch.setenv(name, "0")
    model = build()
    assert not any(is_rotated_linear(m) for m in model.modules())
    assert not hasattr(model, CONVROT_ATTR)


def test_a_streamed_load_rotates_only_with_enough_free_ram(build, monkeypatch):
    import core.inference.diffusion_memory as dm

    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 4000)
    assert not any(is_rotated_linear(m) for m in build(placement_device = "cpu").modules())
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 64000)
    assert any(is_rotated_linear(m) for m in build(placement_device = "cpu").modules())


def test_running_out_of_memory_part_way_keeps_the_other_layers_as_published(build, monkeypatch):
    real, calls = hosted._rotate_weight_, []

    def rotate(weight, group, work):
        calls.append(weight)
        if len(calls) == 6:
            raise torch.OutOfMemoryError("card full")
        real(weight, group, work)

    monkeypatch.setattr(hosted, "_rotate_weight_", rotate)
    model = build()
    assert len(calls) == 6
    assert sum(is_rotated_linear(m) for m in model.modules()) == 5
    assert getattr(model, CONVROT_ATTR)["linears"] == 5
    partly = _error(model, build.dense)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_ROTATE_HOSTED", "0")
    assert partly < _error(build(), build.dense)  # a mix of both kinds is a valid model


def test_a_failed_weight_is_left_as_it_was(monkeypatch):
    import core.inference.diffusion_convrot as convrot

    class W:
        qdata = torch.randint(-127, 128, (40, 512), dtype = torch.int8)
        scale = torch.rand(40, 1)

    w, codes, scale, seen = W(), W.qdata.clone(), W.scale.clone(), []
    real = convrot.quantize_convrot_int8_weight

    def quantize(dense, group):
        seen.append(1)
        if len(seen) == 3:
            raise torch.OutOfMemoryError("card full")
        return real(dense, group)

    monkeypatch.setattr(convrot, "quantize_convrot_int8_weight", quantize)
    monkeypatch.setattr(hosted, "_SLICE_BYTES", 4 * 512 * 7)
    with pytest.raises(torch.OutOfMemoryError):
        hosted._rotate_weight_(w, 256, torch.device("cpu"))
    assert torch.equal(w.qdata, codes) and torch.equal(w.scale, scale)


def test_the_load_builds_the_rotation_kernels_early(monkeypatch):
    from types import SimpleNamespace

    import core.inference.diffusion as D
    from core.inference import diffusion_int8_gemm as gemm

    seen = []
    monkeypatch.setattr(
        gemm, "start_early_probe_prewarm", lambda index, rotated, **k: seen.append(rotated) or True
    )
    monkeypatch.delenv("UNSLOTH_DIFFUSION_INT8_ROTATE_HOSTED", raising = False)
    monkeypatch.delenv(tq.INT8_CONVROT_ENV, raising = False)
    cuda = SimpleNamespace(device = "cuda", ordinal = 0)
    for capability in ((12, 1), (8, 9), (7, 5), (10, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, c = capability: c)
        assert D._kick_early_probe_prewarm(detect_family(BASE), cuda)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 1))
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_ROTATE_HOSTED", "0")
    assert D._kick_early_probe_prewarm(detect_family(BASE), cuda)
    assert seen == [True, False, False, False, False]


def test_off_nvidia_the_file_is_untouched(build, monkeypatch):
    monkeypatch.setattr(hosted, "_work_device", lambda model, device: None)
    assert not any(is_rotated_linear(m) for m in build().modules())


@pytest.mark.parametrize(
    ("device", "rocm", "capability", "alone", "forced"),
    [
        ("cuda", False, (12, 1), True, True),  # RTX Spark
        ("cuda", False, (7, 5), False, False),
        ("cuda", False, (8, 6), False, True),
        ("cuda", False, (8, 9), False, True),
        ("cuda", False, (12, 0), False, True),
        ("cuda", False, (10, 0), False, False),
        ("cuda", True, (11, 5), False, False),
        ("mps", False, None, False, False),
        ("cpu", False, None, False, False),
    ],
)
@pytest.mark.parametrize("switch", [None, "1"])
def test_which_cards_rotate(monkeypatch, device, rocm, capability, alone, forced, switch):
    import core.inference.rocm_bf16 as rocm_bf16

    runs = forced if switch else alone
    if switch:
        monkeypatch.setenv(hosted.ROTATE_HOSTED_ENV, switch)
    else:
        monkeypatch.delenv(hosted.ROTATE_HOSTED_ENV, raising = False)

    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda t: rocm)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: capability is not None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: capability)
    assert (hosted._work_device(torch.nn.Identity(), device) is not None) is runs


def test_only_krea2_rotates_a_hosted_file_at_load():
    from core.inference.family_profile import profile_table
    assert set(profile_table("int8_rotate_hosted")) == {"krea-2"}
    assert profile_table("int8_hosted_weight_only") == {"krea-2": ("text_fusion.", "txt_in.")}


def test_rotating_stored_codes_matches_rotating_the_rows_they_stand_for():
    from core.inference.diffusion_convrot import quantize_convrot_int8_weight

    g = torch.Generator().manual_seed(0)
    codes = torch.randint(-127, 128, (40, 512), generator = g, dtype = torch.int8)
    scale = torch.rand(40, 1, generator = g).to(torch.bfloat16)

    class W:
        qdata, scale = codes.clone(), None

    w = W()
    w.scale = scale
    hosted._SLICE_BYTES, old = 4 * 512 * 7, hosted._SLICE_BYTES  # uneven slices
    try:
        hosted._rotate_weight_(w, 256, torch.device("cpu"))
    finally:
        hosted._SLICE_BYTES = old
    q, s = quantize_convrot_int8_weight(codes.float() * scale.float(), 256)
    assert torch.equal(w.qdata, q) and torch.equal(w.scale, s)
