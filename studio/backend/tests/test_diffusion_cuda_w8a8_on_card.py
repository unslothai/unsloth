# SPDX-License-Identifier: AGPL-3.0-only
"""CPU regression tests for NVIDIA BF16 CUDA on-card W8A8 quantization and _keep_in_fp32_modules per-shard streaming."""

from __future__ import annotations

import inspect
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
pytest.importorskip("safetensors")
pytest.importorskip("accelerate")

from core.inference import diffusion as D
from core.inference import diffusion_native_cache as NC
from core.inference import diffusion_native_quant as nq
from core.inference import diffusion_prequant_cache as C
from core.inference import diffusion_transformer_quant as tq
from core.inference.diffusion_families import detect_family

ON_CARD_ENV = "UNSLOTH_CUDA_W8A8_HOST_QUANT_ON_CARD"
KEEP_FP32_STREAM_ENV = "UNSLOTH_DIFFUSION_NATIVE_STREAM_KEEP_FP32"


@pytest.fixture(autouse = True)
def _clean_env(tmp_path, monkeypatch):
    monkeypatch.setenv(C.ENV_DIR, str(tmp_path / "cache"))
    monkeypatch.setenv(C.ENV_ASYNC, "0")
    monkeypatch.delenv(C.ENV_MODE, raising = False)
    monkeypatch.delenv(NC.STREAM_BUILD_ENV, raising = False)
    monkeypatch.delenv(nq.NATIVE_QUANT_ON_DEVICE_ENV, raising = False)
    monkeypatch.delenv(ON_CARD_ENV, raising = False)
    monkeypatch.delenv(KEEP_FP32_STREAM_ENV, raising = False)
    monkeypatch.setattr(C, "_hub_source_stale", lambda shards, logger = None: False)


@pytest.fixture
def nvidia_bf16(monkeypatch):
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)


def _target(
    dtype = torch.bfloat16,
    device = "cuda",
    torch_device = "cuda:1",
):
    return types.SimpleNamespace(device = device, dtype = dtype, torch_device = torch_device)


def test_cuda_w8a8_host_quant_device_gates_and_kill_switches(nvidia_bf16, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    fn = getattr(tq, "cuda_w8a8_host_quant_device", None)
    assert callable(fn), "cuda_w8a8_host_quant_device missing"

    # Off by default: the card's rounding moves pixels, so only an explicit opt-in builds there.
    assert fn(_target(), "int8", True) is None
    monkeypatch.setenv(ON_CARD_ENV, "1")
    assert fn(_target(), "int8", True) == torch.device("cuda:1")
    # Weight-only, non-int8, fp16 Turing, ROCm, MPS, CPU, and unavailable CUDA all stay None.
    assert fn(_target(), "int8", False) is None
    assert fn(_target(), "fp8", True) is None
    assert fn(_target(), None, True) is None
    assert fn(_target(dtype = torch.float16), "int8", True) is None
    assert fn(_target(device = "mps"), "int8", True) is None
    assert fn(_target(device = "cpu"), "int8", True) is None

    monkeypatch.setattr(tq, "torch_is_rocm", lambda: True)
    assert fn(_target(), "int8", True) is None
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)

    monkeypatch.setenv(ON_CARD_ENV, "0")
    assert fn(_target(), "int8", True) is None
    monkeypatch.setenv(ON_CARD_ENV, "1")
    monkeypatch.setenv(nq.NATIVE_QUANT_ON_DEVICE_ENV, "0")
    assert fn(_target(), "int8", True) is None
    monkeypatch.delenv(nq.NATIVE_QUANT_ON_DEVICE_ENV)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert fn(_target(), "int8", True) is None


def test_streamed_build_routes_nvidia_bf16_linears_through_card_and_streams_krea2_fp32_norms(
    tmp_path, nvidia_bf16, monkeypatch
):
    """Krea2Transformer2DModel keeps fp32 norms (_keep_in_fp32_modules) and must stream per tensor on the card."""
    krea_root = tmp_path / "Krea-2-Turbo"
    torch.manual_seed(0)
    # 4 heads * 128 = 512 wide so block linears pass DEFAULT_MIN_LINEAR_FEATURES=512 and g256 ConvRot divides 512.
    dense_init = diffusers.Krea2Transformer2DModel(
        in_channels = 16,
        num_layers = 1,
        attention_head_dim = 128,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        intermediate_size = 512,
        timestep_embed_dim = 16,
        text_hidden_dim = 64,
        num_text_layers = 3,
        text_num_attention_heads = 2,
        text_num_key_value_heads = 1,
        text_intermediate_size = 64,
        num_layerwise_text_blocks = 1,
        num_refiner_text_blocks = 1,
        axes_dims_rope = (64, 32, 32),
        rope_theta = 1000.0,
    ).to(torch.bfloat16)
    # Save as diffusers stores Krea-2: _keep_in_fp32_modules in fp32, other weights in bf16.
    keep_names = set(getattr(diffusers.Krea2Transformer2DModel, "_keep_in_fp32_modules", ()) or ())
    assert keep_names
    for name, param in dense_init.named_parameters():
        if any(k in name.split(".") for k in keep_names):
            param.data = param.data.float()
    dense_init.save_pretrained(str(krea_root / "transformer"), safe_serialization = True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv(ON_CARD_ENV, "1")

    fam = detect_family("krea/Krea-2-Turbo", override = "krea-2")
    target = _target()

    mover_devices: list[str] = []
    real_mover = nq._HostLinearMover

    class _CpuStandInMover(real_mover):
        def __init__(self, dev):
            mover_devices.append(str(torch.device(dev)))
            super().__init__("cpu")

    monkeypatch.setattr(nq, "_HostLinearMover", _CpuStandInMover)

    streamed = D.DiffusionBackend._native_quant_build_streamed(
        fam,
        diffusers.Krea2Transformer2DModel,
        "int8",
        target,
        torch.bfloat16,
        source_base = str(krea_root),
    )
    assert streamed is not None, "Krea-2 per-shard native stream build skipped instead of streaming"
    assert mover_devices == ["cuda:1"], f"Expected on-card mover on cuda:1, got {mover_devices}"

    # Bit-exact parity with in-place load + native quantize.
    ref = diffusers.Krea2Transformer2DModel.from_pretrained(
        str(krea_root), subfolder = "transformer", torch_dtype = torch.bfloat16
    )
    assert (
        tq._quantize_native(
            types.SimpleNamespace(transformer = ref),
            "int8",
            family = "krea-2",
            min_features = tq.DEFAULT_MIN_LINEAR_FEATURES,
            act_int8 = True,
            logger = None,
        )
        == "int8"
    )
    sa, sb = ref.state_dict(), streamed.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert sa[k].dtype == sb[k].dtype and torch.equal(sa[k], sb[k]), k
    # Norms declared in _keep_in_fp32_modules remained float32.
    assert any(
        p.dtype == torch.float32 and any(m in n.split(".") for m in keep_names)
        for n, p in streamed.named_parameters()
    )

    # Default (no on-card opt-in): still streams per shard with the fp32 norms kept, built on the host.
    monkeypatch.delenv(ON_CARD_ENV)
    mover_devices.clear()
    host_streamed = D.DiffusionBackend._native_quant_build_streamed(
        fam,
        diffusers.Krea2Transformer2DModel,
        "int8",
        target,
        torch.bfloat16,
        source_base = str(krea_root),
    )
    assert host_streamed is not None, "default build stopped streaming Krea-2 per shard"
    assert "cuda:1" not in mover_devices
    sh = host_streamed.state_dict()
    for k in sa:
        assert torch.equal(sa[k], sh[k]), k

    # Kill switch for keep_fp32 streaming restores previous skip on _keep_in_fp32_modules classes.
    monkeypatch.setenv(KEEP_FP32_STREAM_ENV, "0")
    assert (
        D.DiffusionBackend._native_quant_build_streamed(
            fam,
            diffusers.Krea2Transformer2DModel,
            "int8",
            target,
            torch.bfloat16,
            source_base = str(krea_root),
        )
        is None
    )


def test_inplace_offloaded_pipeline_routes_through_cuda_w8a8_host_quant_device():
    src = inspect.getsource(D.DiffusionBackend.load_pipeline)
    assert "cuda_w8a8_host_quant_device(" in src
