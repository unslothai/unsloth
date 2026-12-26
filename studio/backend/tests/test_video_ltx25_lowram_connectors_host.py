# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 on fp16-only CUDA cards: bf16 text connectors stay in host RAM and widen per layer on the low-RAM route
and under short host-pin budgets (Auto, Balanced, Low VRAM)."""

from __future__ import annotations

import threading
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers.hooks")

import core.inference.diffusion_memory as dm
import core.inference.diffusion_small_host as sh
import core.inference.diffusion_te_prequant as tp
import core.inference.diffusion_transformer_quant as tq
import core.inference.video as v
import core.inference.video_ltx25 as ltx25
import core.inference.video_ltx25_lowram as lr
from core.inference.diffusion_device import DiffusionDeviceTarget
from diffusers.pipelines.ltx2.connectors import LTX2TextConnectors

GIB = 1024


def _real_connectors(dtype: torch.dtype) -> LTX2TextConnectors:
    torch.manual_seed(0)
    mod = LTX2TextConnectors(
        caption_channels = 16,
        text_proj_in_factor = 3,
        video_connector_num_attention_heads = 2,
        video_connector_attention_head_dim = 8,
        video_connector_num_layers = 1,
        video_connector_num_learnable_registers = 8,
        audio_connector_num_attention_heads = 2,
        audio_connector_attention_head_dim = 8,
        audio_connector_num_layers = 1,
        audio_connector_num_learnable_registers = 8,
        connector_rope_base_seq_len = 64,
        rope_theta = 10000.0,
        rope_double_precision = False,
        causal_temporal_positioning = False,
        per_modality_projections = True,
        video_hidden_dim = 16,
        audio_hidden_dim = 16,
        proj_bias = True,
    ).eval()
    return mod.to(torch.bfloat16) if dtype == torch.bfloat16 else mod.to(torch.bfloat16).to(dtype)


# 1:256 exact scale (1 MiB in test == 256 MiB on a real LTX-2.5 card) so real PyTorch tensors allocate < 120 MiB on CPU!
SCALE = 256


def _scaled_linear(
    real_mib: float,
    dtype: torch.dtype,
    bias: bool = True,
) -> torch.nn.Linear:
    # bytes = out * in * elem_bytes => choose in_features = 256, out_features = bytes / (256 * 2) at bf16
    bf16_bytes = max(512, int(round(real_mib * 1024 * 1024 / SCALE)))
    out_features = max(1, bf16_bytes // (256 * 2))
    lin = torch.nn.Linear(256, out_features, bias = bias)
    return lin.to(torch.bfloat16) if dtype == torch.bfloat16 else lin.to(torch.bfloat16).to(dtype)


class ScaledLTX2TextConnectors(torch.nn.Module):
    def __init__(self, dtype: torch.dtype):
        super().__init__()
        self.config = types.SimpleNamespace(per_modality_projections = False)
        self.video_text_proj_in = _scaled_linear(1470.0, dtype)
        self.audio_text_proj_in = _scaled_linear(735.0, dtype)
        self.blocks = torch.nn.ModuleList(
            [_scaled_linear(128.18, dtype, bias = False) for _ in range(30)]
        )
        self.norm = torch.nn.LayerNorm(256).to(torch.bfloat16 if dtype == torch.bfloat16 else dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        v_out = self.video_text_proj_in(h).sum()
        a_out = self.audio_text_proj_in(h).sum()
        b_out = sum(block(h).sum() for block in self.blocks[:2])
        return v_out + a_out + b_out


ScaledLTX2TextConnectors.__name__ = "LTX2TextConnectors"


class ScaledAutoencoder(torch.nn.Module):
    def __init__(self, dtype: torch.dtype):
        super().__init__()
        self.encoder = _scaled_linear(608.3, dtype, bias = False)
        self.decoder = _scaled_linear(776.6, dtype, bias = False)
        self.use_tiling = True
        self.spatial_compression_ratio = 32
        self.temporal_compression_ratio = 8

    def enable_tiling(self):
        self.use_tiling = True


ScaledAutoencoder.__name__ = "AutoencoderKLLTX2Video"


class ScaledTransformer(torch.nn.Module):
    def __init__(self, dtype: torch.dtype):
        super().__init__()
        self.config = types.SimpleNamespace(in_channels = 128)
        self.transformer_blocks = torch.nn.ModuleList(
            [_scaled_linear(500.0, dtype, bias = False) for _ in range(48)]
        )


class ScaledPipe:
    def __init__(
        self,
        dtype: torch.dtype,
        transformer = None,
    ):
        self.transformer = transformer if transformer is not None else ScaledTransformer(dtype)
        self.connectors = ScaledLTX2TextConnectors(dtype)
        self.vae = ScaledAutoencoder(dtype)
        self.audio_vae = _scaled_linear(101.6, dtype, bias = False)
        self.vocoder = _scaled_linear(246.2, dtype, bias = False)
        self.scheduler = types.SimpleNamespace(config = {})
        self.video_processor = object()
        self.text_encoder = None
        self.tokenizer = None
        self.components = {
            "transformer": self.transformer,
            "connectors": self.connectors,
            "vae": self.vae,
            "audio_vae": self.audio_vae,
            "vocoder": self.vocoder,
            "scheduler": self.scheduler,
            "text_encoder": None,
            "tokenizer": None,
        }

    def register_modules(self, **kw):
        for k, val in kw.items():
            setattr(self, k, val)
            self.components[k] = val


@pytest.fixture
def t4_load_env(monkeypatch):
    """Wire VideoBackend.load_pipeline to run real memory planning, real group-offload hooks, and real tensor casts on CPU."""
    for env in (
        "UNSLOTH_DIFFUSION_SMALL_HOST",
        "UNSLOTH_DIFFUSION_HOST_RAM_CHECK",
        "UNSLOTH_LTX2_CONNECTORS_BF16",
        "UNSLOTH_LTX25_LOWRAM_CONNECTORS_HOST",
        dm.GROUP_OFFLOAD_PIN_ENV,
        dm.STREAM_RUN_ONCE_COMPANIONS_ENV,
        dm.GROUP_RUN_ONCE_COMPANIONS_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    # a video load sets this flag for the process
    monkeypatch.setattr(dm, "_WSL2_VIDEO_LOAD", threading.Event())
    monkeypatch.setenv("UNSLOTH_DIFFUSION_NO_MIRROR", "1")
    monkeypatch.setenv("UNSLOTH_DIFFUSION_SDPA_PIN", "0")

    target = DiffusionDeviceTarget(
        device = "cuda",
        dtype = torch.float16,
        backend = "cuda",
        vendor = "nvidia",
        supports_model_cpu_offload = True,
        supports_default_torch_compile = True,
        supports_pinned_transfer = True,
        ordinal = 0,
    )
    monkeypatch.setattr(v.VideoBackend, "_device_target", lambda self, ordinal = None: target)
    monkeypatch.setattr(v, "resolve_diffusion_device_target", lambda *a, **k: target)
    monkeypatch.setattr(tq, "_capability", lambda ordinal = None: (7, 5))
    monkeypatch.setattr(
        v,
        "_video_native_hosted_scheme",
        lambda fam, scheme, tgt: "int8"
        if scheme == "int8" and tgt.dtype is torch.bfloat16 and tgt.device == "cuda"
        else None,
    )
    monkeypatch.setattr(tp, "te_prequant_sources_confirmed", lambda *a, **k: True)
    monkeypatch.setattr(v, "clear_gpu_cache", lambda *a, **k: None)
    monkeypatch.setattr(v, "release_pinned_host_memory", lambda *a, **k: None)
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda *a, **k: True)
    monkeypatch.setattr(dm, "_pinned_memory_capped", lambda *a, **k: False)
    monkeypatch.setattr(dm, "_background_pin_enabled", lambda *a, **k: False)

    # Scale family table and base overheads by 1:256 so every branch in VideoBackend.load_pipeline runs at exact T4 ratios.
    monkeypatch.setattr(
        "core.inference.diffusion_component_sizes.video_components_gb",
        lambda *a, **k: (42.0 / SCALE, 23.9 / SCALE, 9.2 / SCALE),
    )
    monkeypatch.setattr(ltx25, "LTX25_WORKER_RESIDENT_GB", 1.0 / SCALE)
    monkeypatch.setattr(v, "DEFAULT_BASE_OVERHEAD_MIB", max(1, 2048 // SCALE))
    monkeypatch.setattr(dm, "DEFAULT_BASE_OVERHEAD_MIB", max(1, 2048 // SCALE))
    monkeypatch.setattr(v, "_VIDEO_DENOISE_ACTIVATION_MIB", max(1, 4096 // SCALE))
    monkeypatch.setattr(v, "estimate_video_runtime_mib", lambda **k: max(1, 7839 // SCALE))
    monkeypatch.setattr(
        dm, "_safe_device_budget_mib", lambda mem: max(1, mem.free_mib - (2048 // SCALE))
    )

    class _FakeEncoder:
        def __init__(self, **kw):
            self.config = kw
            self.info = {
                "te_source": "hosted",
                "weights_mib": 12424 // SCALE,
                "resident": kw.get("resident", False),
            }

        def wait_ready(self, cancel = None):
            return self.info

        def close(self):
            pass

    monkeypatch.setattr(ltx25, "start_text_encoder", lambda **kw: _FakeEncoder(**kw))
    monkeypatch.setattr(ltx25, "prepare_scheduler", lambda pipe, *, dev: "euler_ancestral")
    monkeypatch.setattr(
        ltx25,
        "load_latent_upsampler",
        lambda *a, **k: _scaled_linear(950.0, torch.bfloat16, bias = False),
    )
    monkeypatch.setattr(v, "_read_native_quant_from_cache", lambda *a, **k: {})
    monkeypatch.setattr(
        v,
        "_read_native_quant_from_hosted",
        lambda *a, **k: {"transformer": ScaledTransformer(torch.bfloat16)},
    )
    monkeypatch.setattr(v, "_read_cast_cache", lambda *a, **k: [])
    monkeypatch.setattr(v, "pipeline_safetensors_kwargs", lambda *a, **k: {})
    monkeypatch.setattr(v, "stored_denoiser_precision", lambda *a, **k: None)
    monkeypatch.setattr(v, "apply_attention_backend", lambda *a, **k: "sdpa")
    monkeypatch.setattr(v, "apply_speed_optims", lambda *a, **k: {})

    import diffusers

    def _from_pretrained(_repo, **kw):
        dtype = kw.get("torch_dtype", torch.bfloat16)
        if isinstance(dtype, dict):
            dtype = dtype.get("default", torch.bfloat16)
        return ScaledPipe(dtype, transformer = kw.get("transformer"))

    monkeypatch.setattr(diffusers.LTX2Pipeline, "from_pretrained", staticmethod(_from_pretrained))

    # Execute real _apply_streaming_offload / _apply_group_offload on CPU tensors while pretending onload is discrete CUDA.
    real_streaming = dm._apply_streaming_offload
    real_group = dm._apply_group_offload
    moved_connectors: list = []

    def _cpu_streaming(pipe, device, logger, **kw):
        orig_to = pipe.connectors.to

        def _spy_to(*a, **k):
            moved_connectors.append(a)
            return orig_to("cpu")

        pipe.connectors.to = _spy_to
        try:
            return real_streaming(pipe, "cpu", logger, **kw)
        finally:
            pipe.connectors.to = orig_to

    def _cpu_group(pipe, device, logger, **kw):
        orig_to = pipe.connectors.to

        def _spy_to(*a, **k):
            moved_connectors.append(a)
            return orig_to("cpu")

        pipe.connectors.to = _spy_to
        try:
            return real_group(pipe, "cpu", logger, **kw)
        finally:
            pipe.connectors.to = orig_to

    # On CPU host torch.device("cpu").type != "cuda", so allow use_stream on CPU inside these two placement functions
    # by routing apply_group_offloading(use_stream=True) to use_stream=False (no CUDA stream on CPU) while preserving
    # the exact companion selection and _stream_companion_unpinned branch.
    from diffusers import hooks as dhooks

    real_ago = dhooks.apply_group_offloading

    def _cpu_ago(module, **kw):
        kw = dict(kw, onload_device = torch.device("cpu"), offload_device = torch.device("cpu"))
        if kw.get("use_stream"):
            kw["use_stream"] = False
            kw["non_blocking"] = False
            kw["record_stream"] = False
        return real_ago(module, **kw)

    monkeypatch.setattr(dhooks, "apply_group_offloading", _cpu_ago)
    monkeypatch.setattr(dm, "_apply_streaming_offload", _cpu_streaming)
    monkeypatch.setattr(dm, "_apply_group_offload", _cpu_group)

    def _configure(
        *,
        free_mib: int,
        total_mib: int,
        host_gib: float,
        pin_budget_mib: int = 1,
    ):
        moved_connectors.clear()
        mem = dm.DeviceMemory(
            "cuda", "cuda", "discrete_vram", max(1, free_mib // SCALE), max(1, total_mib // SCALE)
        )
        monkeypatch.setattr(v, "settled_snapshot_device_memory", lambda *a, **k: mem)
        # Keep decide_lowram reading unscaled family sizes for host_ram_mib, while _pin_budget_mib is scaled.
        monkeypatch.setattr(
            sh, "host_ram_mib", lambda: (int(host_gib * GIB), int(host_gib * GIB * 0.9))
        )
        monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: int(host_gib * GIB))
        monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: int(host_gib * GIB * 0.9))
        monkeypatch.setattr(dm, "_pin_budget_mib", lambda: pin_budget_mib)
        return moved_connectors

    return _configure


def _assert_connectors_widen_from_host(pipe) -> None:
    groups = dm._offload_groups(pipe.connectors)
    assert groups, "expected group offloading hooks on pipe.connectors"
    linear_hooks = [
        m._diffusers_hook.get_hook(lr._CAST_HOOK)
        for m in pipe.connectors.modules()
        if isinstance(m, torch.nn.Linear)
    ]
    assert linear_hooks and all(h is not None and h.card is not None for h in linear_hooks)


def test_colab_t4_lowram_route_keeps_connectors_off_card_and_widens_from_host(t4_load_env):
    """Colab T4 High-RAM (15 GiB VRAM, 51 GiB host RAM): lowram_target engages; pipe.connectors must NOT be dumped
    resident onto the card when host pin budget is short, and must run widen_from_host_ bit-identically."""
    moved = t4_load_env(free_mib = 14900, total_mib = 15360, host_gib = 51.0, pin_budget_mib = 1)
    backend = v.VideoBackend()
    status = backend.load_pipeline(
        "Lightricks/LTX-2.5-Diffusers", _video_native_hosted_planned = "int8"
    )
    assert status["loaded"] is True
    assert "ltx25_lowram_eager" in backend._state.speed_optims
    assert (
        moved == []
    ), "connectors were dumped resident onto the T4 instead of streaming from host RAM"
    _assert_connectors_widen_from_host(backend._state.pipe)

    # Decode floor holds only resident VAEs (~1125 / 256 = 4 MiB), never the 6,050 MiB connectors.
    assert backend._state.vram_decode_floor_mib <= (1400 // SCALE)

    # Bit-identical float32 output against a pure float32 copy of the same weights, while keeping bf16 CPU storage.
    x = torch.randn(2, 256, dtype = torch.float32)
    ref = ScaledLTX2TextConnectors(torch.float32)
    ref.load_state_dict(
        {k: t.float() for k, t in backend._state.pipe.connectors.state_dict().items()}
    )
    ptrs = {k: p.data_ptr() for k, p in backend._state.pipe.connectors.named_parameters()}
    with torch.no_grad():
        got = backend._state.pipe.connectors(x)
        want = ref(x)
    assert got.dtype == torch.float32 and torch.equal(got, want)
    assert {k: p.data_ptr() for k, p in backend._state.pipe.connectors.named_parameters()} == ptrs


def test_titan_rtx_float32_route_short_pin_budget_keeps_connectors_off_card(t4_load_env):
    """Titan RTX 24 GiB (18.5 GiB free, 128 GiB host RAM -> #25383 float32 route) with short pin budget:
    budget (16,896 MiB) >= resident_mib (15,566 MiB) leaves STREAM_COMPANIONS_UNPINNED_KEY unset, which previously
    dumped bf16 connectors resident onto the card and skipped widen_from_host_."""
    moved = t4_load_env(free_mib = 18944, total_mib = 24576, host_gib = 128.0, pin_budget_mib = 1)
    backend = v.VideoBackend()
    status = backend.load_pipeline(
        "Lightricks/LTX-2.5-Diffusers", _video_native_hosted_planned = "int8"
    )
    assert status["loaded"] is True
    assert moved == []
    _assert_connectors_widen_from_host(backend._state.pipe)


@pytest.mark.parametrize("memory_mode", ["balanced", "low_vram"])
@pytest.mark.parametrize("host_gib", [51.0, 128.0], ids = ["lowram_route", "fp32_route"])
def test_balanced_and_low_vram_stream_connectors_from_host_without_crashing(
    t4_load_env, monkeypatch, memory_mode, host_gib
):
    """Balanced / Low VRAM take _apply_group_offload directly: bf16-cast connectors must still stream unpinned from
    host RAM rather than moving onto the card and crashing the post-placement floor check."""
    # Enable use_stream path inside _apply_group_offload even though CPU test substitutes device="cpu".
    monkeypatch.setattr(
        dm,
        "group_run_once_companions",
        lambda pipe, *, stream_transformer = True, use_stream = True: dm.run_once_companions(pipe)
        if stream_transformer
        else {},
    )
    moved = t4_load_env(free_mib = 10800, total_mib = 11264, host_gib = host_gib, pin_budget_mib = 1)
    backend = v.VideoBackend()
    status = backend.load_pipeline(
        "Lightricks/LTX-2.5-Diffusers",
        memory_mode = memory_mode,
        _video_native_hosted_planned = "int8",
    )
    assert status["loaded"] is True
    assert moved == []
    _assert_connectors_widen_from_host(backend._state.pipe)


def test_rtx2070_8g_lowram_route_engages_widen_from_host(t4_load_env):
    """8 GiB RTX 2070 (7,800 MiB free): refine_memory_plan_for_components already set STREAM_COMPANIONS_UNPINNED_KEY=1,
    but load_pipeline skipped widen_from_host_(pipe) because connectors_mib was 0 on the low-RAM route."""
    moved = t4_load_env(free_mib = 7800, total_mib = 8192, host_gib = 51.0, pin_budget_mib = 1)
    backend = v.VideoBackend()
    status = backend.load_pipeline(
        "Lightricks/LTX-2.5-Diffusers", _video_native_hosted_planned = "int8"
    )
    assert status["loaded"] is True
    assert moved == []
    _assert_connectors_widen_from_host(backend._state.pipe)


def test_kill_switch_restores_prior_behavior(t4_load_env, monkeypatch):
    """UNSLOTH_LTX25_LOWRAM_CONNECTORS_HOST=0 restores prior low-RAM behavior (no widen_from_host_ on
    lowram_target)."""
    monkeypatch.setenv("UNSLOTH_LTX25_LOWRAM_CONNECTORS_HOST", "0")
    moved = t4_load_env(free_mib = 14900, total_mib = 15360, host_gib = 51.0, pin_budget_mib = 1)
    # Re-set after t4_load_env cleared it.
    monkeypatch.setenv("UNSLOTH_LTX25_LOWRAM_CONNECTORS_HOST", "0")
    backend = v.VideoBackend()
    status = backend.load_pipeline(
        "Lightricks/LTX-2.5-Diffusers", _video_native_hosted_planned = "int8"
    )
    assert status["loaded"] is True
    assert moved, "kill switch=0 should restore prior resident placement when pin budget is short"
    assert not lr.connectors_widen_from_host(backend._state.pipe.connectors)


def test_real_ltx2_connectors_upcast_compute_and_widen_from_host_are_bit_identical():
    """End-to-end on real Diffusers LTX2TextConnectors: upcast_compute_ + _stream_companion_unpinned + widen_from_host_
    produces bit-identical embeddings to float32."""
    bf16_conn = _real_connectors(torch.bfloat16)
    fp32_ref = _real_connectors(torch.float32)
    fp32_ref.load_state_dict({k: t.float() for k, t in bf16_conn.state_dict().items()})
    pipe = types.SimpleNamespace(connectors = bf16_conn, components = {"connectors": bf16_conn})

    lr.upcast_compute_(pipe, torch.float32)
    assert lr.connectors_widen_from_host(bf16_conn)

    assert dm._stream_companion_unpinned(bf16_conn, "cpu")
    linears = [m for m in bf16_conn.modules() if isinstance(m, torch.nn.Linear)]
    assert lr.widen_from_host_(pipe) == len(linears)

    hidden = torch.randn(2, 8, 16, 3, dtype = torch.float32)
    mask = torch.ones(2, 8, dtype = torch.int64)
    mask[1, :3] = 0
    with torch.no_grad():
        want = fp32_ref(hidden, mask)
        for _ in range(2):
            got = bf16_conn(hidden, mask)
            assert got[0].dtype == got[1].dtype == torch.float32
            assert all(map(torch.equal, got, want))


def test_native_bfloat16_card_is_untouched():
    """Native bf16 cards (RTX 30/40/50, L4, A100) have no StorageCastHook on connectors and are untouched."""
    bf16_conn = _real_connectors(torch.bfloat16)
    assert not dm._companion_widens_from_host(bf16_conn)
    assert not lr.connectors_widen_from_host(bf16_conn)


def _lowram_pipe(*, lora: bool = False):
    from core.inference import video_lora

    pipe = ScaledPipe(torch.bfloat16)
    if lora:
        setattr(pipe.connectors, video_lora.LORAS_BAKED_ATTR, True)
    lr.upcast_compute_(pipe, torch.float32)
    return pipe


@pytest.mark.parametrize("policy", [dm.OFFLOAD_MODEL, dm.OFFLOAD_GROUP])
def test_connectors_not_streamed_are_priced_as_stored(monkeypatch, policy):
    """Whole-module or resident connectors sit on the card at bf16: a float32 price refused loads that fit."""
    plan = types.SimpleNamespace(
        offload_policy = policy,
        stream_transformer = False,
        stream_text_encoders = False,
        device_memory = types.SimpleNamespace(backend = "cuda"),
    )
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda *a, **k: True)
    monkeypatch.setattr(v, "_VIDEO_DENOISER_ATTRS", ("transformer",))
    floors = []
    for switch in ("0", "1"):
        monkeypatch.setenv(lr.LOWRAM_CONNECTORS_HOST_ENV, switch)
        pipe = _lowram_pipe()
        del pipe.components["transformer"]  # larger than the connectors: it would hide their price
        floors.append(v._video_offload_vram_floor_mib(pipe, plan))
    assert floors[0] is not None and floors[0] == floors[1]


def test_lora_baked_connectors_keep_the_card(monkeypatch):
    """Merged weights are anonymous memory: left in RAM they would hold 6 GB a short host needs."""
    monkeypatch.delenv(lr.LOWRAM_CONNECTORS_HOST_ENV, raising = False)
    assert dm._companion_widens_from_host(_lowram_pipe().connectors)
    assert not dm._companion_widens_from_host(_lowram_pipe(lora = True).connectors)


def test_page_locked_layers_stay_as_placed_on_the_lowram_route():
    pipe = _lowram_pipe()
    assert dm._stream_companion_unpinned(pipe.connectors, "cpu")
    groups = dm._offload_groups(pipe.connectors)
    before = [(g.onload_, g.offload_) for g in groups]
    for group in groups:
        group.stream = object()
    assert lr.widen_from_host_(pipe, unpinned_only = True) == 0
    assert [(g.onload_, g.offload_) for g in groups] == before
    assert not lr.widened_layers(pipe.connectors)


def test_stop_ends_the_connectors_between_two_layers():
    pipe = _lowram_pipe()
    pipe.vae.decoder = None
    assert dm._stream_companion_unpinned(pipe.connectors, "cpu")
    assert lr.widen_from_host_(pipe)
    stored = {k: (p.dtype, p.data_ptr()) for k, p in pipe.connectors.named_parameters()}
    ran = []
    layers = [pipe.connectors.video_text_proj_in, pipe.connectors.audio_text_proj_in]
    handles = [layer.register_forward_hook(lambda m, *_: ran.append(m)) for layer in layers]

    def check() -> None:
        if ran:
            raise v._VideoGenerationCancelled()

    fam = types.SimpleNamespace(modular_workflow = None)
    x = torch.randn(1, 256)
    with torch.no_grad():
        with pytest.raises(v._VideoGenerationCancelled), v._video_stop(pipe, fam, check):
            pipe.connectors(x)
        assert ran == layers[:1]
        assert {k: (p.dtype, p.data_ptr()) for k, p in pipe.connectors.named_parameters()} == stored
        for handle in handles:
            handle.remove()
        first = pipe.connectors(x)
        assert torch.equal(first, pipe.connectors(x))
