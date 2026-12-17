# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Apple Silicon unified-memory text-encoder release for GGUF dense cache headroom. Runs on CPU."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
gguf = pytest.importorskip("gguf")
gguf_utils = pytest.importorskip("diffusers.quantizers.gguf.utils")

from core.inference import diffusion_gguf_dense_cache as dc  # noqa: E402
from core.inference import diffusion_te_release as te_release  # noqa: E402
from core.inference.diffusion_device import DiffusionDeviceTarget  # noqa: E402
from core.inference.diffusion_memory import (  # noqa: E402
    DeviceMemory,
    calibrated_image_activation,
    plan_diffusion_memory,
)
from core.inference.media_decode_phase import denoise_phase  # noqa: E402

T = gguf.GGMLQuantizationType
GIB_MIB = 1024
GIB_BYTES = 1024**3


def _q4k_raw(rows: int, cols: int, seed: int) -> "torch.Tensor":
    bs, sz = gguf.GGML_QUANT_SIZES[T.Q4_K]
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, (rows, cols // bs, sz), dtype = np.uint8)
    for off in (0, 2):
        scale = np.float16(rng.uniform(0.002, 0.02, raw.shape[:2])).view(np.uint16)
        raw[..., off] = scale & 0xFF
        raw[..., off + 1] = scale >> 8
    return torch.from_numpy(raw.reshape(rows, -1).copy())


def _gguf_layer(
    rows: int = 256,
    cols: int = 1024,
    seed: int = 0,
) -> "torch.nn.Module":
    layer = gguf_utils.GGUFLinear(
        cols, rows, bias = True, compute_dtype = torch.bfloat16, device = "meta"
    )
    layer.weight = gguf_utils.GGUFParameter(_q4k_raw(rows, cols, seed), quant_type = T.Q4_K)
    g = torch.Generator().manual_seed(seed)
    layer.bias = torch.nn.Parameter((torch.randn(rows, generator = g) * 0.1).to(torch.bfloat16))
    layer.device = None
    layer.requires_grad_(False)
    return layer


class _GgufTransformer(torch.nn.Module):
    def __init__(
        self,
        n_layers: int = 3,
        rows: int = 256,
        cols: int = 1024,
    ):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [_gguf_layer(rows = rows, cols = cols, seed = s) for s in range(n_layers)]
        )

    def forward(self, x):
        return [layer(x) for layer in self.layers]


class _Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(512, 1024)
        self.proj = torch.nn.Linear(1024, 1024)
        self.register_buffer("codes", torch.randint(-127, 127, (1024, 1024), dtype = torch.int8))

    def forward(self, ids):
        h = self.proj(self.embed(ids))
        return h + self.codes[: ids.shape[-1]].to(h.dtype).sum(-1, keepdim = True)


class _Pipe:
    def __init__(self, encoder: torch.nn.Module, transformer: torch.nn.Module):
        self.text_encoder = encoder
        self.transformer = transformer

    def progress_bar(self, total: int):
        return range(total)


def _live_module_bytes(module: torch.nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for tensor in list(module.parameters()) + list(module.buffers()):
        if tensor is None or id(tensor) in seen:
            continue
        seen.add(id(tensor))
        total += tensor.numel() * tensor.element_size()
    return total


def _save_source(encoder: torch.nn.Module, path) -> None:
    from safetensors.torch import save_file

    tensors = {}
    seen: set[int] = set()
    for name, tensor in list(encoder.named_parameters()) + list(encoder.named_buffers()):
        if id(tensor) in seen:
            continue
        seen.add(id(tensor))
        tensors[name] = tensor.detach().to("cpu").contiguous().clone()
    save_file(tensors, str(path))


def _mps_fitting_plan(
    *,
    ram_gib: int = 64,
    ws_gib: int = 48,
    gguf_mib: int = 5 * GIB_MIB,
    te_mib: int = 15 * GIB_MIB,
    vae_mib: int = 320,
    family: str = "flux.2-klein",
    memory_kind: str = "unified_memory",
):
    device = "mps" if memory_kind == "unified_memory" else "cuda"
    ws_mib = ws_gib * GIB_MIB
    mem = DeviceMemory(
        device,
        device,
        memory_kind,
        free_mib = min((ram_gib - 4) * GIB_MIB, ws_mib),
        total_mib = ws_mib,
        metal_working_set_mib = ws_mib if device == "mps" else None,
    )
    target = DiffusionDeviceTarget(
        device = device,
        dtype = torch.bfloat16,
        backend = device,
        vendor = "apple" if device == "mps" else "nvidia",
        supports_model_cpu_offload = device == "cuda",
        supports_default_torch_compile = device == "cuda",
        supports_pinned_transfer = device == "cuda",
    )
    cal = calibrated_image_activation(family, max_speed = False)
    headroom = cal.headroom(tiled = False) if cal else 3 * GIB_MIB
    return plan_diffusion_memory(
        target = target,
        device_memory = mem,
        model_dense_mib = gguf_mib + te_mib + vae_mib,
        runtime_headroom_mib = headroom,
        companion_dense_mib = te_mib + vae_mib,
        text_encoder_dense_mib = te_mib,
        calibrated_activation = cal,
    )


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for var in (
        te_release.RELEASE_ENV,
        te_release.SOURCE_REUSE_ENV,
        dc.ENV,
        dc.CAP_ENV,
        dc.FOOTPRINT_ENV,
        dc.TRIM_ENV,
    ):
        monkeypatch.delenv(var, raising = False)
    monkeypatch.setattr(te_release, "_snapshot_root", lambda: tmp_path / "snap")
    monkeypatch.setattr(dc, "footprint_multiplier", lambda device, torch_version = None: 1.4)
    monkeypatch.setattr(dc, "_release_pool", lambda device: None)
    return tmp_path / "snap"


def test_mps_gguf_load_fitting_budget_releases_te_at_denoise_entry_to_unlock_dense_cache(
    clean_env, tmp_path, monkeypatch
):
    torch.manual_seed(0)
    encoder = _Encoder()
    ref_encoder = _Encoder()
    ref_encoder.load_state_dict(encoder.state_dict())
    source = tmp_path / "te.safetensors"
    _save_source(encoder, source)
    setattr(encoder, te_release.WEIGHT_FILES_ATTR, (str(source),))

    transformer = _GgufTransformer(n_layers = 3)
    ref_transformer = _GgufTransformer(n_layers = 3)
    pipe = _Pipe(encoder, transformer)

    # Load-time plan fits safe_device_budget_mib (just as FLUX.2-klein-9B Q4_K_M fits 64 GB M5 Max).
    plan = _mps_fitting_plan()
    assert te_release.release_wanted(plan)[0] is False

    dense = dc.dense_bytes(list(transformer.layers))
    priced = int(dense * 1.4)
    te_bytes = _live_module_bytes(encoder)
    assert te_bytes > 2 << 20
    reserve = 10 * dense
    # With TE resident: free = reserve + priced - te_bytes // 2 (< reserve + priced -> dense cache OFF).
    # With TE released: free = reserve + priced + te_bytes // 2 (>= reserve + priced -> dense cache ON).
    pool_ceiling = reserve + priced + te_bytes - te_bytes // 2

    def live_free() -> int:
        return (
            pool_ceiling - _live_module_bytes(pipe.text_encoder) - dc.kept_bytes(pipe.transformer)
        )

    monkeypatch.setattr(dc, "_total_ram_bytes", lambda: reserve * 4)
    assert dc.install(pipe.transformer, device = "mps", free = live_free, reserve = reserve) == 3

    releaser = te_release.maybe_install(pipe, plan)

    def enter_denoise() -> None:
        if releaser is not None:
            releaser.release()

    dequant_calls = {"n": 0}
    orig_forward = gguf_utils.GGUFLinear.forward_native

    def counted_forward(self, inputs):
        dequant_calls["n"] += 1
        return orig_forward(self, inputs)

    monkeypatch.setattr(gguf_utils.GGUFLinear, "forward_native", counted_forward)

    xs = [
        torch.randn(1, 5, 1024, generator = torch.Generator().manual_seed(s)).to(torch.bfloat16)
        for s in range(4)
    ]
    ids_p1 = torch.arange(8)
    ids_p2 = torch.arange(8, 16)

    # Render 1: encode prompt 1, release TE at denoise entry, fill GGUF dense cache on step 1, hit on steps 2-4.
    with torch.no_grad():
        enc1 = pipe.text_encoder(ids_p1)
        assert torch.equal(enc1, ref_encoder(ids_p1))
        with denoise_phase(pipe, enter_denoise):
            out1 = []
            for _step, x in zip(pipe.progress_bar(4), xs):
                out1.append(pipe.transformer(x))

    assert dc.STATUS["state"] == "on", dc.STATUS
    assert dc.kept_bytes(pipe.transformer) > 0
    # 3 layers dequantized once on step 1; steps 2..4 hit the kept BF16 weights (unpatched main does 12).
    assert dequant_calls["n"] == 3
    assert (
        releaser is not None
        and releaser.released
        and releaser.releases == 1
        and releaser.reloads == 0
    )
    assert not clean_env.exists() or not any(clean_env.rglob("*.safetensors"))
    with torch.no_grad():
        for got_step, x in zip(out1, xs):
            want_step = [orig_forward(layer, x) for layer in ref_transformer.layers]
            assert all(torch.equal(a, b) for a, b in zip(got_step, want_step))

    # Render 2 (same prompt, prompt_cache hit so text_encoder is not called): zero reloads, zero dequants.
    dequant_calls["n"] = 0
    with torch.no_grad(), denoise_phase(pipe, releaser.release):
        for _step, x in zip(pipe.progress_bar(4), xs):
            pipe.transformer(x)
    assert releaser.releases == 1 and releaser.reloads == 0
    assert dequant_calls["n"] == 0

    # Render 3 (new prompt): pre-hook reloads exact TE from source, then denoise entry releases it again
    # because kept dense cache + reloaded TE dip below the reserve.
    assert live_free() >= reserve  # while TE is released, reserve holds
    dequant_calls["n"] = 0
    with torch.no_grad():
        enc2 = pipe.text_encoder(ids_p2)
        assert releaser.reloads == 1 and not releaser.released
        assert torch.equal(enc2, ref_encoder(ids_p2))
        assert live_free() < reserve  # co-resident TE + kept dense cache breaches reserve
        with denoise_phase(pipe, releaser.release):
            for _step, x in zip(pipe.progress_bar(4), xs):
                pipe.transformer(x)
    assert releaser.released and releaser.releases == 2
    assert live_free() >= reserve
    assert dequant_calls["n"] == 0
    releaser.close()


def test_mps_gguf_load_keeps_te_resident_when_dense_cache_already_fits(clean_env, monkeypatch):
    # Models FLUX.3-klein-4B Q4_K_M on 64 GB M5 Max: dense cache fits alongside the resident TE.
    torch.manual_seed(1)
    pipe = _Pipe(_Encoder(), _GgufTransformer(n_layers = 2))
    plan = _mps_fitting_plan()
    dense = dc.dense_bytes(list(pipe.transformer.layers))
    reserve = 10 * dense
    ample = reserve + int(dense * 1.4) + _live_module_bytes(pipe.text_encoder) * 2

    def live_free() -> int:
        return ample - _live_module_bytes(pipe.text_encoder) - dc.kept_bytes(pipe.transformer)

    monkeypatch.setattr(dc, "_total_ram_bytes", lambda: reserve * 4)
    assert dc.install(pipe.transformer, device = "mps", free = live_free, reserve = reserve) == 2
    releaser = te_release.maybe_install(pipe, plan)
    assert releaser is not None

    x = torch.randn(1, 4, 1024).to(torch.bfloat16)
    with torch.no_grad(), denoise_phase(pipe, releaser.release):
        for _ in pipe.progress_bar(2):
            pipe.transformer(x)

    assert releaser.releases == 0 and not releaser.released
    assert pipe.text_encoder.proj.weight.numel() > 0
    assert dc.STATUS["state"] == "on" and dc.kept_bytes(pipe.transformer) > 0
    releaser.close()


def test_mps_gguf_load_keeps_te_resident_when_release_still_cannot_fit_dense_cache(
    clean_env, monkeypatch
):
    # Models FLUX.1-dev Q4_K_M on 64 GB M5 Max: even releasing TE leaves available < priced + reserve.
    torch.manual_seed(2)
    pipe = _Pipe(_Encoder(), _GgufTransformer(n_layers = 2))
    plan = _mps_fitting_plan()
    dense = dc.dense_bytes(list(pipe.transformer.layers))
    reserve = 10 * dense
    # Even with TE=0, free is only reserve + 0.5 * priced (< reserve + priced).
    tight_ceiling = reserve + int(dense * 0.7)

    def live_free() -> int:
        return (
            tight_ceiling - _live_module_bytes(pipe.text_encoder) - dc.kept_bytes(pipe.transformer)
        )

    monkeypatch.setattr(dc, "_total_ram_bytes", lambda: reserve * 4)
    assert dc.install(pipe.transformer, device = "mps", free = live_free, reserve = reserve) == 2
    releaser = te_release.maybe_install(pipe, plan)
    assert releaser is not None

    x = torch.randn(1, 4, 1024).to(torch.bfloat16)
    with torch.no_grad(), denoise_phase(pipe, releaser.release):
        for _ in pipe.progress_bar(2):
            pipe.transformer(x)

    assert releaser.releases == 0 and not releaser.released
    assert pipe.text_encoder.proj.weight.numel() > 0
    assert dc.STATUS["state"] == "off" and dc.kept_bytes(pipe.transformer) == 0
    releaser.close()


def test_mps_gguf_te_release_respects_kill_switches_non_gguf_and_invalidate(clean_env, monkeypatch):
    torch.manual_seed(3)
    plan = _mps_fitting_plan()

    # 1. Non-GGUF transformer on unified memory whose plan fits: no releaser installed.
    dense_pipe = _Pipe(_Encoder(), torch.nn.Linear(16, 16))
    assert te_release.maybe_install(dense_pipe, plan) is None

    # 2. Discrete VRAM plan that fits: no releaser installed even if forced GGUF cache is present.
    cuda_plan = _mps_fitting_plan(memory_kind = "discrete_vram")
    cuda_pipe = _Pipe(_Encoder(), _GgufTransformer(n_layers = 1))
    monkeypatch.setenv(dc.ENV, "1")
    dc.install(cuda_pipe.transformer, device = "cuda", free = lambda: 1 << 40, reserve = 0)
    assert te_release.maybe_install(cuda_pipe, cuda_plan) is None
    monkeypatch.delenv(dc.ENV, raising = False)

    # 3. UNSLOTH_DIFFUSION_RELEASE_TEXT_ENCODER=0 disables conditional GGUF TE release.
    p_kill_te = _Pipe(_Encoder(), _GgufTransformer(n_layers = 1))
    dc.install(p_kill_te.transformer, device = "mps", free = lambda: 1 << 40, reserve = 0)
    monkeypatch.setenv(te_release.RELEASE_ENV, "0")
    assert te_release.maybe_install(p_kill_te, plan) is None
    monkeypatch.delenv(te_release.RELEASE_ENV, raising = False)

    # 4. UNSLOTH_DIFFUSION_GGUF_DENSE_CACHE=0 leaves no dense cache, so fitting plan installs no releaser.
    monkeypatch.setenv(dc.ENV, "0")
    p_kill_dc = _Pipe(_Encoder(), _GgufTransformer(n_layers = 1))
    assert dc.install(p_kill_dc.transformer, device = "mps", free = lambda: 1 << 40, reserve = 0) == 0
    assert te_release.maybe_install(p_kill_dc, plan) is None
    monkeypatch.delenv(dc.ENV, raising = False)

    # 5. After dc.invalidate(), a reloaded TE still releases so the invalidated cache refills.
    p_inv = _Pipe(_Encoder(), _GgufTransformer(n_layers = 2))
    dense = dc.dense_bytes(list(p_inv.transformer.layers))
    priced = int(dense * 1.4)
    te_bytes = _live_module_bytes(p_inv.text_encoder)
    reserve = 10 * dense
    ceiling = reserve + priced + te_bytes - te_bytes // 2

    def inv_free() -> int:
        return ceiling - _live_module_bytes(p_inv.text_encoder) - dc.kept_bytes(p_inv.transformer)

    monkeypatch.setattr(dc, "_total_ram_bytes", lambda: reserve * 4)
    dc.install(p_inv.transformer, device = "mps", free = inv_free, reserve = reserve)
    rel = te_release.maybe_install(p_inv, plan)
    assert rel is not None
    x = torch.randn(1, 4, 1024).to(torch.bfloat16)
    with torch.no_grad(), denoise_phase(p_inv, rel.release):
        for _ in p_inv.progress_bar(1):
            p_inv.transformer(x)
    assert rel.released and dc.kept_bytes(p_inv.transformer) > 0
    assert dc.invalidate(p_inv.transformer) == 2 and dc.kept_bytes(p_inv.transformer) == 0
    with torch.no_grad():
        p_inv.text_encoder(torch.arange(4))  # reloads TE
        assert not rel.released
        with denoise_phase(p_inv, rel.release):
            for _ in p_inv.progress_bar(1):
                p_inv.transformer(x)
    assert rel.released and dc.kept_bytes(p_inv.transformer) > 0
    rel.close()
