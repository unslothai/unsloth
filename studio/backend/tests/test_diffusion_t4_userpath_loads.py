# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Two standard Colab T4 (sm_75, 15 GB VRAM, 12.7 GB host RAM) load paths; CPU only, network-free.

1. Z-Image Turbo stores its DiT as float32 (22.9 GiB). The small-host route priced and routed only bf16 components,
   so the DiT loaded dense float16 on the host (11.5 GiB of converted copies) and the OOM killer ended the load.
2. An explicit text_encoder_quant='int8' for FLUX.3 klein on a float16 card was refused with a message naming the
   fp8 fallback ("text-encoder 'fp8' needs ..."), not the int8 that was asked for.
"""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_small_host as sh  # noqa: E402

GIB = 1024
# Tongyi-MAI/Z-Image-Turbo safetensors headers: transformer 22.93 GiB float32, text_encoder 7.49 GiB bf16, vae fp32.
ZIMAGE = {
    "transformer": sh.StoredComponent("transformer", 23480, "float32"),
    "text_encoder": sh.StoredComponent("text_encoder", 7670, "bfloat16", embed_mib = 742),
    "vae": sh.StoredComponent("vae", 160, "float32"),
}
# Colab standard T4: 12.7 GB total; 10977 MiB available at load in the failing run.
COLAB_T4_TOTAL = 12979
COLAB_T4_AVAILABLE = 10977


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (
        sh.SMALL_HOST_ENV,
        sh.HOST_RAM_CHECK_ENV,
        sh.SPILL_ENV if hasattr(sh, "SPILL_ENV") else "",
    ):
        if name:
            monkeypatch.delenv(name, raising = False)


def _decide(
    comps,
    dtype = torch.float16,
    total = COLAB_T4_TOTAL,
    available = COLAB_T4_AVAILABLE,
    **kw,
):
    return sh.decide_small_host(
        comps,
        dtype,
        device = "cuda",
        host_total_mib = total,
        host_available_mib = available,
        **kw,
    )


def test_zimage_float32_dit_is_routed_on_a_colab_t4():
    d = _decide(ZIMAGE)
    assert d.engaged and d.refuse is None, d
    # the DiT loads memory-mapped at its stored float32 and lands as int8, not as a dense float16 copy on the host
    assert d.storage_dtypes.get("transformer") == "float32"
    assert d.storage_dtypes.get("text_encoder") == "bfloat16"
    # dense float16 pricing counts the converted DiT: 23480 / 2 + 7670, times the conversion margin
    assert d.dense_host_mib >= int((23480 // 2 + 7670) * 1.15) - 1
    # int8 DiT is a quarter of its float32 bytes
    assert d.route_host_mib < 23480 // 4 + 7670 // 4
    assert d.route_host_mib + sh.host_reserve_mib(COLAB_T4_TOTAL) <= COLAB_T4_AVAILABLE


def test_zimage_dense_float16_load_is_not_priced_as_fitting_a_colab_t4():
    fits, dense = sh.dense_load_fits(
        ZIMAGE,
        torch.float16,
        host_total_mib = COLAB_T4_TOTAL,
        host_available_mib = COLAB_T4_AVAILABLE,
    )
    assert fits is False and dense > COLAB_T4_AVAILABLE


def test_float32_dit_on_a_big_host_and_float32_compute_are_untouched():
    # 31 GB Kaggle host: dense float16 fits, the route stays off
    assert not _decide(ZIMAGE, total = 31 * GIB, available = 29900).engaged
    # float32 compute converts nothing in a float32 DiT: only the bf16 encoder is a candidate
    d = _decide(ZIMAGE, dtype = torch.float32)
    assert "transformer" not in d.storage_dtypes


def test_float32_text_encoder_and_vae_keep_their_old_pricing():
    comps = {
        "transformer": sh.StoredComponent("transformer", 9000, "bfloat16"),
        "text_encoder": sh.StoredComponent("text_encoder", 4000, "float32"),
        "vae": sh.StoredComponent("vae", 900, "float32"),
    }
    d = _decide(comps, available = 4000)
    assert set(d.storage_dtypes) == {"transformer"}


def test_spill_route_sizes_a_float32_dit_at_one_byte_per_weight():
    d = _decide(ZIMAGE, available = 7000, spill_free_mib = 100_000)
    if d.int8_spill:
        assert d.spill_route_host_mib < d.route_host_mib
        assert d.route_host_mib - d.spill_route_host_mib <= 23480 // 4 + 1


def _float32_dit():
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(2048, 4096), torch.nn.LayerNorm(4096), torch.nn.Linear(4096, 16)
    ).float()


def test_int8_route_converts_a_float32_dit_to_the_compute_dtype():
    model = _float32_dit()
    ref = model[0].weight.detach().clone()
    stats = sh.quantize_int8_weight_(
        model,
        compute_dtype = torch.float16,
        work_device = "cpu",
        stored_dtype = torch.float32,
    )
    assert stats["linears"] == 1 and stats["dense_linears"] == 1
    assert model[0].qweight.dtype == torch.int8
    # every remaining float32 parameter converts as the dense float16 load would; none stays float32
    assert model[1].weight.dtype == torch.float16 and model[2].weight.dtype == torch.float16
    assert {p.dtype for p in model.parameters() if p.is_floating_point()} == {torch.float16}
    x = torch.randn(8, 2048)
    want = torch.nn.functional.linear(x, ref)
    got = model[0](x.half()).float() - model[0].bias.float()
    assert ((got - want).norm() / want.norm()) < 0.02


def test_int8_route_keeps_bf16_behaviour_without_a_stored_dtype():
    model = _float32_dit()
    sh.quantize_int8_weight_(model, compute_dtype = torch.float16, work_device = "cpu")
    # unchanged for callers that pass no stored dtype: float32 parameters are left as they are
    assert model[1].weight.dtype == torch.float32


def test_resident_and_mapped_casts_convert_a_float32_dit():
    model = _float32_dit()
    sh.cast_resident_(model, "cpu", torch.float16, stored_dtype = torch.float32)
    assert {p.dtype for p in model.parameters()} == {torch.float16}
    pytest.importorskip("diffusers")
    model = _float32_dit()
    sh.prepare_streamed_encoder_(
        model, torch.float16, keep_mapping = False, stored_dtype = torch.float32
    )
    # the LayerNorm (not a streamed Linear) converts now; streamed Linears keep their float32 storage
    assert model[1].weight.dtype == torch.float16


def test_apply_route_passes_the_stored_dtype(monkeypatch):
    """``_apply_small_host_route`` hands the component's stored dtype to the int8 build."""
    import core.inference.diffusion as D
    import core.inference.diffusion_small_host as small

    seen = {}

    def fake_quant(module, **kw):
        seen.update(kw)
        return {"linears": 0, "int8_bytes": 0}

    monkeypatch.setattr(small, "quantize_int8_weight_", fake_quant)
    monkeypatch.setattr(small, "mark", lambda *a, **k: None)
    backend = D.DiffusionBackend()
    monkeypatch.setattr(backend, "_small_host_plan", lambda pipe, plan, fam, logger: plan)
    monkeypatch.setattr(backend, "_small_host_encoders_resident", lambda *a, **k: None)
    pipe = types.SimpleNamespace(transformer = _float32_dit())
    decision = types.SimpleNamespace(
        reason = "test",
        storage_dtypes = {"transformer": "float32"},
        dense_denoiser = False,
        int8_spill = False,
        route_host_mib = 0,
    )
    plan = types.SimpleNamespace(offload_policy = "group")
    target = types.SimpleNamespace(torch_device = torch.device("cpu"))
    backend._apply_small_host_route(
        pipe,
        plan,
        decision,
        target,
        torch.float16,
        None,
        D.logger if hasattr(D, "logger") else None,
    )
    assert seen.get("stored_dtype") is torch.float32


# ---- 2. FLUX.3 klein explicit int8 text encoder on a float16 card ----

CUDA_FP16 = types.SimpleNamespace(device = "cuda", dtype = torch.float16, backend = "cuda", index = 0)


@pytest.fixture
def hub(monkeypatch):
    """The Hub lists every named int8 file; nothing is cached."""
    import core.inference.diffusion_te_prequant as tpq
    from core.inference.diffusion_text_encoder_trim import KEEP_LM_HEAD_ENV

    monkeypatch.delenv(KEEP_LM_HEAD_ENV, raising = False)
    monkeypatch.delenv(tpq.TE_INT8_FP16_ENV, raising = False)
    monkeypatch.setattr(tpq, "_confirmed_cache", {})
    monkeypatch.setattr(tpq, "_pending_logged", set())
    monkeypatch.setattr(tpq, "_held_locally", lambda *a, **k: False)
    monkeypatch.setattr(tpq, "_hub_offline", lambda: False)
    monkeypatch.setattr(
        tpq,
        "te_prequant_hub_files",
        lambda pending, _api: {c: s.filename for c, s in pending.items()},
    )
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda *a, **k: object())
    return tpq


def _family(name):
    from core.inference.diffusion_families import _FAMILIES
    from core.inference.video_families import _FAMILIES as _VIDEO
    return {f.name: f for f in tuple(_FAMILIES) + tuple(_VIDEO)}[name]


def _image_refusal(fam, target):
    import core.inference.diffusion as D
    with pytest.raises(RuntimeError) as err:
        D.DiffusionBackend()._assert_precision_for_target(
            fam,
            target,
            model_kind = "pipeline",
            pinned = None,
            te_mode = "int8",
            memory_mode = None,
            cpu_offload = False,
            base_repo = fam.base_repo,
        )
    return str(err.value)


@pytest.mark.parametrize("name", ["flux.3-klein", "flux.3-klein-base"])
def test_flux3_klein_int8_refusal_on_float16_names_int8(name, hub):
    text = _image_refusal(_family(name), CUDA_FP16)
    assert text.startswith("text_encoder_quant='int8' could not be used: ")
    cause = text.split(" could not be used: ", 1)[1]
    # the cause names the int8 ConvRot encoder and the float16 card, not the fp8 mode the user never asked for
    assert not cause.startswith("text-encoder 'fp8'"), text
    assert f"int8 ConvRot text encoder for {name}" in cause
    assert "float16" in cause and "sm_80" in cause


def test_qwen_image_21_explicit_int8_on_float16_still_passes(hub):
    import core.inference.diffusion as D
    fam = _family("qwen-image-2.1")
    D.DiffusionBackend()._assert_precision_for_target(
        fam,
        CUDA_FP16,
        model_kind = "pipeline",
        pinned = None,
        te_mode = "int8",
        memory_mode = None,
        cpu_offload = False,
        base_repo = fam.base_repo,
    )


def test_qwen_image_21_switch_off_is_named(hub, monkeypatch):
    monkeypatch.setenv(hub.TE_INT8_FP16_ENV, "0")
    text = _image_refusal(_family("qwen-image-2.1"), CUDA_FP16)
    assert f"{hub.TE_INT8_FP16_ENV}=0" in text and not text.split(": ", 1)[1].startswith(
        "text-encoder 'fp8'"
    )


def test_video_int8_refusal_on_float16_names_int8(hub):
    from core.inference.video import _assert_video_precision_for_target

    with pytest.raises(RuntimeError) as err:
        _assert_video_precision_for_target(
            _family("wan2.2-ti2v-5b"), CUDA_FP16, model_kind = "pipeline", text_encoder_quant = "int8"
        )
    cause = str(err.value).split(" could not be used: ", 1)[1]
    assert not cause.startswith("text-encoder 'fp8'") and "int8" in cause
