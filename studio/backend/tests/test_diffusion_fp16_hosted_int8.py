# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An int8 image load on an fp16-only NVIDIA card (Turing) reads the hosted int8 ConvRot DiT as native W8A8 Linears in
the card's dtype instead of quantising the dense shards at load. bf16 cards, weight-only builds, families without a
hosted ConvRot build and the kill switch keep the previous routes."""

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

from core.inference import diffusion_fp16_hosted_int8 as FH  # noqa: E402
from core.inference import diffusion_rocm_hosted_int8 as RH  # noqa: E402
from core.inference import diffusion_transformer_quant as tq  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402

QWEN21 = ("Qwen/Qwen-Image-2.1", "qwen-image-2.1")
QWEN21_TURBO = "Qwen/Qwen-Image-2.1-Turbo"
FLUX2_KLEIN = ("black-forest-labs/FLUX.2-klein-4B", "flux.2-klein")
FLUX3 = ("black-forest-labs/flux-3-image-klein", "flux.3-klein")
ZIMAGE = ("Tongyi-MAI/Z-Image-Turbo", "z-image")
T4 = types.SimpleNamespace(device = "cuda", dtype = torch.float16, ordinal = 0)
L4 = types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16, ordinal = 0)


def _fam(pair = QWEN21):
    fam = detect_family(pair[0], override = pair[1])
    assert fam is not None and fam.name == pair[1]
    return fam


@pytest.fixture
def turing(monkeypatch):
    for env in (
        FH.FP16_CARD_HOSTED_INT8_ENV,
        FH.FP16_CARD_HOSTED_INT8_ZIMAGE_ENV,
        "UNSLOTH_FP16_CARD_HOSTED_INT8_FLUX2_KLEIN",
        "UNSLOTH_FP16_CARD_HOSTED_INT8_QWEN21_TURBO",
        "UNSLOTH_NATIVE_INT8_ACT",
        "UNSLOTH_NATIVE_INT8_ROT",
        "UNSLOTH_DIFFUSION_INT8_CONVROT",
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)
    monkeypatch.setattr(tq, "_capability", lambda ordinal = None: (7, 5))


@pytest.mark.parametrize("pair", [QWEN21, FLUX3])
def test_turing_w8a8_build_reads_the_hosted_file(turing, pair):
    assert FH.fp16_card_hosted_int8_reason(_fam(pair), "int8", T4) is not None


def test_unscored_families_keep_the_at_load_build(turing, monkeypatch):
    # A family outside the scored set keeps the at-load build even when it hosts a ConvRot file.
    monkeypatch.setattr(FH, "FP16_CARD_HOSTED_INT8_FAMILIES", frozenset({"qwen-image-2.1"}))
    assert FH.fp16_card_hosted_int8_reason(_fam(FLUX3), "int8", T4) is None


def test_bf16_cards_keep_their_routes(turing):
    assert FH.fp16_card_hosted_int8_reason(_fam(), "int8", L4) is None


@pytest.mark.parametrize("scheme", [None, "fp8", "nvfp4"])
def test_other_native_builds_keep_the_at_load_build(turing, scheme):
    assert FH.fp16_card_hosted_int8_reason(_fam(), scheme, T4) is None


def test_weight_only_turing_build_keeps_the_dense_shards(turing, monkeypatch):
    # The hosted file is W8A8: a weight-only build (activations kept float) is not it.
    monkeypatch.setattr(tq, "fp16_card_int8_act", lambda target: False)
    assert FH.fp16_card_hosted_int8_reason(_fam(), "int8", T4) is None


def test_family_without_a_hosted_convrot_build_is_untouched(turing, monkeypatch):
    monkeypatch.setattr(RH, "_hosted_convrot_file", lambda fam: None)
    assert FH.fp16_card_hosted_int8_reason(_fam(), "int8", T4) is None


def test_kill_switch(turing, monkeypatch):
    monkeypatch.setenv(FH.FP16_CARD_HOSTED_INT8_ENV, "0")
    assert FH.fp16_card_hosted_int8_reason(_fam(), "int8", T4) is None


def test_reader_asks_for_the_cards_dtype(turing, monkeypatch):
    from core.inference import diffusion_denoiser_prequant as DP

    source = types.SimpleNamespace(kind = "repo", location = "unsloth/Qwen-Image-2.1-FP8")
    monkeypatch.setattr(DP, "denoiser_prequant_source", lambda *a, **k: source)
    seen = {}
    module = types.SimpleNamespace(
        _unsloth_prequant_path = "/hub/snap/Qwen-Image-2.1-INT8-ConvRot.safetensors"
    )

    def reader(*a, **k):
        seen.update(k)
        return module

    monkeypatch.setattr(RH, "load_rocm_hosted_transformer", reader)
    got = FH.fp16_card_hosted_int8_transformer(
        _fam(), T4, object, base = QWEN21[0], config_source = "/snap"
    )
    assert got is module
    assert seen["compute_dtype"] is torch.float16
    assert seen["config_source"] == "/snap"
    assert seen["tag"] == "diffusion.fp16_hosted_int8"
    # Cache only: the download plan staged the file, so the load never pulls bytes it did not account for.
    assert seen["local_files_only"] is True
    # The resolved status names the checkpoint that ran.
    assert (
        got._unsloth_prequant_artifact
        == "prequant:unsloth/Qwen-Image-2.1-FP8/Qwen-Image-2.1-INT8-ConvRot.safetensors"
    )


def test_constructor_built_buffers_keep_their_dtype():
    """A float16 ``from_pretrained`` never casts a non-persistent buffer (Qwen-Image-2.1's float32 timestep
    ``freqs``); the hosted read must not either, while stored tensors follow the compute dtype."""
    from core.inference.diffusion_native_hosted import _hold_in_compute_dtype

    class Proj(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer(
                "freqs", torch.arange(4, dtype = torch.float32) / 3, persistent = False
            )
            self.register_buffer("shift", torch.ones(4, dtype = torch.bfloat16))
            self.linear = torch.nn.Linear(4, 4, dtype = torch.bfloat16)

    model = Proj()
    want = model.freqs.clone()
    _hold_in_compute_dtype(model, torch.float16, set())
    assert model.freqs.dtype is torch.float32 and torch.equal(model.freqs, want)
    assert model.shift.dtype is torch.float16
    assert model.linear.weight.dtype is torch.float16


def _oom(*_a, **_k):
    raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")


def test_an_allocation_failure_is_not_an_unusable_file(monkeypatch, tmp_path):
    """Out of memory while building the hosted model surfaces through every layer: the dense load + quantise it
    would fall back to needs more."""
    from core.inference import diffusion_denoiser_prequant as DP
    from core.inference import diffusion_native_hosted as NH

    monkeypatch.setattr(NH, "hosted_metadata", _oom)
    with pytest.raises(torch.OutOfMemoryError):
        NH.load_native_from_hosted(
            str(tmp_path / "x.safetensors"), object, "/cfg", spec = {}, family = None
        )

    monkeypatch.setattr(RH, "rocm_convrot_source", _oom)
    source = types.SimpleNamespace(kind = "repo", location = "unsloth/Qwen-Image-2.1-FP8")
    with pytest.raises(torch.OutOfMemoryError):
        RH.load_rocm_hosted_transformer(_fam(), object, QWEN21[0], source)

    monkeypatch.setattr(DP, "denoiser_prequant_source", _oom)
    with pytest.raises(torch.OutOfMemoryError):
        FH.fp16_card_hosted_int8_transformer(_fam(), T4, object, base = QWEN21[0], config_source = None)


def test_a_broken_file_still_keeps_the_at_load_build(monkeypatch, tmp_path):
    from core.inference import diffusion_native_hosted as NH

    def _broken(*_a, **_k):
        raise RuntimeError("header too large")

    monkeypatch.setattr(NH, "hosted_metadata", _broken)
    assert (
        NH.load_native_from_hosted(
            str(tmp_path / "x.safetensors"), object, "/cfg", spec = {}, family = None
        )
        is None
    )


def test_an_online_plan_stages_the_hosted_file_instead_of_the_dense_dit(turing, monkeypatch):
    """The download plan names the file the load reads: on this route the hosted ConvRot file replaces the DiT."""
    from core.inference import diffusion as D
    from core.inference import diffusion_prequant as PQ

    convrot = types.SimpleNamespace(
        kind = "repo",
        location = "unsloth/Qwen-Image-2.1-FP8",
        filename = "Qwen-Image-2.1-INT8-ConvRot.safetensors",
    )
    monkeypatch.setattr(RH, "rocm_convrot_source", lambda source: convrot)
    monkeypatch.setattr(PQ, "hosted_prequant_refusal", lambda *a, **k: None)
    from core.inference import diffusion_denoiser_prequant as DP

    monkeypatch.setattr(
        DP,
        "denoiser_prequant_source",
        lambda *a, **k: types.SimpleNamespace(kind = "repo", location = convrot.location),
    )
    monkeypatch.setattr(D.DiffusionBackend, "_target_for_ordinal", lambda self, fam, ordinal: T4)
    monkeypatch.setattr(
        D.DiffusionBackend,
        "_prequant_source_hub_entry",
        staticmethod(lambda source, *a, **k: (source.location, source.filename, 7_258_370_288)),
    )
    backend = D.DiffusionBackend()
    kwargs = {
        "base_repo": QWEN21[0],
        "transformer_quant": "int8",
        "_pipeline_prequant_planned": None,
    }
    assert backend._dit_prequant_plan_source(_fam(), "pipeline", None, kwargs) == (
        "unsloth/Qwen-Image-2.1-FP8",
        "Qwen-Image-2.1-INT8-ConvRot.safetensors",
        7_258_370_288,
    )
    # A bf16 card or the kill switch keeps the dense shards in the plan.
    monkeypatch.setattr(D.DiffusionBackend, "_target_for_ordinal", lambda self, fam, ordinal: L4)
    assert backend._dit_prequant_plan_source(_fam(), "pipeline", None, kwargs) is None
    monkeypatch.setattr(D.DiffusionBackend, "_target_for_ordinal", lambda self, fam, ordinal: T4)
    monkeypatch.setenv(FH.FP16_CARD_HOSTED_INT8_ENV, "0")
    assert backend._dit_prequant_plan_source(_fam(), "pipeline", None, kwargs) is None


def test_no_hosted_source_keeps_the_at_load_build(turing, monkeypatch):
    from core.inference import diffusion_denoiser_prequant as DP
    monkeypatch.setattr(DP, "denoiser_prequant_source", lambda *a, **k: None)
    assert (
        FH.fp16_card_hosted_int8_transformer(_fam(), T4, object, base = QWEN21[0], config_source = None)
        is None
    )


_CPU_ALLOC = (
    "DefaultCPUAllocator: can't allocate memory: you tried to allocate 1073741824 bytes. "
    "Error code 12 (Cannot allocate memory)"
)


def test_the_cpu_allocators_runtime_error_is_an_allocation_failure(monkeypatch, tmp_path):
    """PyTorch's host allocator raises a plain RuntimeError (errno 12): it must surface, not fall back to the larger
    dense load, from the reader and from the fingerprint check alike."""
    from core.inference import diffusion_native_hosted as NH
    from core.inference import diffusion_prequant as PQ

    def _host_oom(*_a, **_k):
        raise RuntimeError(_CPU_ALLOC)

    assert NH.is_allocation_failure(RuntimeError(_CPU_ALLOC))
    assert NH.is_allocation_failure(MemoryError())
    assert not NH.is_allocation_failure(RuntimeError("header too large"))

    monkeypatch.setattr(NH, "hosted_metadata", _host_oom)
    with pytest.raises(RuntimeError, match = "can't allocate memory"):
        NH.load_native_from_hosted(
            str(tmp_path / "x.safetensors"), object, "/cfg", spec = {}, family = None
        )

    monkeypatch.setattr(PQ, "_fingerprint_mode", lambda: "full")
    monkeypatch.setattr(PQ, "canonical_weight_fingerprint", _oom)
    meta = {"fingerprint": {PQ.CANONICAL_FINGERPRINT_KEY: {"a.weight": "x"}}}
    with pytest.raises(torch.OutOfMemoryError):
        PQ._verify_packed_fingerprint({}, meta)


@pytest.mark.parametrize(
    "base",
    [
        "Qwen/Qwen-Image-Edit",
        "someone/Qwen-Image-2.1",  # a Hub fine-tune
        "someone/Qwen-Image-2.1-Turbo",
        "LOCAL",  # an edited local copy named like the release
        "LOCAL_TURBO",
    ],
)
def test_only_the_released_repo_takes_the_hosted_dit(turing, monkeypatch, tmp_path, base):
    """The hosted file stands in for the released DiT only: a local or fine-tuned pipeline keeps its own weights."""
    from core.inference import diffusion_denoiser_prequant as DP

    if base == "LOCAL":
        local = tmp_path / "my-edited" / "Qwen-Image-2.1"
        local.mkdir(parents = True)
        base = str(local)
    elif base == "LOCAL_TURBO":
        local = tmp_path / "my-edited" / "Qwen-Image-2.1-Turbo"
        local.mkdir(parents = True)
        base = str(local)
    source = types.SimpleNamespace(kind = "repo", location = "unsloth/Qwen-Image-2.1-FP8")
    monkeypatch.setattr(DP, "denoiser_prequant_source", lambda *a, **k: source)
    called = []
    monkeypatch.setattr(
        RH,
        "load_rocm_hosted_transformer",
        lambda *a, **k: called.append(1) or types.SimpleNamespace(),
    )
    assert (
        FH.fp16_card_hosted_int8_transformer(_fam(), T4, object, base = base, config_source = base)
        is None
    )
    assert called == []
    assert FH.fp16_card_hosted_int8_plan_source(_fam(), "int8", T4, base = base) is None
    for official in ("Qwen/Qwen-Image-2.1", "unsloth/Qwen-Image-2.1"):
        assert FH._official_hub_base(_fam(), official)


def test_z_image_turbo_admitted_on_turing_and_undistilled_base_excluded(turing, monkeypatch):
    monkeypatch.delenv(FH.FP16_CARD_HOSTED_INT8_ZIMAGE_ENV, raising = False)
    fam = _fam(ZIMAGE)
    assert FH.fp16_card_hosted_int8_reason(fam, "int8", T4) is not None
    assert (
        FH.fp16_card_hosted_int8_planned_scheme(fam, T4, None, kind = "pipeline", base = ZIMAGE[0])
        == "int8"
    )
    assert (
        FH.fp16_card_hosted_int8_planned_scheme(fam, T4, "int8", kind = "pipeline", base = ZIMAGE[0])
        == "int8"
    )
    assert FH.fp16_card_hosted_int8_reason(fam, "int8", L4) is None
    for official in ("Tongyi-MAI/Z-Image-Turbo", "unsloth/Z-Image-Turbo"):
        assert FH._official_hub_base(fam, official)
    for excluded in ("Tongyi-MAI/Z-Image", "someone/Z-Image-Turbo"):
        assert not FH._official_hub_base(fam, excluded)
        assert FH.fp16_card_hosted_int8_plan_source(fam, "int8", T4, base = excluded) is None
    monkeypatch.setenv(FH.FP16_CARD_HOSTED_INT8_ZIMAGE_ENV, "0")
    assert FH.fp16_card_hosted_int8_reason(fam, "int8", T4) is None
    assert FH.fp16_card_hosted_int8_reason(_fam(QWEN21), "int8", T4) is not None
    assert FH.fp16_card_hosted_int8_reason(_fam(FLUX3), "int8", T4) is not None


def test_qwen_image_21_and_turbo_auto_plan_the_hosted_file_on_turing(turing, monkeypatch):
    from core.inference import diffusion_small_host as SH

    monkeypatch.setattr(SH, "resolve_snapshot_dir", lambda *a, **k: None)
    monkeypatch.setattr(SH, "host_commit_mib", lambda: None)
    monkeypatch.setattr(SH, "host_ram_mib", lambda: (52223, 50118))
    fam = _fam(QWEN21)
    for base, scheme in (
        (QWEN21_TURBO, "int8"),
        (QWEN21[0], "int8"),
        ("someone/Qwen-Image-2.1-anime", None),
    ):
        assert (
            FH.fp16_card_hosted_int8_planned_scheme(fam, T4, None, kind = "pipeline", base = base)
            == scheme
        )
    for official in (QWEN21_TURBO, "unsloth/Qwen-Image-2.1-Turbo-FP8"):
        assert FH._official_hub_base(fam, official)
    for excluded in ("someone/Qwen-Image-2.1-Turbo", "Qwen/Qwen-Image-Edit"):
        assert not FH._official_hub_base(fam, excluded)
        assert FH.fp16_card_hosted_int8_plan_source(fam, "int8", T4, base = excluded) is None
    assert FH.FP16_CARD_HOSTED_INT8_QWEN21_TURBO_ENV == "UNSLOTH_FP16_CARD_HOSTED_INT8_QWEN21_TURBO"
    monkeypatch.setenv(FH.FP16_CARD_HOSTED_INT8_QWEN21_TURBO_ENV, "0")
    for turbo in (QWEN21_TURBO, "unsloth/Qwen-Image-2.1-Turbo-FP8"):
        assert not FH._official_hub_base(fam, turbo)
        assert FH.fp16_card_hosted_int8_plan_source(fam, "int8", T4, base = turbo) is None
        assert (
            FH.fp16_card_hosted_int8_transformer(fam, T4, object, base = turbo, config_source = None)
            is None
        )
    for official in ("Qwen/Qwen-Image-2.1", "unsloth/Qwen-Image-2.1"):
        assert FH._official_hub_base(fam, official)
    assert FH.fp16_card_hosted_int8_reason(_fam(ZIMAGE), "int8", T4) is not None
    assert FH.fp16_card_hosted_int8_reason(_fam(FLUX3), "int8", T4) is not None


def test_qwen_image_21_turbo_auto_plan_and_reader_use_turbo_hosted_convrot(turing, monkeypatch):
    from core.inference import diffusion as D
    from core.inference import diffusion_denoiser_prequant as DP
    from core.inference import diffusion_prequant as PQ

    fam = _fam(QWEN21)
    monkeypatch.setattr(PQ, "hosted_prequant_refusal", lambda *a, **k: None)
    monkeypatch.setattr(D.DiffusionBackend, "_target_for_ordinal", lambda self, fam, ordinal: T4)
    monkeypatch.setattr(
        D.DiffusionBackend,
        "_prequant_source_hub_entry",
        staticmethod(lambda source, *a, **k: (source.location, source.filename, 7_258_392_528)),
    )
    backend = D.DiffusionBackend()
    kwargs = {
        "base_repo": QWEN21_TURBO,
        "transformer_quant": None,
        "_pipeline_prequant_planned": None,
    }
    assert backend._dit_prequant_plan_source(fam, "pipeline", None, kwargs) == (
        "unsloth/Qwen-Image-2.1-Turbo-FP8",
        "Qwen-Image-2.1-Turbo-INT8-ConvRot.safetensors",
        7_258_392_528,
    )
    seen = {}
    module = types.SimpleNamespace(
        _unsloth_prequant_path = "/hub/snap/Qwen-Image-2.1-Turbo-INT8-ConvRot.safetensors"
    )

    def reader(fam_arg, cls_arg, base_arg, source_arg, **k):
        seen["base"] = base_arg
        seen["location"] = source_arg.location
        seen["convrot"] = RH.rocm_convrot_source(source_arg)
        seen.update(k)
        return module

    monkeypatch.setattr(RH, "load_rocm_hosted_transformer", reader)
    got = FH.fp16_card_hosted_int8_transformer(
        fam, T4, object, base = QWEN21_TURBO, config_source = "/snap-turbo"
    )
    assert got is module
    assert seen["base"] == QWEN21_TURBO
    assert seen["location"] == "unsloth/Qwen-Image-2.1-Turbo-FP8"
    assert seen["convrot"].filename == "Qwen-Image-2.1-Turbo-INT8-ConvRot.safetensors"
    assert seen["compute_dtype"] is torch.float16
    assert seen["local_files_only"] is True
    assert (
        got._unsloth_prequant_artifact
        == "prequant:unsloth/Qwen-Image-2.1-Turbo-FP8/Qwen-Image-2.1-Turbo-INT8-ConvRot.safetensors"
    )
    monkeypatch.setenv("UNSLOTH_FP16_CARD_HOSTED_INT8_QWEN21_TURBO", "0")
    assert backend._dit_prequant_plan_source(fam, "pipeline", None, kwargs) is None
    assert DP.denoiser_prequant_source(fam, "int8", base_repo = QWEN21_TURBO) is not None


def test_flux2_klein_4b_admitted_on_turing_and_other_klein_variants_excluded(
    turing, monkeypatch, tmp_path
):
    fam = _fam(FLUX2_KLEIN)
    assert FH.fp16_card_hosted_int8_reason(fam, "int8", T4) is not None
    assert (
        FH.fp16_card_hosted_int8_planned_scheme(fam, T4, None, kind = "pipeline", base = FLUX2_KLEIN[0])
        == "int8"
    )
    assert (
        FH.fp16_card_hosted_int8_planned_scheme(
            fam, T4, "int8", kind = "pipeline", base = FLUX2_KLEIN[0]
        )
        == "int8"
    )
    assert FH.fp16_card_hosted_int8_reason(fam, "int8", L4) is None
    for official in ("black-forest-labs/FLUX.2-klein-4B", "unsloth/FLUX.2-klein-4B"):
        assert FH._official_hub_base(fam, official)
    local_dir = tmp_path / "edited" / "FLUX.2-klein-4B"
    local_dir.mkdir(parents = True)
    for excluded in (
        "black-forest-labs/FLUX.2-klein-base-4B",
        "unsloth/FLUX.2-klein-base-4B",
        "black-forest-labs/FLUX.2-klein-9B",
        "unsloth/FLUX.2-klein-9B",
        "black-forest-labs/FLUX.2-klein-base-9B",
        "black-forest-labs/FLUX.2-klein-9B-KV",
        "someone/FLUX.2-klein-4B",
        str(local_dir),
    ):
        assert not FH._official_hub_base(fam, excluded)
        assert FH.fp16_card_hosted_int8_plan_source(fam, "int8", T4, base = excluded) is None
        assert (
            FH.fp16_card_hosted_int8_transformer(fam, T4, object, base = excluded, config_source = None)
            is None
        )
    assert FH.FP16_CARD_HOSTED_INT8_FLUX2_KLEIN_ENV == "UNSLOTH_FP16_CARD_HOSTED_INT8_FLUX2_KLEIN"
    monkeypatch.setenv(FH.FP16_CARD_HOSTED_INT8_FLUX2_KLEIN_ENV, "0")
    assert FH.fp16_card_hosted_int8_reason(fam, "int8", T4) is None
    assert FH.fp16_card_hosted_int8_plan_source(fam, "int8", T4, base = FLUX2_KLEIN[0]) is None
    assert FH.fp16_card_hosted_int8_reason(_fam(ZIMAGE), "int8", T4) is not None
    assert FH.fp16_card_hosted_int8_reason(_fam(QWEN21), "int8", T4) is not None
    assert FH.fp16_card_hosted_int8_reason(_fam(FLUX3), "int8", T4) is not None


def test_flux2_klein_4b_auto_plan_and_native_safetensors_read(turing, monkeypatch, tmp_path):
    import json

    import diffusers
    from safetensors.torch import save_file

    from core.inference import diffusion as D
    from core.inference import diffusion_convrot as CR
    from core.inference import diffusion_denoiser_prequant as DP
    from core.inference import diffusion_native_cache as NC
    from core.inference import diffusion_native_hosted as NH
    from core.inference import diffusion_prequant as PQ

    fam = _fam(FLUX2_KLEIN)
    hosted_src = PQ.PrequantSource(
        kind = "repo",
        location = "unsloth/FLUX.2-klein-4B-FP8",
        filename = "FLUX.2-klein-4B-INT8-ConvRot-ComfyUI.safetensors",
        fallback_filenames = ("FLUX.2-klein-4B-INT8-ConvRot.safetensors",),
        declared_filenames = ("FLUX.2-klein-4B-INT8-ConvRot.safetensors",),
    )
    monkeypatch.setattr(DP, "denoiser_prequant_source", lambda *a, **k: hosted_src)
    monkeypatch.setattr(PQ, "hosted_prequant_refusal", lambda *a, **k: None)
    monkeypatch.setattr(D.DiffusionBackend, "_target_for_ordinal", lambda self, fam, ordinal: T4)
    monkeypatch.setattr(
        D.DiffusionBackend,
        "_prequant_source_hub_entry",
        staticmethod(lambda source, *a, **k: (source.location, source.filename, 4_051_901_768)),
    )
    backend = D.DiffusionBackend()
    kwargs = {
        "base_repo": FLUX2_KLEIN[0],
        "transformer_quant": None,
        "_pipeline_prequant_planned": None,
    }
    assert backend._dit_prequant_plan_source(fam, "pipeline", None, kwargs) == (
        "unsloth/FLUX.2-klein-4B-FP8",
        "FLUX.2-klein-4B-INT8-ConvRot.safetensors",
        4_051_901_768,
    )

    torch.manual_seed(0)
    tiny = diffusers.Flux2Transformer2DModel(
        patch_size = 1,
        in_channels = 16,
        num_layers = 1,
        num_single_layers = 1,
        attention_head_dim = 64,
        num_attention_heads = 8,
        joint_attention_dim = 512,
        timestep_guidance_channels = 256,
        mlp_ratio = 2.0,
    ).to(torch.bfloat16)
    cfg_dir = tmp_path / "base"
    (cfg_dir / "transformer").mkdir(parents = True)
    tiny.save_config(str(cfg_dir / "transformer"))

    spec = NC.native_spec("int8", "flux.2-klein", act_int8 = True)
    filt = tq.make_filter_fn(int(spec["min_features"]), tuple(spec["exclude_name_tokens"]))
    wanted = {name for name, mod in tiny.named_modules() if name and filt(mod, name)}
    assert wanted
    tensors = {}
    for key, val in tiny.state_dict().items():
        fqn, dot, leaf = key.rpartition(".")
        if dot and leaf == "weight" and fqn in wanted:
            tensors[fqn + "._weight_qdata"] = torch.randint(
                -127, 128, tuple(val.shape), dtype = torch.int8
            )
            tensors[fqn + "._weight_scale"] = torch.full(
                (val.shape[0], 1), 0.01, dtype = torch.float32
            )
        else:
            tensors[key] = val.contiguous()
    meta = {
        "scheme": "int8",
        "quant_backend": "torchao",
        "family": "flux.2-klein",
        "component": "transformer",
        "torch_dtype": "bfloat16",
        CR.ROTATION_KEY: CR.CONVROT_KIND,
        CR.ROTATION_GROUP_KEY: 256,
        CR.ROTATION_FQNS_KEY: sorted(wanted),
        "min_features": int(spec["min_features"]),
        "exclude_name_tokens": [t for t in spec["exclude_name_tokens"] if t != "lora_"],
        "base_model_id": FLUX2_KLEIN[0],
    }
    ckpt = tmp_path / "FLUX.2-klein-4B-INT8-ConvRot.safetensors"
    save_file(tensors, str(ckpt), metadata = {"unsloth_metadata": json.dumps(meta)})

    monkeypatch.setattr(PQ, "_resolve_checkpoint_path", lambda *a, **k: str(ckpt))
    loaded = FH.fp16_card_hosted_int8_transformer(
        fam,
        T4,
        diffusers.Flux2Transformer2DModel,
        base = "unsloth/FLUX.2-klein-4B",
        config_source = str(cfg_dir),
    )
    assert loaded is not None
    assert (
        loaded._unsloth_prequant_artifact
        == "prequant:unsloth/FLUX.2-klein-4B-FP8/FLUX.2-klein-4B-INT8-ConvRot.safetensors"
    )
    mods = dict(loaded.named_modules())
    for fqn in wanted:
        mod = mods[fqn]
        assert type(mod).__name__ == "NativeWeightOnlyLinear"
        assert mod.act_int8 is True and mod.rot_group == 256
    assert all(p.dtype is torch.float16 for p in loaded.parameters() if p.is_floating_point())
    assert NH.metadata_refusal(meta, spec, family = "flux.2-klein", component = "transformer") is None

    monkeypatch.setenv("UNSLOTH_FP16_CARD_HOSTED_INT8_FLUX2_KLEIN", "0")
    assert backend._dit_prequant_plan_source(fam, "pipeline", None, kwargs) is None
