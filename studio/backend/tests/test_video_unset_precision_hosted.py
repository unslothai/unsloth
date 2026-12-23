# Copyright 2025-present the Unsloth AI Inc. team. All rights reserved.
# SPDX-License-Identifier: AGPL-3.0-only
"""The Video page omits ``transformer_quant`` for Automatic. The download plan and the first download have to treat that
as auto, as the load does, or the full-size denoiser is downloaded next to the hosted INT8 file the load runs."""

import types

import pytest
import torch

from core.inference import video as V
from core.inference.diffusion_device import DiffusionDeviceTarget
from core.inference.diffusion_memory import DeviceMemory
from core.inference.video_denoiser_prequant import denoiser_prequant_sources
from core.inference.video_families import detect_video_family

from .test_video_backend import (  # noqa: F401 -- fixtures
    _assume_the_restricted_load_is_available,
    fake_runtime,
)
from .test_video_quantised_offload import SUPPORTED, _spoof

GIB = 1024
LTX = "Lightricks/LTX-2.5-Diffusers"
WAN_5B = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
WAN_A14B = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
BASES = [LTX, WAN_A14B, WAN_5B]


@pytest.fixture(autouse = True)
def _nvidia_24gb(monkeypatch):
    """A 24 GB RTX 40 card in a PC with 64 GB of RAM."""
    import core.inference.diffusion_prequant as pq
    import core.inference.diffusion_transformer_quant as tq

    target = DiffusionDeviceTarget(
        device = "cuda",
        dtype = torch.bfloat16,
        backend = "cuda",
        vendor = "nvidia",
        supports_model_cpu_offload = True,
        supports_default_torch_compile = True,
        supports_pinned_transfer = True,
        ordinal = 0,
    )
    memory = DeviceMemory("cuda", "cuda", "discrete_vram", free_mib = 23 * GIB, total_mib = 24 * GIB)
    monkeypatch.setattr(V, "resolve_diffusion_device_target", lambda **_k: target)
    monkeypatch.setattr(V, "snapshot_device_memory", lambda _t: memory, raising = False)
    monkeypatch.setattr(V, "settled_snapshot_device_memory", lambda _t: memory)
    monkeypatch.setattr(V, "_pipeline_device_mib", lambda pipe, ordinal = None: 0)
    monkeypatch.setattr(V, "_assert_pick_is_not_speech", lambda *a, **k: None)
    monkeypatch.setattr(V, "te_bf16_auto_can_fetch", lambda _offline: False)
    monkeypatch.setattr(
        "core.inference.diffusion_component_sizes.video_components_gb",
        lambda fam, base, **kw: tuple(fam.bf16_components_gb),
    )
    monkeypatch.setattr(
        "core.inference.diffusion_memory._pin_budget_mib", lambda pageable = False: 60 * GIB
    )
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    for name in ("_capability", "_target_capability"):
        monkeypatch.setattr(tq, name, lambda *_a, **_k: (8, 9))
    monkeypatch.setattr(tq, "_scheme_supported", lambda s, *_a, **_k: s in ("fp8", "int8"))
    for module in (tq, V):
        monkeypatch.setattr(module, "dense_transformer_supported", lambda _t: True)
    monkeypatch.setattr(pq, "restricted_prequant_load_supported", lambda *_a, **_k: True)
    monkeypatch.setattr(
        "core.inference.video_denoiser_prequant.hosted_denoiser_refused", lambda *a, **k: False
    )
    monkeypatch.setattr(V.VideoBackend, "_denoiser_prequant_verified", _covered)


def _covered(self, fam, scheme, base, h3_task, hf_token, **kw):
    return self._denoiser_prequant_covered(
        fam, scheme, base, h3_task, kind = kw.get("kind", "pipeline"), hf_token = hf_token
    )


def _load(monkeypatch, base, **request):
    """What ``_run_load`` downloads for the denoiser: (full-size shards?, hosted schemes, kwargs of the load)."""
    b = V.VideoBackend()
    b._load_token = 7
    pulled, hosted, seen = [], [], []
    monkeypatch.setattr(b, "_estimate_download_bytes", lambda *_a, **_k: None)
    monkeypatch.setattr(b, "_predownload_base", lambda *_a, **k: pulled.append(k) and None)
    monkeypatch.setattr(
        b, "_fetch_denoiser_prequant", lambda sources, *_a, **k: hosted.append(k.get("scheme"))
    )
    monkeypatch.setattr(b, "load_pipeline", lambda **kw: seen.append(kw))
    b._run_load(repo_id = base, model_kind = "pipeline", _load_token = 7, **request)
    assert len(pulled) == len(seen) == 1, getattr(b._loading, "error", None)
    return not pulled[0]["skip_transformer_weights"], hosted, seen[0]


def _plan(monkeypatch, base, **request):
    """Denoiser weight files the download plan names."""
    from core.inference.diffusion import DiffusionBackend

    fam = detect_video_family(base)
    dense = ["transformer/diffusion_pytorch_model-00001-of-00001.safetensors"]
    if fam.is_moe:
        dense.append("transformer_2/diffusion_pytorch_model-00001-of-00001.safetensors")
    hosted = {
        s.filename: scheme
        for scheme in ("int8", "fp8")
        for s in (denoiser_prequant_sources(fam, scheme, base) or {}).values()
    }
    files = [*dense, *hosted, "model_index.json", "transformer/config.json", "vae/config.json"]
    files.append("text_encoder/model.safetensors")

    class _Hub:
        token = None

        def model_info(self, repo, **_kwargs):
            return types.SimpleNamespace(
                sha = "0" * 40,
                siblings = [types.SimpleNamespace(rfilename = f, size = 1000, lfs = None) for f in files],
            )

    monkeypatch.setattr("huggingface_hub.HfApi", lambda *a, **k: _Hub())
    monkeypatch.setattr(
        DiffusionBackend, "_hub_file_is_cached", staticmethod(lambda *a, **k: False)
    )
    plan = V.VideoBackend().download_plan(base, model_kind = "pipeline", gpu_ordinal = 0, **request)
    names = {f for entry in plan["entries"] for f in entry["files"]}
    return names & set(dense), {hosted[f] for f in names & set(hosted)}


@pytest.mark.parametrize(
    "request_", [{}, {"transformer_quant": None}, {"transformer_quant": "auto"}]
)
@pytest.mark.parametrize("base", BASES)
def test_the_plan_names_only_the_hosted_int8_file(monkeypatch, base, request_):
    assert _plan(monkeypatch, base, **request_) == (set(), {"int8"})


@pytest.mark.parametrize(
    "request_", [{}, {"transformer_quant": None}, {"transformer_quant": "auto"}]
)
@pytest.mark.parametrize("base", BASES)
def test_the_load_downloads_only_the_hosted_int8_file(monkeypatch, base, request_):
    dense, hosted, _ = _load(monkeypatch, base, **request_)
    assert (dense, hosted) == (False, ["int8"])


@pytest.mark.parametrize("base", BASES)
@pytest.mark.parametrize(
    "request_",
    [
        {"transformer_quant": "off"},
        {"transformer_quant": "none"},
        {"speed_mode": "off"},  # bit-exact: Automatic stays full size
        {"transformer_quant": "auto", "speed_mode": "off"},
    ],
)
def test_full_size_requests_stay_full_size(monkeypatch, base, request_):
    assert _plan(monkeypatch, base, **request_)[1] == set()
    dense, hosted, _ = _load(monkeypatch, base, **request_)
    assert (dense, hosted) == (True, [])


@pytest.mark.parametrize("base", BASES)
@pytest.mark.parametrize("scheme", ["int8", "fp8"])
def test_a_chosen_precision_is_passed_on_as_chosen(monkeypatch, base, scheme):
    asked = []
    real = V.select_transformer_quant_scheme
    monkeypatch.setattr(
        V, "select_transformer_quant_scheme", lambda t, r, **k: asked.append(r) or real(t, r, **k)
    )
    _, _, kwargs = _load(monkeypatch, base, transformer_quant = scheme, speed_mode = "off")
    assert kwargs["transformer_quant"] == scheme
    assert asked and set(asked) == {scheme}


def test_the_request_itself_stays_unset(monkeypatch):
    """The status shows Automatic, not a precision the user never picked."""
    for base in BASES:
        assert _load(monkeypatch, base)[2].get("transformer_quant") is None


def test_an_unset_load_that_already_holds_bf16_keeps_it(monkeypatch):
    """Wan 2.2 5B on a card that holds the full-size model: Automatic keeps bf16."""
    memory = DeviceMemory("cuda", "cuda", "discrete_vram", free_mib = 94 * GIB, total_mib = 96 * GIB)
    monkeypatch.setattr(V, "settled_snapshot_device_memory", lambda _t: memory)
    for request_ in ({}, {"transformer_quant": "auto"}):
        assert _plan(monkeypatch, WAN_5B, **request_)[1] == set()
        assert _load(monkeypatch, WAN_5B, **request_)[:2] == (True, [])


@pytest.mark.parametrize("request_", [{}, {"transformer_quant": "auto"}])
@pytest.mark.parametrize("base", BASES)
def test_a_plan_made_during_training_never_touches_the_gpu(monkeypatch, base, request_):
    import core.inference.diffusion_transformer_quant as tq

    def _touched(*_a, **_k):
        touched.append(1)
        raise AssertionError("probed the training card")

    touched = []
    monkeypatch.setattr(tq, "_scheme_supported", _touched)
    monkeypatch.setattr(V, "snapshot_device_memory", _touched)
    monkeypatch.setattr(V, "settled_snapshot_device_memory", _touched)
    full, hosted = _plan(monkeypatch, base, allow_device_probe = False, **request_)
    assert full and not hosted and not touched


@pytest.mark.parametrize("mode", ["off", "always"])
@pytest.mark.parametrize("resident", ["chat", "image"])
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("base", BASES)
def test_a_plan_made_beside_a_loaded_model(monkeypatch, base, training, resident, mode):
    """18 GB of the card are held by a model the load unloads first ("off") or keeps ("always")."""
    from core.inference import gpu_arbiter
    from core.inference.llama_cpp import LlamaCppBackend

    memory = DeviceMemory("cuda", "cuda", "discrete_vram", free_mib = 5 * GIB, total_mib = 24 * GIB)
    reads = []
    for name in ("snapshot_device_memory", "settled_snapshot_device_memory"):
        monkeypatch.setattr(V, name, lambda _t: reads.append(1) or memory)
    monkeypatch.setattr("utils.multi_model_settings.get_multi_model_mode", lambda: mode)
    monkeypatch.setattr(gpu_arbiter, "physical_gpu_ids", frozenset)
    if resident == "chat":
        monkeypatch.setattr(LlamaCppBackend, "gpu_footprint_gb", lambda self: {0: 18.0})
    else:
        pipe = object()
        engine = types.SimpleNamespace(_state = types.SimpleNamespace(pipe = pipe))
        monkeypatch.setattr("core.inference.media_keepwarm.engine_if_imported", lambda _o: engine)
        monkeypatch.setattr(
            V, "_pipeline_device_mib", lambda p, ordinal = None: 18 * GIB if p is pipe else 0
        )
    full, hosted = _plan(monkeypatch, base, allow_device_probe = not training)
    if training:
        assert full and not hosted and not reads
    elif base == WAN_5B and mode == "always":
        # Offloaded beside the kept model, where Wan 2.2 5B needs the full-size files.
        assert full and not hosted
    else:
        assert (full, hosted) == (set(), {"int8"})


def test_a_lora_still_gets_the_full_size_denoiser(monkeypatch):
    monkeypatch.setattr(V.video_lora, "load_refusal", lambda *a, **k: None)
    dense, hosted, _ = _load(monkeypatch, LTX, loras = [{"id": "a", "weight": 1.0}])
    assert (dense, hosted) == (True, [])


def test_an_offline_load_without_the_hosted_file_reads_the_full_size_one(monkeypatch):
    monkeypatch.setattr(V.VideoBackend, "_denoiser_prequant_verified", lambda *a, **k: False)
    dense, hosted, kwargs = _load(monkeypatch, LTX, local_files_only = True)
    assert (dense, hosted) == (True, [])
    assert kwargs["_video_native_hosted_planned"] is None


@pytest.mark.parametrize(
    "gib, cap", [(12, (8, 9)), (16, (12, 0)), (24, (8, 9)), (48, (8, 9)), (80, (8, 0))]
)
@pytest.mark.parametrize("base", BASES)
def test_the_load_opens_what_was_ordered(monkeypatch, fake_runtime, base, gib, cap):  # noqa: F811
    """The whole default load on each card: no weights are downloaded for nothing and none are missing."""
    import diffusers

    import core.inference.diffusion_small_host as small_host

    monkeypatch.setitem(SUPPORTED, (8, 0), {"int8"})
    spy = _spoof(monkeypatch, tier_gib = gib, cap = cap)
    monkeypatch.setattr(small_host, "host_ram_mib", lambda: (64 * GIB, 60 * GIB))
    fam, opened = detect_video_family(base), {"full": False, "hosted": False}
    monkeypatch.setattr(V, "_read_native_quant_from_cache", lambda *a, **k: {})

    def _hosted(_fam, spec, **_kw):
        if not spec or spec["scheme"] != "int8" or not spec["act_int8"]:
            return {}
        opened["hosted"] = True
        return {c: object() for c in V._planned_denoiser_components(fam, "pipeline")}

    monkeypatch.setattr(V, "_read_native_quant_from_hosted", _hosted)
    pipeline = diffusers.LTX2Pipeline if base == LTX else diffusers.WanPipeline
    assemble = pipeline.from_pretrained

    def _assemble(source, **kwargs):
        opened["full"] = kwargs.get("transformer") is None
        return assemble(source, **kwargs)

    monkeypatch.setattr(pipeline, "from_pretrained", _assemble)
    full, hosted, kwargs = _load(monkeypatch, base)
    V.VideoBackend().load_pipeline(**{k: v for k, v in kwargs.items() if k != "_load_token"})
    opened["hosted"] = opened["hosted"] or bool(spy.seeded)
    assert opened == {"full": full, "hosted": hosted == ["int8"]}
    # An offloaded Wan 2.2 5B cannot run from its hosted file, and a card that holds bf16 keeps it.
    assert full is (base == WAN_5B and gib != 24)
