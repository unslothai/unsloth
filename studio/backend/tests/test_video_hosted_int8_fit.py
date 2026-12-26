# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An explicit int8 LTX-2.5 load on ROCm RDNA that reads the hosted INT8 ConvRot DiT as native W8A8 Linears:

* the source check that commits the hosted file in place of the dense shards does not need torchao (the Windows ROCm
  torchao stub cannot deserialize a torchao checkpoint, but this read never uses torchao);
* the memory plan, and so the unified-memory guard, prices that file instead of the dense bf16 DiT.

Dense loads, AUTO, CUDA, pickle families and the kill switch keep the previous answers."""

from __future__ import annotations

import inspect
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from core.inference import diffusion_native_hosted as NH  # noqa: E402
from core.inference import diffusion_prequant as PQ  # noqa: E402
from core.inference import diffusion_transformer_quant as tq  # noqa: E402
from core.inference import rocm_bf16  # noqa: E402
from core.inference import video as V  # noqa: E402
from core.inference.diffusion_device import DiffusionDeviceTarget  # noqa: E402
from core.inference.diffusion_memory import (  # noqa: E402
    DeviceMemory,
    plan_diffusion_memory,
    unified_memory_shortfall_message,
)
from core.inference.video_families import detect_video_family  # noqa: E402

LTX = ("Lightricks/LTX-2.5-Diffusers", "ltx-2.5")
WAN = ("Wan-AI/Wan2.2-T2V-A14B-Diffusers", "wan2.2-t2v-a14b")
CONVROT = "LTX-2.5-INT8-ConvRot.safetensors"
GPU_BF16 = types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16, ordinal = 0)
ENVS = (
    V.VIDEO_HOSTED_INT8_FIT_ENV,
    tq.ROCM_VIDEO_HOSTED_INT8_ENV,
    NH.NATIVE_HOSTED_ENV,
    "UNSLOTH_NATIVE_INT8_ACT",
    "UNSLOTH_NATIVE_INT8_ROT",
    tq.INT8_CONVROT_ENV,
)


def _fam(pair = LTX):
    fam = detect_video_family(pair[0], override = pair[1])
    assert fam is not None
    return fam


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for env in ENVS:
        monkeypatch.delenv(env, raising = False)


def _host(monkeypatch, *, rocm: bool):
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: rocm)
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda ordinal = None: True)
    monkeypatch.setattr(tq, "_rdna_compile_tier_proven", lambda target: True)
    # the measured RDNA arch (rdna_explicit_w8a8_reason reads the target card's gfx arch)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: "gfx1151")


# ---------------------------------------------------------------------------------------------------------------------
# Source check: the native hosted read needs no torchao.


@pytest.mark.parametrize(
    "pair, scheme, expect",
    [
        (LTX, "int8", True),
        (LTX, "fp8", False),
        (LTX, "auto", False),
        (LTX, None, False),
        (WAN, "int8", False),
    ],
)
def test_native_hosted_read_needs_no_torchao_only_for_convrot_safetensors(pair, scheme, expect):
    # Wan A14B's hosted int8 file is a torchao pickle: reading it needs a real torchao.
    assert V._video_native_hosted_reads_without_torchao(_fam(pair), scheme) is expect


@pytest.mark.parametrize(
    "env, value", [(V.VIDEO_HOSTED_INT8_FIT_ENV, "0"), (NH.NATIVE_HOSTED_ENV, "0")]
)
def test_native_hosted_torchao_free_kill_switches(monkeypatch, env, value):
    monkeypatch.setenv(env, value)
    assert V._video_native_hosted_reads_without_torchao(_fam(), "int8") is False


class _Sibling:
    def __init__(self, name, size):
        self.rfilename = name
        self.size = size


class _Api:
    token = None

    def __init__(self, names):
        self._names = names

    def model_info(
        self,
        repo,
        files_metadata = True,
    ):
        return types.SimpleNamespace(siblings = [_Sibling(n, 25_110_000_000) for n in self._names])


def _verified(
    monkeypatch,
    *,
    native_hosted,
    torchao,
    hub_names = (CONVROT,),
    local = False,
):
    """``_denoiser_prequant_verified`` for LTX-2.5 int8 with torchao readable or not (the Windows ROCm stub)."""
    seen = {}
    monkeypatch.setattr(
        V.VideoBackend, "_denoiser_prequant_covered", staticmethod(lambda *a, **k: True)
    )
    monkeypatch.setattr(
        PQ, "restricted_prequant_load_supported", lambda scheme = None, filename = None: torchao
    )
    real_hub = V.VideoBackend._denoiser_prequant_hub_files

    def _hub(
        fam,
        quant,
        base,
        api,
        h3_task = None,
        readable = None,
        **_,
    ):
        seen["readable"] = readable
        return real_hub(fam, quant, base, _Api(hub_names), h3_task, readable = readable)

    monkeypatch.setattr(V.VideoBackend, "_denoiser_prequant_hub_files", staticmethod(_hub))

    def _cached(
        fam,
        quant,
        base,
        h3_task = None,
        online = None,
        hf_token = None,
        readable = None,
        **_,
    ):
        seen["readable"] = readable
        return "unsloth/LTX-2.5-FP8"

    monkeypatch.setattr(V.VideoBackend, "_denoiser_prequant_cached_repo", staticmethod(_cached))
    monkeypatch.setattr(PQ, "hosted_prequant_refusal", lambda *a, **k: None)
    backend = V.VideoBackend.__new__(V.VideoBackend)
    ok = backend._denoiser_prequant_verified(
        _fam(),
        "int8",
        LTX[0],
        None,
        None,
        local_files_only = local,
        native_hosted = native_hosted,
    )
    return ok, seen.get("readable")


def test_stubbed_torchao_still_commits_the_native_hosted_convrot_file(monkeypatch):
    ok, readable = _verified(monkeypatch, native_hosted = True, torchao = False)
    assert ok is True
    # Only the safetensors file the native read opens counts; a torchao pickle twin never does.
    assert readable is not None and readable(CONVROT) and not readable("LTX-2.5-INT8.pt")


def test_stubbed_torchao_offline_uses_the_same_safetensors_filter(monkeypatch):
    ok, readable = _verified(monkeypatch, native_hosted = True, torchao = False, local = True)
    assert ok is True and readable is not None and not readable("transformer_int8.pt")


def test_stubbed_torchao_with_only_a_pickle_hosted_keeps_the_dense_shards(monkeypatch):
    ok, _ = _verified(
        monkeypatch, native_hosted = True, torchao = False, hub_names = ("LTX-2.5-INT8.pt",)
    )
    assert ok is False


def test_stubbed_torchao_seed_check_is_unchanged(monkeypatch):
    ok, _ = _verified(monkeypatch, native_hosted = False, torchao = False)
    assert ok is False


def test_stubbed_torchao_kill_switch_restores_the_refusal(monkeypatch):
    monkeypatch.setenv(V.VIDEO_HOSTED_INT8_FIT_ENV, "0")
    ok, _ = _verified(monkeypatch, native_hosted = True, torchao = False)
    assert ok is False


PLAIN = "LTX-2.5-INT8.safetensors"


def test_stubbed_torchao_never_commits_the_unrotated_safetensors_file(monkeypatch):
    """The native read refuses the unrotated LTX-2.5-INT8.safetensors (activation rotation None), so with no torchao it
    cannot load either: it must not drop the dense shards for it (it did, staging 25 GB before the dense re-plan)."""
    ok, readable = _verified(monkeypatch, native_hosted = True, torchao = False, hub_names = (PLAIN,))
    assert ok is False


def test_stubbed_torchao_commits_the_convrot_file_beside_the_unrotated_one(monkeypatch):
    ok, readable = _verified(
        monkeypatch, native_hosted = True, torchao = False, hub_names = (PLAIN, CONVROT)
    )
    assert ok is True and readable(CONVROT) and not readable(PLAIN)


def test_convrot_off_takes_the_hosted_int8_read_off_rocm(monkeypatch):
    """UNSLOTH_DIFFUSION_INT8_CONVROT=0 resolves the unrotated hosted file: neither the native read nor its torchao-free
    commit applies, so the load keeps the dense shards and the runtime build, as before the hosted route."""
    _host(monkeypatch, rocm = True)
    monkeypatch.setattr(
        tq, "_rdna_explicit_w8a8_arch_measured", lambda target, family = None: True, raising = False
    )
    assert V._video_rocm_hosted_scheme(_fam(), "int8", GPU_BF16) == "int8"
    assert V._video_native_hosted_reads_without_torchao(_fam(), "int8") is True
    monkeypatch.setenv(tq.INT8_CONVROT_ENV, "0")
    assert V._video_rocm_hosted_scheme(_fam(), "int8", GPU_BF16) is None
    assert V._video_native_hosted_reads_without_torchao(_fam(), "int8") is False
    assert _dit_gb() is None
    ok, _ = _verified(monkeypatch, native_hosted = True, torchao = False, hub_names = (PLAIN,))
    assert ok is False


def test_real_torchao_keeps_the_existing_filter(monkeypatch):
    ok, readable = _verified(monkeypatch, native_hosted = True, torchao = True)
    assert ok is True and readable is None


# ---------------------------------------------------------------------------------------------------------------------
# Pricing: the planned hosted read is priced at the hosted int8 file.


def _dit_gb(**overrides):
    kwargs = dict(
        target = GPU_BF16,
        transformer_quant = "int8",
        kind = "pipeline",
        native_hosted_planned = "int8",
        source_dir = None,
    )
    kwargs.update(overrides)
    return V._video_hosted_read_dit_gb(_fam(kwargs.pop("pair", LTX)), **kwargs)


def test_rocm_explicit_int8_hosted_read_is_priced_at_the_file(monkeypatch):
    _host(monkeypatch, rocm = True)
    assert _dit_gb() == pytest.approx(25.11)


@pytest.mark.parametrize(
    "overrides",
    [
        {"native_hosted_planned": None},  # dense shards staged: dense price
        {"transformer_quant": "auto"},
        {"transformer_quant": None},
        {"transformer_quant": "fp8"},
        {"kind": "gguf"},
        {"pair": WAN},
    ],
)
def test_everything_else_keeps_the_dense_price(monkeypatch, overrides):
    _host(monkeypatch, rocm = True)
    assert _dit_gb(**overrides) is None


def test_cuda_keeps_the_dense_price(monkeypatch):
    _host(monkeypatch, rocm = False)
    assert _dit_gb() is None


@pytest.mark.parametrize(
    "env", [V.VIDEO_HOSTED_INT8_FIT_ENV, tq.ROCM_VIDEO_HOSTED_INT8_ENV, "UNSLOTH_NATIVE_INT8_ACT"]
)
def test_pricing_kill_switches(monkeypatch, env):
    _host(monkeypatch, rocm = True)
    monkeypatch.setenv(env, "0")
    assert _dit_gb() is None


def test_a_stored_precision_checkpoint_keeps_the_dense_price(monkeypatch):
    _host(monkeypatch, rocm = True)
    monkeypatch.setattr(V, "stored_denoiser_precision", lambda source: "fp8")
    assert _dit_gb(source_dir = "C:/models/ltx") is None


def test_load_pipeline_prices_the_hosted_read_and_reguards_a_miss():
    src = inspect.getsource(V.VideoBackend.load_pipeline)
    assert "denoiser_gb = hosted_read_dit_gb" in src
    assert "_video_hosted_read_dit_gb(" in src
    # A hosted miss (no read, or a read discarded as the wrong build) re-plans dense and re-runs the guard first.
    assert src.count("_reprice_dense_after_hosted_miss(") == 3
    begin = inspect.getsource(V.VideoBackend)
    assert "native_hosted = True," in begin


# ---------------------------------------------------------------------------------------------------------------------
# The guard arithmetic on the failing Windows gfx1151 host (77 GB free reported, 61 GB usable).

MIB_PER_GB = 1000.0**3 / (1024.0 * 1024.0)
GIB = 1024


def _ltx25_plan(memory, dit_gb):
    from core.inference.video_ltx25 import LTX25_WORKER_RESIDENT_GB

    fam = _fam()
    dit, te, vae = fam.bf16_components_gb
    companions = te + vae + LTX25_WORKER_RESIDENT_GB
    return plan_diffusion_memory(
        target = DiffusionDeviceTarget(
            device = "cuda",
            dtype = torch.bfloat16,
            backend = "cuda",
            vendor = "amd",
            supports_model_cpu_offload = True,
            supports_default_torch_compile = True,
            supports_pinned_transfer = True,
        ),
        device_memory = memory,
        model_dense_mib = int((dit_gb + companions) * MIB_PER_GB),
        runtime_headroom_mib = 4 * GIB,
        companion_dense_mib = int(companions * MIB_PER_GB),
        text_encoder_dense_mib = int(te * MIB_PER_GB),
    )


def test_windows_gfx1151_dense_is_refused_and_the_hosted_int8_dit_fits():
    # 80 GB total / 77 GB free reproduces the refusal's "only about 61 GB is usable".
    memory = DeviceMemory("cuda", "cuda", "unified_memory", free_mib = 77 * GIB, total_mib = 80 * GIB)
    dense = _ltx25_plan(memory, _fam().bf16_components_gb[0])
    hosted = _ltx25_plan(memory, 25.11)
    assert round(dense.estimates["safe_device_budget_mib"] / GIB) == 61
    assert "needs about 73 GB" in unified_memory_shortfall_message(dense, family = "ltx-2.5")
    assert unified_memory_shortfall_message(dense, family = "ltx-2.5") is not None
    assert unified_memory_shortfall_message(hosted, family = "ltx-2.5") is None


# ---------------------------------------------------------------------------------------------------------------------
# Auto on that host: the refusal had no offload to fall back on, although the hosted int8 DiT fits.


def _unified_host(
    monkeypatch,
    *,
    free_gib = 77,
    total_gib = 80,
    kind = "unified_memory",
    int8_first = False,
):
    """``int8_first``: whether this chip is in the table of those where int8 is measured faster than bf16."""
    _host(monkeypatch, rocm = True)
    if not int8_first:
        monkeypatch.setitem(V.VIDEO_UNIFIED_INT8_FIRST, "ltx-2.5", frozenset())
    monkeypatch.setattr(sys, "platform", "linux" if int8_first else sys.platform)
    monkeypatch.setattr("huggingface_hub.HfApi", lambda *_a, **_k: _Api([CONVROT]))
    monkeypatch.setattr(
        "core.inference.video_denoiser_prequant.hosted_denoiser_refused", lambda *_a, **_k: False
    )
    target = DiffusionDeviceTarget(
        device = "cuda",
        dtype = torch.bfloat16,
        backend = "cuda",
        vendor = "amd",
        supports_model_cpu_offload = True,
        supports_default_torch_compile = True,
        supports_pinned_transfer = True,
    )
    memory = DeviceMemory("cuda", "cuda", kind, free_mib = free_gib * GIB, total_mib = total_gib * GIB)
    monkeypatch.setattr(V, "resolve_diffusion_device_target", lambda **_k: target)
    monkeypatch.setattr(V, "snapshot_device_memory", lambda _target: memory, raising = False)
    monkeypatch.setattr(V, "settled_snapshot_device_memory", lambda _target: memory)
    monkeypatch.setattr(V, "_pipeline_device_mib", lambda pipe, ordinal = None: 0)
    monkeypatch.setattr(V, "_assert_pick_is_not_speech", lambda *a, **k: None)
    monkeypatch.setattr(V, "te_bf16_auto_can_fetch", lambda _offline: False)
    monkeypatch.setattr(
        "core.inference.diffusion_component_sizes.video_components_gb",
        lambda fam, base, **kw: tuple(fam.bf16_components_gb),
    )


def _planned_quant(
    monkeypatch,
    requested = None,
    speed_mode = None,
    repo_id = LTX[0],
    **load,
):
    """The transformer_quant ``_run_load`` hands its download planner (and so the prefetch and the load)."""
    seen = []

    class _Stop(Exception):
        pass

    def _planner(self, fam, **kw):
        seen.append(kw["transformer_quant"])
        raise _Stop

    monkeypatch.setattr(V.VideoBackend, "_video_planned_auto_denoiser_scheme", _planner)
    V.VideoBackend()._run_load(
        repo_id = repo_id,
        family_override = LTX[1],
        model_kind = "pipeline",
        transformer_quant = requested,
        speed_mode = speed_mode,
        _load_token = 7,
        **load,
    )
    assert len(seen) == 1
    return seen[0]


@pytest.mark.parametrize("requested", [None, "auto"])
def test_auto_takes_the_hosted_int8_dit_where_unified_memory_refuses_bf16(monkeypatch, requested):
    _unified_host(monkeypatch)
    assert _planned_quant(monkeypatch, requested) == "int8"


@pytest.mark.parametrize("int8_first", [False, True])  # Windows, Linux
@pytest.mark.parametrize("held_gib", [0, 10])  # by other programs
@pytest.mark.parametrize("largest", [False, True])
def test_the_row_for_shared_memory_loads_int8_at_both_its_ends(
    monkeypatch, int8_first, held_gib, largest
):
    from core.inference.media_fit_rows import _INT8_POOL_MAX, _LTX25, _RADEON_SHARED

    monkeypatch.setattr(  # the hosted int8 text encoder, as after the load's own look at the Hub
        "core.inference.diffusion_te_prequant.te_prequant_sources_confirmed", lambda _sources: True
    )
    pool = _RADEON_SHARED["gfx1151"][_LTX25]
    if largest:
        pool = 120 if int8_first else _INT8_POOL_MAX[_LTX25]
    _unified_host(monkeypatch, free_gib = pool - held_gib, total_gib = pool, int8_first = int8_first)
    assert _planned_quant(monkeypatch) == "int8"


@pytest.mark.parametrize(
    "host, requested, speed_mode",
    [
        ({"free_gib": 118, "total_gib": 120}, None, None),  # bf16 fits
        (
            {"free_gib": 30, "total_gib": 80},
            None,
            None,
        ),  # int8 does not fit either: the guard answers
        ({"kind": "discrete_vram"}, None, None),  # offload is the fallback there
        ({}, "off", None),
        ({}, "fp8", None),
        ({}, None, "off"),  # Speed "off" is dense and bit-exact
    ],
)
def test_other_loads_keep_their_request(monkeypatch, host, requested, speed_mode):
    _unified_host(monkeypatch, **host)
    assert _planned_quant(monkeypatch, requested, speed_mode) == requested


@pytest.mark.parametrize("requested", [None, "int8"])
def test_the_load_is_told_who_picked_int8(monkeypatch, requested):
    _unified_host(monkeypatch)
    b, seen = V.VideoBackend(), []
    for name in ("_predownload_base", "_estimate_download_bytes", "_fetch_denoiser_prequant"):
        monkeypatch.setattr(b, name, lambda *_a, **_k: None)
    monkeypatch.setattr(b, "load_pipeline", lambda **kw: seen.append(kw))
    b._load_token = 7
    b._run_load(
        repo_id = LTX[0],
        family_override = LTX[1],
        model_kind = "pipeline",
        transformer_quant = requested,
        _load_token = 7,
    )
    assert [(kw["transformer_quant"], kw.get("_int8_auto", False)) for kw in seen] == [
        ("int8", requested is None)
    ]


def test_auto_keeps_bf16_off_rocm_under_load_anyway_and_with_the_kill_switch(monkeypatch):
    from core.inference.diffusion_memory import UNIFIED_OVERSIZE_ENV

    _unified_host(monkeypatch)
    with monkeypatch.context() as m:
        m.setenv(UNIFIED_OVERSIZE_ENV, "1")
        assert _planned_quant(m) is None
    with monkeypatch.context() as m:
        m.setenv(V.VIDEO_UNIFIED_AUTO_INT8_ENV, "0")
        assert _planned_quant(m) is None
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    assert _planned_quant(monkeypatch) is None


def test_auto_keeps_bf16_when_the_last_load_is_still_giving_memory_back(monkeypatch):
    _unified_host(monkeypatch)
    settled = DeviceMemory(
        "cuda", "cuda", "unified_memory", free_mib = 118 * GIB, total_mib = 120 * GIB
    )
    monkeypatch.setattr(V, "settled_snapshot_device_memory", lambda _target: settled)
    assert _planned_quant(monkeypatch) is None


def test_auto_never_settles_the_card_when_bf16_fits(monkeypatch):
    _unified_host(monkeypatch, free_gib = 118, total_gib = 120)

    def _settle(_target):
        raise AssertionError("a settle can sleep")

    monkeypatch.setattr(V, "settled_snapshot_device_memory", _settle)
    seen = []
    monkeypatch.setattr(V.logger, "debug", lambda msg, *a: seen.append(msg))
    assert _planned_quant(monkeypatch) is None
    assert not [m for m in seen if "unified auto int8 check skipped" in m]


# ---------------------------------------------------------------------------------------------------------------------
# /video/download-plan stages files before the load runs, so it has to make the same choice.

DENSE = "transformer/diffusion_pytorch_model-00001-of-00002.safetensors"
_LTX_FILES = [
    (CONVROT, 25_000_000_000),
    ("model_index.json", 1000),
    ("transformer/config.json", 1000),
    ("transformer/diffusion_pytorch_model.safetensors.index.json", 1000),
    (DENSE, 20_000_000_000),
    ("transformer/diffusion_pytorch_model-00002-of-00002.safetensors", 20_000_000_000),
    ("text_encoder/config.json", 1000),
    ("text_encoder/model.safetensors", 25_000_000_000),
    ("vae/config.json", 1000),
    ("vae/diffusion_pytorch_model.safetensors", 2_000_000_000),
    ("scheduler/scheduler_config.json", 1000),
    ("tokenizer/tokenizer.json", 1000),
]


def _staged(monkeypatch, **request):
    """Files the /video/download-plan route asks the frontend to download."""
    import asyncio

    from core.inference.diffusion import DiffusionBackend
    from models.inference import VideoLoadRequest
    from routes import inference as inference_routes
    from routes import video as video_routes

    class _Hub:
        token = None

        def model_info(self, repo, **_kwargs):
            return types.SimpleNamespace(sha = "0" * 40, siblings = [_Sibling(*f) for f in _LTX_FILES])

    async def _as_is(request, *_args, **_kwargs):
        return request, None

    async def _card(*_args, **_kwargs):
        return 0

    monkeypatch.setattr("huggingface_hub.HfApi", lambda *a, **k: _Hub())
    monkeypatch.setattr(
        DiffusionBackend, "_hub_file_is_cached", staticmethod(lambda *a, **k: False)
    )
    monkeypatch.setattr(
        "core.inference.video_denoiser_prequant.hosted_denoiser_refused", lambda *a, **k: False
    )
    monkeypatch.setattr(inference_routes, "_route_nvfp4_request", _as_is)
    monkeypatch.setattr(video_routes, "_selected_gpu_ordinal", _card)
    monkeypatch.setattr(video_routes, "_training_is_active", lambda: False)
    monkeypatch.setattr(V, "assert_video_precision_available", lambda *a, **k: None)
    monkeypatch.setattr(V, "get_video_backend", V.VideoBackend)
    plan = asyncio.run(
        video_routes.video_download_plan(
            VideoLoadRequest(
                model_path = LTX[0], family_override = LTX[1], model_kind = "pipeline", **request
            ),
            current_subject = "u",
        )
    )
    assert not plan.plan_failed
    return {name for entry in plan.entries for name in entry.files}


def test_the_download_plan_stages_the_hosted_int8_dit_for_auto_there(monkeypatch):
    _unified_host(monkeypatch)
    auto = _staged(monkeypatch)
    assert CONVROT in auto and "transformer/config.json" in auto
    assert not [f for f in auto if f.startswith("transformer/") and f.endswith(".safetensors")]
    assert auto == _staged(monkeypatch, transformer_quant = "int8")


@pytest.mark.parametrize(
    "host, request_fields",
    [
        ({"free_gib": 118, "total_gib": 120}, {}),  # bf16 fits
        ({"kind": "discrete_vram"}, {}),
        ({}, {"transformer_quant": "off"}),
        ({}, {"allow_oversized_load": True}),  # "Load anyway" loads bf16
    ],
)
def test_the_download_plan_keeps_the_dense_dit_for_other_loads(monkeypatch, host, request_fields):
    _unified_host(monkeypatch, **host)
    staged = _staged(monkeypatch, **request_fields)
    assert DENSE in staged and CONVROT not in staged


@pytest.mark.parametrize(
    "free_gib, total_gib, mode, staged_int8",
    [
        (85, 120, "off", False),  # Linux Strix Halo: bf16 fits once the load unloads the chat model
        (85, 120, "fit", False),
        (85, 120, "always", True),  # the chat model stays loaded
        (47, 80, "off", True),  # Windows: only int8 fits, and only then
    ],
)
@pytest.mark.parametrize("resident", ["chat", "image", "unpriced image"])
def test_the_download_plan_counts_the_models_the_load_unloads(
    monkeypatch, free_gib, total_gib, mode, staged_int8, resident
):
    from core.inference.llama_cpp import LlamaCppBackend

    _unified_host(monkeypatch, free_gib = free_gib, total_gib = total_gib)
    held = 30 * GIB
    if resident == "chat":
        monkeypatch.setattr(LlamaCppBackend, "resident_memory_mib", lambda self: held)
    elif resident == "unpriced image":
        # One model at a time, the default: the arbiter keeps no price of a loaded image model.
        _loaded_image(monkeypatch, held)
    else:
        monkeypatch.setattr("core.inference.gpu_residency.media_owner_held_mib", lambda _o: held)
    monkeypatch.setattr("utils.multi_model_settings.get_multi_model_mode", lambda: mode)
    assert (CONVROT in _staged(monkeypatch)) is staged_int8


def _loaded_image(monkeypatch, held_mib):
    pipe = object()
    engine = types.SimpleNamespace(_state = types.SimpleNamespace(pipe = pipe))
    monkeypatch.setattr("core.inference.media_keepwarm.engine_if_imported", lambda _owner: engine)
    monkeypatch.setattr(
        V, "_pipeline_device_mib", lambda p, ordinal = None: held_mib if p is pipe else 0
    )


@pytest.mark.parametrize(
    "chat_gb, image_gib, mode, expect",
    [
        ({}, 0, "off", "declined"),  # 12 GiB free without anything to unload
        ({0: 12.0}, 0, "off", None),
        ({}, 12, "off", None),
        ({0: 12.0}, 12, "always", "declined"),  # both stay loaded
        ({1: 12.0}, 0, "off", "declined"),  # a chat model on the other card
        (None, 0, "off", "declined"),  # a chat model in RAM
    ],
)
def test_a_24_gb_card_plans_for_the_room_the_unload_leaves(
    monkeypatch, chat_gb, image_gib, mode, expect
):
    """Wan 2.2 5B on auto keeps its bf16 denoiser (None) when the whole card is free."""
    from core.inference import gpu_arbiter
    from core.inference.llama_cpp import LlamaCppBackend

    _unified_host(monkeypatch, free_gib = 12, total_gib = 24, kind = "discrete_vram")
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    for name in ("_capability", "_target_capability"):
        monkeypatch.setattr(tq, name, lambda *_a, **_k: (8, 9))
    monkeypatch.setattr(tq, "_scheme_supported", lambda s, *_a, **_k: s in ("fp8", "int8"))
    for module in (tq, V):
        monkeypatch.setattr(module, "dense_transformer_supported", lambda _t: True)
    monkeypatch.setattr(PQ, "restricted_prequant_load_supported", lambda *_a, **_k: True)
    monkeypatch.setattr("utils.multi_model_settings.get_multi_model_mode", lambda: mode)
    monkeypatch.setattr(gpu_arbiter, "physical_gpu_ids", frozenset)
    monkeypatch.setattr(LlamaCppBackend, "gpu_footprint_gb", lambda self: chat_gb)
    monkeypatch.setattr(LlamaCppBackend, "resident_memory_mib", lambda self: 12 * GIB)
    if image_gib:
        _loaded_image(monkeypatch, image_gib * GIB)
    pair = ("Wan-AI/Wan2.2-TI2V-5B-Diffusers", "wan2.2-ti2v-5b")
    picked = V.VideoBackend()._video_planned_auto_denoiser_scheme(
        _fam(pair),
        base = pair[0],
        kind = "pipeline",
        transformer_quant = "auto",
        speed_mode = None,
        text_encoder_quant = "fp8",
        gpu_ordinal = 0,
        before_eviction = True,
    )
    assert picked == (V.DENOISER_SEED_DECLINED if expect else None)


def test_the_download_plan_asks_every_question_before_the_unload(monkeypatch):
    _unified_host(monkeypatch)
    asked = {}
    for name in (
        "_ltx25_te_bf16_auto",
        "_unified_auto_int8",
        "_video_planned_auto_denoiser_scheme",
    ):

        def spy(
            self,
            *args,
            _name = name,
            _real = getattr(V.VideoBackend, name),
            **kwargs,
        ):
            asked[_name] = kwargs.get("before_eviction")
            return _real(self, *args, **kwargs)

        monkeypatch.setattr(V.VideoBackend, name, spy)
    _staged(monkeypatch)
    assert len(asked) == 3 and all(asked.values())


@pytest.mark.parametrize("resident, scheme", [(True, None), (False, "int8")])
def test_a_reload_counts_the_encoder_process_it_stops(monkeypatch, resident, scheme):
    _unified_host(monkeypatch, free_gib = 90, total_gib = 120)
    client = types.SimpleNamespace(info = {"weights_mib": 26 * GIB, "resident": resident})
    pipe = types.SimpleNamespace(_unsloth_ltx25_encoder = client)
    b = V.VideoBackend()
    b._state = types.SimpleNamespace(pipe = pipe)
    fam = V._detect_load_family(LTX[0], None, LTX[1], None, "pipeline")
    picked = b._unified_auto_int8(
        fam, kind = "pipeline", base = LTX[0], transformer_quant = None, speed_mode = None
    )
    assert picked is (scheme == "int8")


@pytest.mark.parametrize(
    "host, requested, speed_mode, expect",
    [
        ({"free_gib": 118, "total_gib": 120}, None, None, "int8"),  # bf16 fits, int8 is faster
        ({}, None, None, "int8"),
        ({"free_gib": 30, "total_gib": 80}, None, None, None),  # the guard answers
        ({"kind": "discrete_vram", "free_gib": 118, "total_gib": 120}, None, None, None),
        ({"free_gib": 118, "total_gib": 120}, "off", None, "off"),
        ({"free_gib": 118, "total_gib": 120}, None, "off", None),
    ],
)
def test_auto_takes_int8_on_strix_halo_even_where_bf16_fits(
    monkeypatch, host, requested, speed_mode, expect
):
    _unified_host(monkeypatch, int8_first = True, **host)
    assert _planned_quant(monkeypatch, requested, speed_mode) == expect


def test_int8_first_yields_to_load_anyway_the_kill_switch_and_other_chips(monkeypatch):
    from core.inference import rocm_bf16
    from core.inference.diffusion_memory import UNIFIED_OVERSIZE_ENV

    _unified_host(monkeypatch, free_gib = 118, total_gib = 120, int8_first = True)
    for env, value in ((UNIFIED_OVERSIZE_ENV, "1"), (V.VIDEO_UNIFIED_AUTO_INT8_ENV, "0")):
        with monkeypatch.context() as m:
            m.setenv(env, value)
            assert _planned_quant(m) is None
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: "gfx1150")
    assert _planned_quant(monkeypatch) is None


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_int8_first_is_linux_only(monkeypatch, platform):
    _unified_host(monkeypatch, free_gib = 118, total_gib = 120, int8_first = True)
    monkeypatch.setattr(sys, "platform", platform)
    assert _planned_quant(monkeypatch) is None


@pytest.mark.parametrize("repo_id", ["me/my-ltx-2.5-finetune", "me/LTX-2.5-Diffusers"])
def test_int8_first_keeps_bf16_for_a_copy_the_hosted_file_does_not_serve(monkeypatch, repo_id):
    _unified_host(monkeypatch, free_gib = 118, total_gib = 120, int8_first = True)
    assert _planned_quant(monkeypatch, repo_id = repo_id) is None


def test_int8_first_keeps_bf16_when_the_hub_does_not_answer(monkeypatch):
    class _Down(_Api):
        def model_info(self, *_a, **_k):
            raise ConnectionError

    _unified_host(monkeypatch, free_gib = 118, total_gib = 120, int8_first = True)
    monkeypatch.setattr("huggingface_hub.HfApi", lambda *_a, **_k: _Down([]))
    assert _planned_quant(monkeypatch) is None


@pytest.mark.parametrize(
    "on_disk, expect", [(None, None), ("LTX-2.5-INT8.safetensors", None), (CONVROT, "int8")]
)
@pytest.mark.parametrize("flag", [True, False])
def test_int8_first_offline_needs_the_file_on_disk(monkeypatch, on_disk, expect, flag):
    from core.inference.diffusion import DiffusionBackend

    _unified_host(monkeypatch, free_gib = 118, total_gib = 120, int8_first = True)
    monkeypatch.setattr(
        DiffusionBackend,
        "_hub_file_is_cached",
        staticmethod(lambda _repo, name, *_a, **_k: name == on_disk),
    )
    if not flag:
        monkeypatch.setattr(V, "_can_download", lambda: False)
    assert _planned_quant(monkeypatch, local_files_only = flag) == expect


def test_int8_first_download_plan_matches_the_load(monkeypatch):
    _unified_host(monkeypatch, free_gib = 118, total_gib = 120, int8_first = True)
    auto = _staged(monkeypatch)
    assert CONVROT in auto and DENSE not in auto
    dense = _staged(monkeypatch, transformer_quant = "off")
    assert DENSE in dense and CONVROT not in dense


def test_int8_first_waits_for_the_last_loads_memory(monkeypatch):
    _unified_host(monkeypatch, free_gib = 30, total_gib = 120, int8_first = True)
    settled = DeviceMemory(
        "cuda", "cuda", "unified_memory", free_mib = 118 * GIB, total_mib = 120 * GIB
    )
    monkeypatch.setattr(V, "settled_snapshot_device_memory", lambda _target: settled)
    assert _planned_quant(monkeypatch) == "int8"


@pytest.mark.parametrize("device, held", [("cuda:0", 26), ("cuda", 26), ("cuda:1", 0)])
def test_the_encoder_process_counts_on_its_own_card(monkeypatch, device, held):
    _unified_host(monkeypatch, free_gib = 12, total_gib = 24, kind = "discrete_vram")
    client = types.SimpleNamespace(
        info = {"weights_mib": 26 * GIB, "resident": True}, config = {"device": device}
    )
    b = V.VideoBackend()
    b._state = types.SimpleNamespace(pipe = types.SimpleNamespace(_unsloth_ltx25_encoder = client))
    target = types.SimpleNamespace(device = "cuda", ordinal = 0)
    assert b._outgoing_device_mib(target, before_eviction = False) == held * GIB


@pytest.mark.parametrize("kind, held", [("discrete_vram", 9), ("unified_memory", 16)])
def test_every_kept_chat_model_counts(monkeypatch, kind, held):
    """The primary is split over two cards; the second one sits on the video model's card."""
    from core.inference import gpu_arbiter, model_slots
    from core.inference.llama_cpp import LlamaCppBackend

    _unified_host(monkeypatch, free_gib = 4, total_gib = 24, kind = kind)
    second = types.SimpleNamespace(
        gpu_footprint_gb = lambda: {0: 5.0}, resident_memory_mib = lambda: 5 * GIB
    )
    monkeypatch.setattr(model_slots, "slots", [types.SimpleNamespace(llama = second)])
    monkeypatch.setattr(gpu_arbiter, "physical_gpu_ids", frozenset)
    monkeypatch.setattr(LlamaCppBackend, "gpu_footprint_gb", lambda self: {0: 4.0, 1: 7.0})
    monkeypatch.setattr(LlamaCppBackend, "resident_memory_mib", lambda self: 11 * GIB)
    monkeypatch.setattr("utils.multi_model_settings.get_multi_model_mode", lambda: "fit")
    target = types.SimpleNamespace(device = "cuda", ordinal = 0)
    assert V._evictable_before_video_load_mib(target) == held * GIB
    monkeypatch.setattr(model_slots, "stuck", [model_slots.slots.pop()])
    assert V._evictable_before_video_load_mib(target) == held * GIB


def _routed(worker):
    """``worker`` as automatic MLX routing offers it, once it serves the load."""
    from core.inference.mlx_diffusion_routing import RoutedMlxEngine

    routed = RoutedMlxEngine(lambda: types.SimpleNamespace(_state = None), lambda: worker)
    routed._diffusers_ours = True
    return routed


@pytest.mark.parametrize("offered", [lambda worker: worker, _routed])
def test_an_image_model_in_the_worker_process_counts(monkeypatch, offered):
    from core.inference import media_keepwarm, model_slots
    from core.inference.llama_cpp import LlamaCppBackend

    class Worker:
        _state = types.SimpleNamespace()

        def worker_memory(self, ordinal = None):
            return {"device_mib": 9 * GIB if ordinal == 0 else 0}

    _unified_host(monkeypatch, free_gib = 4, total_gib = 24, kind = "discrete_vram")
    monkeypatch.setattr(model_slots, "slots", [])
    monkeypatch.setattr(LlamaCppBackend, "gpu_footprint_gb", lambda self: {})
    monkeypatch.setattr(media_keepwarm, "engine_if_imported", lambda _owner: offered(Worker()))
    monkeypatch.setattr("utils.multi_model_settings.get_multi_model_mode", lambda: "off")
    target = types.SimpleNamespace(device = "cuda", ordinal = 0)
    assert V._evictable_before_video_load_mib(target) == 9 * GIB


@pytest.mark.parametrize(
    "free_gib, mode, staged_int8",
    [
        (85, "off", True),
        (60, "off", True),  # int8 fits once the load unloads the chat model
        (60, "always", False),  # the chat model stays loaded: neither fits, the guard answers
    ],
)
def test_int8_first_with_a_chat_model_loaded(monkeypatch, free_gib, mode, staged_int8):
    from core.inference.llama_cpp import LlamaCppBackend

    _unified_host(monkeypatch, free_gib = free_gib, total_gib = 120, int8_first = True)
    monkeypatch.setattr(LlamaCppBackend, "resident_memory_mib", lambda self: 30 * GIB)
    monkeypatch.setattr("utils.multi_model_settings.get_multi_model_mode", lambda: mode)
    staged = _staged(monkeypatch)
    assert (CONVROT in staged, DENSE in staged) == (staged_int8, not staged_int8)
    # The load decides after it unloaded the chat model (or kept it).
    freed = 0 if mode == "always" else 30
    _unified_host(monkeypatch, free_gib = free_gib + freed, total_gib = 120, int8_first = True)
    assert _planned_quant(monkeypatch) == ("int8" if staged_int8 else None)
