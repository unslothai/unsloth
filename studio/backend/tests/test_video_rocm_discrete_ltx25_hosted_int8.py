# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A 32 GB RDNA4 card (gfx1201) and offloaded ROCm LTX-2.5 loads read the hosted
LTX-2.5-INT8-ConvRot.safetensors DiT as native W8A8 Linears (act_int8=True, rot_group=256) under both AUTO (when the
42 GB bf16 DiT offloads on 32-48 GB cards) and explicit int8, skipping the 42 GB dense shards and at-load weight-only
build while keeping unified-memory / 64+ GB resident AUTO on bf16."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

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
    OFFLOAD_GROUP,
    OFFLOAD_MODEL,
    OFFLOAD_NONE,
)
from core.inference.diffusion_native_cache import native_spec  # noqa: E402
from core.inference.diffusion_native_quant import (  # noqa: E402
    apply_native_weight_quant,
    is_native_linear,
)
from core.inference.video_families import detect_video_family  # noqa: E402

LTX = ("Lightricks/LTX-2.5-Diffusers", "ltx-2.5")
CONVROT = "LTX-2.5-INT8-ConvRot.safetensors"
PLAIN = "LTX-2.5-INT8.safetensors"
PICKLE = "LTX-2.5-INT8.pt"

ENVS = (
    "UNSLOTH_ROCM_VIDEO_HOSTED_INT8",
    "UNSLOTH_ROCM_VIDEO_DISCRETE_W8A8",
    "UNSLOTH_ROCM_VIDEO_OFFLOAD_HOSTED_AUTO",
    "UNSLOTH_VIDEO_OFFLOAD_HOSTED_READ",
    "UNSLOTH_VIDEO_HOSTED_INT8_FIT",
    "UNSLOTH_VIDEO_NATIVE_HOSTED",
    "UNSLOTH_NATIVE_INT8_ACT",
    "UNSLOTH_NATIVE_INT8_ROT",
    "UNSLOTH_DIFFUSION_INT8_CONVROT",
)


def _fam(pair = LTX):
    fam = detect_video_family(pair[0], override = pair[1])
    assert fam is not None
    return fam


def _rocm_target(ordinal: int = 0, unified: bool = False) -> DiffusionDeviceTarget:
    return DiffusionDeviceTarget(
        device = "cuda",
        dtype = torch.bfloat16,
        backend = "rocm",
        vendor = "amd",
        ordinal = ordinal,
        supports_model_cpu_offload = not unified,
        supports_default_torch_compile = True,
        supports_pinned_transfer = not unified,
    )


def _setup_rocm(
    monkeypatch,
    *,
    arch: str,
    vram_gib: int,
    unified: bool = False,
):
    for env in ENVS:
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _ordinal: arch)
    card = types.SimpleNamespace(total_memory = vram_gib * 2**30 - 2**27)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _ordinal = None: card)
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: True)
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda ordinal = None: True)
    monkeypatch.setattr(tq, "_rdna_compile_tier_proven", lambda target: True)
    target = _rocm_target(unified = unified)
    kind = "unified_memory" if unified else "discrete_vram"
    mem = DeviceMemory(
        "cuda",
        "rocm",
        kind,
        free_mib = vram_gib * 1024 - 512,
        total_mib = vram_gib * 1024,
    )
    monkeypatch.setattr(V, "resolve_diffusion_device_target", lambda **k: target)
    monkeypatch.setattr(V, "settled_snapshot_device_memory", lambda _t: mem)
    return target, mem


@pytest.mark.parametrize(
    "arch, vram_gib",
    [
        ("gfx1201", 32),  # Radeon AI PRO R9700 32 GB
        ("gfx1201", 48),  # 48 GB (bf16 offloads, hosted int8 stays resident)
    ],
)
@pytest.mark.parametrize("requested", [None, "auto", "int8"])
def test_discrete_rdna_planner_stages_hosted_convrot_under_auto_and_explicit_int8(
    monkeypatch, arch, vram_gib, requested
):
    target, _ = _setup_rocm(monkeypatch, arch = arch, vram_gib = vram_gib)
    backend = V.VideoBackend.__new__(V.VideoBackend)
    backend._state = None
    out: list = []
    got = backend._video_planned_auto_denoiser_scheme(
        _fam(),
        base = LTX[0],
        kind = "pipeline",
        transformer_quant = requested,
        speed_mode = None,
        native_hosted = out,
    )
    assert got == V.DENOISER_SEED_DECLINED
    assert out == ["int8"]
    # Pricing uses the 25.11 GB hosted file rather than the 42.0 GB dense bf16 DiT.
    assert V._video_hosted_read_dit_gb(
        _fam(),
        target = target,
        transformer_quant = V.video_transformer_quant_request(requested, None),
        kind = "pipeline",
        native_hosted_planned = "int8",
        source_dir = None,
        offload_auto = True,
    ) == pytest.approx(25.11)


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])  # RX 9060 XT, RX 9070
@pytest.mark.parametrize("requested", [None, "auto", "int8"])
def test_a_16gb_card_keeps_its_own_build(monkeypatch, arch, requested):
    """Its later clips took 1.7 to 2.7 times as long with the hosted file."""
    target, _ = _setup_rocm(monkeypatch, arch = arch, vram_gib = 16)
    backend = V.VideoBackend.__new__(V.VideoBackend)
    backend._state = None
    out: list = []
    got = backend._video_planned_auto_denoiser_scheme(
        _fam(),
        base = LTX[0],
        kind = "pipeline",
        transformer_quant = requested,
        speed_mode = None,
        native_hosted = out,
    )
    assert (got, out) == (None, [])
    assert V._video_int8_act(target, _fam(), requested, hosted_read = True) is False


@pytest.mark.parametrize(
    "arch, vram_gib, unified",
    [
        ("gfx1151", 96, True),  # Strix Halo Linux unified memory: bf16 stays resident
        (
            "gfx1151",
            77,
            True,
        ),  # Strix Halo Windows unified memory: handled by unified guard / R10j, not offload
        ("gfx1201", 64, False),  # 64 GB discrete card: bf16 DiT fits resident
    ],
)
@pytest.mark.parametrize("requested", [None, "auto"])
def test_resident_bf16_auto_stays_dense_on_unified_and_64gb_cards(
    monkeypatch, arch, vram_gib, unified, requested
):
    _setup_rocm(monkeypatch, arch = arch, vram_gib = vram_gib, unified = unified)
    backend = V.VideoBackend.__new__(V.VideoBackend)
    backend._state = None
    out: list = []
    got = backend._video_planned_auto_denoiser_scheme(
        _fam(),
        base = LTX[0],
        kind = "pipeline",
        transformer_quant = requested,
        speed_mode = None,
        native_hosted = out,
    )
    assert (got, out) == (None, [])


def test_speed_off_keeps_auto_dense_on_discrete_rdna(monkeypatch):
    _setup_rocm(monkeypatch, arch = "gfx1201", vram_gib = 32)
    backend = V.VideoBackend.__new__(V.VideoBackend)
    backend._state = None
    out: list = []
    got = backend._video_planned_auto_denoiser_scheme(
        _fam(),
        base = LTX[0],
        kind = "pipeline",
        transformer_quant = None,
        speed_mode = "off",
        native_hosted = out,
    )
    assert (got, out) == (None, [])


@pytest.mark.parametrize(
    "arch, policy",
    [
        ("gfx1201", OFFLOAD_MODEL),
        ("gfx1201", OFFLOAD_GROUP),
        ("gfx1151", OFFLOAD_GROUP),
    ],
)
@pytest.mark.parametrize("requested", ["auto", "int8"])
def test_offloaded_native_cache_spec_matches_hosted_convrot_w8a8(
    monkeypatch, arch, policy, requested
):
    from core.inference.diffusion_convrot import (
        CONVROT_KIND,
        ROTATION_FQNS_KEY,
        ROTATION_GROUP_KEY,
        ROTATION_KEY,
    )

    target, _ = _setup_rocm(monkeypatch, arch = arch, vram_gib = 32)
    plan = types.SimpleNamespace(offload_policy = policy, stream_transformer = True)
    spec = V._video_native_cache_spec(
        _fam(),
        target = target,
        transformer_quant = requested,
        plan = plan,
        kind = "pipeline",
        source_dir = None,
        hosted_read = True,
    )
    assert spec is not None
    assert spec["scheme"] == "int8"
    assert spec["act_int8"] is True
    assert spec["rot_group"] == 256
    meta = {
        "scheme": "int8",
        "quant_backend": "torchao",
        "family": "ltx-2.5",
        "component": "transformer",
        "torch_dtype": "bfloat16",
        ROTATION_KEY: CONVROT_KIND,
        ROTATION_GROUP_KEY: 256,
        ROTATION_FQNS_KEY: [],
        "min_features": spec["min_features"],
        "exclude_name_tokens": [t for t in spec["exclude_name_tokens"] if t != "lora_"],
    }
    assert NH.metadata_refusal(meta, spec, family = "ltx-2.5", component = "transformer") is None


@pytest.mark.parametrize("requested", ["auto", "int8"])
def test_a_build_from_dense_shards_stays_weight_only(monkeypatch, requested):
    """A LoRA, another base or an offline load reads no hosted file: it keeps main's build and its cache entry."""
    target, _ = _setup_rocm(monkeypatch, arch = "gfx1201", vram_gib = 32)
    spec = V._video_native_cache_spec(
        _fam(),
        target = target,
        transformer_quant = requested,
        plan = types.SimpleNamespace(offload_policy = OFFLOAD_GROUP, stream_transformer = True),
        kind = "pipeline",
        source_dir = None,
    )
    assert spec["scheme"] == "int8" and spec["act_int8"] is False
    assert V._video_int8_act(target, _fam(), requested) is False
    assert tq.rdna_video_explicit_w8a8_reason(target, "ltx-2.5", requested) is None


def test_48gb_replanned_resident_auto_gets_rocm_hosted_spec(monkeypatch):
    target, _ = _setup_rocm(monkeypatch, arch = "gfx1201", vram_gib = 48)
    resident_plan = types.SimpleNamespace(offload_policy = OFFLOAD_NONE)
    spec = V._video_rocm_hosted_spec(
        _fam(),
        target = target,
        transformer_quant = "auto",
        plan = resident_plan,
        kind = "pipeline",
        source_dir = None,
        offload_auto = True,
    )
    assert spec is not None
    assert spec["scheme"] == "int8" and spec["act_int8"] is True and spec["rot_group"] == 256


@pytest.mark.parametrize(
    "env, keeps_explicit_on_gfx1151",
    [
        ("UNSLOTH_ROCM_VIDEO_DISCRETE_W8A8", True),
        ("UNSLOTH_ROCM_VIDEO_OFFLOAD_HOSTED_AUTO", True),
        ("UNSLOTH_VIDEO_OFFLOAD_HOSTED_READ", True),
        ("UNSLOTH_ROCM_VIDEO_HOSTED_INT8", False),
        ("UNSLOTH_NATIVE_INT8_ACT", False),
    ],
)
def test_discrete_and_offload_auto_kill_switches(monkeypatch, env, keeps_explicit_on_gfx1151):
    _setup_rocm(monkeypatch, arch = "gfx1201", vram_gib = 32)
    monkeypatch.setenv(env, "0")
    backend = V.VideoBackend.__new__(V.VideoBackend)
    backend._state = None
    out: list = []
    got = backend._video_planned_auto_denoiser_scheme(
        _fam(),
        base = LTX[0],
        kind = "pipeline",
        transformer_quant = None,
        speed_mode = None,
        native_hosted = out,
    )
    assert (got, out) == (None, [])
    _setup_rocm(monkeypatch, arch = "gfx1151", vram_gib = 96, unified = True)
    monkeypatch.setenv(env, "0")
    out_explicit: list = []
    got_explicit = backend._video_planned_auto_denoiser_scheme(
        _fam(),
        base = LTX[0],
        kind = "pipeline",
        transformer_quant = "int8",
        speed_mode = None,
        native_hosted = out_explicit,
    )
    if keeps_explicit_on_gfx1151:
        assert (got_explicit, out_explicit) == (V.DENOISER_SEED_DECLINED, ["int8"])
    else:
        assert (got_explicit, out_explicit) == (None, [])


class _Sibling:
    def __init__(self, name: str, size: int):
        self.rfilename = name
        self.size = size


class _FakeHfApi:
    def __init__(self, prequant_siblings: list[tuple[str, int]]):
        self.token = None
        self._prequant_siblings = prequant_siblings

    def model_info(
        self,
        repo_id: str,
        files_metadata: bool = True,
    ):
        base_siblings = [
            _Sibling("model_index.json", 512),
            _Sibling("transformer/config.json", 1024),
            _Sibling(
                "transformer/diffusion_pytorch_model-00001-of-00002.safetensors", 21_009_000_000
            ),
            _Sibling(
                "transformer/diffusion_pytorch_model-00002-of-00002.safetensors", 21_009_000_000
            ),
            _Sibling("vae/config.json", 512),
            _Sibling("vae/diffusion_pytorch_model.safetensors", 1_450_000_000),
            _Sibling("connectors/config.json", 512),
            _Sibling("connectors/diffusion_pytorch_model.safetensors", 6_340_000_000),
        ]
        if "ltx-2.5-fp8" in repo_id.lower():
            prequant = [_Sibling(n, sz) for n, sz in self._prequant_siblings]
            return types.SimpleNamespace(sha = "a" * 40, siblings = prequant + base_siblings)
        return types.SimpleNamespace(sha = "b" * 40, siblings = base_siblings)


DENSE = "transformer/diffusion_pytorch_model-"


def _plan_files(backend, **asked) -> list[str]:
    plan = backend.download_plan(repo_id = LTX[0], **asked)
    return [
        str(f)
        for item in plan["entries"]
        for f in (item.get("files") or item.get("allow_patterns") or ())
    ]


def test_download_plan_on_windows_rocm_stubbed_torchao_drops_42gb_dense_shards_only_for_convrot(
    monkeypatch, tmp_path
):
    """On Windows ROCm (torchao stubbed) + R9700 32 GB, download_plan under
    default Auto stages LTX-2.5-INT8-ConvRot.safetensors (25.11 GB) and drops the 42.02 GB dense transformer shards,
    while refusing unrotated / pickle fallbacks when ConvRot is absent."""
    _setup_rocm(monkeypatch, arch = "gfx1201", vram_gib = 32)
    monkeypatch.setattr(tq, "is_stubbed", lambda name: name == "torchao")
    monkeypatch.setattr(PQ, "restricted_prequant_load_supported", lambda *a, **k: False)
    monkeypatch.setattr(PQ, "hosted_prequant_refusal", lambda *a, **k: None)
    monkeypatch.setattr(V, "hub_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(V.VideoBackend, "_te_prequant_sources", lambda *a, **k: {})
    monkeypatch.setattr(V.VideoBackend, "_ltx25_plan_shards", lambda *a, **k: None)

    backend = V.VideoBackend.__new__(V.VideoBackend)
    backend._state = None

    # 1) Hosted ConvRot present: stages 25.11 GB ConvRot file, skips 42 GB dense transformer shards.
    monkeypatch.setattr(
        "huggingface_hub.HfApi",
        lambda token = None: _FakeHfApi([(PLAIN, 25_110_000_000), (CONVROT, 25_110_000_000)]),
    )
    all_files = _plan_files(backend)
    assert CONVROT in all_files
    assert not any(f.startswith(DENSE) for f in all_files)

    # A LoRA merges into the dense DiT, and Precision Off runs it: the dense shards alone.
    for asked in (
        {"loras": [{"id": "someone/lora", "weight": 1.0}]},
        {"transformer_quant": "none"},
    ):
        files = _plan_files(backend, **asked)
        assert any(f.startswith(DENSE) for f in files) and CONVROT not in files

    # 2) Only unrotated safetensors + pickle on Hub under stubbed torchao: refuses prequant and keeps dense shards.
    monkeypatch.setattr(
        "huggingface_hub.HfApi",
        lambda token = None: _FakeHfApi([(PLAIN, 25_110_000_000), (PICKLE, 25_110_000_000)]),
    )
    plain_files = _plan_files(backend)
    assert not {CONVROT, PLAIN, PICKLE} & set(plain_files)
    assert any(f.startswith(DENSE) for f in plain_files)


def test_load_native_from_hosted_builds_rotated_w8a8_ltx25_transformer(monkeypatch, tmp_path):
    """End-to-end CPU check: a miniature LTX2VideoTransformer3DModel serialized in the hosted INT8-ConvRot safetensors
    layout loads via load_native_from_hosted with the discrete-RDNA offloaded Auto spec (act_int8=True, rot_group=256)
    into NativeWeightOnlyLinear(act_int8=True, rot_group=256) layers and matches the rotated W8A8 build bit-for-bit."""
    from safetensors.torch import save_file

    from core.inference.diffusion_convrot import (
        CONVROT_KIND,
        ROTATION_FQNS_KEY,
        ROTATION_GROUP_KEY,
        ROTATION_KEY,
    )
    from core.inference.diffusion_transformer_quant import make_filter_fn
    from core.inference.prequant_safetensors import UNSLOTH_METADATA_KEY, UNSLOTH_ROOT_PREFIX

    target, _ = _setup_rocm(monkeypatch, arch = "gfx1201", vram_gib = 32)
    offload_plan = types.SimpleNamespace(offload_policy = OFFLOAD_GROUP, stream_transformer = True)
    live_spec = V._video_native_cache_spec(
        _fam(),
        target = target,
        transformer_quant = "auto",
        plan = offload_plan,
        kind = "pipeline",
        source_dir = None,
        hosted_read = True,
    )
    assert live_spec is not None

    torch.manual_seed(0)
    cls = diffusers.LTX2VideoTransformer3DModel
    dense = (
        cls(
            in_channels = 16,
            out_channels = 16,
            patch_size = 1,
            patch_size_t = 1,
            num_attention_heads = 4,
            attention_head_dim = 128,  # inner_dim = 512 >= min_features 512, divisible by rot_group 256
            cross_attention_dim = 512,
            caption_channels = 512,
            num_layers = 1,
            audio_in_channels = 16,
            audio_out_channels = 16,
            audio_num_attention_heads = 4,
            audio_attention_head_dim = 64,
            audio_cross_attention_dim = 256,
        )
        .to(torch.bfloat16)
        .eval()
    )

    cfg_dir = tmp_path / "base" / "transformer"
    cfg_dir.mkdir(parents = True)
    dense.save_config(cfg_dir)

    build_spec = native_spec("int8", "ltx-2.5", act_int8 = True)
    flt = make_filter_fn(int(build_spec["min_features"]), tuple(build_spec["exclude_name_tokens"]))

    import copy

    ref = copy.deepcopy(dense)
    replaced = apply_native_weight_quant(
        ref,
        "int8",
        filter_fn = flt,
        act_int8 = True,
    )
    assert replaced > 0

    tensors: dict[str, torch.Tensor] = {}
    rotated_fqns: list[str] = []
    for fqn, mod in ref.named_modules():
        if is_native_linear(mod):
            codes = mod.weight_q.detach().contiguous()
            scale = mod.weight_scale.view(torch.float32).detach().contiguous()
            tensors[fqn + "._weight_qdata"] = codes
            tensors[fqn + "._weight_scale"] = scale
            if mod.rot_group == 256:
                rotated_fqns.append(fqn)
            if mod.bias is not None:
                tensors[fqn + ".bias"] = mod.bias.detach().contiguous()
    for name, param in ref.named_parameters():
        if name not in tensors and not any(name.startswith(f + ".") for f in rotated_fqns):
            key = UNSLOTH_ROOT_PREFIX + name if "." not in name else name
            tensors[key] = param.detach().contiguous()
    for name, buf in ref.named_buffers():
        if name.endswith(("weight_q", "weight_scale", "rot_h")):
            continue
        if not name.endswith("inv_freq"):
            key = UNSLOTH_ROOT_PREFIX + name if "." not in name else name
            tensors[key] = buf.detach().contiguous()

    meta = {
        "scheme": "int8",
        "quant_backend": "torchao",
        "family": "ltx-2.5",
        "component": "transformer",
        "base_model_id": LTX[0],
        "torch_dtype": "bfloat16",
        ROTATION_KEY: CONVROT_KIND,
        ROTATION_GROUP_KEY: 256,
        ROTATION_FQNS_KEY: sorted(rotated_fqns),
        "min_features": build_spec["min_features"],
        "exclude_name_tokens": [t for t in build_spec["exclude_name_tokens"] if t != "lora_"],
    }
    ckpt_path = tmp_path / CONVROT
    save_file(tensors, str(ckpt_path), metadata = {UNSLOTH_METADATA_KEY: json.dumps(meta)})

    loaded = NH.load_native_from_hosted(
        str(ckpt_path),
        cls,
        str(tmp_path / "base"),
        spec = live_spec,
        family = "ltx-2.5",
        component = "transformer",
        base = LTX[0],
    )
    assert loaded is not None
    native_layers = [m for m in loaded.modules() if is_native_linear(m)]
    assert len(native_layers) == replaced
    assert all(m.act_int8 is True and m.rot_group == 256 for m in native_layers)

    for name, mod in loaded.named_modules():
        if is_native_linear(mod):
            x = torch.randn(2, 17, mod.in_features, dtype = torch.bfloat16)
            ref_mod = ref.get_submodule(name)
            assert torch.equal(mod(x), ref_mod(x))
