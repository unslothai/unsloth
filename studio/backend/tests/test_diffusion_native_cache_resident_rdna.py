# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A resident ROCm RDNA int8 build (quantised on the card at every load) is cached and read back like the
forced-offload native build, keyed on the act flag the build itself used."""

from __future__ import annotations

import itertools
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
pytest.importorskip("safetensors")
pytest.importorskip("accelerate")

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_native_cache as NC  # noqa: E402
from core.inference import diffusion_prequant_cache as C  # noqa: E402
from core.inference import diffusion_transformer_quant as tq  # noqa: E402
from core.inference import rocm_bf16  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402

FAMILY = "flux.1"
RESIDENT_ENV = getattr(NC, "RESIDENT_CACHE_ENV", "UNSLOTH_DIFFUSION_NATIVE_CACHE_RESIDENT")
BASE = "black-forest-labs/FLUX.1-schnell"
ROCM = types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16)


def _fam():
    return detect_family(BASE, override = FAMILY)


@pytest.fixture
def base_dir(tmp_path):
    root = tmp_path / "FLUX.1-schnell"
    torch.manual_seed(0)
    model = diffusers.FluxTransformer2DModel(
        patch_size = 1,
        in_channels = 16,
        num_layers = 1,
        num_single_layers = 1,
        attention_head_dim = 256,
        num_attention_heads = 2,
        joint_attention_dim = 512,
        pooled_projection_dim = 64,
        axes_dims_rope = (32, 112, 112),
    )
    model.save_pretrained(str(root / "transformer"), safe_serialization = True)
    return str(root)


@pytest.fixture(autouse = True)
def cache_root(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    monkeypatch.setenv(C.ENV_DIR, str(root))
    monkeypatch.setenv(C.ENV_ASYNC, "0")
    monkeypatch.delenv(C.ENV_MODE, raising = False)
    monkeypatch.delenv(RESIDENT_ENV, raising = False)
    monkeypatch.setattr(C, "_hub_source_stale", lambda shards, logger = None: False)
    return root


@pytest.fixture
def rdna(monkeypatch):
    """A ROCm torch whose RDNA explicit W8A8 table measured this family; the NVIDIA act flag is off (ROCm)."""
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch = None: True)
    monkeypatch.setattr(D, "native_int8_act", lambda target: False)
    monkeypatch.setattr(D, "rdna_auto_w8a8_reason", lambda target, family: None)
    monkeypatch.setattr(
        D, "rdna_explicit_w8a8_reason", lambda target, family, **_kw: "measured W8A8"
    )


def _act(**kw):
    args = dict(
        kind = "pipeline",
        rdna_auto_w8a8 = None,
        rdna_explicit_int8 = "explicit int8 on RDNA",
        forced_offload = False,
        lora_active = False,
    )
    args.update(kw)
    target = args.pop("target", ROCM)
    native = args.pop("native_scheme", "int8")
    offload = args.pop("native_offload_scheme", None)
    return D._native_resident_cache_act(target, native, offload, FAMILY, **args)


def _build(base_dir, act_int8):
    model = diffusers.FluxTransformer2DModel.from_pretrained(
        base_dir, subfolder = "transformer", torch_dtype = torch.bfloat16
    )
    view = types.SimpleNamespace(transformer = model)
    assert (
        tq._quantize_native(
            view,
            "int8",
            family = FAMILY,
            min_features = tq.DEFAULT_MIN_LINEAR_FEATURES,
            act_int8 = act_int8,
            logger = None,
        )
        == "int8"
    )
    return model


def _read(base_dir, **kw):
    return D.DiffusionBackend._native_quant_from_cache(
        _fam(),
        diffusers.FluxTransformer2DModel,
        "int8",
        ROCM,
        base = BASE,
        source_base = base_dir,
        **kw,
    )


def test_resident_rdna_build_round_trips_under_its_own_act_flag(base_dir, rdna):
    act = _act()
    assert act is True
    # the act flag the load's in-place build uses is the one the read keys on
    assert (
        D._native_build_act_int8(
            ROCM,
            "int8",
            FAMILY,
            rdna_auto_w8a8 = None,
            rdna_explicit_int8 = "explicit int8 on RDNA",
        )
        is act
    )
    built = _build(base_dir, act)
    pipe = types.SimpleNamespace(transformer = built)
    saved = D.DiffusionBackend._save_pipeline_quant_to_cache(
        pipe,
        _fam(),
        [("transformer", built)],
        loras = None,
        base = BASE,
        source_base = base_dir,
        defer = True,
        native_cache = act is not None,
    )
    assert isinstance(saved, str) and Path(saved).is_file()
    # the forced-offload default (native_int8_act: False on ROCm) never finds the W8A8 entry
    assert _read(base_dir) is None
    read = _read(base_dir, act_int8 = act)
    assert read is not None and read._unsloth_runtime_quant_info["cache_path"]
    sa, sb = built.state_dict(), read.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert sa[k].dtype == sb[k].dtype and torch.equal(sa[k], sb[k]), k
    lin_a = next(m for m in built.modules() if type(m).__name__ == "NativeWeightOnlyLinear")
    lin_b = next(m for m in read.modules() if type(m).__name__ == "NativeWeightOnlyLinear")
    assert lin_a.act_int8 and lin_b.act_int8 and lin_a.rot_group == lin_b.rot_group


def test_resident_prefetch_tracks_the_native_entry(base_dir, rdna, monkeypatch):
    import json
    from core.inference import diffusion_fast_load as fl

    monkeypatch.setattr(fl, "sys", types.SimpleNamespace(platform = "linux"))
    monkeypatch.delenv(fl.PREFETCH_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_NATIVE_CACHE_PREFETCH", raising = False)
    monkeypatch.setattr(C, "_REJECTED", set())
    root = Path(base_dir)
    (root / "model_index.json").write_text(
        json.dumps(
            {
                "transformer": ["diffusers", "FluxTransformer2DModel"],
                "vae": ["diffusers", "AutoencoderKL"],
                "text_encoder": ["transformers", "CLIPTextModel"],
            }
        )
    )
    vae = root / "vae" / "diffusion_pytorch_model.safetensors"
    vae.parent.mkdir()
    vae.write_bytes(b"vae")
    encoder = root / "text_encoder" / "model.safetensors"
    encoder.parent.mkdir()
    encoder.write_bytes(b"encoder")
    dense = root / "transformer" / vae.name
    model = _build(base_dir, True)
    saved = NC.save(
        model,
        _fam(),
        NC.native_spec("int8", FAMILY, act_int8 = True),
        base_repo = BASE,
        source_base = base_dir,
    )
    assert saved and Path(saved).is_file()
    monkeypatch.setattr(fl, "start_prefetch", lambda paths, **kw: paths)

    def files(act):
        return fl.start_load_prefetch(
            _fam(), base_dir, prequant_base_repo = BASE, native_resident_act = act
        )

    ordinary = [str(encoder), str(vae), str(dense)]
    assert files(_act()) == [str(encoder), str(vae), saved]
    assert _read(base_dir, act_int8 = True)._unsloth_runtime_quant_info["cache_path"] == saved
    assert files(None) == files(False) == ordinary
    monkeypatch.setenv("UNSLOTH_DIFFUSION_NATIVE_CACHE_PREFETCH", "0")
    assert files(True) == ordinary
    monkeypatch.delenv("UNSLOTH_DIFFUSION_NATIVE_CACHE_PREFETCH")
    monkeypatch.setattr(fl.sys, "platform", "win32")
    assert files(True) == [str(encoder), str(vae), saved]
    monkeypatch.setattr(fl.sys, "platform", "darwin")
    assert files(True) == ordinary
    monkeypatch.setattr(fl.sys, "platform", "linux")
    monkeypatch.setenv(RESIDENT_ENV, "0")
    assert files(True) == ordinary
    monkeypatch.delenv(RESIDENT_ENV)
    C.note_rejected(saved)
    assert files(True) == ordinary


def test_the_windows_page_list_and_card_room_hold_the_stored_build(base_dir, rdna, monkeypatch):
    """Krea-2 on a Ryzen AI Max, second start: the open page read the 24.5 GB of 16-bit shards the load never opens."""
    import json
    from core.inference import card_room_ahead, page_read_ahead
    from core.inference import diffusion_fast_load as fl

    monkeypatch.setattr(fl, "sys", types.SimpleNamespace(platform = "win32"))
    monkeypatch.delenv(fl.PREFETCH_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_NATIVE_CACHE_PREFETCH", raising = False)
    monkeypatch.setattr(C, "_REJECTED", set())
    root = Path(base_dir)
    (root / "model_index.json").write_text(
        json.dumps({"transformer": ["diffusers", "FluxTransformer2DModel"]})
    )
    dense = str(root / "transformer" / "diffusion_pytorch_model.safetensors")
    saved = NC.save(
        _build(base_dir, True),
        _fam(),
        NC.native_spec("int8", FAMILY, act_int8 = True),
        base_repo = BASE,
        source_base = base_dir,
    )
    rooms = []
    monkeypatch.setattr(
        card_room_ahead, "start", lambda paths, device, logger = None: rooms.append((paths, device))
    )
    load = page_read_ahead._Load("images", "me")
    token = page_read_ahead._mine.set(load)
    try:
        fl.start_load_prefetch(
            _fam(),
            base_dir,
            prequant_base_repo = BASE,
            native_resident_act = True,
            target = types.SimpleNamespace(device = "cuda", torch_device = "cuda:0"),
            resident_with = ("te.safetensors",),
        )
    finally:
        page_read_ahead._mine.reset(token)
    assert load.files == [str(Path(saved).resolve())] and dense not in load.files
    assert rooms == [([saved, "te.safetensors"], "cuda:0")]


def test_weight_only_resident_build_keys_apart(base_dir, rdna, monkeypatch):
    monkeypatch.setattr(D, "rdna_explicit_w8a8_reason", lambda target, family, **_kw: None)
    act = _act()
    assert act is False
    built = _build(base_dir, act)
    pipe = types.SimpleNamespace(transformer = built)
    assert D.DiffusionBackend._save_pipeline_quant_to_cache(
        pipe,
        _fam(),
        [("transformer", built)],
        loras = None,
        base = BASE,
        source_base = base_dir,
        native_cache = True,
    )
    assert _read(base_dir, act_int8 = True) is None
    assert _read(base_dir, act_int8 = False) is not None


def test_resident_cache_gates(rdna, monkeypatch):
    assert _act() is True
    assert _act(rdna_explicit_int8 = None, rdna_auto_w8a8 = "auto row") is True
    # nothing outside the compiled resident RDNA int8 tiers
    assert _act(rdna_explicit_int8 = None) is None
    assert _act(forced_offload = True) is None
    assert _act(lora_active = True) is None
    assert _act(kind = "single_file") is None
    assert _act(native_scheme = "fp8") is None
    assert _act(native_scheme = None) is None
    assert _act(native_offload_scheme = "int8") is None
    assert _act(target = types.SimpleNamespace(device = "mps", dtype = torch.bfloat16)) is None
    assert _act(target = types.SimpleNamespace(device = "cuda", dtype = torch.float16)) is None
    monkeypatch.setenv(RESIDENT_ENV, "0")
    assert _act() is None
    monkeypatch.delenv(RESIDENT_ENV)
    # NVIDIA keeps today's behaviour (its resident builds are torchao or hosted)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch = None: False)
    assert _act() is None


def test_build_act_flag_is_the_previous_inline_expression(monkeypatch):
    for nat, auto_row, explicit_row in itertools.product((False, True), repeat = 3):
        monkeypatch.setattr(D, "native_int8_act", lambda target, v = nat: v)
        monkeypatch.setattr(
            D, "rdna_auto_w8a8_reason", lambda t, f, v = auto_row: "row" if v else None
        )
        monkeypatch.setattr(
            D, "rdna_explicit_w8a8_reason", lambda t, f, v = explicit_row, **_kw: "row" if v else None
        )
        for scheme, auto, explicit in itertools.product(
            ("int8", "fp8", None), (None, "auto"), (None, "explicit")
        ):
            old = scheme == "int8" and (
                nat or auto is not None or (explicit is not None and (auto_row or explicit_row))
            )
            got = D._native_build_act_int8(
                ROCM, scheme, FAMILY, rdna_auto_w8a8 = auto, rdna_explicit_int8 = explicit
            )
            assert bool(got) == bool(old)


def test_plan_check_prices_the_whole_card_and_never_raises(monkeypatch):
    seen = {}

    class Memory:
        free_mib = 1000
        total_mib = 98304

    def fake_replace(obj, **kw):
        seen.update(kw)
        return types.SimpleNamespace(free_mib = kw["free_mib"], total_mib = obj.total_mib)

    monkeypatch.setattr(D, "snapshot_device_memory", lambda target: Memory())
    monkeypatch.setattr(D, "replace", fake_replace)
    monkeypatch.setattr(D, "plan_keeps_transformer_resident", lambda plan: plan == "resident")
    backend = types.SimpleNamespace()
    kw = dict(
        base = BASE,
        repo_id = BASE,
        memory_mode = None,
        cpu_offload = False,
        base_local_dir = None,
        fetch_base = None,
        text_encoder_quant = None,
    )
    for plan, want in (("resident", True), ("offload", False), (None, False)):
        backend._seeded_pipeline_plan = lambda *a, _p = plan, **k: _p
        assert (
            D.DiffusionBackend._native_resident_cache_plan_ok(backend, _fam(), ROCM, **kw) is want
        )
    assert seen["free_mib"] == 98304

    # Whole card fits but the memory free now does not: the later replan would offload, so no read.
    backend._seeded_pipeline_plan = lambda *a, **k: (
        "offload" if k["device_memory_override"].free_mib == 1000 else "resident"
    )
    assert D.DiffusionBackend._native_resident_cache_plan_ok(backend, _fam(), ROCM, **kw) is False

    def boom(*a, **k):
        raise RuntimeError("no table")

    backend._seeded_pipeline_plan = boom
    assert D.DiffusionBackend._native_resident_cache_plan_ok(backend, _fam(), ROCM, **kw) is False
