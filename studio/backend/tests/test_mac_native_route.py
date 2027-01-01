# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion as diffusion_module  # noqa: E402
from core.inference import diffusion_device as devmod  # noqa: E402
from core.inference import diffusion_engine_router as r  # noqa: E402
from core.inference import diffusion_memory as dm  # noqa: E402
from core.inference.diffusion_device import DiffusionDeviceTarget  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402

from .test_diffusion_routes import client  # noqa: E402, F401

MIB = 1024**2
# Metal's recommended working set per RAM size, MiB.
WORKING_SET = {8: 5461, 16: 10922, 18: 12288, 24: 16384, 32: 21845, 36: 27648, 48: 36864}
# Repo, file, MiB on the Hub.
KLEIN = ("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf", 3497)
KLEIN_Q2 = (KLEIN[0], "flux-3-image-klein-UD-Q2_K_XL.gguf", 2498)
QWEN21 = ("unsloth/Qwen-Image-2.1-GGUF", "qwen-image-2.1-Q4_K_M.gguf", 4005)
QWEN21_Q3 = (QWEN21[0], "qwen-image-2.1-Q3_K_M.gguf", 3022)
QWEN_Q5 = ("unsloth/Qwen-Image-2512-GGUF", "qwen-image-2512-Q5_0.gguf", 13734)
FLUX_Q2 = ("unsloth/FLUX.1-dev-GGUF", "flux1-dev-Q2_K.gguf", 3837)
QWEN = ("unsloth/Qwen-Image-2512-GGUF", "qwen-image-2512-Q4_K_M.gguf", 12683)
# The INT8 text encoder and the VAE PyTorch loads beside them, MiB in memory.
COMPANIONS = {KLEIN[0]: (5004, 160), QWEN21[0]: (8917, 644), QWEN[0]: (8559, 242)}


def _target(backend = "mps"):
    return DiffusionDeviceTarget(
        device = "cuda" if backend == "rocm" else backend,
        dtype = torch.bfloat16,
        backend = backend,
        vendor = {"mps": "apple", "rocm": "amd"}.get(backend, "nvidia"),
        supports_model_cpu_offload = backend == "cuda",
        supports_default_torch_compile = False,
        supports_pinned_transfer = False,
    )


@pytest.fixture
def mac(monkeypatch):
    for name in (
        "UNSLOTH_DIFFUSION_ENGINE",
        "UNSLOTH_DIFFUSION_SD_CPP",
        "UNSLOTH_DIFFUSION_SD_CPP_MPS",
        "UNSLOTH_DIFFUSION_MAC_NATIVE_WHEN_SHORT",
        dm.UNIFIED_OVERSIZE_ENV,
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX", "0")
    monkeypatch.setattr("utils.host_memory.cgroup_memory_budgets", lambda *_a, **_k: [])

    def use(
        gb,
        sizes = (KLEIN, KLEIN_Q2, QWEN21, QWEN21_Q3, QWEN, QWEN_Q5, FLUX_Q2),
        backend = "mps",
        free = None,
    ):
        answer = lambda *_a, **_k: _target(backend)  # noqa: E731
        monkeypatch.setattr(devmod, "resolve_diffusion_device_target", answer)
        monkeypatch.setattr(r, "resolve_diffusion_device_target", answer)
        total = gb * 1024
        room = total - 4096 if free is None else free
        monkeypatch.setattr(dm, "_system_memory_mib", lambda: (total, room))
        monkeypatch.setattr(dm, "_metal_working_set_mib", lambda: (WORKING_SET[gb], 0))
        hub = {(repo, name): mib * MIB for repo, name, mib in sizes}
        monkeypatch.setattr(r, "native_binary_installed", lambda **_: True)
        monkeypatch.setattr(r, "ensure_sd_server_binary", lambda **_: "/x/sd-server")
        monkeypatch.setattr(r, "ensure_sd_cpp_binary", lambda **_: None)
        monkeypatch.setattr(r, "_server_binary_runnable", lambda *_a, **_k: True)
        monkeypatch.setattr(r, "usable_or_recorded_failure", lambda binary, *_a: binary)
        monkeypatch.setattr(r, "sd_cpp_binary_runs_family", lambda *_a: True)
        try:
            from core.inference import mac_native_route as route
        except ImportError:
            return
        monkeypatch.setattr(route, "resolve_diffusion_device_target", answer)
        monkeypatch.setattr(route, "_GGUF_BYTES", {})
        monkeypatch.setattr(route, "_hub_bytes", lambda repo, name, _t: hub.get((repo, name), 0))
        monkeypatch.setattr("core.inference.gpu_residency._cached_pick", lambda *_a: None)

    return use


def _outgrows(pick, **kwargs):
    from core.inference.mac_native_route import gguf_outgrows_torch
    kwargs.setdefault("model_kind", "gguf")
    return gguf_outgrows_torch(detect_family(pick[0]), pick[0], pick[1], **kwargs)


@pytest.mark.parametrize(
    "gb, pick, native",
    [
        (16, KLEIN, True),
        (18, KLEIN, True),
        (24, KLEIN, False),
        (16, QWEN21, True),
        (24, QWEN21, True),
        (32, QWEN21, False),
        (48, QWEN21, False),
        # They fit PyTorch with 4 GiB in use, by a few hundred MiB.
        (24, QWEN21_Q3, False),
        (24, FLUX_Q2, False),
        (36, QWEN_Q5, False),
        # The native engine would read the image model from the disk in every step.
        (8, KLEIN, False),
        (8, KLEIN_Q2, False),
        (16, QWEN, False),
        (18, QWEN, False),
        (24, QWEN, True),
        (32, QWEN, True),
    ],
)
def test_the_rule_per_mac(mac, gb, pick, native):
    mac(gb)
    assert _outgrows(pick) is native


@pytest.mark.parametrize(
    "gb, pick, refused",
    [
        (16, KLEIN, True),
        (18, KLEIN, True),
        (16, QWEN21, True),
        (24, QWEN21, True),
        (24, QWEN21_Q3, False),
        (36, QWEN_Q5, False),
    ],
)
def test_only_what_the_pytorch_load_refuses_with_4_gib_in_use_moves(
    mac, monkeypatch, gb, pick, refused
):
    mac(gb, free = (gb - 4) * 1024)
    repo, name, mib = pick
    encoder, vae = COMPANIONS[repo]
    monkeypatch.setattr(diffusion_module, "file_size_mib", lambda _path: mib)
    fam = detect_family(repo)
    backend = diffusion_module.DiffusionBackend()
    monkeypatch.setattr(backend, "_companion_cache_bytes", lambda *_a, **_k: vae * MIB)
    monkeypatch.setattr(backend, "_text_encoder_cache_bytes", lambda *_a, **_k: 0)
    monkeypatch.setattr(
        backend, "_precast_text_encoder_mib", lambda *_a, **_k: (encoder, ("text_encoder",), True)
    )
    plan = backend._plan_memory(
        _target(),
        name,
        fam.base_repo,
        fam,
        None,
        False,
        kind = "gguf",
        repo_id = repo,
        text_encoder_quant = "int8",
    )
    plan = backend._resident_sized_plan(plan, fam, fam.base_repo, _target(), "gguf")
    assert _outgrows(pick) is refused
    if not refused:
        dm.raise_on_unified_memory_shortfall(plan, family = fam.name)
        return
    with pytest.raises(dm.UnifiedMemoryShortfallError, match = "of memory for its weights"):
        dm.raise_on_unified_memory_shortfall(plan, family = fam.name)


def test_every_family_with_a_hosted_encoder_has_its_exact_size():
    from core.inference import diffusion_families as families
    from core.inference.diffusion_precision import resolve_te_quant_request
    from core.inference.diffusion_te_prequant import te_prequant_sources_for_base
    from core.inference.mac_native_route import _HOSTED_COMPANIONS_MIB

    hosted = set()
    for fam in families._FAMILIES:
        if not families.family_sd_cpp_supported(fam) or fam.native_transformer_files_only:
            continue
        mode, _auto = resolve_te_quant_request(None, fam.te_quant_auto)
        for target in (_target(), _target("rocm")):
            if te_prequant_sources_for_base(fam, fam.base_repo, te_quant_mode = mode, target = target):
                hosted.add(fam.name)
    assert hosted == set(_HOSTED_COMPANIONS_MIB)


def _body(pick, **more):
    return {"model_path": pick[0], "gguf_filename": pick[1], "model_kind": "gguf", **more}


def _engine(name, seen):
    def begin_load(model_path, **kwargs):
        seen.append(name)
        return {"loaded": False, "loading": True, "repo_id": model_path}

    return SimpleNamespace(
        begin_load = begin_load,
        unload = lambda *_a, **_k: None,
        preflight_base_access = lambda *_a, **_k: None,
        status = lambda: {"loaded": False, "repo_id": None},
        load_progress = lambda: {"phase": None},
        download_plan = lambda *_a, **_k: seen.append(name) or {"entries": [], "total_bytes": 0},
        _state = None,
    )


@pytest.fixture
def real_choice(monkeypatch):
    """The real engine choice, before the ``client`` fixture replaces it."""
    kept = {n: getattr(r, n) for n in ("select_and_activate_engine", "predict_engine")}

    def restore(seen):
        engines = {n: _engine(n, seen) for n in ("diffusers", "sd_cpp")}
        for name, fn in kept.items():
            monkeypatch.setattr(r, name, fn)
        monkeypatch.setattr(r, "engine_for", engines.__getitem__)
        monkeypatch.setattr(
            r, "get_active_diffusion_engine", lambda: engines[r._active_engine_name]
        )
        torch_engine = diffusion_module.get_diffusion_backend()
        torch_engine.download_plan = engines["diffusers"].download_plan
        monkeypatch.setattr(
            "core.inference.sd_cpp_backend.get_sd_cpp_backend", lambda: engines["sd_cpp"]
        )

    return restore


@pytest.mark.parametrize(
    "gb, pick, engine", [(16, KLEIN, "sd_cpp"), (24, QWEN21, "sd_cpp"), (32, QWEN21, "diffusers")]
)
def test_the_plan_and_the_load_take_the_engine_that_fits(
    real_choice,
    client,
    mac,
    gb,
    pick,
    engine,  # noqa: F811
):
    seen: list = []
    real_choice(seen)
    mac(gb)
    plan = client.post("/api/inference/images/download-plan", json = _body(pick))
    assert plan.status_code == 200, plan.text
    load = client.post("/api/inference/images/load", json = _body(pick))
    assert load.status_code == 200, load.text
    assert seen == [engine, engine]


@pytest.mark.parametrize(
    "sizes, expected",
    [
        ((QWEN21_Q3[2], QWEN21[2]), ["diffusers", "sd_cpp"]),
        ((QWEN21[2], QWEN21_Q3[2]), ["sd_cpp", "diffusers"]),
    ],
)
def test_changed_local_gguf_is_sized_again(
    real_choice,
    client,
    mac,
    tmp_path,
    monkeypatch,
    sizes,
    expected,  # noqa: F811
):
    import struct

    from core.inference import gpu_residency
    from ._sparse_file import extend_sparse

    cached_pick = gpu_residency._cached_pick
    seen = []
    real_choice(seen)
    mac(24)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_MLX", raising = False)
    monkeypatch.setattr(gpu_residency, "_cached_pick", cached_pick)
    root = tmp_path / "Qwen-Image-2.1-GGUF"
    root.mkdir()
    name = "qwen-image-2.1.gguf"
    body = _body((str(root), name))
    for size in sizes:
        replacement = root / "new.gguf"
        with replacement.open("wb") as handle:
            handle.write(struct.pack("<4sIQQ", b"GGUF", 3, 0, 0))
            extend_sparse(handle, size * MIB)
        replacement.replace(root / name)
        for endpoint in ("download-plan", "load"):
            reply = client.post("/api/inference/images/" + endpoint, json = body)
            assert reply.status_code == 200, reply.text
    assert seen == [engine for engine in expected for _ in range(2)]


def test_load_anyway_still_takes_pytorch(real_choice, client, mac, monkeypatch):  # noqa: F811
    seen: list = []
    real_choice(seen)
    mac(16)
    body = _body(KLEIN, allow_oversized_load = True)
    for route in ("download-plan", "load"):
        answer = client.post(f"/api/inference/images/{route}", json = body)
        assert answer.status_code == 200, answer.text
    assert seen == ["diffusers", "diffusers"]
    assert _outgrows(KLEIN) is True
    monkeypatch.setenv(dm.UNIFIED_OVERSIZE_ENV, "1")
    assert _outgrows(KLEIN) is False


def test_pytorch_keeps_what_only_it_can_do_and_what_the_user_picked(mac, monkeypatch):
    mac(16)
    fam = detect_family(KLEIN[0])
    assert _outgrows(KLEIN, load_blocker = "a picked precision") is False
    assert _outgrows(KLEIN, model_kind = "pipeline") is False
    for custom in ("someone/my-klein", "/models/my-klein"):
        assert _outgrows(KLEIN, base_repo = custom) is False
    for published in (fam.base_repo, "unsloth/flux-3-image-klein-FP8"):
        assert _outgrows(KLEIN, base_repo = published) is True
    assert (
        r.predict_engine(fam, model_kind = "gguf", engine = "diffusers", outgrows_torch = True)
        == "diffusers"
    )
    monkeypatch.setattr("core.inference.diffusion_lora.supports_lora", lambda **_: False)
    assert _outgrows(KLEIN, with_loras = True) is False
    monkeypatch.setenv("UNSLOTH_DIFFUSION_SD_CPP", "0")
    assert r.predict_engine(fam, model_kind = "gguf", outgrows_torch = True) == "diffusers"


def test_the_switch_an_unread_size_and_other_devices_keep_pytorch(mac, monkeypatch):
    mac(16, sizes = ())
    assert _outgrows(KLEIN) is False
    mac(16, backend = "cuda")
    assert _outgrows(KLEIN) is False
    mac(16)
    assert _outgrows(KLEIN) is True
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MAC_NATIVE_WHEN_SHORT", "0")
    assert _outgrows(KLEIN) is False


def test_the_live_reading_is_what_it_was(mac):
    mac(24, free = 20480)
    memory = dm.snapshot_device_memory(_target())
    assert (memory.free_mib, memory.total_mib, memory.metal_working_set_mib) == (20480, 24576, None)
    mac(16, free = 9000)
    memory = dm.snapshot_device_memory(_target())
    assert (memory.free_mib, memory.total_mib, memory.metal_working_set_mib) == (9000, 10922, 10922)


def test_every_engine_choice_that_knows_the_file_passes_the_answer():
    root = Path(__file__).resolve().parents[1]
    for rel in (
        "routes/inference.py",
        "core/inference/gpu_residency.py",
        "core/inference/media_locality.py",
    ):
        source = (root / rel).read_text(encoding = "utf-8")
        for call in ast.walk(ast.parse(source)):
            if not isinstance(call, ast.Call):
                continue
            names = {getattr(call.func, "id", None), *(getattr(a, "id", None) for a in call.args)}
            if names & {"predict_engine", "select_and_activate_engine"}:
                assert "outgrows_torch" in ast.unparse(call), f"{rel}:{call.lineno}"


def test_a_stalled_hub_keeps_pytorch_and_never_holds_the_load(mac, monkeypatch):
    import httpx
    import huggingface_hub
    from core.inference import hub_reachability as hub
    from core.inference import mac_native_route as route

    ask = route._hub_bytes
    mac(16)
    monkeypatch.setattr(route, "_hub_bytes", ask)
    monkeypatch.setattr(hub, "_UNREACHABLE", {})
    asked = []

    def stalled(_self, _repo, **kwargs):
        asked.append(kwargs["timeout"])
        raise httpx.ReadTimeout("stalled")

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", stalled)
    assert [_outgrows(KLEIN), _outgrows(KLEIN)] == [False, False]
    assert asked == [hub.METADATA_TIMEOUT_SECONDS]


KLEIN_4B = ("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf", 2483)
KLEIN_4B_Q3 = (KLEIN_4B[0], "flux-2-klein-4b-Q3_K_M.gguf", 1974)


@pytest.mark.parametrize("gb", [8, 16, 18, 24, 32, 36])
def test_the_page_learns_which_files_load(mac, monkeypatch, gb):
    from core.inference import mac_native_route as route

    picks = (KLEIN, KLEIN_Q2, QWEN21, QWEN21_Q3, QWEN, QWEN_Q5, FLUX_Q2, KLEIN_4B, KLEIN_4B_Q3)
    mac(gb, sizes = picks)
    monkeypatch.setattr(route, "_LARGEST", {})
    limits = route.largest_gguf_gib()
    loads = {}
    for repo, name, mib in picks:
        fam = detect_family(repo)
        base = route.resolve_base_repo(fam, route.named_variant_base(fam, repo, name))
        loads[name] = _outgrows((repo, name)) or not route._outgrows(
            fam, base, mib * MIB, _target()
        )
        assert (mib / 1024 <= limits[repo.lower()]) is loads[name], (gb, name)
    if gb == 8:
        assert [name for name, ok in loads.items() if ok] == [KLEIN_4B_Q3[1]]


def test_the_page_keeps_its_own_rule_for_what_mlx_draws(mac, monkeypatch):
    from core.inference import mac_native_route as route

    mac(8)
    turbo = "unsloth/z-image-turbo-gguf"
    monkeypatch.setattr(route, "_LARGEST", {})
    assert route.largest_gguf_gib()[turbo] == 2
    monkeypatch.setattr(route, "_LARGEST", {})
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX", "auto")
    monkeypatch.setattr(r, "_mlx_host_refusal", lambda: None)
    monkeypatch.setattr(r, "_mlx_runtime_refusal", lambda: None)
    limits = route.largest_gguf_gib()
    assert turbo not in limits and limits[KLEIN[0].lower()] == 2


@pytest.mark.parametrize(
    "env, value",
    [
        ("UNSLOTH_DIFFUSION_MAC_NATIVE_WHEN_SHORT", "0"),
        ("UNSLOTH_DIFFUSION_ENGINE", "diffusers"),
        ("UNSLOTH_DIFFUSION_SD_CPP", "0"),
    ],
)
def test_without_the_native_engine_the_limit_is_pytorchs(mac, monkeypatch, env, value):
    from core.inference import mac_native_route as route

    mac(24)
    monkeypatch.setattr(route, "_LARGEST", {})
    both = route.largest_gguf_gib()[QWEN21[0].lower()]
    monkeypatch.setenv(env, value)
    assert QWEN21_Q3[2] / 1024 < route.largest_gguf_gib()[QWEN21[0].lower()] < both


def test_a_refused_file_names_the_size_that_loads(mac, monkeypatch):
    from core.inference import mac_native_route as route
    from core.inference.diffusion import DiffusionBackend

    answer = lambda *_a, **_k: _target()  # noqa: E731
    monkeypatch.setattr(DiffusionBackend, "_target_for_ordinal", answer)
    monkeypatch.setattr(route, "_LARGEST", {})
    mac(8)

    def refused(pick):
        repo, name, mib = pick
        fam = detect_family(repo)
        files = [(name, mib * MIB), ("text_encoder/model.safetensors", 7672 * MIB)]
        return DiffusionBackend().declared_footprint_shortfall(
            fam, repo, fam.base_repo, kind = "gguf", declared_files = files, gguf_filename = name
        )

    for pick in (KLEIN_4B, KLEIN):
        message = refused(pick)
        assert "A quant whose own GGUF file has at most 2.1 GB loads on this device" in message
        assert "lower quant" not in message
    monkeypatch.setattr(route, "largest_gguf_gib_of", lambda *_a: None)
    assert "a lower quant of the main model will not fit" in refused(KLEIN_4B)


@pytest.mark.parametrize(
    "gb, wan, ltx25", [(8, False, False), (24, False, False), (32, True, False)]
)
def test_the_video_page_learns_which_files_load(mac, monkeypatch, gb, wan, ltx25):
    from core.inference import mac_native_route as route

    mac(gb)
    monkeypatch.setattr(route, "_LARGEST", {})
    limits = route.largest_video_gguf_gib()
    assert (3.2 <= limits["unsloth/wan2.2-ti2v-5b-gguf"]) is wan
    assert (13.0 <= limits["unsloth/ltx-2.5-gguf"]) is ltx25
    assert limits["unsloth/ltx-2.3-gguf"] < 13.2
    assert "unsloth/minimax-h3-gguf" not in limits
    mac(gb, backend = "cuda")
    assert route.largest_video_gguf_gib() == {}


@pytest.mark.parametrize("gb", [24, 32, 36, 48])
def test_the_video_limits_are_the_loads_own_and_never_ask_the_hub(mac, monkeypatch, gb):
    import socket

    import core.inference.video as video
    from core.inference import diffusion_te_prequant as te
    from core.inference import mac_native_route as route
    from core.inference.video_families import detect_video_family

    asked = []

    def no_network(*args, **_kwargs):
        asked.append(args)
        raise OSError("offline")

    mac(gb)
    answer = lambda *_a, **_k: _target()  # noqa: E731
    monkeypatch.setattr(video, "resolve_diffusion_device_target", answer)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(te, "_confirmed_cache", {})
    monkeypatch.setattr(route, "_LARGEST", {})
    limits = route.largest_video_gguf_gib()
    assert asked == []

    def refused(repo, mib):
        fam = detect_video_family(repo)
        return video.VideoBackend()._shortfall_before_download(
            fam,
            kind = "gguf",
            base = fam.base_repo,
            scheme = None,
            checkpoint_bytes = mib * MIB,
            transformer_bytes = 0,
            text_encoder_quant = None,
            memory_mode = None,
            gpu_ordinal = None,
            hf_token = None,
            ltx25_dev = False,
        )

    for repo, gib in limits.items():
        assert not gib or refused(repo, int(gib * 1024)) is None
        assert refused(repo, int(gib * 1024) + 32) is not None


def test_a_failed_video_reading_is_not_kept_and_costs_no_picture_limit(mac, monkeypatch):
    import core.inference.video as video
    import main
    from core.inference import mac_native_route as route

    mac(32)
    monkeypatch.setattr(route, "_LARGEST", {})
    monkeypatch.setattr(main, "_media_stack_ready", lambda *_a: True)
    wan = "unsloth/wan2.2-ti2v-5b-gguf"
    with monkeypatch.context() as patch:
        patch.setattr(video, "_video_seed_plan", lambda *_a, **_k: None)
        limits = main._probe_media_gguf_limits()
        assert wan not in limits and limits[KLEIN[0].lower()] > 0
    assert main._probe_media_gguf_limits()[wan] > 3.2


def test_mlx_becoming_ready_lifts_a_kept_limit(mac, monkeypatch):
    from core.inference import mac_native_route as route

    mac(8)
    monkeypatch.setattr(route, "_LARGEST", {})
    assert "unsloth/z-image-turbo-gguf" in route.largest_gguf_gib()
    monkeypatch.setattr(route, "_mlx_draws", lambda fam: fam.name == "z-image")
    assert "unsloth/z-image-turbo-gguf" not in route.largest_gguf_gib()


H3_VIDEO = "unsloth/minimax-h3-gguf"


@pytest.fixture
def all_limits(mac, monkeypatch):
    import core.inference.video as video
    import main
    from core.inference import mac_native_route as route

    def ask(gb, **kwargs):
        mac(gb, **kwargs)
        monkeypatch.setattr(video, "resolve_diffusion_device_target", lambda *_a, **_k: _target())
        monkeypatch.setattr(main, "_media_stack_ready", lambda *_a: True)
        monkeypatch.setattr(route, "_LARGEST", {})
        return main._probe_media_gguf_limits()

    return ask


@pytest.mark.parametrize("gb", [8, 16, 24, 48])
def test_every_gguf_that_is_offered_has_a_limit(all_limits, gb):
    from core.inference import media_catalog, media_offers, video_families

    offered = {
        repo.lower() for video in (False, True) for repo in media_offers.offered_ggufs(video)
    }
    listed = {*media_catalog._IMAGE_GGUFS, *media_offers._UNLISTED_GGUFS}
    listed |= {fam.gguf_repo for fam in video_families._FAMILIES if fam.gguf_repo}
    assert {repo.lower() for repo in listed} <= offered
    # MiniMax-H3 reads a file of any size from the disk, see h3_gguf_host_fit.
    assert offered - set(all_limits(gb)) == {H3_VIDEO}


def test_the_refusal_names_the_limit_of_the_page_for_every_offer(all_limits, monkeypatch):
    from core.inference import media_offers
    from core.inference.diffusion import DiffusionBackend
    from core.inference.diffusion_families import named_variant_base, resolve_base_repo

    monkeypatch.setattr(DiffusionBackend, "_target_for_ordinal", lambda *_a, **_k: _target())
    limits = all_limits(16)
    asked = 0
    for repo in (*media_offers.offered_ggufs(video = False), "someone/Qwen-Image-Edit-GGUF"):
        fam = detect_family(repo)
        if fam.native_transformer_files_only:
            continue
        limit = limits.get(repo.lower(), limits["unsloth/qwen-image-edit-gguf"])
        files = [("big.gguf", 13 * 1024 * MIB), ("text_encoder/model.safetensors", 9000 * MIB)]
        message = DiffusionBackend().declared_footprint_shortfall(
            fam,
            repo,
            resolve_base_repo(fam, named_variant_base(fam, repo, None)),
            kind = "gguf",
            declared_files = files,
            gguf_filename = "big.gguf",
        )
        size = int(limit * 1.024**3 * 10) / 10
        assert (
            f"A quant whose own GGUF file has at most {size} GB loads on this device" in message
        ), repo
        assert "up to about" not in message and "lower quant" not in message
        asked += 1
    assert asked > 20


@pytest.mark.parametrize(
    "gb, says", [(16, "No GGUF of this model loads on this device"), (48, "at most 4.6 GB loads")]
)
def test_the_refusal_of_a_video_names_the_limit_of_the_page(all_limits, gb, says):
    from core.inference.video import VideoBackend
    from core.inference.video_families import detect_video_family

    limit = all_limits(gb)["unsloth/ltx-2-gguf"]
    assert (limit == 0) is (gb == 16)
    fam = detect_video_family("unsloth/LTX-2-GGUF")
    message = VideoBackend()._shortfall_before_download(
        fam,
        kind = "gguf",
        base = fam.base_repo,
        scheme = None,
        checkpoint_bytes = 12900 * MIB,
        transformer_bytes = 0,
        text_encoder_quant = None,
        memory_mode = None,
        gpu_ordinal = None,
        hf_token = None,
        ltx25_dev = False,
    )
    assert says in message


def test_a_model_that_only_the_native_engine_loads_has_the_native_engines_limit(
    all_limits, monkeypatch
):
    only_native = ("unsloth/moss-image-sft-gguf", "unsloth/minimax-h3-image-gguf")
    holds = all_limits(16)[KLEIN[0].lower()]
    assert [all_limits(16)[repo] for repo in only_native] == [holds] * 2
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MAC_NATIVE_WHEN_SHORT", "0")
    assert [all_limits(16)[repo] for repo in only_native] == [holds] * 2


@pytest.mark.parametrize(
    "repo, base",
    [
        ("someone/HunyuanImage-2.1-GGUF", None),
        ("unsloth/Qwen-Image-GGUF", "someone/custom-base"),
    ],
)
def test_a_model_of_unknown_size_gets_no_made_up_limit(all_limits, monkeypatch, repo, base):
    from core.inference.diffusion import DiffusionBackend

    monkeypatch.setattr(DiffusionBackend, "_target_for_ordinal", lambda *_a, **_k: _target())
    all_limits(8)
    fam = detect_family(repo)
    message = DiffusionBackend().declared_footprint_shortfall(
        fam,
        repo,
        base or fam.base_repo,
        kind = "gguf",
        declared_files = [
            ("a.gguf", 9 * 1024 * MIB),
            ("text_encoder/model.safetensors", 5000 * MIB),
        ],
        gguf_filename = "a.gguf",
    )
    assert "a lower quant of the main model will not fit" in message
    assert "A quant whose own GGUF" not in message and "No GGUF of this model" not in message


def test_a_diffusers_without_the_pipeline_keeps_the_limit(all_limits, monkeypatch):
    from core.inference import diffusion_families, media_offers

    full = all_limits(16)
    monkeypatch.setattr(diffusion_families, "family_selectable", lambda _fam: False)
    media_offers._models.cache_clear()
    try:
        assert all_limits(16) == full
    finally:
        media_offers._models.cache_clear()
