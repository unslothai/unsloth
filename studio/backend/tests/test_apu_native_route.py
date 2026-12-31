# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ctypes
import mmap
import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_engine_router as r  # noqa: E402
from core.inference import diffusion_memory as dm  # noqa: E402
from core.inference import (  # noqa: E402
    diffusion_small_host,
    sd_cpp_args,
    sd_cpp_backend,
    sd_cpp_multigpu,
)
from core.inference.diffusion_device import DiffusionDeviceTarget  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402

from .test_diffusion_apu_pool_offload import _pc  # noqa: E402

MIB = 1024**2
KLEIN = ("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf", 2484)
KLEIN_BF16 = (KLEIN[0], "flux-2-klein-4b-BF16.gguf", 7392)
Z = ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf", 3672)
Z_Q8 = (Z[0], "z-image-turbo-Q8_0.gguf", 6890)
KLEIN3 = ("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf", 3497)
QWEN = ("unsloth/Qwen-Image-2512-GGUF", "qwen-image-2512-Q4_K_M.gguf", 12683)
QWEN21 = ("unsloth/Qwen-Image-2.1-GGUF", "qwen-image-2.1-Q4_K_M.gguf", 4005)
QWEN_Q8 = (QWEN[0], "qwen-image-2512-Q8_0.gguf", 20750)
PICKS = (QWEN21, KLEIN, KLEIN_BF16, Z, Z_Q8, KLEIN3, QWEN, QWEN_Q8)


@pytest.fixture
def ryzen(monkeypatch):
    from core.inference import mac_native_route as route
    from core.inference.llama_cpp import LlamaCppBackend

    for name in (
        "UNSLOTH_DIFFUSION_ENGINE",
        "UNSLOTH_DIFFUSION_SD_CPP",
        "UNSLOTH_DIFFUSION_APU_NATIVE_WHEN_SHORT",
        "UNSLOTH_DIFFUSION_SD_CPP_DEVICE",
    ):
        monkeypatch.delenv(name, raising = False)

    def use(
        ram_gib,
        windows = False,
        integrated = True,
        pool = None,
    ):
        pool = pool or ram_gib * (0.375 if windows else 0.5)
        _pc(
            monkeypatch,
            ram_gib = ram_gib,
            pool_gib = pool,
            integrated = integrated,
            platform = "win32" if windows else "linux",
        )
        if windows:
            monkeypatch.setattr(
                dm, "windows_apu_share_mib", lambda *_a, whole = False: (int(pool * 1024),) * 2
            )
        monkeypatch.setattr(dm, "_system_memory_mib", lambda: (ram_gib * 1024, 0))
        monkeypatch.setattr(
            "core.inference.host_pinning.rocm_is_integrated", lambda *_a: integrated
        )
        monkeypatch.setattr(route, "_LARGEST", {})
        monkeypatch.setattr(dm, "_apu_dedicated_mib", 0)
        monkeypatch.delenv("UNSLOTH_SD_CPP_TEXT_ENCODER_QUANT", raising = False)
        monkeypatch.setattr(LlamaCppBackend, "_torch_is_rocm", staticmethod(lambda _torch: True))
        target = DiffusionDeviceTarget(
            device = "cuda",
            dtype = torch.bfloat16,
            backend = "rocm",
            vendor = "amd",
            supports_model_cpu_offload = True,
            supports_default_torch_compile = False,
            supports_pinned_transfer = False,
        )
        for module in (r, route):
            monkeypatch.setattr(module, "resolve_diffusion_device_target", lambda *_a, **_k: target)
        monkeypatch.setattr(route, "_GGUF_BYTES", {(p[0], p[1]): p[2] * MIB for p in PICKS})

    monkeypatch.setattr(r, "native_binary_installed", lambda **_: True)
    return use


def _outgrows(pick, **kwargs):
    from core.inference.mac_native_route import gguf_outgrows_torch
    kwargs.setdefault("model_kind", "gguf")
    return gguf_outgrows_torch(detect_family(pick[0]), pick[0], pick[1], **kwargs)


@pytest.mark.parametrize("windows", [False, True])
@pytest.mark.parametrize(
    "ram_gib, pick, native",
    [
        (16, KLEIN, True),
        (16, KLEIN3, True),
        (16, Z, None),
        (16, QWEN21, None),
        (32, KLEIN, False),
        (32, KLEIN3, False),
        (32, Z, False),
        (64, QWEN, False),
        (8, KLEIN, False),
        (16, KLEIN_BF16, False),
        (16, Z_Q8, False),
        (16, QWEN, False),
    ],
)
def test_the_rule_per_pc(ryzen, ram_gib, pick, native, windows):
    ryzen(ram_gib, windows)
    assert _outgrows(pick) is (native if native is not None else not windows)


def _real_windows_pc(ryzen, monkeypatch, gb):
    ram = gb * 1024 - 820
    shared = int(min(0.8 * ram, max(ram - 16384, ram / 2)))
    pool = int(0.75 * shared) + 512
    ryzen(gb, windows = True, pool = pool / 1024)
    monkeypatch.setattr(dm, "_system_memory_mib", lambda: (ram, 0))
    monkeypatch.setattr(
        dm, "windows_apu_share_mib", lambda *_a, whole = False: (shared if whole else pool,) * 2
    )


@pytest.mark.parametrize(
    "gb, repo, name, mib, native",
    [
        (24, "vantagewithai/Krea-2-Turbo-GGUF", "krea2_turbo-Q3_K_M.gguf", 5736, True),
        (24, "vantagewithai/Krea-2-Turbo-GGUF", "krea2_turbo-Q4_K_M.gguf", 7139, False),
        (16, "vantagewithai/Krea-2-Turbo-GGUF", "krea2_turbo-Q3_K_M.gguf", 5736, False),
        (32, "vantagewithai/Krea-2-Turbo-GGUF", "krea2_turbo-Q4_K_M.gguf", 7139, False),
        (24, "unsloth/FLUX.1-dev-GGUF", "flux1-dev-Q4_K_M.gguf", 6611, True),
        (24, "unsloth/FLUX.1-dev-GGUF", "flux1-dev-Q8_0.gguf", 12446, False),
        (24, "unsloth/FLUX.1-Kontext-dev-GGUF", "flux1-kontext-dev-Q4_K_S.gguf", 6482, True),
        (32, "unsloth/Qwen-Image-2512-GGUF", "qwen-image-2512-Q3_K_M.gguf", 8595, True),
        (32, "unsloth/Qwen-Image-Edit-2511-GGUF", "qwen-image-edit-2511-Q3_K_M.gguf", 9461, True),
        (32, "unsloth/Qwen-Image-Layered-GGUF", "qwen-image-layered-Q3_K_M.gguf", 8596, True),
        (48, "unsloth/FLUX.2-dev-GGUF", "flux2-dev-Q3_K_M.gguf", 15096, True),
        (64, "unsloth/FLUX.2-dev-GGUF", "flux2-dev-Q4_K_M.gguf", 19035, False),
    ],
)
def test_larger_models_on_larger_windows_pcs(ryzen, monkeypatch, gb, repo, name, mib, native):
    from core.inference import mac_native_route as route

    _real_windows_pc(ryzen, monkeypatch, gb)
    monkeypatch.setitem(route._GGUF_BYTES, (repo, name), mib * MIB)
    assert _outgrows((repo, name)) is native


def test_every_family_the_engine_may_take_over_has_its_encoder_size(monkeypatch):
    from core.inference import diffusion_families as families
    from core.inference import mac_native_route as route

    small = lambda tag: monkeypatch.setattr(route, "sd_cpp_text_encoder_quant", lambda: tag)  # noqa: E731
    sizes = {}
    for fam in families._FAMILIES:
        if not families.family_sd_cpp_supported(fam):
            continue
        if fam.single_file_is_pipeline:
            continue
        for base in (fam.base_repo, *(fam.named_variant_bases or ())):
            for tag in (None, "Q4_K_M", "BF16"):
                small(tag)
                mib = route._windows_encoder_mib(fam, base)
                assert mib, f"{fam.name} ({base}) has no size in _ENGINE_ENCODER_MIB"
                encoders = fam.sd_cpp_text_encoders
                if "9b" in base.lower():
                    encoders = families._FLUX2_KLEIN_9B_SD_CPP_TEXT_ENCODERS
                files = families._with_text_encoder_quant(encoders, tag)
                assert sizes.setdefault(files, mib) == mib, f"{fam.name}: same files, other size"
    assert len(set(sizes.values())) == len(sizes)


def test_a_bf16_encoder_that_outgrows_the_ram_keeps_the_refusal(ryzen, monkeypatch):
    from core.inference import mac_native_route as route

    pick = ("unsloth/FLUX.2-dev-GGUF", "flux2-dev-Q3_K_M.gguf")
    _real_windows_pc(ryzen, monkeypatch, 48)
    monkeypatch.setitem(route._GGUF_BYTES, pick, 15096 * MIB)
    assert _outgrows(pick) is True
    monkeypatch.setenv("UNSLOTH_SD_CPP_TEXT_ENCODER_QUANT", "bf16")
    assert _outgrows(pick) is False


def test_linux_gguf_does_not_download_what_the_load_refuses(ryzen, monkeypatch, tmp_path):
    from core.inference import diffusion as d, mac_native_route
    from .test_diffusion_backend import (
        _FakePipeline,
        _FakeSibling,
        _FakeTransformer,
        _fake_hf_api,
    )

    # 64 GiB Ryzen PC with a 32 GiB graphics pool and 32 GiB of system RAM free.
    ryzen(64)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 32768)
    monkeypatch.setattr(dm, "_system_memory_mib", lambda: (65536, 32768))
    repo, name, _ = QWEN_Q8
    size, encoder, vae = 22_400_000_000, 8_970_000_000, 254_000_000
    base_files = [
        _FakeSibling("model_index.json", 500),
        _FakeSibling("text_encoder/model.safetensors", 16_600_000_000),
        _FakeSibling("vae/diffusion_pytorch_model.safetensors", vae),
        _FakeSibling("transformer/diffusion_pytorch_model.safetensors", 41_000_000_000),
    ]
    _fake_hf_api(
        monkeypatch,
        {
            repo: [_FakeSibling(name, size)],
            "Qwen/Qwen-Image": base_files,
            "Qwen/Qwen-Image-2512": base_files,
            "unsloth/Qwen-Image-FP8": [
                _FakeSibling("Qwen-Image-text_encoder-INT8-ConvRot.safetensors", encoder)
            ],
        },
    )
    monkeypatch.setattr(d, "_assert_base_repo_accessible", lambda *a, **k: None)
    backend = d.DiffusionBackend()
    target = r.resolve_diffusion_device_target()
    monkeypatch.setattr(backend, "_target_for_ordinal", lambda *a, **k: target)
    monkeypatch.setattr(backend, "_pick_device_and_dtype", lambda *a, **k: ("cuda", target.dtype))
    monkeypatch.setattr(d, "resolve_diffusion_device_target", lambda *a, **k: target)
    pick = dict(gguf_filename = name, model_kind = "gguf")
    monkeypatch.setitem(mac_native_route._GGUF_BYTES, (repo, name), size)
    assert not _outgrows(QWEN_Q8)
    for replaced, refused in ((None, False), (16384, False), (1300, True)):
        monkeypatch.setattr(dm, "replaceable_ram_mib", lambda memory, mib = replaced: mib)
        plan = backend.download_plan(repo, **pick)
        assert plan["total_bytes"] >= size + encoder + vae
        assert (plan["incompatible_code"] == dm.UNIFIED_OVERSIZE_REFUSAL_CODE) is refused

    with monkeypatch.context() as patch:
        patch.setenv("UNSLOTH_DIFFUSION_ALLOW_OVERSIZED_LOAD", "1")
        assert backend.download_plan(repo, **pick)["incompatible_code"] is None

    # Price the same files after the fetch, before allocating any weights.
    path = tmp_path / name
    path.write_bytes(b"GGUF")
    monkeypatch.setattr(backend, "_resolve_gguf_path", lambda *a, **k: str(path))
    monkeypatch.setattr(d, "file_size_mib", lambda f: size // MIB if str(f) == str(path) else None)
    monkeypatch.setattr(backend, "_companion_cache_bytes", lambda *a, **k: vae)
    monkeypatch.setattr(backend, "_text_encoder_cache_bytes", lambda *a, **k: 0)
    monkeypatch.setattr(
        backend,
        "_precast_text_encoder_mib",
        lambda *a, **k: (encoder // MIB, ("text_encoder",), True),
    )
    diffusers = ModuleType("diffusers")  # absent in CI
    diffusers.QwenImagePipeline = _FakePipeline
    diffusers.QwenImageTransformer2DModel = _FakeTransformer
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    with pytest.raises(dm.UnifiedMemoryShortfallError):
        backend.load_pipeline(repo, **pick)


def test_a_chat_model_locked_in_ram_counts_as_replaceable(monkeypatch, tmp_path):
    if not sys.platform.startswith("linux"):
        pytest.skip("reads /proc")
    size = 4 * MIB
    path = tmp_path / "chat.gguf"
    path.write_bytes(b"x" * size)
    memory = SimpleNamespace(total_mib = 0, free_mib = 0)
    monkeypatch.setattr(dm, "_cgroup_memory_limit_mib", lambda: None)
    libc = ctypes.CDLL(None, use_errno = True)
    with open(path, "r+b") as handle, mmap.mmap(handle.fileno(), size) as weights:
        view = ctypes.c_char.from_buffer(weights)
        try:
            assert weights[:] == b"x" * size  # mapped before the first reading
            before = dm.replaceable_ram_mib(memory)
            if libc.mlock(ctypes.byref(view), ctypes.c_size_t(size)):
                pytest.skip("this host does not allow locked memory")
            assert dm.replaceable_ram_mib(memory) >= before + 3
        finally:
            del view


def test_the_plan_and_the_load_pick_the_native_engine(ryzen):
    ryzen(16)
    fam = detect_family(KLEIN[0])
    pick = dict(model_kind = "gguf", gguf_filename = KLEIN[1])
    assert r.predict_engine(fam, **pick) == "diffusers"
    assert r.predict_engine(fam, **pick, outgrows_torch = _outgrows(KLEIN)) == "sd_cpp"
    assert (
        r.predict_engine(fam, **pick, outgrows_torch = _outgrows(KLEIN), engine = "diffusers")
        == "diffusers"
    )


def test_the_plan_refuses_what_the_load_refuses_without_an_engine(ryzen, monkeypatch):
    ryzen(16)
    monkeypatch.setattr(r, "native_binary_installed", lambda **_: False)
    monkeypatch.setattr(r, "_install_allowed", lambda: False)
    fam = detect_family(KLEIN[0])
    pick = dict(model_kind = "gguf", gguf_filename = KLEIN[1])
    assert r.predict_engine(fam, **pick) == "diffusers"
    with pytest.raises(ValueError, match = "native sd.cpp engine cannot load this model here"):
        r.predict_engine(fam, **pick, outgrows_torch = True)


def test_the_page_learns_which_files_load(ryzen):
    from core.inference.mac_native_route import largest_gguf_gib

    ryzen(16)
    linux = largest_gguf_gib()
    ryzen(16, windows = True)
    windows = largest_gguf_gib()
    for repo, name, mib in PICKS[:-2]:
        if repo.lower() not in linux:
            continue
        for limits, on_windows in ((linux, False), (windows, True)):
            ryzen(16, on_windows)
            assert (mib / 1024 <= limits[repo.lower()]) is _outgrows((repo, name)), name
    ryzen(32)
    assert largest_gguf_gib() == {}
    ryzen(16, integrated = False)
    assert largest_gguf_gib() == {}


@pytest.mark.parametrize("windows", [False, True])
def test_every_image_gguf_that_is_offered_has_a_limit(ryzen, windows):
    from core.inference.mac_native_route import largest_gguf_gib
    from core.inference.media_offers import offered_ggufs

    ryzen(16, windows = windows)
    limits = largest_gguf_gib()
    assert {repo.lower() for repo in offered_ggufs(video = False)} == set(limits)
    for size in ("4b", "9b"):
        klein, base = (f"unsloth/flux.2-klein-{name}{size}-gguf" for name in ("", "base-"))
        assert limits[base] == limits[klein] > 0


def test_the_refusal_on_a_larger_linux_ryzen_names_the_size_that_loads(ryzen, monkeypatch):
    from core.inference import mac_native_route as route
    from core.inference.diffusion import DiffusionBackend

    repo, limit = "unsloth/Qwen-Image-Edit-GGUF", 13.5
    ryzen(32)
    monkeypatch.setattr(
        DiffusionBackend,
        "_target_for_ordinal",
        lambda *_a, **_k: route.resolve_diffusion_device_target(),
    )
    fam = detect_family(repo)
    assert route.largest_gguf_gib() == {}
    assert route.largest_gguf_gib_of(fam, fam.base_repo) == limit
    for gib, native in ((13.4, True), (13.6, False)):
        monkeypatch.setitem(route._GGUF_BYTES, (repo, "a.gguf"), int(gib * 1024) * MIB)
        assert _outgrows((repo, "a.gguf")) is native
    files = [("a.gguf", 14 * 1024 * MIB), ("text_encoder/model.safetensors", 8801 * MIB)]
    message = DiffusionBackend().declared_footprint_shortfall(
        fam, repo, fam.base_repo, kind = "gguf", declared_files = files, gguf_filename = "a.gguf"
    )
    assert "A quant whose own GGUF file has at most 14.4 GB loads on this device" in message


def test_a_16_gb_windows_pc_takes_the_small_text_encoder(ryzen, monkeypatch):
    from core.inference.diffusion_families import sd_cpp_text_encoders_for

    names = lambda: [  # noqa: E731
        sd_cpp_text_encoders_for(detect_family(p[0]), p[0], p[1])[0][1] for p in (KLEIN, Z)
    ]
    ryzen(16, windows = True)
    assert names() == ["Qwen3-4B-Q4_K_M.gguf"] * 2
    monkeypatch.setenv("UNSLOTH_SD_CPP_TEXT_ENCODER_QUANT", "q8_0")
    assert names() == ["Qwen3-4B-Q8_0.gguf"] * 2
    for pc in (dict(ram_gib = 16), dict(ram_gib = 32, windows = True)):
        ryzen(**pc)
        assert names() == ["Qwen3-4B-BF16.gguf"] * 2


def test_a_16_gb_windows_pc_never_falls_back_to_the_cached_bf16_encoder(ryzen):
    from core.inference.diffusion_families import sd_cpp_text_encoder_cached_alternatives as others
    from core.inference.diffusion_families import sd_cpp_text_encoders_for

    def cached():
        repo, name, kind = sd_cpp_text_encoders_for(detect_family(KLEIN[0]), KLEIN[0], KLEIN[1])[0][
            :3
        ]
        return others(repo, name, kind)

    ryzen(16, windows = True)
    assert cached() == ("Qwen3-4B-Q8_0.gguf",)
    ryzen(32, windows = True)
    assert cached() == ("Qwen3-4B-Q8_0.gguf", "Qwen3-4B-Q4_K_M.gguf")


def test_a_failed_engine_download_is_named_instead_of_pytorchs_refusal(ryzen, monkeypatch):
    ryzen(16)

    def failed(**_):
        sd_cpp_backend.note_native_start_failure("install", "the download was refused")

    monkeypatch.setattr(r, "ensure_sd_server_binary", failed)
    monkeypatch.setattr(r, "ensure_sd_cpp_binary", failed)
    activated = []
    monkeypatch.setattr(r, "_activate", lambda *a: activated.append(a))
    with pytest.raises(ValueError, match = "the download was refused.*more memory than this PC"):
        r.select_and_activate_engine(
            detect_family(KLEIN[0]),
            model_kind = "gguf",
            gguf_filename = KLEIN[1],
            outgrows_torch = _outgrows(KLEIN),
        )
    assert not activated


def test_what_keeps_pytorch(ryzen, monkeypatch):
    ryzen(16, integrated = False)
    assert _outgrows(KLEIN) is False
    ryzen(16)
    assert _outgrows(KLEIN, load_blocker = "a picked precision") is False
    assert _outgrows(KLEIN, allow_oversized = True) is False
    assert _outgrows(KLEIN, base_repo = "someone/my-klein") is False
    assert _outgrows(KLEIN) is True
    monkeypatch.setenv("UNSLOTH_DIFFUSION_APU_NATIVE_WHEN_SHORT", "0")
    assert _outgrows(KLEIN) is False


@pytest.fixture
def engine_host(monkeypatch, tmp_path):
    monkeypatch.delenv(sd_cpp_args.SD_CPP_MMAP_ENV, raising = False)
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr(sd_cpp_backend, "_RAM_SETTLE_S", 0.0)
    monkeypatch.setattr(sd_cpp_args, "sd_cpp_mmap_keeps_cpu_repack", lambda _binary: True)
    monkeypatch.setattr(sd_cpp_args, "sd_cpp_supports_flag", lambda *_a: True)
    monkeypatch.setattr(sd_cpp_args, "sd_cpp_vae_tile_size_in_pixels", lambda _binary: True)
    monkeypatch.setattr(sd_cpp_backend, "binary_accelerator", lambda _binary: "vulkan")
    monkeypatch.setattr(diffusion_small_host, "host_commit_mib", lambda: None)
    monkeypatch.setattr(dm, "_apu_dedicated_mib", 0)
    sizes = {"diffusion_model": 2484, "llm": 7678, "vae": 160}
    monkeypatch.setattr(sd_cpp_multigpu, "file_mib", lambda path: sizes.get(path, 0))

    def flags(
        free_mib,
        integrated = True,
        device = "cuda",
        offload = (),
        gpu_mib = 7500,
    ):
        monkeypatch.setattr(
            "core.inference.host_pinning.rocm_is_integrated", lambda *_a: integrated
        )
        monkeypatch.setattr(diffusion_small_host, "host_ram_mib", lambda: (16 * 1024, free_mib))
        monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: free_mib)
        monkeypatch.setattr(dm, "_cuda_memory_reading", lambda _b, **_k: (gpu_mib, 7800, "", None))
        return sd_cpp_backend._with_mmap_when_ram_short(
            offload,
            sd_cpp_args.SdCppModelFiles(**{k: k for k in sizes}),
            "/x/sd-server",
            device,
            threading.Event(),
            "flux.2-klein",
        )

    return flags


SHARED = ("--clip-on-cpu", "--params-backend", "te=cpu", "--mmap", "--diffusion-fa")
WINDOWS = ("--clip-on-cpu", "--params-backend", "te=cpu", "--diffusion-fa")


def _tile(px):
    return ("--vae-tiling", "--vae-tile-size", str(px))


def test_the_decode_takes_tiles_that_fit_beside_the_image_model(engine_host, monkeypatch):
    assert engine_host(11000, gpu_mib = 5200) == SHARED + _tile(768)
    assert engine_host(7000) == SHARED + _tile(768)
    assert engine_host(4000) == SHARED + _tile(256)


@pytest.mark.parametrize("ram_gb", [16, 64])
def test_windows_counts_a_mapped_file_as_used(engine_host, monkeypatch, ram_gb):
    monkeypatch.setattr("sys.platform", "win32")
    monkeypatch.setattr(dm, "_system_memory_mib", lambda: (ram_gb * 1024, None))
    monkeypatch.setattr(dm, "windows_apu_share_mib", lambda *_a, whole = False: (7500, 7800))
    if ram_gb == 16:
        assert engine_host(13000) == WINDOWS + _tile(256)
        assert engine_host(16466) == WINDOWS + _tile(1024)
    else:
        assert engine_host(13000) == SHARED + _tile(256)
        assert engine_host(13500) == WINDOWS + _tile(512)
        assert engine_host(16466) == ()


def test_a_shared_gpu_short_of_ram_reads_the_text_encoder_from_its_file(engine_host):
    assert engine_host(11000) == SHARED + _tile(1024)
    assert engine_host(16466) == ()
    assert engine_host(16465) == SHARED + _tile(1024)
    assert engine_host(None) == ()


def test_the_rocm_build_always_has_flash_attention(engine_host, monkeypatch):
    monkeypatch.setattr(sd_cpp_backend, "binary_accelerator", lambda _binary: "rocm")
    assert engine_host(11000) == SHARED[:-1] + _tile(1024)


def test_the_processor_fallback_drops_them():
    for flags in (SHARED, WINDOWS):
        assert sd_cpp_backend._cpu_backend_offload(flags + _tile(768), None, None) == []


def test_cards_and_picked_memory_modes_are_unchanged(engine_host):
    assert engine_host(11000, integrated = False) == ()
    assert engine_host(11000, device = "cpu") == ()
    assert engine_host(11000, device = "vulkan") == ()
    assert engine_host(60000, offload = ("--offload-to-cpu",)) == ("--offload-to-cpu",)


def test_the_card_the_user_picked_decides(ryzen, monkeypatch):
    ryzen(16)
    shared = dm._cuda_memory_reading
    card = (7900, 8176, "discrete_vram", None)
    seen = lambda own: lambda _b, *, ordinal = None: shared(_b) if ordinal == own else card  # noqa: E731
    monkeypatch.setattr(dm, "_cuda_memory_reading", seen(1))
    assert _outgrows(KLEIN) is False
    assert _outgrows(KLEIN, gpu_ordinal = 1) is True
    monkeypatch.setattr(dm, "_cuda_memory_reading", seen(None))
    assert _outgrows(KLEIN) is True
    assert _outgrows(KLEIN, gpu_ordinal = 0) is False


def test_memory_the_firmware_gives_the_gpu_counts_beside_the_ram(ryzen, monkeypatch):
    ryzen(12, pool = 9, windows = True)
    assert _outgrows(KLEIN) is False
    monkeypatch.setattr(dm, "_apu_dedicated_mib", 4096)
    assert _outgrows(KLEIN) is True
    assert dm.small_windows_radeon_pc() is True
    monkeypatch.setattr(dm, "_apu_dedicated_mib", 16 * 1024)
    assert dm.small_windows_radeon_pc() is False


@pytest.mark.parametrize("windows", [False, True])
def test_a_pc_that_gives_the_gpu_most_of_its_memory_keeps_pytorch(ryzen, monkeypatch, windows):
    ryzen(32, pool = 96, windows = windows)
    monkeypatch.setattr(dm, "_apu_dedicated_mib", 96 * 1024)
    for pick in (QWEN, QWEN_Q8, KLEIN_BF16):
        assert _outgrows(pick) is False, pick[1]


def test_memory_set_aside_for_the_gpu_holds_a_native_load(engine_host, monkeypatch):
    assert engine_host(12000, gpu_mib = 90000) != ()
    monkeypatch.setattr(dm, "_apu_dedicated_mib", 96 * 1024)
    assert engine_host(12000, gpu_mib = 90000) == ()
    assert engine_host(12000, gpu_mib = 2000) != ()


@pytest.mark.parametrize(
    ("card_gib", "ram_gib", "counted"), [(96, 31, 96), (0.5, 15, 0), (4, 28, 0), (None, 15, 0)]
)
def test_linux_counts_the_gpus_own_memory_only_where_pytorch_uses_it(
    monkeypatch, card_gib, ram_gib, counted
):
    from core.inference import video_minimax_h3

    size = None if card_gib is None else int(card_gib * 1024**3)
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr(dm, "_apu_dedicated_mib", None)
    monkeypatch.setattr(dm, "_system_memory_mib", lambda: (ram_gib * 1024, 0))
    monkeypatch.setattr(video_minimax_h3, "amdgpu_vram_reading", lambda: (size, size))
    assert dm.apu_dedicated_mib() == counted * 1024
