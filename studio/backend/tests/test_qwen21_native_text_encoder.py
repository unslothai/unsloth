# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import platform
import types

import pytest

pytest.importorskip("torch")

from core.inference import diffusion, diffusion_memory, diffusion_small_host, sd_cpp_args
from core.inference import diffusion_families as df
from core.inference import mac_native_route as route
from core.inference import sd_cpp_backend as bk
from core.inference.sd_cpp_engine import SdCppCancelled

REPO = "unsloth/Qwen3-VL-8B-Instruct-GGUF"
SMALL = "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf"
LARGE = "Qwen3-VL-8B-Instruct-Q8_0.gguf"
FULL = "Qwen3-VL-8B-Instruct-BF16.gguf"
SIZES = {SMALL: 5_148_699_488, LARGE: 8_709_520_224, "mmproj-F16.gguf": 1_159_030_336}
TURBO = "unsloth/Qwen-Image-2.1-Turbo-GGUF"
FAM = next(fam for fam in df._FAMILIES if fam.name == "qwen-image-2.1")
RTX_3090, RTX_5090, RTX_6000 = 24.0, 31.84, 47.99


def _gguf(quant):
    return f"qwen-image-2.1-turbo-{quant}.gguf"


@pytest.fixture
def pc(monkeypatch):
    def _pc(
        ram_gib,
        cards = (),
        on_disk = (),
        mac = False,
        machine = "x86_64",
    ):
        devices = [{"vendor": "amd", "memory_total_gb": 0.5}]
        devices += [{"vendor": "nvidia", "memory_total_gb": gib} for gib in cards]
        monkeypatch.setattr(bk, "_card_lookup_inventory", lambda: {"devices": devices})
        monkeypatch.setattr(platform, "machine", lambda: "arm64" if mac else machine)
        monkeypatch.setattr(sd_cpp_args, "apple_silicon_machine", lambda: mac)
        monkeypatch.setattr(
            diffusion_memory,
            "_system_memory_mib",
            lambda: (ram_gib and int(ram_gib * 1024), None),
        )
        monkeypatch.setattr(diffusion_memory, "_cgroup_memory_limit_mib", lambda: None)
        monkeypatch.setattr(
            diffusion.DiffusionBackend,
            "_hub_file_is_loadable",
            staticmethod(lambda repo, name, *_a, **_k: repo == REPO and name in on_disk),
        )

    monkeypatch.delenv(df.SD_CPP_TEXT_ENCODER_QUANT_ENV, raising = False)
    monkeypatch.delenv(diffusion_small_host.HOST_RAM_LIMIT_ENV, raising = False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising = False)
    monkeypatch.setattr(diffusion_memory, "small_windows_radeon_pc", lambda: False)
    return _pc


def _encoder(quant = "Q4_K_M", local_only = False):
    backend = bk.SdCppDiffusionBackend(engine = None)
    specs = backend._asset_specs(TURBO, _gguf(quant), FAM, local_only = local_only)
    assert (REPO, "mmproj-F16.gguf", "llm_vision") in specs
    return next(name for repo, name, kind in specs if kind == "llm" and repo == REPO)


@pytest.mark.parametrize(
    "ram_gib, cards, quant, name",
    [
        (31.2, (RTX_3090,), "Q4_K_M", LARGE),
        (31.2, (8.0,), "Q8_0", LARGE),
        (23.4, (RTX_3090,), "Q4_K_M", SMALL),
        (None, (RTX_3090,), "Q4_K_M", SMALL),
        (31.2, (RTX_3090,), "F16", SMALL),
        (31.2, (RTX_3090,), "FP16", SMALL),
        (31.2, (RTX_3090,), "F32", SMALL),
        (47.0, (RTX_3090,), "F16", LARGE),
        (47.0, (RTX_3090,), "FP16", LARGE),
    ],
)
def test_an_nvidia_pc_gets_8_bits_from_32_gb_of_ram(pc, ram_gib, cards, quant, name):
    pc(ram_gib, cards)
    assert _encoder(quant) == name


@pytest.mark.parametrize("ram_gib, name", [(31.2, SMALL), (47.0, SMALL), (62.5, LARGE)])
def test_a_shared_chip_or_no_card_keeps_4_bits_below_64_gb(pc, ram_gib, name):
    pc(ram_gib)
    assert _encoder() == name


@pytest.mark.parametrize(
    "card, quant, name",
    [
        (RTX_5090, "Q2_K", SMALL),
        (RTX_5090, "Q4_K_M", SMALL),
        (RTX_5090, "Q5_K_M", SMALL),
        (RTX_5090, "Q6_K", LARGE),
        (RTX_5090, "Q8_0", LARGE),
        (RTX_5090, "F16", LARGE),
        (RTX_6000, "Q4_K_M", LARGE),
    ],
)
def test_a_model_that_stays_on_a_32_gb_card_is_not_pushed_off_it(pc, card, quant, name):
    pc(94.0, (card,))
    assert _encoder(quant) == name


@pytest.mark.parametrize(
    "ram_gib, quant, name",
    [
        (24, "Q4_K_M", SMALL),
        (32, "Q4_K_M", SMALL),
        (36, "Q4_K_M", LARGE),
        (36, "F16", SMALL),
        (48, "F16", LARGE),
    ],
)
def test_a_mac_gets_8_bits_above_32_gb(pc, ram_gib, quant, name):
    pc(ram_gib, mac = True)
    assert _encoder(quant) == name


def test_a_card_that_is_hidden_shares_the_ram_or_has_no_size_is_no_card(pc, monkeypatch):
    pc(47.0, (RTX_3090,), machine = "aarch64")
    assert _encoder() == SMALL
    pc(47.0, (None,))
    assert _encoder() == SMALL
    pc(47.0)
    monkeypatch.setattr(
        bk,
        "_card_lookup_inventory",
        lambda: {
            "devices": [
                {
                    "vendor": "nvidia",
                    "memory_total_gb": 128.0,
                    "shared_memory_host_backed_gb": 128.0,
                }
            ]
        },
    )
    assert _encoder() == SMALL
    pc(47.0, (RTX_3090,))
    for mask in ("", "-1", "-1,0", "NoDevFiles", "0,0"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        assert _encoder() == SMALL, mask
    for mask in ("0", "0,-1", "GPU-abc123"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        assert _encoder() == LARGE, mask


@pytest.mark.parametrize(
    "host_gib, cards, cgroup_gib, quant, name",
    [
        (128.0, (RTX_3090,), 24, "Q4_K_M", SMALL),
        (128.0, (RTX_3090,), 32, "Q4_K_M", LARGE),
        (128.0, (), 32, "Q4_K_M", SMALL),
        (128.0, (), 64, "Q4_K_M", LARGE),
    ],
)
def test_a_container_memory_limit_caps_the_encoder_size(
    pc, monkeypatch, host_gib, cards, cgroup_gib, quant, name
):
    pc(host_gib, cards)
    monkeypatch.setattr(diffusion_memory, "_cgroup_memory_limit_mib", lambda: cgroup_gib * 1024)
    assert _encoder(quant) == name


def test_host_ram_limit_env_caps_the_encoder_size(pc, monkeypatch):
    pc(128.0, (RTX_3090,))
    monkeypatch.setenv(diffusion_small_host.HOST_RAM_LIMIT_ENV, str(24 * 1024))
    assert _encoder() == SMALL


@pytest.mark.parametrize("on_disk, name", [((SMALL,), SMALL), ((SMALL, LARGE), LARGE)])
def test_a_4_bit_file_that_is_there_is_kept(pc, on_disk, name):
    pc(62.5, (RTX_3090,), on_disk)
    assert _encoder() == name


@pytest.mark.parametrize("value, name", [("q4_k_m", SMALL), ("q8_0", LARGE), ("bf16", FULL)])
def test_the_switch_of_the_other_encoders_works_here_too(pc, monkeypatch, value, name):
    pc(15 if value != "q4_k_m" else 94, (RTX_3090,))
    monkeypatch.setenv(df.SD_CPP_TEXT_ENCODER_QUANT_ENV, value)
    assert _encoder() == name


@pytest.mark.parametrize("ram_gib, held", [(15, LARGE), (64, FULL), (15, FULL)])
def test_offline_a_load_takes_the_file_that_is_there(pc, ram_gib, held):
    pc(ram_gib, (RTX_3090,), (held,))
    assert _encoder(local_only = True) == held


def test_offline_a_small_pc_prefers_8_bit_over_16_bit_when_both_are_cached(pc):
    pc(15, (RTX_3090,), (LARGE, FULL))
    assert _encoder(local_only = True) == LARGE


@pytest.mark.parametrize(
    "where, quant, name",
    [
        (dict(ram_gib = 31.2, cards = (RTX_3090,)), "Q4_K_M", LARGE),
        (dict(ram_gib = 31.2), "Q4_K_M", SMALL),
        (dict(ram_gib = 94.0, cards = (RTX_5090,)), "Q4_K_M", SMALL),
        (dict(ram_gib = 94.0, cards = (RTX_5090,)), "Q6_K", LARGE),
        (dict(ram_gib = 32, mac = True), "Q4_K_M", SMALL),
        (dict(ram_gib = 64, mac = True), "Q4_K_M", LARGE),
    ],
)
def test_the_size_before_the_download_is_that_of_the_file_this_pc_loads(
    pc, monkeypatch, where, quant, name
):
    pc(**where)
    engine = types.SimpleNamespace(binary = "/x/sd-cli", version = lambda: "stub")
    backend = bk.SdCppDiffusionBackend(engine = engine)
    fetched = []

    def sizes(by_repo, _token):
        return {(repo, n): SIZES.get(n, 0) for repo, names in by_repo.items() for n in names}

    def fetch(assets, *_a, **_k):
        fetched.extend(assets)
        raise SdCppCancelled("the files are known")

    monkeypatch.setattr(bk, "_assert_pick_is_not_speech", lambda *_a, **_k: None)
    monkeypatch.setattr(bk, "_fetch_repo_map", lambda specs, _token: {r: r for r, _f, _k in specs})
    monkeypatch.setattr(backend, "_preflight_companion_repos", lambda *_a, **_k: None)
    monkeypatch.setattr(backend, "_plan_file_sizes", sizes)
    monkeypatch.setattr(backend, "_resolve_backend", lambda: ("oneshot", None, engine))
    monkeypatch.setattr(backend, "_set_expected_bytes", lambda *_a, **_k: None)
    monkeypatch.setattr(backend, "_fetch_assets", fetch)

    plan = backend.download_plan(TURBO, gguf_filename = _gguf(quant))
    entry = next(e for e in plan["entries"] if e["repo_id"] == REPO)
    assert sorted(entry["files"]) == sorted([name, "mmproj-F16.gguf"])
    assert entry["bytes"] == SIZES[name] + SIZES["mmproj-F16.gguf"]

    backend._run_load(
        repo_id = TURBO,
        gguf_filename = _gguf(quant),
        base = FAM.base_repo,
        fam = FAM,
        hf_token = None,
        _load_token = backend._load_token,
    )
    assert [n for _repo, n, kind in fetched if kind == "llm"] == [name]


def test_deleting_a_model_keeps_every_file_a_load_may_want(pc):
    pc(64)
    names = {name for repo, name, _kind in df.sd_cpp_text_encoder_candidates(FAM) if repo == REPO}
    assert {SMALL, LARGE, FULL, "mmproj-F16.gguf"} <= names


@pytest.mark.parametrize(
    "ram_gib, quant, mib",
    [
        (31.5, None, 6015),
        (64, None, 9411),
        (64, "Q4_K_M", 9411),
        (64, "F16", 6015),
        (76, "F16", 9411),
    ],
)
def test_the_room_check_counts_the_file_that_is_loaded(pc, ram_gib, quant, mib):
    pc(ram_gib)
    gguf = _gguf(quant) if quant else None
    assert route._windows_encoder_mib(FAM, FAM.base_repo, gguf_filename = gguf) == mib


@pytest.mark.parametrize(
    "on_disk, mib",
    [
        ((FULL,), 16733),
        ((LARGE,), 9411),
        ((LARGE, FULL), 9411),
        ((SMALL, FULL), 6015),
    ],
)
def test_the_room_check_counts_the_cached_encoder_used_offline(pc, monkeypatch, on_disk, mib):
    pc(32.0, on_disk = on_disk)
    gguf = _gguf("Q4_K_M")
    assert route._windows_encoder_mib(FAM, FAM.base_repo, gguf_filename = gguf) == 6015
    assert (
        route._windows_encoder_mib(FAM, FAM.base_repo, gguf_filename = gguf, local_only = True) == mib
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert route._windows_encoder_mib(FAM, FAM.base_repo, gguf_filename = gguf) == mib


def test_offline_windows_apu_refuses_native_when_cached_bf16_encoder_outgrows_ram(pc, monkeypatch):
    pc(24.0, on_disk = (FULL,))
    target = types.SimpleNamespace(backend = "rocm")
    best = (types.SimpleNamespace(free_mib = 18000, total_mib = 18000), 18000)
    monkeypatch.setattr("sys.platform", "win32")
    monkeypatch.setattr(diffusion_memory, "apu_dedicated_mib", lambda: 2048)
    monkeypatch.setattr(diffusion_memory, "SHARED_GPU_KEEP_FREE_MIB", 1024)
    gguf_bytes = 4005 << 20
    assert (
        route._native_holds(
            FAM, FAM.base_repo, gguf_bytes, target, best, gguf_filename = _gguf("Q4_K_M")
        )
        is True
    )
    assert (
        route._native_holds(
            FAM,
            FAM.base_repo,
            gguf_bytes,
            target,
            best,
            gguf_filename = _gguf("Q4_K_M"),
            local_only = True,
        )
        is False
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert (
        route._native_holds(
            FAM, FAM.base_repo, gguf_bytes, target, best, gguf_filename = _gguf("Q4_K_M")
        )
        is False
    )


def test_a_4_bit_file_on_disk_downloads_nothing_and_loads_it(pc, monkeypatch):
    pc(64.0, (RTX_3090,), (SMALL, "mmproj-F16.gguf"))
    engine = types.SimpleNamespace(binary = "/x/sd-cli", version = lambda: "stub")
    backend = bk.SdCppDiffusionBackend(engine = engine)
    fetched = []

    def sizes(by_repo, _token):
        return {(repo, n): SIZES.get(n, 0) for repo, names in by_repo.items() for n in names}

    def fetch(assets, *_a, **_k):
        fetched.extend(assets)
        raise SdCppCancelled("the files are known")

    monkeypatch.setattr(bk, "_assert_pick_is_not_speech", lambda *_a, **_k: None)
    monkeypatch.setattr(bk, "_fetch_repo_map", lambda specs, _token: {r: r for r, _f, _k in specs})
    monkeypatch.setattr(backend, "_preflight_companion_repos", lambda *_a, **_k: None)
    monkeypatch.setattr(backend, "_plan_file_sizes", sizes)
    monkeypatch.setattr(backend, "_resolve_backend", lambda: ("oneshot", None, engine))
    monkeypatch.setattr(backend, "_set_expected_bytes", lambda *_a, **_k: None)
    monkeypatch.setattr(backend, "_fetch_assets", fetch)

    plan = backend.download_plan(TURBO, gguf_filename = _gguf("Q4_K_M"))
    assert all(e["repo_id"] != REPO for e in plan["entries"])
    backend._run_load(
        repo_id = TURBO,
        gguf_filename = _gguf("Q4_K_M"),
        base = FAM.base_repo,
        fam = FAM,
        hf_token = None,
        _load_token = backend._load_token,
    )
    assert [n for _repo, n, kind in fetched if kind == "llm"] == [SMALL]
