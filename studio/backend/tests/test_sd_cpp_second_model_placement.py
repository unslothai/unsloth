# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The next picture model starts with the flags of a first load: the old one's memory is free when it is placed."""

import types

import pytest

from core.inference import diffusion_memory, diffusion_small_host, sd_cpp_multigpu
from core.inference import sd_cpp_args as args_mod
from core.inference import sd_cpp_backend as bk
from core.inference.diffusion_families import detect_family
from core.inference.llama_cpp import LlamaCppBackend
from core.inference.sd_cpp_args import SdCppModelFiles
from utils import multi_model_settings

# Qwen-Image-2.1-Turbo Q4_K_M, its encoder and VAE in MiB; the old model held Z-Image-Turbo's 6,290.
SIZES = {"/m/dit.gguf": 4_005, "/m/vae.sft": 242, "/m/llm.gguf": 4_680}
OLD_MIB = 6_290
OFFLOADED = ("--offload-to-cpu", "--diffusion-fa", "--vae-tiling", "--vae-tile-size", "1024")


class _Server:
    def __init__(
        self,
        binary,
        on_stop = lambda: None,
    ):
        self.binary, self.on_stop, self.running = binary, on_stop, True

    def is_alive(self):
        return self.running

    def start(self, _files, **_kwargs):
        pass

    def stop(self):
        if self.running:
            self.running = False
            self.on_stop()


@pytest.fixture
def pc(monkeypatch):
    """A PC whose free RAM and card memory include what the running engine holds."""
    for name in ("CUDA_VISIBLE_DEVICES", bk.VULKAN_CARD_READING_ENV):
        monkeypatch.delenv(name, raising = False)
    binary = "/sd/sd-server"
    for module, name, answer in (
        (multi_model_settings, "get_multi_model_mode", "off"),
        (diffusion_memory, "_user_budget_reserve_mib", 0),
        (diffusion_small_host, "host_commit_mib", None),
        (args_mod, "sd_cpp_vae_tile_size_in_pixels", True),
        (args_mod, "sd_cpp_supports_flag", True),
        (args_mod, "gpu_offload_maps_weights", True),
        (bk.SdCppDiffusionBackend, "_resolve_backend", ("server", binary, None)),
        (bk, "ensure_sd_server_binary", binary),
        (bk, "_server_binary_runnable", True),
        (bk, "_server_previews", False),
    ):
        monkeypatch.setattr(module, name, lambda *_a, answer = answer, **_k: answer)
    monkeypatch.setattr(sd_cpp_multigpu, "file_mib", lambda path: SIZES.get(path, 0))
    monkeypatch.setattr(bk, "SdCppServer", _Server)
    monkeypatch.setattr(bk, "_base_sample_sigmas", lambda _r, base, *_a, **_k: (None, base))

    def make(
        build,
        ram_mib,
        free_mib,
        card_mib = 0,
        igpu = False,
        late_reads = 0,
        name = "Radeon",
    ):
        now = types.SimpleNamespace(ram = 0, card = 0, late = 0, reads = 0)

        def ram():
            now.reads += 1
            if now.late:
                now.late -= 1
                return ram_mib, free_mib - OLD_MIB
            return ram_mib, free_mib - now.ram

        def card(*_a):
            return card_mib - 1_024 - now.card, card_mib

        def row(_b = None):
            shown = {"index": 0, "is_igpu": igpu, "type_known": True, "name": name}
            return [{**shown, "free_mib": card()[0], "total_mib": card_mib}]

        device = "mps" if build == "metal" else "cpu"
        target = types.SimpleNamespace(device = device)
        monkeypatch.setattr(bk, "resolve_diffusion_device_target", lambda: target)
        monkeypatch.setattr(args_mod, "_runs_on_apple_metal", lambda *_a: build == "metal")
        kind = "cpu" if build == "metal" else build
        monkeypatch.setattr(bk, "_installed_accelerator_of", lambda _b: kind)
        monkeypatch.setattr(bk, "sd_cpp_listed_device", lambda *_a: (kind, name))
        monkeypatch.setattr(diffusion_small_host, "host_ram_mib", ram)
        monkeypatch.setattr(bk, "_unmeasured_card_free_mib", card)
        monkeypatch.setattr(LlamaCppBackend, "_run_vulkan_probe", staticmethod(row))

        def load(
            old_flags = None,
            on_card = False,
            **options,
        ):
            backend = bk.SdCppDiffusionBackend()
            paths = dict(zip(("diffusion_model", "vae", "llm"), SIZES))
            monkeypatch.setattr(backend, "_asset_specs", lambda *_a, **_k: [])
            monkeypatch.setattr(backend, "_set_expected_bytes", lambda *_a, **_k: None)
            monkeypatch.setattr(backend, "_fetch_assets", lambda *_a, **_k: paths)
            now.ram = now.card = now.late = now.reads = 0
            if old_flags is not None:

                def stopped():
                    now.ram = now.card = 0
                    now.late = late_reads

                setattr(now, "card" if on_card else "ram", OLD_MIB)
                old = detect_family("z-image")
                backend._state = bk._SdState(
                    repo_id = "unsloth/Z-Image-Turbo-GGUF",
                    base_repo = old.base_repo,
                    family = old,
                    device = device if build == "metal" else build,
                    files = SdCppModelFiles(diffusion_model = "/m/old.gguf"),
                    offload_flags = old_flags,
                    server = _Server(binary, stopped),
                    mode = "server",
                )
            fam = detect_family("qwen-image-2.1")
            backend._load_token = 1
            backend._run_load(
                repo_id = "unsloth/Qwen-Image-2.1-Turbo-GGUF",
                gguf_filename = "qwen-image-2.1-turbo-Q4_K_M.gguf",
                base = fam.base_repo,
                fam = fam,
                hf_token = None,
                _load_token = 1,
                **options,
            )
            assert backend._state.repo_id == "unsloth/Qwen-Image-2.1-Turbo-GGUF"
            return backend._state.offload_flags

        load.now = now
        return load

    return make


@pytest.mark.parametrize("build", ["cuda", "vulkan"])
@pytest.mark.parametrize("card_mib", [8_192, 12_288])
def test_16_gb_of_ram_keeps_the_offload_for_the_second_model(pc, build, card_mib):
    load = pc(build, 16_384, 12_800, card_mib)
    first = load()
    assert "--offload-to-cpu" in first and "--vae-tiling" in first
    assert load(OFFLOADED) == first


@pytest.mark.parametrize("chip", ["AMD Radeon(TM) 780M", "Intel(R) Arc(TM) Graphics"])
@pytest.mark.parametrize(
    "system, ram_mib, free_mib, decodes_on_gpu",
    [
        ("linux", 16_384, 13_500, ("AMD",)),
        # With this little RAM a first model decodes on the processor too.
        ("win32", 16_384, 13_500, ()),
        ("win32", 24_576, 18_500, ("AMD", "Intel")),
        ("win32", 32_768, 26_000, ("AMD", "Intel")),
    ],
)
def test_a_chip_that_shares_the_ram_places_the_second_model_like_the_first(
    pc, monkeypatch, chip, system, ram_mib, free_mib, decodes_on_gpu
):
    load = pc("vulkan", ram_mib, free_mib, 15_000, igpu = True, name = chip)
    monkeypatch.setattr(bk.sys, "platform", system)
    first = load()
    assert ("--vae-on-cpu" not in first) is chip.startswith(decodes_on_gpu)
    assert load(OFFLOADED) == first


def test_a_16_gb_windows_pc_with_a_radeon_chip_keeps_the_weights_on_the_gpu(pc, monkeypatch):
    load = pc("vulkan", 16_384, 13_500, 15_000, igpu = True)
    monkeypatch.setattr(bk.sys, "platform", "win32")
    monkeypatch.setattr(diffusion_memory, "small_windows_radeon_pc", lambda: True)
    first = load()
    assert bk._weights_on_card(first)
    assert load(OFFLOADED) == first


def test_a_mac_that_offloads_decodes_the_second_model_on_the_gpu(pc):
    load = pc("metal", 24_576, 18_000)
    first = load(cpu_offload = True)
    assert "--vae-on-cpu" not in first
    assert load(OFFLOADED, cpu_offload = True) == first


def test_a_model_that_was_all_on_the_card_frees_it_for_the_next(pc):
    load = pc("cuda", 32_768, 24_000, 8_192)
    first = load()
    assert "--vae-on-cpu" not in first
    assert load((), on_card = True) == first


def test_ram_that_comes_back_late_is_waited_for(pc):
    load = pc("cuda", 16_384, 12_800, 8_192, late_reads = 2)
    assert load(OFFLOADED) == load()


def test_ram_that_stays_short_ends_the_wait_and_a_first_load_never_waits(pc, monkeypatch):
    load = pc("cuda", 16_384, 9_000, 8_192)
    first = load()
    without_wait = load.now.reads
    assert load(OFFLOADED) == first
    # One reading at the stop, two that bring nothing back.
    assert load.now.reads == without_wait + 3


def test_a_cancelled_load_does_not_wait(pc):
    import threading

    cancel = threading.Event()
    cancel.set()
    pc("cuda", 16_384, 9_000, 8_192)
    bk._wait_for_freed_ram(SdCppModelFiles(*SIZES), cancel)


def test_a_load_that_fails_before_the_stop_keeps_the_old_model(pc, monkeypatch):
    load = pc("cuda", 16_384, 12_800, 8_192)
    kept = []

    def refused(backend, *_a, **_k):
        kept.append(backend)
        raise ValueError("no room")

    monkeypatch.setattr(bk.SdCppDiffusionBackend, "_preflight_companion_repos", refused)
    with pytest.raises(AssertionError):
        load(OFFLOADED)
    assert kept[0]._state.server.is_alive()
