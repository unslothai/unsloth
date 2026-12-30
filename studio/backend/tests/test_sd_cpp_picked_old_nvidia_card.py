# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A GTX 10 picked for pictures and clips, beside a newer NVIDIA card or a second old one."""

from __future__ import annotations

import hashlib
import sys
import types
import urllib.error

import pytest

from core.inference import diffusion_device as dd
from core.inference import diffusion_engine_router as r
from core.inference import sd_cpp_backend as bk
from core.inference import sd_cpp_args, sd_cpp_multigpu, video, video_sd_cpp
from core.inference.diffusion_families import detect_family
from core.inference.llama_cpp import LlamaCppBackend
from core.inference.sd_cpp_engine import find_sd_cpp_binary
from utils.hardware import nvidia

from .test_sd_cpp_old_nvidia_card import _installed, _torch, old_card  # noqa: F401
from .test_sd_cpp_refused_build import host, sdmod  # noqa: F401

GTX, RTX = "NVIDIA GeForce GTX 1080 Ti", "NVIDIA GeForce RTX 3060"
GTX_1070 = "NVIDIA GeForce GTX 1070"


@pytest.fixture
def cards(old_card, monkeypatch):  # noqa: F811
    """``pc(names)``: nvidia-smi's order; ``vulkan``: the engine's order, by position in ``names``."""

    def pc(
        *names,
        torch = True,
        vulkan = None,
        vulkan_build = None,
    ):
        caps = {i: (6, 1) if "GTX" in name else (8, 6) for i, name in enumerate(names)}
        monkeypatch.setenv("UNSLOTH_SD_CPP_CUDA_SMS", ",".join(f"{a}{b}" for a, b in caps.values()))
        rows = [
            {
                "index": i,
                "name": name,
                "vendor": "nvidia",
                "memory_total_gb": 11.0 + i,
                "vram_used_gb": 1.0,
            }
            for i, name in enumerate(names)
        ]
        old = {i for i, cap in caps.items() if cap < (7, 0)}
        if len(old) == len(names):
            old = set()
        monkeypatch.setattr(dd, "torchless_cuda_cards", lambda: None if torch else rows)
        monkeypatch.setattr(video_sd_cpp, "torch_absent", lambda: not torch)
        monkeypatch.setattr("core.inference.torch_free.torch_absent", lambda: not torch)
        for module in (dd, bk):
            monkeypatch.setattr(module, "cuda_ordinals_older_than_engine", lambda: old)
        monkeypatch.setattr(
            bk,
            "physical_card_name",
            lambda ordinal: (None, None)
            if ordinal is None
            else (names[ordinal], names[:ordinal].count(names[ordinal])),
        )
        monkeypatch.setattr(dd, "physical_gpu_id_for_ordinal", lambda ordinal: ordinal)
        monkeypatch.setattr("utils.hardware.hardware.get_parent_visible_gpu_ids", lambda: [0, 1])
        monkeypatch.setattr(r, "_physical_inventory", lambda: {"devices": rows})
        order = vulkan or list(range(len(names)))
        listing = "".join(f"Vulkan{n}\t{names[i]}\n" for n, i in enumerate(order))
        monkeypatch.setattr(bk, "sd_cpp_device_listing", lambda _binary: listing)
        monkeypatch.setattr(bk, "_cached_device_listing", lambda _binary, **_k: listing)
        monkeypatch.setattr(
            nvidia, "get_pci_bus_ids", lambda: {i: (0, f"0{i + 1}:00") for i in range(len(names))}
        )
        monkeypatch.setattr(
            nvidia, "_normalize_bus_id", lambda text: (0, text[5:10]) if text else None
        )
        probe = [
            {
                "index": n,
                "free_mib": 1000 * (i + 1) + 7000,
                "total_mib": 1000 * (i + 1) + 8000,
                "is_igpu": False,
                "type_known": True,
                "name": names[i],
                "pci_id": f"0000:0{i + 1}:00.0",
            }
            for n, i in enumerate(order)
        ]
        monkeypatch.setattr(
            LlamaCppBackend, "_run_vulkan_probe", staticmethod(lambda _b = None: probe)
        )
        _torch(old_card, monkeypatch, "cuda" if torch else "cpu")
        return old_card

    return pc


def _activate(ordinal):
    return r.select_and_activate_engine(
        detect_family("z-image"), model_kind = "gguf", engine = "sd_cpp", gpu_ordinal = ordinal
    )


@pytest.fixture
def load(monkeypatch):
    """One picture load on ``ordinal``; returns the state the engine draws with."""
    monkeypatch.setattr(
        sd_cpp_multigpu, "file_mib", lambda path: {"/m/z.gguf": 4800}.get(path, 300)
    )
    monkeypatch.setattr(sd_cpp_args, "sd_cpp_vae_tile_size_in_pixels", lambda _binary: True)
    monkeypatch.setattr(bk, "_offload_host_spare_mib", lambda _files: 20_000)
    monkeypatch.setattr(bk, "_offload_would_exhaust_host_ram", lambda *_a: False)

    def run(ordinal, **settings):
        _activate(ordinal)
        engine = types.SimpleNamespace(binary = find_sd_cpp_binary(), version = lambda **_: "x")
        backend = bk.SdCppDiffusionBackend(engine = engine)
        paths = {"diffusion_model": "/m/z.gguf", "vae": "/m/v.sft", "llm": "/m/l.gguf"}
        for name, answer in (
            ("_resolve_engine", engine),
            ("_asset_specs", []),
            ("_set_expected_bytes", None),
            ("_fetch_assets", paths),
        ):
            monkeypatch.setattr(backend, name, lambda *_a, _answer = answer, **_k: _answer)
        fam = detect_family("z-image")
        backend._load_token = 1
        backend._run_load(
            repo_id = "unsloth/Z-Image-Turbo-GGUF",
            gguf_filename = "z-image-turbo-Q4_K_S.gguf",
            base = fam.base_repo,
            fam = fam,
            hf_token = None,
            _load_token = 1,
            gpu_ordinal = ordinal,
            gpu_explicit = ordinal is not None,
            **settings,
        )
        return backend._state

    return run


def _drawn_on(state):
    flags = list(state.offload_flags)
    if "--backend" not in flags:
        return None
    devices = {part.split("=")[-1] for part in flags[flags.index("--backend") + 1].split(",")}
    return devices - {"cpu"}


@pytest.mark.parametrize("torch", [True, False], ids = ["pytorch", "no-pytorch"])
def test_the_picked_old_card_gets_a_build_that_runs_on_it(cards, load, torch):
    pc = cards(RTX, GTX, torch = torch)
    state = load(1)
    assert pc.downloads == ["vulkan"] and _drawn_on(state) == {"Vulkan1"}
    assert "no code for this graphics card" in state.engine_build["reason"]
    assert state.processor_notice is None


@pytest.mark.parametrize("ordinal", [0, None])
def test_the_newer_card_beside_it_keeps_the_cuda_build(cards, ordinal):
    pc = cards(RTX, GTX)
    _activate(ordinal)
    assert pc.downloads == ["cuda"]
    assert bk.engine_build_info("cuda", find_sd_cpp_binary()) is None


@pytest.fixture
def digests(monkeypatch):
    resolve = sdmod._resolve_with_fallback

    def with_digests(accelerator, *args, **kwargs):
        repo, release, name = resolve(accelerator, *args, **kwargs)
        release["assets"] = [
            {
                "name": f"sd-{klass}.zip",
                "browser_download_url": f"sd-{klass}.zip",
                "digest": "sha256:" + hashlib.sha256(bytes_).hexdigest(),
            }
            for klass, bytes_ in archives.items()
        ]
        return repo, release, name

    archives = {}
    monkeypatch.setattr(sdmod, "_resolve_with_fallback", with_digests)
    return archives


@pytest.fixture
def changing(cards, digests, monkeypatch):
    from .test_sd_cpp_install_verify import _bundle

    pc = cards(RTX, GTX)
    digests.update({klass: _bundle(pc.payload[klass]) for klass in ("cuda", "vulkan")})

    def download(url, dest, **_k):
        klass = url.removeprefix("sd-").removesuffix(".zip")
        pc.downloads.append(klass)
        dest.write_bytes(digests[klass])

    monkeypatch.setattr(sdmod, "_download", download)
    return pc


def test_changing_between_the_two_cards_downloads_each_build_once(changing):
    for ordinal, build in ((0, "cuda"), (1, "vulkan"), (0, "cuda"), (1, "vulkan"), (None, "cuda")):
        _activate(ordinal)
        assert _installed() == build
        changing.restart()
    assert changing.downloads == ["cuda", "vulkan"]


def test_a_damaged_kept_archive_is_downloaded_again(changing):
    _activate(0)
    (changing.root / sdmod.KEPT_ARCHIVES / "sd-cuda.zip").write_bytes(b"cut off")
    _activate(1)
    _activate(0)
    assert _installed() == "cuda" and changing.downloads == ["cuda", "vulkan", "cuda"]


def test_a_damaged_archive_another_program_holds_is_downloaded_again(changing, monkeypatch):
    _activate(0)
    kept = changing.root / sdmod.KEPT_ARCHIVES / "sd-cuda.zip"
    kept.write_bytes(b"cut off")
    _activate(1)
    unlink = type(kept).unlink

    def locked(path, *args, **kwargs):
        if path == kept:
            raise PermissionError(13, "in use")
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(type(kept), "unlink", locked)
    _activate(0)
    assert _installed() == "cuda" and changing.downloads == ["cuda", "vulkan", "cuda"]


def test_other_pcs_keep_no_archive(changing, cards, monkeypatch):
    _activate(0)
    kept = changing.root / sdmod.KEPT_ARCHIVES
    assert [path.name for path in kept.iterdir()] == ["sd-cuda.zip"]
    monkeypatch.setattr(bk, "cuda_ordinals_older_than_engine", set)
    monkeypatch.setenv("UNSLOTH_SD_CPP_TAG", "build-2")
    changing.restart()
    _activate(0)
    assert len(changing.downloads) == 2 and not kept.exists()


@pytest.mark.parametrize("names", [(RTX,), (RTX, GTX)])
def test_the_release_is_asked_the_same_way_beside_an_old_card(cards, monkeypatch, names):
    cards(*names)
    asked = []
    for question in ("pinned_release_ships", "host_has_package", "pinned_arm64_cuda_shortfall"):
        real = getattr(sdmod, question)
        monkeypatch.setattr(sdmod, question, lambda _r = real, **k: (_r(**k), asked.append(k))[0])
    bk.h3_gpu_build_expected(None, "cuda")
    bk.native_package_missing("cuda")
    bk.native_host_label("cuda")
    assert len(asked) >= 3


def _refused(ordinal):
    with pytest.raises(
        ValueError, match = f"GPU {ordinal} is too old .* Choose the newer NVIDIA card"
    ):
        bk.refuse_card_without_a_build(ordinal)


@pytest.mark.parametrize("torch", [True, False], ids = ["pytorch", "no-pytorch"])
def test_without_a_vulkan_driver_the_pick_gets_a_plain_answer(cards, monkeypatch, torch):
    cards(RTX, GTX, torch = torch)
    bk.refuse_card_without_a_build(1)
    monkeypatch.setattr(r, "_hardware_vulkan_driver", lambda vendors: False)
    _refused(1)
    bk.refuse_card_without_a_build(0)


def test_the_page_passes_the_card_it_resolved_and_still_gets_the_answer(cards, monkeypatch):
    cards(RTX, GTX)
    monkeypatch.setattr(r, "_hardware_vulkan_driver", lambda vendors: False)
    with pytest.raises(ValueError, match = "Choose the newer NVIDIA card"):
        bk.SdCppDiffusionBackend().begin_load(
            "unsloth/Z-Image-Turbo-GGUF",
            gguf_filename = "z-image-turbo-Q4_K_S.gguf",
            gpu_ids = [1],
            gpu_ordinal = 1,
        )


def test_an_h3_clip_asks_the_same_question(cards, monkeypatch):
    cards(RTX, GTX)
    fam = types.SimpleNamespace(name = "minimax-h3")
    monkeypatch.setattr(video, "refuse_video_cpu_host_ram", lambda *_a, **_k: None)
    check = lambda: video.assert_video_precision_available(fam, model_kind = "gguf", gpu_ordinal = 1)
    check()
    monkeypatch.setattr(r, "_hardware_vulkan_driver", lambda vendors: False)
    with pytest.raises(ValueError, match = "Choose the newer NVIDIA card"):
        check()


@pytest.mark.parametrize("torch", [True, False], ids = ["pytorch", "no-pytorch"])
@pytest.mark.parametrize("picked", [0, 1])
@pytest.mark.parametrize(
    "names, order",
    [
        ((GTX, GTX_1070), [0, 1]),
        ((GTX, GTX_1070), [1, 0]),
        # One model twice: only the bus tells them apart.
        ((GTX, GTX), [0, 1]),
        ((GTX, GTX), [1, 0]),
        # An older card beside a newer one, which Vulkan may count first or last.
        ((GTX, RTX), [1, 0]),
    ],
)
def test_the_vulkan_build_draws_on_the_picked_card(cards, load, torch, picked, names, order):
    if RTX in names and picked == names.index(RTX):
        pytest.skip("the newer card has the CUDA build")
    cards(*names, torch = torch, vulkan = order)
    wanted = {f"Vulkan{order.index(picked)}"}
    assert _drawn_on(load(picked)) == wanted
    assert {video_sd_cpp._pinned_device(find_sd_cpp_binary(), picked)} == wanted


def test_the_picked_cards_own_memory_is_read(cards, load, monkeypatch):
    cards(GTX, GTX_1070, torch = False, vulkan = [1, 0])
    read = []
    real = bk._vulkan_card_free_mib
    monkeypatch.setattr(
        bk, "_vulkan_card_free_mib", lambda *a: (read.append(real(*a)), read[-1])[1]
    )
    load(0)
    load(1)
    load(None)
    # The GTX 1080 Ti has 8000 MiB free, the GTX 1070 9000; nobody picked: the engine's first, Vulkan0.
    assert [free for free, _total in read] == [8000, 9000, 9000]


@pytest.mark.parametrize("names", [(GTX, GTX_1070), (RTX, GTX), (RTX, RTX)])
def test_clips_without_pytorch_take_the_pick_on_every_such_pc(cards, names):
    cards(*names, torch = False)
    assert video_sd_cpp.takes_gpu_pick()
    cards(*names, torch = True)
    assert not video_sd_cpp.takes_gpu_pick()


def test_clips_without_pytorch_use_the_picked_old_card(cards):
    pc = cards(RTX, GTX, torch = False)
    card = bk.selected_card_identity(1)
    assert video_sd_cpp.host_device(card) == "vulkan" and video_sd_cpp.host_device() == "cuda"
    fam = types.SimpleNamespace(name = "ltx-2")
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(video_sd_cpp._SPECS, "ltx-2", types.SimpleNamespace(needs = ()))
        patch.setattr("core.inference.sd_cpp_engine.SdCppEngine.version", lambda _self: "x")
        binary = video_sd_cpp._find_binary(fam, allow_install = True, card = card)
    assert pc.downloads == ["vulkan"]
    assert video_sd_cpp.engine_build(binary, card)["name"] == "Vulkan"


def _no_network(monkeypatch):
    def download(*_a, **_k):
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(sdmod, "_download", download)


@pytest.mark.parametrize("backend", ["cuda", "cpu"])
@pytest.mark.parametrize("names, picked", [((GTX,), None), ((RTX, GTX), 1)])
def test_without_a_network_the_page_says_why_no_picture_comes(
    cards, load, monkeypatch, names, picked, backend
):
    pc = cards(RTX, torch = backend == "cuda")
    _activate(None)
    assert _installed() == "cuda"
    pc.restart()
    cards(*names, torch = backend == "cuda")
    _no_network(monkeypatch)
    notice = load(picked).processor_notice
    assert _installed() == "cuda"
    assert notice.startswith("The CUDA build of the engine has no code for this graphics card")
    assert "pictures cannot be made. Connect this PC to the internet" in notice


def test_a_newer_card_without_a_network_gets_no_such_word(cards, load, monkeypatch):
    cards(RTX, GTX)
    _activate(None)
    _no_network(monkeypatch)
    assert load(0).processor_notice is None


def test_an_engine_in_use_by_another_model_is_named_as_the_reason(cards, load, monkeypatch):
    cards(RTX, GTX)
    _activate(0)

    class Clip:
        def is_alive(self):
            return True

    clip = Clip()
    monkeypatch.setattr(bk, "_managed_tree_in_use", bk._external_tree_holder_alive)
    bk.register_tree_holder(clip)
    try:
        notice = load(1).processor_notice
    finally:
        bk.unregister_tree_holder(clip)
    assert _installed() == "cuda"
    assert "Unload the other model" in notice and "internet" not in notice
    assert load(1).processor_notice is None and _installed() == "vulkan"


def test_a_clip_beside_a_loaded_picture_model_names_it(cards, monkeypatch):
    cards(RTX, GTX)
    _activate(0)
    notice = lambda what: bk.processor_notice(
        "cuda", find_sd_cpp_binary(), bk.selected_card_identity(1), what = what
    )
    loaded = types.SimpleNamespace(_state = types.SimpleNamespace(server = object()))
    monkeypatch.setattr(bk, "_sd_cpp_backend", loaded)
    assert "Unload the other model" in notice("clips")
    assert "internet" in notice("pictures")
