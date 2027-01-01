# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from types import SimpleNamespace

import pytest

import core.inference.video_gguf_default as gd

REPO = "unsloth/MiniMax-H3-GGUF"
Q3 = "minimax_h3_fl2va_pruned-UD-Q3_K_XL.gguf"
Q4 = "minimax_h3_fl2va_pruned-Q4_K.gguf"
REF_Q3 = "minimax_h3_ref2va_pruned-Q3_K.gguf"
REF_Q4 = "minimax_h3_ref2va_pruned-Q4_K.gguf"
REF_Q6 = "minimax_h3_ref2va_pruned-Q6_K.gguf"
FILES = [
    Q3,
    Q4,
    "minimax_h3_fl2va_pruned-Q8_0.gguf",
    REF_Q3,
    REF_Q4,
    REF_Q6,
    "qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
]


@pytest.fixture
def pc(monkeypatch):
    def _set(
        backend = "rocm",
        ram = 62.0,
        card = 16.0,
        shares_ram = False,
        from_disk = False,
        engine = None,
        pageable = False,
        replaced = False,
        metal = False,
        chip = "gfx1151",
    ):
        import torch

        monkeypatch.delenv(gd.H3_LARGER_DEFAULT_ENV, raising = False)
        monkeypatch.setattr(gd, "_cached_names", lambda _repo: [])
        monkeypatch.setattr("utils.host_memory.host_ram_capacity_mib", lambda: int(ram * 1024))
        monkeypatch.setattr("core.inference.sd_cpp_args._runs_on_apple_metal", lambda *_a: metal)
        monkeypatch.setattr(
            "core.inference.diffusion_device.resolve_diffusion_device_target",
            lambda *a, **k: SimpleNamespace(backend = backend),
        )
        monkeypatch.setattr(
            "core.inference.host_pinning.device_integrated_status", lambda *a: shares_ram
        )
        monkeypatch.setattr(
            "core.inference.video_minimax_h3._h3_gguf_maps_from_disk", lambda *a: from_disk
        )
        monkeypatch.setattr("core.inference.sd_cpp_engine.find_sd_cpp_binary", lambda: engine)
        monkeypatch.setattr(
            "core.inference.sd_cpp_args.vulkan_pageable_offload", lambda _binary: pageable
        )
        monkeypatch.setattr("core.inference.sd_cpp_backend._pin_moved", lambda *_a: replaced)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda *a: SimpleNamespace(total_memory = int(card * 1024**3), gcnArchName = chip),
        )

    return _set


def _marked(names, downloaded = ()):
    from hub.services.models.gguf_variants import _mark_task_defaults

    rows = [
        SimpleNamespace(filename = n, downloaded = n in downloaded, partial = False)
        for n in names
        if "qwen" not in n
    ]
    _mark_task_defaults(REPO, rows)
    return {row.filename for row in rows if row.task_default}


def _listed(names, downloaded = ()):
    from hub.services.models.gguf_variants import _default_variant_key
    from hub.utils.gguf import gguf_variant_key

    rows = [
        SimpleNamespace(filename = n, quant = gguf_variant_key(n)) for n in names if "qwen" not in n
    ]
    ready = [row for row in rows if row.filename in downloaded]
    key = _default_variant_key(ready or rows, REPO)
    return next(row.filename for row in rows if row.quant == key)


@pytest.mark.parametrize(
    "setup, want",
    [
        (dict(ram = 62), Q4),
        (dict(ram = 46.5), Q4),
        (dict(ram = 62, card = 11.98), Q4),
        (dict(ram = 62, card = 8), Q3),
        (dict(ram = 31), Q3),
        (dict(ram = 31, from_disk = True), Q4),
        (dict(ram = 31, from_disk = True, engine = "sd-cli"), Q3),
        (dict(ram = 31, from_disk = True, engine = "sd-cli", pageable = True), Q4),
        (dict(ram = 31, from_disk = True, engine = "sd-cli", replaced = True), Q4),
        (dict(ram = 15.5, from_disk = True), Q3),
        (dict(ram = 62, shares_ram = True), Q4),
        (dict(ram = 46.5, shares_ram = True), Q3),
        (dict(ram = 31, shares_ram = True, from_disk = True), Q3),
        (dict(ram = 62, shares_ram = True, chip = "gfx1103"), Q3),
        (dict(ram = 92, shares_ram = True, chip = "gfx1103"), Q4),
        (dict(ram = 62, shares_ram = None), Q3),
        (dict(ram = 62, backend = "cuda"), Q3),
        (dict(ram = 62, backend = "mps"), Q3),
        (dict(ram = 62, backend = "xpu"), Q3),
        (dict(ram = 128, backend = "mps", metal = True), Q4),
        (dict(ram = 48, backend = "cpu", metal = True), Q4),
        (dict(ram = 36, backend = "cpu", metal = True, from_disk = True), Q3),
        (dict(ram = 62, backend = "cpu"), Q3),
    ],
)
def test_the_list_and_the_load_take_the_same_file(pc, setup, want):
    pc(**setup)
    reference = REF_Q4 if want == Q4 else REF_Q3
    assert gd.pick_default_denoiser(REPO, FILES) == want
    assert gd.pick_default_denoiser(REPO, FILES, h3_task = "ref2va") == reference
    assert _listed(FILES) == want
    assert _marked(FILES) == {want, reference}


def test_the_switch_and_unreadable_hardware_keep_the_smaller_file(pc, monkeypatch):
    pc()
    monkeypatch.setenv(gd.H3_LARGER_DEFAULT_ENV, "0")
    assert gd.pick_default_denoiser(REPO, FILES) == Q3
    monkeypatch.delenv(gd.H3_LARGER_DEFAULT_ENV)

    def _broken():
        raise OSError("no reading")

    monkeypatch.setattr("utils.host_memory.host_ram_capacity_mib", _broken)
    assert gd.pick_default_denoiser(REPO, FILES) == Q3


def test_a_mac_without_pytorch_starts_from_q4_k_too(pc, monkeypatch):
    pc(ram = 48, metal = True)

    def _no_torch(*_a, **_k):
        raise ImportError("No module named 'torch'")

    monkeypatch.setattr(
        "core.inference.diffusion_device.resolve_diffusion_device_target", _no_torch
    )
    monkeypatch.setattr("core.inference.host_pinning.device_integrated_status", _no_torch)
    assert gd.pick_default_denoiser(REPO, FILES) == Q4
    monkeypatch.setenv(gd.H3_LARGER_DEFAULT_ENV, "0")
    assert gd.pick_default_denoiser(REPO, FILES) == Q3


def test_other_repos_and_a_repo_without_the_default_files_are_untouched(pc, monkeypatch):
    pc()
    assert gd.pick_default_denoiser(REPO, [Q3, REF_Q6], h3_task = "ref2va") == REF_Q6
    ltx = ["ltx-2.5-22b-dev-UD-Q3_K_XL.gguf", "ltx-2.5-22b-dev-Q4_K.gguf"]
    assert gd.pick_default_denoiser("unsloth/LTX-2.5-GGUF", ltx) == ltx[0]
    assert gd.pick_default_denoiser(REPO, [Q3, REF_Q4]) == Q3


@pytest.mark.parametrize(
    "setup, held, want",
    [
        (dict(ram = 62), (Q3,), Q3),
        (dict(ram = 62), (Q3, Q4), Q4),
        (dict(ram = 62, card = 8), (Q3, Q4), Q3),
        (dict(ram = 62), (REF_Q6,), Q4),
        (dict(ram = 31), (Q4,), Q4),
        (dict(ram = 31), (), Q3),
        (dict(backend = "cuda"), (FILES[2],), FILES[2]),
        (dict(backend = "cuda"), (Q4,), Q4),
    ],
)
def test_a_file_on_the_disk_is_used_and_nothing_else_is_fetched(pc, monkeypatch, setup, held, want):
    import huggingface_hub

    pc(**setup)
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files", lambda self, *a, **k: list(FILES))
    monkeypatch.setattr(gd, "_cached_names", lambda _repo: list(held))
    assert gd.resolve_default_video_gguf(REPO) == want
    # The page's list before it knows which rows are complete, as when the text encoder is missing.
    assert _listed(FILES) == want
    assert want in _marked(FILES)


@pytest.mark.parametrize(
    "held, want", [((Q3,), REF_Q3), ((REF_Q6,), REF_Q6), ((REF_Q4, REF_Q6), REF_Q4)]
)
def test_a_reference_file_on_the_disk_is_used_too(pc, monkeypatch, held, want):
    import huggingface_hub

    pc(backend = "cuda")
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files", lambda self, *a, **k: list(FILES))
    assert _marked(FILES, held) == {Q3, want}
    monkeypatch.setattr(gd, "_cached_names", lambda _repo: list(held))
    assert gd.resolve_default_video_gguf(REPO, h3_task = "ref2va") == want
    assert want in _marked(FILES)


@pytest.mark.parametrize("name", [Q3, Q4])
def test_an_unmeasured_shared_chip_loads_what_the_list_picks(name):
    from core.inference import video_minimax_h3 as h3

    gib = 1024**3

    def refused(free_gib):
        fit = h3.h3_native_memory_fit(
            ("--offload-to-cpu",),
            accelerator = "vulkan",
            memory_mode = None,
            dit_bytes = 11_420_663_904 if name == Q4 else 9_558_675_552,
            te_bytes = h3.H3_NATIVE_AUTO_PAIR_BYTES[1],
            vae_bytes = h3.H3_NATIVE_VAE_PAIR_BYTES,
            pinned_free_bytes = 29 * gib,
            host_ram_bytes = int((free_gib - 4) * gib),
            host_swap_bytes = 4 * gib,
            device_spill_bytes = int(5.4 * gib),
            compute_bytes = int(5.4 * gib),
            reserve_pinned = True,
            pageable_offload = True,
            mappable = False,
        )
        return fit.refusal is not None

    assert refused(51.0) is (name == Q4)
    assert refused(gd._H3_LARGER_SHARED_UNMAPPED_RAM_GIB - 11) is False


def test_a_plain_q2_k_on_the_disk_does_not_save_the_download(pc, monkeypatch):
    import huggingface_hub

    pc(backend = "cuda")
    ref_q2, text_q2 = "minimax_h3_ref2va_pruned-Q2_K.gguf", "minimax_h3_fl2va_pruned-Q2_K.gguf"
    names = [*FILES, ref_q2, text_q2]
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files", lambda self, *a, **k: list(names))
    assert _marked(names, (ref_q2, text_q2)) == _marked(names)
    monkeypatch.setattr(gd, "_cached_names", lambda _repo: [ref_q2, text_q2])
    assert gd.resolve_default_video_gguf(REPO, h3_task = "ref2va") == REF_Q3
    ud_q2 = "minimax_h3_fl2va_pruned-UD-Q2_K_XL.gguf"
    assert gd.h3_default_file([*names, ud_q2], "fl2va", REPO, [ref_q2, text_q2, ud_q2]) == ud_q2
    assert gd.h3_default_file([ref_q2, text_q2], "ref2va", REPO) == ref_q2


def test_other_repos_read_neither_hardware_nor_disk(monkeypatch):
    def _never(*_a, **_k):
        raise AssertionError("read for another repo")

    for name in ("_h3_larger_file_allowed", "_h3_larger_file_fits", "_cached_names"):
        monkeypatch.setattr(gd, name, _never)
    names = ["model-UD-Q3_K_XL.gguf", "model-Q4_K.gguf"]
    assert gd.default_for_this_pc(names[0], names, "someone/Model-GGUF") == names[0]
    assert gd.default_for_this_pc(None, names, "someone/Model-GGUF") is None


@pytest.mark.parametrize(
    "ram_gib, shared, mapped, accelerator",
    [
        (gd._H3_LARGER_RAM_GIB, False, False, "vulkan"),
        (gd._H3_LARGER_SHARED_RAM_GIB, True, False, "vulkan"),
        (gd._H3_LARGER_MAPPED_RAM_GIB, False, True, "vulkan"),
        (gd._H3_LARGER_RAM_GIB, False, False, "metal"),
    ],
)
def test_the_smallest_pc_that_starts_from_q4_k_may_load_it(ram_gib, shared, mapped, accelerator):
    from core.inference import video_minimax_h3 as h3

    gib = 1024**3
    fit = h3.h3_native_memory_fit(
        ("--offload-to-cpu",),
        accelerator = accelerator,
        memory_mode = None,
        dit_bytes = int(10.64 * gib),
        te_bytes = h3.H3_NATIVE_AUTO_PAIR_BYTES[1],
        vae_bytes = h3.H3_NATIVE_VAE_PAIR_BYTES,
        pinned_free_bytes = int(ram_gib / 2 * gib),
        host_ram_bytes = int((ram_gib - 5.5) * gib),
        reserve_pinned = shared,
        pageable_offload = True,
        mappable = mapped,
    )
    assert fit.refusal is None


@pytest.mark.parametrize("task", ["fl2va", "ref2va"])
def test_the_vulkan_card_is_asked_about_the_file_of_the_task(monkeypatch, task):
    from core.inference import diffusion_device, sd_cpp_args, video

    asked = []
    monkeypatch.setattr(sd_cpp_args, "_runs_on_apple_metal", lambda: False)
    monkeypatch.setattr(
        diffusion_device,
        "resolve_diffusion_device_target",
        lambda *_a, **_k: SimpleNamespace(backend = "cpu"),
    )
    monkeypatch.setattr(
        video, "h3_gguf_takes_vulkan_card", lambda _repo, name: asked.append(name) or True
    )
    monkeypatch.setattr(gd, "_h3_larger_file_fits", lambda: True)
    monkeypatch.setattr(gd, "_cached_names", lambda _repo: [])
    larger = f"minimax_h3_{task}_pruned-Q4_K.gguf"
    assert gd.h3_default_file(FILES, task, REPO) == larger
    assert asked == [larger]
