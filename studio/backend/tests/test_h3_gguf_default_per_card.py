# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 GGUF: a Radeon PC with room starts from Q4_K, every other PC from UD-Q3_K_XL."""

from types import SimpleNamespace

import pytest

import core.inference.video_gguf_default as gd

REPO = "unsloth/MiniMax-H3-GGUF"
Q3 = "minimax_h3_fl2va_pruned-UD-Q3_K_XL.gguf"
Q4 = "minimax_h3_fl2va_pruned-Q4_K.gguf"
REF_Q4 = "minimax_h3_ref2va_pruned-Q4_K.gguf"
REF_Q6 = "minimax_h3_ref2va_pruned-Q6_K.gguf"
FILES = [
    Q3,
    Q4,
    "minimax_h3_fl2va_pruned-Q8_0.gguf",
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
    ):
        import torch

        monkeypatch.delenv(gd.H3_LARGER_DEFAULT_ENV, raising = False)
        monkeypatch.setattr("utils.host_memory.host_ram_capacity_mib", lambda: int(ram * 1024))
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
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda *a: SimpleNamespace(total_memory = int(card * 1024**3)),
        )

    return _set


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
        (dict(ram = 15.5, from_disk = True), Q3),
        (dict(ram = 62, shares_ram = True), Q4),
        (dict(ram = 46.5, shares_ram = True), Q3),
        (dict(ram = 31, shares_ram = True, from_disk = True), Q3),
        (dict(ram = 62, shares_ram = None), Q3),
        (dict(ram = 62, backend = "cuda"), Q3),
        (dict(ram = 62, backend = "mps"), Q3),
        (dict(ram = 62, backend = "xpu"), Q3),
        (dict(ram = 62, backend = "cpu"), Q3),
    ],
)
def test_the_list_and_the_load_take_the_same_file(pc, setup, want):
    pc(**setup)
    assert gd.pick_default_denoiser(REPO, FILES) == want
    assert _listed(FILES) == want


def test_the_switch_and_unreadable_hardware_keep_the_smaller_file(pc, monkeypatch):
    pc()
    monkeypatch.setenv(gd.H3_LARGER_DEFAULT_ENV, "0")
    assert gd.pick_default_denoiser(REPO, FILES) == Q3
    monkeypatch.delenv(gd.H3_LARGER_DEFAULT_ENV)

    def _broken():
        raise OSError("no reading")

    monkeypatch.setattr("utils.host_memory.host_ram_capacity_mib", _broken)
    assert gd.pick_default_denoiser(REPO, FILES) == Q3


def test_reference_videos_and_other_repos_are_untouched(pc, monkeypatch):
    pc()
    with_card = gd.pick_default_denoiser(REPO, FILES, h3_task = "ref2va")
    assert with_card == REF_Q6
    ltx = ["ltx-2.5-22b-dev-UD-Q3_K_XL.gguf", "ltx-2.5-22b-dev-Q4_K.gguf"]
    assert gd.pick_default_denoiser("unsloth/LTX-2.5-GGUF", ltx) == ltx[0]
    assert gd.pick_default_denoiser(REPO, [Q3, REF_Q4]) == Q3


@pytest.mark.parametrize(
    "ram, held, want",
    [
        (62, (Q3,), Q3),
        (62, (Q3, Q4), Q4),
        (62, (REF_Q6,), Q4),
        (31, (Q4,), Q4),
        (31, (), Q3),
    ],
)
def test_a_file_on_the_disk_is_used_and_nothing_else_is_fetched(pc, monkeypatch, ram, held, want):
    import huggingface_hub

    pc(ram = ram)
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files", lambda self, *a, **k: list(FILES))
    monkeypatch.setattr(gd, "_cached_names", lambda _repo: list(held))
    assert gd.resolve_default_video_gguf(REPO) == want
    if held and REF_Q6 not in held:
        assert _listed(FILES, held) == want
