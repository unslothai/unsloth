# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Macs with little memory load FLUX.2 klein 9B with a text encoder of half the size."""

from __future__ import annotations

import types

import pytest

from core.inference import diffusion_compat, diffusion_families as families
from core.inference import diffusion_memory, sd_cpp_args, sd_cpp_backend as bk
from core.inference.diffusion_families import detect_family
from core.inference.sd_cpp_engine import SdCppCancelled

KLEIN_4B = ("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf")
KLEIN_9B = ("unsloth/FLUX.2-klein-9B-GGUF", "flux-2-klein-9b-Q4_K_M.gguf")
Z_IMAGE = ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf")
KLEIN_3 = ("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf")


@pytest.fixture
def host(monkeypatch):
    monkeypatch.delenv(families.SD_CPP_TEXT_ENCODER_QUANT_ENV, raising = False)
    monkeypatch.setattr(diffusion_memory, "small_windows_radeon_pc", lambda: False)
    diffusion_compat._reset_inner_dim_cache()

    def use(gib, mac = True):
        monkeypatch.setattr(sd_cpp_args, "apple_silicon_machine", lambda: mac)
        monkeypatch.setattr(diffusion_memory, "_system_memory_mib", lambda: (gib * 1024, None))

    return use


def _loaded_encoder(monkeypatch, pick) -> str:
    """The encoder a real load asks for, up to its first download."""
    repo, filename = pick
    engine = types.SimpleNamespace(binary = "/x/sd-cli", version = lambda: "stub")
    backend = bk.SdCppDiffusionBackend(engine = engine)
    fetched: list = []

    def fetch(assets, *_a, **_k):
        fetched.extend(assets)
        raise SdCppCancelled("the files are known")

    monkeypatch.setattr(backend, "_resolve_backend", lambda: ("oneshot", None, engine))
    monkeypatch.setattr(bk, "_assert_pick_is_not_speech", lambda *_a, **_k: None)
    monkeypatch.setattr(bk, "_fetch_repo_map", lambda specs, _token: {r: r for r, _f, _k in specs})
    monkeypatch.setattr(backend, "_flux2_inner_dim", lambda *_a, **_k: None)
    monkeypatch.setattr(backend, "_preflight_companion_repos", lambda *_a, **_k: None)
    monkeypatch.setattr(backend, "_set_expected_bytes", lambda *_a, **_k: None)
    monkeypatch.setattr(backend, "_fetch_assets", fetch)
    fam = detect_family(repo)
    backend._run_load(
        repo_id = repo,
        gguf_filename = filename,
        base = fam.base_repo,
        fam = fam,
        hf_token = None,
        _load_token = backend._load_token,
    )
    return next(name for _repo, name, kind in fetched if kind == "llm")


@pytest.mark.parametrize(
    ("pick", "gib", "encoder"),
    [
        (KLEIN_4B, 16, "Qwen3-4B-BF16.gguf"),
        (Z_IMAGE, 16, "Qwen3-4B-BF16.gguf"),
        (KLEIN_9B, 16, "Qwen3-8B-Q8_0.gguf"),
        (KLEIN_9B, 24, "Qwen3-8B-Q8_0.gguf"),
        (KLEIN_9B, 32, "Qwen3-8B-Q8_0.gguf"),
        (KLEIN_9B, 36, "Qwen3-8B-BF16.gguf"),
        (KLEIN_3, 16, "Qwen3-VL-4B-Instruct-Q8_0.gguf"),
    ],
)
def test_a_small_mac_loads_the_8_bit_encoder_of_klein_9b(host, monkeypatch, pick, gib, encoder):
    host(gib)
    assert _loaded_encoder(monkeypatch, pick) == encoder


@pytest.mark.parametrize("pick", [KLEIN_4B, KLEIN_9B, Z_IMAGE])
def test_other_computers_keep_the_16_bit_encoder(host, monkeypatch, pick):
    host(16, mac = False)
    assert _loaded_encoder(monkeypatch, pick).endswith("-BF16.gguf")


def test_the_picked_precision_wins(host, monkeypatch):
    host(16)
    monkeypatch.setenv(families.SD_CPP_TEXT_ENCODER_QUANT_ENV, "bf16")
    assert _loaded_encoder(monkeypatch, KLEIN_9B) == "Qwen3-8B-BF16.gguf"


def test_an_unread_memory_size_keeps_the_16_bit_encoder(host, monkeypatch):
    host(16)
    monkeypatch.setattr(diffusion_memory, "_system_memory_mib", lambda: (None, None))
    assert _loaded_encoder(monkeypatch, KLEIN_9B) == "Qwen3-8B-BF16.gguf"


def test_offline_the_large_file_already_on_the_disk_still_loads(host):
    host(16)
    assert "Qwen3-8B-BF16.gguf" in families.sd_cpp_text_encoder_cached_alternatives(
        "unsloth/Qwen3-8B-GGUF", "Qwen3-8B-Q8_0.gguf", "llm"
    )


@pytest.mark.parametrize(
    ("name", "inner_dim", "encoder"),
    [
        ("flux-2-klein-9b.gguf", 3072, "Qwen3-4B-BF16.gguf"),
        ("flux-2-klein-4b.gguf", 4096, "Qwen3-8B-BF16.gguf"),
        ("flux-2-klein-base-9b.gguf", None, "Qwen3-8B-BF16.gguf"),
        ("flux-2-klein-9b.gguf", 6144, "Qwen3-8B-BF16.gguf"),
        ("model.gguf", None, "Qwen3-4B-BF16.gguf"),
    ],
)
def test_the_width_in_the_file_decides_before_its_name(host, name, inner_dim, encoder):
    host(64)
    fam = detect_family("unsloth/FLUX.2-klein-GGUF")
    got = families.sd_cpp_text_encoders_for(fam, "someone/klein", name, inner_dim = inner_dim)
    assert [entry[1] for entry in got] == [encoder]
