# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys

import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(TESTS), TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.inference import llama_cpp as L  # noqa: E402

MODEL = "/m/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
DRAFTER = "/m/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
FILE_BYTES = 26_760_020_512
B = L.LlamaCppBackend


@pytest.fixture
def card(monkeypatch, tmp_path):
    (tmp_path / "libllama.so").write_bytes(
        b"\0".join(
            [
                L._KV_LEND_FREE_KEEP_MARKER,
                L._KV_LEND_KEEP_MARKER,
                *(name.encode() for name, _ in L._NEMOCHONK_ROCM_CACHE_SETS),
            ]
        )
        + b"\0"
    )
    (tmp_path / "libggml-base.so").write_bytes(b"\0GGML_ALLOC_NEMO_PAIR\0")
    state = {"ram": 58368, "gfx": "gfx1201", "backend": "rocm", "apu": False, "lib": tmp_path}
    monkeypatch.setattr(L, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(L, "_is_wsl", lambda: False)
    monkeypatch.setattr(L, "_llama_lib_dir", lambda _binary: state["lib"])
    monkeypatch.setattr(L, "_hip_listed_arch_for_load", lambda *_a: None)
    monkeypatch.setattr(B, "_mtp_draft_gpu_backend", lambda *_a, **_k: state["backend"])
    monkeypatch.setattr(B, "_rocm_plans_as_apu", staticmethod(lambda *_a: state["apu"]))
    monkeypatch.setattr(
        B, "_available_system_memory_mib", staticmethod(lambda *_a, **_k: state["ram"])
    )
    monkeypatch.setattr(
        B, "_rocm_arch_by_physical_id", staticmethod(lambda *_a, **_k: {0: state["gfx"]})
    )
    monkeypatch.delenv(L._NEMOCHONK_ROCM_CACHE_SWITCH, raising = False)
    return state


def _fits(
    model = MODEL,
    drafter = DRAFTER,
    gpus = ((0, 16100),),
    arch = "nemochonk",
    total = 16304,
):
    backend = B.__new__(B)
    backend._architecture = arch
    return backend._nemochonk_rocm_cache_fits(
        "llama-server", model, drafter, list(gpus), {0: total}, FILE_BYTES
    )


@pytest.mark.parametrize("gfx", ["gfx1200", "gfx1201"])
def test_the_measured_card_gets_the_cache(card, gfx):
    card["gfx"] = gfx
    assert _fits()


@pytest.mark.parametrize(
    "state",
    [
        {"ram": 28160},
        {"gfx": "gfx1101"},
        {"gfx": None},
        {"backend": "cuda"},
        {"backend": "vulkan"},
        {"apu": True},
    ],
)
def test_other_machines_stay(card, state):
    card.update(state)
    assert not _fits()


@pytest.mark.parametrize(
    "launch",
    [
        {"model": MODEL.replace("UD-IQ2_XXS", "UD-Q4_K_XL")},
        {"drafter": None},
        {"drafter": DRAFTER.replace("Q8_0", "BF16")},
        {"gpus": ((0, 24000),)},
        {"total": 32752},  # a Radeon AI PRO R9700 that other programs half fill
        {"gpus": ((0, 12000),)},
        {"gpus": ((0, 16100), (1, 16100))},
        {"arch": "qwen4exp"},
    ],
)
def test_other_launches_stay(card, launch):
    assert not _fits(**launch)


def test_an_older_build_or_the_switch_keeps_the_launch_of_before(card, monkeypatch, tmp_path):
    old = tmp_path / "old"
    old.mkdir()
    (old / "libllama.so").write_bytes(b"\0LLAMA_KV_LEND\0")
    (old / "libggml-base.so").write_bytes(b"\0GGML_ALLOC_NEMO_PAIR\0")
    lib, card["lib"] = card["lib"], old
    assert not _fits()
    card["lib"] = lib
    assert _fits()
    monkeypatch.setenv(L._NEMOCHONK_ROCM_CACHE_SWITCH, "0")
    assert not _fits()


def _intent(**typed):
    auto = dict(
        model_identifier = MODEL, gguf_path = MODEL, n_ctx = 0, n_parallel = 4, n_parallel_from_default = True
    )
    return L.GgufLoadIntent(**{**auto, **typed})


@pytest.mark.parametrize(
    "typed",
    [
        {"n_ctx": 131072},
        {"n_ubatch": 1024},
        {"cache_type_kv": "q8_0"},
        {"extra_args": ["--threads", "4"]},
        {"speculative_type": "draft-mtp"},
        {"spec_draft_n_max": 3},
        {"tensor_parallel": True},
        {"n_parallel": 1},
        {"n_parallel": 2, "n_parallel_from_default": False},
        {"n_batch": 4096},
        {"n_threads": 8},
        {"cache_ram": 0},
        {"cache_ram": 4096},
        {"ctx_checkpoints": 4},
        {"load_mode": "none"},
        {"extra_args": ["--fit-target", "1088"]},
        {"extra_args": ["--flash-attn", "off"]},
        {"extra_args": ["--no-mmproj"]},
    ],
)
def test_a_setting_made_by_hand_keeps_the_launch_of_before(typed):
    assert L._nemochonk_rocm_cache_is_auto(_intent(), {})
    assert not L._nemochonk_rocm_cache_is_auto(_intent(**typed), {})


@pytest.mark.parametrize(
    "name",
    [
        *(name for name, _value in L._NEMOCHONK_ROCM_CACHE_SETS),
        "UNSLOTH_KV_LEND",
        "UNSLOTH_MEASURED_RESERVE",
        "UNSLOTH_NEMOCHONK_MOE_PREFETCH",
        "UNSLOTH_SPILL_MTP_CACHE_ALL",
        "LLAMA_ARG_BATCH",
        "LLAMA_ARG_UBATCH",
        "LLAMA_ARG_FIT_TARGET",
        "LLAMA_ARG_CACHE_RAM",
        "LLAMA_ARG_THREADS",
        "LLAMA_ARG_FLASH_ATTN",
    ],
)
def test_a_variable_of_the_user_keeps_the_launch_of_before(name):
    assert not L._nemochonk_rocm_cache_is_auto(_intent(), {name: "1"})


def test_a_chosen_card_and_pictures_off_are_no_settings_of_the_launch():
    for beside in ({"disable_vision": True}, {"gpu_ids": [0]}, {"extra_args": ["--verbose"]}):
        assert L._nemochonk_rocm_cache_is_auto(_intent(**beside), {"LLAMA_SERVER_PATH": "/x"})


def test_the_cache_gets_its_own_reserve(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    cmd = ["llama-server", "-m", MODEL, "--fit", "on", "--fit-target", "512", "-c", "294400"]
    cmd += ["--model-draft", DRAFTER, "--spec-type", "draft-mtp"]
    cmd += ["--moe-cache-mib", "auto"]
    sets = dict(L._NEMOCHONK_ROCM_CACHE_SETS)
    for env, want in (({}, "1024"), ({"LLAMA_KV_LEND": "20480"}, "1024"), (sets, "1088")):
        got = L._rocm_card16_fit_target_argv(cmd, env, 0, (16100,))
        assert got[got.index("--fit-target") + 1] == want
        assert got[-2:] == ["--spec-draft-n-ubatch", "256"]


@pytest.mark.parametrize(
    "ctx, cache, gets", [(294400, "auto", 1), (32768, "auto", 0), (294400, "0", 0)]
)
def test_the_launch_gets_its_variables_also_when_no_other_row_sets_one(card, ctx, cache, gets):
    backend = B.__new__(B)
    backend._architecture, backend._nemochonk_rocm_cache = "nemochonk", True
    cmd = ["llama-server", "-m", MODEL, "-c", str(ctx), "--moe-cache-mib", cache]
    env = backend._pin_opt_in_spawn_env(cmd, {"PATH": "/x"}, (0,), rows = ())
    assert env == ({"PATH": "/x", **dict(L._NEMOCHONK_ROCM_CACHE_SETS)} if gets else None)
