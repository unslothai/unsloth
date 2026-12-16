# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

# A sibling test may put this directory on sys.path and import this file top-level.
try:
    from ._sparse_file import extend_sparse
except ImportError:
    from _sparse_file import extend_sparse

from core.inference import diffusion_multigpu as mg
from core.inference import sd_cpp_multigpu as smg
from core.inference.sd_cpp_args import without_device_backend_flags

MIB = 1 << 20
Q2_DIT, Q2_TE, VIDEO_VAE, AUDIO_VAE = 6_413, 12_495, 4_967, 577
T4_FREE = 14_900
OFFLOAD = ("--offload-to-cpu", "--diffusion-fa", "--max-vram", "-1", "--stream-layers")


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (
        "UNSLOTH_DIFFUSION_MULTIGPU",
        "UNSLOTH_DIFFUSION_MULTIGPU_ALL",
        smg.H3_MULTI_GPU_ENV,
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(mg, "_rocm_torch", lambda: False)
    monkeypatch.setattr(mg, "_capability", lambda o: (7, 5))


def _sparse(path: Path, mib: int) -> str:
    with open(path, "wb") as f:
        extend_sparse(f, int(mib) * MIB)
    return str(path)


def _files(tmp_path, te = Q2_TE):
    return types.SimpleNamespace(
        diffusion_model = _sparse(tmp_path / "dit.gguf", Q2_DIT),
        llm = _sparse(tmp_path / "te.gguf", te),
        vae = _sparse(tmp_path / "vae.safetensors", VIDEO_VAE),
        audio_vae = _sparse(tmp_path / "audio_vae.safetensors", AUDIO_VAE),
    )


NAMES = {0: "CUDA0", 1: "CUDA1"}


def _automatic():
    import dataclasses
    return dataclasses.replace(mg.make_selection(0, [0, 1]), automatic = True)


def _split(
    tmp_path,
    *,
    selection = None,
    free = T4_FREE,
    te = Q2_TE,
    **kw,
):
    args = dict(
        primary = None,
        offload = OFFLOAD,
        memory_mode = "auto",
        device_name_of = NAMES.get,
        params_backend_ok = True,
        limit_of = lambda o: free - smg.H3_ENCODER_CARD_RESERVE_MIB,
    )
    args.update(kw)
    selection = _automatic() if selection is None else selection
    with mg.selection_scope(selection):
        return smg.h3_split_for_load(_files(tmp_path, te = te), **args)


def test_the_q2_encoder_moves_to_the_second_t4_and_the_rest_stays_on_the_first(tmp_path):
    split, why = _split(tmp_path)
    assert why is None and split is not None
    assert (split.primary, split.secondary) == (0, 1)
    flags = split.flags(OFFLOAD)
    assert flags == [
        "--backend",
        "diffusion=CUDA0,te=CUDA1,vae=CUDA0",
        "--params-backend",
        "te=CUDA1",
    ]
    placement = split.describe()["placement"]
    assert placement == {
        "diffusion_model": "cuda:0",
        "text_encoders": "cuda:1",
        "vae": "cuda:0",
        "audio_vae": "cuda:0",
    }
    assert "12495 MiB" in split.reason


def test_an_explicit_two_card_pick_splits_too(tmp_path):
    split, why = _split(tmp_path, selection = mg.make_selection(0, [0, 1]), primary = 0)
    assert split is not None and split.secondary == 1


@pytest.mark.parametrize(
    "kw, needle",
    [
        (dict(free = 13_000), "needs 13519 MiB resident"),
        (dict(te = 17_374), "needs 18398 MiB resident"),
        (dict(memory_mode = "balanced"), "memory mode 'balanced'"),
        (dict(memory_mode = "low_vram"), "memory mode 'low_vram'"),
        (dict(offload = OFFLOAD + ("--clip-on-cpu",)), "runs on the CPU"),
        (dict(params_backend_ok = False), "no --params-backend"),
        (dict(device_name_of = {0: "CUDA0"}.get), "no separate device name"),
        (dict(device_name_of = lambda o: "CUDA0"), "no separate device name"),
    ],
)
def test_every_one_card_case_says_why(tmp_path, kw, needle):
    split, why = _split(tmp_path, **kw)
    assert split is None and needle in str(why)


def test_the_kill_switch_keeps_one_card(tmp_path, monkeypatch):
    monkeypatch.setenv(smg.H3_MULTI_GPU_ENV, "0")
    split, why = _split(tmp_path)
    assert split is None and why == f"{smg.H3_MULTI_GPU_ENV}=0"


def test_no_selection_or_multi_gpu_off_is_the_one_card_load_unchanged(tmp_path, monkeypatch):
    files = _files(tmp_path)
    kw = dict(
        primary = 0,
        offload = OFFLOAD,
        memory_mode = "auto",
        device_name_of = NAMES.get,
        params_backend_ok = True,
        limit_of = lambda o: 20_000,
    )
    assert smg.h3_split_for_load(files, **kw) == (None, None)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MULTIGPU_ALL", "0")
    with mg.selection_scope(_automatic()):
        assert smg.h3_split_for_load(files, **kw) == (None, None)


def test_the_fake_checkpoints_stay_sparse_on_windows(tmp_path, monkeypatch):
    # A bare truncate allocates on NTFS: these ~24 GB per test filled the windows-latest runner.
    sizes = []
    monkeypatch.setattr(sys.modules[__name__], "extend_sparse", lambda fh, size: sizes.append(size))
    _files(tmp_path)
    assert sizes == [n * MIB for n in (Q2_DIT, Q2_TE, VIDEO_VAE, AUDIO_VAE)]


def test_a_split_for_another_primary_is_not_taken(tmp_path):
    split, why = _split(tmp_path, primary = 1)
    assert split is None and why is None


def test_the_roomiest_second_card_takes_the_encoder():
    card, why = smg.plan_h3_encoder_card(
        text_encoder_mib = Q2_TE, primary = 0, secondary_limits_mib = {1: 13_600, 2: 14_000, 3: None}
    )
    assert card == 2 and why == ""


def test_the_encoder_card_limit_keeps_the_context_and_the_vram_budget_reserve(monkeypatch):
    from core.inference import diffusion_device as dd
    from core.inference import diffusion_memory as dm

    monkeypatch.setattr(dd, "smi_free_total_mib", lambda o: (T4_FREE, 15_360))
    monkeypatch.setattr(dm, "_user_budget_reserve_mib", lambda total: 0)
    assert smg.h3_encoder_card_limit_mib(1) == T4_FREE - smg.H3_ENCODER_CARD_RESERVE_MIB
    monkeypatch.setattr(dm, "_user_budget_reserve_mib", lambda total: 3_000)
    assert smg.h3_encoder_card_limit_mib(1) == T4_FREE - 3_000
    monkeypatch.setattr(dd, "smi_free_total_mib", lambda o: (None, None))
    assert smg.h3_encoder_card_limit_mib(1) is None


def test_a_cpu_text_encoder_gets_the_one_card_pin(tmp_path):
    split, _why = _split(tmp_path)
    assert split.flags((*OFFLOAD, "--clip-on-cpu")) == [
        "--backend",
        "diffusion=CUDA0,te=cpu,vae=CUDA0",
    ]


def test_a_cpu_restart_drops_the_encoder_pin_with_the_backend():
    split = smg.H3EncoderCard(0, 1, "CUDA0", "CUDA1", "r")
    flags = [*OFFLOAD, *split.flags(OFFLOAD)]
    assert without_device_backend_flags(flags) == list(OFFLOAD)


def test_the_runtime_reports_its_placement_and_stays_hashable():
    from core.inference.video_minimax_h3 import MiniMaxH3NativeRuntime

    placement = smg.H3EncoderCard(0, 1, "CUDA0", "CUDA1", "r").describe()
    runtime = MiniMaxH3NativeRuntime(engine = None, files = None, offload_flags = (), multi_gpu = placement)
    assert runtime.multi_gpu["chosen"] == "companion_split"
    assert hash(runtime) == hash(MiniMaxH3NativeRuntime(engine = None, files = None, offload_flags = ()))
