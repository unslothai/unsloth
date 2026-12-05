# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4 drafts MTP depth 2 on GPU and CPU alike (CPU was 3) when nothing names one. It is identified by its
sampling-defaults family (id / repo / path) or a GGUF general.name starting with Qwen4, never by the qwen4exp
architecture alone, which Qwen3.8-Flash-Next shares; that model and other families keep 2 on GPU / 3 on CPU.
A user depth still wins. The launch argv, the load pricing and the memory estimate use the same default."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_drafter_launch_flags import _backend as _flags_backend  # noqa: E402
from test_llama_cpp_placement import (  # noqa: E402
    _hybrid_reserve_backend,
    _recorded_mtp_reserve_and_callbacks,
)
from test_memory_estimate import ri  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402

QWEN4_N = lc._QWEN4_MTP_DRAFT_N_MAX

# Same id shapes as test_qwen4_sampling_defaults.py.
QWEN4_IDS = [
    "org/qwen4-test",
    "org/qwen4-test-gguf",
    "org/qwen4_moe-test",
    "org/qwen4-test-gguf:variant",
    "/home/u/.cache/huggingface/hub/models--org--qwen4-test-gguf/snapshots/deadbeef",
    "/data/models/qwen4-test-gguf/qwen4-test.gguf",
    "org/Qwen4-test-GGUF",
    "/models/Qwen4-test-Q4.gguf",
    "Qwen4-test-Q4.gguf",
]
FLASH_NEXT_IDS = [
    "org/qwen3.8-flash-next-test-gguf",
    "ORG/Qwen3.8-Flash-Next-Test-GGUF",
    "/data/models/qwen3.8-flash-next-test-gguf/qwen3.8-flash-next-test.gguf",
    "Qwen3.8-Flash-Next-test-Q4.gguf",
]


def test_qwen4_depth_is_two():
    assert QWEN4_N == 2


@pytest.mark.parametrize("has_gpu", [True, False])
@pytest.mark.parametrize("model_id", QWEN4_IDS)
def test_qwen4_ids_get_the_fixed_depth_on_every_platform(model_id, has_gpu):
    assert lc._mtp_default_draft_n_max(has_gpu, (model_id,)) == QWEN4_N


@pytest.mark.parametrize("has_gpu", [True, False])
@pytest.mark.parametrize("header", ["Qwen4 Test", "qwen4-test"])
def test_a_qwen4_gguf_name_gets_the_fixed_depth(header, has_gpu):
    assert lc._mtp_default_draft_n_max(has_gpu, ("/models/model.gguf",), (header,)) == QWEN4_N


@pytest.mark.parametrize("model_id", FLASH_NEXT_IDS)
def test_flash_next_ids_keep_the_platform_default(model_id):
    assert lc._mtp_default_draft_n_max(True, (model_id,)) == 2
    assert lc._mtp_default_draft_n_max(False, (model_id,)) == 3
    # Another family's name vetoes a stray qwen4 path component or header.
    assert lc._mtp_default_draft_n_max(True, (model_id, "/data/qwen4-runs/x.gguf")) == 2
    assert lc._mtp_default_draft_n_max(False, (model_id,), ("Qwen4 Test",)) == 3


def test_a_flash_next_gguf_name_keeps_the_platform_default():
    names = ("/data/qwen4-runs/model.gguf",)
    assert lc._mtp_default_draft_n_max(True, names, ("Qwen3.8 Flash Next Test",)) == 2
    assert lc._mtp_default_draft_n_max(False, (), ("Qwen3.8-Flash-Next-Test",)) == 3


@pytest.mark.parametrize("model_id", ["org/qwen3.5-35b-a3b-gguf", "org/some-model", None])
def test_other_models_keep_the_platform_default(model_id):
    assert lc._mtp_default_draft_n_max(True, (model_id,)) == 2
    assert lc._mtp_default_draft_n_max(False, (model_id,)) == 3


def test_inkling2_dspark_default_is_unchanged():
    assert lc._dspark_default_draft_n_max("inkling2") == 2
    assert lc._dspark_default_draft_n_max("qwen4exp") == 3


def _mtp_flags(
    monkeypatch,
    model_id,
    *,
    gpus,
    spec_draft_n_max = None,
    extra_args = None,
):
    backend = _flags_backend(monkeypatch)
    backend._architecture = "qwen4exp"
    backend._nextn_predict_layers = 1  # an embedded MTP head
    flags = backend._build_speculative_flags(
        speculative_type = "mtp",
        spec_draft_n_max = spec_draft_n_max,
        extra_args = extra_args,
        model_identifier = model_id,
        model_path = None,
        gpus = gpus,
        binary = "/fake/llama-server",
    )
    return backend, flags


def _depth(flags):
    return int(flags[flags.index("--spec-draft-n-max") + 1])


@pytest.mark.parametrize("gpus", [True, False])
def test_launch_flags_draft_the_qwen4_depth_on_gpu_and_cpu(monkeypatch, gpus):
    _backend, flags = _mtp_flags(monkeypatch, "org/qwen4-test-gguf", gpus = gpus)
    assert "draft-mtp" in flags
    assert _depth(flags) == QWEN4_N


@pytest.mark.parametrize("gpus,expected", [(True, 2), (False, 3)])
def test_launch_flags_keep_flash_next_on_the_platform_default(monkeypatch, gpus, expected):
    # Same qwen4exp architecture, different model: today's depth.
    _backend, flags = _mtp_flags(monkeypatch, "org/qwen3.8-flash-next-test-gguf", gpus = gpus)
    assert _depth(flags) == expected


def test_launch_flags_honor_the_request_field_for_qwen4(monkeypatch):
    backend, flags = _mtp_flags(monkeypatch, "org/qwen4-test-gguf", gpus = True, spec_draft_n_max = 3)
    assert _depth(flags) == 3
    assert backend.spec_draft_n_max == 3


def _qwen4_reserve_backend(tmp_path, header_names):
    tmp_path.mkdir(parents = True, exist_ok = True)
    backend, gguf, _sidecar = _hybrid_reserve_backend(tmp_path)
    read = backend._read_gguf_metadata

    def read_metadata(path):
        read(path)
        backend._architecture = "qwen4exp"
        backend._gguf_general_names = header_names

    backend._read_gguf_metadata = read_metadata
    return backend, gguf


def _launched_and_priced(
    tmp_path,
    model_id,
    header_names = (),
    **load_kwargs,
):
    """The launched --spec-draft-n-max (last wins) and the MTP reserve the fit was asked to hold back."""
    backend, gguf = _qwen4_reserve_backend(tmp_path, header_names)
    launched = {}
    import test_llama_cpp_placement as placement

    real_launch = placement._launch

    def spy_launch(*args, **kwargs):
        result = real_launch(*args, **kwargs)
        launched.update(result)
        return result

    placement._launch = spy_launch
    try:
        charged, _fns = _recorded_mtp_reserve_and_callbacks(
            backend,
            gguf,
            model_identifier = model_id,
            n_ctx = 8192,
            n_parallel = 4,
            speculative_type = "mtp",
            **load_kwargs,
        )
    finally:
        placement._launch = real_launch
    assert backend._mamba_recurrent_state_bytes(n_parallel = 4) > 0
    cmd = launched["cmd"]
    depth = int(cmd[len(cmd) - 1 - cmd[::-1].index("--spec-draft-n-max") + 1])
    return depth, set(charged)


Q4 = "org/qwen4-test-gguf"
FLASH = "org/qwen3.8-flash-next-test-gguf"


def _priced_at(tmp_path, model_id, n):
    depth, charged = _launched_and_priced(tmp_path / f"pin{n}", model_id, spec_draft_n_max = n)
    assert depth == n
    return charged


def test_qwen4_launch_and_pricing_share_the_default_depth(tmp_path, monkeypatch):
    # The fixture has no experts, so it prices like a dense in-file head; Qwen4 (MoE) keeps the copies.
    monkeypatch.setenv("UNSLOTH_MTP_ROLLBACK_RESERVE", "on")
    depth, charged = _launched_and_priced(tmp_path / "default", Q4)
    assert depth == QWEN4_N
    assert charged == _priced_at(tmp_path, Q4, QWEN4_N)
    # The rollback state is priced per drafted token, so a deeper default would cost more.
    assert charged != _priced_at(tmp_path, Q4, 3)


def test_a_qwen4_gguf_name_alone_sets_the_launch_depth(tmp_path):
    depth, _charged = _launched_and_priced(
        tmp_path / "header", "test", header_names = ("Qwen4 Test",)
    )
    assert depth == QWEN4_N


def test_flash_next_launch_and_pricing_keep_the_gpu_default(tmp_path):
    depth, charged = _launched_and_priced(
        tmp_path / "default", FLASH, header_names = ("Qwen3.8 Flash Next Test",)
    )
    assert depth == 2
    assert charged == _priced_at(tmp_path, FLASH, 2)


def test_qwen4_request_field_wins_over_the_default(tmp_path):
    depth, _charged = _launched_and_priced(tmp_path / "field", Q4, spec_draft_n_max = 3)
    assert depth == 3


def test_qwen4_extras_depth_wins_over_the_default(tmp_path):
    depth, charged = _launched_and_priced(
        tmp_path / "extras", Q4, extra_args = ["--spec-draft-n-max", "3"]
    )
    assert depth == 3
    assert charged == _priced_at(tmp_path, Q4, 3)


@pytest.mark.parametrize("gpu_count", [1, 0])
def test_memory_estimate_uses_the_qwen4_default(monkeypatch, gpu_count):
    monkeypatch.setattr(
        ri.LlamaCppBackend, "_effective_gpu_count", classmethod(lambda cls: gpu_count)
    )
    config = SimpleNamespace(gguf_dspark_file = None)
    drafter = "/tmp/mtp-model.gguf"

    def est(
        model_id,
        requested = None,
        extras = (),
        header_names = (),
    ):
        return ri._estimate_draft_n_max(
            config,
            drafter,
            requested = requested,
            extras = list(extras),
            model_names = (model_id, "/tmp/model.gguf"),
            header_names = header_names,
        )

    platform = 2 if gpu_count else 3
    assert est(Q4) == QWEN4_N
    assert est("test", header_names = ("Qwen4 Test",)) == QWEN4_N
    assert est(FLASH) == platform
    assert est(FLASH, header_names = ("Qwen3.8 Flash Next Test",)) == platform
    assert est("org/qwen3.5-35b-a3b-gguf") == platform
    assert est(Q4, requested = 3) == 3
    assert est(Q4, extras = ["--spec-draft-n-max", "3"]) == 3


# Split across GPUs: one drafted token.


def test_split_depth_is_one():
    assert lc._QWEN4_SPLIT_MTP_DRAFT_N_MAX == 1


def _split_flags(
    monkeypatch,
    model_id,
    *,
    split,
    spec_draft_n_max = None,
):
    backend = _flags_backend(monkeypatch)
    backend._architecture = "qwen4exp"
    backend._nextn_predict_layers = 1
    flags = backend._build_speculative_flags(
        speculative_type = "mtp",
        spec_draft_n_max = spec_draft_n_max,
        extra_args = None,
        model_identifier = model_id,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        split_across_gpus = split,
    )
    return backend, flags


@pytest.mark.parametrize("split,expected", [(True, 1), (False, QWEN4_N)])
def test_qwen4_drafts_one_token_when_split_across_gpus(monkeypatch, split, expected):
    _backend, flags = _split_flags(monkeypatch, Q4, split = split)
    assert _depth(flags) == expected


@pytest.mark.parametrize("model_id", [FLASH, "org/qwen3.5-35b-a3b-gguf", "org/some-model"])
def test_other_models_keep_their_depth_when_split(monkeypatch, model_id):
    _backend, flags = _split_flags(monkeypatch, model_id, split = True)
    assert _depth(flags) == 2


def test_a_user_depth_wins_over_the_split_depth(monkeypatch):
    backend, flags = _split_flags(monkeypatch, Q4, split = True, spec_draft_n_max = 3)
    assert _depth(flags) == 3
    assert backend.spec_draft_n_max == 3


def _two_gpu_launch_depth(
    tmp_path,
    model_id,
    gpus,
    *,
    vulkan = False,
    **load_kwargs,
):
    backend, gguf = _qwen4_reserve_backend(tmp_path, ())
    if vulkan:
        backend._is_vulkan_backend = lambda _binary = None: True
    backend._select_gpus = lambda *args, **kwargs: (list(gpus), False)
    backend._select_gpus_split_aware = lambda *args, **kwargs: (list(gpus), False)
    import test_llama_cpp_placement as placement

    cmd = placement._launch(
        backend,
        gguf,
        model_identifier = model_id,
        n_ctx = 8192,
        n_parallel = 4,
        speculative_type = "mtp",
        **load_kwargs,
    )["cmd"]
    return int(cmd[len(cmd) - 1 - cmd[::-1].index("--spec-draft-n-max") + 1])


@pytest.mark.parametrize(
    "model_id,gpus,expected",
    [(Q4, (0, 1), 1), (Q4, (0,), QWEN4_N), (FLASH, (0, 1), 2)],
    ids = ["qwen4_two_gpus", "qwen4_one_gpu", "flash_next_two_gpus"],
)
def test_the_launch_drafts_one_token_only_for_a_split_qwen4(tmp_path, model_id, gpus, expected):
    assert _two_gpu_launch_depth(tmp_path, model_id, gpus) == expected


def test_a_user_depth_wins_on_a_split_launch(tmp_path):
    assert _two_gpu_launch_depth(tmp_path, Q4, (0, 1), spec_draft_n_max = 3) == 3


def test_a_rocm_split_launch_drafts_one_token(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.LlamaCppBackend, "_host_torch_is_rocm", staticmethod(lambda: True))
    assert _two_gpu_launch_depth(tmp_path, Q4, (0, 1)) == 1


def test_a_vulkan_split_launch_keeps_the_default_depth(tmp_path):
    assert _two_gpu_launch_depth(tmp_path, Q4, (0, 1), vulkan = True) == QWEN4_N
