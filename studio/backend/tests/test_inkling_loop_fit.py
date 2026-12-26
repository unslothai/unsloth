# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keep the expert cache unless the selected server can place Inkling's loop first."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402


@pytest.fixture
def plan(tmp_path, monkeypatch):
    for key in (
        *lc._MOE_CACHE_USER_OWNED_ENV,
        *lc._VRAM_FIT_VOIDING_ENV_VARS,
        "LLAMA_ARG_N_GPU_LAYERS",
        "UNSLOTH_MOE_CACHE_CPU_SHARE",
        "LLAMA_ARG_MOE_CACHE_CPU_SHARE",
        "LLAMA_FIT_LOOP_EXPERTS",
    ):
        monkeypatch.delenv(key, raising = False)
    server = tmp_path / "llama-server"
    server.write_bytes(b"\x7fELF\0libllama-server-impl.so\0")
    (tmp_path / "libllama-server-impl.so").write_bytes(b"\x7fELF\0libllama-common.so.1\0")
    (tmp_path / "libllama-common.so.1").write_bytes(
        b"\0Inkling loop experts first, first overflow block %u (rank %u)\0"
    )
    b = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    b._architecture = "inkling2_loop"
    b._n_layers, b._loop_start, b._loop_end, b._loop_count = 48, 6, 18, 3
    b._n_experts, b._expert_used_count = 128, 8
    monkeypatch.setattr(lc, "_spilled_decode_threads", lambda threads: threads)

    def run(
        share = 0.545,
        link = 7.88,
        threads = 15,
        model = "Inkling-2-Mini-UD-Q4_K_XL.gguf",
    ):
        b._nvidia_host_link = lambda: (link, 3) if link is not None else None
        return b._inkling_loop_prefers_fit(str(server), model, share, threads)

    return b, run


def test_default_on_with_kill_switch(monkeypatch):
    monkeypatch.delenv(lc._INKLING_LOOP_FIT_ENV, raising = False)
    assert lc._moe_switch(lc._INKLING_LOOP_FIT_ENV) != "off"
    for value in ("0", "off", "false"):
        monkeypatch.setenv(lc._INKLING_LOOP_FIT_ENV, value)
        assert lc._moe_switch(lc._INKLING_LOOP_FIT_ENV) == "off"


def test_kill_switch_gates_the_planner():
    import inspect

    src = inspect.getsource(lc.LlamaCppBackend.load_model)
    gate = src.index('_moe_switch(_INKLING_LOOP_FIT_ENV) != "off"')
    assert (
        gate
        < src.index("self._inkling_loop_prefers_fit(")
        < src.index("_moe_cache_candidate = False", gate)
    )


def test_server_without_637_keeps_cache(plan, tmp_path):
    _, run = plan
    (tmp_path / "libllama-common.so.1").write_bytes(b"\0common_fit_draft_target\0")
    assert not run()


def test_only_the_linked_fitter_counts(plan, tmp_path):
    _, run = plan
    assert run()
    (tmp_path / "libllama-server-impl.so").write_bytes(b"\x7fELF\0libllama.so.1\0")
    assert not run()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"share": None},
        {"share": 0.23},
        {"share": 0.70},
        {"link": None},
        {"link": 0},
        {"link": 15.76},
        {"threads": None},
        {"threads": 12},
        {"model": "Inkling-2-Mini-IQ3_XXS.gguf"},
        {"model": "Inkling-2-Mini-Q4_K_M.gguf"},
        {"model": "Inkling-2-Mini-UD-Q5_K_XL.gguf"},
        {"model": "Inkling-2-Mini-Q8_0.gguf"},
        {"link": 31.5},
        {"share": 0.51},
        {"share": 0.61},
    ],
)
def test_ineligible_hosts_and_weights_keep_cache(plan, kwargs):
    assert not plan[1](**kwargs)


@pytest.mark.parametrize(
    "name, value",
    [
        ("LLAMA_FIT_LOOP_EXPERTS", "0"),
        ("UNSLOTH_MOE_CACHE_CPU_SHARE", "off"),
        ("LLAMA_ARG_MOE_CACHE_CPU_SHARE", "0.75"),
        ("LLAMA_ARG_OVERRIDE_TENSOR", "exps=CPU"),
        ("LLAMA_ARG_MOE_CACHE_MIB", "auto"),
        ("LLAMA_ARG_FIT_TARGET", "1400"),
        ("LLAMA_ARG_N_GPU_LAYERS", "20"),
    ],
)
def test_respect_user_settings(plan, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    assert not plan[1]()


@pytest.mark.parametrize(
    "name,value",
    [
        ("_architecture", "inkling2"),
        ("_architecture", "qwen4exp"),
        ("_n_layers", 24),
        ("_loop_start", 5),
        ("_loop_count", 2),
        ("_n_experts", 256),
        ("_expert_used_count", 4),
    ],
)
def test_require_physical_loop_layout(plan, name, value):
    setattr(plan[0], name, value)
    assert not plan[1]()
