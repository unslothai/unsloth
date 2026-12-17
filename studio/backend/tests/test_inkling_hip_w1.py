# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Inkling-2-Mini on one RX 7900 XTX (Linux ROCm): the measured launch swaps the selected _Old DSpark sidecar for
the mainline one with its W1 row table on the host, prices W1 as host RAM and emits the placement flags.
UNSLOTH_INKLING_HIP_W1=0 and every other launch keep the _Old plan."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from core.inference import llama_cpp as L
from core.inference.llama_cpp import (
    _INKLING_DSPARK_MAINLINE,
    _INKLING_DSPARK_MAINLINE_BYTES,
    _INKLING_DSPARK_OLD,
    _INKLING_DSPARK_W1_BYTES,
    _INKLING_HIP_W1_FLAGS,
    _inkling_hip_w1_launch_matches,
    _pick_dspark,
)

B = L.LlamaCppBackend
CAPS = {
    "supports_dspark": True,
    "supports_draft_row_placement": True,
    "supports_spec_draft_n_ubatch": True,
}


def _gate(**over):
    kw = dict(
        env = {},
        platform = "linux",
        draft_path = "/m/" + _INKLING_DSPARK_OLD,
        model_path = "/m/Inkling-2-Mini-UD-Q4_K_XL.gguf",
        architecture = "inkling2_loop",
        spec_requested = "auto",
        spec_effective = "dspark",
        draft_engages = True,
        n_parallel = 4,
        draft_n_max = 2,
        explicit_draft_n_max = None,
        ubatch = 512,
        kv_unified = True,
        flash_attn = True,
        gpu_memory_mode = "auto",
        tensor_parallel = False,
        extra_args = [],
        n_gpus = 1,
        backend = "rocm",
        caps = CAPS,
    )
    kw.update(over)
    return _inkling_hip_w1_launch_matches(**kw)


def test_the_measured_launch_matches_by_default():
    assert _gate()
    assert _gate(env = {"UNSLOTH_INKLING_HIP_W1": "1"})


@pytest.mark.parametrize("value", ["0", " 0 "])
def test_the_kill_switch_keeps_old(value):
    assert not _gate(env = {"UNSLOTH_INKLING_HIP_W1": value})


@pytest.mark.parametrize(
    "over",
    [
        dict(platform = "win32"),
        dict(platform = "darwin"),
        dict(backend = "vulkan"),
        dict(backend = "cuda"),
        dict(backend = "unified"),
        dict(n_gpus = 2),
        dict(n_gpus = 0),
        dict(n_parallel = 3),
        dict(n_parallel = 1),
        dict(draft_n_max = 3),
        dict(explicit_draft_n_max = 2),
        dict(ubatch = 1024),
        dict(kv_unified = False),
        dict(flash_attn = False),
        dict(gpu_memory_mode = "manual"),
        dict(tensor_parallel = True),
        dict(extra_args = ["--threads", "8"]),
        dict(env = {"LLAMA_ARG_N_PARALLEL": "4"}),
        dict(spec_requested = "dspark"),
        dict(spec_effective = "auto"),
        dict(draft_engages = False),
        dict(architecture = "qwen4"),
        dict(model_path = "/m/Inkling-2-Mini-UD-Q5_K_XL.gguf"),
        dict(draft_path = "/m/dspark-Inkling-2-Mini-BF16.gguf"),
        dict(draft_path = None),
        dict(caps = {**CAPS, "supports_draft_row_placement": False}),
        dict(caps = {**CAPS, "supports_spec_draft_n_ubatch": False}),
        dict(caps = {**CAPS, "supports_dspark": False}),
    ],
)
def test_each_near_miss_keeps_old(over):
    assert not _gate(**over)


def test_the_gate_takes_either_inkling_sidecar():
    # The mainline sidecar is picked first by default; UNSLOTH_INKLING_DSPARK_MAINLINE=0 picks _Old again.
    assert _gate(draft_path = "/m/" + _INKLING_DSPARK_MAINLINE)
    assert _gate(draft_path = "/m/" + _INKLING_DSPARK_OLD)


def test_selection_prefers_mainline_unless_turned_off(monkeypatch):
    from utils.models.drafters import preference
    for on, expected in ((True, _INKLING_DSPARK_MAINLINE), (False, _INKLING_DSPARK_OLD)):
        monkeypatch.setattr(preference, "_INKLING_DSPARK_MAINLINE", on)
        assert _pick_dspark([_INKLING_DSPARK_MAINLINE, _INKLING_DSPARK_OLD]) == expected
        assert _pick_dspark([_INKLING_DSPARK_OLD, _INKLING_DSPARK_MAINLINE]) == expected


def test_flags_and_host_bytes():
    assert _INKLING_HIP_W1_FLAGS == (
        "--spec-draft-override-tensor",
        "^markov_w1[.]weight$=CPU",
        "--spec-draft-threads",
        "1",
        "--spec-draft-threads-batch",
        "1",
    )
    assert _INKLING_DSPARK_W1_BYTES == 102_429_696
    assert _INKLING_DSPARK_MAINLINE_BYTES == 503_889_952


def _sidecars(
    tmp_path,
    *,
    main = True,
    old = True,
    main_size = _INKLING_DSPARK_MAINLINE_BYTES,
):
    if old:
        (tmp_path / _INKLING_DSPARK_OLD).write_bytes(b"GGUF")
    if main:
        with open(tmp_path / _INKLING_DSPARK_MAINLINE, "wb") as f:
            f.truncate(main_size)
    return str(tmp_path / _INKLING_DSPARK_OLD)


@pytest.fixture
def backend(monkeypatch):
    b = B.__new__(B)
    monkeypatch.setattr(
        B,
        "hip_device_inventory",
        staticmethod(
            lambda *a, **k: [
                dict(index = 0, name = "AMD Radeon RX 7900 XTX", free_mib = 24000, total_mib = 24560)
            ]
        ),
    )
    monkeypatch.setattr(B, "_host_torch_is_rocm", staticmethod(lambda: False))
    table = {
        "markov_w1.weight": _INKLING_DSPARK_W1_BYTES,
        "markov_w2.weight": _INKLING_DSPARK_W1_BYTES,
    }
    monkeypatch.setattr(B, "_gguf_tensor_table", lambda self, p: dict(table))
    return b


def test_mainline_beside_old_on_a_7900_xtx(backend, tmp_path):
    old = _sidecars(tmp_path)
    assert backend._inkling_hip_w1_mainline(None, old) == str(tmp_path / _INKLING_DSPARK_MAINLINE)


@pytest.mark.parametrize(
    "name", ["AMD Radeon RX 7900 XT", "AMD Radeon RX 7900 GRE", "AMD Radeon AI PRO R9700"]
)
def test_other_cards_keep_old(backend, tmp_path, monkeypatch, name):
    old = _sidecars(tmp_path)
    monkeypatch.setattr(
        B, "hip_device_inventory", staticmethod(lambda *a, **k: [dict(index = 0, name = name)])
    )
    assert backend._inkling_hip_w1_mainline(None, old) is None


def test_two_cards_keep_old(backend, tmp_path, monkeypatch):
    old = _sidecars(tmp_path)
    xtx = dict(index = 0, name = "AMD Radeon RX 7900 XTX")
    monkeypatch.setattr(
        B, "hip_device_inventory", staticmethod(lambda *a, **k: [xtx, dict(xtx, index = 1)])
    )
    assert backend._inkling_hip_w1_mainline(None, old) is None


def test_rocm_torch_names_the_card_when_the_build_list_is_empty(backend, tmp_path, monkeypatch):
    old = _sidecars(tmp_path)
    monkeypatch.setattr(B, "hip_device_inventory", staticmethod(lambda *a, **k: []))
    monkeypatch.setattr(B, "_host_torch_is_rocm", staticmethod(lambda: True))
    torch = pytest.importorskip("torch")

    class _P:
        name = "AMD Radeon RX 7900 XTX"

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: _P())
    assert backend._inkling_hip_w1_mainline(None, old) == str(tmp_path / _INKLING_DSPARK_MAINLINE)
    monkeypatch.setattr(B, "_host_torch_is_rocm", staticmethod(lambda: False))
    assert backend._inkling_hip_w1_mainline(None, old) is None


def test_one_sidecar_missing_keeps_today(backend, tmp_path):
    assert backend._inkling_hip_w1_mainline(None, _sidecars(tmp_path, main = False)) is None
    # The selected mainline sidecar alone takes the W1 placement as it is: there is nothing to swap.
    other = tmp_path / "only_main"
    other.mkdir()
    _sidecars(other, old = False)
    main = str(other / _INKLING_DSPARK_MAINLINE)
    assert backend._inkling_hip_w1_mainline(None, main) == main
    assert _gate(draft_path = main)


def test_other_mainline_file_keeps_old(backend, tmp_path, monkeypatch):
    old = _sidecars(tmp_path, main_size = _INKLING_DSPARK_MAINLINE_BYTES + 32)
    assert backend._inkling_hip_w1_mainline(None, old) is None
    old = _sidecars(tmp_path)
    monkeypatch.setattr(B, "_gguf_tensor_table", lambda self, p: {"markov_w1.weight": 1})
    assert backend._inkling_hip_w1_mainline(None, old) is None
    monkeypatch.setattr(B, "_gguf_tensor_table", lambda self, p: None)
    assert backend._inkling_hip_w1_mainline(None, old) is None


def test_a_failed_probe_keeps_old(backend, tmp_path, monkeypatch):
    old = _sidecars(tmp_path)

    def boom(*a, **k):
        raise RuntimeError("probe")

    monkeypatch.setattr(B, "hip_device_inventory", staticmethod(boom))
    assert backend._inkling_hip_w1_mainline(None, old) is None


def test_load_model_wiring():
    """The swap runs before the drafter is priced, W1 leaves the device weights and joins the host
    bytes, and the flags follow only the swapped --model-draft."""
    src = Path(L.__file__).read_text(encoding = "utf-8")
    swap = src.index("if _inkling_hip_w1_launch_matches(")
    priced = src.index("_cli_draft_for_budget = _extra_args_mtp_draft_path(extra_args, env = {})")
    weights = src.index("_mtp_draft_weights = max(0, _mtp_draft_weights - _ink_w1_host)")
    host = src.index('_fit_load_mode_kwargs["host_only_bytes"] += _ink_w1_host')
    emit = src.index("spec_flags.extend(_INKLING_HIP_W1_FLAGS)")
    assert swap < priced < weights < host < emit
    block = src[src.rindex("if (", 0, emit) : emit]
    assert "_ink_w1_host" in block and '"--model-draft" in spec_flags' in block
    assert src.count("_ink_w1_host = _INKLING_DSPARK_W1_BYTES") == 1
    # Both launch commits (GPU and CPU fallback) record the _Old path the swap replaced.
    assert src.count("_ink_old_path if launch_mtp_draft_path == mtp_draft_path else None") == 2


def test_capability_probe_needs_all_three_draft_flags():
    src = Path(L.__file__).read_text(encoding = "utf-8")
    i = src.index("supports_draft_row_placement = bool(")
    probe = src[i : src.index(")", src.index("--spec-draft-threads-batch", i)) + 1]
    for name in (
        "--spec-draft-override-tensor",
        "--spec-draft-threads",
        "--spec-draft-threads-batch",
    ):
        assert f'_is_real("{name}")' in probe


def _reuses(tmp_path, *, loaded, swapped_from, requested):
    from core.inference.llama_cpp import GgufLoadIntent

    model = tmp_path / "Inkling-2-Mini-UD-Q4_K_XL.gguf"
    model.write_bytes(b"")
    backend = B()
    backend._process = object()
    backend._healthy = True
    backend._model_identifier = "owner/repo"
    backend._requested_n_ctx = 8192
    backend._cache_type_kv = None
    backend._reasoning_budget = -1
    backend._reasoning_budget_message = ""
    backend._speculative_type = "draft-dspark"
    backend._spec_drafter_kind = "dspark"
    backend._requested_spec_mode = "auto"
    backend._chat_template_override = None
    backend._is_vision = False
    backend._extra_args = None
    backend._extra_args_source = None
    backend._gguf_path = str(model)
    backend._mtp_draft_path = loaded
    backend._inkling_hip_w1_old_path = swapped_from
    return backend.adopt_load_intent_if_matched(
        GgufLoadIntent(
            gguf_path = str(model),
            model_identifier = "owner/repo",
            hf_variant = None,
            n_ctx = 8192,
            cache_type_kv = None,
            speculative_type = "auto",
            chat_template_override = None,
            extra_args = None,
            is_vision = False,
            dspark_draft_path = requested,
        )
    )


def test_a_repeat_load_reuses_the_swapped_server(tmp_path):
    """The W1 launch runs the mainline head for a request naming _Old; the same request again must not
    tear the server down and relaunch it on every Apply."""
    old = _sidecars(tmp_path)
    main = str(tmp_path / _INKLING_DSPARK_MAINLINE)
    assert _reuses(tmp_path, loaded = main, swapped_from = old, requested = old)
    # Without the record the mainline path reads as a changed drafter.
    assert not _reuses(tmp_path, loaded = main, swapped_from = None, requested = old)
    # A request naming the mainline file itself is a different launch.
    assert not _reuses(tmp_path, loaded = main, swapped_from = old, requested = main)
