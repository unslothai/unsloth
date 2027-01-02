# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import pytest  # noqa: E402

from test_llama_cpp_placement import _hybrid_mtp_backend, _launch_auto_spec  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402

_DRAFT_CAPS = {
    "mtp_token": "draft-mtp",
    "supports_ngram_mod": True,
    "spec_draft_n_max_flag": "--spec-draft-n-max",
    "spec_draft_cache_k_flag": "--spec-draft-type-k",
    "spec_draft_cache_v_flag": "--spec-draft-type-v",
}


def _value(cmd, flag):
    values = [cmd[i + 1] for i, t in enumerate(cmd[:-1]) if t == flag]
    return values[-1] if values else None


def _mtp_backend(
    tmp_path,
    caps = _DRAFT_CAPS,
    vulkan = True,
):
    backend, gguf = _hybrid_mtp_backend(tmp_path, partial_offload = False)
    backend.probe_server_capabilities = lambda _binary = None: dict(caps)
    # Mirroring helps only on Vulkan; CUDA grows the draft compute buffer more.
    backend._is_vulkan_backend = lambda _binary = None: vulkan
    return backend, gguf


def _launch(
    tmp_path,
    monkeypatch,
    caps = _DRAFT_CAPS,
    vulkan = True,
    **kwargs,
):
    for name in ("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V"):
        monkeypatch.delenv(name, raising = False)
    backend, gguf = _mtp_backend(tmp_path, caps, vulkan)
    cmd = _launch_auto_spec(backend, gguf, **kwargs)["cmd"]
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp", cmd
    return cmd


@pytest.mark.parametrize("kv", ["q8_0", "q4_0"])
def test_the_mtp_cache_takes_the_main_kv_type(tmp_path, monkeypatch, kv):
    cmd = _launch(tmp_path, monkeypatch, cache_type_kv = kv)
    assert _value(cmd, "--cache-type-k") == kv, cmd
    assert _value(cmd, "--spec-draft-type-k") == kv, cmd
    assert _value(cmd, "--spec-draft-type-v") == kv, cmd


def test_a_cuda_or_hip_build_does_not_mirror(tmp_path, monkeypatch):
    cmd = _launch(tmp_path, monkeypatch, vulkan = False, cache_type_kv = "q4_0")
    assert _value(cmd, "--cache-type-k") == "q4_0", cmd
    assert "--spec-draft-type-k" not in cmd and "--spec-draft-type-v" not in cmd, cmd


@pytest.mark.parametrize("vulkan", [True, False])
def test_the_draft_cache_field_reaches_the_mtp_head_on_every_backend(tmp_path, monkeypatch, vulkan):
    cmd = _launch(
        tmp_path, monkeypatch, vulkan = vulkan, cache_type_kv = "q4_0", spec_draft_cache_type = "q8_0"
    )
    assert _value(cmd, "--spec-draft-type-k") == "q8_0", cmd
    assert _value(cmd, "--spec-draft-type-v") == "q8_0", cmd


def test_an_f16_or_unset_main_cache_adds_no_draft_flags(tmp_path, monkeypatch):
    for kwargs in ({}, {"cache_type_kv": "f16"}):
        cmd = _launch(tmp_path, monkeypatch, **kwargs)
        assert "--spec-draft-type-k" not in cmd and "--spec-draft-type-v" not in cmd, cmd


def test_the_draft_cache_field_still_wins(tmp_path, monkeypatch):
    cmd = _launch(tmp_path, monkeypatch, cache_type_kv = "q4_0", spec_draft_cache_type = "q8_0")
    assert _value(cmd, "--spec-draft-type-k") == "q8_0", cmd
    assert _value(cmd, "--spec-draft-type-v") == "q8_0", cmd


def test_a_user_draft_flag_stops_the_mirror(tmp_path, monkeypatch):
    cmd = _launch(tmp_path, monkeypatch, cache_type_kv = "q4_0", extra_args = ["-ctkd", "f16"])
    assert "--spec-draft-type-k" not in cmd and "--spec-draft-type-v" not in cmd, cmd
    assert _value(cmd, "-ctkd") == "f16", cmd


def test_an_env_draft_type_stops_the_mirror(tmp_path, monkeypatch):
    backend, gguf = _mtp_backend(tmp_path)
    monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V", "f16")
    cmd = _launch_auto_spec(backend, gguf, cache_type_kv = "q4_0")["cmd"]
    assert "--spec-draft-type-k" not in cmd and "--spec-draft-type-v" not in cmd, cmd


@pytest.mark.parametrize(
    "env, extra_args, expected",
    [
        ({"LLAMA_ARG_CACHE_TYPE_K": "q4_0", "LLAMA_ARG_CACHE_TYPE_V": "q4_0"}, [], "q4_0"),
        ({}, ["-ctk", "q8_0", "-ctv", "q8_0"], "q8_0"),
        ({"LLAMA_ARG_CACHE_TYPE_K": "q4_0"}, [], None),
    ],
    ids = ["env_pair", "extras_pair", "env_k_only"],
)
def test_a_main_type_set_outside_the_field_is_mirrored_when_k_and_v_match(
    tmp_path, monkeypatch, env, extra_args, expected
):
    for name in ("LLAMA_ARG_CACHE_TYPE_K", "LLAMA_ARG_CACHE_TYPE_V"):
        monkeypatch.delenv(name, raising = False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    cmd = _launch(tmp_path, monkeypatch, extra_args = extra_args)
    assert _value(cmd, "--spec-draft-type-k") == expected, cmd
    assert _value(cmd, "--spec-draft-type-v") == expected, cmd


@pytest.mark.parametrize(
    "draft",
    [["-ctkd", "f16"], ["-ctkd", "f16", "-ctvd", "f16"], ["-ctkd", "q8_0", "-ctvd", "q8_0"]],
)
def test_a_typed_draft_type_beside_typed_main_types_wins(tmp_path, monkeypatch, draft):
    cmd = _launch(tmp_path, monkeypatch, extra_args = ["-ctk", "q8_0", "-ctv", "q8_0", *draft])
    k = _value(cmd, "-ctkd") or _value(cmd, "--spec-draft-type-k")
    v = _value(cmd, "-ctvd") or _value(cmd, "--spec-draft-type-v")
    assert [k or "f16", v or "f16"] == [draft[1], draft[-1]], cmd


@pytest.mark.parametrize("as_auto", ["0", "1"])
def test_typed_main_types_draft_alike_with_and_without_autos_launch(tmp_path, monkeypatch, as_auto):
    monkeypatch.setenv("UNSLOTH_OWN_VALUES_AS_AUTO", as_auto)
    for vulkan, expected in ((True, "q8_0"), (False, None)):
        cmd = _launch(
            tmp_path, monkeypatch, vulkan = vulkan, extra_args = ["-ctk", "q8_0", "-ctv", "q8_0"]
        )
        assert _value(cmd, "--spec-draft-type-k") == expected, cmd
        assert _value(cmd, "--spec-draft-type-v") == expected, cmd


def test_a_build_without_the_draft_flags_is_left_alone(tmp_path, monkeypatch):
    caps = {k: v for k, v in _DRAFT_CAPS.items() if not k.startswith("spec_draft_cache")}
    cmd = _launch(tmp_path, monkeypatch, caps = caps, cache_type_kv = "q4_0")
    assert "--spec-draft-type-k" not in cmd and "--spec-draft-type-v" not in cmd, cmd


def test_the_helper():
    emit = lc._draft_cache_type_to_emit
    assert emit(None, "q4_0", [], {}) == "q4_0"
    assert emit(None, "Q8_0", [], {}) == "q8_0"
    assert emit(None, "f16", [], {}) is None
    assert emit(None, None, [], {}) is None
    assert emit(None, "bogus", [], {}) is None
    assert emit("q8_0", "q4_0", [], {}) == "q8_0"
    # An explicit field is emitted before extras, which still win per side.
    assert emit("q8_0", "q4_0", ["-ctkd", "f16"], {}) == "q8_0"
    assert emit(None, "q4_0", ["--spec-draft-type-v", "f16"], {}) is None
    assert emit(None, "q4_0", [], {"LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K": "f16"}) is None
    assert (
        emit(None, None, [], {"LLAMA_ARG_CACHE_TYPE_K": "q4_0", "LLAMA_ARG_CACHE_TYPE_V": "q4_0"})
        == "q4_0"
    )
    assert emit(None, "q4_0", ["-ctv", "f16"], {}) is None
    assert emit(None, "q4_0", [], {}, mirror = False) is None
    assert emit("q8_0", "q4_0", [], {}, mirror = False) == "q8_0"


@pytest.mark.parametrize(
    "args, env, expected",
    [
        (["--spec-type", "draft-mtp"], {}, True),
        (["--spec-type", "mtp"], {}, True),
        (["--spec-type", "ngram-mod,draft-mtp"], {}, True),
        (["-md", "d.gguf"], {}, True),
        (["--spec-type", "ngram-mod"], {}, False),
        ([], {"LLAMA_ARG_SPEC_TYPE": "draft-mtp"}, True),
        (["--spec-type", "draft-simple"], {"LLAMA_ARG_SPEC_DRAFT_MODEL": "d.gguf"}, True),
        ([], {"LLAMA_ARG_MODEL_DRAFT": "d.gguf"}, True),
        (["--spec-draft-hf", "org/drafter-GGUF"], {}, True),
        ([], {}, False),
    ],
)
def test_a_draft_context_is_read_off_the_args(args, env, expected):
    assert lc._args_run_a_draft_context(args, env) is expected


def test_the_budget_prices_the_field_over_an_inherited_draft_type(tmp_path, monkeypatch):
    """argv beats env in llama.cpp, so the emitted field sizes K."""
    monkeypatch.delenv("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V", raising = False)
    monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K", "f32")
    backend, gguf = _mtp_backend(tmp_path)
    seen = []
    real = backend._estimate_mtp_overhead_bytes

    def record(*args, **kwargs):
        seen.append((kwargs.get("draft_cache_type_k"), kwargs.get("draft_cache_type_v")))
        return real(*args, **kwargs)

    backend._estimate_mtp_overhead_bytes = record
    cmd = _launch_auto_spec(backend, gguf, cache_type_kv = "q4_0", spec_draft_cache_type = "q8_0")[
        "cmd"
    ]
    assert _value(cmd, "--spec-draft-type-k") == "q8_0", cmd
    assert seen, "the budget never priced the draft cache"
    assert all(k == "q8_0" and v == "q8_0" for k, v in seen), seen


def test_the_budget_keeps_an_inherited_draft_type_when_nothing_is_emitted(tmp_path, monkeypatch):
    monkeypatch.delenv("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V", raising = False)
    monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K", "f32")
    backend, gguf = _mtp_backend(tmp_path)
    seen = []
    real = backend._estimate_mtp_overhead_bytes

    def record(*args, **kwargs):
        seen.append((kwargs.get("draft_cache_type_k"), kwargs.get("draft_cache_type_v")))
        return real(*args, **kwargs)

    backend._estimate_mtp_overhead_bytes = record
    cmd = _launch_auto_spec(backend, gguf, cache_type_kv = "q4_0")["cmd"]
    assert "--spec-draft-type-k" not in cmd, cmd
    assert seen and all(k == "f32" and v is None for k, v in seen), seen


def test_the_budget_does_not_mirror_an_asymmetric_env_main_pair(tmp_path, monkeypatch):
    for name in ("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("LLAMA_ARG_CACHE_TYPE_K", "q4_0")
    monkeypatch.setenv("LLAMA_ARG_CACHE_TYPE_V", "q8_0")
    backend, gguf = _mtp_backend(tmp_path)
    seen = []
    real = backend._estimate_mtp_overhead_bytes

    def record(*args, **kwargs):
        seen.append((kwargs.get("draft_cache_type_k"), kwargs.get("draft_cache_type_v")))
        return real(*args, **kwargs)

    backend._estimate_mtp_overhead_bytes = record
    cmd = _launch_auto_spec(backend, gguf)["cmd"]
    assert "--spec-draft-type-k" not in cmd, cmd
    assert seen and all(k is None and v is None for k, v in seen), seen
