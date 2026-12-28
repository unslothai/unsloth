# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Flag readers follow llama.cpp's common/arg.cpp: "_" is "-" in long options; aliases are one option."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference import gpu_idle_clocks as gic  # noqa: E402
from core.inference import llama_cpp as lc  # noqa: E402
from core.inference import llama_server_args as lsa  # noqa: E402
from core.inference import llama_server_preempt as preempt  # noqa: E402


def test_values_come_in_argv_order_under_one_name():
    argv = ["llama-server", "--cache_ram", "0", "-cram", "512", "--cache-ram=7", "--ctx-size", "1"]
    flags = {"--cache-ram", "-cram"}
    assert list(lsa.iter_flag_values(argv, flags)) == [
        ("--cache-ram", "0"),
        ("-cram", "512"),
        ("--cache-ram", "7"),
    ]
    assert lsa.last_flag_text(argv, flags) == "7"


def test_an_underscore_in_a_short_alias_or_a_value_is_kept():
    assert list(lsa.iter_flag_values(["-c_ram", "1"], {"-c-ram"})) == []
    assert lsa.last_flag_text(["--mmproj", "/m/my_proj.gguf"], ("--mmproj",)) == "/m/my_proj.gguf"


def test_a_missing_value_is_empty_and_an_absent_flag_is_none():
    assert lsa.last_flag_text(["--fit"], ("--fit",)) == ""
    assert lsa.last_flag_text(["--mlock"], ("--fit",)) is None
    assert lsa.last_flag_text(None, ("--fit",)) is None


def test_draft_layer_auto_is_the_default_after_resolving_overrides():
    read = lc._extra_args_draft_gpu_layers
    inherited = {"LLAMA_ARG_N_GPU_LAYERS_DRAFT": "0"}
    assert read([], inherited) == "0"
    for value in ("auto", "-1"):
        assert read([], {"LLAMA_ARG_N_GPU_LAYERS_DRAFT": value}) is None
        assert read(["--spec-draft-ngl", value], inherited) is None
        assert read(["-ngld", "3", f"--gpu-layers-draft={value}"], inherited) is None
        assert read(["--n-gpu-layers-draft", value, "-ngld", "3"], inherited) == "3"
    assert read(["--spec-draft-ngl", "all"], {}) == "all"


def test_the_last_of_an_on_off_pair_wins():
    def read(*argv):
        return lsa.last_toggle(argv, ("--repack",), ("-nr", "--no-repack"))

    assert read() is None
    assert read("--repack", "--no_repack") is False
    assert read("-nr", "--repack") is True


def _spellings(argv):
    yield argv
    folded = ["--" + a[2:].replace("-", "_") if a.startswith("--") else a for a in argv]
    if folded != argv:
        yield folded


_READERS = [
    (lambda a: lsa.extra_args_image_max_tokens(a, {}), ["--image-max-tokens", "2048"], 2048),
    (lambda a: lsa.extra_args_image_min_tokens(a, {}), ["--image-min-tokens", "70"], 70),
    (lambda a: lsa.extra_args_disable_mmproj(a), ["--no-mmproj"], True),
    (lambda a: lsa.extra_args_mmproj_auto(a, {}), ["--no-mmproj-auto"], False),
    (lambda a: preempt.args_kv_unified(a, {}), ["--no-kv-unified"], False),
    (lambda a: preempt.args_kv_unified(a, {}), ["-kvu"], True),
    (gic.argv_splits_layers_on_gpus, ["--split-mode", "none"], False),
    (gic.argv_splits_layers_on_gpus, ["--gpu-layers", "0"], False),
    (lc._argv_moe_cache_auto, ["--moe-cache-mib", "auto"], True),
    (lc._argv_moe_cache_enabled, ["--moe-cache-mib", "4096"], True),
    (lambda a: lc._moe_cache_on(a, {}), ["--moe-cache-mib", "4096"], True),
    (lc._argv_moe_cpu_share, ["--moe-cache-cpu-share", "0.5"], 0.5),
    (lc._argv_locks_pages, ["--load-mode", "mmap+mlock"], True),
    (lambda a: lc._argv_repack_enabled(a, {}), ["--no-repack"], False),
    (lambda a: lc._spilled_decode_threads(None, a), ["--cpu-mask", "0xff"], None),
    (lambda a: lc._spilled_decode_threads(None, a), ["--cpu-range", "0-3"], None),
    (lambda a: lc._extra_args_n_parallel(a, {}), ["--parallel", "4"], 4),
    (lambda a: lc._kv_offload_from_args(a, {}), ["--no-kv-offload"], False),
    (lambda a: lc._kv_unified_from_args(a, True, {}), ["--no-kv-unified"], False),
    (lambda a: lc._extra_args_split_mode(a, {}), ["--split-mode", "ROW"], "row"),
    (lambda a: lc._user_fit_disabled(a, env = {}), ["--fit", "on", "-fit", "off"], True),
    (lambda a: lc._fit_target_values(a, {}), ["--fit-target", "512", "-fitt", "9"], ["512", "9"]),
    (lambda a: lc.requested_video_fps(a, {}), ["--video-fps", "2"], 2.0),
    (lambda a: lc._draft_n_ubatch(a, {}), ["--spec-draft-n-ubatch", "256"], 256),
    (lambda a: lc._extra_args_draft_gpu_layers(a, {}), ["--spec-draft-ngl", "3"], "3"),
    (lc._extra_args_spec_draft_n_max, ["--draft-max", "8", "--spec-draft-n-max", "4"], 4),
    (lambda a: lc._asked_for_auto_flash_attn(a, env = {}), ["--flash-attn", "auto"], True),
    (lambda a: lc._flash_attn_enabled_from_args(a, env = {}), ["--flash-attn", "off"], False),
    (lambda a: lc._flash_attn_enabled_from_args(a, False, {}), ["--flash-attn"], True),
    (
        lambda a: lc._extra_args_mtp_draft_source(a, {}),
        ["--model-draft", "/d.gguf", "--spec-draft-hf", "a/b"],
        ("a/b", True),
    ),
]


@pytest.mark.parametrize(
    "read, argv, expected", _READERS, ids = [" ".join(argv) for _, argv, _ in _READERS]
)
def test_every_spelling_reads_the_same(read, argv, expected):
    for spelled in _spellings(argv):
        assert read(spelled) == expected, spelled


@pytest.mark.parametrize("flag", ["--no-cache-prompt", "--no_cache_prompt"])
def test_prompt_cache_off_reads_either_spelling(flag):
    backend = lc.LlamaCppBackend()
    backend._extra_args = ["--cache-prompt", flag]
    assert backend._prompt_cache_off() is True
    backend._extra_args = [flag, "--cache-prompt"]
    assert backend._prompt_cache_off() is False


@pytest.mark.parametrize("flag", ["--no-mmproj-offload", "--no_mmproj_offload"])
def test_a_projector_kept_in_host_ram_is_not_a_gpu_companion(flag):
    companion = lc.LlamaCppBackend._cmd_has_gpu_companion
    assert companion(["llama-server", "--mmproj", "/p.gguf"], {}) is True
    assert companion(["llama-server", "--mmproj", "/p.gguf", flag], {}) is False


@pytest.mark.parametrize("flag", ["--flash-attn", "-fa", "--flash_attn"])
def test_flash_attention_off_rewrites_only_a_request_for_it(flag):
    off = lc.LlamaCppBackend._with_flash_attn_off
    assert off(["llama-server", flag, "on"]) == ["llama-server", flag, "off"]
    assert off(["llama-server", flag]) == ["llama-server"]
    assert off(["llama-server", flag, "off"]) is None
    assert off(["llama-server"]) is None
