# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MTP launches sample their drafts (--spec-draft-sampling probabilistic) when the build offers it:
at T > 0 the target verifies by rejection sampling (output distribution unchanged, more drafts
accepted); at T = 0 llama-server keeps the greedy match. A user choice is never overridden."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_llama_cpp_mtp_detection import (  # noqa: F401 (stubs are installed on import)
    LlamaCppBackend,
)
from core.inference import llama_cpp as llama_cpp_module  # noqa: E402
from core.inference.llama_cpp import _spec_draft_sampling_flags  # noqa: E402

_PROB = ["--spec-draft-sampling", "probabilistic"]
_CAPS = {"supports_spec_draft_sampling": True}

_HELP_WITH = (
    "usage: llama-server [options]\n"
    "\n"
    "-m,    --model FNAME                    model path\n"
    "--spec-draft-sampling {greedy,probabilistic}\n"
    "                                        how the draft is sampled: greedy takes its argmax, probabilistic\n"
    "                                        samples it and has the target verify by rejection sampling (default:\n"
    "                                        greedy)\n"
    "                                        (env: LLAMA_ARG_SPEC_DRAFT_SAMPLING)\n"
)
_HELP_GREEDY_ONLY = (
    "usage: llama-server [options]\n"
    "\n"
    "-m,    --model FNAME                    model path\n"
    "--spec-draft-sampling {greedy}          how the draft is sampled (default: greedy)\n"
)
_HELP_WITHOUT = (
    "usage: llama-server [options]\n\n-m,    --model FNAME                    model path\n"
)


def _probe(
    tmp_path,
    monkeypatch,
    help_text,
    returncode = 0,
):
    binary = tmp_path / "llama-server"
    binary.write_text("")
    completed = subprocess.CompletedProcess(
        args = [str(binary), "--help"], returncode = returncode, stdout = help_text, stderr = ""
    )
    monkeypatch.setattr(llama_cpp_module.subprocess, "run", lambda *a, **k: completed)
    return LlamaCppBackend.probe_server_capabilities(str(binary))


@pytest.mark.parametrize(
    "help_text, returncode, expected",
    [
        (_HELP_WITH, 0, True),
        (_HELP_GREEDY_ONLY, 0, False),
        (_HELP_WITHOUT, 0, False),
        (_HELP_WITH, 1, False),
    ],
    ids = ["offers-probabilistic", "greedy-only", "no-flag", "failed-probe"],
)
def test_the_probe_trusts_only_a_help_block_offering_probabilistic(
    tmp_path, monkeypatch, help_text, returncode, expected
):
    assert _probe(tmp_path, monkeypatch, help_text, returncode)["supports_spec_draft_sampling"] is (
        expected
    )


def test_a_missing_binary_reports_no_support():
    info = LlamaCppBackend.probe_server_capabilities(binary = "/nonexistent/llama-server")
    assert info["supports_spec_draft_sampling"] is False


def test_the_flag_is_emitted_when_the_build_supports_it():
    assert _spec_draft_sampling_flags(_CAPS, None, {}) == _PROB
    assert _spec_draft_sampling_flags({}, None, {}) == []
    assert _spec_draft_sampling_flags(None, None, {}) == []


@pytest.mark.parametrize(
    "extra_args, env",
    [
        (["--spec-draft-sampling", "greedy"], {}),
        (["--spec-draft-sampling=greedy"], {}),
        (None, {"LLAMA_ARG_SPEC_DRAFT_SAMPLING": "greedy"}),
        (None, {"UNSLOTH_SPEC_DRAFT_SAMPLING": "greedy"}),
        (["--mirostat", "2"], {}),
        (["--samplers", "top_k;adaptive_p;temperature"], {}),
        (["--sampler-seq", "kta"], {}),
        (["--mirostat"], {}),
    ],
    ids = [
        "user-flag",
        "user-flag-equals",
        "llama-env",
        "opt-out-env",
        "mirostat",
        "adaptive-p-samplers",
        "adaptive-p-sequence",
        "malformed-mirostat",
    ],
)
def test_a_user_choice_or_a_stateful_sampler_keeps_the_greedy_draft(extra_args, env):
    assert _spec_draft_sampling_flags(_CAPS, extra_args, env) == []


@pytest.mark.parametrize(
    "extra_args",
    [["--mirostat", "0"], ["--samplers", "top_k;top_p;temperature"], ["--temp", "1.0"]],
    ids = ["mirostat-off", "plain-samplers", "unrelated"],
)
def test_other_sampler_settings_keep_the_sampled_draft(extra_args):
    assert _spec_draft_sampling_flags(_CAPS, extra_args, {}) == _PROB


def _backend(monkeypatch, *, supports = True):
    caps = {
        "found": True,
        "mtp_token": "draft-mtp",
        "supports_mtp": True,
        "mtp_probe_inconclusive": False,
        "ngram_mod_flavor": "new",
        "supports_ngram_mod": True,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
        "supports_spec_draft_sampling": supports,
    }
    monkeypatch.setattr(
        LlamaCppBackend, "probe_server_capabilities", classmethod(lambda cls, binary = None: caps)
    )
    monkeypatch.delenv("UNSLOTH_SPEC_DRAFT_SAMPLING", raising = False)
    monkeypatch.delenv("LLAMA_ARG_SPEC_DRAFT_SAMPLING", raising = False)
    backend = LlamaCppBackend()
    backend._nextn_predict_layers = 1  # an embedded MTP head
    return backend


def _flags(
    backend,
    mode,
    model,
    extra_args = None,
):
    return backend._build_speculative_flags(
        speculative_type = mode,
        spec_draft_n_max = None,
        extra_args = extra_args,
        model_identifier = model,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )


def _value(flags, name):
    return flags[flags.index(name) + 1] if name in flags else None


def test_an_mtp_launch_samples_its_drafts(monkeypatch):
    flags = _flags(_backend(monkeypatch), "mtp", "unsloth/Qwen3.8-27B-GGUF")
    assert _value(flags, "--spec-type") == "draft-mtp"
    assert _value(flags, "--spec-draft-sampling") == "probabilistic"


def test_a_build_without_the_flag_launches_as_before(monkeypatch):
    flags = _flags(_backend(monkeypatch, supports = False), "mtp", "unsloth/Qwen3.8-27B-GGUF")
    assert _value(flags, "--spec-type") == "draft-mtp"
    assert "--spec-draft-sampling" not in flags


def test_gemma_mtp_keeps_the_greedy_draft(monkeypatch):
    flags = _flags(_backend(monkeypatch), "mtp", "unsloth/gemma-4-26B-A4B-it-GGUF")
    assert "--spec-draft-sampling" not in flags


@pytest.mark.parametrize("mode", ["ngram", "off"])
def test_launches_without_an_mtp_drafter_are_unchanged(monkeypatch, mode):
    assert "--spec-draft-sampling" not in _flags(
        _backend(monkeypatch), mode, "unsloth/Qwen3.8-27B-GGUF"
    )


def test_extras_that_pick_greedy_win(monkeypatch):
    flags = _flags(
        _backend(monkeypatch),
        "mtp",
        "unsloth/Qwen3.8-27B-GGUF",
        extra_args = ["--spec-draft-sampling", "greedy"],
    )
    # Studio adds nothing; the user's own flag is passed through with the extras.
    assert "probabilistic" not in flags
