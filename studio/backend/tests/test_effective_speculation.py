# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import inspect
import sys

import pytest

from core.inference.llama_cpp import LlamaCppBackend, _launched_speculation

BASE = ["llama-server", "-m", "model.gguf"]


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], ("off", None)),
        (["--spec-type", "none"], ("off", None)),
        (["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"], ("mtp", 2)),
        (["--spec-type", "mtp", "--draft-max", "3"], ("mtp", 3)),
        (["--spec-type=draft-mtp,ngram-mod", "--spec-draft-n-max=2"], ("mtp+ngram", 2)),
        (["--spec-type", "draft-dspark", "--spec-draft-n-max", "5"], ("dspark", 5)),
        # Studio chains ngram-mod in front of DFlash itself, and offers no mode by that name.
        (["--spec-type", "ngram-mod,draft-dflash", "--spec-draft-n-max", "7"], ("dflash", 7)),
        (["--spec-type", "draft-eagle3"], ("eagle3", None)),
        # A fallback launches --spec-default, which is ngram-mod in llama.cpp.
        (["--spec-default"], ("ngram", None)),
        # The legacy ngram spelling shares --draft-max; it is not a drafter's depth.
        (["--spec-type", "ngram-mod", "--draft-max", "64"], ("ngram", None)),
        (["--spec-type", "ngram-simple"], ("ngram", None)),
        # The flag accumulates in llama.cpp, so a later one does not replace the first.
        (["--spec-type", "draft-mtp", "--spec-type", "ngram-mod"], ("mtp+ngram", None)),
        (["--spec-type", "draft-simple"], (None, None)),
        (["--spec-type", "draft-mtp,draft-dflash"], (None, None)),
    ],
)
def test_launched_speculation_reads_the_argv(flags, expected):
    assert _launched_speculation([*BASE, *flags], {}) == expected


def test_the_child_environment_counts_and_ours_does_not(monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_SPEC_TYPE", "draft-mtp")
    assert _launched_speculation(BASE, {}) == ("off", None)
    assert _launched_speculation(BASE, None) == ("off", None)
    assert _launched_speculation(BASE, {"LLAMA_ARG_SPEC_TYPE": "draft-mtp"}) == ("mtp", None)


def test_status_and_load_report_it_beside_the_request():
    from models.inference import InferenceStatusResponse, LoadResponse
    from routes.inference import _llama_runtime_fields
    from .llama_backend_double import FakeLlamaCppBackend

    names = {"effective_speculative_type", "effective_spec_draft_n_max"}
    assert names <= set(LoadResponse.model_fields)
    assert names <= set(InferenceStatusResponse.model_fields)

    backend = LlamaCppBackend()
    assert backend.effective_speculative_type is None
    assert backend.effective_spec_draft_n_max is None
    backend._launched_speculation = ("mtp", 2)
    assert backend.effective_speculative_type == "mtp"
    assert backend.effective_spec_draft_n_max == 2

    class _Loaded(FakeLlamaCppBackend):
        requested_spec_mode = "auto"
        effective_speculative_type = "mtp"
        effective_spec_draft_n_max = 2

    fields = _llama_runtime_fields(_Loaded())
    assert fields["speculative_type"] == "auto"
    assert fields["effective_speculative_type"] == "mtp"
    assert fields["effective_spec_draft_n_max"] == 2


def test_it_is_recorded_from_the_argv_that_answered_and_cleared_with_the_batch_sizes():
    load = "".join(inspect.getsource(LlamaCppBackend.load_model).split())
    # The spawn can still raise the draft count, so the command as launched is the one to read.
    assert (
        "self._launched_speculation=_launched_speculation(self._launched_argvor_last_spawn_cmd,env)"
        in load
    )
    module = inspect.getsource(sys.modules[LlamaCppBackend.__module__])
    assert module.count("self._launched_speculation = (None, None)") == module.count(
        "self._launched_batch_sizes = None"
    )
