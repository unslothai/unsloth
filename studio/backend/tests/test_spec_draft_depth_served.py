# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""speculative_type_served / spec_draft_n_max_served: what llama-server runs with, so Benchmarks can show what Auto picked."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_llama_cpp_mtp_detection import LlamaCppBackend  # noqa: E402 (stubs are installed on import)

from core.inference.llama_cpp import _served_spec  # noqa: E402
from models.inference import InferenceStatusResponse  # noqa: E402


def test_mode_and_depth_come_from_the_built_flags():
    assert _served_spec(["--spec-type", "draft-mtp", "--spec-draft-n-max", "1"], None) == (
        "draft-mtp",
        1,
    )


def test_extras_depth_wins_over_the_built_one():
    flags = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
    assert _served_spec(flags, ["--draft-max=4"]) == ("draft-mtp", 4)
    assert _served_spec(flags, ["--spec-draft-n-max", "0"]) == ("draft-mtp", 0)


def test_auto_falling_back_to_ngram_reports_ngram():
    # drafter_no_vram and mla_mtp_disabled emit ngram-mod, not off.
    assert _served_spec(["--spec-type", "ngram-mod", "--spec-ngram-mod-n-match", "24"], None) == (
        "ngram-mod",
        None,
    )


def test_pass_through_spec_flags_report_their_own_mode_and_depth():
    extras = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
    assert _served_spec([], extras) == ("draft-mtp", 3)


def test_repeated_spec_types_add_up_as_llama_cpp_reads_them():
    extras = ["--spec-type", "draft-mtp", "--spec-type=ngram-mod", "--spec-draft-n-max", "3"]
    assert _served_spec([], extras) == ("draft-mtp,ngram-mod", 3)
    # "none" adds nothing beside a real type.
    assert _served_spec([], ["--spec-type", "none", "--spec-type", "ngram-mod"]) == (
        "ngram-mod",
        None,
    )


def test_no_drafter_no_depth_even_with_extras():
    assert _served_spec(["--spec-type", "none"], ["--spec-draft-n-max", "3"]) == ("none", None)


def test_property_reports_only_while_a_drafter_runs():
    backend = LlamaCppBackend()
    backend._spec_type_emitted, backend._spec_draft_depth_emitted = "draft-mtp", 2
    backend._speculative_type = "draft-mtp"
    assert (backend.speculative_type_served, backend.spec_draft_n_max_served) == ("draft-mtp", 2)
    # Pass-through flags own the spec block, so the backend never sets _speculative_type.
    backend._speculative_type = None
    assert backend.spec_draft_n_max_served == 2
    # The MTP crash retry relaunches with --spec-default; the emitted depth no longer applies.
    backend._speculative_type = "default"
    assert (backend.speculative_type_served, backend.spec_draft_n_max_served) == ("default", None)


def test_status_response_carries_the_field():
    assert {"speculative_type_served", "spec_draft_n_max_served"} <= set(
        InferenceStatusResponse.model_fields
    )
