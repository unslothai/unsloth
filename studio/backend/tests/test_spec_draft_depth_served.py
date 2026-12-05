# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""spec_draft_n_max_served: the draft depth llama-server runs with, so Benchmarks can show what Auto picked."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_llama_cpp_mtp_detection import LlamaCppBackend  # noqa: E402 (stubs are installed on import)

from core.inference.llama_cpp import _served_draft_depth  # noqa: E402
from models.inference import InferenceStatusResponse  # noqa: E402


def test_depth_comes_from_the_built_flags():
    assert _served_draft_depth(["--spec-type", "draft-mtp", "--spec-draft-n-max", "1"], None) == 1


def test_extras_depth_wins_over_the_built_one():
    flags = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
    assert _served_draft_depth(flags, ["--draft-max=4"]) == 4


def test_no_drafter_no_depth_even_with_extras():
    assert _served_draft_depth(["--spec-type", "none"], ["--spec-draft-n-max", "3"]) is None


def test_property_reports_only_while_a_drafter_runs():
    backend = LlamaCppBackend()
    backend._spec_draft_depth_emitted = 2
    backend._speculative_type = "draft-mtp"
    assert backend.spec_draft_n_max_served == 2
    # The MTP crash retry swaps in --spec-default; the depth it emitted no longer applies.
    backend._speculative_type = "default"
    assert backend.spec_draft_n_max_served is None


def test_status_response_carries_the_field():
    assert "spec_draft_n_max_served" in InferenceStatusResponse.model_fields
