# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from unittest.mock import Mock

import pytest

from loggers import job_errors


def test_job_fields_are_redacted_before_they_reach_the_sink(monkeypatch):
    sink = Mock()
    monkeypatch.setattr(job_errors, "logger", sink)
    reason = "disk full api_key=example_private_value"
    stack = "model.py at step 7\n" + reason
    job_errors.log_job_error("training", reason, "job-id", stack = stack)
    sink.error.assert_called_once_with(
        "job_failed",
        operation = "training",
        job_id = "job-id",
        error = "disk full api_key=<redacted>",
        stack = "model.py at step 7\ndisk full api_key=<redacted>",
    )
    job_errors.log_job_warning("training", "x" * 9000, "api_key=private_job_id")
    sink.warning.assert_called_once_with(
        "job_warning",
        operation = "training",
        job_id = "api_key=<redacted>",
        warning = "x" * 8192,
    )


@pytest.mark.parametrize("report", [job_errors.log_job_error, job_errors.log_job_warning])
def test_redaction_failure_drops_diagnostic_without_writing_raw_data(monkeypatch, report):
    sink = Mock()
    monkeypatch.setattr(job_errors, "logger", sink)
    monkeypatch.setattr(job_errors, "redact_log_text", Mock(side_effect = ValueError("invalid text")))
    report("training", "synthetic private value")
    assert not sink.mock_calls
