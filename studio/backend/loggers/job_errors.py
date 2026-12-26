# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from contextlib import suppress
from typing import Optional

from loggers import get_logger
from utils.log_redaction import redact_log_text

logger = get_logger(__name__)


def _field(value: str) -> str:
    # Redact before truncating, or a cut credential leaks.
    return redact_log_text(str(value))[:8192]


def log_job_error(
    operation: str,
    message: str,
    job_id: Optional[str] = None,
    *,
    stack: Optional[str] = None,
) -> None:
    # Reporting must never raise; never retry a failed write with raw data.
    with suppress(Exception):
        details = {"stack": _field(stack)} if stack else {}
        logger.error(
            "job_failed",
            operation = operation,
            job_id = _field(job_id) if job_id is not None else None,
            error = _field(message or "No failure detail available"),
            **details,
        )


def log_job_warning(
    operation: str,
    message: str,
    job_id: Optional[str] = None,
) -> None:
    with suppress(Exception):
        logger.warning(
            "job_warning",
            operation = operation,
            job_id = _field(job_id) if job_id is not None else None,
            warning = _field(message or "No warning detail available"),
        )
