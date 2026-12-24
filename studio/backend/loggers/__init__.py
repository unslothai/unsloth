# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from .handlers import get_logger, install_uvicorn_duplicate_exception_filter
from .stream_encoding import make_std_streams_encoding_safe

# Before any record: a cp1252 console must escape what it cannot encode, not raise from inside a log call.
make_std_streams_encoding_safe()

__all__ = ["get_logger", "install_uvicorn_duplicate_exception_filter"]
