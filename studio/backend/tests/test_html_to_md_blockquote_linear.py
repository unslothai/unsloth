# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A quote's trailing blanks are removed in linear time: one long run of spaces inside a quoted
code block used to be scanned again from each of its characters, with the whole server waiting."""

from __future__ import annotations

import sys
import time
from pathlib import Path

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference._html_to_md import html_to_markdown


def test_a_long_run_of_spaces_in_a_quote_takes_linear_time():
    run = " " * 200_000
    started = time.perf_counter()
    text = html_to_markdown(f"<blockquote><pre>a{run}b\nc{run}\nd</pre></blockquote>")
    assert time.perf_counter() - started < 10
    assert f"> a{run}b\n> c\n> d" in text
