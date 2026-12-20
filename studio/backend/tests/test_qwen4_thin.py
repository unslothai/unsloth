# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402


@pytest.mark.parametrize(
    "share, link, threads, free, expected",
    [
        (0.034, 7.88, 24, 5749, True),  # 2060 Q4_K_XL
        (0.064, 7.88, 24, 5749, True),  # same box, IQ3_XXS
        (0.034, 7.88, 23, 5749, False),
        (0.034, 7.88, 48, 5749, False),  # ordinary weak-link policy
        (0.080, 7.88, 24, 5749, False),
        (0.034, 15.76, 24, 5749, False),
        (0.034, 7.88, 24, 7842, False),
        (0.034, 7.88, 24, 5100, False),
        (0.120, 7.88, 42, 7842, False),  # 3070 Q4_K_XL
        (None, 7.88, 24, 5749, False),
        (0.034, None, 24, 5749, False),
        (0.034, 7.88, None, 5749, False),
    ],
)
def test_thin_cache_cpu(share, link, threads, free, expected):
    assert lc._qwen4_thin_cache_cpu(share, link, threads, free) is expected
