# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""DeepSeek / MiniMax pricing and cumulative-cache accounting.

All cases are synthetic fixtures: no provider API was called.
"""

import datetime as dt
import math

from core.inference.pricing import (
    DEEPSEEK_PRICING,
    MINIMAX_PRICING,
    calculate_cost,
    is_deepseek_peak,
    normalize_model,
)
from storage.usage_report import _Tokens

# Wednesday 02:00 UTC -> DeepSeek peak window (01:00-04:00 UTC, Mon-Fri).
PEAK_AT = dt.datetime(2026, 12, 30, 2, 0, tzinfo = dt.timezone.utc)
# Wednesday 12:00 UTC -> off-peak (half price).
OFFPEAK_AT = dt.datetime(2026, 12, 30, 12, 0, tzinfo = dt.timezone.utc)
PEAK_MS = int(PEAK_AT.timestamp() * 1000)
OFFPEAK_MS = int(OFFPEAK_AT.timestamp() * 1000)


def _isclose(
    a,
    b,
    tol = 1e-6,
):
    return math.isclose(a, b, rel_tol = tol, abs_tol = tol)


def test_deepseek_alias_and_case_normalization():
    assert normalize_model("deepseek", "DeepSeek-Flash") == "deepseek-flash"
    assert normalize_model("deepseek", "deepseek-v4-flash") == "deepseek-flash"
    assert normalize_model("minimax", "minimax-m4") == "MiniMax-M4"
    assert normalize_model("deepseek", "unknown-model") is None


def test_deepseek_peak_windows_weekday_and_weekend():
    assert is_deepseek_peak(PEAK_AT) is True
    assert is_deepseek_peak(OFFPEAK_AT) is False
    # Saturday 02:00 UTC is always off-peak.
    assert is_deepseek_peak(dt.datetime(2027, 1, 2, 2, 0, tzinfo = dt.timezone.utc)) is False


def test_deepseek_prices_explicit_hit_miss_split():
    usage = {
        "prompt_cache_hit_tokens": 900_000,
        "prompt_cache_miss_tokens": 100_000,
        "completion_tokens": 1_000_000,
    }
    peak = calculate_cost("deepseek", "deepseek-flash", usage, at = PEAK_AT)
    prices = DEEPSEEK_PRICING["deepseek-flash"]
    assert peak["priced"] is True
    assert _isclose(peak["cache_read_usd"], 0.9 * prices["cache_hit_input_per_mtok"])
    assert _isclose(peak["input_usd"], 0.1 * prices["cache_miss_input_per_mtok"])
    assert _isclose(peak["output_usd"], prices["output_per_mtok"])
    assert "peak" in peak["model_priced"]
    off = calculate_cost("deepseek", "deepseek-flash", usage, at = OFFPEAK_AT)
    assert _isclose(off["total_usd"], peak["total_usd"] * 0.5)
    assert "off-peak" in off["model_priced"]


def test_deepseek_falls_back_to_cached_tokens_when_split_missing():
    out = calculate_cost(
        "deepseek",
        "deepseek-flash",
        {
            "prompt_tokens": 1_000_000,
            "completion_tokens": 0,
            "prompt_tokens_details": {"cached_tokens": 900_000},
        },
        at = PEAK_AT,
    )
    prices = DEEPSEEK_PRICING["deepseek-flash"]
    assert _isclose(out["cache_read_usd"], 0.9 * prices["cache_hit_input_per_mtok"])
    assert _isclose(out["input_usd"], 0.1 * prices["cache_miss_input_per_mtok"])


def test_minimax_standard_priority_and_long_context_tier():
    usage = {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}
    prices = MINIMAX_PRICING["MiniMax-M4"]
    std = calculate_cost("minimax", "MiniMax-M4", usage)
    assert std["priced"] is True
    assert _isclose(std["input_usd"], prices["input_per_mtok"])
    assert _isclose(std["output_usd"], prices["output_per_mtok"])
    pri = calculate_cost("minimax", "MiniMax-M4", {**usage, "service_tier": "priority"})
    assert _isclose(pri["total_usd"], std["total_usd"] * prices["priority_mult"])
    assert "priority" in pri["model_priced"]
    long_ctx = calculate_cost(
        "minimax", "MiniMax-M3", {"prompt_tokens": 600_000, "completion_tokens": 0}
    )
    m3 = MINIMAX_PRICING["MiniMax-M3"]
    assert _isclose(long_ctx["input_usd"], 0.6 * m3["long_context_input_per_mtok"])
    assert ">512k" in long_ctx["model_priced"]


def test_partial_cache_bucket_prices_only_the_known_input():
    """Mixed bucket: one request recorded its cache, one did not.

    Aggregation gives input = 2M, cached = 900k (NULLs ignored) and
    cache_known = 1M (the prompt of the request that recorded a cache).
    The unknown 1M must NOT be priced as cache-miss: only the known 1M input
    is priced, output is always priced, and pricedTokens < total marks the
    aggregate incomplete.
    """
    tokens = _Tokens(2, 2_000_000, 1_000_000, 3_000_000, 900_000, 1_000_000, 0)
    tokens.price("deepseek", "deepseek-flash", False, at_ms = PEAK_MS)
    prices = DEEPSEEK_PRICING["deepseek-flash"]
    assert _isclose(tokens.input_usd, 0.1 * prices["cache_miss_input_per_mtok"])
    assert _isclose(tokens.cache_read_usd, 0.9 * prices["cache_hit_input_per_mtok"])
    assert _isclose(tokens.output_usd, prices["output_per_mtok"])
    assert tokens.priced == 2_000_000  # known input 1M + output 1M, < total 3M
    assert tokens.priced < tokens.total


def test_fully_known_bucket_prices_all_input():
    tokens = _Tokens(1, 1_000_000, 1_000_000, 2_000_000, 900_000, 1_000_000, 0)
    tokens.price("deepseek", "deepseek-flash", False, at_ms = PEAK_MS)
    assert tokens.priced == tokens.total


def test_cumulative_chat_prompt_without_cache_split_is_output_only():
    """Chat replies store the summed prompt with only the last request's cache."""
    tokens = _Tokens(1, 1_000_000, 1_000_000, 2_000_000, 157_952, 0, 0)
    tokens.price("deepseek", "deepseek-flash", False, at_ms = PEAK_MS)
    prices = DEEPSEEK_PRICING["deepseek-flash"]
    assert tokens.input_usd == 0.0
    assert tokens.cache_read_usd == 0.0
    assert _isclose(tokens.output_usd, prices["output_per_mtok"])
    assert tokens.priced == 1_000_000


def test_null_cache_gateway_bucket_is_output_only():
    tokens = _Tokens(693, 73_131_425, 74_147, 0, 0, 0, 0)
    tokens.price("minimax", "MiniMax-M4", False)
    assert tokens.input_usd == 0.0
    assert _isclose(tokens.output_usd, 74_147 / 1_000_000.0 * 3.10)
