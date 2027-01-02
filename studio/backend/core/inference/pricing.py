# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import datetime as _dt
from typing import Any, Optional

# USD per million tokens; cache multipliers apply to input_per_mtok.
ANTHROPIC_PRICING: dict[str, dict[str, float]] = {
    "claude-fable-5": {"input_per_mtok": 10.0, "output_per_mtok": 50.0},
    "claude-mythos-5": {"input_per_mtok": 10.0, "output_per_mtok": 50.0},
    "claude-opus-5": {"input_per_mtok": 5.0, "output_per_mtok": 25.0},
    # Standard rate; _LAUNCH_PRICING applies until 2026-09-01.
    "claude-sonnet-5": {"input_per_mtok": 3.0, "output_per_mtok": 15.0},
    "claude-opus-4-8": {"input_per_mtok": 5.0, "output_per_mtok": 25.0},
    "claude-opus-4-7": {"input_per_mtok": 5.0, "output_per_mtok": 25.0},
    "claude-opus-4-6": {"input_per_mtok": 5.0, "output_per_mtok": 25.0},
    # Backend defaults use the bare id, which would not prefix-match the dated key.
    "claude-opus-4-5": {"input_per_mtok": 5.0, "output_per_mtok": 25.0},
    "claude-opus-4-5-20251101": {"input_per_mtok": 5.0, "output_per_mtok": 25.0},
    "claude-opus-4-1": {"input_per_mtok": 15.0, "output_per_mtok": 75.0},
    "claude-opus-4-1-20250805": {"input_per_mtok": 15.0, "output_per_mtok": 75.0},
    "claude-opus-4-20250514": {"input_per_mtok": 15.0, "output_per_mtok": 75.0},
    "claude-sonnet-4-6": {"input_per_mtok": 3.0, "output_per_mtok": 15.0},
    "claude-sonnet-4-5": {"input_per_mtok": 3.0, "output_per_mtok": 15.0},
    "claude-sonnet-4-5-20250929": {"input_per_mtok": 3.0, "output_per_mtok": 15.0},
    "claude-sonnet-4-20250514": {"input_per_mtok": 3.0, "output_per_mtok": 15.0},
    "claude-haiku-4-5": {"input_per_mtok": 1.0, "output_per_mtok": 5.0},
    "claude-haiku-4-5-20251001": {"input_per_mtok": 1.0, "output_per_mtok": 5.0},
}

OPENAI_PRICING: dict[str, dict[str, float]] = {
    "gpt-5.6-sol": {
        "input_per_mtok": 5.0,
        "output_per_mtok": 30.0,
        "long_context_threshold": 272_000,
        "long_context_input_per_mtok": 10.0,
        "long_context_output_per_mtok": 45.0,
    },
    "gpt-5.6-terra": {
        "input_per_mtok": 2.0,
        "output_per_mtok": 12.0,
        "long_context_threshold": 272_000,
        "long_context_input_per_mtok": 4.0,
        "long_context_output_per_mtok": 18.0,
    },
    "gpt-5.6-luna": {
        "input_per_mtok": 0.20,
        "output_per_mtok": 1.20,
        "long_context_threshold": 272_000,
        "long_context_input_per_mtok": 0.40,
        "long_context_output_per_mtok": 1.80,
    },
    "gpt-5.5": {
        "input_per_mtok": 5.0,
        "output_per_mtok": 30.0,
        "long_context_threshold": 272_000,
        "long_context_input_per_mtok": 10.0,
        "long_context_output_per_mtok": 45.0,
    },
    "gpt-5.5-pro": {"input_per_mtok": 30.0, "output_per_mtok": 180.0},
    "gpt-5.4": {
        "input_per_mtok": 2.5,
        "output_per_mtok": 15.0,
        "long_context_threshold": 272_000,
        "long_context_input_per_mtok": 5.0,
        "long_context_output_per_mtok": 22.5,
    },
    "gpt-5.4-pro": {"input_per_mtok": 30.0, "output_per_mtok": 180.0},
    "gpt-5.4-mini": {"input_per_mtok": 0.75, "output_per_mtok": 4.5},
    "gpt-5.4-nano": {"input_per_mtok": 0.20, "output_per_mtok": 1.25},
    "gpt-5.3-codex": {"input_per_mtok": 1.75, "output_per_mtok": 14.0},
    # chat-latest aliases gpt-5.5.
    "gpt-5.3-chat-latest": {"input_per_mtok": 5.0, "output_per_mtok": 30.0},
    "chat-latest": {"input_per_mtok": 5.0, "output_per_mtok": 30.0},
}

ANTHROPIC_CACHE_5M_WRITE_MULT = 1.25
ANTHROPIC_CACHE_1H_WRITE_MULT = 2.0
ANTHROPIC_CACHE_READ_MULT = 0.1
ANTHROPIC_FAST_MODE_MULT = 2.0
ANTHROPIC_FAST_MODE_MULT_BY_MODEL = {
    "claude-opus-5": 2.0,
    "claude-opus-4-8": 2.0,
}

# OpenAI cache writes pay the input price.
OPENAI_CACHE_READ_MULT = 0.1

# The 50 free code-execution hours per day per org are not deducted.
ANTHROPIC_WEB_SEARCH_USD_PER_1K = 10.0
ANTHROPIC_CODE_EXEC_USD_PER_HOUR = 0.05

# The container memory tier is not known here, so report the 1g default.
OPENAI_WEB_SEARCH_USD_PER_1K = 10.0
OPENAI_CONTAINER_USD_PER_HOUR = 0.09


# Sources (verified 2026-12-30):
#   https://api-docs.deepseek.com/quick_start/pricing/
#   https://platform.minimax.io/docs/pricing/overview
# Values below are the PEAK (DeepSeek) / STANDARD (MiniMax) list rates; off-peak and
# service-tier multipliers are applied in calculate_cost. Historical pricing is preserved
# by storing the unit-price snapshot alongside each recorded cost (see provenance).
PRICING_VERSION = "2026-12-30"
PRICING_SOURCES = {
    "deepseek": "https://api-docs.deepseek.com/quick_start/pricing/",
    "minimax": "https://platform.minimax.io/docs/pricing/overview",
}

DEEPSEEK_PRICING: dict[str, dict[str, float]] = {
    "deepseek-flash": {
        "cache_hit_input_per_mtok": 0.006,
        "cache_miss_input_per_mtok": 0.30,
        "output_per_mtok": 1.20,
    },
    "deepseek-v4-pro": {
        "cache_hit_input_per_mtok": 0.044,
        "cache_miss_input_per_mtok": 1.32,
        "output_per_mtok": 3.96,
    },
}
DEEPSEEK_ALIASES: dict[str, str] = {
    "deepseek-v4-flash": "deepseek-flash",
    "deepseek-v4-flash-vision-exp": "deepseek-flash",
}
DEEPSEEK_PEAK_WINDOWS_UTC = ((1, 4), (6, 10))
CN_PUBLIC_HOLIDAYS_2026 = {
    "2026-01-01",
    "2026-01-02",
    "2026-01-03",
    "2026-02-15",
    "2026-02-16",
    "2026-02-17",
    "2026-02-18",
    "2026-02-19",
    "2026-02-20",
    "2026-02-21",
    "2026-02-22",
    "2026-02-23",
    "2026-04-04",
    "2026-04-05",
    "2026-04-06",
    "2026-05-01",
    "2026-05-02",
    "2026-05-03",
    "2026-05-04",
    "2026-05-05",
    "2026-06-19",
    "2026-06-20",
    "2026-06-21",
    "2026-09-25",
    "2026-09-26",
    "2026-09-27",
    "2026-10-01",
    "2026-10-02",
    "2026-10-03",
    "2026-10-04",
    "2026-10-05",
    "2026-10-06",
    "2026-10-07",
    "2026-10-08",
}
MINIMAX_PRICING: dict[str, dict[str, float]] = {
    "MiniMax-M4": {
        "input_per_mtok": 0.80,
        "output_per_mtok": 3.10,
        "cache_read_per_mtok": 0.05,
        "priority_mult": 1.5,
    },
    "MiniMax-M3.1-Flash": {
        "input_per_mtok": 0.15,
        "output_per_mtok": 0.60,
        "cache_read_per_mtok": 0.015,
        "priority_mult": 1.5,
    },
    "MiniMax-M3": {
        "input_per_mtok": 0.30,
        "output_per_mtok": 1.20,
        "cache_read_per_mtok": 0.06,
        "long_context_threshold": 512_000,
        "long_context_input_per_mtok": 0.60,
        "long_context_output_per_mtok": 2.40,
        "long_context_cache_read_per_mtok": 0.12,
        "priority_mult": 1.5,
    },
}
MINIMAX_ALIASES: dict[str, str] = {
    "minimax-m4": "MiniMax-M4",
    "minimax-m3.1-flash": "MiniMax-M3.1-Flash",
    "minimax-m3": "MiniMax-M3",
}


def _cn_holidays() -> set[str]:
    import os as _os

    raw = _os.environ.get("UNSLOTH_DEEPSEEK_CN_HOLIDAYS", "").strip()
    if raw:
        return {d.strip() for d in raw.split(",") if d.strip()}
    return set(CN_PUBLIC_HOLIDAYS_2026)


def is_deepseek_peak(at: Optional[_dt.datetime] = None) -> bool:
    """True when DeepSeek bills peak rates at the given instant (UTC, Mon-Fri, excl. CN holidays)."""
    moment = at or _dt.datetime.now(_dt.timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo = _dt.timezone.utc)
    utc = moment.astimezone(_dt.timezone.utc)
    if utc.weekday() >= 5:
        return False
    if utc.date().isoformat() in _cn_holidays():
        return False
    hour = utc.hour
    return any(start <= hour < end for start, end in DEEPSEEK_PEAK_WINDOWS_UTC)


def normalize_model(provider: str, model: str) -> Optional[str]:
    """Resolve provider-specific aliases/case to a canonical pricing key, else None."""
    name = (model or "").strip()
    if not name:
        return None
    if provider == "deepseek":
        key = name.lower()
        key = DEEPSEEK_ALIASES.get(key, key)
        return key if key in DEEPSEEK_PRICING else None
    if provider == "minimax":
        key = name.lower()
        canon = MINIMAX_ALIASES.get(key, key)
        return canon if canon in MINIMAX_PRICING else None
    return None


# Sonnet 5 launch rate ends 2026-08-31; delete the entry after the cutover.
_LAUNCH_PRICING: dict[str, tuple[_dt.date, dict[str, float]]] = {
    "claude-sonnet-5": (
        _dt.date(2026, 9, 1),
        {"input_per_mtok": 2.0, "output_per_mtok": 10.0},
    ),
}


def _launch_prices(
    provider: str,
    model: str,
    prices: dict[str, float],
    today: Optional[_dt.date] = None,
) -> dict[str, float]:
    if provider != "anthropic":
        return prices
    for key, (ends, launch) in _LAUNCH_PRICING.items():
        if model != key and not model.startswith(f"{key}-"):
            continue
        if (today or _dt.date.today()) < ends:
            return {**prices, **launch}
    return prices


def _lookup(provider: str, model: str) -> Optional[dict[str, float]]:
    if provider == "deepseek":
        key = normalize_model("deepseek", model)
        return DEEPSEEK_PRICING.get(key) if key else None
    if provider == "minimax":
        key = normalize_model("minimax", model)
        return MINIMAX_PRICING.get(key) if key else None
    table = (
        ANTHROPIC_PRICING
        if provider == "anthropic"
        else OPENAI_PRICING
        if provider == "openai"
        else None
    )
    if table is None:
        return None
    if model in table:
        return table[model]
    # "claude-opus-4-15" must not match "claude-opus-4-1".
    for key in sorted(table, key = len, reverse = True):
        if model.startswith(key) and (len(model) == len(key) or model[len(key)] == "-"):
            return table[key]
    return None


def calculate_cost(
    provider: str,
    model: str,
    usage: dict[str, Any],
    at: Optional[_dt.datetime] = None,
) -> dict[str, float]:
    """Unknown models report priced False and zero USD; token counts are still reported.

    ``at`` is the request timestamp used for time-dependent pricing (DeepSeek peak/off-peak).
    """
    prices = _lookup(provider, model)
    if prices:
        prices = _launch_prices(provider, model, prices)
    out: dict[str, float] = {
        "input_usd": 0.0,
        "output_usd": 0.0,
        "cache_write_usd": 0.0,
        "cache_read_usd": 0.0,
        "server_tools_usd": 0.0,
        "total_usd": 0.0,
        "billable_input_tokens": 0,
        "billable_output_tokens": 0,
        "model_priced": model if prices else "",
        "priced": bool(prices),
    }

    # Anthropic input_tokens exclude cache; OpenAI's include them.
    cache_creation = max(0, int(usage.get("cache_creation_input_tokens") or 0))
    cache_read_native_present = (
        "cache_read_input_tokens" in usage and usage.get("cache_read_input_tokens") is not None
    )
    cache_read = max(0, int(usage.get("cache_read_input_tokens") or 0))
    # An explicit native 0 is authoritative, so a stale proxy mirror can't inflate cache_read.
    if not cache_read_native_present:
        details = usage.get("prompt_tokens_details") or {}
        if isinstance(details, dict):
            cache_read = max(0, int(details.get("cached_tokens") or 0))
    has_input_tokens = "input_tokens" in usage and usage.get("input_tokens") is not None
    if has_input_tokens:
        input_tokens = max(0, int(usage.get("input_tokens") or 0))
    else:
        # Anthropic prompt_tokens here include the cache buckets.
        prompt_tokens = max(0, int(usage.get("prompt_tokens") or 0))
        if provider == "anthropic":
            input_tokens = max(0, prompt_tokens - cache_creation - cache_read)
        else:
            input_tokens = prompt_tokens
    # An explicit 0 counts; `or` would pick a stale completion_tokens.
    if "output_tokens" in usage and usage.get("output_tokens") is not None:
        output_tokens = max(0, int(usage.get("output_tokens") or 0))
    else:
        output_tokens = max(0, int(usage.get("completion_tokens") or 0))
    if provider == "openai":
        # Raw Responses use input_tokens_details; Unsloth chat-style uses prompt_tokens_details.
        for key in ("input_tokens_details", "prompt_tokens_details"):
            details = usage.get(key) or {}
            if isinstance(details, dict):
                cache_read = max(cache_read, int(details.get("cached_tokens") or 0))
        out["billable_input_tokens"] = input_tokens + cache_creation
    else:
        out["billable_input_tokens"] = input_tokens + cache_creation + cache_read
    out["billable_output_tokens"] = output_tokens

    if not prices:
        return out

    if provider == "deepseek":
        hit = usage.get("prompt_cache_hit_tokens")
        miss = usage.get("prompt_cache_miss_tokens")
        if hit is None and miss is None:
            hit = cache_read
            miss = max(0, input_tokens - cache_read)
        else:
            hit = max(0, int(hit or 0))
            miss = max(0, int(miss or 0))
            if hit == 0 and miss == 0:
                hit = cache_read
                miss = max(0, input_tokens - cache_read)
        peak = is_deepseek_peak(at)
        mult = 1.0 if peak else 0.5
        out["cache_read_usd"] = (hit / 1_000_000.0) * prices["cache_hit_input_per_mtok"] * mult
        out["input_usd"] = (miss / 1_000_000.0) * prices["cache_miss_input_per_mtok"] * mult
        out["output_usd"] = (output_tokens / 1_000_000.0) * prices["output_per_mtok"] * mult
        out["billable_input_tokens"] = hit + miss
        out["model_priced"] = (
            f"{normalize_model('deepseek', model)} ({'peak' if peak else 'off-peak'})"
        )
        out["pricing_basis"] = {
            "tier": "peak" if peak else "off-peak",
            "multiplier": mult,
            "cache_hit_tokens": hit,
            "cache_miss_tokens": miss,
        }
        out["total_usd"] = round(
            out["input_usd"]
            + out["output_usd"]
            + out["cache_write_usd"]
            + out["cache_read_usd"]
            + out["server_tools_usd"],
            6,
        )
        return out

    if provider == "minimax":
        hit = cache_read
        total_in = input_tokens
        lc_thresh = prices.get("long_context_threshold")
        long_ctx = (
            lc_thresh is not None
            and total_in > int(lc_thresh)
            and "long_context_input_per_mtok" in prices
        )
        if long_ctx:
            base_in = prices["long_context_input_per_mtok"]
            out_per = prices["long_context_output_per_mtok"]
            base_read = prices.get(
                "long_context_cache_read_per_mtok", prices["cache_read_per_mtok"]
            )
        else:
            base_in = prices["input_per_mtok"]
            out_per = prices["output_per_mtok"]
            base_read = prices["cache_read_per_mtok"]
        tier_name = str(usage.get("service_tier") or "standard").strip().lower()
        is_priority = tier_name in ("priority", "fast", "flex_priority")
        mult = prices.get("priority_mult", 1.5) if is_priority else 1.0
        miss = max(0, total_in - hit)
        out["cache_read_usd"] = (hit / 1_000_000.0) * base_read * mult
        out["input_usd"] = (miss / 1_000_000.0) * base_in * mult
        out["output_usd"] = (output_tokens / 1_000_000.0) * out_per * mult
        out["billable_input_tokens"] = total_in
        out["model_priced"] = (
            f"{normalize_model('minimax', model)} "
            f"({'priority' if is_priority else 'standard'}{', >512k' if long_ctx else ''})"
        )
        out["pricing_basis"] = {
            "tier": "priority" if is_priority else "standard",
            "multiplier": mult,
            "context_tier": "long" if long_ctx else "base",
            "cache_read_tokens": hit,
        }
        out["total_usd"] = round(
            out["input_usd"]
            + out["output_usd"]
            + out["cache_write_usd"]
            + out["cache_read_usd"]
            + out["server_tools_usd"],
            6,
        )
        return out

    # The whole turn is billed at the long-context rate above the threshold.
    lc_thresh = prices.get("long_context_threshold")
    in_long_context_tier = (
        lc_thresh is not None
        and out["billable_input_tokens"] > int(lc_thresh)
        and "long_context_input_per_mtok" in prices
        and "long_context_output_per_mtok" in prices
    )
    if in_long_context_tier:
        base = prices["long_context_input_per_mtok"]
        out_per = prices["long_context_output_per_mtok"]
        out["model_priced"] = f"{model} (long-context >{lc_thresh})"
    else:
        base = prices["input_per_mtok"]
        out_per = prices["output_per_mtok"]

    if provider == "anthropic" and usage.get("speed") == "fast":
        fast_mult = next(
            (m for k, m in ANTHROPIC_FAST_MODE_MULT_BY_MODEL.items() if model.startswith(k)),
            ANTHROPIC_FAST_MODE_MULT,
        )
        base *= fast_mult
        out_per *= fast_mult
        if out["model_priced"]:
            out["model_priced"] = f"{out['model_priced']} (fast)"

    out["input_usd"] = (input_tokens / 1_000_000.0) * base
    out["output_usd"] = (output_tokens / 1_000_000.0) * out_per

    if provider == "anthropic":
        # Some proxies fold cache_creation into an int total.
        cc_raw = usage.get("cache_creation")
        cc_breakdown = cc_raw if isinstance(cc_raw, dict) else {}
        cc_5m = max(0, int(cc_breakdown.get("ephemeral_5m_input_tokens") or 0))
        cc_1h = max(0, int(cc_breakdown.get("ephemeral_1h_input_tokens") or 0))
        if cc_5m + cc_1h == 0 and cache_creation > 0:
            cc_5m = cache_creation
        out["cache_write_usd"] = (cc_5m / 1_000_000.0) * base * ANTHROPIC_CACHE_5M_WRITE_MULT + (
            cc_1h / 1_000_000.0
        ) * base * ANTHROPIC_CACHE_1H_WRITE_MULT
        out["cache_read_usd"] = (cache_read / 1_000_000.0) * base * ANTHROPIC_CACHE_READ_MULT
        srv = usage.get("server_tool_use") or {}
        if isinstance(srv, dict):
            web_searches = int(srv.get("web_search_requests") or 0)
            code_exec_hours = float(srv.get("code_execution_hours") or 0.0)
            out["server_tools_usd"] = (
                web_searches / 1_000.0 * ANTHROPIC_WEB_SEARCH_USD_PER_1K
                + code_exec_hours * ANTHROPIC_CODE_EXEC_USD_PER_HOUR
            )
    else:
        if cache_read > 0:
            non_cached_input = max(0, input_tokens - cache_read)
            out["input_usd"] = (non_cached_input / 1_000_000.0) * base
            out["cache_read_usd"] = (cache_read / 1_000_000.0) * base * OPENAI_CACHE_READ_MULT
        srv = usage.get("openai_tool_use") or {}
        if isinstance(srv, dict):
            web_searches = int(srv.get("web_search_requests") or 0)
            container_hours = float(srv.get("container_hours") or 0.0)
            out["server_tools_usd"] = (
                web_searches / 1_000.0 * OPENAI_WEB_SEARCH_USD_PER_1K
                + container_hours * OPENAI_CONTAINER_USD_PER_HOUR
            )

    out["total_usd"] = round(
        out["input_usd"]
        + out["output_usd"]
        + out["cache_write_usd"]
        + out["cache_read_usd"]
        + out["server_tools_usd"],
        6,
    )
    return out


def pricing_snapshot() -> dict[str, Any]:
    return {
        "anthropic": {
            # Same launch rates calculate_cost bills, so the table matches the ledger.
            "models": {
                model: _launch_prices("anthropic", model, prices)
                for model, prices in ANTHROPIC_PRICING.items()
            },
            "cache_5m_write_mult": ANTHROPIC_CACHE_5M_WRITE_MULT,
            "cache_1h_write_mult": ANTHROPIC_CACHE_1H_WRITE_MULT,
            "cache_read_mult": ANTHROPIC_CACHE_READ_MULT,
            "fast_mode_mult": ANTHROPIC_FAST_MODE_MULT,
            "web_search_usd_per_1k": ANTHROPIC_WEB_SEARCH_USD_PER_1K,
            "code_execution_usd_per_hour": ANTHROPIC_CODE_EXEC_USD_PER_HOUR,
        },
        "openai": {
            "models": dict(OPENAI_PRICING),
            "cache_read_mult": OPENAI_CACHE_READ_MULT,
            "web_search_usd_per_1k": OPENAI_WEB_SEARCH_USD_PER_1K,
            "container_usd_per_hour": OPENAI_CONTAINER_USD_PER_HOUR,
        },
    }
