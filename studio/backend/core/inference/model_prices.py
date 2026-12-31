# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import math
import re
from typing import Any, NamedTuple, Optional

from core.inference import pricing
from core.inference.provider_model_capabilities import MODELS_DEV_MODEL_LIST_SOURCES

CUSTOM, CATALOG, BUILT_IN = "custom", "catalog", "builtin"

# Local servers are left out: Ollama Cloud's prices are not a local Ollama's.
_CATALOG_SOURCES = {
    **MODELS_DEV_MODEL_LIST_SOURCES,
    "openrouter": "openrouter",
    "perplexity": "perplexity",
    "vercel": "vercel",
    "azure": "azure",
    "bedrock": "amazon-bedrock",
    "github_copilot": "github-copilot",
    "liquid": "liquid",
}
_SAME_PRICES = {"claude_agent": "anthropic", "openai_codex": "openai", "qwencloud": "qwen"}
# The catalog has DeepSeek's off-peak price. https://api-docs.deepseek.com/quick_start/pricing
_PEAK_MULT = {"deepseek": 2.0}
PEAK_HOURS_UTC = (1, 2, 3, 6, 7, 8, 9)
DATE_SUFFIX = re.compile(r"-(\d{8}|\d{4}-\d{2}-\d{2})$")


def at_peak(at_ms: int) -> bool:
    weekday = (at_ms // 86_400_000 + 4) % 7
    return 1 <= weekday <= 5 and at_ms // 3_600_000 % 24 in PEAK_HOURS_UTC


class Rates(NamedTuple):
    """USD per million tokens."""

    input: float
    output: float
    cache_read: float
    cache_write: float
    hour_write: float


class ModelPrice(NamedTuple):
    source: str
    base: Rates
    tiers: tuple[tuple[int, Rates], ...] = ()
    fast: float = 1.0
    peak: float = 1.0

    def rates(self, largest_prompt: int) -> Rates:
        reached = [rates for over, rates in self.tiers if largest_prompt > over]
        return reached[-1] if reached else self.base

    def instead(self, own: dict[str, float]) -> "ModelPrice":
        """Your three numbers; long prompts, cache writes and fast mode keep their distance from them."""
        want = _rates(own)

        def moved(rates: Rates) -> Rates:
            usd, output, read = (
                new * listed / base if base else new
                for new, listed, base in zip(want[:3], rates, self.base)
            )
            write, hour = (
                rate * usd / rates.input if rates.input else usd
                for rate in (rates.cache_write, rates.hour_write)
            )
            return Rates(usd, output, read, write, hour)

        tiers = tuple((over, moved(rates)) for over, rates in self.tiers)
        return self._replace(source = CUSTOM, base = moved(self.base), tiers = tiers)


def _usd(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


def _known(cost: Any) -> dict[str, float]:
    cost = cost if isinstance(cost, dict) else {}
    fields = ("input", "output", "cache_read", "cache_write")
    found = {key: usd for key in fields if (usd := _usd(cost.get(key))) is not None}
    return found if "input" in found and "output" in found else {}


def catalog_prices(raw: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    found: dict[str, dict[str, dict[str, Any]]] = {}
    for kind, source in _CATALOG_SOURCES.items():
        provider = raw.get(source)
        models = provider.get("models") if isinstance(provider, dict) else None
        for model_id, model in (models if isinstance(models, dict) else {}).items():
            cost = model.get("cost") if isinstance(model, dict) else None
            price: dict[str, Any] = _known(cost)
            if not price:
                continue
            tiers = []
            listed = cost.get("tiers")
            for tier in listed if isinstance(listed, list) else []:
                above, rates = tier.get("tier") if isinstance(tier, dict) else None, _known(tier)
                size = above.get("size") if isinstance(above, dict) else None
                if rates and above.get("type") == "context" and type(size) is int and size > 0:
                    tiers.append({"over": size, **rates})
            if tiers:
                price["tiers"] = sorted(tiers, key = lambda tier: tier["over"])
            found.setdefault(kind, {})[model_id.strip().lower()] = price
    return found


def _rates(price: dict[str, Any]) -> Rates:
    usd = price["input"]
    return Rates(
        usd,
        price["output"],
        price.get("cache_read", usd),
        price.get("cache_write", usd),
        # Only Claude keeps a cache for an hour.
        usd * pricing.ANTHROPIC_CACHE_1H_WRITE_MULT,
    )


def _built_in(vendor: str, listed: dict[str, float]) -> ModelPrice:
    read, write = pricing.OPENAI_CACHE_READ_MULT, 1.0
    if vendor == "anthropic":
        read, write = pricing.ANTHROPIC_CACHE_READ_MULT, pricing.ANTHROPIC_CACHE_5M_WRITE_MULT

    def rates(prefix: str = "") -> Rates:
        usd = listed[f"{prefix}input_per_mtok"]
        return _rates(
            {
                "input": usd,
                "output": listed[f"{prefix}output_per_mtok"],
                "cache_read": usd * read,
                "cache_write": usd * write,
            }
        )

    over = listed.get("long_context_threshold")
    return ModelPrice(BUILT_IN, rates(), ((int(over), rates("long_context_")),) if over else ())


class PriceBook:
    def __init__(
        self,
        catalog: Optional[dict[str, dict[str, dict[str, Any]]]] = None,
        custom: Optional[dict[str, Any]] = None,
    ) -> None:
        self._catalog = catalog or {}
        self._custom = custom if isinstance(custom, dict) else {}
        self._found: dict[tuple[str, Optional[str], str], Optional[ModelPrice]] = {}
        listed = (
            price["long_context_threshold"]
            for price in pricing.OPENAI_PRICING.values()
            if "long_context_threshold" in price
        )
        tiers = (
            tier["over"]
            for models in self._catalog.values()
            for price in models.values()
            for tier in price.get("tiers", ())
        )
        self.thresholds = sorted({*map(int, listed), *tiers})

    def find(self, provider_id: str, kind: Optional[str], model: str) -> Optional[ModelPrice]:
        key = (provider_id, kind, model)
        if key not in self._found:
            self._found[key] = self._find(*key)
        return self._found[key]

    def _find(self, provider_id: str, kind: Optional[str], model: str) -> Optional[ModelPrice]:
        listed = self._listed(kind, model)
        if own := _known(self._custom.get(f"{provider_id}::{model}")):
            flat = ModelPrice(CUSTOM, _rates(own)._replace(hour_write = own["input"]))
            return listed.instead(own) if listed else flat
        return listed

    def _listed(self, kind: Optional[str], model: str) -> Optional[ModelPrice]:
        vendor = _SAME_PRICES.get(kind or "", kind or "")
        # A prefix match would bill a new model at an older one's price.
        names = dict.fromkeys((model.lower(), DATE_SUFFIX.sub("", model.lower())))
        fast = 1.0
        built_in: dict[str, dict[str, float]] = {}
        if vendor == "anthropic":
            by_model = pricing.ANTHROPIC_FAST_MODE_MULT_BY_MODEL
            fast = by_model.get(model, pricing.ANTHROPIC_FAST_MODE_MULT)
            built_in = pricing.ANTHROPIC_PRICING
        elif vendor == "openai":
            built_in = pricing.OPENAI_PRICING
        catalog = self._catalog.get(vendor) or {}
        for name in names:
            if price := catalog.get(name):
                tiers = tuple((tier["over"], _rates(tier)) for tier in price.get("tiers", ()))
                return ModelPrice(CATALOG, _rates(price), tiers, fast, _PEAK_MULT.get(vendor, 1.0))
        for name in names:
            if name in built_in:
                return _built_in(vendor, built_in[name])._replace(fast = fast)
        return None
