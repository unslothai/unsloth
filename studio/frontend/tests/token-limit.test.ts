// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  type TokenLimit,
  type TokenLimitMeter,
  amountOf,
  formatReset,
  formatUsed,
  isRefusing,
  meterToShow,
  reachedAtThisPace,
  scopeOfConnection,
  tokensOf,
  usedPercent,
} from "../src/features/token-limit/limit.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { normalizeChatGenerationChunkPayload } = await import(
  "../src/features/chat/api/chat-generation-api.ts"
);

const meter = (
  used: number,
  limit: number | null,
  scope: TokenLimitMeter["scope"] = "all",
): TokenLimitMeter => ({
  scope,
  used,
  limit,
  reached: limit !== null && used >= limit,
});

const limitWith = (
  meters: TokenLimitMeter[],
  rest: Partial<TokenLimit> = {},
): TokenLimit => ({
  enabled: true,
  period: "daily",
  time_zone: "UTC",
  counting: "all",
  separate: false,
  tokens: 1000,
  local_tokens: null,
  cloud_tokens: null,
  meters,
  starts_at: Date.UTC(2026, 0, 5),
  resets_at: Date.UTC(2026, 0, 6),
  extra_reply: "available",
  has_password: false,
  ...rest,
});

test("the chat mentions a limit from 80%, and only while it is on", () => {
  const shown = (limit: TokenLimit | null) => meterToShow(limit, ["local"]);
  assert.equal(shown(null), null);
  assert.equal(shown(limitWith([meter(799, 1000)])), null);
  assert.equal(shown(limitWith([meter(800, 1000)]))?.used, 800);
  assert.equal(shown(limitWith([meter(1000, 1000)], { enabled: false })), null);
});

test("of separate limits, only those of the picked models are mentioned", () => {
  const limit = limitWith([meter(85, 100, "local"), meter(100, 100, "cloud")]);
  assert.equal(meterToShow(limit, ["local"])?.scope, "local");
  assert.equal(meterToShow(limit, ["local", "cloud"])?.scope, "cloud");
  assert.equal(isRefusing(limit, ["local"]), false);
  assert.equal(isRefusing(limit, ["cloud"]), true);

  const open = limitWith([meter(9e9, null, "local"), meter(1, 100, "cloud")]);
  assert.equal(meterToShow(open, ["local", "cloud"]), null);
});

test("the pace is told only when the limit would be reached before the reset", () => {
  const at = (used: number, hour: number, limit: number | null = 1000) =>
    reachedAtThisPace(
      limitWith([meter(used, limit)]),
      Date.UTC(2026, 0, 5, hour),
    );
  assert.equal(at(500, 6), Date.UTC(2026, 0, 5, 12));
  assert.equal(at(500, 12), null);
  assert.equal(at(500, 1), null);
  assert.equal(at(1000, 6), null);
  assert.equal(at(0, 6), null);
  assert.equal(at(500, 6, null), null);
});

test("nothing is refused while an extra reply is allowed", () => {
  const full = [meter(100, 100)];
  assert.equal(isRefusing(limitWith(full), ["local"]), true);
  assert.equal(
    isRefusing(limitWith(full, { extra_reply: "ready" }), ["local"]),
    false,
  );
  assert.equal(isRefusing(null, ["local"]), false);
});

test("a server on this computer counts as local", () => {
  for (const url of ["http://localhost:11434/v1", "http://127.0.0.1:1234"]) {
    assert.equal(scopeOfConnection(url), "local");
  }
  for (const url of ["https://api.example.com/v1", undefined, "not a url"]) {
    assert.equal(scopeOfConnection(url), "cloud");
  }
});

test("only a reached limit reads as full", () => {
  assert.equal(usedPercent(meter(999_999, 1_000_000)), 99);
  assert.equal(usedPercent(meter(1_000_000, 1_000_000)), 100);
  assert.equal(usedPercent(meter(3_000_000, 1_000_000)), 100);
  assert.equal(usedPercent(meter(5, null)), 0);
  assert.equal(formatUsed(meter(999_999, 1_000_000), "en"), "999,999");
  assert.equal(formatUsed(meter(1_000_000, 1_000_000), "en"), "1M");
  assert.equal(formatUsed(meter(12_340, 1_000_000), "en"), "12.3K");
});

test("the reset time is told in the limit's own zone", () => {
  const now = Date.UTC(2026, 0, 5, 12);
  const midnight = limitWith([], {
    time_zone: "Asia/Tokyo",
    resets_at: Date.UTC(2026, 0, 5, 15),
  });
  const soon = formatReset(midnight, "en", now);
  assert.match(soon, /Tue.*12:00\sAM/);
  assert.doesNotMatch(soon, /Jan/);
  // Another clock than the viewer's, so it is named.
  assert.match(soon, /GMT\+9|JST/);

  const own = { time_zone: Intl.DateTimeFormat().resolvedOptions().timeZone };
  assert.doesNotMatch(
    formatReset(limitWith([], own), "en", now),
    /GMT|UTC|[A-Z]{3}$/,
  );
  // A weekday alone would be ambiguous a week ahead.
  assert.match(
    formatReset(limitWith([], { resets_at: Date.UTC(2026, 1, 1) }), "en", now),
    /Feb 1|Jan 31/,
  );
});

test("an amount survives being typed, saved and opened again", () => {
  assert.deepEqual(amountOf(500_000, "en"), { text: "500", unit: "thousand" });
  assert.deepEqual(amountOf(2_500_000, "en"), { text: "2.5", unit: "million" });
  assert.deepEqual(amountOf(null, "en"), { text: "", unit: "million" });
  for (const tokens of [1, 1234, 500_000, 2_500_000, 1_234_567]) {
    assert.equal(tokensOf(amountOf(tokens, "en")), tokens);
  }
});

test("an amount uses the decimal mark of the language, and reads back as typed there", (t) => {
  const previous = globalThis.document;
  t.after(() => {
    globalThis.document = previous;
  });
  for (const [locale, text] of [
    ["de", "29,311"],
    ["en", "29.311"],
    ["fa", "29.311"],
  ] as const) {
    globalThis.document = { documentElement: { lang: locale } } as Document;
    const amount = amountOf(29_311, locale);
    assert.equal(amount.text, text);
    assert.equal(tokensOf(amount), 29_311);
  }
});

test("an empty amount is no limit, and anything else has to be above zero", () => {
  assert.equal(tokensOf({ text: "  ", unit: "million" }), null);
  for (const text of ["0", "-5", "abc", "0.0000001"]) {
    assert.ok(Number.isNaN(tokensOf({ text, unit: "million" })), text);
  }
});

test("the chat reads a stop at the limit as a flag, without the text meant for API clients", () => {
  assert.deepEqual(
    normalizeChatGenerationChunkPayload({
      choices: [{ delta: { content: "Token limit reached." } }],
      token_limit: true,
    }),
    { token_limit: true },
  );
});
