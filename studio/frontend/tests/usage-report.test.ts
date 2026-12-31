// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { isCloudConnection } from "../src/features/token-limit/cloud-connection.ts";
import {
  type UsageProvider,
  type UsageReport,
  type UsageTokens,
  amountsByKind,
  busyPeriods,
  byAmount,
  cacheShare,
  cacheUnknownInput,
  chargedPart,
  chartLines,
  formatCost,
  formatPrice,
  needsPrices,
  oneOf,
  parsePrice,
  priceText,
  providerColors,
  share,
  shareLabel,
  trendPercent,
  validateUsageSearch,
} from "../src/features/usage/usage-report.ts";
import { readSrc } from "./helpers/kit.ts";

const cost = (total: number) => ({
  total,
  input: total,
  cacheRead: 0,
  cacheWrite: 0,
  output: 0,
  cacheSavings: 0,
  unsplit: 0,
  charged: 0,
});
const tokens: UsageTokens = {
  requests: 2,
  inputTokens: 100,
  cachedTokens: 60,
  cacheKnownInputTokens: 100,
  cacheWriteTokens: 10,
  outputTokens: 20,
  totalTokens: 120,
  pricedTokens: 0,
  cost: null,
};
const provider = (
  id: string,
  total: number,
  usd: number | null = null,
): UsageProvider => ({
  ...tokens,
  id,
  label: id,
  detail: null,
  kind: id === "local" ? "local" : "openai",
  totalTokens: total,
  cost: usd === null ? null : cost(usd),
  tokenSeries: [total, 0],
  costSeries: [usd ?? 0, 0],
});
const report = (
  providers: UsageProvider[],
  extra: Partial<UsageReport> = {},
): UsageReport =>
  ({
    provider: "",
    providers,
    series: [
      { ...tokens, start: 1 },
      { ...tokens, start: 2 },
    ],
    ...extra,
  }) as UsageReport;

test("a link can only name a known activity and one provider", () => {
  assert.deepEqual(
    validateUsageSearch({ source: "api", provider: "p1", x: 1 }),
    { source: "api", provider: "p1" },
  );
  assert.deepEqual(validateUsageSearch({ source: "all", provider: "" }), {});
  assert.equal(oneOf(["7d", "30d"], "1y", "30d"), "30d");
});

test("the kinds of token add up to the total, and empty ones are left out", () => {
  const parts = amountsByKind(tokens, "tokens");
  assert.deepEqual(
    parts.map(({ kind, value }) => [kind, value]),
    [
      ["input", 30],
      ["cacheRead", 60],
      ["cacheWrite", 10],
      ["output", 20],
    ],
  );
  assert.equal(
    parts.reduce((sum, { value }) => sum + value, 0),
    tokens.totalTokens,
  );
  assert.deepEqual(amountsByKind(tokens, "cost"), []);
});

test("cache share counts only input whose cache use is known", () => {
  assert.equal(cacheShare(tokens), 0.6);
  const mixed = {
    ...tokens,
    inputTokens: 100_000,
    cachedTokens: 8_000,
    cacheKnownInputTokens: 10_000,
  };
  assert.equal(cacheShare(mixed), 0.8);
  assert.equal(cacheUnknownInput(mixed), 90_000);
  assert.equal(cacheUnknownInput(tokens), 0);
  assert.equal(cacheUnknownInput({ ...tokens, inputTokens: 100.5 }), 0);
  assert.equal(
    cacheShare({ ...tokens, cachedTokens: null, cacheKnownInputTokens: 0 }),
    null,
  );
});

test("a provider keeps its colour when the page is narrowed or shows cost", () => {
  const all = [
    provider("a", 10, 9),
    provider("local", 30),
    provider("b", 20, 1),
  ];
  const color = providerColors(all);
  assert.equal(color("local"), "var(--chart-1)");
  const byCost = chartLines(report(all), "cost");
  assert.deepEqual(
    byCost.map((line) => [line.id, line.color]),
    [
      ["b", color("b")],
      ["a", color("a")],
    ],
  );
  const one = chartLines(report(all, { provider: "a" }), "tokens");
  assert.deepEqual(
    one.map((line) => [line.id, line.color]),
    [["a", color("a")]],
  );
});

test("providers past the fifth share one line", () => {
  const many = Array.from({ length: 7 }, (_, i) => provider(`p${i}`, 70 - i));
  const lines = chartLines(report(many), "tokens");
  assert.equal(lines.length, 6);
  assert.deepEqual([lines[5].label, lines[5].values], ["2 others", [129, 0]]);
  assert.equal(chartLines(report(many.slice(0, 6)), "tokens")[5].label, "p5");
});

test("models sort by what is shown", () => {
  const rows = [
    provider("big", 100, 1),
    provider("dear", 10, 5),
    provider("new", 50),
  ];
  const order = (metric: "tokens" | "cost") =>
    byAmount(rows, metric).map(({ id }) => id);
  assert.deepEqual(order("tokens"), ["big", "new", "dear"]);
  assert.deepEqual(order("cost"), ["dear", "big", "new"]);
});

test("the day list has busy days only, newest first", () => {
  const series = [
    { ...tokens, start: 1 },
    { ...tokens, start: 2, requests: 0 },
    { ...tokens, start: 3 },
  ];
  assert.deepEqual(
    busyPeriods(report([], { series })).map(({ start }) => start),
    [3, 1],
  );
});

test("small shares and costs do not read as nothing", () => {
  assert.deepEqual([0, 0.0004, 0.052, 0.5, 1].map(shareLabel), [
    "0.0%",
    "<0.1%",
    "5.2%",
    "50%",
    "100%",
  ]);
  assert.deepEqual(
    [0, 0.004, 1.5, 7195.86].map((value) => formatCost(value, "en")),
    ["$0.00", "<$0.01", "$1.50", "$7,195.86"],
  );
  assert.equal(share(tokens, { ...tokens, totalTokens: 0 }, "tokens"), 0);
});

test("there is no trend without an earlier period", () => {
  assert.deepEqual(
    [trendPercent(150, 100), trendPercent(0, 100), trendPercent(150, 0)],
    [50, -100, null],
  );
});

test("a server on this machine or its network is not a cloud connection", () => {
  const cloud = (baseUrl: string) => isCloudConnection({ baseUrl });
  assert.deepEqual(
    [
      "https://api.openai.com/v1",
      "",
      "http://localhost:11434/v1",
      "http://192.168.1.5:8000/v1",
      "http://box.local/v1",
      "http://[::1]:8000",
    ].map(cloud),
    [true, true, false, false, false, false],
  );
});

test("the sidebar button loads usage only once it is opened", () => {
  const src = readSrc("features/token-limit/sidebar-usage.tsx");
  assert.match(
    src,
    /lazy\(\(\) =>\s*import\("@\/features\/usage\/usage-summary"\)/,
  );
  assert.doesNotMatch(src, /useUsageReport/);
  assert.match(src, /<PopoverContent[\s\S]*<UsageSummary/);
});

test("a typed price is a dollar amount from zero up", () => {
  assert.deepEqual(
    ["3", "0", " 0.0125 ", "$3", "-1", "", "2000000"].map(parsePrice),
    [3, 0, 0.0125, null, null, null, null],
  );
});

test("a price keeps its small decimals when shown and when edited", () => {
  assert.equal(formatPrice(4, "en"), "$4.00");
  assert.equal(formatPrice(0.0125, "en"), "$0.0125");
  assert.equal(priceText(0.0125, "en"), "0.0125");
  assert.equal(priceText(1250, "en"), "1250");
  assert.equal(priceText(undefined, "en"), "");
});

test("prices are asked for only when a cloud model needs newer ones", () => {
  const day = 24 * 60 * 60 * 1000;
  const cloud = [provider("p1", 5)];
  const local = [provider("local", 5)];
  assert.equal(
    needsPrices(report(cloud, { pricesUpdatedAt: null }), 2 * day),
    true,
  );
  assert.equal(
    needsPrices(report(cloud, { pricesUpdatedAt: day }), 2.5 * day),
    true,
  );
  assert.equal(
    needsPrices(report(cloud, { pricesUpdatedAt: day }), 1.5 * day),
    false,
  );
  assert.equal(
    needsPrices(report(local, { pricesUpdatedAt: null }), 2 * day),
    false,
  );
});

test("a cost says whether the provider reported it", () => {
  const paid = (total: number, charged: number, pricedTokens = 120) =>
    chargedPart({
      ...tokens,
      pricedTokens,
      cost: { ...cost(total), charged },
    });
  assert.equal(chargedPart(tokens), "none");
  assert.equal(paid(2, 0), "none");
  assert.equal(paid(2, 0.5), "some");
  assert.equal(paid(2, 1.999_999), "all");
  assert.equal(paid(2, 2, 20), "some");
});

test("a charge with no known price is shown as one part", () => {
  const charged = { ...cost(0), total: 0.07, unsplit: 0.07, charged: 0.07 };
  assert.deepEqual(amountsByKind({ ...tokens, cost: charged }, "cost"), [
    { kind: "unsplit", value: 0.07 },
  ]);
});
