// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { createParser, createStore, evaluateRoot, type ElementNode, type OpenUIError } from "@openuidev/lang-core";
import { openUiLibrary } from "../src/features/generative-ui/library.ts";
import { readOpenUiPayload } from "../src/features/generative-ui/payload.ts";
import { OPENUI_PROMPT_EXAMPLES } from "../src/features/generative-ui/prompt.ts";

const schema = openUiLibrary.toJSONSchema();
const parser = createParser(schema, openUiLibrary.root);
const functions = Object.fromEntries(
  Object.entries(schema.functions ?? {}).map(([name, spec]) => [
    name,
    { ...spec, fn: openUiLibrary.functions![name]!.fn },
  ]),
);

function fixture(name: string): string {
  return readFileSync(new URL(`./fixtures/openui-${name}.openui`, import.meta.url), "utf8");
}

function evaluate(ui: string, state: Record<string, unknown> = {}) {
  const result = parser.parse(ui);
  const errors: OpenUIError[] = [];
  const values = { ...result.stateDeclarations, ...state };
  const root = evaluateRoot(result, {
    ctx: { functions, getState: (name) => values[name], resolveRef: () => null },
    library: openUiLibrary,
    store: createStore(),
    errors,
  });
  assert.ok(root);
  const nodes: ElementNode[] = [];
  function collect(node: ElementNode) {
    nodes.push(node);
    for (const key of ["children", "series"]) {
      for (const child of (node.props[key] ?? []) as ElementNode[]) collect(child);
    }
  }
  collect(root);
  return {
    result,
    errors,
    metric: (label: string) => nodes.find((n) => n.props.subtext === label)?.props.value,
    series: (label: string) => nodes.find((n) => n.props.category === label)?.props.values,
    labels: nodes.find((n) => n.typeName === "LineChart")?.props.labels,
  };
}

function currency(value: number): string {
  return "$" + value.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function grow(principal: number, monthly: number, rate: number, months: number) {
  let balance = principal;
  for (let i = 0; i < months; i++) {
    balance += balance * rate / 1200 + monthly;
  }
  return balance;
}

test("saved failure has an undefined metric reference and zero balance data", () => {
  const { result, series, metric } = evaluate(fixture("compound-interest-failed"));
  assert.deepEqual(result.meta.unresolved, ["results"]);
  assert.ok(result.meta.orphaned.includes("metrics"));
  assert.equal(metric("Final balance"), undefined);
  assert.deepEqual(series("Balance"), [0, 0, 0, 0]);
  assert.deepEqual(series("Invested"), [40_000, 70_000, 100_000, 130_000]);
});

test("compound interest uses the actual evaluator and agrees with monthly recurrence", () => {
  const ui = fixture("compound-interest");
  const cases = [
    [10_000, 500, 7, 20],
    [10_000, 500, 0, 20],
    [0, 500, 7, 20],
    [10_000, 0, 7, 20],
    [10_000, 500, 7, 0],
    [10_000, 500, 8, 13],
    [200_000, 3000, 15, 40],
  ] as const;
  for (const [initial, monthly, rate, years] of cases) {
    const { result, errors, metric, series, labels } = evaluate(ui, {
      $initial: [initial], $monthly: [monthly], $rate: [rate], $years: [years],
    });
    assert.deepEqual(result.meta.errors, []);
    assert.deepEqual(errors, []);
    const months = years * 12;
    const balance = grow(initial, monthly, rate, months);
    const invested = initial + monthly * months;
    assert.equal(metric("Final balance"), currency(balance));
    assert.equal(metric("Total contributed"), currency(invested));
    assert.equal(metric("Interest earned"), currency(balance - invested));
    const milestones = months === 0 ? [0] : [0, months / 4, months / 2, months * 3 / 4, months];
    const actual = series("Balance") as number[];
    assert.equal(actual.length, milestones.length);
    milestones.forEach((month, i) =>
      assert.ok(Math.abs(actual[i]! - grow(initial, monthly, rate, month)) < 0.00001),
    );
    assert.deepEqual(series("Invested"), milestones.map((month) => initial + monthly * month));
    assert.deepEqual(labels, milestones.map((month) => month / 12));
  }
  assert.equal(evaluate(ui).metric("Final balance"), "$300,850.72");
});

test("mortgage payment matches amortization, including zero interest", () => {
  for (const rate of [0, 6, 12.25]) {
    const principal = 300_000;
    const periods = 360;
    let low = 0;
    let high = principal;
    for (let i = 0; i < 60; i++) {
      const trial = (low + high) / 2;
      let remaining = principal;
      for (let month = 0; month < periods; month++) remaining += remaining * rate / 1200 - trial;
      if (remaining > 0) low = trial;
      else high = trial;
    }
    const { metric, errors } = evaluate(fixture("mortgage"), { $rate: [rate] });
    assert.deepEqual(errors, []);
    assert.equal(metric("Monthly payment"), currency(high));
    assert.equal(metric("Total interest"), currency(rate === 0 ? 0 : high * periods - principal));
  }
});

test("percentages, conversions, budget and GPU estimates are evaluated OpenUI", () => {
  const ui = `root = Stack([discount, weather, trip])
$price = "80"
price = @Number($price)
discount = MetricIndicatorInline(price == null ? "Enter a price" : "$" + @Fixed(price * (1 - 15 / 100), 2), "Discount")
weather = MetricIndicatorInline(@Fixed((68 - 32) * 5 / 9, 1) + " C", "Weather")
trip = MetricIndicatorInline(@Fixed(10 * 1.609344, 3) + " km", "Distance")`;
  assert.equal(evaluate(ui).metric("Discount"), "$68.00");
  assert.equal(evaluate(ui).metric("Weather"), "20.0 C");
  assert.equal(evaluate(ui).metric("Distance"), "16.093 km");
  for (const value of ["", "abc", "1e999", "0x20"]) {
    assert.equal(evaluate(ui, { $price: value }).metric("Discount"), "Enter a price");
  }
  assert.equal(evaluate(OPENUI_PROMPT_EXAMPLES[1]!).metric("Remaining"), "$2400");
  assert.equal(evaluate(OPENUI_PROMPT_EXAMPLES[1]!, { $housing: [1500] }).metric("Remaining"), "$2100");
  assert.equal(evaluate(OPENUI_PROMPT_EXAMPLES[2]!).metric("With overhead"), "7.2 GB");
  assert.equal(evaluate(OPENUI_PROMPT_EXAMPLES[2]!, { $bits: [16] }).metric("Raw weights"), "24.0 GB");
});

test("division by zero, powers outside finite range and unknown helpers produce diagnostics", () => {
  const ui = `root = Stack([MetricIndicatorInline(@Fixed(1 == 1 ? 2 : @Divide(1, 0)), "Valid"), MetricIndicatorInline(@Fixed(@Divide(1, 0)), "Divide"), MetricIndicatorInline(@Fixed(@Pow(10, 999)), "Overflow"), MetricIndicatorInline(@MadeUp(2), "Unknown")])`;
  const { result, errors, metric } = evaluate(ui);
  assert.equal(metric("Valid"), "2.00");
  assert.equal(metric("Divide"), null);
  assert.equal(metric("Overflow"), null);
  assert.ok(result.meta.errors.some((error) => error.code === "unknown-function"));
  assert.ok(errors.some((error) => error.message.includes("Division by zero")));
  assert.ok(errors.some((error) => error.message.includes("outside the numeric range")));
});

test("prompt examples parse completely and value references resolve", () => {
  for (const ui of OPENUI_PROMPT_EXAMPLES) {
    const { result, errors } = evaluate(ui);
    assert.equal(result.meta.incomplete, false);
    assert.deepEqual(result.meta.unresolved, []);
    assert.deepEqual(result.meta.errors, []);
    assert.deepEqual(errors, []);
  }
});

test("streamed prefixes and final payloads are checked without blocking valid literals", () => {
  assert.equal(readOpenUiPayload({ ui: 'root = Stack([TextContent("Query( or @Each(' }).error, null);
  assert.equal(readOpenUiPayload({ ui: "root = Stack([query])\nquery = Query('lookup')" }).ui, "");
  assert.equal(readOpenUiPayload({ ui: "root = " + "[".repeat(33) }).ui, "");
  assert.equal(readOpenUiPayload({ ui: "root = " + "a+".repeat(4001) }).ui, "");
  assert.equal(readOpenUiPayload({ ui: 'root = Stack([])\nitems = [' + "1 ".repeat(4001) + "]" }).ui, "");
  assert.equal(readOpenUiPayload({ ui: " ", code: "root = Stack([])" }).ui, "root = Stack([])");
  assert.ok(readOpenUiPayload({ ui: " ".repeat(120_000) + "root = Stack([])" }).error);
  assert.equal(readOpenUiPayload({ ui: fixture("compound-interest") }).error, null);
  assert.match(readOpenUiPayload({ ui: fixture("compound-interest-failed") }).error!, /@Pow/);
  // An exponent error precedes the complexity and data-source checks. Never preview that prefix.
  assert.equal(readOpenUiPayload({ ui: "root = Stack([v])\nv = 2 ** 3\nitems = Query(" }).ui, "");
  assert.equal(readOpenUiPayload({ ui: "root = Stack([root])" }).ui, "");
  const tree = Array.from({ length: 12 }, (_, index) =>
    `sub${index} = Stack([sub${index + 1}, sub${index + 1}])`,
  );
  assert.equal(readOpenUiPayload({
    ui: ["root = Stack([sub0])", ...tree, 'sub12 = TextContent("End")'].join("\n"),
  }).ui, "");
});
