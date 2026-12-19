// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { Renderer } from "@openuidev/react-lang";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { openUiLibrary } from "../src/features/generative-ui/library.ts";
import { OPENUI_PROMPT_EXAMPLES } from "../src/features/generative-ui/prompt.ts";

function render(ui: string): string {
  return renderToStaticMarkup(
    createElement(Renderer, {
      response: ui,
      library: openUiLibrary,
      isStreaming: false,
    } as never),
  );
}

function budget(income: number, housing: number) {
  const food = 400;
  const transport = 200;
  const utilities = 150;
  const entertainment = 150;
  const debt = 0;
  const expenses = housing + food + transport + utilities + entertainment + debt;
  const remaining = income - expenses;
  const rate = (remaining / Math.max(income, expenses, 1)) * 100;
  return { expenses, remaining, rate };
}

function weightMemoryGb(params: number, bits: number, overheadPercent = 0) {
  const weights = (params * bits) / 8;
  return { weights, total: weights * (1 + overheadPercent / 100) };
}

test("every prompt example renders a real interface", () => {
  for (const example of OPENUI_PROMPT_EXAMPLES) {
    const html = render(example);
    assert.ok(html.length > 0, "example rendered nothing");
    assert.ok(
      !html.includes("could not be displayed"),
      "example fell back to the error card",
    );
  }
});

test("the budget example has one label per control and results before inputs", () => {
  const html = render(OPENUI_PROMPT_EXAMPLES[1]!);
  assert.match(html, /Remaining/);
  assert.match(html, /Savings rate/);
  // FormControl owns the label; the Slider label must stay empty.
  assert.equal((html.match(/Monthly income/g) ?? []).length, 1);
  assert.equal((html.match(/Housing/g) ?? []).length, 1);
  assert.equal((html.match(/Food/g) ?? []).length, 1);
  assert.ok(html.indexOf("Remaining") < html.indexOf("Monthly income"));
});

test("the GPU example puts the estimate before its controls and states the caveat", () => {
  const html = render(OPENUI_PROMPT_EXAMPLES[2]!);
  assert.match(html, /Raw weights/);
  assert.match(html, /With overhead/);
  assert.match(html, /Estimate only/);
  assert.match(html, /24 GB GPU/);
  assert.ok(html.indexOf("With overhead") < html.indexOf("Parameters"));
});

test("budget fixture arithmetic matches the acceptance cases", () => {
  assert.deepEqual(budget(4000, 1200), {
    expenses: 2100,
    remaining: 1900,
    rate: 47.5,
  });
  assert.deepEqual(budget(4000, 1500), {
    expenses: 2400,
    remaining: 1600,
    rate: 40,
  });
  assert.equal(budget(0, 0).rate, -100);
  assert.equal(budget(0, 0).remaining, -900);
  assert.equal(budget(0, 1200).rate, -100);
  assert.equal(budget(0, 1200).remaining, -2100);
  assert.equal(budget(1000, 1200).remaining, -1100);
  assert.ok(Number.isFinite(budget(0, 1200).rate));
});

test("GPU memory fixtures use decimal GB and an adjustable overhead", () => {
  assert.equal(weightMemoryGb(7, 16).weights, 14);
  assert.equal(weightMemoryGb(14, 16).weights, 28);
  assert.equal(weightMemoryGb(32, 8).weights, 32);
  assert.equal(weightMemoryGb(70, 4).weights, 35);
  assert.equal(weightMemoryGb(12, 4).weights, 6);
  assert.equal(weightMemoryGb(12, 4, 20).total.toFixed(1), "7.2");
});
