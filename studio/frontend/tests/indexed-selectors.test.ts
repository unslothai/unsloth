// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import selectorParser from "postcss-selector-parser";

import { hasRulesApart, indexSelector, indexSelectors, specificity, splitAtHas } from "../vite-plugin-indexed-selectors.ts";

const weights = (selector: string) =>
  selectorParser()
    .astSync(selector)
    .nodes.map((one) => specificity(one.nodes)?.join(","));

test("a list at the end of a selector is written out, one selector for each name", () => {
  assert.equal(indexSelector(".dark :is(.a, [data-b])"), ".dark .a,.dark [data-b]");
  assert.equal(indexSelector(".x > :is(.a, .b):hover:not(.c)"), ".x > .a:hover:not(.c),.x > .b:hover:not(.c)");
  assert.equal(indexSelector(".x :is(p, li)::before"), ".x p::before,.x li::before");
  assert.equal(indexSelector(".x :where(.a, .b)"), ".x :where(.a),.x :where(.b)");
  assert.equal(indexSelector(".x *:is(.a, .b):hover"), ".x .a:hover,.x .b:hover");
});

test("the list with a name for every member is the one written out", () => {
  assert.equal(indexSelector(":is(.a, .b, .c):is(:hover, [d])"), ".a:is(:hover, [d]),.b:is(:hover, [d]),.c:is(:hover, [d])");
  const both = ".x :is(.a > *, .b):is(.c, :hover)";
  assert.equal(indexSelector(both), ".x .c:is(.a > *),.x :hover:is(.a > *),.x .b:is(.c, :hover)");
  assert.deepEqual(new Set(weights(indexSelector(both))), new Set(weights(both)));
});

test("every written-out selector keeps the specificity of the list", () => {
  for (const selector of [
    "html[data-glass] :is([data-toast][data-styled], .toast, .card)",
    ":is(.scroll, .prose pre)",
    ".x :is(.a > [b], .c)",
    ".x :is(p, .a)",
    ":is(.a, #b)",
    ":is(.a .b, p a b)",
    "html.calm :is(.spin, svg.spin > *)",
    ":is([data-state=\"closed\"], [data-closed]:not([data-closed=\"false\"])):is([class*=\"out\"], [class*=\"up\"])",
  ]) {
    const next = indexSelector(selector);
    assert.notEqual(next, selector);
    assert.deepEqual(new Set(weights(next)), new Set(weights(selector)), next);
  }
  assert.equal(indexSelector(":is(.a.b, .c)"), ".a.b,.c:not(.x-)");
  assert.equal(indexSelector(".x :is(p, .a)"), ".x :where(p):not(.x-),.x .a");
  assert.equal(indexSelector(":is(.scroll, .prose pre)"), ".scroll:not(x-),:is(.prose pre)");
});

test("a selector the browser finds by name already stays as it is", () => {
  for (const selector of [".a:is(.b, .c)", "button:is(:hover, :focus)", ":is(.a, .b) .c", "#x :is(.a)", ".a, .b > .c", ".group\\:is\\(a\\, b\\)"]) {
    assert.equal(indexSelector(selector), selector);
  }
});

test("a list that cannot be written out without a change stays as it is", () => {
  for (const selector of [
    ":is(*, :hover)",
    // One unknown name would void the whole rule outside of `:is()`.
    ":is(.a, .b:popover-open)",
    ":is(.a, .b:has(.c))",
    ":is(.a, .b::-webkit-scrollbar)",
    "*|*:is(.a, .b)",
  ]) {
    assert.equal(indexSelector(selector), selector);
  }
});

test("a child rule names its parent where the browser looks for it", () => {
  assert.equal(indexSelector(":is(.\\*\\:grow > *)"), ".\\*\\:grow > *");
  assert.equal(indexSelector(":is(.pick:focus *)"), ".pick:focus *");
  // The parent is still checked first: `:last-child` on its own would mark every element of the page.
  assert.equal(
    indexSelector(":where(.space-y-1 > *):where(:not(:last-child))"),
    ":where(.space-y-1) > :where(.space-y-1 > *):where(:not(:last-child))",
  );
});

test("a selector with :has() gets a rule of its own, so that a minifier does not make a list again", () => {
  assert.deepEqual(splitAtHas(".a,.b:has(.c),.d,.e"), [".a", ".b:has(.c)", ".d,.e"]);
  assert.deepEqual(splitAtHas(".b:has(.c, .d)"), [".b:has(.c, .d)"]);
  assert.equal(String(hasRulesApart("@layer x{.a,.b:has(.c){top:0;left:0}}")), "@layer x{.a{top:0;left:0}.b:has(.c){top:0;left:0}}");
});

test("keyframes, nested rules and declarations are not touched", () => {
  const css = "@keyframes k{from{top:0}}.a{:is(.b,.c){color:red}}.d{&:is(.e,.f){color:red}}@media print{:is(.g,.h){top:0}}";
  assert.equal(
    String(indexSelectors(css)),
    "@keyframes k{from{top:0}}.a{:is(.b,.c){color:red}}.d{&:is(.e,.f){color:red}}@media print{.g,.h{top:0}}",
  );
  assert.equal(String(indexSelectors(String(indexSelectors(css)))), String(indexSelectors(css)));
});
