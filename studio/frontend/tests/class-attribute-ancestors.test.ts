// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Two rules spell out classes they used to match with [class*=], which made every class change
// restyle whole subtrees (tests/studio/_has_lint.py). A new spelling must join its rule.

import assert from "node:assert/strict";
import { readFile, readdir } from "node:fs/promises";
import test from "node:test";

const SRC = new URL("../src/", import.meta.url);
const CSS = await readFile(new URL("index.css", SRC), "utf8");
const names = (await readdir(SRC, { recursive: true })).filter((name) =>
  /\.tsx?$/.test(name),
);
const SOURCE = (
  await Promise.all(names.map((name) => readFile(new URL(name, SRC), "utf8")))
).join("\n");

const used = (part: string) =>
  [
    ...new Set(SOURCE.split(/[\s"`]+/).filter((token) => token.includes(part))),
  ].sort();
const spelled = (list: string) =>
  [...list.matchAll(/\.((?:\\.|[\w-])+)/g)]
    .map((match) => match[1].replace(/\\(.)/g, "$1"))
    .sort();

test("the glass row shell rule lists every hover:bg-sidebar-accent spelling", () => {
  const shells = [
    ...CSS.matchAll(
      /html\[data-glass\] :is\((\.hover\\:bg-sidebar-accent(?:\\.|[^)\\])*)\)/g,
    ),
  ];
  assert.equal(shells.length, 2);
  for (const [, list] of shells) {
    assert.deepEqual(spelled(list), used("hover:bg-sidebar-accent"));
  }
});

test("the button icon rule lists every :size-3 spelling", () => {
  const rule = CSS.match(
    /& button:not\(((?:\\.|[^)\\])*?),\s*\[data-close-button\]\s*\) svg:not\(/,
  );
  assert.ok(rule);
  assert.deepEqual(spelled(rule[1]), used(":size-3"));
});
