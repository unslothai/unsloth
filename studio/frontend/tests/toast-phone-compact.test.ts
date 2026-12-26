// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const TOASTER = readSrc("components/ui/sonner.tsx");
const CSS = readSrc("index.css").replace(/\/\*[\s\S]*?\*\//g, "");

function phoneBlock(): string {
  const start = CSS.lastIndexOf("@media", CSS.indexOf("--toast-shift"));
  assert.ok(start >= 0, "a phone media block exists");
  let depth = 0;
  for (let i = CSS.indexOf("{", start); i < CSS.length; i++) {
    if (CSS[i] === "{") depth++;
    if (CSS[i] === "}" && --depth === 0) return CSS.slice(start, i + 1);
  }
  throw new Error("unbalanced phone media block");
}

test("phone toasts cut the description, warnings and errors keep two lines", () => {
  const block = phoneBlock();
  assert.match(
    block,
    /\[data-type\]:not\(\[data-full-text='true'\]\) \[data-description\]\s*\{[^}]*-webkit-line-clamp: 1;[^}]*overflow: hidden;/,
  );
  assert.match(
    block,
    /:is\(\[data-type='warning'\], \[data-type='error'\]\):not\(\[data-full-text='true'\]\) \[data-description\]\s*\{[^}]*-webkit-line-clamp: 2;/,
  );
});

test("the untyped model load toast keeps its progress bar whole", () => {
  for (const [, selector] of phoneBlock().matchAll(/^\t(\[data-sonner-toast\][^{]*\[data-description\]) \{/gm)) {
    assert.match(selector, /\[data-type/);
  }
});

test("a tap on the toast body toggles the whole text and moves the toast below", () => {
  assert.match(TOASTER, /toast\.dataset\.fullText = String\(toast\.dataset\.fullText !== "true"\)/);
  assert.match(TOASTER, /if \(target\.closest\("a,button"\)\) return;/);
  assert.match(TOASTER, /if \(toast\) shiftToastsBelow\(toast\);/);
  assert.match(phoneBlock(), /~ \[data-sonner-toast\]\s*\{\s*margin-top: var\(--toast-shift\);/);
});

test("a phone still shows every toast the caller allows", () => {
  assert.doesNotMatch(TOASTER, /visibleToasts/);
});
