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

test("phone toasts cut a plain text description, warnings and errors keep two lines", () => {
  const block = phoneBlock();
  assert.match(
    block,
    /\[data-type\]:not\(\[data-full-text='true'\]\) \[data-description\]:not\(:has\(\*\)\)\s*\{[^}]*-webkit-line-clamp: 1;[^}]*overflow: hidden;/,
  );
  assert.match(
    block,
    /:is\(\[data-type='warning'\], \[data-type='error'\]\):not\(\[data-full-text='true'\]\) \[data-description\]:not\(:has\(\*\)\)\s*\{[^}]*-webkit-line-clamp: 2;/,
  );
});

test("a tap on the toast body, or Enter on it, toggles the whole text and moves the toasts below", () => {
  assert.match(TOASTER, /toast\.dataset\.fullText = String\(toast\.dataset\.fullText !== "true"\)/);
  assert.match(TOASTER, /if \(target\.closest\("a,button"\)\) return;/);
  assert.match(TOASTER, /event\.key === "Enter" && target\?\.matches\?\.\("\[data-sonner-toast\]"\)/);
  assert.match(TOASTER, /shiftToasts\(list\);/);
  assert.match(phoneBlock(), /\[data-sonner-toast\]\s*\{\s*margin-top: var\(--toast-shift, 0\);/);
});

test("a phone still shows every toast the caller allows", () => {
  assert.doesNotMatch(TOASTER, /visibleToasts/);
});
