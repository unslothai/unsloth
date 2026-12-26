// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const TOASTER = readSrc("components/ui/sonner.tsx");
const CSS = readSrc("index.css").replace(/\/\*[\s\S]*?\*\//g, "");

function phoneBlock(): string {
  const start = CSS.indexOf("@media (max-width: 600px)");
  assert.ok(start >= 0, "a phone media block exists");
  let depth = 0;
  for (let i = CSS.indexOf("{", start); i < CSS.length; i++) {
    if (CSS[i] === "{") depth++;
    if (CSS[i] === "}" && --depth === 0) return CSS.slice(start, i + 1);
  }
  throw new Error("unbalanced phone media block");
}

test("the toaster uses Sonner's 600px mobile breakpoint", () => {
  assert.match(TOASTER, /const PHONE_QUERY = "\(max-width: 600px\)";/);
});

test("a phone shows one toast at a time, other sizes keep the caller's count", () => {
  assert.match(TOASTER, /visibleToasts=\{phone \? 1 : visibleToasts\}/);
  const props = TOASTER.indexOf("{...props}");
  const override = TOASTER.indexOf("visibleToasts={phone");
  assert.ok(props >= 0 && override > props, "the phone count wins over spread props");
});

test("a phone toast description is cut to two lines until it is tapped", () => {
  const block = phoneBlock();
  assert.match(
    block,
    /\[data-sonner-toast\]\[data-styled='true'\]:not\(\[data-full-text\]\) \[data-description\]\s*\{[^}]*-webkit-line-clamp: 2;[^}]*overflow: hidden;/,
  );
  assert.match(block, /\[data-front='true'\]\s*\{\s*height: auto !important;/);
});

test("a tap on the toast body toggles the whole text, buttons do not", () => {
  assert.match(TOASTER, /toast\.toggleAttribute\("data-full-text"\)/);
  assert.match(
    TOASTER,
    /target\.closest\("a,button,\[data-button\],\[data-close-button\],\[data-cancel\]"\)/,
  );
  assert.match(TOASTER, /window\.getSelection\(\)\?\.toString\(\)/);
  assert.match(TOASTER, /const releaseTap = toggleFullTextOnTap\(element\);/);
});
