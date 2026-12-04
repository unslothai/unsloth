// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

const css = readSrc("index.css");
const start = css.indexOf("/* Masks the thread only inside the composer's rounded box");
const rule = css.slice(start, css.indexOf("\n}\n", start));

test("the wallpaper mask fades the thread at the composer or its tool status", () => {
  assert.ok(start >= 0);
  assert.match(
    rule,
    /#000 min\(calc\(100% - var\(--thread-composer-clip, 0px\)\), var\(--tool-status-mask-start, 100%\)\), transparent min\(calc\(100% - var\(--thread-composer-clip, 0px\) \+ var\(--fade\)\), var\(--tool-status-mask-end, 100%\)\)/,
  );
});

test("the visible status row supplies a fade above the composer", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /surface\?\.parentElement\?\.querySelector\(\s*':scope > \[data-slot="composer-tool-status"\]',\s*\)/);
  assert.match(thread, /toggleAttribute\("data-tool-status-overlay", statusTop !== null\)/);
  assert.match(thread, /statusTop === null \? "" : px\(box\.bottom - statusTop\)/);
  assert.match(css, /--tool-status-mask-end: calc\(100% - var\(--thread-tool-status-clip\)\);/);
  assert.match(css, /#000 var\(--tool-status-mask-start\), transparent var\(--tool-status-mask-end\)/);
});

test("text beside the composer and outside its top corners stays visible", () => {
  assert.equal(rule.match(/radial-gradient/g)?.length, 2);
  assert.match(rule, /left 0 bottom var\(--thread-composer-bottom, 0px\)/);
  assert.match(rule, /right 0 bottom var\(--thread-composer-bottom, 0px\)/);
  assert.match(rule, /left var\(--thread-composer-left, 0px\) bottom calc\(var\(--thread-composer-clip, 0px\) - var\(--radius\)\)/);
  assert.match(rule, /right var\(--thread-composer-right, 0px\) bottom calc\(var\(--thread-composer-clip, 0px\) - var\(--radius\)\)/);
});

test("the composer dock publishes every box variable the mask reads", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  for (const name of ["clip", "bottom", "left", "right", "radius", "fade"]) {
    assert.match(thread, new RegExp(`"--thread-composer-${name}"`));
  }
  assert.match(thread, /"calc\(2px \* var\(--ui-space-scale, 1\)\)"/);
});

test("the mask measures the composer after its insets are applied", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(
    thread,
    /"--composer-dock-inset-right", `\$\{inset\.right\}px`\);\n(?:\s*\/\/.*\n)?\s*syncComposerClip\(\);\n\s*\};/,
  );
});

const VARS = ["clip", "bottom", "left", "right", "radius", "fade"];

test("the composer box variables do not inherit, so a resize frame restyles the viewport and not every message", () => {
  for (const name of VARS) {
    assert.match(
      css,
      new RegExp(`@property --thread-composer-${name} \\{\\s*syntax: "\\*";\\s*inherits: false;\\s*\\}`),
    );
  }
  assert.doesNotMatch(rule, /--(clip|below):/);
});

test("the composer dock writes the box variables on the viewport that reads them", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /THREAD_COMPOSER_VARS\.forEach\(\(name, i\) => viewport\.style\.setProperty\(name, values\[i\]\)\)/);
  assert.equal(thread.match(/for \(const name of THREAD_COMPOSER_VARS\) viewport\.style\.removeProperty\(name\);/g)?.length, 2);
  assert.doesNotMatch(thread, /root\.style\.(setProperty|removeProperty)\(name/);
});
