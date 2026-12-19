// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Greeting contrast is applied only with an image: without one it matches the page and draws rings.

import assert from "node:assert/strict";
import test from "node:test";

import postcss from "postcss";

import { WALLPAPER_HOST_FLAGS } from "../src/features/chat-background/host-flags.ts";
import { readSrc } from "./helpers/kit.ts";

const CSS = readSrc("index.css");

function greetingRules(): postcss.Rule[] {
  const rules: postcss.Rule[] = [];
  postcss.parse(CSS).walkRules((rule) => {
    if (rule.selector.includes(".unsloth-welcome-greeting")) rules.push(rule);
  });
  return rules;
}

test("the greeting has no halo box behind it", () => {
  for (const rule of greetingRules()) {
    assert.doesNotMatch(rule.selector, /::?(before|after)/, `no pseudo-element halo: ${rule.selector}`);
    assert.doesNotMatch(rule.toString(), /radial-gradient/, `no gradient halo: ${rule.selector}`);
  }
});

test("the greeting shadows are drawn only where the wallpaper is an image", () => {
  const shadows = greetingRules().filter((rule) => /text-shadow|filter:\s*drop-shadow/.test(rule.toString()));
  const decls = shadows.map((rule) => {
    for (const selector of rule.selectors) {
      assert.match(selector, /\[data-wallpaper-image\]/, `image hosts only: ${selector}`);
      assert.doesNotMatch(selector, /:has\(/, "a host flag, not a :has() re-checked on every mutation");
    }
    return rule.nodes.filter((n): n is postcss.Declaration => n.type === "decl").map((d) => `${d.prop}: ${d.value}`);
  });
  assert.deepEqual(decls.flat().sort(), [
    "filter: drop-shadow(0 1px 8px var(--background))",
    "text-shadow: 0 1px 8px var(--background)",
  ]);
  assert.ok(
    shadows.some((rule) => rule.selectors.every((s) => s.endsWith(".unsloth-welcome-greeting img"))),
    "greeting images and icons get the drop-shadow",
  );
});

test("the header contrast fade skips the plain Glass backdrop", () => {
  const fades: postcss.Rule[] = [];
  postcss.parse(CSS).walkRules((rule) => {
    if (rule.selectors.some((s) => /^\.chat-wallpaper\b.*::after$/.test(s))) fades.push(rule);
  });
  assert.equal(fades.length, 1, "one header fade rule");
  assert.deepEqual(fades[0].selectors, [".chat-wallpaper:not([data-glass-backdrop])::after"]);
  assert.match(fades[0].toString(), /linear-gradient\(color-mix\(in srgb, var\(--background\) 48%, transparent\), transparent\)/);
});

test("the image flag excludes the plain Glass backdrop", () => {
  const flag = WALLPAPER_HOST_FLAGS.find(([name]) => name === "data-wallpaper-image");
  assert.ok(flag, "the host flag exists");
  assert.equal(flag[1], ":scope > .chat-wallpaper[data-ready]:not([data-glass-backdrop])");
  assert.match(readSrc("features/chat-background/backdrop.tsx"), /data-glass-backdrop=""/);
  assert.match(CSS, /\.glass-backdrop \{ background: var\(--background\); \}/, "the plain backdrop is the page colour");
});
