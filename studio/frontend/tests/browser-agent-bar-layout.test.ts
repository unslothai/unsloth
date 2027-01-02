// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const BAR = readSrc("features/browser/agent/agent-bar.tsx");
const CSS = readSrc("index.css");

test("the panel body's 1rem reset is layered, so the agent bar's text-ui-12 applies", () => {
  const at = CSS.indexOf(".browser-panel-body > * {");
  assert.notEqual(at, -1);
  const before = CSS.slice(0, at);
  const opened = before.lastIndexOf("@layer base {");
  assert.notEqual(opened, -1);
  assert.doesNotMatch(before.slice(opened), /\n}/);
  assert.match(BAR, /className="flex shrink-0 [^"]*\btext-ui-12\b/);
});

test("the agent bar reads Stop, then Always allow apart from Deny and Allow", () => {
  const order = [
    "browser.agent.stop",
    "browser.agentSettings.alwaysAllow",
    "browser.agent.deny",
    "browser.agent.allow",
  ].map((key) => BAR.indexOf(`t("${key}")`));
  assert.ok(order.every((at) => at > 0));
  assert.deepEqual(
    [...order].sort((a, b) => a - b),
    order,
  );
});

test("Allow and Always allow wait until a script or a message was shown to its end", () => {
  assert.match(BAR, /const unread = Boolean\(question && \(script \|\| question\.text\) && readId !== question\.id\);/);
  assert.equal(BAR.match(/disabled=\{unread\}/g)?.length, 2);
  // A text that fits after the panel widens cannot be scrolled.
  assert.match(BAR, /new ResizeObserver\(check\)/);
});

test("a named answer says it follows the button, not the form", () => {
  assert.match(BAR, /const BY_NAME = new Set\(\["signIn", "submit", "click"\]\);/);
  assert.match(BAR, /BY_NAME\.has\(question\.ask\)\s*\? "approvalCard\.always\.browserNamed"/);
});

test("the script scope follows the site rule it adds to", () => {
  assert.match(BAR, /siteRule && !siteRule\.hostOnly \? `\$\{site\}, \*\.\$\{site\}` : site/);
  assert.match(BAR, /const siteRule = script \? scriptSiteRule\(/);
  assert.match(BAR, /siteRule\.browsing !== "allow"\s*\? "approvalCard\.always\.scriptOnly"/);
});
