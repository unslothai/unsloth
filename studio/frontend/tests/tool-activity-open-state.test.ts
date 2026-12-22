// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Hand-set tool disclosure intent must survive activity flips (the collapse bug) and be
// dropped only when the setting changes or the underlying tool work is replaced.
// Source-text style per house convention: the state module pulls in `@/` aliases that
// bare `node --test` cannot resolve; the browser behaviour is covered by
// tests/studio/playwright_tool_activity.py scenes 14-16 against the real components.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const SRC = new URL("../src/components/assistant-ui/", import.meta.url);
const read = (name: string) => readFileSync(new URL(name, SRC), "utf8");
const state = read("tool-activity-open-state.ts");
const group = read("tool-group.tsx");
const fallback = read("tool-fallback.tsx");
const hook = read("use-tool-activity-open.ts");

test("sync keeps a hand-set override across activity flips", () => {
  // The collapse regression: the old rule discarded the override whenever `active`
  // went false -> true (startsNewToolRound). That condition must be gone.
  assert.doesNotMatch(state, /startsNewToolRound\(active, current\.active\)/);
  assert.match(
    state,
    /const kept =\s*current\.visibility === visibility && !intentChanged;/,
  );
  // ...and the reset is keyed on the mechanical intent identity, not activity.
  assert.match(state, /isReplacedWork\(current\.intentKey, intentKey\)/);
  assert.match(state, /previous\.endsWith\(":"\) && next\.startsWith\(previous\)/);
});

test("resolve drops hand-set state only on setting change or replaced work", () => {
  assert.match(
    state,
    /if \(visibility !== previousVisibility \|\| intentChanged\) \{[\s\S]{0,200}?return defaultOpenFor\(visibility, isRunning\);/,
  );
  assert.doesNotMatch(state, /startedNewRound = false/);
  assert.doesNotMatch(state, /\|\| startedNewRound\b/);
  // The override still wins over the auto rule for untouched-else paths.
  assert.match(state, /if \(override !== null\) \{\s*return override;/);
});

test("the intent store is exported and session-scoped (no persistence)", () => {
  for (const fn of ["rememberToolIntent", "recallToolIntent", "forgetToolIntent"]) {
    assert.match(state, new RegExp(`export function ${fn}\\(`));
  }
  assert.match(state, /const toolIntentStore = new Map<string, boolean>\(\);/);
  // No localStorage / persistence in the store: it must die with the page.
  assert.doesNotMatch(state, /localStorage/);
});

test("both roots and the hook read intent at mount and write it on hand toggles", () => {
  for (const [name, src] of [["tool-group", group], ["tool-fallback", fallback]] as const) {
    assert.match(src, /recallToolIntent\(intentKey\)/, `${name}: mount recall`);
    assert.match(src, /rememberToolIntent\(intentKey, open\)/, `${name}: toggle write`);
    // The forget must name the PREVIOUS work's key, not the incoming one.
    assert.match(
      src,
      /forgetToolIntent\(uncontrolledState\.intentKey\)/,
      `${name}: reset forgets the previous key`,
    );
  }
  assert.match(hook, /recallToolIntent\(intentKey\)/);
  assert.match(hook, /rememberToolIntent\(intentKey, open\)/);
  assert.match(hook, /forgetToolIntent\(intentKey\)/);
});

test("the group inherits hand-opened member intent across the wrap remount", () => {
  assert.match(group, /inheritOpen\?: boolean;/);
  assert.match(group, /inheritOpen=\{memberHandOpen\}/);
  assert.match(group, /recallToolIntent\(\s*`\$\{message\.id\}:\$\{part\.toolCallId\}/);
});
