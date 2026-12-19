// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const css = readFileSync(new URL("../src/index.css", import.meta.url), "utf8");

test("spinners turn in steps instead of drawing at the display refresh rate (#24446)", () => {
	const rule = css.match(/\n\.animate-spin,\s*svg\.animate-spin > \* \{([^}]*)\}/);
	assert.ok(rule, "missing the stepped .animate-spin rule");
	assert.match(rule[1], /animation-timing-function: steps\(30, end\) !important;/);
	// The reduced-motion exemptions only restore duration and iteration count, so the steps survive them.
	const exemptions = [...css.matchAll(/html[.:][\w-]+(?:\([.\w-]+\))? :is\(\.animate-spin, svg\.animate-spin > \*\) \{([^}]*)\}/g)];
	assert.equal(exemptions.length, 2);
	for (const [, body] of exemptions) {
		assert.doesNotMatch(body, /animation-timing-function|animation:/);
	}
});
