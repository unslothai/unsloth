// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const read = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");

test("the sidebar's long-lived spinners turn in steps instead of at the display refresh rate (#24446)", () => {
	const sidebar = read("components/app-sidebar.tsx");
	assert.match(sidebar, /<Spinner\s+stepped\s+data-testid="chat-row-spinner"/);
	assert.equal(sidebar.match(/<Spinner stepped className="[^"]*group-data-\[collapsible=icon\]:(hidden|block)"/g)?.length, 2);

	const spinner = read("components/ui/spinner.tsx");
	assert.match(spinner, /stepped && "spin-stepped"/);

	const css = read("index.css");
	const rule = css.match(/\.spin-stepped,\s*svg\.spin-stepped > \* \{([^}]*)\}/);
	assert.ok(rule, "missing .spin-stepped rule");
	assert.match(rule[1], /animation-timing-function: steps\(12, end\) !important;/);
	// The reduced-motion exemptions only restore duration and iteration count, so the steps survive them.
	for (const block of css.matchAll(/:is\(\.animate-spin, svg\.animate-spin > \*\) \{([^}]*)\}/g)) {
		assert.doesNotMatch(block[1], /animation-timing-function|animation:/);
	}
});
