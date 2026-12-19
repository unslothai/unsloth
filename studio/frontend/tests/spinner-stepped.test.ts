// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const css = readFileSync(new URL("../src/index.css", import.meta.url), "utf8").replace(/\/\*[\s\S]*?\*\//g, "");

// Innermost blocks only, so a rule nested in @media is read with its own selector.
const spinRules = [...css.matchAll(/([^{}@;]+)\{([^{}]*)\}/g)]
	.map((m) => ({ selector: m[1].trim().replace(/\s+/g, " "), body: m[2] }))
	.filter((r) => r.selector.includes(".animate-spin"));
const STEPPED = ".animate-spin, svg.animate-spin > *";
const props = (body: string) =>
	body
		.split(";")
		.map((d) => d.trim())
		.filter(Boolean)
		.map((d) => d.slice(0, d.indexOf(":")).trim());

test("spinners turn in steps instead of drawing at the display refresh rate (#24446)", () => {
	const stepped = spinRules.filter((r) => r.selector === STEPPED);
	assert.equal(stepped.length, 1, "missing the stepped .animate-spin rule");
	assert.match(stepped[0].body, /animation-timing-function: steps\(30, end\) !important;/);
	// Only an !important timing function or animation shorthand could undo the steps.
	for (const r of spinRules) {
		if (r.selector === STEPPED) continue;
		assert.doesNotMatch(
			r.body,
			/(?:animation-timing-function|animation)\s*:[^;]*!important/,
			`${r.selector} overrides the stepped spinner timing`,
		);
	}
	// The reduced-motion exemptions only restore duration and iteration count, so the steps survive them.
	const exemptions = spinRules.filter((r) => /animation-duration\s*:[^;]*!important/.test(r.body));
	assert.deepEqual(exemptions.map((r) => r.selector).sort(), [
		"html.force-reduced-motion :is(.animate-spin, svg.animate-spin > *)",
		"html:not(.force-motion) :is(.animate-spin, svg.animate-spin > *)",
	]);
	for (const { selector, body } of exemptions) {
		assert.deepEqual(props(body).sort(), ["animation-duration", "animation-iteration-count"], selector);
	}
});
