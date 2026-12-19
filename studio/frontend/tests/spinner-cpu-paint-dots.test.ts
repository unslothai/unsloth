// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const css = readFileSync(new URL("../src/index.css", import.meta.url), "utf8");
const SCOPE = "html.tauri.render-linux.webkit-cpu-paint";

test("only a CPU-painted Linux Desktop swaps its spinners for three still dots (#24446)", () => {
	const rules = [...css.matchAll(/([^{}]*)\{([^}]*)\}/g)].map(([, sel, body]) => ({ sel: sel.trim(), body }));
	const still = rules.find((r) => r.sel.endsWith(`${SCOPE} :is(.animate-spin, svg.animate-spin > *)`));
	assert.ok(still, "missing the CPU-paint rule that stops spinners");
	assert.match(still.body, /animation: none !important;/);
	const dots = rules.find((r) => r.sel.endsWith(`${SCOPE} svg.animate-spin`));
	assert.ok(dots, "missing the three-dot stand-in");
	assert.equal((dots.body.match(/radial-gradient\(circle at \d+% 50%, var\(--working-dot\)\)/g) ?? []).length, 3);
	assert.doesNotMatch(dots.body, /animation|transition/);
	// Every other spinner rule stays as it was: nothing outside the CPU-paint scope stops or hides them.
	for (const r of rules) {
		if (/animate-spin/.test(r.sel) && /animation: none|visibility: hidden/.test(r.body) && !r.sel.includes(SCOPE)) {
			assert.ok(/reduced-motion|render-linux:not\(\.webkit-no-compositing\) svg\.animate-spin$/.test(r.sel), r.sel);
		}
	}
});
