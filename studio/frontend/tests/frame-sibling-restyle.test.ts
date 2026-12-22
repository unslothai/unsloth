// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const css = readFileSync(new URL("../src/index.css", import.meta.url), "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
const PALETTES = ':where(:root:is([data-palette="evergreen"], [data-palette="gingerbread"], [data-palette="candy-cane"]) *)';

test("a ~ toward the Desktop frame is walked only on the holiday palettes that need it", () => {
	const siblings = [...css.matchAll(/~[^{};]*\[data-windows-glass-frame\][^{};]*\{/g)].map((m) => m[0]);
	assert.ok(siblings.length > 0, "the holiday trim rule moved: re-check this guard");
	for (const sel of siblings) {
		const subject = sel.replace(/\s*\{$/, "").split(/\s*[>~+ ]\s*(?![^()]*\))/).pop() ?? "";
		assert.ok(subject.includes(PALETTES), `subject must fail before the ~ is walked: ${sel}`);
	}
});
