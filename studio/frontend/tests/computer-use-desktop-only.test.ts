// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { en } from "../src/i18n/locales/en.ts";

const tab = readFileSync(new URL("../src/features/settings/tabs/computer-use-tab.tsx", import.meta.url), "utf8");
const DESKTOP_ONLY = "{!isTauri && !status?.available && !status?.reason ? (";

test("browser Studio shows the Desktop app only row only when the server gives no reason", () => {
	assert.ok(tab.includes(DESKTOP_ONLY), "the Desktop-only row must not hide a reason the server gave");
	const row = tab.slice(tab.indexOf(DESKTOP_ONLY), tab.indexOf(") : status ? ("));
	assert.match(row, /description=\{t\("computerUse\.settings\.desktopOnlyDescription"\)\}/);
	assert.match(row, /\{t\("settings\.keyboardShortcuts\.desktopOnly"\)\}/);
	assert.ok(en.computerUse.settings.desktopOnlyDescription.includes("Unsloth Desktop app"));
});

test("a server's reason shows in the browser too, in the same row the Desktop app uses", () => {
	assert.match(tab, /\) : status \? \(\s*<SettingsRow[\s\S]*?description=\{status\.available \? bold\([^)]*\)\) : status\.reason\}/);
});
