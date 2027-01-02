// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

test("custom undecorated desktop window renders a visible perimeter border when not maximized or fullscreen", () => {
	const src = readSrc("components/tauri/window-titlebar.tsx");
	assert.match(
		src,
		/\{!maximized && !fullscreen && \(\s*<>\s*<div\s+aria-hidden="true"\s+data-testid="desktop-window-border"\s+className="pointer-events-none fixed inset-0 border border-border\/80"/,
	);
});
