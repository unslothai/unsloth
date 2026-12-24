// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

test("the Skipped update notice has a close button that dismisses it", () => {
	const banner = readSrc("components/llama-update-banner.tsx");
	assert.match(banner, /onClick=\{onExpire\}\n\s+aria-label=\{t\("common\.close"\)\}/);
	assert.match(banner, /data-testid="llama-update-skipped-close"/);
});

test("the Skipped notice's close button sits inside the notice after Undo, like the update card's", () => {
	const banner = readSrc("components/llama-update-banner.tsx");
	const notice = banner.slice(banner.indexOf("function SkippedNotice"));
	const undo = notice.indexOf('data-testid="llama-update-undo-skip"');
	const close = notice.indexOf('data-testid="llama-update-skipped-close"');
	assert.ok(undo > 0 && close > undo, "close comes after Undo");
	assert.doesNotMatch(notice, /-right-1\.5 -top-1\.5/);
});
