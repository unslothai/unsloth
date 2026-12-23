// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

test("DesktopUpdateControl closes Settings dialog when starting an in-app update", () => {
	const src = readSrc("features/settings/components/desktop-update-control.tsx");
	assert.match(src, /useSettingsDialogStore\s*\(\s*\(s\)\s*=>\s*s\.closeDialog\s*\)/);
	assert.match(
		src,
		/if\s*\(update\.updatePolicyMode\s*!==\s*"manual_linux_package"\)\s*\{\s*closeSettings\(\);\s*\}\s*void\s+update\.installUpdate\(\)/,
	);
});
