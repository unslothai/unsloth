// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const RELOAD_WITH_ICON =
  /<HugeiconsIcon icon=\{Refresh01Icon\} className="size-3\.5" \/>\s*\{this\.props\.reloadLabel\}/;

test("a settings section that fails to load offers Reload with the refresh icon before its label", () => {
  assert.match(
    readSrc("features/settings/settings-dialog.tsx"),
    RELOAD_WITH_ICON,
  );
});
