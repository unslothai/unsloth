// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const SIDEBAR = readSrc("components/app-sidebar.tsx");

test("the unread dot uses the accent colour", () => {
  assert.match(SIDEBAR, /size-2 rounded-full bg-primary"/);
});

test("the unread dot carries no hardcoded light/dark pair", () => {
  assert.doesNotMatch(SIDEBAR, /d07a5f|df8a6f/i);
});

test("training run status dots are untouched", () => {
  assert.match(SIDEBAR, /runStatusDotClass\(run\.status\)/);
});
