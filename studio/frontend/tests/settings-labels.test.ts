// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { timeAgo } from "../src/features/settings/lib/time-ago.ts";

const NOW = Date.parse("2026-12-23T12:00:00Z");
const ago = (iso: string) => timeAgo(iso, "en", NOW);

test("a device's last activity reads in the largest whole unit", () => {
  assert.match(ago("2026-12-23T09:10:00Z"), /^2 h/);
  assert.match(ago("2026-12-20T11:00:00Z"), /^3 d/);
  assert.match(ago("2026-12-23T11:59:50Z"), /^1 m/);
});
