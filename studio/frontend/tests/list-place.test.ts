// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { offsetOfPlace, placeAt } from "../src/components/file-viewer/list-place.ts";

test("a zoom keeps the same spot of the same page at the top", () => {
  const list = { getVirtualItemForOffset: () => ({ index: 2, start: 1024, size: 500 }) } as unknown as Parameters<typeof placeAt>[0];
  assert.equal(offsetOfPlace(placeAt(list, 1274), 24, () => 1000), 2524);
});
