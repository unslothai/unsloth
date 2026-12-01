// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const rail = readSrc("features/api-monitor/components/linked-instances-rail.tsx");

test("a card skeletons only until machine info first answers, so failed info still shows the models", () => {
  assert.match(rail, /\) : info === undefined \? \(/);
  assert.doesNotMatch(rail, /\) : !ready \? \(/);
});
