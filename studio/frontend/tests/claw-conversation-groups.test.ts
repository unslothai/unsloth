// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { conversationGroup } from "../src/features/claw/chat/conversation-groups.ts";

test("conversations group by calendar day, not by elapsed hours", () => {
  const now = new Date(2026, 11, 21, 0, 30);
  const cases: [Date, string][] = [
    [new Date(2026, 11, 21, 0, 5), "today"],
    [new Date(2026, 11, 20, 23, 55), "yesterday"],
    [new Date(2026, 11, 20, 0, 0), "yesterday"],
    [new Date(2026, 11, 19, 23, 59), "week"],
    [new Date(2026, 11, 14, 0, 0), "week"],
    [new Date(2026, 11, 13, 23, 59), "month"],
    [new Date(2026, 10, 21, 0, 0), "month"],
    [new Date(2026, 10, 20, 23, 59), "older"],
  ];
  for (const [at, group] of cases)
    assert.equal(conversationGroup(at.getTime(), now), group, at.toString());
});
