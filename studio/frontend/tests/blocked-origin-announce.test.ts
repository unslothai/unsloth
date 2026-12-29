// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  FRESH_SECONDS,
  originToAnnounce,
} from "../src/features/settings/lib/blocked-origin-announce.ts";

const A = "http://localhost:3000";

test("an incident is announced once, however long the page keeps retrying or Studio stays hidden", () => {
  const announced = new Map<string, number>();
  assert.equal(
    originToAnnounce(
      [{ origin: A, since: 1000, lastSeen: 1001 }],
      announced,
      1002,
    )?.origin,
    A,
  );
  announced.set(A, 1000);
  for (const lastSeen of [1005, 1400, 1700]) {
    assert.equal(
      originToAnnounce(
        [{ origin: A, since: 1000, lastSeen }],
        announced,
        lastSeen,
      ),
      null,
    );
  }
});

test("a new incident is announced again; a stale refusal never is", () => {
  const announced = new Map([[A, 1000]]);
  assert.equal(
    originToAnnounce(
      [{ origin: A, since: 2000, lastSeen: 2001 }],
      announced,
      2002,
    )?.origin,
    A,
  );
  assert.equal(
    originToAnnounce(
      [{ origin: "http://b.example", since: 1000, lastSeen: 1000 }],
      new Map(),
      1000 + FRESH_SECONDS + 1,
    ),
    null,
  );
});
