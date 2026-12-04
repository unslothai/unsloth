// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  FRESH_SECONDS,
  INCIDENT_GAP_SECONDS,
  originToAnnounce,
} from "../src/features/settings/lib/blocked-origin-announce.ts";

const A = "http://localhost:3000";

test("a refusal is announced once, and a page that keeps retrying does not bring it back", () => {
  const announced = new Map<string, number>();
  const first = originToAnnounce(
    [{ origin: A, lastSeen: 1000 }],
    announced,
    1001,
  );
  assert.equal(first?.origin, A);
  announced.set(A, 1000);
  for (const seen of [1005, 1010, 1015]) {
    assert.equal(
      originToAnnounce([{ origin: A, lastSeen: seen }], announced, seen),
      null,
    );
    announced.set(A, seen);
  }
});

test("a new attempt after a long pause is announced again; a stale refusal never is", () => {
  const announced = new Map([[A, 1000]]);
  const later = 1000 + INCIDENT_GAP_SECONDS + 1;
  assert.equal(
    originToAnnounce([{ origin: A, lastSeen: later }], announced, later)
      ?.origin,
    A,
  );
  const old = 1000;
  assert.equal(
    originToAnnounce(
      [{ origin: "http://b.example", lastSeen: old }],
      new Map(),
      old + FRESH_SECONDS + 1,
    ),
    null,
  );
});
