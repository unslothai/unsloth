// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { connectedModelRows } from "../src/features/api-monitor/connected-models.ts";

const keys = [
  { id: 1, name: "IDE", key_prefix: "abc", models: ["second", "removed"] },
  { id: 2, name: "IDE", key_prefix: "def", models: [] },
];
const models = {
  first: { connection: "Home", model: "org/chat" },
  second: { connection: "Work", model: "org/chat" },
};

test("pick a key explicitly when several exist, even if they share a name", () => {
  const data = { keys, models };
  assert.equal(connectedModelRows(data, "", "", true).selected, undefined);
  assert.deepEqual([...connectedModelRows(data, "2", "", true).enabled], []);
  assert.equal(
    connectedModelRows({ keys: [keys[0]], models }, "", "", true).selected?.id,
    1,
  );
  // A revoked selection must not silently grant access to the remaining key.
  assert.equal(
    connectedModelRows({ keys: [keys[0]], models }, "2", "", true).selected,
    undefined,
  );
});

test("filter by connection and keep stale grants revocable without counting them as shared", () => {
  const data = { keys, models };
  const rows = connectedModelRows(data, "1", "WORK", true);
  assert.deepEqual(rows.visible, ["second"]);
  assert.deepEqual(rows.ids, ["first", "second", "removed"]);
  assert.deepEqual([...rows.published], ["second"]);
  assert.equal(rows.enabled.has("removed"), true);
  assert.deepEqual(connectedModelRows(data, "2", "org/chat", true).visible, [
    "first",
    "second",
  ]);
});
