// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { pointsToAnotherServer } from "../src/features/chat/provider-credential-edit.ts";

const SAVED = "https://a.example/v1";

test("another scheme, host or port is another server", () => {
  for (const url of [
    "http://a.example/v1",
    "https://b.example/v1",
    "https://a.example:8443/v1",
    "https://a.example@b.example/v1",
  ]) {
    assert.equal(pointsToAnotherServer(SAVED, url), true, url);
  }
});

test("another path on the same server keeps the key", () => {
  for (const url of [SAVED, "https://a.example/other", "https://A.example:443/v1", null]) {
    assert.equal(pointsToAnotherServer(SAVED, url), false, String(url));
  }
});
