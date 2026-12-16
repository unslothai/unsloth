// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { register } from "node:module";

register("./helpers/toast-resolver.mjs", import.meta.url);

const { calls } = await import("./helpers/toast-stub.mjs");
const { LOAD_FAILURE_TOAST_DURATION, dismissLoadFailureToasts, trackLoadFailureToast } =
  await import("../src/lib/load-failure-toasts.ts");

test("load failures expire after 30 s", () => {
  assert.equal(LOAD_FAILURE_TOAST_DURATION, 30_000);
});

test("a successful load dismisses every tracked failure once", () => {
  calls.length = 0;
  assert.equal(trackLoadFailureToast("chat-load-1"), "chat-load-1");
  assert.equal(trackLoadFailureToast(7), 7);
  dismissLoadFailureToasts();
  assert.deepEqual(calls, [
    { kind: "dismiss", id: "chat-load-1" },
    { kind: "dismiss", id: 7 },
  ]);
  calls.length = 0;
  dismissLoadFailureToasts();
  assert.deepEqual(calls, []);
});
