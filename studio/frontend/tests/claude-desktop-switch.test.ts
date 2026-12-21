// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { desktopAction } from "../src/features/settings/components/claude-desktop-switch.ts";

const app = { installed: true, local: true, running: true, model: "Qwen" };

test("connect is offered when disconnected and the app is closed", () => {
  const current = { ...app, connected: false, running: false };
  assert.equal(desktopAction(false, current, false), "/connect");
});

test("connecting asks before quitting an open app", () => {
  const current = { ...app, connected: false };
  assert.equal(desktopAction(false, current, false), "confirm");
  assert.equal(desktopAction(false, current, true), "/connect");
});

test("a connected but closed app is relaunched, not disconnected", () => {
  const current = { ...app, connected: true, running: false };
  assert.equal(desktopAction(true, current, false), "/open");
  assert.equal(desktopAction(true, current, true), "/open");
});

test("disconnecting an open app asks before quitting", () => {
  const current = { ...app, connected: true };
  assert.equal(desktopAction(true, current, false), "confirm");
  assert.equal(desktopAction(true, current, true), "/disconnect");
});

for (const wasConnected of [false, true]) {
  test(`${wasConnected ? "disconnect" : "connect"} reports drift instead of silently doing nothing`, () => {
    const changed = { ...app, connected: !wasConnected };
    assert.equal(desktopAction(wasConnected, changed, false), "stale");
    assert.equal(desktopAction(wasConnected, changed, true), "stale");
  });
}

test("no action when the app is missing or the request is not local", () => {
  const current = { ...app, connected: true };
  assert.equal(desktopAction(true, { ...current, installed: false }, false), null);
  assert.equal(desktopAction(true, { ...current, local: false }, false), null);
});