// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { desktopAction } from "../src/features/settings/components/claude-desktop-switch.ts";

const app = { installed: true, local: true, running: true, model: "Qwen" };

for (const connected of [false, true]) {
  const action = connected ? "/disconnect" : "/connect";
  test(`${action} stops if another client already switched profiles`, () => {
    const changed = { ...app, connected: !connected };
    assert.equal(desktopAction(connected, changed, false), null);
    assert.equal(desktopAction(connected, changed, true), null);
  });

  test(`${action} asks before quitting an open app`, () => {
    const current = { ...app, connected };
    assert.equal(desktopAction(connected, current, false), "confirm");
    assert.equal(desktopAction(connected, current, true), action);
    assert.equal(
      desktopAction(connected, { ...current, running: false }, false),
      action,
    );
  });
}
