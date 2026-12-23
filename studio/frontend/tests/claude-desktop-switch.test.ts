// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { desktopAction } from "../src/features/settings/components/claude-desktop-switch.ts";

const app = { installed: true, local: true, running: true, model: "Qwen" };

for (const intent of ["connect", "disconnect"] as const) {
  const connected = intent === "disconnect";
  test(`${intent} says so if another client already switched profiles`, () => {
    const changed = { ...app, connected: !connected };
    assert.equal(desktopAction(intent, changed, false), "changed");
    assert.equal(desktopAction(intent, changed, true), "changed");
  });

  test(`${intent} asks before quitting an open app`, () => {
    const current = { ...app, connected };
    assert.equal(desktopAction(intent, current, false), "confirm");
    assert.equal(desktopAction(intent, current, true), `/${intent}`);
    assert.equal(
      desktopAction(intent, { ...current, running: false }, false),
      `/${intent}`,
    );
  });
}

test("open never quits the app and needs a connection", () => {
  for (const running of [false, true]) {
    const current = { ...app, connected: true, running };
    assert.equal(desktopAction("open", current, false), "/open");
  }
  const disconnected = { ...app, connected: false, running: false };
  assert.equal(desktopAction("open", disconnected, false), "changed");
});

test("nothing happens for a missing app or a remote browser", () => {
  const current = { ...app, connected: true };
  assert.equal(
    desktopAction("open", { ...current, installed: false }, false),
    null,
  );
  assert.equal(
    desktopAction("open", { ...current, local: false }, false),
    null,
  );
});
