// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  engineUpdateInFlight,
  trackEngineUpdate,
} from "../src/lib/desktop-update-activity.ts";
import { en } from "../src/i18n/locales/en.ts";
import { readSrc } from "./helpers/kit.ts";

test("no engine update is in flight until a hook reports one", () => {
  assert.equal(engineUpdateInFlight(), false);
});

test("an engine update stays in flight until every owner that reported one clears it", () => {
  trackEngineUpdate("a", true);
  trackEngineUpdate("b", true);
  assert.equal(engineUpdateInFlight(), true);
  trackEngineUpdate("a", false);
  assert.equal(engineUpdateInFlight(), true);
  trackEngineUpdate("b", false);
  assert.equal(engineUpdateInFlight(), false);
});

test("clearing an owner that never reported is harmless", () => {
  trackEngineUpdate("never", false);
  assert.equal(engineUpdateInFlight(), false);
});

test("the update screen names the engine only when one was in flight at the click", () => {
  const screen = readSrc("components/tauri/update-screen.tsx");
  assert.match(screen, /withEngines\?: boolean/);
  assert.match(screen, /withEngines = false/);
  assert.match(
    screen,
    /withEngines\s*\?\s*"desktopUpdate\.updatingUnslothAndBackend"\s*:\s*"desktopUpdate\.updatingBackend"/,
  );
  assert.equal(en.desktopUpdate.updatingUnslothAndBackend, "Updating Unsloth and backend...");
  assert.equal(en.desktopUpdate.updatingBackend, "Updating backend...");
});

test("the app update reads the engine flag once at its first attempt, not on retry", () => {
  const hook = readSrc("hooks/use-tauri-update.ts");
  assert.match(hook, /if \(!retryingRef\.current\) setWithEngines\(engineUpdateInFlight\(\)\)/);
  assert.match(hook, /retryingRef\.current = true;\s*await installUpdate\(\)/);
  const llama = readSrc("hooks/use-llama-update-check.ts");
  assert.match(llama, /trackEngineUpdate\(trackerId, enabled && applying\)/);
});
