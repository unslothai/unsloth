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

test("the update popup names the engine only when one was in flight at the click", () => {
  const popup = readSrc("components/tauri/update-popup.tsx");
  assert.match(popup, /withEngines\?: boolean/);
  assert.match(popup, /withEngines = false/);
  assert.match(
    popup,
    /withEngines\s*\?\s*t\("desktopUpdate\.updatingUnslothAndBackend"\)?\s*:\s*t\("desktopUpdate\.installing"/,
  );
  assert.equal(en.desktopUpdate.updatingUnslothAndBackend, "Updating Unsloth and backend");
  assert.equal(en.desktopUpdate.installing, "Installing update");
});

test("the banner reports when its engine update is applying", () => {
  const banner = readSrc("components/llama-update-banner.tsx");
  assert.match(banner, /trackEngineUpdate\(trackerId, applying\)/);
});
