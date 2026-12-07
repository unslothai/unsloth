// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const MULTI = readSrc("features/settings/api/multi-model.ts");
const MEMORY = readSrc("features/settings/components/model-memory-section.tsx");
const SWITCH = readSrc("features/settings/components/model-auto-switch-section.tsx");

test("allowing several models turns on both request switches and nothing else", () => {
  const body = MULTI.slice(MULTI.indexOf("export async function enableSwitchingForMultiModel"));
  assert.match(body, /current\.enabled && current\.mediaAutoSwitchModel\) return/);
  assert.match(body, /enabled: true,\s*mediaAutoSwitchModel: true,/);
  // Downloading models and the idle timers stay the user's call.
  assert.doesNotMatch(body, /autoDownloadModel|autoUnloadIdleSeconds|mediaAutoUnloadIdleSeconds/);
});

test("the Settings dropdown does it only when it goes from off to on", () => {
  assert.match(
    MEMORY,
    /if \(!wasKeeping && keepsModelsLoaded\(saved\)\) \{\s*void enableSwitchingForMultiModel\(\)/,
  );
});

test("the compact copy keeps Switch model, Download, Idle and the image and video switch", () => {
  for (const key of ["enable", "autoDownload", "idleUnload", "mediaEnable"]) {
    assert.ok(SWITCH.includes(`modelAutoSwitch.${key}"`), key);
  }
  assert.match(SWITCH, /hideHeading=\{compact\}/);
});

test("the API screens show settings rows compactly and Cloudflare without Start automatically", () => {
  const row = readSrc("features/settings/components/settings-row.tsx");
  assert.match(row, /export const CompactRowsContext = createContext\(false\)/);
  assert.match(row, /compact && typeof description === "string" \? description : undefined/);
  const panel = readSrc("features/api-monitor/components/multi-model-panel.tsx");
  assert.match(panel, /<CompactRowsContext\.Provider value=\{true\}>/);
  const remote = readSrc("features/settings/components/remote-access-section.tsx");
  // One line: title, state and the button; password and Start automatically stay on Remote & LAN.
  assert.match(remote, /inline = false/);
  assert.match(remote, /if \(inline\) \{/);
  // Remote & LAN keeps it: only the API screens pass false.
  assert.doesNotMatch(readSrc("features/settings/tabs/remote-lan-tab.tsx"), /inline/);
});
