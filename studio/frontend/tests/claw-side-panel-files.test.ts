// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const read = (path: string) => readFileSync(new URL(`../src/features/claw/${path}`, import.meta.url), "utf8");

test("the agent's files open in the side panel, never from the HTTP cache", () => {
  const files = read("file-download.ts");
  assert.match(files, /authFetch\(url, \{ cache: "no-store" \}\)/);
  assert.match(files, /if \(!filesOpenInPanel\(\)\) \{\s*if \(!\(await downloadClawFile/);
  assert.match(files, /openFileInBrowser\(\{ blob, name, contentType: type, key: `claw:\$\{url\}` \}\)/);
  assert.equal(read("chat/message-parts.tsx").match(/void openClawFile\(url, name, mime\)/g)?.length, 1);
  assert.match(read("memory/made-files.tsx"), /void openClawFile\([^)]*\), file\.name, file\.mime\)/);
});

test("beside the side panel the summary is a popup and the saved choice is left alone", () => {
  const panel = read("chat/claw-side-panel.tsx");
  assert.match(panel, /pops \? popupOpen : panelOpen \|\| pane !== "chat"/);
  assert.match(panel, /if \(pops\) useClawStore\.setState\(\{ summaryPopup: false \}\);\s*else setClawPanelOpen\(false\);/);
  assert.match(panel, /if \(!useClawStore\.getState\(\)\.summaryPopup\) setClawPanelOpen\(true\);/);
  assert.match(panel, /mobile \? state\.phonePanelOpen : state\.panelOpen/);
  assert.match(panel, /if \(isMobileViewport\(\)\) \{\s*useClawStore\.setState\(\{ phonePanelOpen: open \}\);\s*return;/);
  assert.match(read("chat/claw-header.tsx"), /\{shown && !popup \? null : <SummaryToggle \/>\}/);
});
