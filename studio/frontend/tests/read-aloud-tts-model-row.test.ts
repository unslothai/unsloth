// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";
import { readAudioWorkspaceSource } from "./helpers/audio-workspace.ts";

const source = readSrc("features/settings/tabs/voice-tab.tsx");
const en = readSrc("i18n/locales/en.ts");
const audioSource = readAudioWorkspaceSource();

test("the studio TTS row offers the Audio page it tells the user to use", () => {
  // Settings is a modal; close it or Audio opens behind.
  assert.match(
    source,
    /label=\{t\("settings\.voice\.readAloud\.modelLabel"\)\}[\s\S]*?useSettingsDialogStore\.getState\(\)\.closeDialog\(\);[\s\S]{0,200}?void navigate\(\{\s*to: "\/audio",/,
  );
  assert.match(source, /t\("settings\.voice\.readAloud\.openAudioAction"\)/);
  assert.match(en, /openAudioAction: "Open Audio",/);
});

test("the row lands on the TTS selector, not the mode Audio was left in", () => {
  // AudioPage stays mounted, so plain /audio may show the wrong mode.
  assert.match(
    source,
    /to: "\/audio",\s*search: \{ task: "text-to-speech" \},/,
  );
  assert.match(
    audioSource,
    /const urlWorkflow = audioRouteIntent\(routeSearch\);[\s\S]*?audioWorkflowUrlAction\(\{\s*urlWorkflow,/,
  );
  assert.match(
    audioSource,
    /if \(!openAddress\(action\.workflow, undefined, asLeft\)\) return;\s*lastSyncedWorkflow\.current = action\.workflow;[\s\S]{0,120}?void navigateSelf\(\{\s*to: "\/audio",\s*search: \{ workflow: action\.workflow \},\s*replace: true,\s*\}\);/,
  );
  assert.match(audioSource, /\}, \[\s*active,\s*busy,/);
});

test("custom TTS explains the strict voice default", () => {
  assert.match(
    en,
    /customVoiceDescription: "Voice name the endpoint expects; defaults to alloy",/,
  );
  assert.doesNotMatch(en, /customVoiceDescription: .*optional/i);
});

test("a studio preview shows the generate wait instead of an idle button", () => {
  assert.match(
    source,
    /markPreviewing\(true\);\s*setPreparingPreview\(true\);\s*try \{\s*const generate =[\s\S]*?const url = await generate\(/,
  );
  assert.match(
    source,
    /if \(controller\.signal\.aborted\) \{\s*releaseTtsAudioUrl\(url\);\s*return;\s*\}\s*setPreparingPreview\(false\);/,
  );
  assert.match(
    source,
    /previewingRef\.current = value;\s*setPreviewing\(value\);[\s\S]*?if \(!value\) setPreparingPreview\(false\);/,
  );
  assert.match(
    source,
    /\{preparingPreview \? \([\s\S]*?<Spinner[\s\S]*?preparingAction"\)\}[\s\S]*?\) : previewing \? \(/,
  );
  assert.match(en, /preparingAction: "Generating…",/);
});
