// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const chatPage = readSrc("features/chat/chat-page.tsx");

test("voice mode going off releases the speech detector and the decision model", () => {
  assert.match(
    chatPage,
    /function releaseVoiceModels\(\): void \{\s*void unloadVadModel\(\);\s*useChatRuntimeStore\.getState\(\)\.setVadSlotLoaded\(false\);\s*void releaseVoiceDecision\(\);/,
  );
  assert.match(chatPage, /if \(was !== "off"\) releaseVoiceModels\(\);/);
});

test("the decision release goes to the account-scoped backend route", () => {
  const client = readSrc("features/chat/voice/voice-decide-model.ts");
  assert.match(
    client,
    /export async function releaseVoiceDecision\(\): Promise<void> \{\s*const headers = voiceSessionHeaders\(\);\s*voiceSession = crypto\.randomUUID\(\);\s*await authFetch\(`\$\{URL\}\/release`, \{ method: "POST", headers \}\)/,
  );
});

test("decision requests carry the voice session a release ends", () => {
  const models = readSrc("features/chat/voice/voice-models-client.ts");
  const sends = models.match(/\.\.\.voiceSessionHeaders\(\)/g) ?? [];
  // The post() helper behind judge, filler and interject, and the turn-model warm-up.
  assert.equal(sends.length, 2);
});

test("leaving Chat with voice mode on releases the speech detector too", () => {
  assert.match(
    chatPage,
    /voiceSlot\.close\(\);\s*if \(prevVoiceModeRef\.current !== "off"\) \{\s*releaseVoiceModels\(\);/,
  );
});
