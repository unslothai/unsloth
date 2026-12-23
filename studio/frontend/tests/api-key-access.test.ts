// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { en } from "../src/i18n/locales/en.ts";
import { readSrc } from "./helpers/kit.ts";

const TAB = readSrc("features/settings/tabs/api-keys-tab.tsx");
const FORM = readSrc("features/settings/components/create-key-form.tsx");
const REVEAL = readSrc("features/settings/components/key-reveal-card.tsx");
const KEYS_API = readSrc("features/settings/api/api-keys.ts");
const ROW = readSrc("features/settings/components/api-key-row.tsx");

test("the create form is unchanged: every new key starts as full access", () => {
  assert.doesNotMatch(FORM, /ApiKeyAccess|accessInference/);
  assert.match(FORM, /createApiKey\(name\.trim\(\) \|\| defaultName, expiry\)/);
  assert.match(KEYS_API, /access: ApiKeyAccess = "full"/);
});

test("the access toggle sits beside the copy-now note and updates the shown key", () => {
  assert.match(
    REVEAL,
    /settings\.apiKeys\.copyNow"\)\}\s*<\/p>\s*<div[^>]*>\s*\{access && onAccessChange \?/,
  );
  assert.match(TAB, /changeAccess\(revealedKey, access\)/);
  assert.match(TAB, /updateApiKeyAccess\(key\.id, access\)/);
  assert.match(KEYS_API, /method: "PATCH"/);
});

test("regenerating a key keeps its access", () => {
  assert.match(TAB, /expiryDays\(revokeTarget\),\s*revokeTarget\.access,/);
  // Any restricted access is sent, or the server would mint a full access key.
  assert.match(KEYS_API, /access === "full" \? \{\} : \{ access \}/);
});

test("an inference key is labelled Inference in the list", () => {
  assert.match(ROW, /inferenceOnly = \(apiKey\.access \?\? "full"\) !== "full"/);
  assert.match(ROW, /settings\.apiKeys\.accessInferenceBadge/);
  assert.equal(en.settings.apiKeys.accessInferenceBadge, "Inference");
});

test("model switching is opt-in, and only offered for an inference key", () => {
  assert.match(REVEAL, /access && access !== "full" && onAccessChange \?/);
  assert.match(REVEAL, /checked=\{access === "inference_switch"\}/);
  assert.match(ROW, /\{inferenceOnly && \(\s*<DropdownMenuItem/);
  assert.match(ROW, /switchesModels \? "inference" : "inference_switch"/);
});
