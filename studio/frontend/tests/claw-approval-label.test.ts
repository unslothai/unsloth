// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const read = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");

test("every settled approval has a label in the locale", () => {
  const item = read("features/claw/chat/claw-approval-item.tsx");
  const places = item.match(/approval\.by === "telegram" \? "(\w+)" : "(\w+)"/)?.slice(1) ?? [];
  const labels = read("i18n/locales/en.ts").match(/allowedStudio:[^}]*/)?.[0] ?? "";
  assert.equal(places.length, 2);
  for (const place of places)
    for (const verb of ["allowed", "denied"]) assert.ok(labels.includes(`${verb}${place}:`), verb + place);
});
