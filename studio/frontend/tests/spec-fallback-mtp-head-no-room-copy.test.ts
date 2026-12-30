// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { enText } from "./helpers/en-text.ts";

import { readSrc } from "./helpers/kit.ts";

const settings = readSrc("features/chat/chat-settings-sheet.tsx");

test("MTP picked by hand without room for its head names a remedy that works", () => {
  const branch = settings.match(
    /case "mtp_head_no_room":[\s\S]*?return translate\("([^"]+)"/,
  );
  assert.ok(branch, "specFallbackMessage has no mtp_head_no_room case");
  const copy = enText(branch[1]);
  assert.match(copy, /context length/i);
  assert.doesNotMatch(copy, /in Settings to force/i);
});
