// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

test("a song's menu sends it back to Music to edit or extend", () => {
  assert.match(
    readSrc("features/audio/components/clip-menu-items.tsx"),
    /<MusicSendToMenuItems clip=\{clip\} \/>/,
  );
  const send = readSrc("features/audio/components/music-send-to.tsx");
  assert.match(send, /pushClipToEdit\(/);
  assert.match(send, /edit: "Change it"/);
  assert.match(send, /extend: "Make it longer"/);
  assert.match(send, /sendActionsFor\(editActions\)/);
  assert.match(send, /clipWorkflow\(clip\) === "music"/);
  assert.match(send, /requestWorkflow\("music"\)/);
});
