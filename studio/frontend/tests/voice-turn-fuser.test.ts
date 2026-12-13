// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { fuseTurn } from "../src/features/chat/voice/turn-fuser.ts";

test("a turn is confirmed only when the audio ended and the judge clears the bar", () => {
  assert.equal(fuseTurn({ pText: 0.9, audioFinished: true }, 0.65), "confirmed");
  assert.equal(fuseTurn({ pText: 0.65, audioFinished: true }, 0.65), "confirmed");
  assert.equal(fuseTurn({ pText: 0.64, audioFinished: true }, 0.65), "unconfirmed");
  assert.equal(fuseTurn({ pText: 0.99, audioFinished: false }, 0.65), "unconfirmed");
});

test("with no judge score the audio decides alone", () => {
  assert.equal(fuseTurn({ pText: null, audioFinished: true }, 0.65), "confirmed");
  assert.equal(fuseTurn({ pText: null, audioFinished: false }, 0.65), "unconfirmed");
});

test("the judge bar is the user's setting", () => {
  assert.equal(fuseTurn({ pText: 0.5, audioFinished: true }, 0.4), "confirmed");
});
