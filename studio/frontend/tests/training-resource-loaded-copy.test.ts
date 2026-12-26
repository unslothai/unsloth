// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { resolveTrainingResourceNotice } from "../src/features/training/lib/resource-availability.ts";

const PLAIN = "unsloth/Qwen3-0.6B";
const COPY = "unsloth/Qwen3-0.6B-unsloth-bnb-4bit";

function notice(loadedAs: string | null, complete: string[]) {
  return resolveTrainingResourceNotice({
    kind: "model",
    id: PLAIN,
    isLocal: false,
    knownCached: false,
    localPath: null,
    loadedAs,
    completeSet: new Set(complete.map((id) => id.toLowerCase())),
    partialSet: new Set(),
  });
}

test("no download is announced when the copy the run loads is on disk", () => {
  assert.equal(notice(COPY, [COPY]), null);
});

test("a 16-bit run still announces its download beside the 4-bit copy", () => {
  assert.equal(notice(null, [COPY])?.status, "download");
});

test("nothing on disk is still announced", () => {
  assert.equal(notice(COPY, [])?.status, "download");
});
