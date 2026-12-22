// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { type ShownPaste, dropRedo, recordShownPaste, stepShownPaste } from "../src/features/chat/utils/show-paste.ts";

test("undo turns a shown paste back into its card, and redo shows it again", () => {
  let attached = false;
  const card = {
    attached: () => attached,
    restore: () => void (attached = true),
    remove: () => void (attached = false),
  };
  const paste: ShownPaste = { before: "a", after: "a\n\nb", undone: false, card };
  const step = (command: "undo" | "redo", value: string) => stepShownPaste([paste], command, value);

  assert.equal(step("undo", "a\n\nb!"), null);
  assert.equal(step("redo", "a"), null);
  assert.deepEqual([step("undo", "a\n\nb"), attached], ["a", true]);
  assert.deepEqual([step("redo", "a"), attached], ["a\n\nb", false]);
  step("undo", "a\n\nb");
  attached = false;
  assert.equal(step("redo", "a"), null);
});

test("redo shows only the paste undone last, and nothing once the user types", () => {
  const paste = (after: string, before = ""): ShownPaste => ({
    before,
    after,
    undone: false,
    card: { attached: () => true, restore: () => {}, remove: () => {} },
  });
  const pastes: ShownPaste[] = [];
  for (const text of ["A", "B"]) {
    recordShownPaste(pastes, paste(text));
    assert.equal(stepShownPaste(pastes, "undo", text), "");
  }
  assert.equal(stepShownPaste(pastes, "redo", ""), "B");

  stepShownPaste(pastes, "undo", "B");
  dropRedo(pastes);
  assert.equal(stepShownPaste(pastes, "redo", ""), null);

  // Two that leave the same text: the newer is undone.
  recordShownPaste(pastes, paste("a\n\nb"));
  recordShownPaste(pastes, paste("a\n\nb", "a"));
  assert.equal(stepShownPaste(pastes, "undo", "a\n\nb"), "a");
});
