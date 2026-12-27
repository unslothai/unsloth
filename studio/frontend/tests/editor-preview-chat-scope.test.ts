// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { editorPreviewScope } from "../src/features/chat/editor-preview/chat-scope.ts";

for (const nonce of [undefined, "new-chat"]) {
  test(`pairing survives the first save and opening the saved row (draft ${nonce})`, () => {
    const blank = editorPreviewScope(null, nonce, null, false);
    const saved = editorPreviewScope(blank, nonce, "a", false);
    const selected = editorPreviewScope(saved, undefined, "a", true);
    assert.equal(saved.key, blank.key);
    assert.equal(selected.key, blank.key);
    assert.equal(selected.threadId, "a");
    assert.notEqual(editorPreviewScope(selected, undefined, "b", true).key, selected.key);
    assert.notEqual(editorPreviewScope(selected, "another-chat", null, false).key, selected.key);
    assert.notEqual(editorPreviewScope(blank, undefined, "b", true).key, blank.key);
  });
}

test("starting a second blank chat releases the previous draft's editor", () => {
  const first = editorPreviewScope(null, "first", null, false);
  const second = editorPreviewScope(first, "second", null, false);
  assert.notEqual(second.key, first.key);
  const implicit = editorPreviewScope(second, undefined, null, false);
  assert.notEqual(implicit.key, second.key);
});
