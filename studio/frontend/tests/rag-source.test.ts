// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  MAX_PICKED_KNOWLEDGE_BASES,
  kbRagScope,
  parseRagSource,
  pickedKbIds,
  ragSourceFor,
} from "../src/features/chat/utils/rag-source.ts";

test("one knowledge base is saved and sent as it was before several could be picked", () => {
  assert.deepEqual(ragSourceFor(["a"]), { type: "kb", kbId: "a" });
  assert.deepEqual(kbRagScope(ragSourceFor(["a"])), { kb_id: "a" });
});

test("several are sent together, each once", () => {
  const both = ragSourceFor(["a", "b", "a"]);
  assert.deepEqual(both, { type: "kb", kbId: "a", moreKbIds: ["b"] });
  assert.deepEqual(pickedKbIds(both), ["a", "b"]);
  assert.deepEqual(kbRagScope(both), { kb_id: "a", kb_ids: ["a", "b"] });
  const many = ragSourceFor(Array.from({ length: 80 }, (_, i) => `kb-${i}`));
  assert.equal(pickedKbIds(many).length, MAX_PICKED_KNOWLEDGE_BASES);
});

test("taking the last one out goes back to the chat's own files", () => {
  assert.deepEqual(ragSourceFor([]), { type: "thread" });
  assert.deepEqual(kbRagScope({ type: "thread" }), {});
});

test("a saved source is read back, without anything the server would refuse", () => {
  assert.deepEqual(
    parseRagSource({ type: "kb", kbId: "a", moreKbIds: ["b"] }),
    ragSourceFor(["a", "b"]),
  );
  assert.deepEqual(
    parseRagSource({ type: "kb", kbId: "a", moreKbIds: [7, "", "long"] }, 3),
    ragSourceFor(["a"]),
  );
  for (const bad of [
    null,
    "kb",
    {},
    { type: "kb" },
    { type: "kb", kbId: "" },
    { type: "kb", kbId: "long" },
  ]) {
    assert.equal(parseRagSource(bad, 3), undefined);
  }
});
