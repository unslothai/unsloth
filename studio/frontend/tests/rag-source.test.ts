// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  kbRagScope,
  parseRagSource,
  ragSourceFor,
} from "../src/features/chat/utils/rag-source.ts";

test("one picked knowledge base is saved and sent as before; several go together, each once", () => {
  assert.deepEqual(ragSourceFor([]), { type: "thread" });
  assert.deepEqual(ragSourceFor(["a"]), { type: "kb", kbId: "a" });
  assert.deepEqual(kbRagScope(ragSourceFor(["a"])), { kb_id: "a" });
  assert.deepEqual(kbRagScope(ragSourceFor(["a", "b", "a"])), {
    kb_id: "a",
    kb_ids: ["a", "b"],
  });
});

test("a saved source is read back without anything the server would refuse", () => {
  assert.deepEqual(
    parseRagSource({ type: "kb", kbId: "a", moreKbIds: ["b", 7, "long"] }, 3),
    ragSourceFor(["a", "b"]),
  );
  assert.equal(parseRagSource({ type: "kb", kbId: "long" }, 3), undefined);
});
