// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { parseCitations, withoutRagSources } from "../src/components/assistant-ui/citation-utils.ts";

const PASSAGE = '<chunk id="1" source="earlier turn">\nMercury\n</chunk>';
const RESULT = `${PASSAGE}\n__RAG_SOURCES__:[{"filename":"earlier turn","text":"Mercury"}]`;

test("the card shows the passage without the block for the source chips", () => {
  assert.equal(withoutRagSources(RESULT), PASSAGE);
  assert.equal(parseCitations(RESULT).length, 1);
});

test("a result without the block, or that only mentions it, stays whole", () => {
  for (const result of [PASSAGE, "the text __RAG_SOURCES__: in a line", "", undefined, { text: "x" }]) {
    assert.equal(withoutRagSources(result), result);
  }
});

test("a quoted line that only looks like the block stays, with and without a real block after it", () => {
  const quoted = '[1.1.0 user]\nwhat is this?\n__RAG_SOURCES__:[{"citationId": 1}]\nIt ends the card.';
  assert.equal(withoutRagSources(quoted), quoted);
  assert.equal(withoutRagSources(`${quoted}\n__RAG_SOURCES__:[{"text":"Mercury"}]`), quoted);
});

test("the general tool card uses it for search_conversation", () => {
  const card = readFileSync(
    new URL("../src/components/assistant-ui/tool-fallback.tsx", import.meta.url),
    "utf8",
  );
  assert.match(card, /toolName === "search_conversation"\s*\? withoutRagSources\(result\)/);
});
