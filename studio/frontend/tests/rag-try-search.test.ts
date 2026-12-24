// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { TriedSearch } from "../src/features/rag/types/rag.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { searchSummary } = loadWithStubs<
  typeof import("../src/features/rag/components/try-search.tsx")
>(
  new URL("../src/features/rag/components/try-search.tsx", import.meta.url),
  Object.fromEntries(
    [
      "react",
      "react/jsx-runtime",
      "@/components/assistant-ui/citation-refs",
      "@/components/ui/badge",
      "@/components/ui/button",
      "@/components/ui/input",
      "@/components/ui/spinner",
      "@/features/chat/stores/chat-runtime-store",
      "@/lib/utils",
      "../api/rag-api",
      "./rag-document-trigger",
    ].map((name) => [name, {}]),
  ),
);

const found = (
  used: boolean[],
  clearsCutoff: boolean,
  bestMatch: number | null = 0.62,
) =>
  ({
    results: used.map((u) => ({ used: u })),
    clearsCutoff,
    bestMatch,
  }) as unknown as TriedSearch;

test("a tried search says what chat would do with it", () => {
  const say = (search: TriedSearch, auto = "auto") =>
    searchSummary(search, 0.7, auto);
  assert.equal(
    say(found([true, true, false], true, 0.8)),
    "Chat would read the 2 passages marked below.",
  );
  assert.equal(
    say(found([true, false], false)),
    "No close match. The best is 62% and the cut-off is 70%. Chat would still read the 1 passage marked below, as this knowledge base is picked.",
  );
  assert.equal(
    say(found([false], false)),
    "No close match. The best is 62% and the cut-off is 70%. Chat would answer without these files.",
  );
  assert.equal(say(found([], false)), "No passage matches this question.");
  assert.match(say(found([true], true), "off"), /^Auto-retrieve is off in Chat/);
});
