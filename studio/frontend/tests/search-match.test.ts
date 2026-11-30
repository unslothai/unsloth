// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  compactSearchTerms,
  compactSearchText,
  createHaystackCache,
  foldSearchText,
  haystackHasTerms,
  matchesSearch,
  searchTerms,
} from "../src/lib/search-match.ts";

test("folding ignores case, accents and full-width forms", () => {
  assert.equal(foldSearchText("Résumé ÉLÈVE"), "resume eleve");
  assert.equal(foldSearchText("ｑｗｅｎ"), "qwen");
  assert.equal(foldSearchText("Buenos días"), "buenos dias");
});

test("words match in any order, across fields", () => {
  const terms = searchTerms("  report WEEKLY ");
  assert.deepEqual(terms, ["report", "weekly"]);
  assert.ok(matchesSearch(terms, "Weekly report"));
  assert.ok(
    matchesSearch(
      searchTerms("unsloth github"),
      "Unsloth Studio · GitHub",
      "https://github.com",
    ),
  );
  assert.ok(matchesSearch(searchTerms("cafe"), null, "Café notes"));
  assert.ok(!matchesSearch(searchTerms("weekly zzz"), "Weekly report"));
  assert.ok(matchesSearch([], "anything"));
});

test("compact matching ignores separators inside model names", () => {
  const haystack = compactSearchText("unsloth/Qwen3-4B-Instruct-GGUF");
  assert.ok(haystackHasTerms(haystack, compactSearchTerms("qwen 4b")));
  assert.ok(haystackHasTerms(haystack, compactSearchTerms("4b qwen3")));
  assert.ok(
    haystackHasTerms(
      compactSearchText("Llama-3.1-8B"),
      compactSearchTerms("llama3.1 8b"),
    ),
  );
  assert.ok(
    haystackHasTerms(compactSearchText("GPT-4o"), compactSearchTerms("gpt4o")),
  );
  assert.deepEqual(compactSearchTerms(" - "), []);
});

test("the haystack cache folds each item once", () => {
  let calls = 0;
  const haystack = createHaystackCache((item: { title: string }) => {
    calls += 1;
    return [item.title];
  });
  const item = { title: "Café" };
  assert.equal(haystack(item), "cafe");
  assert.equal(haystack(item), "cafe");
  assert.equal(calls, 1);
});
