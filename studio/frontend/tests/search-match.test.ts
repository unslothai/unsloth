// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  compactHaystackHasTerms,
  compactSearchHaystack,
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

test("only Latin, Greek and Cyrillic accents fold; other scripts keep their marks", () => {
  assert.notEqual(foldSearchText("パス"), foldSearchText("バス"));
  assert.notEqual(foldSearchText("काम"), foldSearchText("कम"));
  assert.equal(foldSearchText("ตั้งค่า"), "ตั้งค่า");
  assert.equal(foldSearchText("한국어").length, 3);
  assert.equal(foldSearchText("İSTANBUL Ёлка"), "istanbul елка");
});

test("model search keeps owner searches and model sizes apart", () => {
  const ids = [
    "unsloth/Qwen3-4B-GGUF",
    "unsloth/Qwen3-14B-GGUF",
    "Qwen/Qwen3-4B",
    "unsloth/Llama-3.1-8B",
  ];
  const find = (query: string) =>
    ids.filter((id) =>
      compactHaystackHasTerms(
        compactSearchHaystack(id),
        compactSearchTerms(query),
      ),
    );
  assert.deepEqual(find("Qwen/"), ["Qwen/Qwen3-4B"]);
  assert.deepEqual(find("qwen3 4b"), [
    "unsloth/Qwen3-4B-GGUF",
    "Qwen/Qwen3-4B",
  ]);
  assert.deepEqual(find("14b"), ["unsloth/Qwen3-14B-GGUF"]);
  assert.deepEqual(find("qwen34b"), ["unsloth/Qwen3-4B-GGUF", "Qwen/Qwen3-4B"]);
  assert.deepEqual(find("llama 3.1 8b"), ["unsloth/Llama-3.1-8B"]);
});

test("decimal model sizes and versions match as whole numbers", () => {
  const ids = [
    "unsloth/Qwen3-0.6B",
    "unsloth/Qwen2.5-1.5B-Instruct",
    "unsloth/Qwen3-14B",
    "unsloth/Llama-3.1-8B",
    "unsloth/Qwen2.5-7B-Instruct",
  ];
  const find = (query: string) =>
    ids.filter((id) =>
      compactHaystackHasTerms(
        compactSearchHaystack(id),
        compactSearchTerms(query),
      ),
    );
  assert.deepEqual(find("0.6b"), ["unsloth/Qwen3-0.6B"]);
  assert.deepEqual(find("qwen2.5 1.5b"), ["unsloth/Qwen2.5-1.5B-Instruct"]);
  // A size typed across its separator matches from the number it starts at.
  assert.ok(find("3-14b").includes("unsloth/Qwen3-14B"));
  assert.deepEqual(find("5b"), []);
  assert.deepEqual(find("2.5-7b"), ["unsloth/Qwen2.5-7B-Instruct"]);
});
