// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { matchesTerms, searchTerms } from "../src/features/library/chats/model.ts";
import { createHaystackCache, haystackHasTerms } from "../src/lib/search-match.ts";

const read = (path: string) => readFileSync(new URL(`../src/features/${path}`, import.meta.url), "utf8");

test("chats model matchers delegate to the shared matcher", () => {
  assert.ok(matchesTerms(searchTerms("draft resume"), "Résumé draft.pdf"));
  assert.ok(matchesTerms(searchTerms("ＱＷＥＮ"), "qwen chat"));
  assert.ok(!matchesTerms(searchTerms("draft cover"), "Résumé draft.pdf"));
  assert.ok(matchesTerms(searchTerms("   "), "anything"));
});

test("title and url haystacks match words in any order", () => {
  const haystack = createHaystackCache((item: { title: string; url: string }) => [item.title, item.url]);
  const entry = { title: "Unsloth Studio · GitHub", url: "https://github.com/unslothai/unsloth" };
  assert.ok(haystackHasTerms(haystack(entry), searchTerms("github unsloth")));
  assert.ok(haystackHasTerms(haystack(entry), searchTerms("STUDIO unslothai")));
  assert.ok(!haystackHasTerms(haystack(entry), searchTerms("github gitlab")));
});

test("search boxes use the shared term matcher instead of whole-phrase includes", () => {
  const library = read("library/library-page.tsx");
  assert.match(library, /haystackHasTerms\(nameHaystack\(entry\), terms\)/);
  assert.doesNotMatch(library, /name\.toLowerCase\(\)\.includes\(needle\)/);

  const chats = read("library/chats/chats-library.tsx");
  assert.equal((chats.match(/searchTerms\(query\)/g) ?? []).length, 0);
  assert.equal((chats.match(/searchTerms\(listQuery\)/g) ?? []).length, 3);

  const projects = read("chat/projects-page.tsx");
  assert.match(projects, /matchesSearch\(terms, p\.name, p\.instructions\)/);

  const prompts = read("chat/prompt-storage/prompt-storage-dialog.tsx");
  assert.match(prompts, /createHaystackCache\(\(entry: PromptEntry\) => \[entry\.name, entry\.text\]\)/);
  assert.match(prompts, /createHaystackCache\(\(entry: PromptListEntry\) => \[entry\.name, \.\.\.entry\.items\]\)/);
  assert.match(prompts, /searchTerms\(searchQuery\)/);

  const browser = read("browser/internal-pages.tsx");
  assert.match(browser, /useDeferredValue\(query\)/);
  assert.match(browser, /haystackHasTerms\(titleUrlHaystack\(item\), listTerms\)/);
  assert.match(browser, /haystackHasTerms\(titleUrlHaystack\(bookmark\), terms\)/);
  assert.match(browser, /haystackHasTerms\(downloadHaystack\(item\), terms\)/);
  assert.doesNotMatch(browser, /\.toLowerCase\(\)\.includes\(needle\)/);
});
