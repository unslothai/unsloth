// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { addressSuggestions, splitMatches } = await import("../src/features/browser/address-suggestions.ts");

type Sources = Parameters<typeof addressSuggestions>[1];
const suggest = (query: string, sources: Partial<Sources> = {}) =>
  addressSuggestions(query, { tabs: [], bookmarks: [], history: [], engine: "duckduckgo", ...sources }).map((item) => `${item.kind}:${item.url}`);
const page = (url: string, title: string) => ({ url, title });

test("tabs, then the search or address, then saved and visited pages, each address once", () => {
  const sources = {
    tabs: [{ ...page("https://hf.co/unsloth", "Unsloth"), id: "t1", icon: null }],
    bookmarks: [page("https://unsloth.ai/blog", "Blog")],
    history: [page("https://unsloth.ai/", "Unsloth"), page("https://hf.co/unsloth", "Unsloth"), page("https://other.example/", "Other")],
  };
  const search = "search:https://html.duckduckgo.com/html/?q=unsl";
  assert.deepEqual(suggest("unsl", sources), ["tab:https://hf.co/unsloth", search, "page:https://unsloth.ai/", "page:https://unsloth.ai/blog"]);
  assert.deepEqual(suggest("unsloth other", sources).slice(1), []);
  assert.deepEqual(suggest("unsloth.ai/docs"), ["go:https://unsloth.ai/docs"]);
  assert.deepEqual(suggest("   ", sources), []);
});

test("a known page typed by its address is one row, opening what Enter opens", () => {
  const history = [page("https://example.com/", "Example"), page("http://www.example.com", "Example")];
  assert.deepEqual(suggest("example.com", { history }), ["page:https://example.com"]);
});

test("matches split out for bolding, regex characters taken literally", () => {
  assert.deepEqual(splitMatches("Unsloth - unsloth.ai", "unsl"), ["", "Unsl", "oth - ", "unsl", "oth.ai"]);
  assert.deepEqual(splitMatches("a+b (c)", "+b ("), ["a", "+b", " ", "(", "c)"]);
});
