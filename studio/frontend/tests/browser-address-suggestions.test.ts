// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { addressSuggestions, untypedSuggestions } = await import("../src/features/browser/address-suggestions.ts");

type Sources = Parameters<typeof addressSuggestions>[1];
const none = { tabs: [], bookmarks: [], history: [] };
const page = (url: string, visitedAt = 0) => ({ url: `https://${url}`, title: url, visitedAt });
const tab = (url: string) => ({ ...page(url), id: "t1", icon: null });
const list = (items: { kind: string; url: string }[]) => items.map(({ kind, url }) => `${kind}:${url.replace("https://", "")}`);
const suggest = (query: string, sources: Partial<Sources> = {}) => list(addressSuggestions(query, { ...none, engine: "duckduckgo", ...sources }));

test("tabs, then the search or address, then saved and visited pages, each address once", () => {
  const sources = { tabs: [tab("hf.co/unsloth")], bookmarks: [{ ...page("unsloth.ai/blog"), title: "Blog" }], history: [{ ...page("unsloth.ai/"), title: "Unsloth" }, page("hf.co/unsloth"), page("other.example/")] };
  assert.deepEqual(suggest("unsl", sources), ["tab:hf.co/unsloth", "search:html.duckduckgo.com/html/?q=unsl", "page:unsloth.ai/", "page:unsloth.ai/blog"]);
  assert.deepEqual([suggest("unsloth.ai/docs"), suggest("   ", sources)], [["go:unsloth.ai/docs"], []]);
  const history = ["https://example.com/", "http://www.example.com"].map((url) => ({ url, title: "Example" }));
  assert.deepEqual(suggest("example.com", { history }), ["page:example.com"]);
});

test("before typing: open tabs, the latest pages, then bookmarks, without the page on screen or repeats", () => {
  const history = [page("old.test/", 1), page("here.test/", 4), page("new.test/", 3), page("tab.test/", 2)];
  assert.deepEqual(
    list(untypedSuggestions({ tabs: [tab("tab.test/")], history, bookmarks: [page("saved.test/"), page("old.test/")], current: "https://www.here.test" })),
    ["tab:tab.test/", "page:new.test/", "page:old.test/", "page:saved.test/"],
  );
});
