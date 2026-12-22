// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { addressSuggestions, splitMatches } = await import("../src/features/browser/address-suggestions.ts");

const base = { tabs: [], bookmarks: [], history: [], engine: "duckduckgo" as const };

test("open tabs come first, then the typed search, then saved and visited pages, each address once", () => {
  const got = addressSuggestions("unsl", {
    ...base,
    tabs: [{ id: "t1", title: "unsloth (Unsloth)", url: "https://huggingface.co/unsloth", icon: null }],
    bookmarks: [{ url: "https://unsloth.ai/blog", title: "Blog" }],
    history: [
      { url: "https://unsloth.ai/", title: "Unsloth - Run and Train Models Locally", visitedAt: 2 },
      { url: "https://huggingface.co/unsloth", title: "unsloth (Unsloth)", visitedAt: 3 },
      { url: "https://example.com/", title: "Nothing here", visitedAt: 4 },
    ],
  });
  assert.deepEqual(
    got.map((item) => (item.kind === "tab" ? `tab:${item.tabId}` : item.kind === "search" ? `search:${item.query}` : `${item.kind}:${item.url}`)),
    ["tab:t1", "search:unsl", "page:https://unsloth.ai/", "page:https://unsloth.ai/blog"],
  );
});

test("an address offers to open it rather than to search for it", () => {
  const [first] = addressSuggestions("unsloth.ai/docs", base);
  assert.deepEqual(first, { kind: "go", url: "https://unsloth.ai/docs" });
});

test("every word must match, and nothing is offered for blank input", () => {
  assert.deepEqual(addressSuggestions("   ", base), []);
  const got = addressSuggestions("unsloth github", {
    ...base,
    history: [
      { url: "https://github.com/unslothai/unsloth", title: "GitHub - unslothai/unsloth" },
      { url: "https://unsloth.ai/", title: "Unsloth" },
    ],
  });
  assert.deepEqual(got.filter((item) => item.kind === "page").map((item) => item.url), ["https://github.com/unslothai/unsloth"]);
});

test("matches split out for bolding, regex characters taken literally", () => {
  assert.deepEqual(splitMatches("Unsloth - unsloth.ai", "unsl"), ["", "Unsl", "oth - ", "unsl", "oth.ai"]);
  assert.deepEqual(splitMatches("a+b (c)", "+b ("), ["a", "+b", " ", "(", "c)"]);
});

test("a known page typed by its address is one row, with its name and the address Enter opens", () => {
  const got = addressSuggestions("example.com", {
    ...base,
    history: [
      { url: "https://example.com/", title: "Example Domain", visitedAt: 2 },
      { url: "http://www.example.com", title: "Example Domain", visitedAt: 1 },
    ],
  });
  assert.deepEqual(got, [{ kind: "page", title: "Example Domain", url: "https://example.com" }]);
});
