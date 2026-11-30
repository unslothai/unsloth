// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { filterEntries } from "../src/features/api-monitor/monitor-snapshot.ts";
import type { ApiMonitorEntry } from "../src/features/chat/types/api.ts";
import {
  type TranslateHistoryEntry,
  searchHistory,
} from "../src/features/translate/translate-history.ts";
import { readSrc } from "./helpers/kit.ts";

const historyEntry = (
  id: string,
  source: string,
  output: string,
): TranslateHistoryEntry => ({
  id,
  at: 1,
  source,
  output,
  target: "es",
  from: null,
  model: null,
});

test("translate history matches every word in any order, ignoring accents", () => {
  const history = [
    historyEntry("a", "Good morning", "Buenos días"),
    historyEntry("b", "Good night", "Buenas noches"),
  ];
  const ids = (query: string) => searchHistory(history, query).map((e) => e.id);
  assert.deepEqual(ids("buenos dias"), ["a"]);
  assert.deepEqual(ids("DÍAS morning"), ["a"]);
  assert.deepEqual(ids("good"), ["a", "b"]);
  assert.deepEqual(ids("good evening"), []);
  assert.deepEqual(ids("   "), ["a", "b"]);
});

test("api monitor search matches words across fields in any order", () => {
  const entries = [
    {
      id: "a",
      status: "completed",
      model: "Qwen3-4B",
      endpoint: "/v1/chat/completions",
      prompt_preview: "Résumé this",
      reply_preview: "ok",
    },
    {
      id: "b",
      status: "completed",
      model: "llama",
      endpoint: "/v1/messages",
      prompt_preview: "hi",
      reply_preview: null,
    },
  ] as unknown as ApiMonitorEntry[];
  const ids = (query: string) =>
    filterEntries(entries, "all", query).map((e) => e.id);
  assert.deepEqual(ids("resume qwen3"), ["a"]);
  assert.deepEqual(ids("messages LLAMA"), ["b"]);
  assert.deepEqual(ids("llama completions"), []);
});

test("search boxes use the shared word matcher", () => {
  for (const file of [
    "features/settings/tabs/keyboard-shortcuts-tab.tsx",
    "features/settings/components/language-select.tsx",
    "features/chat/components/chat-skills-dialog.tsx",
    "features/scheduled-tasks/tasks-page.tsx",
    "features/settings/components/recent-dictations-view.tsx",
    "features/recipe-studio/components/block-sheet.tsx",
    "components/command-palette.tsx",
  ]) {
    assert.match(readSrc(file), /searchTerms\(/, file);
  }
  assert.match(
    readSrc("features/translate/history-list.tsx"),
    /searchHistory\(history, deferredQuery\)/,
  );
  assert.match(
    readSrc("components/command-palette.tsx"),
    /defaultFilter\(value, search, keywords\) \|\| 0\.001/,
  );
});
