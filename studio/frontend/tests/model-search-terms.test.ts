// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Model pickers match every query word in any order, ignoring separators and accents.

import assert from "node:assert/strict";
import test from "node:test";

import {
  DEVICE_TAB,
  filterRows,
  type PickerRow,
} from "../src/components/assistant-ui/composer-model-picker/picker-model.ts";
import {
  inventoryRowMatches,
  tokenizeQuery,
} from "../src/features/hub/lib/inventory-search.ts";
import { matchTokens } from "../src/features/hub/lib/search-text.ts";
import { pickerSearchMatches } from "../src/features/model-picker/components/model-selector/recommended-fit.ts";
import type { CachedInventoryRow } from "../src/features/hub/types.ts";

const QWEN = "unsloth/Qwen3-4B-Instruct-2507-GGUF";
const LLAMA = "unsloth/Llama-3.1-8B-Instruct";

test("the model picker matches each word on its own", () => {
  for (const query of [
    "qwen 4b",
    "4b qwen",
    "QWEN3 4b",
    "qwen3-4b",
    "unsloth/qwen3",
  ]) {
    assert.equal(pickerSearchMatches(QWEN, [QWEN], null, query), true, query);
  }
  assert.equal(
    pickerSearchMatches(LLAMA, [LLAMA], "Llama 3.1 8B", "llama3.1 8b"),
    true,
  );
  assert.equal(
    pickerSearchMatches(LLAMA, [LLAMA], null, "8b instruct llama"),
    true,
  );
  assert.equal(pickerSearchMatches(QWEN, [QWEN], null, "qwen 8b"), false);
  assert.equal(pickerSearchMatches(QWEN, [QWEN], null, "   "), true);
});

test("the composer picker matches label, id and provider words in any order", () => {
  const row = (
    key: string,
    id: string,
    label: string,
    providerName?: string,
  ): PickerRow => ({
    key,
    id,
    label,
    tab: DEVICE_TAB,
    kind: "local",
    providerName,
  });
  const rows = [
    row("llama", LLAMA, "Llama-3.1-8B-Instruct"),
    row("qwen", QWEN, "Qwen3-4B"),
    row("gpt", "external::p::gpt-4o", "GPT-4o", "OpenAI"),
  ];
  const keys = (query: string) =>
    filterRows(rows, DEVICE_TAB, query, () => false).map((r) => r.key);
  assert.deepEqual(keys("llama3.1 8b"), ["llama"]);
  assert.deepEqual(keys("qwen 4b"), ["qwen"]);
  assert.deepEqual(keys("4b qwen"), ["qwen"]);
  assert.deepEqual(keys("gpt4o"), ["gpt"]);
  assert.deepEqual(keys("openai gpt"), ["gpt"]);
  assert.deepEqual(keys("qwen 8b"), []);
  assert.deepEqual(
    filterRows(
      rows,
      DEVICE_TAB,
      "nothing",
      () => false,
      (r) => r.key === "qwen",
    ).map((r) => r.key),
    ["qwen"],
  );
});

test("hub search folds accents and width as well as separators", () => {
  assert.deepEqual(tokenizeQuery("  Qwen3-4B  ｑｗｅｎ café "), [
    "qwen34b",
    "qwen",
    "cafe",
  ]);
  assert.equal(matchTokens("Café-Model 4B", tokenizeQuery("4b cafe")), true);
  const cached = {
    kind: "cache",
    repoId: QWEN,
    modelFormat: "gguf",
    tags: [],
  } as unknown as CachedInventoryRow;
  assert.equal(inventoryRowMatches(cached, tokenizeQuery("4b qwen")), true);
  assert.equal(inventoryRowMatches(cached, tokenizeQuery("qwen 8b")), false);
});
