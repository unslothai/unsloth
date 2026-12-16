// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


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
import {
  matchTokens,
  modelSearchQuery,
  modelSearchTerms,
  modelSearchTermsFor,
  modelSearchText,
} from "../src/features/hub/lib/search-text.ts";
import {
  compactHaystackHasTerms,
  compactSearchHaystack,
} from "../src/lib/search-match.ts";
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

test("a pasted Hugging Face link or repo:quant finds the downloaded repo", () => {
  const rows: PickerRow[] = [
    { key: "qwen", id: QWEN, label: "Qwen3-4B", tab: DEVICE_TAB, kind: "gguf" },
    { key: "llama", id: LLAMA, label: "Llama", tab: DEVICE_TAB, kind: "local" },
  ];
  const cached = {
    kind: "cache",
    repoId: QWEN,
    modelFormat: "gguf",
    tags: [],
  } as unknown as CachedInventoryRow;
  for (const query of [
    `https://huggingface.co/${QWEN}`,
    `https://www.huggingface.co/${QWEN}/tree/main`,
    `hf.co/${QWEN}`,
    `${QWEN}:UD-Q4_K_XL`,
    `hf.co/${QWEN}:Q4_K_M`,
    ` HTTPS://HF.CO/${QWEN}?show_file_info=x `,
  ]) {
    assert.deepEqual(
      filterRows(rows, DEVICE_TAB, query, () => false).map((r) => r.key),
      ["qwen"],
      query,
    );
    const terms = modelSearchTerms(query, (typed) =>
      inventoryRowMatches(cached, typed),
    );
    assert.equal(inventoryRowMatches(cached, terms), true, query);
  }
  assert.deepEqual(tokenizeQuery("qwen 4b"), ["qwen", "4b"]);
});

test("an exact Ollama hf.co id still finds only that quant", () => {
  const OLLAMA = "hf.co/unsloth/Qwen3-8B-GGUF";
  const rows: PickerRow[] = [
    {
      key: "q4",
      id: `${OLLAMA}:Q4_K_M`,
      label: `${OLLAMA}:Q4_K_M`,
      tab: DEVICE_TAB,
      kind: "local",
    },
    {
      key: "q8",
      id: `${OLLAMA}:Q8_0`,
      label: `${OLLAMA}:Q8_0`,
      tab: DEVICE_TAB,
      kind: "local",
    },
  ];
  for (const query of [`${OLLAMA}:Q8_0`, "unsloth/Qwen3-8B-GGUF:Q8_0"]) {
    assert.deepEqual(
      filterRows(rows, DEVICE_TAB, query, () => false).map((r) => r.key),
      ["q8"],
      query,
    );
  }
  assert.deepEqual(
    filterRows(
      rows,
      DEVICE_TAB,
      "https://huggingface.co/unsloth/Qwen3-8B-GGUF",
      () => false,
    ).map((r) => r.key),
    ["q4", "q8"],
  );
});

test("only a GGUF quant tag is dropped from a pasted repo id", () => {
  for (const [query, id] of [
    [`${QWEN}:UD-Q4_K_XL`, QWEN],
    [`${QWEN}:q4_k_m`, QWEN],
    [`${QWEN}:IQ2_XXS`, QWEN],
    [`${QWEN}:Q8_0`, QWEN],
    [`${QWEN}:BF16`, QWEN],
    [`${QWEN}:MXFP4`, QWEN],
    ["meta-llama/x:free", "meta-llama/x:free"],
    ["library/qwen3:latest", "library/qwen3:latest"],
  ]) {
    assert.equal(modelSearchText(query), id, query);
  }
  const rows: PickerRow[] = [
    {
      key: "free",
      id: "meta-llama/x:free",
      label: "x (free)",
      tab: DEVICE_TAB,
      kind: "external",
    },
    {
      key: "paid",
      id: "meta-llama/x",
      label: "x",
      tab: DEVICE_TAB,
      kind: "external",
    },
  ];
  assert.deepEqual(
    filterRows(rows, DEVICE_TAB, "meta-llama/x:free", () => false).map(
      (r) => r.key,
    ),
    ["free"],
  );
});

test("the media and export model selector lists keep exact ids first", () => {
  const OLLAMA = "hf.co/unsloth/Qwen3-8B-GGUF";
  const ids = [QWEN, LLAMA, `${OLLAMA}:Q4_K_M`, `${OLLAMA}:Q8_0`];
  const pickerList = (query: string) => {
    const q = modelSearchQuery(query, (typed) =>
      ids.some((id) => pickerSearchMatches(id, [id], null, typed)),
    );
    return ids.filter((id) => pickerSearchMatches(id, [id], null, q));
  };
  const repoList = (query: string) => {
    const terms = modelSearchTermsFor(query, ids, (id) =>
      compactSearchHaystack(id),
    );
    return ids.filter((id) =>
      compactHaystackHasTerms(compactSearchHaystack(id), terms),
    );
  };
  for (const list of [pickerList, repoList]) {
    assert.deepEqual(list(`https://huggingface.co/${QWEN}/tree/main`), [QWEN]);
    assert.deepEqual(list(`hf.co/${QWEN}:Q4_K_M`), [QWEN]);
    assert.deepEqual(list(`${OLLAMA}:Q8_0`), [`${OLLAMA}:Q8_0`]);
    assert.deepEqual(list("qwen 4b"), [QWEN]);
  }
});
