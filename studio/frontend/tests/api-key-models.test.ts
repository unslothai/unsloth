// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  keyModelRows,
  keyModelsChange,
  keyModelsFromCatalog,
  searchKeyModels,
  tickKeyModels,
} from "../src/features/settings/lib/api-key-models.ts";
import { readSrc } from "./helpers/kit.ts";

const CATALOG = {
  data: [
    { id: "unsloth/Qwen4-GGUF", loaded: true },
    { id: "unsloth/Qwen4-GGUF:Q8_0", loaded: false },
    { id: "Qwen4", alias_for: "unsloth/Qwen4-GGUF", loaded: true },
    { id: "qwen4" },
    { id: "kokoro", task: "text-to-speech" },
    { id: "whisper", task: "automatic-speech-recognition" },
    { id: "flux", task: "text-to-image" },
    { id: 7 },
  ],
};

test("the picker lists what a limited key can call, aliases and quants included", () => {
  const rows = keyModelsFromCatalog(CATALOG);
  assert.deepEqual(
    rows.map((row) => row.id),
    ["unsloth/Qwen4-GGUF", "unsloth/Qwen4-GGUF:Q8_0", "Qwen4", "kokoro"],
  );
  assert.equal(rows[2].aliasFor, "unsloth/Qwen4-GGUF");
  assert.deepEqual(keyModelsFromCatalog({ detail: "no" }), []);
});

test("a saved model the server no longer lists stays, so it can be unticked", () => {
  const rows = keyModelRows(keyModelsFromCatalog(CATALOG), ["gone", "QWEN4"]);
  assert.deepEqual(rows[0], { id: "gone", loaded: false, missing: true });
  assert.equal(rows.filter((row) => row.id.toLowerCase() === "qwen4").length, 1);
});

test("ticking ignores case, and search finds an alias by its model", () => {
  assert.deepEqual(tickKeyModels(["A", "b"], ["a", "c"], true), ["b", "a", "c"]);
  assert.deepEqual(tickKeyModels(["A", "b"], ["a"], false), ["b"]);
  const rows = keyModelsFromCatalog(CATALOG);
  assert.deepEqual(
    searchKeyModels(rows, "GGUF qwen4").map((row) => row.id),
    ["unsloth/Qwen4-GGUF", "unsloth/Qwen4-GGUF:Q8_0", "Qwen4"],
  );
});

test("limiting a full access key narrows it, and an empty list is still a limit", () => {
  assert.deepEqual(keyModelsChange({ access: "full" }, ["a"]), {
    allowed_models: ["a"],
    access: "inference_switch",
  });
  assert.deepEqual(keyModelsChange({}, []), {
    allowed_models: [],
    access: "inference_switch",
  });
  assert.deepEqual(keyModelsChange({ access: "inference" }, []), {
    allowed_models: [],
  });
  assert.deepEqual(
    keyModelsChange({ access: "inference", allowed_models: [] }, null),
    { allowed_models: null },
  );
  assert.equal(keyModelsChange({ access: "full" }, null), null);
});

test("regenerating a limited key keeps its limit, even an empty one", () => {
  const tab = readSrc("features/settings/tabs/api-keys-tab.tsx");
  const api = readSrc("features/settings/api/api-keys.ts");
  assert.match(tab, /revokeTarget\.access,\s*revokeTarget\.allowed_models,/);
  assert.match(api, /allowedModels \? \{ allowed_models: allowedModels \} : \{\}/);
});

test("keys Unsloth made for its own connections offer no limit", () => {
  const row = readSrc("features/settings/components/api-key-row.tsx");
  assert.match(row, /\{!apiKey\.purpose && \(\s*<DropdownMenuItem onClick=\{\(\) => onModels/);
});
