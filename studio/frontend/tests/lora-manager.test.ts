// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  attachedLoraAdapters,
  loraBaseKey,
  loraScaleSupported,
  loraArgsSignature,
  splitLoraChoicesByBase,
  withLoraCollection,
  withLoraScale,
  withoutLoraAdapter,
} from "../src/features/model-picker/model-config/lora-adapter-args.ts";
import {
  loadLoraShelf,
  loraCollection,
  normalizeShelf,
  pruneRemovedLoras,
  saveLoraShelf,
} from "../src/features/model-picker/model-config/lora-shelf.ts";
import { enText } from "./helpers/en-text.ts";
import { readSrc } from "./helpers/kit.ts";

const A = "/exports/qwen-pirate-lora-f16.gguf";
const B = "/exports/qwen-json-lora-f16.gguf";
const WIN = "C:\\exports\\qwen-lora.gguf";

test("scale 1 writes --lora, any other scale writes one --lora-scaled FNAME:SCALE entry", () => {
  assert.deepEqual(withLoraScale(["--top-k", "20", "--lora", A], A, 0.5), [
    "--top-k",
    "20",
    "--lora-scaled",
    `${A}:0.5`,
  ]);
  assert.deepEqual(withLoraScale(["--lora-scaled", `${A}:0.5`], A, 1), ["--lora", A]);
  // Re-scaling one adapter leaves the other stacked adapter alone.
  const stacked = withLoraScale(["--lora", A, "--lora", B], B, 0.25);
  assert.deepEqual(
    attachedLoraAdapters(stacked).map((a) => [a.path, a.scale]),
    [
      [A, null],
      [B, 0.25],
    ],
  );
});

test("a path llama.cpp would split on ':' stays at --lora", () => {
  assert.equal(loraScaleSupported(A), true);
  assert.equal(loraScaleSupported(WIN), false);
  assert.deepEqual(withLoraScale(null, WIN, 0.5), ["--lora", WIN]);
});

test("adapters are grouped by the base model they were trained from", () => {
  assert.equal(loraBaseKey("unsloth/Qwen3-0.6B-GGUF"), "qwen3-0.6b");
  assert.equal(loraBaseKey("unsloth/Qwen3-0.6B-unsloth-bnb-4bit"), "qwen3-0.6b");
  assert.equal(loraBaseKey("Qwen/Qwen3-0.6B"), "qwen3-0.6b");
  assert.equal(loraBaseKey(null), null);
  const { matching, other } = splitLoraChoicesByBase(
    [
      { path: A, label: "a", baseModel: "unsloth/Qwen3-0.6B" },
      { path: B, label: "b", baseModel: "unsloth/Llama-3.2-1B-Instruct" },
      { path: "/c.gguf", label: "c", baseModel: null },
    ],
    "unsloth/Qwen3-0.6B-GGUF",
  );
  assert.deepEqual(matching.map((c) => c.path), [A]);
  assert.deepEqual(other.map((c) => c.path), [B, "/c.gguf"]);
});

test("the collection is the saved list as saved, plus attached adapters it hasn't seen", () => {
  const attached = attachedLoraAdapters(["--lora-scaled", `${B}:0.25`, "--lora", "/typed.gguf"]);
  assert.deepEqual(
    loraCollection(
      [
        { path: A, scale: 0.75, enabled: false },
        { path: B, scale: 0.5, enabled: true },
      ],
      attached,
    ),
    [
      { path: A, scale: 0.75, enabled: false },
      { path: B, scale: 0.5, enabled: true },
      { path: "/typed.gguf", scale: 1, enabled: true },
    ],
  );
});

test("switching an adapter off removes only its flag", () => {
  assert.deepEqual(withoutLoraAdapter(["--lora", A, "--lora-scaled", `${B}:0.5`], A), [
    "--lora-scaled",
    `${B}:0.5`,
  ]);
});

test("a stored shelf is cleaned of junk and duplicates", () => {
  assert.deepEqual(
    normalizeShelf([{ path: A, scale: 0.5 }, { path: A }, { path: "" }, { scale: 2 }, { path: B, scale: "x" }]),
    [
      { path: A, scale: 0.5, enabled: true },
      { path: B, scale: 1, enabled: true },
    ],
  );
  assert.deepEqual(normalizeShelf([{ path: A, enabled: false }]), [{ path: A, scale: 1, enabled: false }]);
  assert.deepEqual(normalizeShelf("nope"), []);
});

function memoryStorage() {
  const map = new Map<string, string>();
  return {
    getItem: (k: string) => map.get(k) ?? null,
    setItem: (k: string, v: string) => void map.set(k, v),
    removeItem: (k: string) => void map.delete(k),
  };
}

test("a switch-off survives a remount, and the panel shows it waiting for a reload", () => {
  const previous = (globalThis as { localStorage?: unknown }).localStorage;
  (globalThis as { localStorage?: unknown }).localStorage = memoryStorage();
  try {
    const model = "unsloth/Qwen3-0.6B-GGUF";
    const loaded = ["--lora", A, "--lora-scaled", `${B}:0.5`];
    // Switch B off: the list is written at once, the running model still has B.
    saveLoraShelf(model, [
      { path: A, scale: 1, enabled: true },
      { path: B, scale: 0.5, enabled: false },
    ]);
    // Remount: the draft is re-seeded from the loaded config, the saved list is read back.
    const shelf = loadLoraShelf(model);
    const draft = withLoraCollection(loaded, loraCollection(shelf, attachedLoraAdapters(loaded)));
    assert.deepEqual(draft, ["--lora", A]);
    assert.deepEqual(
      loraCollection(shelf, attachedLoraAdapters(draft)).map((e) => [e.path, e.enabled, e.scale]),
      [
        [A, true, 1],
        [B, false, 0.5],
      ],
    );
    assert.notEqual(loraArgsSignature(draft), loraArgsSignature(loaded), "reload pending");
    assert.equal(loraArgsSignature(["--lora-scaled", `${B}:0.5`, "--lora", A]), loraArgsSignature(loaded));
  } finally {
    (globalThis as { localStorage?: unknown }).localStorage = previous;
  }
});

test("the manager puts the saved list back on the draft, and the page flags the reload", () => {
  const manager = readSrc("features/model-picker/components/lora-manager.tsx");
  assert.match(manager, /const reconciled = withLoraCollection\(config\.llamaExtraArgs, collection\);/);
  assert.match(manager, /if \(drifted\) \{\s*update\(\{ llamaExtraArgs: reconciled \}\);/);
  assert.match(manager, /data-lora-pending=""[^]*t\("modelConfigPage\.lora\.reloadToApply"\)/);
  assert.equal(enText("modelConfigPage.lora.reloadToApply"), "Reload model to apply.");
  const page = readSrc("features/model-picker/components/model-config-page.tsx");
  assert.match(page, /loraReloadPending\(\s*isActiveModel,\s*config\.llamaExtraArgs,\s*loadedConfig\?\.llamaExtraArgs,/);
  assert.match(page, /data-lora-reload-pending=\{loraPending \? "" : undefined\}/);
});

test("a removed adapter stays gone on remount until the running model drops it", () => {
  const loaded = ["--lora", A, "--lora", B];
  // B removed while still loaded: a marker, not a delete.
  const shelf = normalizeShelf([
    { path: A, scale: 1, enabled: true },
    { path: B, scale: 1, enabled: true, removed: true },
  ]);
  assert.deepEqual(shelf[1], { path: B, scale: 1, enabled: false, removed: true });
  // Remount re-seeds the draft from the loaded config; B must not be adopted back.
  const collection = loraCollection(shelf, attachedLoraAdapters(loaded));
  assert.deepEqual(
    collection.filter((e) => !e.removed).map((e) => e.path),
    [A],
  );
  const draft = withLoraCollection(loaded, collection);
  assert.deepEqual(draft, ["--lora", A]);
  // Still loaded: the marker stays. After Reload model drops it: the marker goes.
  assert.equal(pruneRemovedLoras(shelf, attachedLoraAdapters(draft), attachedLoraAdapters(loaded)).length, 2);
  assert.deepEqual(
    pruneRemovedLoras(shelf, attachedLoraAdapters(draft), attachedLoraAdapters(draft)).map((e) => e.path),
    [A],
  );
});
