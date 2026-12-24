// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  attachedLoraAdapters,
  loraArgsSignature,
  withLoraScale,
  withoutLoraAdapter,
} from "../src/features/model-picker/model-config/lora-adapter-args.ts";
import { enText } from "./helpers/en-text.ts";
import { installLocalStorageFake, readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
installLocalStorageFake();
const { loraBaseKey, splitLoraChoicesByBase } = await import(
  "../src/features/model-picker/model-config/lora-base-match.ts"
);
const { loadLoraShelf, loraCollection, loraShelfSnapshot, normalizeShelf, saveLoraShelf, subscribeLoraShelf } = await import(
  "../src/features/model-picker/model-config/lora-shelf.ts"
);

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
  const stacked = withLoraScale(["--lora", A, "--lora", B], B, 0.25);
  assert.deepEqual(
    attachedLoraAdapters(stacked).map((a) => [a.path, a.scale]),
    [
      [A, null],
      [B, 0.25],
    ],
  );
});

test("a Windows drive path keeps its scale, also when another adapter changes", () => {
  const scaled = withLoraScale(null, WIN, 0.25);
  assert.deepEqual(scaled, ["--lora-scaled", `${WIN}:0.25`]);
  assert.deepEqual(withLoraScale(scaled, A, 1), ["--lora-scaled", `${WIN}:0.25`, "--lora", A]);
});

test("adapters are grouped by the base model they were trained from", () => {
  assert.equal(loraBaseKey("unsloth/Qwen3-0.6B-GGUF"), "qwen3-0.6b");
  assert.equal(loraBaseKey("unsloth/Qwen3-0.6B-unsloth-bnb-4bit"), "qwen3-0.6b");
  assert.equal(loraBaseKey("Qwen/Qwen3-0.6B"), "qwen3-0.6b");
  assert.equal(loraBaseKey("/models/Qwen3-0.6B-Q4_K_M.gguf"), "qwen3-0.6b");
  assert.equal(loraBaseKey("D:\\models\\Qwen3-0.6B-UD-Q4_K_XL-00001-of-00002.gguf"), "qwen3-0.6b");
  assert.equal(loraBaseKey("/hf/models--unsloth--Qwen3-0.6B-GGUF/snapshots/abc123"), "qwen3-0.6b");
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

test("the extra args decide what is on and at what scale; the saved list only adds switched-off ones", () => {
  const shelf = [
    { path: A, scale: 0.75 },
    { path: B, scale: 0.5 },
  ];
  assert.deepEqual(loraCollection(shelf, ["--lora-scaled", `${B}:0.25`, "--lora", "/typed.gguf"]), [
    { path: A, scale: 0.75, enabled: false },
    { path: B, scale: 0.25, enabled: true },
    { path: "/typed.gguf", scale: 1, enabled: true },
  ]);
  // Reset, a saved set without LoRA, or deleting the text turns them off instead of being undone.
  assert.deepEqual(
    loraCollection(shelf, null).map((e) => [e.path, e.enabled]),
    [
      [A, false],
      [B, false],
    ],
  );
});

test("switching an adapter off removes only its flag", () => {
  assert.deepEqual(withoutLoraAdapter(["--lora", A, "--lora-scaled", `${B}:0.5`], A), [
    "--lora-scaled",
    `${B}:0.5`,
  ]);
});

test("a stored list is cleaned of junk and duplicates", () => {
  assert.deepEqual(
    normalizeShelf([{ path: A, scale: 0.5 }, { path: A }, { path: "" }, null, { scale: 2 }, { path: B, scale: "x" }]),
    [
      { path: A, scale: 0.5 },
      { path: B, scale: 1 },
    ],
  );
  assert.deepEqual(normalizeShelf("nope"), []);
});

test("the list is kept per model across a page reload", () => {
  saveLoraShelf("org/one", [{ path: A, scale: 0.5 }]);
  saveLoraShelf("org/two", [{ path: B, scale: 1 }]);
  assert.deepEqual(loadLoraShelf("org/one"), [{ path: A, scale: 0.5 }]);
  saveLoraShelf("org/one", []);
  assert.deepEqual(loadLoraShelf("org/one"), []);
  assert.deepEqual(loadLoraShelf("org/two"), [{ path: B, scale: 1 }]);
  // The same model under another spelling, as the other run settings match it.
  assert.deepEqual(loadLoraShelf("Org/Two"), [{ path: B, scale: 1 }]);
  saveLoraShelf("C:\\models\\Qwen3.gguf", [{ path: A, scale: 1 }]);
  assert.deepEqual(loadLoraShelf("C:/models/Qwen3.gguf"), [{ path: A, scale: 1 }]);
});

test("a save reaches every open editor", () => {
  const seen: (string | null)[] = [];
  const stop = [1, 2].map(() => subscribeLoraShelf(() => seen.push(loraShelfSnapshot())));
  saveLoraShelf("org/shared", [{ path: A, scale: 0.25 }]);
  assert.equal(seen.length, 2);
  assert.match(seen[0] ?? "", /"scale":0\.25/);
  for (const unsubscribe of stop) {
    unsubscribe();
  }
  saveLoraShelf("org/shared", []);
  assert.equal(seen.length, 2);
  const manager = readSrc("features/model-picker/components/lora-manager.tsx");
  assert.match(manager, /useSyncExternalStore\(subscribeLoraShelf, loraShelfSnapshot\)/);
});

test("the args signature ignores order and spelling, not scale", () => {
  assert.equal(loraArgsSignature(["--lora-scaled", `${B}:0.5`, "--lora", A]), loraArgsSignature([`--lora=${A}`, "--lora-scaled", `${B}:0.5`]));
  assert.notEqual(loraArgsSignature(["--lora", A]), loraArgsSignature(["--lora-scaled", `${A}:0.5`]));
});

test("opening the panel never edits the draft, and the page flags a pending reload", () => {
  const manager = readSrc("features/model-picker/components/lora-manager.tsx");
  // update() marks the draft edited, which makes the page refuse the server's saved settings.
  assert.doesNotMatch(manager.slice(manager.indexOf("export function LoraManager(")), /useEffect\(/);
  assert.match(manager, /data-lora-pending=""[^]*t\("modelConfigPage\.lora\.reloadToApply"\)/);
  // Outside the list, so removing the last adapter still says it.
  assert.ok(manager.indexOf('data-lora-pending=""') > manager.indexOf("</ul>"));
  assert.equal(enText("modelConfigPage.lora.reloadToApply"), "Reload model to apply.");
  const page = readSrc("features/model-picker/components/model-config-page.tsx");
  assert.match(page, /loraReloadPending\(\s*isActiveModel,\s*config\.llamaExtraArgs,\s*loadedConfig\?\.llamaExtraArgs,/);
  assert.match(page, /data-lora-reload-pending=\{loraPending \? "" : undefined\}/);
});
