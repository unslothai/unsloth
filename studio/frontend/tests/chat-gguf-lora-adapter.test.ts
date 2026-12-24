// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  attachedLoraAdapters,
  downloadedLoraRows,
  loraAdapterChoices,
  loraAdapterLabel,
  withLoraAdapter,
  withoutLoraAdapter,
} from "../src/features/model-picker/model-config/lora-adapter-args.ts";

import { enText } from "./helpers/en-text.ts";
import { readSrc } from "./helpers/kit.ts";

const A = "/home/me/exports/run/run-adapter-peft/Qwen3-0.6B-lora-q8_0.gguf";
const B = "C:\\Users\\me\\exports\\other-lora-f16.gguf";

test("reads every --lora / --lora-scaled entry llama-server takes", () => {
  const found = attachedLoraAdapters([
    "--top-k",
    "20",
    "--lora",
    A,
    "--lora-scaled",
    `${B}:0.5`,
    "--lora=x.gguf,y.gguf",
    "--lora-scaled",
    "legacy.gguf",
    "0.25",
  ]);
  assert.deepEqual(
    found.map((a) => [a.path, a.scale]),
    [
      [A, null],
      [B, 0.5],
      ["x.gguf", null],
      ["y.gguf", null],
      ["legacy.gguf", 0.25],
    ],
  );
  assert.deepEqual(attachedLoraAdapters(null), []);
  assert.deepEqual(attachedLoraAdapters(["--lora", "--top-k", "20"]), []);
});

test("attaching appends --lora PATH once and keeps the other arguments", () => {
  const once = withLoraAdapter(["--top-k", "20"], ` ${A} `);
  assert.deepEqual(once, ["--top-k", "20", "--lora", A]);
  assert.deepEqual(withLoraAdapter(once, A), once);
  assert.deepEqual(withLoraAdapter(null, B), ["--lora", B]);
  assert.deepEqual(withLoraAdapter(null, "  "), []);
});

test("detaching drops only that adapter and stores null when nothing is left", () => {
  assert.equal(withoutLoraAdapter(["--lora", A], A), null);
  assert.deepEqual(
    withoutLoraAdapter(["--lora", A, "--lora-scaled", `${B}:0.5`], B),
    ["--lora", A],
  );
  assert.deepEqual(
    withoutLoraAdapter(["--lora", "x.gguf,y.gguf", "--seed", "1"], "x.gguf"),
    ["--lora", "y.gguf", "--seed", "1"],
  );
  assert.deepEqual(withoutLoraAdapter(["--lora=x.gguf,y.gguf"], "y.gguf"), [
    "--lora=x.gguf",
  ]);
  assert.deepEqual(
    withoutLoraAdapter(["--lora-scaled", "legacy.gguf", "0.25"], "legacy.gguf"),
    null,
  );
});

test("labels and picker choices come from the scan rows that hold an adapter GGUF", () => {
  assert.equal(loraAdapterLabel(A), "Qwen3-0.6B-lora-q8_0");
  assert.equal(loraAdapterLabel(B), "other-lora-f16");
  const choices = loraAdapterChoices([
    {
      name: "unsloth_Qwen3-0.6B",
      baseModel: "unsloth/Qwen3-0.6B",
      ggufAdapter: A,
    },
    { name: "merged", baseModel: "x", ggufAdapter: null },
    { name: "dupe", ggufAdapter: A },
  ]);
  assert.deepEqual(choices, [
    {
      path: A,
      label: "unsloth_Qwen3-0.6B (Qwen3-0.6B-lora-q8_0)",
      baseModel: "unsloth/Qwen3-0.6B",
    },
  ]);
});

test("Hub downloads join the choices, told apart by repo and folder", () => {
  const downloaded = downloadedLoraRows([
    { repo_id: "org/one", filename: "one-f16.gguf", path: "/hf/one-f16.gguf" },
    { repo_id: "org/styles", filename: "a/lora.gguf", path: "/hf/a/lora.gguf" },
    { repo_id: "org/styles", filename: "b/lora.gguf", path: "/hf/b/lora.gguf" },
  ]);
  assert.deepEqual(
    loraAdapterChoices([{ name: "run", ggufAdapter: A }, ...downloaded]).map(
      (c) => [c.path, c.label],
    ),
    [
      [A, "run (Qwen3-0.6B-lora-q8_0)"],
      ["/hf/one-f16.gguf", "org/one (one-f16)"],
      ["/hf/a/lora.gguf", "org/styles/a (lora)"],
      ["/hf/b/lora.gguf", "org/styles/b (lora)"],
    ],
  );
  const manager = readSrc("features/model-picker/components/lora-manager.tsx");
  assert.match(manager, /\.\.\.loras, \.\.\.downloadedLoraRows\(downloaded\)/);
});

test("the scan's gguf_adapter reaches the chat store", () => {
  const runtime = readSrc("features/chat/hooks/use-chat-model-runtime.ts");
  assert.match(runtime, /ggufAdapter: lora\.gguf_adapter \?\? null/);
  assert.match(
    readSrc("features/chat/types/api.ts"),
    /gguf_adapter\?: string \| null/,
  );
});

test("GGUF run settings offer the LoRA manager inside Advanced", () => {
  const page = readSrc(
    "features/model-picker/components/model-config-page.tsx",
  );
  const row = page.indexOf("<LoraManager");
  const toggle = page.lastIndexOf("<AdvancedSettingsToggle", row);
  assert.ok(
    toggle > 0 && row > toggle,
    "the row renders after the Advanced toggle",
  );
  assert.match(
    page,
    /\{showAdvanced && isAccountOwner && !target\.meta\.isLora && !resolvedIsDiffusion && !onManagedEngine && \(\s*<LoraManager\s+config=\{config\}\s+update=\{update\}\s+modelKey=\{target\.id\}/,
    "managed accounts are refused --lora, so only the owner sees the row",
  );
  const manager = readSrc("features/model-picker/components/lora-manager.tsx");
  assert.match(manager, /const remove = \(path: string\) => patchEntry\(path, \{ enabled: false, removed: true \}\);/);
  assert.match(manager, /withLoraCollection\(config\.llamaExtraArgs, entries\)/);
});

test("the composer model chip shows an attached adapter", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /attachedLoraAdapters\(loadedLlamaExtraArgs\)/);
  assert.match(picker, /data-composer-lora-indicator/);
  assert.equal(picker.split("{loraChip}").length - 1, 1, "the chip renders it");
});

test("a --lora-scaled comma list is one adapter per entry, and detaching keeps the others", () => {
  const args = ["--lora-scaled", "/a.gguf:0.5,/b.gguf:0.25"];
  assert.deepEqual(
    attachedLoraAdapters(args).map((a) => [a.path, a.scale]),
    [
      ["/a.gguf", 0.5],
      ["/b.gguf", 0.25],
    ],
  );
  assert.deepEqual(withoutLoraAdapter(args, "/a.gguf"), [
    "--lora-scaled",
    "/b.gguf:0.25",
  ]);
  assert.deepEqual(
    withoutLoraAdapter(["--lora-scaled=/a.gguf:0.5,/b.gguf:0.25"], "/b.gguf"),
    ["--lora-scaled=/a.gguf:0.5"],
  );
});

test("the LoRA row has one control: the dropdown ends in Other path to LoRA, and with nothing to pick it is the path field", () => {
  const row = readSrc("features/model-picker/components/lora-manager.tsx");
  assert.match(
    row,
    /<SelectItem value=\{OTHER_LORA_PATH\}>\{t\("modelConfigPage\.lora\.otherPath"\)\}<\/SelectItem>/,
  );
  assert.equal(enText("modelConfigPage.lora.otherPath"), "Other path to LoRA");
  assert.equal(enText("modelConfigPage.lora.path"), "Path to LoRA");
  assert.match(row, /const pathMode = available === 0 \|\| otherOpen;/);
  assert.match(
    row,
    /choices\.length > 0\s*\? t\("modelConfigPage\.lora\.otherPath"\)\s*: t\("modelConfigPage\.lora\.path"\)/,
  );
  // The field no longer sits beside the dropdown; it replaces it.
  assert.match(row, /\{pathMode \? \(/);
});
