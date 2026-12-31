// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import { normalizeModelIdentity } from "../src/features/hub/lib/model-identity.ts";
import { readText } from "./helpers/kit.ts";

const script = readText("../../src-tauri/src/portable.rs")
  .split('const FOLLOW_MOVE_SCRIPT: &str = r#"')[1]
  .split('"#;')[0];

/** Object.keys lists the entries of a real Storage too. */
function open(stored: Record<string, string>, root: string, quota = Infinity) {
  const methods = {
    getItem: (key: string) => stored[key] ?? null,
    setItem: (key: string, value: string) => {
      if (value.length > quota) throw new Error("QuotaExceededError");
      stored[key] = value;
    },
    removeItem: (key: string) => void delete stored[key],
  };
  const localStorage = new Proxy(stored, {
    get: (_, key) => methods[key as keyof typeof methods],
  });
  runInNewContext(script.replace("ROOT", () => JSON.stringify(root)), { window: {}, localStorage });
}

for (const [was, root, sep] of [
  ["/media/a (1)/unsloth", "/media/b $&/unsloth", "/"],
  ["E:\\unsloth", "F:\\tools\\unsloth", "\\"],
  ["E:\\", "F:\\Tools", "\\"],
  ["/mnt/d/Unsloth", "/mnt/d/Tools/Unsloth", "/"],
]) {
  test(`saved paths follow ${was}`, () => {
    const text = `${was}${sep}secrets.txt must never be modified, nor ["${was}${sep}a"]`;
    const at = (folder: string) => {
      const model = `${folder.replace(/\\$/, "")}${sep}m.gguf`;
      return {
        "unsloth.studio.downloadDir": model,
        unsloth_pinned_models: JSON.stringify([`${model}::Q4_K_M`, "unsloth/Qwen3"]),
        unsloth_model_configs: JSON.stringify({ [`v2:${JSON.stringify([normalizeModelIdentity(model), "q4"])}`]: { reasoningBudgetMessage: text } }),
        [`unsloth_model_reasoning_enabled::${model}`]: "false",
        unsloth_folder_browser_recent: JSON.stringify([model.replaceAll("\\", "/")]),
        unsloth_model_saved_run_settings: JSON.stringify({
          [normalizeModelIdentity(model)]: [{ name: text, config: { specDraftModel: model, chatTemplateOverride: text } }],
        }),
        unsloth_model_pinned_run_settings: JSON.stringify({
          [JSON.stringify([normalizeModelIdentity(model), "q4"])]: text,
        }),
        unsloth_audio_model_options: JSON.stringify({ [model]: { negative_prompt: text } }),
        unsloth_audio_workspace: JSON.stringify({ state: { lastModelByWorkflow: { speak: model } }, version: 1 }),
      };
    };
    const other = {
      "chat-draft:latest": `${was}${sep}report.txt`,
      unsloth_global_system_prompt: JSON.stringify({ text, on: true }),
      "unsloth:images:last-model": JSON.stringify({ repoId: `${was.replace(/\\$/, "")}-old${sep}m` }),
      theme: "dark",
    };
    const stored: Record<string, string> = { ...at(was), ...other };
    open(stored, was);
    assert.deepEqual({ ...stored }, { ...at(was), ...other, unsloth_portable_root: was });
    open(stored, root);
    assert.deepEqual({ ...stored }, { ...at(root), ...other, unsloth_portable_root: root });
  });
}

test("a setting that no longer fits is kept", () => {
  const value = JSON.stringify(["/a/m.gguf"]);
  const stored: Record<string, string> = { unsloth_portable_root: "/a", unsloth_pinned_models: value };
  open(stored, "/a/longer/folder", value.length);
  assert.equal(stored.unsloth_pinned_models, value);
});
