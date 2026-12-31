// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import { readText } from "./helpers/kit.ts";

const script = readText("../../src-tauri/src/portable.rs")
  .split('const FOLLOW_MOVE_SCRIPT: &str = r#"')[1]
  .split('"#;')[0];

/** Object.keys lists the entries of a real Storage too. */
function open(stored: Record<string, string>, root: string) {
  const methods = {
    getItem: (key: string) => stored[key] ?? null,
    setItem: (key: string, value: string) => void (stored[key] = value),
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
  ["E:\\", "F:\\tools", "\\"],
]) {
  test(`saved paths follow ${was}`, () => {
    const at = (folder: string) => {
      const model = `${folder.replace(/\\$/, "")}${sep}m.gguf`;
      return {
        "unsloth.studio.downloadDir": model,
        unsloth_pinned_models: JSON.stringify([`${model}::Q4_K_M`, "unsloth/Qwen3"]),
        unsloth_model_configs: JSON.stringify({ [`v2:${JSON.stringify([model, "q4"])}`]: { ctx: 1 } }),
        [`unsloth_model_reasoning_enabled::${model}`]: "false",
        slashes: model.replaceAll("\\", "/"),
      };
    };
    const other = {
      "chat-draft:latest": `${was}${sep}report.txt`,
      longer: `${was.replace(/\\$/, "")}-old${sep}models`,
      text: JSON.stringify(`see ${was}${sep}models`),
      theme: "dark",
    };
    const stored: Record<string, string> = { ...at(was), ...other };
    open(stored, was);
    assert.deepEqual({ ...stored }, { ...at(was), ...other, unsloth_portable_root: was });
    open(stored, root);
    assert.deepEqual({ ...stored }, { ...at(root), ...other, unsloth_portable_root: root });
  });
}
