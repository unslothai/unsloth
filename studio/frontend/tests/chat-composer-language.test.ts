// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import test from "node:test";

import { en } from "../src/i18n/locales/en.ts";
import { readSrc } from "./helpers/kit.ts";

type Tree = { readonly [key: string]: string | Tree };

const NAMESPACES = [
  "chatComposer",
  "chatCompare",
  "permissionMenu",
  "runSettings",
  "messageActions",
  "chatPage",
  "notifications",
  "modelConfigPage",
  "composerModelPicker",
  "chatExtras",
  "projectDialog",
] as const;

const SOURCES = [
  "components/assistant-ui/thread.tsx",
  "features/chat/shared-composer.tsx",
  "features/chat/permission-mode-select.tsx",
  "features/chat/full-access-banner.tsx",
  "features/chat/chat-settings-sheet.tsx",
  "features/chat/chat-page.tsx",
  "features/chat/utils/reply-finished-notification.ts",
  "features/training/hooks/use-training-runtime-lifecycle.ts",
  "features/model-picker/components/model-config-page.tsx",
  "features/model-picker/components/memory-estimate-row.tsx",
  "features/model-picker/components/saved-run-settings-row.tsx",
  "features/model-picker/components/sidebar-model-config.tsx",
  "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  "components/assistant-ui/composer-model-picker/custom-folders.tsx",
  "components/assistant-ui/side-panel-announcement.tsx",
  "components/assistant-ui/plus-menu-hint.tsx",
  "components/assistant-ui/prompt-enhance-menu.tsx",
  "features/chat/components/sampling-footer.tsx",
  "features/chat/components/chat-header-menu.tsx",
  "features/chat/components/context-usage-bar.tsx",
  "features/chat/memory-menu-item.tsx",
  "features/browser/agent/composer-toggle.tsx",
  "features/chat/components/project-switcher.tsx",
  "features/native-intents/components/native-model-drop-overlay.tsx",
  "components/ui/info-hint.tsx",
  "features/chat/components/new-project-dialog.tsx",
  "features/chat/components/working-folder-picker.tsx",
  "features/chat/components/project-settings-panel.tsx",
  "features/chat/components/project-memory.tsx",
  "features/chat/components/project-mcp-section.tsx",
  "features/chat/components/project-skills-section.tsx",
  "features/rag/components/project-folder-picker.tsx",
  "features/rag/components/project-source-dropzone.tsx",
  "components/assistant-ui/model-switch-caption.tsx",
].map(readSrc);

const UNTRANSLATED = /^(Top [PK]|Min P|MCP|ShareGPT JSONL)$/;

function leaves(tree: Tree, prefix = ""): [string, string][] {
  return Object.entries(tree).flatMap(([key, value]) =>
    typeof value === "string"
      ? [[`${prefix}${key}`, value] as [string, string]]
      : leaves(value, `${prefix}${key}.`),
  );
}

const english = NAMESPACES.flatMap((name) =>
  leaves(((en as Tree)[name] ?? {}) as Tree, `${name}.`),
);

test("the chat screen reads its text from the catalog, not from the source", () => {
  assert.ok(english.length > 300, "the chat screen's text is not in the catalog");
  const code = SOURCES.join("\n")
    .replace(/^\s*\/\/.*$/gm, "")
    .replace(/^\s*\/?\*.*$/gm, "")
    .replace(/(stateKey=|console\.\w+\(|[!=]== )"[^"]+"/g, "")
    .replace(/"[^"]+": "\w+\./g, "");
  for (const [, text] of english) {
    if (text.length < 12 || UNTRANSLATED.test(text)) continue;
    for (const quote of ['"', "`", ">"]) {
      const literal = `${quote}${text}${quote === ">" ? "<" : quote}`;
      assert.ok(!code.includes(literal), literal);
    }
  }
});

test("every language translates the chat screen", async () => {
  const files = readdirSync(new URL("../src/i18n/locales/", import.meta.url)).filter(
    (file) => file !== "en.ts",
  );
  assert.equal(files.length, 24);
  for (const file of files) {
    const module = (await import(`../src/i18n/locales/${file}`)) as Record<string, Tree>;
    const overlay = Object.values(module)[0];
    const translated = new Map(
      NAMESPACES.flatMap((name) => leaves((overlay[name] ?? {}) as Tree, `${name}.`)),
    );
    let same = 0;
    for (const [key, text] of english) {
      const local = translated.get(key);
      assert.ok(local, `${file}: ${key}`);
      if (local === text && !UNTRANSLATED.test(text)) same += 1;
    }
    assert.ok(same <= english.length * 0.05, `${file}: ${same} strings left in English`);
  }
});
