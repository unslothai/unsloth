// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

for (const temporary of [false, true]) {
  test(`Chat about this puts a translation in a ${temporary ? "temporary" : "regular"} draft before navigation`, () => {
    const drafts = new Map<string, { text: string; temporary: boolean }>();
    const runtime = {
      setActiveThreadId: (id: string | null) => assert.equal(id, null),
      setActiveProjectId: (id: string | null) => assert.equal(id, null),
      setIncognito: (on: boolean) => assert.equal(on, temporary),
    };
    const { chatAboutTranslations } = loadWithStubs<
      typeof import("../src/features/translate/chat-handoff.ts")
    >(new URL("../src/features/translate/chat-handoff.ts", import.meta.url), {
      "@/features/chat/artifacts/store": {
        useChatArtifactsStore: { getState: () => ({ stageFixPrompt() {} }) },
      },
      "@/features/chat/query-draft": {
        seedQueryDraft(text: string, ephemeral: boolean) {
          drafts.set("query-letter", { text, temporary: ephemeral });
          return "query-letter";
        },
      },
      "@/features/chat/stores/chat-runtime-store": {
        useChatRuntimeStore: { getState: () => runtime },
      },
      "@/features/chat/utils/temporary-chat-default": {
        newChatsStartTemporary: () => temporary,
      },
      "./translate-history": {
        buildChatHandoff: (entries: { output: string }[]) =>
          entries.map(({ output }) => output).join("\n"),
      },
    });
    const opened: string[] = [];
    const navigate = ({ search }: { search: { new: string } }) => {
      opened.push(search.new);
      return Promise.resolve();
    };
    assert.equal(chatAboutTranslations([], navigate), false);
    assert.deepEqual(opened, []);
    const entry = { at: 1, source: "Hallo", output: "Hello", target: "en", from: "de" };
    assert.equal(chatAboutTranslations([entry], navigate), true);
    assert.deepEqual(drafts.get(opened[0]), { text: "Hello", temporary });
  });
}
