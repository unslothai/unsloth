// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { validateChatSearch } from "../src/features/chat/chat-search.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
const { defaultParseSearch } = await import("@tanstack/react-router");

async function start(note: string, answer: (page: string) => unknown = () => ({})) {
  Object.defineProperty(globalThis, "navigator", { configurable: true, value: { userAgent: "X11; Linux x86_64" } });
  const commands: string[] = [];
  const marked: string[] = [];
  const held: (string | undefined)[] = [];
  const { markFrozenChat } = loadWithStubs<{ markFrozenChat: (hold: (chatId?: string) => void) => Promise<void> }>(
    new URL("../src/features/chat/live/frozen-chat.ts", import.meta.url),
    {
      "@/lib/api-base": { isTauri: true },
      "@tanstack/react-router": { defaultParseSearch },
      "@tauri-apps/api/core": { invoke: async (name: string) => (commands.push(name), note) },
      "../api/chat-api": { listChatThreads: async () => [{ id: "one" }, { id: "two" }] },
      "../api/live-pages-api": {
        readLivePages: async (chatId: string) => [{ messageId: "reply", pageKey: `${chatId}-page` }],
        saveLivePage: async (_chatId: string, _messageId: string, pageKey: string, changes: object) => {
          assert.deepEqual(changes, { startMark: true });
          marked.push(pageKey);
          return answer(pageKey);
        },
      },
      "../chat-search": { validateChatSearch },
    },
  );
  await markFrozenChat((chatId) => void held.push(chatId));
  return { commands, marked, held };
}

test("the pages of the chats that froze get their marks, and the note goes", async () => {
  assert.deepEqual(await start("/chat?compare=pair"), {
    commands: ["frozen_chat_read", "frozen_chat_clear"],
    marked: ["one-page", "two-page"],
    held: [],
  });
});

test("a chat whose mark can't be saved waits in this window, and the note stays", async () => {
  const { commands, held } = await start("/chat?compare=pair", (page) => (page === "one-page" ? "noAnswer" : {}));
  assert.deepEqual([commands, held], [["frozen_chat_read"], ["one"]]);
});
