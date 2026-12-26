// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";

import type { LivePageChanges, LivePageRow, LivePageSaveFailure } from "../src/features/chat/api/live-pages-api.ts";
import { validateChatSearch } from "../src/features/chat/chat-search.ts";
import { readText, registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
const { defaultParseSearch } = await import("@tanstack/react-router");

const LINUX = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Safari/605.1.15";
const MAC = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko)";

type Saved = Record<string, string[]>;
type Setup = {
  /** What the app wrote down. */
  note: string | null;
  /** The pages of each chat on the server. */
  chats?: Saved;
  comparisons?: Record<string, string[]>;
  save?: (page: string) => "ok" | LivePageSaveFailure | "never";
  read?: "ok" | "fails" | "never";
  list?: "ok" | "fails" | "never";
  isTauri?: boolean;
  userAgent?: string;
  /** Commands that this app doesn't have. */
  unknown?: string[];
};

const never = () => new Promise<never>(() => undefined);

async function start({
  note,
  chats = {},
  comparisons = {},
  save = () => "ok",
  read = "ok",
  list = "ok",
  isTauri = true,
  userAgent = LINUX,
  unknown = [],
}: Setup) {
  Object.defineProperty(globalThis, "navigator", { configurable: true, value: { userAgent } });
  const commands: string[] = [];
  const marked: string[] = [];
  const held: (string | undefined)[] = [];
  const { markFrozenChat } = loadWithStubs<{ markFrozenChat: (hold: (chatId?: string) => void) => Promise<void> }>(
    new URL("../src/features/chat/live/frozen-chat.ts", import.meta.url),
    {
      "@/lib/api-base": { isTauri },
      "@tanstack/react-router": { defaultParseSearch },
      "@tauri-apps/api/core": {
        invoke: async (name: string) => {
          commands.push(name);
          if (unknown.includes(name)) throw new Error(`Command ${name} not found`);
          if (name === "frozen_chat_read") return note;
          note = null;
        },
      },
      "../api/chat-api": {
        listChatThreads: async ({ pairId, includeArchived }: { pairId: string; includeArchived: boolean }) => {
          assert.equal(includeArchived, true);
          if (list === "fails") throw new Error("offline");
          if (list === "never") return never();
          return (comparisons[pairId] ?? []).map((id) => ({ id }));
        },
      },
      "../api/live-pages-api": {
        readLivePages: async (chatId: string): Promise<Partial<LivePageRow>[] | null> => {
          if (read === "fails") throw new Error("offline");
          if (read === "never") return never();
          return chats[chatId]?.map((pageKey) => ({ messageId: "reply", pageKey })) ?? null;
        },
        saveLivePage: async (chatId: string, messageId: string, pageKey: string, changes: LivePageChanges) => {
          assert.deepEqual([messageId, changes], ["reply", { startMark: true }]);
          const answer = save(pageKey);
          if (answer === "never") return never();
          if (answer !== "ok") return answer;
          marked.push(`${chatId} ${pageKey}`);
          return { messageId, pageKey, startMark: true };
        },
      },
      "../chat-search": { validateChatSearch },
    },
  );
  await markFrozenChat((chatId) => void held.push(chatId));
  return { commands, marked, held, note };
}

const PAGES = { one: ["a", "b"], two: ["c"], other: ["d"] };

test("every page of the chat that froze gets its mark, and the note goes", async () => {
  assert.deepEqual(await start({ note: "/chat?project=p&thread=one", chats: PAGES }), {
    commands: ["frozen_chat_read", "frozen_chat_clear"],
    marked: ["one a", "one b"],
    held: [],
    note: null,
  });
});

test("an id that looks like a number is found too", async () => {
  const { marked } = await start({ note: "/chat?thread=%22123%22", chats: { 123: ["a"] } });
  assert.deepEqual(marked, ["123 a"]);
});

test("a comparison has more than one chat", async () => {
  const comparisons = { pair: ["one", "two"] };
  const { marked, note } = await start({ note: "/chat?compare=pair", chats: PAGES, comparisons });
  assert.deepEqual([marked.sort(), note], [["one a", "one b", "two c"], null]);
});

test("without a note nothing is asked", async () => {
  assert.deepEqual(await start({ note: null, chats: PAGES }), {
    commands: ["frozen_chat_read"],
    marked: [],
    held: [],
    note: null,
  });
});

test("a deleted chat or reply is no reason to keep the note", async () => {
  const gone = await start({ note: "/chat?thread=gone", chats: PAGES });
  assert.deepEqual([gone.marked, gone.held, gone.note], [[], [], null]);
  const reply = await start({
    note: "/chat?thread=one",
    chats: PAGES,
    save: (page) => (page === "a" ? "notSaved" : "ok"),
  });
  assert.deepEqual([reply.marked, reply.held, reply.note], [["one b"], [], null]);
});

test("where the marks can't be saved the chat waits in this window, and the note stays", async () => {
  const note = "/chat?compare=pair";
  const comparisons = { pair: ["one", "two"] };
  const failed = { chats: PAGES, comparisons, save: (page: string) => (page === "b" ? "noAnswer" : "ok") } as const;
  const one = await start({ note, ...failed });
  assert.deepEqual([one.commands, one.held, one.note], [["frozen_chat_read"], ["one"], note]);
  const both = await start({ note, chats: PAGES, comparisons, read: "fails" });
  assert.deepEqual([both.held, both.note], [["one", "two"], note]);
  // Which chats it has is unknown then.
  const all = await start({ note, chats: PAGES, comparisons, list: "fails" });
  assert.deepEqual([all.held, all.note], [[undefined], note]);
});

test("a server that never answers doesn't hold up the pages", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  for (const [setup, held] of [
    [{ note: "/chat?thread=one", read: "never" }, ["one"]],
    [{ note: "/chat?thread=one", save: () => "never" }, ["one"]],
    [{ note: "/chat?compare=pair", list: "never" }, [undefined]],
  ] as [Setup, (string | undefined)[]][]) {
    const started = start({ chats: PAGES, ...setup });
    for (let i = 0; i < 5; i++) await new Promise((resolve) => setImmediate(resolve));
    t.mock.timers.tick(5000);
    const after = await started;
    assert.deepEqual([after.held, after.note], [held, setup.note]);
  }
});

test("an older app and every other computer go on as before", async () => {
  const older = await start({
    note: "/chat?thread=one",
    chats: PAGES,
    unknown: ["frozen_chat_read", "frozen_chat_clear"],
  });
  assert.deepEqual([older.commands, older.marked, older.held], [["frozen_chat_read"], [], []]);
  for (const elsewhere of [{ isTauri: false }, { userAgent: MAC }]) {
    const { commands } = await start({ note: "/chat?thread=one", chats: PAGES, ...elsewhere });
    assert.deepEqual(commands, []);
  }
});

test("the Linux app has both commands", () => {
  const main = readText("../../src-tauri/src/main.rs");
  for (const command of ["frozen_chat_read", "frozen_chat_clear"]) {
    assert.match(main, new RegExp(`#\\[cfg\\(target_os = "linux"\\)\\]\\s*frozen_chat::${command},`));
    assert.match(readText("../../src-tauri/src/frozen_chat.rs"), new RegExp(`#\\[tauri::command\\]\\s*pub fn ${command}\\(`));
  }
});
