// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";

import { isHiddenRoleplayTurn } from "../src/features/characters/meta.ts";
import { part } from "./helpers/chat-host.ts";
import { installLocalStorageFake, readSrc, registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
installLocalStorageFake();
Object.assign((globalThis.window as { location: object }).location, { href: "http://localhost/" });
const { fallbackTitleFromUserText } = await import("../src/features/chat/utils/chat-title.ts");
const { attachmentsSample } = await import("../src/features/chat/utils/pasted-text.ts");

type Args = [string | undefined, unknown, Record<string, unknown>, boolean];
const { awaitsTopicTitle } = loadWithStubs<{ awaitsTopicTitle: (...args: Args) => boolean }>(
  new URL("../src/features/characters/chat-title.ts", import.meta.url),
  { "@/features/chat/utils/chat-history-storage": {} },
);

const characters = {
  lyra: { id: "lyra", name: "Lyra", assistant: {} },
  mina: { id: "mina", name: "Mina" },
};
const sceneOf = (...ids: string[]) => ({ cast: ids.map((characterId, position) => ({ characterId, position })) });
const said = (role: string, text: string, kind?: string) => ({
  role,
  content: [{ type: "text", text }],
  metadata: { custom: kind ? { roleplay: { kind, speakerId: "lyra" } } : {} },
});
const opening = [said("user", "[Start a new chat]", "opening"), said("assistant", "Hello, I am Lyra.", "reply")];
const exchange = [...opening, said("user", "Is this contract clause fair?"), said("assistant", "Mostly.", "reply")];

const provider = readSrc("features/chat/runtime-provider.tsx");
const source = stripTypeScriptTypes(
  `${part(provider, "function extractTextParts(", "async function generateTitleWithModel(")}
  ${part(provider, "function namedAfterCast(", "const inflightTitleByKey")}
  ${part(provider, "  async function resolveTitle(", "type StudioRuntimeAdapters").replace(/\}\s*$/, "")}`,
);

async function titled(
  messages: unknown[],
  { cast = ["lyra"], title = "Lyra", autoTitle = false, generated = null as string | null, renamed = "" } = {},
) {
  const thread = { id: "t", title };
  const asked: { checkpoint: string; userText: string; assistantText: string }[] = [];
  const known = {
    awaitsTopicTitle,
    isHiddenRoleplayTurn,
    fallbackTitleFromUserText,
    useCharactersStore: { getState: () => ({ scenes: { t: sceneOf(...cast) }, characters }) },
    useChatRuntimeStore: { getState: () => ({ autoTitle, params: { checkpoint: "m" } }) },
    ensureStoredChatThread: async () => ({ ...thread }),
    getStoredChatThread: async () => thread,
    updateStoredChatThread: async (_id: string, patch: { title: string }) => Object.assign(thread, patch),
    generateTitleWithModel: async (payload: (typeof asked)[number]) => {
      asked.push(payload);
      if (renamed) thread.title = renamed;
      return generated;
    },
    attachmentsSample,
    answeringCheckpoint: (custom?: { answeredBy?: string }) => custom?.answeredBy ?? null,
    titleCheckpoint: (answeredBy: string | null, loaded: string) => answeredBy ?? loaded,
    inflightTitleByKey: new Set(),
    pairId: undefined,
  };
  const resolveTitle = new Function(...Object.keys(known), `${source}\nreturn resolveTitle;`)(...Object.values(known));
  assert.equal(await resolveTitle("t", messages), thread.title);
  return { title: thread.title, asked };
}

test("an assistant chat is named after its first question, not after the hidden opening", async () => {
  assert.equal((await titled(exchange)).title, "Is this contract clause fair?");
  const { title, asked } = await titled(exchange, { autoTitle: true, generated: "Contract clause" });
  assert.equal(title, "Contract clause");
  assert.equal(asked[0].userText, "Is this contract clause fair?");
  assert.equal(asked[0].assistantText, "Mostly.");
});

test("a roleplay chat keeps its cast's names unless Auto-title is on", async () => {
  for (const cast of [["mina"], ["lyra", "mina"]]) {
    const title = cast.length > 1 ? "Lyra & Mina" : "Mina";
    assert.equal((await titled(exchange, { cast, title })).title, title);
    assert.equal((await titled(exchange, { cast, title, autoTitle: true, generated: "Contract" })).title, "Contract");
  }
});

test("a renamed chat, an older chat and one with nothing asked yet keep their titles", async () => {
  assert.equal((await titled(exchange, { title: "My contract" })).title, "My contract");
  assert.equal((await titled([...exchange, said("user", "And this one?")])).title, "Lyra");
  assert.equal((await titled(opening)).title, "Lyra");
  assert.equal((await titled([...opening, said("user", "")])).title, "Lyra");
});

test("a rename made while the title is written is kept", async () => {
  const { title } = await titled(exchange, { autoTitle: true, generated: "Contract clause", renamed: "Mine" });
  assert.equal(title, "Mine");
});

const untitled = { cast: [], title: "New Chat" };

test("an ordinary chat is titled from its first question and the first reply after it", async () => {
  const reply = said("assistant", "A lock.");
  Object.assign(reply.metadata.custom, { answeredBy: "answering-model" });
  const chat = [said("assistant", "Welcome."), said("user", "What is a mutex?"), reply, said("assistant", "More.")];
  const { title, asked } = await titled(chat, { ...untitled, autoTitle: true, generated: "Mutex" });
  assert.equal(title, "Mutex");
  assert.deepEqual(asked, [
    { checkpoint: "answering-model", userText: "What is a mutex?", assistantText: "A lock." },
  ]);
});

test("a first reply that only calls a tool still leaves the question to title the chat", async () => {
  const call = { ...said("assistant", ""), content: [{ type: "tool-call", toolName: "web_search", text: "search" }] };
  const { title, asked } = await titled([said("user", "Weather in Oslo?"), call], { ...untitled, autoTitle: true });
  assert.deepEqual(asked, [{ checkpoint: "m", userText: "Weather in Oslo?", assistantText: "" }]);
  assert.equal(title, "Weather in Oslo?");
});

test("with Auto-title off the question is the title and no model is asked", async () => {
  const { title, asked } = await titled([said("user", "What is a mutex?"), said("assistant", "A lock.")], untitled);
  assert.equal(title, "What is a mutex?");
  assert.deepEqual(asked, []);
});

test("the end of a run asks for the title of a chat still named after its cast", () => {
  const helper = part(provider, "const nameUntitledThread", 'useAuiEvent("thread.runEnd"');
  assert.match(helper, /if \(namedAfterCast\(remoteId, title\)\) \{\s*await item\.generateTitle\(\)/);
});
