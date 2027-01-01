// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import * as drafts from "../src/features/chat/utils/composer-draft.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import ts from "./helpers/typescript.mjs";

register("./store-settings-resolver.mjs", import.meta.url);
const { useChatRuntimeStore } = await import("../src/features/chat/stores/chat-runtime-store.ts");

const thread = readSrc("components/assistant-ui/thread.tsx");
const page = readSrc("features/chat/chat-page.tsx");

function between(source: string, from: string, to: string): string {
  const start = source.indexOf(from);
  const end = source.indexOf(to, start);
  assert.ok(start >= 0 && end > start, from);
  return source.slice(start, end);
}

function run(code: string, scope: Record<string, unknown>): unknown {
  const js = ts.transpileModule(code, { compilerOptions: { target: ts.ScriptTarget.ES2022 } }).outputText;
  return new Function(...Object.keys(scope), js)(...Object.values(scope));
}

test("turning Temporary on or off gives no draft up by itself, as a chat saved to history goes on", () => {
  const { setIncognito, giveUpDraft } = useChatRuntimeStore.getState();
  const epoch = () => useChatRuntimeStore.getState().draftEpoch;
  const first = epoch();
  setIncognito(false);
  setIncognito(true);
  assert.equal(epoch(), first);
  setIncognito(false);
  assert.equal(epoch(), first);
  giveUpDraft();
  assert.equal(epoch(), first + 1);
});

test("a New chat never shows with the project of the chat before it, not even at first", () => {
  type Search = { new?: string; project?: string };
  const code = `${between(page, "  const [currentProjectId, setCurrentProjectId] = useState", "  const {\n    projects,")}
    return [currentProjectId, setCurrentProjectId];`;
  const slots: { value: unknown }[] = [];
  // As React does: state set while rendering renders again before anything is shown.
  const show = (search: Search) => {
    let again = true;
    let shown: [string | null, (id: string | null) => void];
    do {
      again = false;
      let at = 0;
      const useState = (first: unknown) => {
        const slot = (slots[at++] ??= { value: first });
        return [slot.value, (next: unknown) => void ((again ||= next !== slot.value), (slot.value = next))];
      };
      shown = run(code, { search, useState }) as typeof shown;
    } while (again);
    return shown;
  };
  assert.equal(show({ project: "p1" })[0], "p1");
  assert.equal(show({ new: "a" })[0], null, "from the project's page");
  assert.equal(show({ new: "b", project: "p2" })[0], "p2", "back to a chat whose folder was chosen");
  const [none, move] = show({ new: "c" });
  assert.equal(none, null);
  move("p3");
  assert.equal(show({ new: "c" })[0], "p3", "moved to a project while it is open");
});

const inBox = (from: string, to: string) => {
  const start = thread.indexOf(from);
  assert.ok(start >= 0, from);
  const code = thread.slice(start + from.length, thread.indexOf(to, start));
  return (state: Record<string, unknown>) => run(`return (${code});`, state);
};

test("a recording belongs to the unsent chat it was given to, and to a chat once it has messages", () => {
  const owner = inBox("useChatAudioUpload({\n    owner: ", ",\n    chatId");
  const unsent = { composerIdentity: "local", draftEpoch: 1, draftEmpty: true, inSideChat: false };
  assert.notEqual(owner(unsent), owner({ ...unsent, draftEpoch: 2 }), "the next unsent chat has the same thread");
  const sent = { ...unsent, draftEmpty: false };
  assert.equal(owner(sent), owner({ ...sent, draftEpoch: 2 }), "a temporary chat saved to history");
  const side = { ...unsent, inSideChat: true };
  assert.equal(owner(side), owner({ ...side, draftEpoch: 2 }), "New chat beside a side chat");
});

test("a refused recording can still be transcribed once its chat is sent, but not in the next unsent chat", () => {
  const drain = readSrc("components/assistant-ui/use-native-attachment-drain.ts");
  const source = between(drain, "const sentOwners =", "export function useNativeAttachmentDrain").replace("export function", "function");
  const nativeAttachmentOwner = run(source + "return nativeAttachmentOwner;", {}) as (id: string, epoch: number, sent: boolean) => string;
  const target = inBox("const recordingOwner = ", ";\n");
  const owner = (epoch: number, sent = false, inSideChat = false) =>
    target({ composerIdentity: "local", inSideChat, nativeDrop: { owner: nativeAttachmentOwner("local", epoch, sent) } });
  const unsent = owner(1);
  assert.notEqual(unsent, owner(2));
  assert.equal(owner(1, false, true), owner(2, false, true), "New chat beside a side chat");
  assert.equal(owner(1, true), unsent);
  assert.equal(owner(2, true), unsent);
});

test("unsent files are not put into the saved chat that is about to show", () => {
  const key = inBox("useDraftFiles(", ", draftScope");
  const box = { requestedThread: "local", composerIdentity: "local", composerDraftClosed: () => false, draftThreadId: "__new__", shownDraftKey: "slot" };
  assert.equal(key(box), "slot");
  assert.equal(key({ ...box, requestedThread: "saved" }), null);
});

test("Chat about this gives up the last draft, and gets its own only while New chat is unfinished", async () => {
  const done: string[] = [];
  const { startLibraryChat } = loadWithStubs<{ startLibraryChat: (navigate: unknown, handoff: object) => void }>(
    new URL("../src/features/library/start-chat.ts", import.meta.url),
    {
      "@/features/auth": {},
      "@/i18n": {},
      "@/lib/prompt-text": {},
      "@/lib/toast": {},
      "@/lib/video-utils": {},
      "@/features/chat/image-normalize": {},
      "@/features/chat/stores/chat-preferences-store": { useChatPreferencesStore: { getState: () => ({ shareComposerDraft: false }) } },
      "@/features/chat/stores/chat-runtime-store": { useChatRuntimeStore },
      "@/features/chat/utils/composer-draft": drafts,
      "@/features/chat/utils/draft-files": { draftFiles: async () => [], sameFile: () => false },
      "@/features/chat/utils/temporary-chat-default": { newChatsStartTemporary: () => false },
      "@/features/model-picker/model-config/model-config-handoff": { createModelConfigHandoffRequestId: () => "nonce" },
      "./chat-handoff-store": {},
    },
  );
  const before = useChatRuntimeStore.getState().draftEpoch;
  for (const waiting of ["", "When is the rent due?"]) {
    drafts.stageComposerDraft(drafts.composerDraftKey(drafts.NEW_CHAT_DRAFT_ID), waiting);
    startLibraryChat(({ search }: { search: { new: string } }) => {
      done.push(`${search.new} at ${useChatRuntimeStore.getState().draftEpoch - before}, own draft ${drafts.isQueryDraftId(search.new)}`);
      return new Promise(() => {});
    }, { files: [] });
    await new Promise(setImmediate);
  }
  assert.deepEqual(done, ["nonce at 1, own draft false", "library-nonce at 2, own draft true"]);
});

test("a project file picked for one unsent chat is not added to the next, but still reaches a side or a saved chat", () => {
  const code = between(thread, "            const pickOwner = ", "\n          }}");
  const drain = readSrc("components/assistant-ui/use-native-attachment-drain.ts");
  const source = between(drain, "const sentOwners =", "export function useNativeAttachmentDrain").replace("export function", "function");
  for (const [detached, savedAt, kept] of [[false, "never", false], [true, "never", true], [false, "before", true], [false, "during", true], [false, "later draft", false]] as const) {
    const nativeAttachmentOwner = run(source + "return nativeAttachmentOwner;", {}) as (id: string, epoch: number, sent: boolean) => string;
    let remoteId = savedAt === "before" ? "saved" : undefined;
    const chat = { draftEpoch: 0 };
    let shown = "local";
    let sameChat = () => true;
    run(code, {
      nativeAttachmentOwner,
      aui: { threadListItem: () => ({ getState: () => ({ id: shown, remoteId }) }), composer: () => ({}) },
      useChatRuntimeStore: { getState: () => chat },
      pickProjectFile: async (...args: unknown[]) => void (sameChat = args[4] as typeof sameChat),
      detached,
      path: "notes.txt",
      inputRef: {},
      setPlusText: () => {},
    });
    assert.equal(sameChat(), true);
    if (savedAt === "during") {
      remoteId = "persisted";
      nativeAttachmentOwner(shown, chat.draftEpoch, true);
    }
    chat.draftEpoch += 1;
    if (savedAt === "later draft") remoteId = "other";
    assert.equal(sameChat(), kept, `side ${detached}, saved ${savedAt}`);
    shown = "other";
    assert.equal(sameChat(), false);
  }
});
