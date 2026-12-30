// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// runtime-provider.tsx cannot load under stubs, so test its ordering helper directly and pin the rest on source.

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import { orderParentsFirst } from "../src/features/chat/utils/message-order.ts";

const provider = readSrc("features/chat/runtime-provider.tsx");
const storage = readSrc("features/chat/utils/incognito-threads.ts");
const button = readSrc("features/chat/components/temporary-chat-save.tsx");
const page = readSrc("features/chat/chat-page.tsx");

type Item = { parentId: string | null; message: { id: string } };
// parentsFirst delegates to dependency-free orderParentsFirst so the isolated scope can use it directly.
const parentsFirst = new Function(
  "orderParentsFirst",
  `${stripTypeScriptTypes(provider.slice(provider.indexOf("function parentsFirst("), provider.indexOf("/** Save a temporary chat to history")))}\nreturn parentsFirst;`,
)(orderParentsFirst) as (items: Item[]) => Item[];

const item = (id: string, parentId: string | null = null): Item => ({ parentId, message: { id } });
const ids = (items: Item[]) => items.map((i) => i.message.id);

function persistBody(): string {
  const start = provider.indexOf("export async function persistTemporaryThread(");
  assert.ok(start > 0, "persistTemporaryThread not found");
  return provider.slice(start, provider.indexOf("function createStudioDbAdapter(", start));
}

test("every message is saved after its parent, on every branch", () => {
  // the input covers a regenerated reply and a child listed before its parent.
  const ordered = ids(
    parentsFirst([item("a2", "u2"), item("u1"), item("a1", "u1"), item("u2", "a1"), item("b1", "u1")]),
  );
  assert.deepEqual([...ordered].sort(), ["a1", "a2", "b1", "u1", "u2"]);
  for (const [child, parent] of [["a1", "u1"], ["b1", "u1"], ["u2", "a1"], ["a2", "u2"]]) {
    assert.ok(ordered.indexOf(parent) < ordered.indexOf(child), `${parent} before ${child}`);
  }
});

test("a parent missing from the export does not drop the message", () => {
  assert.deepEqual(ids(parentsFirst([item("x", "gone"), item("y")])), ["x", "y"]);
});

test("the thread stops being temporary before writing, and goes back if the save fails", () => {
  const body = persistBody();
  assert.match(storage, /export function unmarkThreadIncognito\(threadId: string\): void \{\s*incognitoThreadIds\.delete\(threadId\);/);
  assert.ok(body.indexOf("unmarkThreadIncognito(threadId)") < body.indexOf("await ensureThreadRecord("));
  assert.match(body, /\} catch \(error\) \{\s*markThreadIncognito\(threadId\);\s*throw error;/);
  assert.match(body, /incognito: false,/);
});

test("messages are written in one batch, so a failure cannot leave a truncated chat", () => {
  const body = persistBody();
  assert.match(body, /await syncStoredChatMessages\(threadId, records, \{ pruneMissing: false \}\);/);
  assert.doesNotMatch(body, /saveStoredChatMessage\(/);
  assert.ok(body.indexOf("await ensureThreadRecord(") < body.indexOf("await syncStoredChatMessages("));
});

test("a saved chat that recorded no other model keeps the one it started on, not the one loaded at save time", () => {
  const ensure = provider.slice(
    provider.indexOf("export async function ensureThreadRecord({"),
    provider.indexOf("/** Parents before children"),
  );
  assert.equal(ensure.match(/markThreadIncognito\(threadId\);\s*temporaryThreadCreation\.set\(threadId, creation\);/g)?.length, 2);
  const body = persistBody();
  assert.match(body, /const creation = temporaryThreadCreation\.get\(threadId\);/);
  assert.match(body, /modelId: creation\.modelId,\s*modelGgufVariant: creation\.modelGgufVariant,/);
  assert.match(body, /createdAt:\s*creation\?\.createdAt \?\?/);
});

test("saving waits for queued prompts, whose temporary tag would still discard them", () => {
  assert.match(button, /Object\.values\(s\.byThreadId\)\.some\(\(entry\) => entry\.temporary\)/);
  assert.match(button, /const canSave =\s*target\.hasMessages && !target\.running && !target\.queued && !saving;/);
});

test("the save covers the whole branch tree, not only the visible path", () => {
  assert.match(button, /save: \(\) => saveTemporaryChat\(aui\),/);
  assert.match(persistBody(), /parentId: parentId \?\? null,/);
});

test("the save menu shows only in a temporary single chat with messages, and saves a finished reply", () => {
  assert.match(page, /view\.mode === "single" && incognito \? \(\s*<SaveTemporaryChatMenu/);
  assert.match(button, /\{target\.hasMessages \? \(\s*<DropdownMenu>/);
  assert.match(button, /\{canSave \? \(\s*<DropdownMenuItem/);
});

test("Don't show again is remembered only once a save succeeds", () => {
  const save = button.slice(button.indexOf("const save = async () => {"), button.indexOf("return (\n"));
  assert.ok(save.indexOf("await target.save()") < save.indexOf("if (dontShowAgain) rememberSkipConfirm()"));
  assert.doesNotMatch(save.slice(save.indexOf("catch")), /rememberSkipConfirm/);
  assert.match(button, /if \(skipConfirm\(\)\) void save\(\);\s*else setOpen\(true\);/);
});

type Original = { sha256: string; sizeBytes: number };
type Attachment = { id: string; name: string; file?: unknown; original?: Original };
type Exported = {
  headId: string;
  messages: { parentId: string | null; message: { id: string; role: string; attachments?: Attachment[] } }[];
};
const originals = loadWithStubs<{
  savedAttachmentOriginals: (records: { id: string; attachments?: unknown[] }[]) => Map<string, Map<string, Original>>;
  withSavedAttachmentOriginals: (exported: Exported, saved: Map<string, Map<string, Original>>) => Exported | null;
}>(new URL("../src/features/chat/attachment-originals.ts", import.meta.url), {
  "./api/chat-api": {},
  "@/lib/audio-utils": {},
  "@/lib/base64-bytes": {},
  "./utils/project-files": {},
});
const docx: Original = { sha256: "a".repeat(64), sizeBytes: 36_587 };

test("the open thread gets the originals the save uploaded, so the next autosave keeps them", () => {
  const file = new Blob(["docx"]);
  const exported: Exported = {
    headId: "a2",
    messages: [
      { parentId: null, message: { id: "u1", role: "user", attachments: [{ id: "doc", name: "r.docx", file }, { id: "txt", name: "n.txt" }] } },
      { parentId: "u1", message: { id: "a1", role: "assistant" } },
      { parentId: "a1", message: { id: "u2", role: "user", attachments: [{ id: "doc", name: "same id elsewhere", file }] } },
    ],
  };
  const saved = originals.savedAttachmentOriginals([
    { id: "u1", attachments: [{ id: "doc", name: "r.docx", original: docx }, { id: "txt", name: "n.txt" }] },
    { id: "a1" },
  ]);
  const patched = originals.withSavedAttachmentOriginals(exported, saved);
  assert.ok(patched);
  assert.equal(patched.headId, "a2");
  assert.deepEqual(patched.messages[0]!.message.attachments, [
    { id: "doc", name: "r.docx", original: docx },
    { id: "txt", name: "n.txt" },
  ]);
  assert.equal(patched.messages[2], exported.messages[2]);
  assert.equal(patched.messages[1], exported.messages[1]);
  assert.equal(exported.messages[0]!.message.attachments![0]!.file, file, "the export is not mutated");
});

test("a thread that already has every saved original is not re-imported", () => {
  const exported: Exported = {
    headId: "u1",
    messages: [{ parentId: null, message: { id: "u1", role: "user", attachments: [{ id: "doc", name: "r.docx", original: docx }] } }],
  };
  const saved = originals.savedAttachmentOriginals([{ id: "u1", attachments: [{ id: "doc", original: docx }] }]);
  assert.equal(originals.withSavedAttachmentOriginals(exported, saved), null);
  assert.equal(originals.withSavedAttachmentOriginals(exported, new Map()), null);
});

function saveWorld() {
  let finishUpload!: (saved: Map<string, Map<string, Original>>) => void;
  const persisted: { threadId: string; messages: unknown }[] = [];
  const events: string[] = [];
  const refreshed: string[] = [];
  const chats: Record<string, Exported> = {
    "temp-1": {
      headId: "u1",
      messages: [{ parentId: null, message: { id: "u1", role: "user", attachments: [{ id: "doc", name: "r.docx", file: {} }] } }],
    },
    "temp-2": { headId: "v1", messages: [{ parentId: null, message: { id: "v1", role: "user" } }] },
  };
  let shown = "temp-1";
  const aui = {
    threadListItem: () => ({
      getState: () => ({ remoteId: shown }),
      generateTitle: () => events.push(`title ${shown}`),
    }),
    thread: () => ({
      export: () => chats[shown]!,
      import: (data: Exported) => {
        events.push(`import ${shown}`);
        chats[shown] = data;
      },
    }),
  };
  const { saveTemporaryChat } = loadWithStubs<{ saveTemporaryChat: (aui: unknown) => Promise<void> }>(
    new URL("../src/features/chat/utils/save-temporary-chat.ts", import.meta.url),
    {
      "@/lib/gallery-flags": { notifyGalleryChanged: (kind: string) => refreshed.push(kind) },
      "../attachment-originals": originals,
      "../live/live-pages": { livePages: { keep: (threadId: string) => events.push(`pages ${threadId}`) } },
      "../runtime-provider": {
        persistTemporaryThread: (args: { threadId: string; messages: unknown }) => {
          persisted.push(args);
          return new Promise((resolve) => (finishUpload = resolve));
        },
      },
      "../stores/chat-runtime-store": {
        useChatRuntimeStore: { getState: () => ({ setIncognito: (on: boolean) => events.push(`incognito ${on} ${shown}`) }) },
      },
      "./chat-history-storage": { isThreadIncognito: (id: string) => id.startsWith("temp-") },
    },
  );
  const saved = new Map([["u1", new Map([["doc", docx]])]]);
  return {
    chats,
    events,
    refreshed,
    persisted,
    save: () => saveTemporaryChat(aui),
    show: (id: string) => (shown = id),
    finish: () => finishUpload(saved),
  };
}

test("a save gives the shown chat the uploaded originals, then leaves temporary mode and titles it", async () => {
  const world = saveWorld();
  const pending = world.save();
  assert.equal(world.persisted[0]!.threadId, "temp-1");
  assert.equal(world.persisted[0]!.messages, world.chats["temp-1"]!.messages, "the whole export is saved");
  assert.deepEqual(world.refreshed, []);
  world.finish();
  await pending;
  assert.deepEqual(world.refreshed, ["images", "videos", "audio"]);
  assert.deepEqual(world.events, ["pages temp-1", "import temp-1", "incognito false temp-1", "title temp-1"]);
  assert.deepEqual(world.chats["temp-1"]!.messages[0]!.message.attachments, [{ id: "doc", name: "r.docx", original: docx }]);
});

test("opening another temporary chat during the save leaves that chat untouched", async () => {
  const world = saveWorld();
  const second = world.chats["temp-2"];
  const pending = world.save();
  world.show("temp-2");
  world.finish();
  await pending;
  assert.deepEqual(world.events, ["pages temp-1"]);
  assert.deepEqual(world.refreshed, ["images", "videos", "audio"]);
  assert.equal(world.chats["temp-2"], second);
});

test("a temporary chat's requests say so, which keeps what it makes out of Images and Audio; a side chat's do not", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  const value = adapter.match(/const temporaryChatField =\s*([^;]+);/)?.[1];
  assert.ok(value, "the temporary mark is never made");
  const field = new Function("browserTemporary", "options", "SIDE_CHAT_TOOL_SCOPE", `return ${value};`);
  assert.deepEqual(field(true, {}, "side"), { temporary_chat: true });
  assert.deepEqual(field(true, { toolScope: "side" }, "side"), {});
  assert.deepEqual(field(false, {}, "side"), {});
  assert.match(adapter, /requestPayload = \{ \.\.\.requestPayload, \.\.\.temporaryChatField \};/);
  // A speech model's reply has a request of its own.
  const speech = adapter.slice(adapter.indexOf("await generateAudio("));
  assert.match(speech.slice(0, speech.indexOf("runSignal")), /\.\.\.temporaryChatField,/);
});

test("what is edited before the first message goes with the chat that message starts, and with no other", async () => {
  const { temporaryChatDraft, takeTemporaryChatDraft } = await import("../src/features/chat/utils/temporary-chat-draft.ts");
  assert.deepEqual(takeTemporaryChatDraft(1), {}, "nothing was edited");
  const first = temporaryChatDraft(1);
  assert.match(first, /^[A-Za-z0-9_-]{8,64}$/);
  assert.equal(temporaryChatDraft(1), first);
  assert.deepEqual(takeTemporaryChatDraft(1), { temporary_chat_draft: first });
  assert.notEqual(temporaryChatDraft(1), first);
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /temporaryDraftField = startsChat && temporaryChatField\.temporary_chat \? takeTemporaryChatDraft\(draftEpoch\) : \{\};/);
  assert.match(adapter, /requestPayload = \{ \.\.\.requestPayload, \.\.\.temporaryDraftField \};/);
  assert.match(readSrc("components/assistant-ui/session-images.ts"), /activeThreadId \?\? temporaryChatDraft\(draftEpoch\)/);
});

test("a recording transcribed into a temporary chat is not saved to Audio's history", () => {
  const upload = readSrc("features/chat/hooks/use-chat-audio-upload.ts");
  assert.match(upload, /persist: !useChatRuntimeStore\.getState\(\)\.incognito,/);
  assert.match(readSrc("features/audio/transcribe-recording.ts"), /\.\.\.options,/);
  assert.match(readSrc("features/audio/transcribe-api.ts"), /options\.persist === false && \{ persist: false \}/);
});
