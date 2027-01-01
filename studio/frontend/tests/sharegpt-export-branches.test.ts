// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { numberedSourceMarks, withoutSourceMarks } from "../src/components/assistant-ui/citation-refs.ts";
import { characterChatTranscript } from "../src/features/characters/export-transcript.ts";
import vm from "node:vm";
import ts from "./helpers/typescript.mjs";

import * as liveThreadHead from "../src/features/chat/utils/live-thread-head.ts";
import { orderByParentChain } from "../src/features/chat/utils/message-order.ts";
import { csvDocument, CSV_MIME } from "../src/features/chat/utils/csv-export.ts";
import {
  conversationJsonlBody,
  exportFormatIncludesSiblings,
  ndjsonBody,
} from "../src/features/chat/utils/ndjson.ts";
import { readSrc } from "./helpers/kit.ts";

type StoredMessage = {
  id: string;
  parentId: string | null;
  createdAt: number;
  role: string;
  content: string | { type: "text"; text: string }[];
  metadata?: unknown;
};

type SingleExport = (threadId: string) => Promise<void>;

type Exporters = {
  exportConversationShareGPT: SingleExport;
  exportConversationRawJsonl: SingleExport;
  exportConversationMessagesJsonl: SingleExport;
  exportConversationCsv: SingleExport;
  buildThreadContent: (
    threadId: string,
    format: string,
  ) => Promise<string | null>;
};

const SOURCE = readSrc(
  "features/chat/prompt-storage/prompt-storage-dialog.tsx",
);

function sliceSource(startMarker: string, endMarker: string): string {
  const start = SOURCE.indexOf(startMarker);
  const end = SOURCE.indexOf(endMarker, start);
  assert.notEqual(start, -1, `${startMarker} must exist`);
  assert.notEqual(end, -1, `${endMarker} must exist`);
  return SOURCE.slice(start, end);
}

function storedMessages(
  rows: [id: string, parentId: string | null, role: string, content: string][],
): StoredMessage[] {
  return rows.map(([id, parentId, role, content], index) => ({
    id,
    parentId,
    createdAt: index + 1,
    role,
    content,
  }));
}

const plainText = ({ content }: StoredMessage) =>
  typeof content === "string" ? content : content.map((part) => part.text).join("");

function loadExporters(
  stored: StoredMessage[],
  downloads: string[] = [],
  onRead: () => void = () => {},
  names: string[] = [],
) {
  const javascript = ts.transpileModule(
    [
      sliceSource(
        "async function loadConversationMessages(",
        "function exportTs(",
      ),
      sliceSource("// ShareGPT training JSONL", "const loadDisplayedBranchMessages"),
      sliceSource(
        "async function buildThreadContent(",
        "export async function exportBulkConversationsMerged(",
      ),
      "globalThis.__exporters = { exportConversationShareGPT, exportConversationRawJsonl, exportConversationMessagesJsonl, exportConversationCsv, buildThreadContent };",
    ].join("\n"),
    {
      compilerOptions: {
        module: ts.ModuleKind.CommonJS,
        target: ts.ScriptTarget.ES2022,
      },
    },
  ).outputText;
  const context = {
    exports: {},
    toast: { info: () => {} },
    listStoredChatMessages: async () => {
      onRead();
      return stored;
    },
    getStoredChatThread: async () => undefined,
    settleThreadScopedSettingsForCopy: async () => {},
    ...liveThreadHead,
    savedBranchHead: () => undefined,
    orderByParentChain,
    characterChatTranscript,
    exportFormatIncludesSiblings,
    ndjsonBody,
    csvDocument,
    CSV_MIME,
    conversationJsonlBody,
    numberedSourceMarks,
    withoutSourceMarks,
    messageToText: plainText,
    messageToOpenAI: (message: StoredMessage) => [
      { role: message.role, content: plainText(message) },
    ],
    csvEscape: (value: string) => value,
    exportTs: () => "ts",
    conversationBasename: async () => "conversation",
    downloadBlob: async (body: string, name: string, mime: string) => {
      downloads.push(body);
      names.push(`${name} ${mime}`);
    },
  } as Record<string, unknown>;
  vm.runInNewContext(javascript, context);
  return context.__exporters as Exporters;
}

async function withLiveBranch<T>(
  ids: string[] | null,
  run: () => Promise<T>,
): Promise<T> {
  if (!ids) return run();
  const unregister = liveThreadHead.registerLiveThreadView({
    threads: () => ({ getState: () => ({ mainThreadId: "thread" }) }),
    threadListItem: () => ({ getState: () => ({ id: "thread", remoteId: "thread" }) }),
    thread: () => ({
      getState: () => ({ messages: ids.map((id) => ({ id })) }),
    }),
  });
  try {
    return await run();
  } finally {
    unregister();
  }
}

async function shareGptExport(
  stored: StoredMessage[],
  liveBranch: string[] | null = null,
) {
  const downloads: string[] = [];
  const exporters = loadExporters(stored, downloads);
  return withLiveBranch(liveBranch, async () => {
    await exporters.exportConversationShareGPT("thread");
    const bulk = await exporters.buildThreadContent("thread", "sharegpt");
    return { downloads, bulk };
  });
}

async function shareGptConversations(
  stored: StoredMessage[],
  liveBranch: string[] | null = null,
) {
  const { downloads, bulk } = await shareGptExport(stored, liveBranch);
  assert.ok(bulk);
  assert.deepEqual(downloads, [`${bulk}\n`]);
  return JSON.parse(bulk).conversations;
}

const regenerated = storedMessages([
  ["u1", null, "user", "Name one fruit."],
  ["a1", "u1", "assistant", "Apples."],
  ["a1-retry", "u1", "assistant", "Apples!"],
]);

test("ShareGPT exports only the regenerated reply", async () => {
  assert.deepEqual(await shareGptConversations(regenerated), [
    { from: "human", value: "Name one fruit." },
    { from: "gpt", value: "Apples!" },
  ]);
});

test("ShareGPT exports only the edited prompt and its reply", async () => {
  const edited = storedMessages([
    ["u1", null, "user", "Name one color."],
    ["a1", "u1", "assistant", "Blue."],
    ["u1-edit", null, "user", "Name one animal."],
    ["a1-edit", "u1-edit", "assistant", "Cat."],
  ]);
  assert.deepEqual(await shareGptConversations(edited), [
    { from: "human", value: "Name one animal." },
    { from: "gpt", value: "Cat." },
  ]);
});

test("ShareGPT exports the branch picked in the branch picker", async () => {
  assert.deepEqual(await shareGptConversations(regenerated, ["u1", "a1"]), [
    { from: "human", value: "Name one fruit." },
    { from: "gpt", value: "Apples." },
  ]);
  const edited = storedMessages([
    ["u1", null, "user", "Name one color."],
    ["a1", "u1", "assistant", "Blue."],
    ["u1-edit", null, "user", "Name one animal."],
    ["a1-edit", "u1-edit", "assistant", "Cat."],
  ]);
  assert.deepEqual(await shareGptConversations(edited, ["u1", "a1"]), [
    { from: "human", value: "Name one color." },
    { from: "gpt", value: "Blue." },
  ]);
});

test("ShareGPT leaves out the replaced reply while its regeneration is unsaved", async () => {
  const saved = storedMessages([
    ["u1", null, "user", "Name one fruit."],
    ["a1", "u1", "assistant", "Apples."],
  ]);
  assert.deepEqual(await shareGptConversations(saved, ["u1", "a1-retry"]), [
    { from: "human", value: "Name one fruit." },
  ]);
});

test("ShareGPT exports nothing from the replaced branch while an edited first prompt is unsaved", async () => {
  const saved = storedMessages([
    ["u1", null, "user", "Name one color."],
    ["a1", "u1", "assistant", "Blue."],
  ]);
  const { downloads, bulk } = await shareGptExport(saved, [
    "u1-edit",
    "a1-edit",
  ]);
  assert.deepEqual(downloads, []);
  assert.equal(bulk, null);
});

test("ShareGPT keeps the picked branch when the chat is switched during the export", async () => {
  const downloads: string[] = [];
  let unregister = () => {};
  const exporters = loadExporters(regenerated, downloads, () => unregister());
  unregister = liveThreadHead.registerLiveThreadView({
    threads: () => ({ getState: () => ({ mainThreadId: "thread" }) }),
    threadListItem: () => ({ getState: () => ({ id: "thread", remoteId: "thread" }) }),
    thread: () => ({
      getState: () => ({ messages: [{ id: "u1" }, { id: "a1" }] }),
    }),
  });
  try {
    await exporters.exportConversationShareGPT("thread");
  } finally {
    unregister();
  }
  assert.deepEqual(JSON.parse(downloads[0]).conversations, [
    { from: "human", value: "Name one fruit." },
    { from: "gpt", value: "Apples." },
  ]);
});

test("CSV still exports every branch", async () => {
  const csv = await loadExporters(regenerated).buildThreadContent(
    "thread",
    "csv",
  );
  assert.equal(
    csv,
    "user,Name one fruit.\nassistant,Apples!\nassistant,Apples.",
  );
});

const groupChat: StoredMessage[] = [
  ["o", "user", "[Start a new chat]", "opening"],
  ["g1", "assistant", "Hi.", "reply"],
  ["t", "user", "[Bo's turn]", "turn"],
  ["g2", "assistant", "Hey.", "reply"],
].map(([id, role, text, kind], index, rows) => ({
  id,
  parentId: index > 0 ? rows[index - 1][0] : null,
  createdAt: index + 1,
  role,
  content: [{ type: "text", text }],
  metadata: { roleplay: { kind, speakerId: id, speakerName: id } },
}));

for (const [format, single, name, roles] of [
  ["sharegpt", "exportConversationShareGPT", "conversation.jsonl application/x-ndjson", ["human", "gpt", "human", "gpt"]],
  ["jsonl-raw", "exportConversationRawJsonl", "conversation.jsonl application/x-ndjson", ["user", "assistant", "user", "assistant"]],
  ["jsonl-messages", "exportConversationMessagesJsonl", "conversation messages.jsonl application/x-ndjson", ["user", "assistant", "user", "assistant"]],
  ["csv", "exportConversationCsv", `conversation.csv ${CSV_MIME}`, ["assistant", "assistant"]],
] as const) {
  test(`a character chat exports the same ${format} alone and among many chats`, async () => {
    const downloads: string[] = [];
    const names: string[] = [];
    const exporters = loadExporters(groupChat, downloads, undefined, names);
    await exporters[single]("thread");
    assert.deepEqual(names, [name]);
    const bulk = await exporters.buildThreadContent("thread", format);
    assert.ok(bulk);
    assert.deepEqual(downloads, [
      format === "csv" ? csvDocument(["role,content", bulk]) : `${bulk}\n`,
    ]);
    const records = format === "csv"
      ? bulk.split("\n").map((line) => ({ role: line.split(",")[0] }))
      : bulk.split("\n").map((line) => JSON.parse(line));
    const turns = records[0].conversations ?? records[0].messages ?? records;
    assert.deepEqual(
      turns.map((turn: { from?: string; role?: string }) => turn.from ?? turn.role),
      roles,
    );
  });
}
