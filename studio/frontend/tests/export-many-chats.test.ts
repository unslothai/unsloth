// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import vm from "node:vm";
import { strToU8, zipSync } from "fflate";
import { createConversationMarkdownBuilder } from "../src/features/chat/utils/conversation-markdown-export.ts";
import { csvDocument } from "../src/features/chat/utils/csv-export.ts";
import { zipEntryPaths } from "../src/features/chat/utils/export-file-names.ts";
import {
  conversationJsonlBody,
  exportFormatIncludesSiblings,
  ndjsonBody,
} from "../src/features/chat/utils/ndjson.ts";
import { planChatItemSources } from "../src/features/chat/utils/project-source-plan.ts";
import { runWithConcurrency } from "../src/features/chat/utils/run-with-concurrency.ts";
import { zipFiles } from "../src/features/chat/utils/zip-files.ts";
import { readSrc } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";

const SOURCE = readSrc(
  "features/chat/prompt-storage/prompt-storage-dialog.tsx",
);

function between(from: string, to: string): string {
  const start = SOURCE.indexOf(from);
  const end = SOURCE.indexOf(to, start);
  assert.ok(start >= 0 && end > start, `${from} to ${to}`);
  return SOURCE.slice(start, end);
}

const CODE = ts.transpileModule(
  [
    between("async function loadConversationMessages(", "function exportTs("),
    between(
      "const loadDisplayedBranchMessages =",
      "export const exportConversationMarkdown =",
    ),
    between("async function buildThreadContent(", "function csvMessageRows("),
    between("function csvHeader(", "function exportMime("),
    between("/** Thread titles,", "const SCOPE_BASENAMES"),
    "globalThis.__separate = exportBulkConversationsSeparate;",
  ].join("\n"),
  {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
    },
  },
).outputText;

const IDS = Array.from({ length: 14 }, (_, i) => `c${i}`);
const EMPTY = "c4";

async function exportZip(
  format: string,
  { fails, known = true }: { fails?: string; known?: boolean } = {},
) {
  const messageReads: string[] = [];
  const threadReads: string[] = [];
  const toasts: string[] = [];
  const zips: Record<string, Uint8Array>[] = [];
  let reading = 0;
  let most = 0;
  const thread = (id: string) => ({
    id,
    title: "Same title",
    createdAt: 0,
    projectId: null,
    settings: {},
  });
  const context: Record<string, unknown> = {
    exports: {},
    require: () => ({ strToU8 }),
    toast: { info: (text: string) => toasts.push(text) },
    listStoredChatMessages: async (id: string) => {
      messageReads.push(id);
      most = Math.max(most, ++reading);
      // Later chats answer first.
      await new Promise((done) => setTimeout(done, 20 - IDS.indexOf(id)));
      reading--;
      if (id === fails) throw new Error("offline");
      return id === EMPTY
        ? []
        : [
            {
              id: `${id}-u`,
              role: "user",
              content: `question of ${id}`,
              createdAt: 1,
            },
          ];
    },
    getStoredChatThread: async (id: string) => {
      threadReads.push(id);
      return thread(id);
    },
    settleThreadScopedSettingsForCopy: async () => {},
    resolveChatInstructions: async (id: string) => `Rules of ${id}`,
    threadScopedDefault: () => "",
    liveThreadBranch: () => null,
    savedBranchHead: () => undefined,
    orderByParentChain: (rows: unknown) => rows,
    characterChatTranscript: () => null,
    createConversationMarkdownBuilder,
    messageToMarkdown: (msg: { content: unknown }) =>
      typeof msg.content === "string"
        ? msg.content
        : (msg.content as { text: string }[])[0].text,
    messageToOpenAI: (msg: { role: string; content: unknown }) => [
      { role: msg.role, content: msg.content },
    ],
    conversationJsonlBody,
    exportFormatIncludesSiblings,
    ndjsonBody,
    csvDocument,
    runWithConcurrency,
    planChatItemSources,
    zipEntryPaths,
    listChatProjects: async () => [],
    zipFiles: async (files: Record<string, Uint8Array>) => {
      zips.push(files);
      return new Uint8Array();
    },
    downloadBlob: async () => {},
  };
  vm.runInNewContext(CODE, context);
  const separate = context.__separate as (...args: unknown[]) => Promise<void>;
  const error = await separate(
    IDS,
    format,
    "chats",
    known ? IDS.map(thread) : undefined,
  ).then(
    () => null,
    (reason: Error) => reason.message,
  );
  const files = zips.map((zip) =>
    Object.entries(zip).map(([name, body]) => [
      name,
      new TextDecoder().decode(body),
    ]),
  );
  return { messageReads, threadReads, toasts, files: files[0], error, most };
}

for (const format of ["markdown", "jsonl-raw"]) {
  test(`${format}: a zip of many chats reads each chat once, a few at a time, and keeps their order`, async () => {
    const { messageReads, threadReads, toasts, files, error, most } =
      await exportZip(format);
    assert.equal(error, null);
    assert.deepEqual(messageReads, IDS);
    assert.deepEqual([...threadReads].sort(), [...IDS].sort());
    assert.equal(most, 5);
    assert.deepEqual(toasts, ["No messages in this conversation to export."]);
    const kept = IDS.filter((id) => id !== EMPTY);
    const ext = format === "markdown" ? "md" : "jsonl";
    assert.deepEqual(
      files.map(([name]) => name),
      kept.map((id) =>
        id === "c0"
          ? `Same title.${ext}`
          : `Same title (${IDS.indexOf(id) + 1}).${ext}`,
      ),
    );
    kept.forEach((id, i) => {
      assert.match(files[i][1], new RegExp(`Rules of ${id}\\b`));
      assert.match(files[i][1], new RegExp(`question of ${id}\\b`));
    });
  });
}

test("chats picked by id read their record once more for the file names", async () => {
  const { threadReads, files } = await exportZip("jsonl-raw", { known: false });
  assert.equal(threadReads.length, 2 * IDS.length);
  assert.equal(files.length, IDS.length - 1);
});

test("a chat that cannot be read fails the export when its turn comes", async () => {
  const early = await exportZip("jsonl-raw", { fails: "c3" });
  assert.deepEqual(
    [early.error, early.files, early.toasts],
    ["offline", undefined, []],
  );
  assert.ok(
    early.messageReads.length <= 8,
    "no chat beyond the ones already asked for",
  );
  const late = await exportZip("jsonl-raw", { fails: "c6" });
  assert.deepEqual(
    [late.error, late.files, late.toasts.length],
    ["offline", undefined, 1],
  );
});

test("the zip is written in a worker, and on the page when none runs", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now: Date.UTC(2026, 0, 1) });
  const files = {
    "a/b.md": strToU8("one ".repeat(500)),
    "c.md": strToU8("two"),
  };
  const page = globalThis as { Worker?: unknown };
  const fake = (
    post: (
      worker: {
        onmessage?: (event: object) => void;
        onerror?: (event: object) => void;
        onmessageerror?: (event: object) => void;
      },
      data: typeof files,
    ) => void,
  ) => {
    const calls: string[] = [];
    page.Worker = class {
      postMessage(data: typeof files) {
        calls.push("post");
        queueMicrotask(() => post(this, data));
      }
      terminate() {
        calls.push("terminate");
      }
    };
    return calls;
  };
  const own = page.Worker;
  t.after(() => (page.Worker = own));
  const done = new Uint8Array([1, 2]);
  let calls = fake((worker) => worker.onmessage?.({ data: done }));
  assert.equal(await zipFiles(files), done);
  assert.deepEqual(calls, ["post", "terminate"]);
  calls = fake((worker) => worker.onerror?.({}));
  assert.deepEqual(await zipFiles(files), zipSync(files));
  calls = fake((worker) => worker.onmessageerror?.({}));
  assert.deepEqual(await zipFiles(files), zipSync(files));
  assert.deepEqual(calls, ["post", "terminate"]);
  page.Worker = undefined;
  assert.deepEqual(await zipFiles(files), zipSync(files));
});
