// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { numberedSourceMarks, withoutSourceMarks } from "../src/components/assistant-ui/citation-refs.ts";
import { characterChatTranscript } from "../src/features/characters/export-transcript.ts";
import vm from "node:vm";
import ts from "./helpers/typescript.mjs";

import { stripSearchImageTokens } from "../src/features/chat/search-images/search-images.ts";
import * as conversationHtml from "../src/features/chat/utils/conversation-html.ts";
import {
  buildConversationMarkdown,
  contentBlocksToMarkdownBlocks,
  renderConversationBlocks,
} from "../src/features/chat/utils/conversation-markdown.ts";
import {
  createConversationMarkdownBuilder,
  createConversationMarkdownExporter,
} from "../src/features/chat/utils/conversation-markdown-export.ts";
import { orderByParentChain } from "../src/features/chat/utils/message-order.ts";
import { unwrapPastedTextContent } from "../src/features/chat/utils/pasted-text.ts";
import { conversationModelLabel } from "../src/features/chat/utils/conversation-markdown-export.ts";
import { replyModel } from "../src/features/chat/model-switch.ts";
import { readSrc } from "./helpers/kit.ts";

const DIALOG = readSrc("features/chat/prompt-storage/prompt-storage-dialog.tsx");

const PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
const JPEG = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ==";

const TURNS = [
  {
    id: "u1",
    parentId: null,
    role: "user",
    content: [
      { type: "text", text: "What is wrong in this chart?" },
      { type: "image", image: PNG },
    ],
  },
  {
    id: "a1",
    parentId: "u1",
    role: "assistant",
    content: [{ type: "text", text: "The y axis starts at 50." }],
    metadata: {
      responseDetails: { modelId: "unsloth/Qwen3-8B-GGUF", modelLabel: "Qwen3-8B-GGUF" },
      modelStamp: { modelId: "unsloth/Qwen3-8B-GGUF", ggufVariant: "UD-Q4_K_XL" },
    },
  },
  {
    id: "u2",
    parentId: "a1",
    role: "user",
    content: [{ type: "text", text: "And this photo?" }],
    attachments: [{ id: "att", type: "image", content: [{ type: "image", image: JPEG }] }],
  },
  {
    id: "a2",
    parentId: "u2",
    role: "assistant",
    content: [
      { type: "text", text: "Here it is again:" },
      { type: "image", image: PNG },
      { type: "image", image: "https://example.com/remote.png" },
    ],
    metadata: { modelStamp: { modelId: "unsloth/orpheus-3b-0.1-ft-GGUF", label: "orpheus-3b-0.1-ft" } },
  },
].map((turn, index) => ({ ...turn, threadId: "t", createdAt: index + 1 }));

function slice(source: string, startMarker: string, endMarker: string): string {
  const start = source.indexOf(startMarker);
  const end = source.indexOf(endMarker, start);
  assert.notEqual(start, -1, `${startMarker} must exist`);
  assert.notEqual(end, -1, `${endMarker} must exist`);
  return source.slice(start, end);
}

async function exportedBodies(turns: unknown[] = TURNS) {
  const javascript = ts.transpileModule(
    [
      slice(DIALOG, "function contentBlocksToText(", "/** A sidebar row as one markdown document."),
      "globalThis.__exporters = { exportConversationHtml, exportConversationPdf };",
    ].join("\n"),
    {
      compilerOptions: {
        module: ts.ModuleKind.CommonJS,
        target: ts.ScriptTarget.ES2022,
      },
    },
  ).outputText;
  const html: string[] = [];
  const pdf: string[] = [];
  const pdfModels: (string | undefined)[] = [];
  const context = {
    exports: {},
    toast: { info: () => {}, loading: () => 0, dismiss: () => {} },
    listStoredChatMessages: async () => turns,
    getStoredChatThread: async () => ({ id: "t", title: "Chart", createdAt: 0, settings: {}, modelId: "unsloth/Qwen3-0.6B" }),
    settleThreadScopedSettingsForCopy: async () => {},
    threadScopedDefault: () => "",
    resolveChatInstructions: async () => "",
    liveThreadBranch: () => null,
    savedBranchHead: () => undefined,
    conversationExportBasename: () => "chart",
    conversationModelLabel,
    replyModel,
    orderByParentChain,
    characterChatTranscript,
    numberedSourceMarks,
    withoutSourceMarks,
    unwrapPastedTextContent,
    toolResultModelText: (result: unknown) => result,
    contentBlocksToMarkdownBlocks,
    renderConversationBlocks,
    buildConversationMarkdown,
    createConversationMarkdownBuilder,
    createConversationMarkdownExporter,
    stripSearchImageTokens,
    ...conversationHtml,
    downloadBlob: async (body: string) => {
      html.push(body);
    },
    renderConversationPdf: async (_title: string, body: string, model?: string) => {
      pdf.push(body);
      pdfModels.push(model);
      return new Uint8Array();
    },
  } as Record<string, unknown>;
  vm.runInNewContext(javascript, context);
  const exporters = context.__exporters as {
    exportConversationHtml: (threadId: string) => Promise<void>;
    exportConversationPdf: (threadId: string) => Promise<void>;
  };
  await exporters.exportConversationHtml("t");
  await exporters.exportConversationPdf("t");
  return { html: html[0] as string, pdf: pdf[0] as string, pdfModel: pdfModels[0] };
}

test("HTML and PDF chat exports keep the pictures in the chat", async () => {
  const { html, pdf } = await exportedBodies();
  for (const document of [html, pdf]) {
    assert.ok(document.includes(`<img src="${PNG}"`));
    assert.ok(document.includes(`<img src="${JPEG}"`));
    assert.equal(document.split(`<img src="${PNG}"`).length - 1, 2);
    assert.ok(document.includes("What is wrong in this chart?"));
    assert.ok(document.includes("And this photo?"));
    assert.ok(document.includes("Here it is again:"));
    assert.doesNotMatch(document, /<img src="https/);
    assert.equal(document.split("[image attachment]").length - 1, 1);
  }
});

test("saved replies name their model in HTML and PDF exports", async () => {
  const { html, pdf } = await exportedBodies();
  for (const document of [html, pdf]) {
    assert.ok(document.includes('<h3 class="role model-name">Qwen3-8B <span class="quant">UD-Q4_K_XL</span></h3>'));
    assert.ok(document.includes('<h3 class="role model-name">orpheus-3b-0.1-ft</h3>'));
  }
});

test("the PDF header names the chat's model only when no reply names its own", async () => {
  assert.equal((await exportedBodies()).pdfModel, undefined);
  const unlabelled = TURNS.map(({ metadata: _metadata, ...turn }) => turn);
  assert.equal((await exportedBodies(unlabelled)).pdfModel, "Qwen3-0.6B");
});

test("HTML and PDF exports number source marks and keep them in code", async () => {
  const text = "Use `values[source:3]`. Rent 【source:2】.";
  const { html, pdf } = await exportedBodies([
    ...TURNS,
    { ...TURNS.at(-1), role: "assistant", content: [{ type: "text", text }] },
  ] as typeof TURNS);
  for (const document of [html, pdf]) {
    assert.ok(document.includes("values[source:3]"));
    assert.ok(document.includes("Rent [2]."));
  }
});
