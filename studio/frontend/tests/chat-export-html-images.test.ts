// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { characterChatTranscript } from "../src/features/characters/export-transcript.ts";
import vm from "node:vm";
import ts from "./helpers/typescript.mjs";

import { SANDBOX_FILE_TOOLS, isSandboxToolResult } from "../src/components/assistant-ui/sandbox-files.ts";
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
import {
  conversationExportBasename,
  conversationModelLabel,
} from "../src/features/chat/utils/conversation-markdown-export.ts";
import { planChatItemSources } from "../src/features/chat/utils/project-source-plan.ts";
import { replyModel } from "../src/features/chat/model-switch.ts";
import {
  DEFAULT_PDF_EXPORT_PREFS,
  type PdfExportOptions,
  pdfMessageKept,
  pdfMessagePreview,
  withoutModelNames,
} from "../src/features/chat/utils/pdf-export-options.ts";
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

async function exportedBodies(
  turns: unknown[] = TURNS,
  pdfOptions: PdfExportOptions | null = DEFAULT_PDF_EXPORT_PREFS,
  threadFields: Record<string, unknown> = {},
) {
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
  const pdfBranding: boolean[] = [];
  const names: string[] = [];
  const dialogRequests: { title: string; rows: { index: number; role: string; preview: string; thinkingOnly?: boolean }[]; hasThinking: boolean; hasModel: boolean }[] = [];
  const context = {
    exports: {},
    toast: { info: () => {}, loading: () => 0, dismiss: () => {} },
    listStoredChatMessages: async () => turns,
    getStoredChatThread: async () => ({ id: "t", title: "Chart", createdAt: 0, settings: {}, modelId: "unsloth/Qwen3-0.6B", ...threadFields }),
    settleThreadScopedSettingsForCopy: async () => {},
    threadScopedDefault: () => "",
    resolveChatInstructions: async () => "",
    liveThreadBranch: () => null,
    savedBranchHead: () => undefined,
    conversationExportBasename,
    planChatItemSources,
    listStoredChatThreads: async () => [
      { id: "t", modelId: "unsloth/Qwen3-0.6B", modelType: "model1" },
      { id: "t2", modelId: "unsloth/Qwen3-8B", modelType: "model2" },
    ],
    conversationModelLabel,
    replyModel,
    orderByParentChain,
    characterChatTranscript,
    unwrapPastedTextContent,
    toolResultModelText: (result: unknown) => result,
    contentBlocksToMarkdownBlocks,
    renderConversationBlocks,
    buildConversationMarkdown,
    createConversationMarkdownBuilder,
    createConversationMarkdownExporter,
    stripSearchImageTokens,
    SANDBOX_FILE_TOOLS,
    isSandboxToolResult,
    pdfMessageKept,
    pdfMessagePreview,
    withoutModelNames,
    usePdfExportDialogStore: {
      getState: () => ({
        request: async (request: (typeof dialogRequests)[number]) => {
          dialogRequests.push(request);
          return pdfOptions;
        },
      }),
    },
    ...conversationHtml,
    downloadBlob: async (body: string, name: string) => {
      html.push(body);
      names.push(name);
    },
    renderConversationPdf: async (_title: string, body: string, model?: string, branding = true) => {
      pdf.push(body);
      pdfModels.push(model);
      pdfBranding.push(branding);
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
  return {
    html: html[0] as string,
    pdf: pdf[0] as string,
    pdfModel: pdfModels[0],
    pdfBranding: pdfBranding[0],
    pdfName: names[1],
    dialog: dialogRequests[0],
  };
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

const THINKING_TURNS = [
  { id: "u1", parentId: null, role: "user", content: [{ type: "text", text: "What is 2+2?" }] },
  {
    id: "a1",
    parentId: "u1",
    role: "assistant",
    content: [
      { type: "reasoning", text: "Add the two numbers." },
      { type: "text", text: "It is 4." },
    ],
  },
  { id: "u2", parentId: "a1", role: "user", content: [{ type: "text", text: "And 3+3?" }] },
  { id: "a2", parentId: "u2", role: "assistant", content: [{ type: "text", text: "It is 6." }] },
].map((turn, index) => ({ ...turn, threadId: "t", createdAt: index + 1 }));

test("the PDF export asks first and lists each printable message without its thinking", async () => {
  const { dialog, pdf, pdfModel, pdfBranding } = await exportedBodies(THINKING_TURNS);
  assert.deepEqual(
    // Spread into this realm: the exporter runs in a vm context.
    [...dialog.rows.map(({ role, preview }) => `${role}: ${preview}`)],
    ["user: What is 2+2?", "assistant: It is 4.", "user: And 3+3?", "assistant: It is 6."],
  );
  assert.equal(dialog.hasThinking, true);
  assert.equal(dialog.hasModel, true);
  // Defaults are today's export: logo, chat model in the header, no thinking.
  assert.equal(pdfBranding, true);
  assert.equal(pdfModel, "Qwen3-0.6B");
  assert.doesNotMatch(pdf ?? "", /Add the two numbers/);
});

test("PDF options reach the renderer: no logo, no model, thinking, only the picked messages", async () => {
  const { pdf, pdfModel, pdfBranding } = await exportedBodies(THINKING_TURNS, {
    branding: false,
    modelName: false,
    thinking: true,
    scope: "custom",
    picked: [0, 1],
  });
  assert.equal(pdfBranding, false);
  assert.equal(pdfModel, undefined);
  assert.match(pdf ?? "", /<summary>thinking<\/summary>[\s\S]*Add the two numbers/);
  assert.match(pdf ?? "", /It is 4\./);
  assert.doesNotMatch(pdf ?? "", /3\+3|It is 6/);
});

test("answers only drops the person's turns, and a cancelled dialog renders nothing", async () => {
  const answers = await exportedBodies(THINKING_TURNS, { ...DEFAULT_PDF_EXPORT_PREFS, scope: "answers" });
  assert.match(answers.pdf ?? "", /It is 4\.[\s\S]*It is 6\./);
  assert.doesNotMatch(answers.pdf ?? "", /2\+2|3\+3/);
  const cancelled = await exportedBodies(THINKING_TURNS, null);
  assert.equal(cancelled.pdf, undefined);
});

test("a thought-only reply is flagged for the picker and prints only with thinking on", async () => {
  const turns = [
    { id: "u1", parentId: null, role: "user", content: [{ type: "text", text: "Think about it." }] },
    { id: "a1", parentId: "u1", role: "assistant", content: [{ type: "reasoning", text: "Still pondering." }] },
  ].map((turn, index) => ({ ...turn, threadId: "t", createdAt: index + 1 }));
  const off = await exportedBodies(turns);
  assert.deepEqual(
    [...off.dialog.rows.map(({ role, preview, thinkingOnly }) => `${role}:${preview}:${Boolean(thinkingOnly)}`)],
    ["user:Think about it.:false", "assistant:Still pondering.:true"],
  );
  assert.doesNotMatch(off.pdf ?? "", /Still pondering/);
  const on = await exportedBodies(turns, { ...DEFAULT_PDF_EXPORT_PREFS, thinking: true });
  assert.match(on.pdf ?? "", /Still pondering/);
});

test("turning the model name off keeps it out of the file name too", async () => {
  const on = await exportedBodies(THINKING_TURNS);
  assert.match(on.pdfName ?? "", /^Qwen3-0\.6B - Chart \(.+\)\.pdf$/);
  const off = await exportedBodies(THINKING_TURNS, { ...DEFAULT_PDF_EXPORT_PREFS, modelName: false });
  assert.match(off.pdfName ?? "", /^Chart \(.+\)\.pdf$/);
});

test("filtering out replies that named another model does not credit the chat's latest one", async () => {
  const { pdf, pdfModel } = await exportedBodies(TURNS, { ...DEFAULT_PDF_EXPORT_PREFS, scope: "questions" });
  assert.ok(pdf);
  assert.equal(pdfModel, undefined);
});

test("the picker previews a reply that used a tool by its text, not the raw call", async () => {
  const call = { type: "tool-call", toolCallId: "c", toolName: "web_search", args: { query: "x" }, result: "y" };
  const turns = [
    { id: "a1", parentId: null, role: "assistant", content: [call, { type: "text", text: "Found it." }] },
    { id: "a2", parentId: "a1", role: "assistant", content: [call] },
  ].map((turn, index) => ({ ...turn, threadId: "t", createdAt: index + 1 }));
  const { dialog } = await exportedBodies(turns);
  assert.deepEqual([...dialog.rows.map(({ preview }) => preview)], ["Found it.", "(Calling tool `web_search`)"]);
});

test("the dialog names each half of a compare chat by its model", async () => {
  assert.equal((await exportedBodies(THINKING_TURNS)).dialog.title, "Chart");
  const half = await exportedBodies(THINKING_TURNS, DEFAULT_PDF_EXPORT_PREFS, { pairId: "p" });
  assert.equal(half.dialog.title, "Chart - Qwen3-0.6B");
});

test("a message that is only a code fence is listed and exported", async () => {
  const turns = [
    { id: "u1", threadId: "t", parentId: null, role: "user", content: [{ type: "text", text: "```python" }], createdAt: 1 },
  ];
  const { dialog, pdf } = await exportedBodies(turns, { ...DEFAULT_PDF_EXPORT_PREFS, scope: "custom", picked: [0] });
  assert.deepEqual([...dialog.rows.map(({ preview }) => preview)], ["```python"]);
  assert.match(pdf ?? "", /```python/);
});
