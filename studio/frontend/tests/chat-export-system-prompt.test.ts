// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import { numberedSourceMarks, withoutSourceMarks } from "../src/components/assistant-ui/citation-refs.ts";
import { characterChatTranscript } from "../src/features/characters/export-transcript.ts";
import vm from "node:vm";
import ts from "./helpers/typescript.mjs";

import {
  codexLocalToolRoundId,
  startsNewCodexToolRound,
} from "../src/features/chat/codex-reasoning.ts";
import { stripSearchImageTokens } from "../src/features/chat/search-images/search-images.ts";
import { trainingToolPart } from "../src/features/chat/utils/training-tool-part.ts";
import { toolCallReplayArguments } from "../src/features/chat/tool-call-arguments.ts";
import type { ThreadRecord } from "../src/features/chat/types.ts";
import {
  buildConversationMarkdown,
  contentBlocksToMarkdownBlocks,
  CONVERSATION_MARKDOWN_MIME_TYPE,
  renderConversationBlocks,
} from "../src/features/chat/utils/conversation-markdown.ts";
import {
  buildNamedConversationsMarkdown,
  conversationExportBasename,
  createConversationMarkdownBuilder,
  createConversationMarkdownExporter,
} from "../src/features/chat/utils/conversation-markdown-export.ts";
import { csvDocument, csvEscape, CSV_MIME } from "../src/features/chat/utils/csv-export.ts";
import * as liveThreadHead from "../src/features/chat/utils/live-thread-head.ts";
import { orderByParentChain } from "../src/features/chat/utils/message-order.ts";
import {
  conversationJsonlBody,
  exportFormatIncludesSiblings,
  ndjsonBody,
} from "../src/features/chat/utils/ndjson.ts";
import { unwrapPastedTextContent } from "../src/features/chat/utils/pasted-text.ts";
import {
  EMPTY_AGENTS_MD,
  composeChatInstructions,
  trackProjectInstructions,
  waitForProjectInstructions,
} from "../src/features/chat/utils/agents-md.ts";
import { formatApiErrorBody } from "../src/lib/format-fastapi-error.ts";
import { systemPromptClock } from "../src/features/chat/utils/system-prompt-clock.ts";
import { readSrc } from "./helpers/kit.ts";

register("./bundler-resolver.mjs", import.meta.url);
const { withoutProjectPassages } = await import("../src/features/chat/utils/reply-source-markdown.ts");

type Exporters = {
  rememberSideChatProject: (
    threadId: string,
    chat: string,
    shownProjectId: string | null | undefined,
    claimedProjectId?: string | null,
  ) => Promise<void>;
  resolveChatInstructions: (
    threadId: string,
    systemPrompt: string,
    systemVariables: string,
    readThreadRecord?: () => Promise<ThreadRecord | undefined>,
    opts?: { agentsMd?: boolean },
  ) => Promise<string>;
  buildFineTuneJsonl: (format: string) => Promise<{ lines: string[] }>;
  exportConversationRawJsonl: (threadId: string) => Promise<void>;
  exportConversationMessagesJsonl: (threadId: string) => Promise<void>;
  exportConversationShareGPT: (threadId: string) => Promise<void>;
  exportConversationCsv: (threadId: string) => Promise<void>;
  exportConversationMarkdown: (threadId: string) => Promise<void>;
  buildConversationMarkdownForThread: (threadId: string) => Promise<string | null>;
  buildThreadContent: (threadId: string, format: string) => Promise<string | null>;
  saveConversationAsProjectSource: (
    threadId: string,
    projectId: string,
    title: string,
  ) => Promise<string>;
};

const DIALOG = readSrc("features/chat/prompt-storage/prompt-storage-dialog.tsx");
const ADAPTER = readSrc("features/chat/api/chat-adapter.ts");
const CHAT_API = readSrc("features/chat/api/chat-api.ts");
const STORAGE = readSrc("features/chat/utils/chat-history-storage.ts");

function slice(source: string, startMarker: string, endMarker: string): string {
  const start = source.indexOf(startMarker);
  const end = source.indexOf(endMarker, start);
  assert.notEqual(start, -1, `${startMarker} must exist`);
  assert.notEqual(end, -1, `${endMarker} must exist`);
  return source.slice(start, end);
}

const THREADS: ThreadRecord[] = [
  {
    id: "support",
    title: "Support",
    modelType: "base",
    projectId: "billing",
    archived: false,
    createdAt: 1,
    settings: {
      systemPrompt: "You answer for the {{team}} team. End with Ticket closed.",
      systemVariables: '{"team":"Billing"}',
    },
  },
  {
    id: "plain",
    title: "Plain",
    modelType: "base",
    projectId: null,
    archived: false,
    createdAt: 2,
    settings: { systemPrompt: "  " },
  },
  {
    id: "inherits",
    title: "Inherits",
    modelType: "base",
    projectId: null,
    archived: false,
    createdAt: 3,
    settings: { temperature: 0.2 },
  },
];

const INSTALLATION_DEFAULTS: Record<string, string> = {
  systemPrompt: "Sign off as {{name}}.",
  systemVariables: '{"name":"Ada"}',
};

const PROJECTS: Record<string, { instructions: string; archived: boolean }> = {
  billing: { instructions: "Cite the refund policy.", archived: false },
  openInComposer: { instructions: "Reply in French.", archived: false },
};

const SUPPORT_INSTRUCTIONS =
  "<project_instructions>\nCite the refund policy.\n</project_instructions>\n\n" +
  "You answer for the Billing team. End with Ticket closed.";

function turns(threadId: string) {
  return [
    ["u1", null, "user", "Where is my refund?"],
    ["a1", "u1", "assistant", "It went out today. Ticket closed."],
  ].map(([id, parentId, role, text], index) => ({
    id: `${threadId}-${id}`,
    threadId,
    parentId: parentId ? `${threadId}-${parentId}` : null,
    createdAt: index + 10,
    role,
    content: [{ type: "text", text }],
  }));
}

function loadExporters(
  threadIds: string[],
  downloads: string[],
  sources: string[] = [],
  overrides: Record<string, unknown> = {},
) {
  const javascript = ts.transpileModule(
    [
      slice(CHAT_API, "function parseErrorText(", "export async function listModels("),
      slice(CHAT_API, "export async function getChatProject(", "export async function getChatAgentsMd("),
      slice(STORAGE, "export async function getStoredChatProject(", "export async function createStoredChatProject("),
      slice(ADAPTER, "function parseSystemVariablesMap(", "export const ThreadAutosaveHandle"),
      slice(ADAPTER, "async function resolveProjectInstructions(", "// Answered once per thread"),
      slice(ADAPTER, "export async function resolveProjectId(", "async function resolveSandboxSessionId("),
      slice(DIALOG, "function contentBlocksToText(", "/** A sidebar row as one markdown document."),
      slice(DIALOG, "async function buildThreadContent(", "export async function exportBulkConversationsMerged("),
      slice(DIALOG, "// One JSONL line per conversation", "/** Download the fine-tuning JSONL"),
      "globalThis.__exporters = { rememberSideChatProject, resolveChatInstructions, buildFineTuneJsonl, exportConversationRawJsonl, exportConversationMessagesJsonl, exportConversationShareGPT, exportConversationCsv, exportConversationMarkdown, buildConversationMarkdownForThread, buildThreadContent, saveConversationAsProjectSource };",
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
    toast: { info: () => {}, success: () => {} },
    listStoredChatThreads: async () => threadIds.map((id) => ({ id })),
    listStoredChatMessages: async (id: string) => turns(id),
    getStoredChatThread: async (id: string) =>
      THREADS.find((thread) => thread.id === id),
    formatApiErrorBody,
    authFetch: async (url: string) => {
      const path = new URL(url, "http://localhost").pathname;
      const id = decodeURIComponent(path.slice("/api/chat/projects/".length));
      const project = PROJECTS[id];
      return new Response(JSON.stringify(project ?? { detail: "Project not found" }), {
        status: project ? 200 : 404,
      });
    },
    composeChatInstructions,
    systemPromptClock,
    waitForProjectInstructions,
    agentsMdEditCount: () => 0,
    getChatAgentsMd: async () => EMPTY_AGENTS_MD,
    EMPTY_AGENTS_MD,
    useChatRuntimeStore: { getState: () => ({ activeProjectId: "openInComposer" }) },
    useGlobalSystemPromptStore: {
      getState: () => ({ systemPrompt: "", systemVariables: "" }),
    },
    isThreadIncognito: () => false,
    settleThreadScopedSettingsForCopy: async () => {},
    threadScopedDefault: (key: string) => INSTALLATION_DEFAULTS[key],
    composerProjectByPendingThread: new Map(),
    ...liveThreadHead,
    savedBranchHead: () => undefined,
    orderByParentChain,
    characterChatTranscript,
    numberedSourceMarks,
    withoutSourceMarks,
    unwrapPastedTextContent,
    toolResultModelText: (result: unknown) => result,
    withoutProjectPassages,
    filesOutsideProject: async () => new Set(["kb"]),
    toolCallReplayArguments,
    trainingToolPart,
    codexLocalToolRoundId,
    startsNewCodexToolRound,
    contentBlocksToMarkdownBlocks,
    renderConversationBlocks,
    buildConversationMarkdown,
    buildNamedConversationsMarkdown,
    conversationExportBasename,
    createConversationMarkdownBuilder,
    createConversationMarkdownExporter,
    CONVERSATION_MARKDOWN_MIME_TYPE,
    stripSearchImageTokens,
    conversationJsonlBody,
    exportFormatIncludesSiblings,
    ndjsonBody,
    csvDocument,
    csvEscape,
    CSV_MIME,
    downloadBlob: async (body: string) => {
      downloads.push(body);
    },
    saveMarkdownAsProjectSource: async (_projectId: string, body: string) => {
      sources.push(body);
      return true;
    },
    ...overrides,
  } as Record<string, unknown>;
  vm.runInNewContext(javascript, context);
  return context.__exporters as Exporters;
}

test("an unavailable project workspace stops a model-bound instruction read with the server's recovery message", async () => {
  const detail = "The project folder /Volumes/Projects/Billing is unavailable. Reconnect its drive or restore the folder, then try again.";
  const requests: string[] = [];
  const exporters = loadExporters(["support"], [], [], {
    authFetch: async (url: string) => {
      requests.push(url);
      return new Response(JSON.stringify({ detail }), { status: 503 });
    },
  });

  await assert.rejects(
    exporters.resolveChatInstructions(
      "support", "Keep this system prompt.", "", undefined, { agentsMd: true },
    ),
    { status: 503, message: detail },
  );
  assert.deepEqual(requests, ["/api/chat/projects/billing"]);
});

test("model-bound instructions keep project instructions and AGENTS.md when the workspace is available", async () => {
  const requests: string[] = [];
  const exporters = loadExporters(["support"], [], [], {
    authFetch: async (url: string) => {
      requests.push(url);
      return new Response(JSON.stringify(PROJECTS.billing));
    },
    getChatAgentsMd: async () => ({ text: "Use local tools." }),
  });

  assert.equal(
    await exporters.resolveChatInstructions(
      "support", "Keep this system prompt.", "", undefined, { agentsMd: true },
    ),
    "<agents_md>\nUse local tools.\n</agents_md>\n\n" +
      "<project_instructions>\nCite the refund policy.\n</project_instructions>\n\n" +
      "Keep this system prompt.",
  );
  assert.deepEqual(requests, ["/api/chat/projects/billing"]);
});

test("a pending instruction change finishes before either model-bound read", async () => {
  const calls: string[] = [];
  const { resolveChatInstructions } = loadExporters(["support"], [], [], {
    authFetch: async () => { calls.push("typed"); return Response.json(PROJECTS.billing); },
    getChatAgentsMd: async () => { calls.push("file"); return EMPTY_AGENTS_MD; },
  });
  trackProjectInstructions("billing", new Promise((resolve) => setTimeout(resolve, 20)).then(() => calls.push("saved")));
  await resolveChatInstructions("support", "", "", undefined, { agentsMd: true });
  assert.deepEqual(calls, ["saved", "typed", "file"]);
});

test("each send sees file edits immediately, while exports keep the saved text", async () => {
  let reads = 0;
  const { resolveChatInstructions } = loadExporters(["support"], [], [], {
    getChatAgentsMd: async () => ({ text: "", projectInstructions: `Revision ${++reads} {{$date}}` }),
  });
  const send = () => resolveChatInstructions("support", "", "", undefined, { agentsMd: true });
  assert.match(await send(), /Revision 1 \d{4}-\d{2}-\d{2}/);
  assert.match(await send(), /Revision 2 \d{4}-\d{2}-\d{2}/);
  assert.equal(await resolveChatInstructions("support", "", ""), "<project_instructions>\nCite the refund policy.\n</project_instructions>");
  assert.equal(reads, 2);
});

test("a side chat sends the instructions of the project it sits in, and an ordinary temporary chat sends none", async () => {
  const { resolveChatInstructions } = loadExporters([], [], [], {
    isThreadIncognito: () => true,
    getStoredChatThread: async () => undefined,
    projectBySideThread: new Map([["side", "billing"]]),
  });
  assert.equal(
    await resolveChatInstructions("side", "Be brief.", ""),
    "<project_instructions>\nCite the refund policy.\n</project_instructions>\n\nBe brief.",
  );
  assert.equal(await resolveChatInstructions("temporary", "Be brief.", ""), "Be brief.");
});

test("a side chat keeps its project when a queued message runs after another chat opened", async () => {
  const { rememberSideChatProject, resolveChatInstructions } = loadExporters([], [], [], {
    isThreadIncognito: (id: string) => id === "side" || id === "first",
    getStoredChatThread: async (id: string) => (id === "moved" ? { id, projectId: null } : undefined),
    projectBySideThread: new Map(),
    threadOfChatKey: (chat: string) => /^single:(?!new$)(.+)/.exec(chat)?.[1] ?? null,
  });
  const sent = () => resolveChatInstructions("side", "Be brief.", "");
  const inProject =
    "<project_instructions>\nCite the refund policy.\n</project_instructions>\n\nBe brief.";
  for (const chat of ["project:billing:1", "single:draft", "single:new"]) {
    await rememberSideChatProject("side", chat, "billing");
    assert.equal(await sent(), inProject);
    await rememberSideChatProject("side", chat, undefined);
    assert.equal(await sent(), inProject, chat);
  }
  await rememberSideChatProject("first", "project:billing:1", undefined, "billing");
  assert.equal(await resolveChatInstructions("first", "Be brief.", ""), inProject);
  await rememberSideChatProject("side", "single:moved", undefined, "billing");
  assert.equal(await sent(), "Be brief.");
  await rememberSideChatProject("side", "project:billing:1", "billing");
  await rememberSideChatProject("side", "single:draft", null);
  assert.equal(await sent(), "Be brief.");
  await rememberSideChatProject("side", "single:draft", undefined, "billing");
  assert.equal(await sent(), "Be brief.");
});

test("exports and copy keep saved project instructions when its workspace is unavailable", async () => {
  const downloads: string[] = [];
  const requests: string[] = [];
  const exporters = loadExporters(["support", "plain"], downloads, [], {
    authFetch: async (url: string) => {
      requests.push(url);
      const metadataOnly =
        new URL(url, "http://localhost").searchParams.get("require_workspace") === "false";
      const body = metadataOnly ? PROJECTS.billing : {
        detail: "The project folder is unavailable. Reconnect its drive or restore the folder, then try again.",
      };
      return new Response(JSON.stringify(body), { status: metadataOnly ? 200 : 503 });
    },
  });

  const training = (await exporters.buildFineTuneJsonl("openai")).lines.map(
    (line) => JSON.parse(line),
  );
  assert.equal(training[0].messages[0].content, SUPPORT_INSTRUCTIONS);
  assert.equal(training[1].messages[0].role, "user");

  const bulk = await exporters.buildThreadContent("support", "jsonl-raw");
  assert.equal(JSON.parse(bulk ?? "").messages[0].content, SUPPORT_INSTRUCTIONS);

  await exporters.exportConversationRawJsonl("support");
  await exporters.exportConversationMessagesJsonl("support");
  await exporters.exportConversationShareGPT("support");
  await exporters.exportConversationCsv("support");
  await exporters.exportConversationMarkdown("support");
  assert.equal(JSON.parse(downloads[0]).messages[0].content, SUPPORT_INSTRUCTIONS);
  assert.equal(JSON.parse(downloads[1].split("\n")[0]).content, SUPPORT_INSTRUCTIONS);
  assert.equal(JSON.parse(downloads[2]).conversations[0].value, SUPPORT_INSTRUCTIONS);
  assert.ok(downloads[3].includes(SUPPORT_INSTRUCTIONS));
  assert.ok(downloads[4].includes(`## System\n\n${SUPPORT_INSTRUCTIONS}`));

  // The copy chord uses this same Markdown builder without downloading a file.
  const copied = await exporters.buildConversationMarkdownForThread("support");
  assert.equal(copied, downloads[4]);
  assert.equal(
    await exporters.resolveChatInstructions(
      "support", "", "", undefined, { agentsMd: false },
    ),
    "<project_instructions>\nCite the refund policy.\n</project_instructions>",
  );
  assert.ok(requests.length > 0);
  assert.ok(requests.every(
    (url) => url === "/api/chat/projects/billing?require_workspace=false",
  ));
});

for (const failure of ["missing project", "other HTTP error", "network error"] as const) {
  test(`project instruction lookup preserves the existing fallback for ${failure}`, async () => {
    const exporters = loadExporters(["support"], [], [], {
      authFetch: async () => {
        if (failure === "network error") throw new TypeError("Failed to fetch");
        return new Response(JSON.stringify({ detail: "Unavailable" }), {
          status: failure === "missing project" ? 404 : 500,
        });
      },
    });

    for (const agentsMd of [false, true]) {
      assert.equal(
        await exporters.resolveChatInstructions(
          "support", "Keep this system prompt.", "", undefined, { agentsMd },
        ),
        "Keep this system prompt.",
      );
    }
  });
}

test("chat training data starts with the system prompt the chat ran with", async () => {
  const exporters = loadExporters(["support", "plain"], []);

  const openai = (await exporters.buildFineTuneJsonl("openai")).lines.map(
    (line) => JSON.parse(line).messages,
  );
  assert.deepEqual(openai[0], [
    { role: "system", content: SUPPORT_INSTRUCTIONS },
    { role: "user", content: "Where is my refund?" },
    { role: "assistant", content: "It went out today. Ticket closed." },
  ]);
  assert.deepEqual(openai[1], [
    { role: "user", content: "Where is my refund?" },
    { role: "assistant", content: "It went out today. Ticket closed." },
  ]);

  const sharegpt = (await exporters.buildFineTuneJsonl("sharegpt")).lines.map(
    (line) => JSON.parse(line).conversations,
  );
  assert.deepEqual(sharegpt[0][0], { from: "system", value: SUPPORT_INSTRUCTIONS });
  assert.equal(sharegpt[1][0].from, "human");

  const alpaca = (await exporters.buildFineTuneJsonl("alpaca")).lines.map((line) =>
    JSON.parse(line),
  );
  assert.equal(alpaca[0].input, SUPPORT_INSTRUCTIONS);
  assert.equal(alpaca[1].input, "");
});

test("chat training data keeps reasoning, tool calls and their results", async () => {
  const content = [
    { type: "reasoning", text: "I need the order." },
    { type: "tool-call", toolCallId: "c1", toolName: "lookup", args: { id: 7 }, result: "sent" },
    { type: "reasoning", text: "It is on the way." },
    { type: "text", text: "It went out today." },
    { type: "tool-call", toolCallId: "c2", toolName: "lookup", args: {} },
  ];
  const exporters = loadExporters(["plain"], [], [], {
    listStoredChatMessages: async (id: string) => {
      const [user, reply] = turns(id);
      return [user, { ...reply, content }];
    },
  });

  const [line] = (await exporters.buildFineTuneJsonl("openai")).lines;
  assert.deepEqual(JSON.parse(line).messages, [
    { role: "user", content: "Where is my refund?" },
    {
      role: "assistant",
      content: null,
      reasoning_content: "I need the order.",
      tool_calls: [{ id: "c1", type: "function", function: { name: "lookup", arguments: '{"id":7}' } }],
    },
    { role: "tool", tool_call_id: "c1", name: "lookup", content: "sent" },
    { role: "assistant", content: "It went out today.", reasoning_content: "It is on the way." },
  ]);

  const [sharegpt] = (await exporters.buildFineTuneJsonl("sharegpt")).lines;
  assert.deepEqual(JSON.parse(sharegpt).conversations[1], { from: "gpt", value: "It went out today." });
});

test("a result does not answer a later call that reuses its id", async () => {
  const call = { type: "tool-call", toolCallId: "call_0", toolName: "lookup", args: {} };
  const content = [
    { type: "reasoning", text: "Look it up." },
    { ...call, result: "one" },
    { type: "text", text: "more" },
    call,
    { type: "text", text: "done" },
  ];
  const exporters = loadExporters(["plain"], [], [], {
    listStoredChatMessages: async (id: string) => {
      const [user, reply] = turns(id);
      return [user, { ...reply, content }];
    },
  });

  const [line] = (await exporters.buildFineTuneJsonl("openai")).lines;
  const messages = JSON.parse(line).messages;
  assert.deepEqual(
    messages.map((m: { role: string; content: string }) => [m.role, m.content]),
    [["user", "Where is my refund?"], ["assistant", null], ["tool", "one"], ["assistant", "more\n\ndone"]],
  );
  assert.equal(messages[1].tool_calls.length, 1);
  assert.equal(messages[3].tool_calls, undefined);
});

test("calls of one round stay in one message", async () => {
  const provenance = { source: "local", round_id: 1 };
  const call = { type: "tool-call", toolName: "lookup", args: {}, provenance };
  const content = [
    { ...call, toolCallId: "c1", result: "one" },
    { ...call, toolCallId: "c2", result: "two" },
    { type: "text", text: "done" },
  ];
  const exporters = loadExporters(["plain"], [], [], {
    listStoredChatMessages: async (id: string) => {
      const [user, reply] = turns(id);
      return [user, { ...reply, content }];
    },
  });

  const [line] = (await exporters.buildFineTuneJsonl("openai")).lines;
  const messages = JSON.parse(line).messages;
  assert.deepEqual(messages.map((m: { role: string }) => m.role), ["user", "assistant", "tool", "tool", "assistant"]);
  assert.equal(messages[1].tool_calls.length, 2);
});

test("a reply that stops after a tool result keeps what it said", async () => {
  const content = [
    { type: "text", text: "Checking." },
    { type: "tool-call", toolCallId: "c1", toolName: "lookup", args: {}, result: "sent" },
  ];
  const exporters = loadExporters(["plain"], [], [], {
    listStoredChatMessages: async (id: string) => {
      const [user, reply] = turns(id);
      return [user, { ...reply, content }];
    },
  });

  const [line] = (await exporters.buildFineTuneJsonl("openai")).lines;
  assert.deepEqual(JSON.parse(line).messages, [
    { role: "user", content: "Where is my refund?" },
    { role: "assistant", content: "Checking." },
  ]);
});

test("a hosted tool call is exported without its replay data and picture bytes", async () => {
  const google = { native_part: { inlineData: { data: "AAAA" } } };
  const args = { query: "cats", _server_tool: true, google };
  const content = [
    { type: "tool-call", toolCallId: "c1", toolName: "web_search", args, argsText: JSON.stringify(args), result: "Cats" },
    { type: "tool-call", toolCallId: "c2", toolName: "image_generation", args: { google: "kept" }, result: { image_b64: "AAAA", size: "1x1" } },
    { type: "tool-call", toolCallId: "c3", toolName: "code_execution", args: {}, result: { text: "Plotted", images: ["data:image/png;base64,AAAA"], sessionId: "s", files: [] } },
    { type: "image", image: "data:image/png;base64,AAAA" },
    { type: "text", text: "Here." },
  ];
  const exporters = loadExporters(["plain"], [], [], {
    listStoredChatMessages: async (id: string) => {
      const [user, reply] = turns(id);
      return [user, { ...reply, content }];
    },
  });

  const [line] = (await exporters.buildFineTuneJsonl("openai")).lines;
  assert.deepEqual(
    JSON.parse(line).messages.slice(1).map(
      (m: { content: string; tool_calls?: { function: { arguments: string } }[] }) =>
        m.tool_calls?.map((c) => c.function.arguments) ?? m.content,
    ),
    [['{"query":"cats"}'], "Cats", ['{"google":"kept"}'], '{"size":"1x1"}', ["{}"], "Plotted", "Here."],
  );
});

test("a reply without reasoning or tools is exported as before", async () => {
  const exporters = loadExporters(["plain"], [], [], {
    listStoredChatMessages: async (id: string) => {
      const [user, reply] = turns(id);
      const content = [{ type: "text", text: "One" }, { type: "text", text: " " }, { type: "text", text: "two" }];
      return [user, { ...reply, content }];
    },
  });

  const [line] = (await exporters.buildFineTuneJsonl("openai")).lines;
  assert.equal(
    line,
    '{"messages":[{"role":"user","content":"Where is my refund?"},{"role":"assistant","content":"One\\n\\n \\n\\ntwo"}]}',
  );
});

test("every chat export format starts with the chat's system prompt", async () => {
  const downloads: string[] = [];
  const exporters = loadExporters(["support"], downloads);

  await exporters.exportConversationRawJsonl("support");
  assert.deepEqual(JSON.parse(downloads[0]).messages[0], {
    role: "system",
    content: SUPPORT_INSTRUCTIONS,
  });

  await exporters.exportConversationMessagesJsonl("support");
  assert.deepEqual(JSON.parse(downloads[1].split("\n")[0]), {
    role: "system",
    content: SUPPORT_INSTRUCTIONS,
  });

  await exporters.exportConversationShareGPT("support");
  assert.deepEqual(JSON.parse(downloads[2]).conversations[0], {
    from: "system",
    value: SUPPORT_INSTRUCTIONS,
  });

  await exporters.exportConversationCsv("support");
  assert.match(downloads[3], /^\W*role,content\r?\n"system","<project_instructions>/);

  await exporters.exportConversationMarkdown("support");
  const markdown = downloads[4];
  assert.ok(markdown.includes(`## System\n\n${SUPPORT_INSTRUCTIONS}`));
  assert.ok(markdown.indexOf("## System") < markdown.indexOf("## User"));

  const bulk = await exporters.buildThreadContent("support", "jsonl-raw");
  assert.equal(JSON.parse(bulk ?? "").messages[0].role, "system");
});

test("a chat with no system prompt exports only its own turns", async () => {
  const downloads: string[] = [];
  const exporters = loadExporters(["plain"], downloads);

  await exporters.exportConversationRawJsonl("plain");
  await exporters.exportConversationShareGPT("plain");
  await exporters.exportConversationCsv("plain");
  await exporters.exportConversationMarkdown("plain");

  assert.equal(JSON.parse(downloads[0]).messages[0].role, "user");
  assert.equal(JSON.parse(downloads[1]).conversations[0].from, "human");
  assert.ok(!downloads[2].includes('"system"'));
  assert.ok(!downloads[3].includes("## System"));
  assert.ok(!downloads.join("").includes("French"));
});

test("a chat whose snapshot omits the system prompt exports the default it runs with", async () => {
  const downloads: string[] = [];
  const exporters = loadExporters(["inherits"], downloads);

  await exporters.exportConversationRawJsonl("inherits");
  assert.deepEqual(JSON.parse(downloads[0]).messages[0], {
    role: "system",
    content: "Sign off as Ada.",
  });
});

test("an export waits for the chat's settings edit still being saved", async () => {
  const downloads: string[] = [];
  let saved = false;
  const exporters = loadExporters(["plain"], downloads, [], {
    settleThreadScopedSettingsForCopy: async () => {
      await new Promise((resolve) => setTimeout(resolve, 5));
      saved = true;
      return true;
    },
    getStoredChatThread: async (id: string) => ({
      ...THREADS.find((thread) => thread.id === id),
      settings: { systemPrompt: saved ? "Edited prompt." : "" },
    }),
  });

  await exporters.exportConversationRawJsonl("plain");
  assert.deepEqual(JSON.parse(downloads[0]).messages[0], {
    role: "system",
    content: "Edited prompt.",
  });
});

test("saving a chat to project sources leaves its system prompt out", async () => {
  const sources: string[] = [];
  const exporters = loadExporters(["support"], [], sources);

  await exporters.saveConversationAsProjectSource("support", "billing", "Support");

  assert.equal(sources.length, 1);
  assert.ok(!sources[0].includes("## System"));
  assert.ok(sources[0].includes("Where is my refund?"));
});

test("a chat saved to project sources names the project's files, and only its exports copy them", async () => {
  const PASSAGE = "Refunds take 14 days.";
  const search = {
    type: "tool-call",
    toolCallId: "call_1",
    toolName: "search_knowledge_base",
    args: { query: "refund" },
    result: `<chunk id="1" source="policy.md">\n${PASSAGE}\n</chunk>\n__RAG_SOURCES__:${JSON.stringify([
      { citationId: 1, documentId: "own", filename: "policy.md", text: PASSAGE },
      { citationId: 2, documentId: "kb", filename: "tone.md", text: "Stay polite." },
    ])}`,
  };
  const stored = turns("support").map((message) =>
    message.role === "assistant" ? { ...message, content: [search, ...message.content] } : message,
  );
  const sources: string[] = [];
  const downloads: string[] = [];
  const exporters = loadExporters(["support"], downloads, sources, {
    listStoredChatMessages: async () => stored,
  });

  await exporters.saveConversationAsProjectSource("support", "billing", "Support");
  assert.match(sources[0], /Ticket closed\./);
  assert.match(sources[0], /\[1\] policy\.md\n\[2\] tone\.md\nStay polite\./);
  assert.ok(!sources[0].includes(PASSAGE) && !sources[0].includes("__RAG_SOURCES__"));

  await exporters.exportConversationMarkdown("support");
  assert.ok(downloads[0].includes(PASSAGE));
});

test("Markdown exports and project sources keep code that looks like a source mark", async () => {
  const code = "```py\nprint(values[source:3])\n```";
  const [user, assistant] = ["user", "assistant"].map((role) =>
    turns("plain").find((message) => message.role === role),
  );
  const stored = [
    {
      ...user,
      content: [{ type: "text", text: "Why is values[source:3] empty?" }],
      attachments: [{ content: [{ type: "text", text: "rows = values[source:4]" }] }],
    },
    { ...assistant, content: [{ type: "text", text: `${code}\n\nRent 【source:2】.` }] },
  ];
  const sources: string[] = [];
  const downloads: string[] = [];
  const exporters = loadExporters(["plain"], downloads, sources, {
    listStoredChatMessages: async () => stored,
  });
  await exporters.exportConversationMarkdown("plain");
  await exporters.saveConversationAsProjectSource("plain", "billing", "Plain");
  for (const text of [downloads[0], sources[0]]) {
    assert.ok(text.includes("Why is values[source:3] empty?"));
    assert.ok(text.includes("rows = values[source:4]"));
    assert.ok(text.includes(`${code}\n\nRent [2].`));
  }
});

test("text exports of a cited reply carry no raw source marks, and code stays as written", async () => {
  const code = "```py\nprint(values[source:3])\n```";
  const [user, assistant] = ["user", "assistant"].map((role) =>
    turns("plain").find((message) => message.role === role),
  );
  const stored = [
    { ...user, content: [{ type: "text", text: "What does 【source:2】 mean?" }] },
    {
      ...assistant,
      content: [
        { type: "reasoning", text: "The lease 【source:2】 says so." },
        { type: "text", text: `Rent is 900 【source:2】. See:\n\n${code}` },
      ],
    },
  ];
  const downloads: string[] = [];
  const exporters = loadExporters(["plain"], downloads, [], {
    listStoredChatMessages: async () => stored,
  });
  const written = async (run: (threadId: string) => Promise<void>) => {
    await run("plain");
    return downloads.pop() ?? "";
  };
  const asked = "What does 【source:2】 mean?";

  const { conversations } = JSON.parse(await written(exporters.exportConversationShareGPT));
  assert.equal(conversations[0].value, asked);
  assert.equal(
    conversations[1].value,
    `[thinking]\nThe lease says so.\n[/thinking]\n\nRent is 900. See:\n\n${code}`,
  );
  for (const format of ["openai", "sharegpt", "alpaca"]) {
    const [line] = (await exporters.buildFineTuneJsonl(format)).lines;
    assert.ok(line.includes(asked) && line.includes(JSON.stringify(`Rent is 900. See:\n\n${code}`)));
  }
  for (const run of [exporters.exportConversationCsv, exporters.exportConversationMarkdown]) {
    const text = await written(run);
    assert.ok(text.includes(asked) && text.includes(code));
    assert.ok(text.includes("The lease [2] says so.") && text.includes("Rent is 900 [2]. See:"));
  }
  for (const run of [exporters.exportConversationRawJsonl, exporters.exportConversationMessagesJsonl])
    assert.ok((await written(run)).includes("Rent is 900 【source:2】."));
});
