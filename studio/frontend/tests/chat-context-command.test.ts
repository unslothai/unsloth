// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// /context only counts: the conversation and the next completion stay untouched.

import assert from "node:assert/strict";
import test from "node:test";
import {
  deriveContextView,
  isContextCommand,
} from "../src/features/chat/utils/context-command.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

test("only the bare /context command matches", () => {
  for (const text of ["/context", "  /context\n", "/CONTEXT", "/Context "]) {
    assert.equal(isContextCommand(text), true, JSON.stringify(text));
  }
  for (const text of [
    "",
    "/context please",
    "context",
    "/contexts",
    "what is /context",
    "/ context",
  ]) {
    assert.equal(isContextCommand(text), false, JSON.stringify(text));
  }
});

const breakdown = {
  system: 400,
  tools: 1600,
  messages: 2000,
  tool_names: ["web_search", "python"],
};

test("the view splits the window into the counted parts and what is left", () => {
  const view = deriveContextView(
    {
      input_tokens: 4000,
      breakdown,
      context_length: 16000,
      compaction_budget: 12000,
    },
    null,
  );
  assert.ok(view);
  assert.equal(view.used, 4000);
  assert.equal(view.window, 16000);
  assert.equal(view.percent, 25);
  assert.equal(view.free, 12000);
  assert.deepEqual(
    view.segments.map((s) => [s.key, s.tokens]),
    [
      ["system", 400],
      ["tools", 1600],
      ["messages", 2000],
    ],
  );
  assert.deepEqual(view.compactAt, { tokens: 12000, share: 0.75 });
  assert.deepEqual(view.toolNames, ["web_search", "python"]);
  assert.equal(view.prompt, null);
});

test("subdivides inclusive memory and tool totals without charging deferred tools", () => {
  const view = deriveContextView({
    input_tokens: 4000,
    context_length: 16000,
    breakdown: {
      ...breakdown, memory_tokens: 210, skill_tokens: 150, mcp_tokens: 320,
      mcp_names: ["mcp__docs__lookup"], tool_names: ["python", "mcp__docs__lookup"],
      mcp_servers: ["Docs"], deferred_mcp_names: ["mcp__docs__scan"],
    },
  }, null)!;
  assert.deepEqual(view.segments.map(({ key, tokens }) => [key, tokens]), [
    ["system", 190], ["memory", 210], ["skills", 150], ["tools", 1130], ["mcp", 320], ["messages", 2000],
  ]);
  assert.deepEqual(view.segments.find(s => s.key === "tools")?.names, ["python"]);
  assert.deepEqual(view.mcpServers, ["Docs"]);
  assert.deepEqual(view.deferredMcp, ["mcp__docs__scan"]);
  assert.equal(view.segments.reduce((total, row) => total + row.tokens, 0), view.used);
});

test("the view's fallback window, overfull cap, and missing parts", () => {
  const fallback = deriveContextView(
    { input_tokens: 4000, breakdown, compaction_budget: null },
    8000,
  );
  assert.equal(fallback?.window, 8000);
  assert.equal(fallback?.compactAt, null);
  const overfull = deriveContextView(
    { input_tokens: 20000, breakdown, context_length: 16000 },
    null,
  );
  assert.equal(overfull?.percent, 100);
  assert.equal(overfull?.free, 0);
  assert.equal(deriveContextView({ input_tokens: 10, breakdown }, null), null);
  assert.equal(
    deriveContextView({ input_tokens: 10, context_length: 100 }, null),
    null,
  );
});

test("the composer shows the report ahead of every send path and sends nothing", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  const submit = thread.slice(
    thread.indexOf("const handleSubmit = useCallback("),
  );
  const start = submit.indexOf("isContextCommand(composerText)");
  assert.ok(start > 0);
  assert.ok(start < submit.indexOf("if (disabled || shouldBlockSend())"));
  assert.ok(start < submit.indexOf("interceptSend(event)"));
  const branch = submit.slice(start, submit.indexOf("showContext(", start));
  // Nothing in the branch can reach the thread, the queue or a request.
  for (const call of [
    "append(",
    "send(",
    "enqueue",
    "requestSubmit",
    "Compaction",
  ]) {
    assert.ok(!branch.includes(call), call);
  }
  // Under the messages, not one of them: it is never saved or sent.
  assert.match(
    thread,
    /<ProgressiveMessages[\s\S]*?\/>\s*<ContextReportMount \/>/,
  );
});

test("only the count carries /context's flags, never the completion", () => {
  // The completion body is the prompt cache's key: /context's flags must stay out of it.
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.ok(!adapter.includes("breakdown"));
  assert.ok(
    !readSrc("features/chat/api/context-breakdown.ts").includes(
      "/chat/completions",
    ),
  );
});

type CountModule = {
  countContext: (
    branch: readonly unknown[],
    threadId: string | undefined,
    readBranch: () => readonly unknown[],
  ) => Promise<{ input_tokens: number; replayOnly?: boolean } | null>;
};

function loadCount(
  state: Record<string, unknown>,
  counted: Record<string, unknown>,
  media: Record<string, unknown> = {},
) {
  const sent: Record<string, unknown>[] = [];
  const module = loadWithStubs<CountModule>(
    new URL("../src/features/chat/api/context-breakdown.ts", import.meta.url),
    {
      "../utils/refresh-context-usage": { branchSignature: JSON.stringify },
      "../stores/chat-runtime-store": {
        useChatRuntimeStore: { getState: () => ({ ...state }) },
      },
      "./chat-adapter": {
        buildLocalTokenCountHistory: async () => ({
          messages: [{ role: "user", content: "hi" }],
        }),
        buildLocalTokenCountExtras: async () => ({
          enable_tools: false,
          thread_id: "t1",
        }),
        buildLocalTokenCountReasoning: () => ({}),
        messagesContainImage: () => false,
        hasUncountableChatAudio: () => false,
        hasUncountableChatVideo: () => false,
        ...media,
      },
      "./chat-api": {
        countChatInputTokens: async (payload: Record<string, unknown>) => {
          sent.push(payload);
          return counted;
        },
      },
    },
  );
  return { module, sent };
}

function runtimeState(overrides: Record<string, unknown> = {}) {
  const published: unknown[] = [];
  return {
    published,
    state: {
      activeThreadId: "t1",
      contextUsage: {
        promptTokens: 300,
        completionTokens: 49,
        totalTokens: 349,
        cachedTokens: 75,
        cacheWriteTokens: 4,
      },
      params: { checkpoint: "org/A-GGUF" },
      queuedSettingsEpoch: 0,
      runningByThreadId: {},
      setContextUsage: (usage: unknown) => published.push(usage),
      ...overrides,
    },
  };
}

test("the count is the recount's payload plus /context's own fields", async () => {
  const { state } = runtimeState();
  const { module, sent } = loadCount(state, {
    input_tokens: 348,
    model: "org/A-GGUF",
  });
  await module.countContext([], "t1", () => []);
  assert.deepEqual(sent, [
    {
      model: "org/A-GGUF",
      messages: [{ role: "user", content: "hi" }],
      enable_tools: false,
      thread_id: "t1",
      breakdown: true,
    },
  ]);
});

test("the ring takes /context's count, so the two never disagree", async () => {
  const { state, published } = runtimeState();
  const { module } = loadCount(state, {
    input_tokens: 348,
    model: "org/A-GGUF",
  });
  await module.countContext([], "t1", () => []);
  assert.deepEqual(published, [
    {
      ...state.contextUsage,
      recountedTokens: 348,
    },
  ]);
});

for (const [name, overrides, counted] of [
  ["another model answered", {}, { input_tokens: 348, model: "org/B-GGUF" }],
  [
    "another thread is showing",
    { activeThreadId: "t2" },
    { input_tokens: 348 },
  ],
  [
    "a run is going",
    { runningByThreadId: { t1: true } },
    { input_tokens: 348 },
  ],
] as const) {
  test(`the ring keeps its number when ${name}`, async () => {
    const { state, published } = runtimeState(overrides);
    const { module } = loadCount(state, counted);
    const result = await module.countContext([], "t1", () => []);
    assert.deepEqual(published, []);
    if (name === "another model answered") assert.equal(result, null);
  });
}

test("the ring keeps its number when the branch moved during the count", async () => {
  const { state, published } = runtimeState();
  const { module } = loadCount(state, { input_tokens: 348 });
  await module.countContext([{ id: "m1" }, { id: "m2" }], "t1", () => [
    { id: "m1" },
  ]);
  assert.deepEqual(published, []);
});

test("a prompt-settings change while counting invalidates the card and the ring", async () => {
  const { state, published } = runtimeState();
  const { module } = loadCount(state, { input_tokens: 348 });
  const counting = module.countContext([], "t1", () => []);
  state.queuedSettingsEpoch = 1;
  assert.equal(await counting, null);
  assert.deepEqual(published, []);
});

test("a same-ID edit while counting invalidates both the card and the header update", async () => {
  const { state, published } = runtimeState();
  const { module } = loadCount(state, { input_tokens: 348 });
  const message = { id: "m1", content: [{ type: "text", text: "before" }] };
  const counting = module.countContext([message], "t1", () => [message]);
  message.content[0].text = "edited";
  assert.equal(await counting, null);
  assert.deepEqual(published, []);
});

test("the ring takes the count when the branch is the one counted", async () => {
  const { state, published } = runtimeState();
  const { module } = loadCount(state, { input_tokens: 348 });
  await module.countContext([{ id: "m1" }], "t1", () => [{ id: "m1" }]);
  assert.equal(published.length, 1);
});

const compacted = [
  {
    id: "m1",
    metadata: { custom: { contextTruncation: { boundary_messages: 2 } } },
  },
];

for (const [name, media, loadedIsGguf, branch] of [
  ["an image", { messagesContainImage: () => true }, true, []],
  ["audio", { hasUncountableChatAudio: () => true }, true, []],
  ["video", { hasUncountableChatVideo: () => true }, true, []],
  ["a compacted chat off GGUF", {}, false, compacted],
] as const) {
  test(`/context counts nothing for ${name}`, async () => {
    const { state, published } = runtimeState({ loadedIsGguf });
    const { module, sent } = loadCount(state, { input_tokens: 348 }, media);
    await assert.rejects(module.countContext(branch, "t1", () => branch));
    assert.deepEqual(sent, []);
    assert.deepEqual(published, []);
  });
}

test("/context counts a chat whose only audio is a clip still in the composer", async () => {
  const { state, published } = runtimeState({ loadedIsGguf: true });
  const { module } = loadCount(
    state,
    { input_tokens: 348 },
    {
      hasUncountableChatAudio: (_branch: unknown, pending = true) =>
        pending,
    },
  );
  await module.countContext([], "t1", () => []);
  assert.equal(published.length, 1);
});

test("/context counts a compacted GGUF chat, whose count is of the fitted prompt", async () => {
  const { state, published } = runtimeState({ loadedIsGguf: true });
  const { module } = loadCount(state, { input_tokens: 348 });
  await module.countContext(compacted, "t1", () => compacted);
  assert.equal(published.length, 1);
});

test("an oversized compacted replay stays available to /context without replacing measured usage", async () => {
  const contextUsage = { contextTokens: 3437, totalTokens: 4891 };
  for (const [branch, tokens, replayOnly] of [
    [compacted, 7385, true],
    [compacted, 3500, false],
    [[...compacted, { id: "new", role: "user" }], 7385, false],
  ] as const) {
    const { state, published } = runtimeState({ loadedIsGguf: true, contextUsage });
    const { module } = loadCount(state, { input_tokens: tokens, context_length: 4096 });
    const result = await module.countContext(branch, "t1", () => branch);
    assert.equal(result?.input_tokens, tokens);
    assert.equal(!!result?.replayOnly, replayOnly);
    assert.deepEqual(published, replayOnly ? [] : [{ ...contextUsage, recountedTokens: tokens }]);
  }
});

test("/compact clears a /context report, whose numbers the reset makes stale", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(
    thread,
    /requestThreadCompaction\(referenceThreadId\);[\s\S]{0,200}useContextReportStore\.getState\(\)\.dismissContext\(\);/,
  );
});

test("the card shows only in the thread that asked, until a message lands after it", async () => {
  const { shownContextReport, contextReportBranch } = await import(
    "../src/features/chat/stores/context-report-store.ts"
  );
  const messages = [
    {
      id: "m2",
      role: "user" as const,
      content: [],
      attachments: [],
      createdAt: new Date(0),
      metadata: { custom: { revision: 0 } },
    },
  ];
  const branch = contextReportBranch(messages);
  const report = { threadKey: "pane-a", branch, checkpoint: "A", nonce: 1 };
  assert.equal(shownContextReport(report, "pane-a", branch, "A"), report);
  assert.equal(shownContextReport(report, "pane-b", branch, "A"), null);
  assert.equal(shownContextReport(report, "pane-a", branch, "B"), null);
  messages[0].metadata.custom.revision++;
  assert.equal(
    shownContextReport(report, "pane-a", contextReportBranch(messages), "A"),
    null,
  );
  assert.equal(shownContextReport(null, "pane-a", branch, "A"), null);
});

test("an API model gets a toast instead of a report, and a new chat is counted", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  const branch = thread.slice(thread.indexOf("isContextCommand(composerText)"));
  const gate = branch.indexOf('translate("context.apiNoBreakdown")');
  assert.ok(gate > 0 && gate < branch.indexOf("showContext("));
  assert.doesNotMatch(branch, /translate\("context\.emptyChat"\)/);
});
