// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";
import ts from "./helpers/typescript.mjs";
import type { CarriedPart as Carried } from "../src/features/chat/utils/chat-generation-recovery.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const recovery = await import(
  "../src/features/chat/utils/chat-generation-recovery.ts"
);
const parser = await import(
  "../src/features/chat/utils/parse-assistant-content.ts"
);
const { createGenerationToolRecovery } = await import(
  "../src/features/chat/utils/generation-tool-recovery.ts"
);
const { RUN_CHECKPOINT_INTERVAL_MS } = await import(
  "../src/features/chat/utils/run-checkpoint-scheduler.ts"
);
const {
  providerCompactionConnectionKey,
  providerCompactionReplayToolCallCount,
} = await import("../src/features/chat/utils/provider-compaction.ts");
const pacing = await import("../src/features/chat/utils/stream-pacing.ts");
const { orderBySelectedBranch } = await import(
  "../src/features/chat/utils/message-order.ts"
);
const { contextUsageMarkers } = await import(
  "../src/features/chat/utils/saved-context-usage.ts"
);
const { readGenerationProgress } = await import(
  "../src/features/chat/lib/generation-progress.ts"
);
const { withClaudeStep } = await import("../src/features/chat/claude-steps.ts");

const start = (id = "call_0") => ({
  type: "tool_start",
  tool_call_id: id,
  tool_name: "edit_file",
  arguments: { path: "scene.glsl" },
});
const end = (id = "call_0") => ({
  type: "tool_end",
  tool_call_id: id,
  result: "ok",
});

test("a replayed result keeps the folder its call ran in", () => {
  const carried: Carried[] = [];
  const { apply } = createGenerationToolRecovery(carried, "run");
  let seq = 0;
  const finish = (id: string, tool_name: string, result: string) => {
    apply({ type: "tool_start", tool_call_id: id, tool_name, arguments: {} }, 0, ++seq, "project-p1");
    apply({ type: "tool_end", tool_call_id: id, result }, 0, ++seq, "project-p1");
    return (carried.at(-1)!.part as { result?: unknown }).result as { text: string; folder?: number };
  };
  const plot = finish("a", "python", 'ok\n__FOLDER__:1\n__FILES__:[{"name":"a.png","size":1}]\n__IMAGES__:["a.png"]');
  assert.deepEqual(plot, { text: "ok", images: ["a.png"], sessionId: "project-p1", files: [{ name: "a.png", size: 1 }], folder: 1 });
  assert.equal(finish("b", "edit_file", "Edited ./a.md (1 replacement)\n__FOLDER__:2").folder, 2);
  assert.deepEqual(finish("c", "terminal", "hi"), { text: "hi", images: [], sessionId: "project-p1", files: [] });
});

test("replay adds new cards and applies their results", () => {
  const carried: Carried[] = [];
  const replay = createGenerationToolRecovery(carried, "run").apply;
  replay(start(), 12, 1);
  const pending = carried[0].part as Record<string, unknown>;
  assert.equal(pending.result, undefined);
  replay(end(), 20, 2);
  assert.equal(carried.length, 1);
  assert.equal(carried[0].at, 12);
  assert.deepEqual(carried[0].part, { ...pending, result: "ok" });
  assert.equal(
    pending.result,
    undefined,
    "published snapshots must not be mutated",
  );
});

test("recovery keeps provider compaction at its tool-call boundary", () => {
  const carried: Carried[] = [];
  const replay = createGenerationToolRecovery(carried, "run").apply;
  replay(
    {
      type: "tool_start",
      tool_call_id: "hosted_0",
      tool_name: "web_search",
      arguments: { _server_tool: true },
    },
    0,
    1,
  );
  replay(
    { type: "tool_end", tool_call_id: "hosted_0", result: "hosted" },
    0,
    2,
  );
  replay(start(), 12, 3);
  replay(end(), 20, 4);

  assert.deepEqual(
    replay(
      {
        _toolEvent: {
          type: "compaction_block",
          content: "Earlier conversation summary",
          encrypted_content: "opaque-compaction",
        },
      },
      20,
      5,
    ),
    {
      providerCompaction: {
        type: "compaction",
        content: "Earlier conversation summary",
        encrypted_content: "opaque-compaction",
      },
      providerCompactionAfterToolCalls: 1,
    },
  );
});

test("provider compaction boundaries match replayable call serialization", () => {
  assert.equal(
    providerCompactionReplayToolCallCount([
      {
        type: "tool-call",
        toolName: "studio_load_skill",
        result: "loaded",
      },
      {
        type: "tool-call",
        toolName: "web_search",
        args: { _server_tool: true },
        result: "hosted",
      },
      {
        type: "tool-call",
        toolName: "web_search",
        args: { google: { native_part: { functionCall: {} } } },
      },
      { type: "tool-call", toolName: "edit_file" },
      { type: "tool-call", toolName: "edit_file", result: "ok" },
    ]),
    2,
  );
});

test("replay resumes an existing card without duplicating it", () => {
  const saved = {
    type: "tool-call",
    toolCallId: "call_0:saved-id",
    toolName: "edit_file",
    args: { path: "scene.glsl" },
    argsText: '{"path":"scene.glsl"}',
  };
  const carried = [{ at: 12, part: saved }];
  createGenerationToolRecovery(carried, "run").apply(end(), 20, 2);
  assert.deepEqual(carried, [{ at: 12, part: { ...saved, result: "ok" } }]);
});

test("a finished card saved past the cursor is not minted a second time", () => {
  const carried: Carried[] = [];
  let replay = createGenerationToolRecovery(carried, "run").apply;
  replay(start(), 12, 4897);
  replay(end(), 12, 4898);
  const finished = { ...(carried[0].part as Record<string, unknown>) };
  replay = createGenerationToolRecovery(carried, "run", 4800).apply;
  replay(start(), 12, 4897);
  replay(end(), 12, 4898);
  assert.deepEqual(
    carried.map((entry) => entry.part),
    [finished],
  );
});

test("a live card saved past the cursor is not recovered as a second card", () => {
  const live = {
    type: "tool-call",
    toolCallId: "call_0:live-uuid",
    backendToolCallId: "call_0",
    generationToolCallId: "run:4897",
    toolName: "edit_file",
    args: { path: "scene.glsl" },
    argsText: '{"path":"scene.glsl"}',
    result: "ok",
  };
  const carried: Carried[] = [{ at: 12, part: live }];
  const replay = createGenerationToolRecovery(carried, "run", 4800).apply;
  replay(start(), 12, 4897);
  replay(end(), 12, 4898);
  assert.deepEqual(
    carried.map((entry) => (entry.part as Record<string, unknown>).toolCallId),
    ["call_0:live-uuid"],
  );
});

test("reused backend ids get separate cards across rounds and reloads", () => {
  const carried: Carried[] = [];
  let replay = createGenerationToolRecovery(carried, "run").apply;
  replay(start(), 0, 1);
  replay(end(), 0, 2);
  replay(start(), 10, 3);
  replay = createGenerationToolRecovery(carried, "run").apply;
  replay({ ...end(), result: "second" }, 10, 4);
  assert.equal(carried.length, 2);
  const parts = carried.map((entry) => entry.part as Record<string, unknown>);
  assert.notEqual(parts[0].toolCallId, parts[1].toolCallId);
  assert.deepEqual(
    parts.map((part) => part.result),
    ["ok", "second"],
  );
});

test("wrapped events preserve exact arguments and completion argument updates", () => {
  const carried: Carried[] = [];
  const replay = createGenerationToolRecovery(carried, "run").apply;
  replay(
    {
      _toolEvent: {
        ...start(),
        arguments: { id: Number("9007199254740993"), path: "old" },
        arguments_text: '{"id":9007199254740993,"path":"old"}',
      },
    },
    0,
    1,
  );
  replay({ _toolEvent: { ...end(), arguments: { path: "new" } } }, 0, 2);
  assert.equal(
    (carried[0].part as Record<string, unknown>).argsText,
    '{"id":9007199254740993,"path":"new"}',
  );
});

test("sandbox results retain files, images and the run's session", () => {
  const carried: Carried[] = [];
  const replay = createGenerationToolRecovery(carried, "run").apply;
  replay({ ...start(), tool_name: "python" }, 0, 1);
  replay(
    {
      ...end(),
      result:
        'done\n__FILES__:[{"name":"plot.png","size":7}]\n__IMAGES__:["plot.png"]',
    },
    0,
    2,
    "saved-session",
  );
  assert.deepEqual((carried[0].part as Record<string, unknown>).result, {
    text: "done",
    files: [{ name: "plot.png", size: 7 }],
    images: ["plot.png"],
    sessionId: "saved-session",
  });
});

test("edit_file records its session for both creates and edits, with a file chip only for creates", () => {
  const carried: Carried[] = [];
  const replay = createGenerationToolRecovery(carried, "run").apply;
  replay(start("a"), 0, 1);
  replay(
    {
      ...end("a"),
      result: 'Created index.html (2 lines)\n__FILES__:[{"name":"index.html","size":12}]',
    },
    0,
    2,
    "saved-session",
  );
  replay(start("b"), 0, 3);
  replay({ ...end("b"), result: "Edited ./site/index.html (1 replacement)" }, 0, 4, "saved-session");
  assert.deepEqual((carried[0].part as Record<string, unknown>).result, {
    text: "Created index.html (2 lines)",
    files: [{ name: "index.html", size: 12 }],
    images: [],
    sessionId: "saved-session",
  });
  assert.deepEqual((carried[1].part as Record<string, unknown>).result, {
    text: "Edited ./site/index.html (1 replacement)",
    files: [],
    images: [],
    sessionId: "saved-session",
  });
});

test("MCP image results remain structured and malformed envelopes remain readable", () => {
  for (const [result, expected] of [
    [
      'done\n__MCP_IMAGES__:[{"data":"abc","mimeType":"image/png"}]',
      { text: "done", images: [{ data: "abc", mimeType: "image/png" }] },
    ],
    ["done\n__MCP_IMAGES__:invalid", "done\n__MCP_IMAGES__:invalid"],
  ]) {
    const carried: Carried[] = [];
    const replay = createGenerationToolRecovery(carried, "run").apply;
    replay(start(), 0, 1);
    replay({ ...end(), result }, 0, 2);
    assert.deepEqual(
      (carried[0].part as Record<string, unknown>).result,
      expected,
    );
  }
});

test("unrelated events and unmatched completions cannot alter saved cards", () => {
  const carried: Carried[] = [];
  const replay = createGenerationToolRecovery(carried, "run").apply;
  replay(end(), 0, 1);
  replay({ type: "tool_start" }, 0, 2);
  replay(null, 0, 3);
  assert.deepEqual(carried, []);
});

test("explicit backend ids retain colons when a saved card completes", () => {
  const carried = [
    {
      at: 0,
      part: {
        type: "tool-call",
        toolCallId: "session:thread:approval",
        backendToolCallId: "provider:call_0",
        toolName: "edit_file",
        args: {},
      },
    },
  ];
  const replay = createGenerationToolRecovery(carried, "run", 3);
  assert.equal(replay.replayFrom, 3);
  replay.apply(end("provider:call_0"), 0, 4);
  assert.equal((carried[0].part as Record<string, unknown>).result, "ok");
});

test("approval history distinguishes pending calls with the same tool name", () => {
  const carried: Carried[] = ["one", "two"].map((id) => ({
    at: 0,
    part: {
      type: "tool-call",
      toolCallId: `session:thread:${id}`,
      toolName: "edit_file",
      args: {},
    },
  }));
  const replay = createGenerationToolRecovery(carried, "run", 2);
  assert.equal(replay.replayFrom, 0);
  replay.apply({ ...start("call_0"), approval_id: "one" }, 0, 1);
  replay.apply({ ...start("call_1"), approval_id: "two" }, 0, 2);
  replay.apply({ ...end("call_1"), result: "second" }, 0, 3);
  replay.apply({ ...end("call_0"), result: "first" }, 0, 4);
  assert.deepEqual(
    carried.map(({ part }) => (part as Record<string, unknown>).result),
    ["first", "second"],
  );
});

test("an unmatched completion cannot guess an approval card by tool name", () => {
  const saved = {
    type: "tool-call",
    toolCallId: "session:thread:approval",
    toolName: "edit_file",
  };
  const carried = [{ at: 0, part: saved }];
  createGenerationToolRecovery(carried, "run").apply(
    { ...end(), tool_name: "edit_file" },
    0,
    1,
  );
  assert.equal(carried[0].part, saved);
});

test("the live adapter saves identities for ordinary, approval and provider cards", () => {
  const adapter = readFileSync(
    new URL("../src/features/chat/api/chat-adapter.ts", import.meta.url),
    "utf8",
  );
  const startAt = adapter.indexOf('if (toolEvent.type === "tool_start") {');
  const endAt = adapter.indexOf(
    '} else if (toolEvent.type === "tool_end") {',
    startAt,
  );
  assert.ok(startAt >= 0 && endAt > startAt);
  const source = `function receive(toolEvent) { ${adapter.slice(startAt, endAt)} } }`;
  const compiled = ts.transpileModule(source, {
    compilerOptions: { target: ts.ScriptTarget.ES2022 },
  }).outputText;
  for (const generationRunId of [null, "run"]) {
    for (const kind of ["ordinary", "approval", "provider"]) {
      const parts: Record<string, unknown>[] =
        kind === "provider"
          ? [
              {
                type: "tool-call",
                toolCallId: "provider-id",
                toolName: "edit_file",
                args: {},
              },
            ]
          : [];
      const confirmed: string[] = [];
      const confirmedThreads: string[] = [];
      const confirmedRuns: string[] = [];
      const automatic: string[] = [];
      const runSignal = { aborted: false };
      let authEpoch = 0;
      const context = vm.createContext({
        toolCallParts: parts,
        toolPartIdByBackendId: new Map(
          kind === "provider" ? [["call_0", "provider-id"]] : [],
        ),
        toolConfirmationIdsByBackendId: new Map(),
        unparsedLiveArgs: new Set<string>(),
        toolConfirmationScopeId: "session:thread",
        resolvedThreadId: "thread",
        sandboxSessionId: "session",
        // The run's key when the call parks, which can differ from the one captured at send.
        serverCancel: () => {},
        liveThreadKey: () => "thread-live",
        cancelId: "cancel-1",
        computerUseAsk: () => undefined,
        sandboxPathsFrom: () => undefined,
        paidPictureFrom: () => undefined,
        runSignal,
        authEpoch: 0,
        getAuthSessionEpoch: () => authEpoch,
        applyRememberedToolApproval: (id: string) => automatic.push(id),
        generationRunId,
        generationSeq: 7,
        cumulativeText: "",
        toolProvenance: undefined,
        resolveToolPartId: () =>
          kind === "provider" ? "provider-id" : "call_0:live-id",
        scopedToolOutputKey: (id: string) => id,
        toolCallArgumentsText: (_text: unknown, args: unknown) =>
          JSON.stringify(args),
        mergeToolProvenance: () => undefined,
        useChatRuntimeStore: {
          getState: () => ({
            clearToolLiveOutput() {},
            clearToolFullOutput() {},
            setToolConfirmation: (
              id: string,
              _approvalId: string,
              _sessionId: string,
              _scopeId: string,
              threadId: string,
              _imageDisclosure: unknown,
              runId: string,
            ) => {
              confirmed.push(id);
              confirmedThreads.push(threadId);
              confirmedRuns.push(runId);
            },
          }),
        },
      });
      vm.runInContext(compiled, context);
      const event = {
        ...start(),
        ...(kind === "approval"
          ? { awaiting_confirmation: true, approval_id: "approval-1" }
          : {}),
      };
      context.receive(event);
      assert.equal(parts.length, 1);
      const saved = parts[0];
      assert.equal(saved.backendToolCallId, "call_0");
      assert.equal(
        saved.generationToolCallId,
        generationRunId ? "run:7" : undefined,
      );
      assert.equal(
        saved.toolCallId,
        kind === "approval"
          ? "session:thread:approval-1"
          : kind === "provider"
            ? "provider-id"
            : "call_0:live-id",
      );
      assert.equal(
        saved.toolApprovalId,
        kind === "approval" ? "approval-1" : undefined,
      );
      assert.deepEqual(
        confirmed,
        kind === "approval" ? [saved.toolCallId] : [],
      );
      assert.deepEqual(
        confirmedThreads,
        kind === "approval" ? ["thread-live"] : [],
      );
      assert.deepEqual(confirmedRuns, kind === "approval" ? ["cancel-1"] : []);
      assert.deepEqual(automatic, kind === "approval" ? [saved.toolCallId] : []);
      const carried = [{ at: 0, part: saved }];
      const replay = createGenerationToolRecovery(carried, "run", 7);
      assert.equal(replay.replayFrom, 7);
      replay.apply(end(), 0, 8);
      assert.equal(carried[0].part.result, "ok");
      if (kind === "approval") {
        automatic.length = 0;
        authEpoch++;
        context.receive(event);
        authEpoch--;
        runSignal.aborted = true;
        context.receive(event);
        assert.deepEqual(automatic, []);
      }
    }
  }
});

const provider = readFileSync(
  new URL("../src/features/chat/runtime-provider.tsx", import.meta.url),
  "utf8",
);
const scheduler = provider.slice(
  provider.indexOf("function scheduleGenerationRecovery("),
  provider.indexOf("\nexport async function ensureThreadRecord("),
);
const executable = ts.transpileModule(scheduler, {
  compilerOptions: {
    target: ts.ScriptTarget.ES2022,
    module: ts.ModuleKind.ESNext,
  },
}).outputText;

async function recoverRun(
  content: unknown[],
  payloads: unknown[],
  options: {
    cursor?: number;
    viewContent?: unknown[];
    metadata?: Record<string, unknown>;
    stallBefore?: number;
    /** The real follower drops repeated seqs; a repeat would reach the publish a lone event skips. */
    yieldOnce?: boolean;
    hidden?: boolean;
    status?: string;
    researchSettings?: Record<string, unknown>;
    before?: { id: string; content: unknown[] }[];
    sessionId?: string;
    context?: Record<string, unknown>;
  } = {},
) {
  class ChatGenerationStalledError extends Error {}
  let shown = {
    messages: [
      { message: { id: "msg", content: options.viewContent ?? content } },
    ],
  };
  const imports: unknown[][] = [];
  let replayFrom: number | undefined;
  const snapshots: Array<{
    content: Record<string, unknown>[];
    metadata: Record<string, unknown>;
  }> = [];
  const generationRecoveries = new Map();
  const approvals: string[] = [];
  const owners = new Set<() => void>();
  const runtime = {
    models: [],
    registerThreadServerCancel(_thread: string, cancel: () => void) { owners.add(cancel); },
    setThreadRunning() {},
    clearThreadServerCancel(_thread: string, cancel: () => void) { owners.delete(cancel); },
    // The real store has these; a stand-in missing them would make approval recovery look broken.
    setToolConfirmation(_id: string, approval: string) { approvals.push(approval); },
    clearToolConfirmation() {},
    setToolNetworkRequest() {},
    setLivePrefill() {},
    setLiveDecode() {},
    setLiveCompacting() {},
    clearLiveGenerationForThread() {},
    setToolStatus() {},
  };
  const run = {
    id: "run",
    threadId: "thread",
    userMessageId: "user",
    assistantMessageId: "msg",
    status: options.status ?? (options.stallBefore ? "running" : "completed"),
    lastEventSeq: options.stallBefore ?? payloads.length,
    requestPayload: {
      research_handoff: options.researchSettings,
      model: "claude-test",
      provider_id: "provider-a",
      provider_type: "anthropic",
      provider_base_url: "https://api.anthropic.com/v1",
      provider_api_type: "chat_completions",
      external_model: "claude-test",
      session_id: options.sessionId ?? "saved-session",
    },
    createdAt: 1,
    startedAt: 1,
    completedAt: 100,
  };
  const context = vm.createContext({
    ...recovery,
    ...parser,
    ...pacing,
    createGenerationToolRecovery,
    unmarkedFolder: () => undefined,
    refreshSandboxFileTabs: () => {},
    contextUsageMarkers,
    readGenerationProgress,
    withClaudeStep,
    orderBySelectedBranch,
    providerCompactionConnectionKey,
    RUN_CHECKPOINT_INTERVAL_MS,
    generationRecoveries,
    useChatRuntimeStore: { getState: () => runtime },
    cancelChatGenerationRun: async () => {},
    budgetImpliesTruncation: () => false,
    saveStoredChatMessage: async (message: (typeof snapshots)[number]) => {
      snapshots.push(structuredClone(message));
    },
    followChatGenerationRun: async function* (
      _id: string,
      followOptions: { replayFrom: number },
    ) {
      replayFrom = followOptions.replayFrom;
      if (options.researchSettings) yield { run };
      for (let i = options.researchSettings ? 0 : followOptions.replayFrom; i < payloads.length; i++) {
        const update = {
          run,
          event: {
            seq: i + 1,
            type: "chunk",
            payload: payloads[i],
            createdAt: i + 1,
          },
        };
        yield update;
        if (!options.yieldOnce) yield update;
      }
      if (options.stallBefore) throw new ChatGenerationStalledError();
    },
    restoredAssistantStatus: () => ({ type: "complete", reason: "stop" }),
    isTerminalChatGenerationRun: () => !options.stallBefore,
    forgetServerActiveGenerationRun() {},
    ChatGenerationStalledError,
    getResearchThreadState: async () => ({ activeRun: null, hasRun: true }),
    ensureResearchRunFollowed() {},
    watchResearchRun: async function* () {},
    isPermanentResearchError: () => false,
    toast: { error() {} },
    notifyPromptQueueRunFailed() {},
    ...options.context,
  });
  vm.runInContext(executable, context);
  const stored = {
    id: "msg",
    role: "assistant",
    content,
    createdAt: 1,
    metadata: {
      generationRunId: "run",
      generationSeq: options.cursor ?? 0,
      generationStatus: "running",
      generationSettled: false,
      ...options.metadata,
    },
  };
  context.scheduleGenerationRecovery(
    "thread",
    stored,
    [...(options.before ?? []), stored],
    {
      threadListItem: () => ({
        getState: () => ({ id: "local-thread", remoteId: "thread" }),
      }),
      threads: () => ({
        getState: () => ({
          mainThreadId: options.hidden ? "other-thread" : "local-thread",
        }),
      }),
      thread: () => ({
        export: () => shown,
        import: (value: typeof shown) => {
          shown = value;
          imports.push(value.messages[0].message.content);
        },
      }),
    },
  );
  await generationRecoveries.get("run").promise;
  const final = snapshots.at(-1);
  assert.ok(final);
  if (!options.stallBefore && !options.researchSettings) {
    assert.equal(final.metadata.generationSettled, true);
  }
  assert.equal(final.metadata.generationSeq, payloads.length);
  return {
    owners,
    content: final.content,
    shown: shown.messages[0].message.content,
    shownMetadata: (
      shown.messages[0].message as { metadata?: { custom?: Record<string, unknown> } }
    ).metadata?.custom,
    imports,
    approvals,
    replayFrom,
    snapshots,
  };
}

test("the recovery scheduler persists later tool events between reasoning groups", async () => {
  const { content } = await recoverRun(
    [],
    [
      { choices: [{ delta: { reasoning_content: "before" } }] },
      start(),
      end(),
      { choices: [{ delta: { reasoning_content: "after" } }] },
      { choices: [{ delta: { content: "done" } }] },
    ],
  );
  assert.deepEqual(
    content.map((part) => part.type),
    ["reasoning", "tool-call", "reasoning", "text"],
  );
  assert.equal(content[1].result, "ok");
  assert.deepEqual(
    content
      .filter((part) => part.type === "reasoning")
      .map((part) => part.text),
    ["before", "after"],
  );
});

test("an answer picked up after a reload offers the file it changed in another folder", async () => {
  const row = { type: "tool-call", toolName: "python", result: { text: "ok", images: [], sessionId: "project-p1", files: [{ name: "plan.md", size: 9 }] } };
  const files = async (unmarked: number) => {
    const { content } = await recoverRun([], [start(), { ...end(), result: "Edited ./plan.md (1 replacement)\n__FOLDER__:1" }], {
      before: [{ id: "made", content: [row] }],
      context: { unmarkedFolder: () => unmarked },
      sessionId: "project-p1",
    });
    return (content[0].result as { files: unknown[] }).files;
  };
  assert.deepEqual(await files(0), [{ name: "plan.md", size: null }]);
  assert.deepEqual(await files(1), []);
});

test("the recovery scheduler persists provider compaction metadata", async () => {
  const { snapshots } = await recoverRun(
    [],
    [
      start(),
      end(),
      {
        _toolEvent: {
          type: "compaction_block",
          content: "Earlier conversation summary",
          encrypted_content: "opaque-compaction",
        },
      },
      { choices: [{ delta: { content: "done" } }] },
    ],
  );
  const metadata = snapshots.at(-1)?.metadata;
  assert.deepEqual(metadata?.providerCompaction, {
    type: "compaction",
    content: "Earlier conversation summary",
    encrypted_content: "opaque-compaction",
  });
  assert.equal(metadata?.providerCompactionAfterToolCalls, 1);
  assert.equal(metadata?.providerCompactionProviderType, "anthropic");
  assert.equal(metadata?.providerCompactionModelId, "claude-test");
  assert.equal(
    metadata?.providerCompactionConnectionKey,
    providerCompactionConnectionKey(
      "provider-a",
      "https://api.anthropic.com/v1",
      "chat_completions",
    ),
  );
});

test("a Claude tool step that arrives after a reload keeps its signed thinking", async () => {
  const thinking = { type: "thinking", thinking: "Look first.", signature: "signed" };
  const call = { type: "tool_use", id: "toolu_1", name: "edit_file", input: { path: "scene.glsl" } };
  const { snapshots } = await recoverRun([], [
    { choices: [{ delta: { extra_content: { anthropic: { content: [thinking, call] } } } }] },
    start("toolu_1"),
    end("toolu_1"),
    { choices: [{ delta: { content: "done" } }] },
  ], { metadata: { claudeParent: "parent" } });
  assert.deepEqual(snapshots.at(-1)?.metadata.claudeSteps, {
    toolu_1: [thinking, { type: "tool_use", id: "toolu_1" }],
  });
  assert.equal(snapshots.at(-1)?.metadata.claudeParent, "parent");
});

test("a run recovered while another chat is on screen saves without touching that chat", async () => {
  const payloads = [{ choices: [{ delta: { content: "done" } }] }];
  const { snapshots, imports } = await recoverRun([], payloads, { hidden: true });
  assert.equal(
    snapshots.at(-1)?.content.map((part) => part.text).join(""),
    "done",
  );
  assert.equal(imports.length, 0);
});

async function followLive(
  t: test.TestContext,
  script: (feed: {
    text: (delta: string) => unknown;
    send: (payload: unknown, status?: string) => unknown;
  }, paint: () => Promise<void>) => AsyncGenerator<unknown>,
  savedSeq: number,
) {
  const frames: Array<() => void> = [];
  const globals = globalThis as unknown as Record<string, unknown>;
  globals.requestAnimationFrame = (run: () => void) => frames.push(run);
  globals.cancelAnimationFrame = () => {};
  t.after(() => {
    delete globals.requestAnimationFrame;
    delete globals.cancelAnimationFrame;
  });
  let seq = 0;
  const run = (status: string) => ({
    id: "run",
    threadId: "thread",
    assistantMessageId: "msg",
    status,
    lastEventSeq: seq,
    requestPayload: { model: "m", session_id: "s" },
    createdAt: 1,
    startedAt: 1,
    completedAt: null,
  });
  const send = (payload: unknown, status = "running") => {
    seq += 1;
    return {
      run: run(status),
      event: { seq, type: "chunk", payload, createdAt: seq },
    };
  };
  const { imports, content } = await recoverRun(
    [],
    Array.from({ length: savedSeq }),
    {
      stallBefore: 1,
      context: {
        isTerminalChatGenerationRun: (value: { status: string }) =>
          value.status === "completed",
        followChatGenerationRun: async function* () {
          yield { run: run("running"), source: "snapshot" };
          yield* script(
            {
              send,
              text: (delta) => send({ choices: [{ delta: { content: delta } }] }),
            },
            async () => {
              for (const frame of frames.splice(0)) frame();
              await new Promise((resolve) => setImmediate(resolve));
            },
          );
        },
      },
    },
  );
  const spoken = (parts: unknown[]) =>
    (parts as { type: string; text?: string }[])
      .filter((part) => part.type === "text")
      .map((part) => part.text)
      .join("");
  return {
    texts: imports.map(spoken),
    kinds: imports.map((parts) => (parts as { type: string }[]).map((part) => part.type)),
    final: spoken(content),
  };
}

test("a followed reply publishes text once per frame, and never leaves text behind", async (t) => {
  const word = (index: number) => `${index % 10} `;
  const all = Array.from({ length: 100 }, (_, index) => word(index)).join("");
  const { texts, kinds, final } = await followLive(
    t,
    async function* ({ text, send }, paint) {
      for (let index = 0; index < 100; index += 1) yield text(word(index));
      await paint();
      yield text("tail ");
      yield send({ _toolEvent: start() });
      yield send({ _toolEvent: end() });
      yield text("done");
      yield send({ choices: [{ delta: {}, finish_reason: "stop" }] }, "completed");
    },
    105,
  );
  assert.deepEqual(texts, [
    "",
    word(0),
    all,
    `${all}tail `,
    `${all}tail `,
    `${all}tail done`,
  ]);
  assert.ok(kinds[3].includes("tool-call"));
  assert.equal(final, `${all}tail done`);
});

test("streamed tool arguments and output do not redraw a followed reply per event", async (t) => {
  for (const type of ["tool_args", "tool_output"]) {
    const { kinds, final } = await followLive(
      t,
      async function* ({ text, send }) {
        yield text("before ");
        yield send({ _toolEvent: start() });
        for (let index = 0; index < 200; index += 1) {
          yield send({
            _toolEvent: { type, tool_call_id: "call", tool_name: "python", text: "x" },
          });
        }
        yield send({ _toolEvent: end() });
        yield text("done");
        yield send({ choices: [{ delta: {}, finish_reason: "stop" }] }, "completed");
      },
      205,
    );
    assert.ok(kinds.length <= 6, `${type}: published ${kinds.length} times`);
    assert.equal(final, "before done");
  }
});

test("a hidden tab still shows a followed reply in steps of bounded size", async (t) => {
  const { texts } = await followLive(
    t,
    async function* ({ text, send }) {
      for (let index = 0; index < 400; index += 1) yield text("word ");
      yield send({ choices: [{ delta: {}, finish_reason: "stop" }] }, "completed");
    },
    401,
  );
  assert.ok(texts.length < 20, `published ${texts.length} times`);
  for (let index = 1; index < texts.length; index += 1) {
    assert.ok(texts[index].length - texts[index - 1].length <= pacing.MAX_HELD_CHARS + 5);
  }
  assert.equal(texts.at(-1), "word ".repeat(400));
});

test("a follow that fails shows the text the frame gate still held", async (t) => {
  const { texts } = await followLive(
    t,
    async function* ({ text }) {
      yield text("first ");
      yield text("held");
      throw new Error("The run was deleted");
    },
    0,
  );
  assert.deepEqual(texts, ["", "first ", "first held"]);
});

test("a progress frame that ends the replay shows the tool result it rebuilt", async () => {
  for (const progress of [
    { phase: "compacting" },
    { phase: "prefill", processed: 10, total: 100 },
  ]) {
    const { snapshots } = await recoverRun(
      [],
      [{ _toolEvent: start() }, { _toolEvent: end() }, { _generationProgress: progress }],
      { stallBefore: 3, yieldOnce: true },
    );
    assert.equal(snapshots.length, 2, `${progress.phase}: published before the stall`);
    assert.equal(snapshots[0].metadata.generationSettled, false);
    assert.equal(snapshots[0].content.at(-1)?.result, "ok");
  }
});

test("reopening a run that finished without the tab saves and renders only its end", async () => {
  const payloads = Array.from({ length: 400 }, (_, index) => ({
    choices: [{ delta: { content: `w${index} ` } }],
  }));
  const text = payloads.map((payload) => payload.choices[0].delta.content).join("");
  const { snapshots, imports } = await recoverRun([], payloads);
  assert.ok(snapshots.length <= 2, `saved ${snapshots.length} times`);
  for (const snapshot of snapshots) {
    assert.equal(snapshot.metadata.generationSettled, true);
    assert.equal(snapshot.content.map((part) => part.text).join(""), text);
  }
  assert.ok(imports.length <= 2, `rendered ${imports.length} times`);
});

test("a follow that stalls during catch-up saves its cursor with the replayed usage", async () => {
  const payloads = [
    { choices: [{ delta: { content: "partial" } }] },
    {
      choices: [],
      usage: { completion_tokens: 7 },
      timings: { predicted_n: 7 },
    },
  ];
  const { snapshots } = await recoverRun([], payloads, { stallBefore: 10 });
  assert.equal(snapshots.length, 1, "nothing is published before catch-up");
  const { metadata, content } = snapshots[0];
  assert.deepEqual(metadata.incomplete, { reason: "interrupted" });
  assert.equal(content.map((part) => part.text).join(""), "partial");
  assert.deepEqual(metadata.generationRecoveryUsage, { completion_tokens: 7 });
  assert.deepEqual(metadata.generationRecoveryTimings, { predicted_n: 7 });
  assert.equal(metadata.generationChunkCount, 1);
  assert.equal(metadata.generationFirstChunkAt, 1);
});

test("a recovered turn keeps the reasoning cut the backend reported", async () => {
  const { snapshots } = await recoverRun(
    [],
    [
      { choices: [{ delta: { reasoning_content: "The tokens are `" } }] },
      { choices: [], quote_cut: true },
      { choices: [{ delta: {}, finish_reason: "stop" }] },
    ],
  );
  assert.deepEqual(snapshots.at(-1)?.metadata.incomplete, {
    reason: "quote_cut",
  });
});

test("a recovery resumed past the cut keeps the stamp the producer saved", async () => {
  const { snapshots } = await recoverRun(
    [],
    [
      { choices: [{ delta: { content: "The token is `" } }] },
      { choices: [], quote_cut: true },
      { choices: [{ delta: {}, finish_reason: "stop" }] },
    ],
    { cursor: 2, metadata: { incomplete: { reason: "quote_cut" } } },
  );
  assert.deepEqual(snapshots.at(-1)?.metadata.incomplete, {
    reason: "quote_cut",
  });
});

test("the recovery scheduler completes a saved pending card", async () => {
  const { content } = await recoverRun(
    [
      {
        type: "tool-call",
        toolCallId: "call_0:saved-id",
        toolName: "python",
        args: {},
      },
    ],
    [end()],
  );
  assert.equal(content.length, 1);
  assert.equal(content[0].toolCallId, "call_0:saved-id");
  assert.deepEqual(content[0].result, {
    text: "ok",
    images: [],
    files: [],
    sessionId: "saved-session",
  });
});

test("explicit think tags do not shift replayed tool offsets", async () => {
  const { content } = await recoverRun(
    [],
    [
      { choices: [{ delta: { content: "<think>before</think>" } }] },
      start(),
      end(),
      { choices: [{ delta: { content: "<think>after</think>done" } }] },
    ],
  );
  assert.deepEqual(
    content.map((part) => part.type),
    ["reasoning", "tool-call", "reasoning", "text"],
  );
  assert.deepEqual(
    content
      .filter((part) => part.type === "reasoning")
      .map((part) => part.text),
    ["before", "after"],
  );
});

test("the scheduler recovers old approval identities without replaying saved text", async () => {
  const saved = {
    type: "tool-call",
    toolCallId: "session:thread:approval-1",
    toolName: "edit_file",
    args: { path: "scene.glsl" },
  };
  const result = await recoverRun(
    [{ type: "text", text: "Working:" }, saved],
    [
      { choices: [{ delta: { content: "Working:" } }] },
      { ...start(), approval_id: "approval-1", awaiting_confirmation: true },
      end(),
    ],
    { cursor: 2 },
  );
  assert.equal(result.replayFrom, 0);
  assert.equal(recovery.generationRawContent(result.content).raw, "Working:");
  assert.equal(result.content.length, 2);
  assert.equal(result.content[1].toolCallId, saved.toolCallId);
  assert.equal(result.content[1].result, "ok");
  assert.deepEqual(result.shown, result.content);
});

test("the scheduler imports each live call once across reused backend ids", async () => {
  for (const approval of [false, true]) {
    const viewContent = [0, 1].map((i) => ({
      type: "tool-call",
      toolCallId: approval
        ? `session:thread:approval-${i}`
        : `call_0:live-${i}`,
      toolName: "edit_file",
      args: { path: "scene.glsl" },
      result: `result-${i}`,
    }));
    const result = await recoverRun(
      [],
      [
        { ...start(), ...(approval ? { approval_id: "approval-0" } : {}) },
        { ...end(), result: "result-0" },
        { ...start(), ...(approval ? { approval_id: "approval-1" } : {}) },
        { ...end(), result: "result-1" },
      ],
      { viewContent },
    );
    assert.equal(result.content.length, 2);
    assert.deepEqual(result.shown, result.content);
    assert.deepEqual(
      result.content.map((part) => part.result),
      ["result-0", "result-1"],
    );
    assert.ok(result.imports.length > 0);
    assert.ok(result.imports.every((parts) => parts.length === 2));
  }
});

test("replay persists document citations without duplicate sources", async () => {
  const citation = {
    type: "page_location",
    document_title: "Report",
    document_index: 0,
    start_page_number: 1,
    end_page_number: 2,
    cited_text: "Supporting passage",
  };
  const event = { type: "document_citations", citations: [citation] };
  const result = await recoverRun(
    [],
    [
      { choices: [{ delta: { content: "Answer [1]" } }] },
      { _toolEvent: event },
      event,
    ],
  );
  assert.equal(recovery.generationRawContent(result.content).raw, "Answer [1]");
  assert.deepEqual(
    result.content.filter((part) => part.type === "source"),
    [
      {
        type: "source",
        sourceType: "url",
        id: "#anthropic-doc-0#page_location:1:2",
        url: "#anthropic-doc-0",
        title: "Report",
        metadata: { description: "Supporting passage" },
      },
    ],
  );
  assert.deepEqual(result.shown, result.content);
  const resumed = await recoverRun(result.content, [event, event], {
    cursor: 1,
  });
  assert.equal(
    resumed.content.filter((part) => part.type === "source").length,
    1,
  );
});

test("research handoffs stay hidden and approval cards finish", async () => {
  for (const gated of [false, true]) {
    const event = {
      ...start(),
      tool_name: "deep_research",
      arguments: { question: "Research this" },
      ...(gated
        ? { awaiting_confirmation: true, approval_id: "approval" }
        : {}),
    };
    const result = await recoverRun(
      [],
      [
        event,
        {
          ...end(),
          tool_name: "deep_research",
          result: "Deep Research has started",
        },
      ],
    );
    assert.equal(result.content.length, gated ? 1 : 0);
    if (gated)
      assert.equal(result.content[0].result, "Deep Research has started");
  }
});

test("a research handoff replayed after a reload starts its research run", async () => {
  const handoff = [
    {
      ...start(),
      tool_name: "deep_research",
      arguments: { question: "Research this" },
    },
    { ...end(), tool_name: "deep_research", result: "Deep Research has started" },
    { choices: [{ delta: { content: "I'm looking into it." } }] },
  ];
  const settings = {
    inferenceRequest: { model: "claude-test", provider_id: "provider-a" },
    instructions: "original instructions",
    websitePolicy: { allowedDomains: ["example.org"], blockedDomains: [] },
  };
  for (const status of ["completed", "cancelled", "failed", "missing", "race"]) {
    const created: Record<string, unknown>[] = [];
    const result = await recoverRun([], handoff, {
      status: ["missing", "race"].includes(status) ? "completed" : status,
      researchSettings: status === "missing" ? undefined : settings,
      context: {
        getResearchThreadState: async () => ({
          activeRun: status === "race" && created.length
            ? { id: "research", assistantMessageId: "msg", userMessageId: "user", lastEventSeq: 1 }
            : null,
          hasRun: false,
        }),
        createResearchRun: async (input: Record<string, unknown>) => {
          created.push(structuredClone(input));
          if (status === "race") throw new Error("Claimed in another tab");
          return { id: "research", assistantMessageId: "msg", lastEventSeq: 1 };
        },
      },
    });
    if (!["completed", "race", "failed"].includes(status)) {
      assert.equal(result.snapshots.at(-1)?.metadata.generationSettled, true);
      assert.deepEqual(created, []);
      continue;
    }
    assert.deepEqual(created, [
      {
        threadId: "thread",
        userMessageId: "user",
        assistantMessageId: "msg",
        question: "Research this",
        recoveredGenerationId: "run",
        ...settings,
      },
    ]);
    assert.deepEqual(result.content, []);
    assert.equal(result.snapshots.at(-1)?.metadata.generationSettled, false);
    assert.equal(result.shownMetadata?.researchRunId, "research");
    assert.equal(result.shownMetadata?.generationSettled, true);
  }
});

test("Gemini native results and later images survive reloads", async () => {
  const code = {
    executableCode: { language: "PYTHON", code: "print(1)" },
    thoughtSignature: "code-signature",
  };
  const output = {
    codeExecutionResult: { outcome: "OUTCOME_OK", output: "1" },
  };
  const image = {
    inlineData: { mimeType: "image/png", data: "cGxvdA==" },
    thoughtSignature: "image-signature",
  };
  const event = {
    ...start(),
    tool_name: "code_execution",
    arguments: { google: { native_part: { parts: [code] } } },
  };
  const completion = {
    ...end(),
    tool_name: "code_execution",
    google: { native_part: { parts: [output] } },
  };
  const saved = {
    type: "tool-call",
    toolCallId: "call_0:saved",
    backendToolCallId: "call_0",
    toolName: "code_execution",
    args: event.arguments,
  };
  const result = await recoverRun([saved], [event, completion], { cursor: 1 });
  const args = result.content[0].args as typeof event.arguments;
  assert.deepEqual(args.google.native_part.parts, [code, output]);
  const resumed = await recoverRun(
    result.content,
    [
      event,
      completion,
      {
        ...end(),
        tool_name: "code_execution",
        google: { native_part: { parts: [image] } },
        result: '1\n__IMAGES__:["plot.png"]',
      },
    ],
    { cursor: 2 },
  );
  assert.equal(resumed.content.length, 1);
  const merged = resumed.content[0].args as typeof event.arguments;
  assert.deepEqual(merged.google.native_part.parts, [code, output, image]);
  assert.deepEqual(
    JSON.parse(String(resumed.content[0].argsText)).google.native_part.parts,
    [code, output, image],
  );
  assert.deepEqual(saved.args.google.native_part.parts, [code]);
});

test("legacy Gemini signatures and image calls retain exact arguments", () => {
  const code = {
    executableCode: { code: "print(1)" },
    thought_signature: "legacy-signature",
  };
  const image = {
    inlineData: { mimeType: "image/png", data: "aW1hZ2U=" },
    thoughtSignature: "image-signature",
  };
  for (const toolName of ["code_execution", "image_generation"]) {
    const carried: Carried[] = [];
    const replay = createGenerationToolRecovery(carried, "run").apply;
    const argsText = `{"id":9007199254740993,"google":{"native_part":${JSON.stringify(toolName === "code_execution" ? code : {})}}}`;
    replay(
      {
        ...start(),
        tool_name: toolName,
        arguments: JSON.parse(argsText),
        arguments_text: argsText,
      },
      0,
      1,
    );
    replay(
      {
        ...end(),
        tool_name: toolName,
        google: { native_part: { parts: [image] } },
        ...(toolName === "image_generation"
          ? { image_b64: "aW1hZ2U=", image_mime: "image/png" }
          : {}),
      },
      0,
      2,
    );
    const part = carried[0].part as Record<string, unknown>;
    const expected =
      toolName === "code_execution"
        ? [
            {
              executableCode: code.executableCode,
              thoughtSignature: "legacy-signature",
            },
            image,
          ]
        : [image];
    assert.deepEqual(
      JSON.parse(String(part.argsText)).google.native_part.parts,
      expected,
    );
    assert.match(String(part.argsText), /9007199254740993/);
    if (toolName === "image_generation")
      assert.equal(
        (part.result as Record<string, unknown>).image_b64,
        "aW1hZ2U=",
      );
  }
});

test("citations retain safe URLs and distinct footnotes", async () => {
  const base = {
    type: "char_location",
    document_index: 2,
    start_char_index: 0,
    end_char_index: 10,
    cited_text: "x".repeat(300),
  };
  const result = await recoverRun(
    [],
    [
      {
        type: "document_citations",
        citations: [
          null,
          [],
          { ...base, source: "javascript:alert(1)" },
          { ...base, source: "https://example.com/report" },
          {
            ...base,
            source: "https://example.com/report",
            start_char_index: 10,
            end_char_index: 20,
          },
        ],
      },
    ],
  );
  assert.equal(result.content.length, 3);
  assert.deepEqual(
    result.content.map((part) => part.url),
    [
      "#anthropic-doc-2",
      "https://example.com/report",
      "https://example.com/report",
    ],
  );
  assert.equal(new Set(result.content.map((part) => part.id)).size, 3);
  assert.ok(
    result.content.every(
      (part) =>
        (part.metadata as { description: string }).description.length === 243,
    ),
  );
});

test("calls a provider gave no id to open one card each", async () => {
  const call = (name: string) => ({
    type: "tool_start",
    tool_call_id: "",
    tool_name: name,
    arguments: { path: `${name}.ts` },
  });
  const { content } = await recoverRun(
    [],
    [call("read_file"), call("edit_file")],
  );
  const cards = content.filter((part) => part.type === "tool-call");
  assert.deepEqual(
    cards.map((part) => part.toolName),
    ["read_file", "edit_file"],
  );
  assert.equal(new Set(cards.map((part) => part.toolCallId)).size, 2);
});

test("an id-less completion closes the most recent open card", async () => {
  const { content } = await recoverRun(
    [],
    [
      { type: "tool_start", tool_call_id: "", tool_name: "read_file" },
      { type: "tool_start", tool_call_id: "", tool_name: "edit_file" },
      { type: "tool_end", tool_call_id: "", result: "wrote it" },
    ],
  );
  const cards = content.filter((part) => part.type === "tool-call");
  assert.deepEqual(
    cards.map((part) => [part.toolName, part.result]),
    [
      ["read_file", undefined],
      ["edit_file", "wrote it"],
    ],
  );
});

test("saved id-less cards each keep their own pending slot", async () => {
  const saved = (name: string) => ({
    type: "tool-call",
    toolCallId: `${name}:saved`,
    backendToolCallId: "",
    toolName: name,
    args: {},
    argsText: "{}",
  });
  const { content } = await recoverRun(
    [saved("read_file"), saved("edit_file")],
    [
      { type: "tool_end", tool_call_id: "", result: "second" },
      { type: "tool_end", tool_call_id: "", result: "first" },
    ],
  );
  const cards = content.filter((part) => part.type === "tool-call");
  assert.deepEqual(
    cards.map((part) => [part.toolName, part.result]),
    [
      ["read_file", "first"],
      ["edit_file", "second"],
    ],
  );
});

test("a full identity replay does not republish the saved history", async () => {
  const legacy = {
    type: "tool-call",
    toolCallId: "call_7:legacy",
    toolName: "edit_file",
    args: {},
    argsText: "{}",
  };
  const history = Array.from({ length: 12 }, (_, i) => ({
    choices: [{ delta: { content: `t${i}` } }],
  }));
  const { replayFrom, imports } = await recoverRun(
    [legacy],
    [
      ...history,
      { type: "tool_start", tool_call_id: "call_7", tool_name: "edit_file" },
      { type: "tool_end", tool_call_id: "call_7", result: "done" },
    ],
    { cursor: 12 },
  );
  assert.equal(replayFrom, 0, "a legacy card still replays from the start");
  assert.ok(
    imports.length <= 4,
    `history must not be republished, got ${imports.length} imports`,
  );
});

test("recovery rebuilds the Sources panel from a replayed web search", async () => {
  const result = [
    "Title: Unsloth docs",
    "URL: https://docs.unsloth.ai/",
    "Snippet: fine-tuning guide",
  ].join("\n");
  const { content } = await recoverRun(
    [],
    [
      { type: "tool_start", tool_call_id: "ws_1", tool_name: "web_search" },
      { type: "tool_end", tool_call_id: "ws_1", result },
    ],
  );
  const sources = content.filter((part) => part.type === "source");
  assert.deepEqual(
    sources.map((part) => [part.url, part.title]),
    [["https://docs.unsloth.ai/", "Unsloth docs"]],
  );
  assert.equal(
    content.at(-1)?.type,
    "source",
    "sources trail the reply, as the live path yields them",
  );
});

test("rebuilt sources do not duplicate ones already saved", async () => {
  const result = "Title: Docs\nURL: https://docs.unsloth.ai/\nSnippet: guide";
  const saved = [
    {
      type: "tool-call",
      toolCallId: "ws_1:saved",
      backendToolCallId: "ws_1",
      toolName: "web_search",
      args: {},
      argsText: "{}",
      result,
    },
    {
      type: "source",
      sourceType: "url",
      id: "https://docs.unsloth.ai/",
      url: "https://docs.unsloth.ai/",
      title: "Docs",
    },
  ];
  const { content } = await recoverRun(saved, [
    { choices: [{ delta: { content: "more" } }] },
  ]);
  assert.equal(content.filter((part) => part.type === "source").length, 1);
});

test("an unsafe search URL never reaches the Sources panel", async () => {
  const { content } = await recoverRun(
    [],
    [
      { type: "tool_start", tool_call_id: "ws_2", tool_name: "web_fetch" },
      {
        type: "tool_end",
        tool_call_id: "ws_2",
        result: "Title: Bad\nURL: javascript:alert(1)\nSnippet: no",
      },
    ],
  );
  assert.equal(content.filter((part) => part.type === "source").length, 0);
});

test("a web search completed twice keeps the citation list", async () => {
  const citations = [
    "Title: Unsloth docs",
    "URL: https://docs.unsloth.ai/",
    "Snippet: guide",
  ].join("\n");
  const { content } = await recoverRun(
    [],
    [
      { type: "tool_start", tool_call_id: "ws_0", tool_name: "web_search" },
      { type: "tool_end", tool_call_id: "ws_0", result: "Searching: unsloth" },
      { type: "tool_end", tool_call_id: "ws_0", result: citations },
    ],
  );
  const card = content.find((part) => part.type === "tool-call");
  assert.equal(card?.result, citations);
  assert.deepEqual(
    content.filter((part) => part.type === "source").map((part) => part.url),
    ["https://docs.unsloth.ai/"],
  );
});

test("a start on the same id still opens a second round", async () => {
  const { content } = await recoverRun(
    [],
    [
      { type: "tool_start", tool_call_id: "call_0", tool_name: "edit_file" },
      { type: "tool_end", tool_call_id: "call_0", result: "first" },
      { type: "tool_start", tool_call_id: "call_0", tool_name: "edit_file" },
      { type: "tool_end", tool_call_id: "call_0", result: "second" },
    ],
  );
  assert.deepEqual(
    content
      .filter((part) => part.type === "tool-call")
      .map((part) => part.result),
    ["first", "second"],
  );
});

test("a legacy id-less pending card is matched through replay", async () => {
  const legacy = {
    type: "tool-call",
    toolCallId: "edit_file_1757000000000",
    toolName: "edit_file",
    args: {},
    argsText: "{}",
  };
  const { content, replayFrom } = await recoverRun(
    [legacy],
    [
      { type: "tool_start", tool_call_id: "", tool_name: "edit_file" },
      { type: "tool_end", tool_call_id: "", result: "done" },
    ],
    { cursor: 1 },
  );
  assert.equal(replayFrom, 0, "an identity-less card replays from the start");
  const cards = content.filter((part) => part.type === "tool-call");
  assert.equal(
    cards.length,
    1,
    "the historical start must not open a second card",
  );
  assert.equal(cards[0].result, "done");
});

test("a citation result reaches a card whose placeholder was already saved", async () => {
  const citations = [
    "Title: Unsloth docs",
    "URL: https://docs.unsloth.ai/",
    "Snippet: guide",
  ].join("\n");
  const saved = {
    type: "tool-call",
    toolCallId: "ws_0:saved",
    backendToolCallId: "ws_0",
    toolName: "web_search",
    args: {},
    argsText: "{}",
    result: "Searching: unsloth",
  };
  const { content } = await recoverRun(
    [saved],
    [{ type: "tool_end", tool_call_id: "ws_0", result: citations }],
  );
  const cards = content.filter((part) => part.type === "tool-call");
  assert.equal(cards.length, 1);
  assert.equal(cards[0].result, citations);
  assert.deepEqual(
    content.filter((part) => part.type === "source").map((part) => part.url),
    ["https://docs.unsloth.ai/"],
  );
});

test("a saved completed card still yields to a new round on its id", async () => {
  const saved = {
    type: "tool-call",
    toolCallId: "call_0:saved",
    backendToolCallId: "call_0",
    toolName: "edit_file",
    args: {},
    argsText: "{}",
    result: "first",
  };
  const { content } = await recoverRun(
    [saved],
    [
      { type: "tool_start", tool_call_id: "call_0", tool_name: "edit_file" },
      { type: "tool_end", tool_call_id: "call_0", result: "second" },
    ],
  );
  assert.deepEqual(
    content
      .filter((part) => part.type === "tool-call")
      .map((part) => part.result),
    ["first", "second"],
  );
});

test("a settled recovery reports the tool calls it restored", async () => {
  const { content, snapshots } = await recoverRun(
    [],
    [
      { type: "tool_start", tool_call_id: "call_0", tool_name: "edit_file" },
      { type: "tool_end", tool_call_id: "call_0", result: "ok" },
    ],
  );
  assert.equal(content.filter((part) => part.type === "tool-call").length, 1);
  const final = snapshots.at(-1);
  const details = final?.metadata.responseDetails as { toolCalls: string[] };
  const timing = final?.metadata.timing as { toolCallCount: number };
  assert.deepEqual(details.toolCalls, ["edit_file"]);
  assert.equal(timing.toolCallCount, 1);
});

test("repeated source ids pair one to one instead of multiplying", () => {
  const url = "https://docs.unsloth.ai/";
  const source = () => ({ type: "source", sourceType: "url", id: url, url });
  const view = [{ type: "text", text: "answer" }, source(), source()];
  const recovered = [{ type: "text", text: "answer" }, source(), source()];
  let carriedView = view;
  for (let round = 0; round < 3; round++) {
    carriedView = recovery.recoveredContentToImport(
      carriedView,
      recovered,
    ) as typeof view;
    assert.equal(
      carriedView.filter((part) => part.type === "source").length,
      2,
      `round ${round}`,
    );
  }
});

test("a legacy completed card takes its citation result", async () => {
  const citations = "Title: Docs\nURL: https://docs.unsloth.ai/\nSnippet: g";
  const legacy = {
    type: "tool-call",
    toolCallId: "ws_0:9f1c-legacy-uuid",
    toolName: "web_search",
    args: {},
    argsText: "{}",
    result: "Searching: unsloth",
  };
  const { content } = await recoverRun(
    [legacy],
    [{ type: "tool_end", tool_call_id: "ws_0", result: citations }],
  );
  const cards = content.filter((part) => part.type === "tool-call");
  assert.equal(cards.length, 1);
  assert.equal(cards[0].result, citations);
  assert.deepEqual(
    content.filter((part) => part.type === "source").map((part) => part.url),
    ["https://docs.unsloth.ai/"],
  );
});

test("a repeated id-less ending replaces the card it already finished", async () => {
  const { content } = await recoverRun(
    [],
    [
      { type: "tool_start", tool_call_id: "", tool_name: "web_search" },
      { type: "tool_end", tool_call_id: "", result: "Searching: unsloth" },
      { type: "tool_end", tool_call_id: "", result: "final answer" },
    ],
  );
  const cards = content.filter((part) => part.type === "tool-call");
  assert.equal(cards.length, 1);
  assert.equal(cards[0].result, "final answer");
});

test("a divergent reply wins over a view that is only a tool card", () => {
  const view: Record<string, unknown>[] = [
    {
      type: "tool-call",
      toolCallId: "old:card",
      toolName: "edit_file",
      result: "stale",
    },
  ];
  const recovered: Record<string, unknown>[] = [
    { type: "text", text: "server repaired response" },
  ];
  assert.deepEqual(
    recovery.recoveredContentToImport(view, recovered),
    recovered,
  );
});

test("the id-less sentinel keeps the file searchable and cannot collide", () => {
  const src = readFileSync(
    new URL(
      "../src/features/chat/utils/generation-tool-recovery.ts",
      import.meta.url,
    ),
    "utf8",
  );
  assert.ok(!src.includes("\0"), "a NUL byte makes the file read as binary");
  // A backend tool call id must satisfy ^[a-zA-Z0-9_-]+$, so '#' can never appear in one.
  for (const key of src.matchAll(/`(#idless:[^`]*)`/g)) {
    assert.ok(/^#/.test(key[1]), key[1]);
  }
  assert.equal(src.match(/`#idless:/g)?.length, 3);
});

test("a source an earlier recovery saved stays behind text replayed after it", async () => {
  const citations = "Title: Docs\nURL: https://docs.unsloth.ai/\nSnippet: g";
  const saved = [
    { type: "text", text: "Searching." },
    {
      type: "tool-call",
      toolCallId: "ws_0:run:1",
      backendToolCallId: "ws_0",
      toolName: "web_search",
      args: {},
      argsText: "{}",
      result: citations,
    },
    {
      type: "source",
      sourceType: "url",
      id: "https://docs.unsloth.ai/",
      url: "https://docs.unsloth.ai/",
      title: "Docs",
    },
  ];
  const { content } = await recoverRun(saved, [
    { choices: [{ delta: { content: " Here is **what" } }] },
    { choices: [{ delta: { content: " I found** next." } }] },
  ]);

  assert.equal(content.at(-1)?.type, "source");
  assert.deepEqual(
    content.filter((part) => part.type === "source").map((part) => part.url),
    ["https://docs.unsloth.ai/"],
  );
  assert.equal(
    content
      .filter((part) => part.type === "text")
      .map((part) => part.text)
      .join(""),
    "Searching. Here is **what I found** next.",
  );
  assert.equal(
    content.filter((part) => part.type === "text").length,
    2,
    "the text either side of the card, not cut again by the source",
  );
});

test("two rounds finding the same page keep a source each, with their own titles", async () => {
  const first = "Title: Docs v1\nURL: https://docs.unsloth.ai/\nSnippet: first";
  const second = "Title: Docs v2\nURL: https://docs.unsloth.ai/\nSnippet: second";
  const { content } = await recoverRun(
    [],
    [
      { type: "tool_start", tool_call_id: "ws_0", tool_name: "web_search" },
      { type: "tool_end", tool_call_id: "ws_0", result: first },
      { type: "tool_start", tool_call_id: "ws_1", tool_name: "web_search" },
      { type: "tool_end", tool_call_id: "ws_1", result: second },
    ],
  );
  assert.deepEqual(
    content.filter((part) => part.type === "source").map((part) => part.title),
    ["Docs v1", "Docs v2"],
  );
});

test("a card that finishes twice rebuilds its sources from the newer result", () => {
  // Key the cache on the result, not the card id: OpenAI Responses ends a web search twice.
  const carried: Carried[] = [];
  const { apply, withSources } = createGenerationToolRecovery(carried, "run");
  apply({ type: "tool_start", tool_call_id: "ws_0", tool_name: "web_search" }, 0, 1);
  apply(
    {
      type: "tool_end",
      tool_call_id: "ws_0",
      result: "Title: Placeholder\nURL: https://example.com/a\nSnippet: first",
    },
    0,
    2,
  );
  assert.deepEqual(
    withSources<Record<string, unknown>>([]).map((part) => part.title),
    ["Placeholder"],
  );
  apply(
    {
      type: "tool_end",
      tool_call_id: "ws_0",
      result: "Title: Cited\nURL: https://example.com/b\nSnippet: second",
    },
    0,
    3,
  );
  assert.deepEqual(
    withSources<Record<string, unknown>>([]).map((part) => part.title),
    ["Cited"],
    "the second completion's sources, not the ones parsed for the first",
  );
});

test("each rebuild yields its own source objects", () => {
  const carried: Carried[] = [];
  const { apply, withSources } = createGenerationToolRecovery(carried, "run");
  apply({ type: "tool_start", tool_call_id: "ws_0", tool_name: "web_search" }, 0, 1);
  apply(
    {
      type: "tool_end",
      tool_call_id: "ws_0",
      result: "Title: Docs\nURL: https://example.com/a\nSnippet: only",
    },
    0,
    2,
  );
  const first = withSources<Record<string, unknown>>([])[0];
  first.title = "edited";
  (first.metadata as Record<string, unknown>).description = "edited";
  const second = withSources<Record<string, unknown>>([])[0];
  assert.notEqual(first, second);
  assert.equal(second.title, "Docs");
  assert.deepEqual(second.metadata, { description: "only" });
});

test("recovery keeps a model note on the finished card it targets", () => {
  const carried: Carried[] = [];
  const replay = createGenerationToolRecovery(carried, "run").apply;
  replay(start(), 12, 1);
  replay(end(), 20, 2);
  const note = {
    type: "tool_model_note",
    tool_call_id: "call_0",
    suffix: "\n\nbudget",
  };
  replay({ _toolEvent: note }, 20, 3);
  replay(note, 20, 3);
  const part = carried[0].part as Record<string, unknown>;
  assert.equal(carried.length, 1);
  assert.equal(part.result, "ok");
  assert.deepEqual(part.provenance, { model_suffix: "\n\nbudget" });
});

test("recovery keeps literal think tags as the live stream marked them", async () => {
  const answer = 'Use re.sub(r"<think>.*?</think>", "", s).';
  const { content, snapshots } = await recoverRun(
    [],
    [
      { choices: [{ delta: { reasoning_content: "Match up to </think>." } }] },
      { choices: [{ delta: { content: answer } }] },
    ],
  );
  assert.equal(snapshots.at(-1)?.metadata.splitReasoningSeen, true);
  assert.deepEqual(content, [
    { type: "reasoning", text: "Match up to </think>." },
    { type: "text", text: answer },
  ]);
});

test("recovery parses inline tags unless the run had split-out reasoning", async () => {
  const later = [{ choices: [{ delta: { content: "<think>plan</think>done" } }] }];
  const inline = await recoverRun([{ type: "reasoning", text: "first" }], later);
  assert.deepEqual(
    inline.content.map((part) => part.type),
    ["reasoning", "text"],
  );
  const split = await recoverRun([{ type: "reasoning", text: "first" }], later, {
    metadata: { splitReasoningSeen: true },
  });
  assert.deepEqual(split.content.at(-1), {
    type: "text",
    text: "<think>plan</think>done",
  });
});

test("recovery completes an inline opener a checkpoint saved mid-tag", async () => {
  const later = [{ choices: [{ delta: { content: "nk>Plan.</think>Answer" } }] }];
  const inline = await recoverRun([{ type: "text", text: "<thi" }], later);
  assert.deepEqual(inline.content, [
    { type: "reasoning", text: "Plan." },
    { type: "text", text: "Answer" },
  ]);
  const split = await recoverRun([{ type: "text", text: "a <thi" }], [
    { choices: [{ delta: { content: "nk> b" } }] },
  ], { metadata: { splitReasoningSeen: true } });
  assert.deepEqual(split.content, [{ type: "text", text: "a <think> b" }]);
  const settled = [
    { type: "text", text: "a <thi" },
    { type: "tool-call", toolCallId: "c1" },
    { type: "text", text: "nk> b" },
  ];
  const { raw, carried } = recovery.generationRawContent(settled);
  assert.deepEqual(parser.parseAssistantContent(raw).map((part) => part.type), ["text"]);
  assert.equal(carried.length, 1);
});

test("a failed handoff stays replayable until research owns the message", async () => {
  const events = [
    { choices: [{ delta: { content: "I'll research that." } }] },
    ...Array.from({ length: 100 }, () => ({ choices: [] })),
    { ...start(), tool_name: "deep_research", arguments: { question: "Study this" } },
    { ...end(), tool_name: "deep_research", result: "Deep Research has started" },
  ];
  const researchSettings = { inferenceRequest: { model: "local" } };
  for (const failAt of ["lookup", "create"]) {
    const failed = await recoverRun([], events, {
      researchSettings,
      context: {
        getResearchThreadState: async () => {
          if (failAt === "lookup") throw new Error("offline");
          return { activeRun: null, hasRun: false };
        },
        createResearchRun: async () => { throw new Error("offline"); },
      },
    });
    assert.ok(failed.snapshots.every(({ metadata }) => recovery.generationNeedsRecovery(metadata)));
    const saved = failed.snapshots.at(-1)!;
    const retry = await recoverRun(saved.content, events, {
      researchSettings,
      metadata: saved.metadata,
      cursor: events.length,
      context: {
        getResearchThreadState: async () => ({ activeRun: null, hasRun: false }),
        createResearchRun: async () => ({ id: "retried", lastEventSeq: 1 }),
      },
    });
    assert.equal(retry.snapshots.length, 1, "only the initial snapshot should be checkpointed");
    assert.equal(retry.shownMetadata?.researchRunId, "retried");
    assert.equal(retry.shownMetadata?.generationSettled, true);
    assert.deepEqual(retry.shown.map((part) => (part as { text: string }).text), ["I'll research that."]);
  }
});

test("a stopped research claim does not keep retrying on each reload", async () => {
  const result = await recoverRun([], [
    { ...end(), tool_name: "deep_research", result: "Deep Research has started" },
  ], {
    researchSettings: { inferenceRequest: { model: "local" } },
    context: {
      getResearchThreadState: async () => ({ activeRun: null, hasRun: false }),
      createResearchRun: async () => { throw new Error("Stopped"); },
      isPermanentResearchError: () => true,
    },
  });
  assert.equal(result.snapshots.at(-1)?.metadata.generationSettled, true);
});

test("Stop during either lookup targets the generation, never a later research retry", async () => {
  for (const stopOnLookup of [1, 2]) {
    const cancelled: unknown[] = [];
    let stop!: () => void;
    let lookups = 0;
    const result = await recoverRun([], [
      { ...end(), tool_name: "deep_research", result: "Deep Research has started" },
    ], {
      researchSettings: { inferenceRequest: { model: "local" } },
      context: {
        registerRecoveredRunStop: (_threadId: string, cancel: () => void) => {
          stop = cancel;
          return () => {};
        },
        getResearchThreadState: async () => {
          if (++lookups < stopOnLookup) return { activeRun: null, hasRun: false };
          stop();
          return {
            activeRun: { id: "other-tab", retryCount: 3, assistantMessageId: "msg", userMessageId: "user" },
            hasRun: true,
          };
        },
        createResearchRun: async () => { throw new Error("Run already claimed"); },
        cancelChatGenerationRun: async (id: string) => { cancelled.push(id); },
        cancelResearchRun: async (id: string) => { cancelled.push(id); },
      },
    });
    assert.deepEqual(cancelled, ["run"]);
    assert.equal(result.shownMetadata?.researchRunId, undefined);
  }
});

test("off-screen research keeps a store follower after creation or adoption", async () => {
  for (const adopt of [false, true]) {
    const run = { id: "research", assistantMessageId: "msg", userMessageId: "user", lastEventSeq: 1, retryCount: adopt ? 1 : 0 };
    const followed: unknown[] = [];
    const cancelled: unknown[] = [];
    let finish!: () => void;
    const pending = new Promise<void>((resolve) => { finish = resolve; });
    const result = await recoverRun([], [
      { ...end(), tool_name: "deep_research", result: "Deep Research has started" },
    ], {
      hidden: true,
      researchSettings: { inferenceRequest: { model: "local" }, stopWhenUnattended: true },
      context: {
        getResearchThreadState: async () => ({ activeRun: adopt ? run : null, hasRun: adopt }),
        createResearchRun: async () => run,
        ensureResearchRunFollowed: (id: string, initialRun: unknown) => {
          followed.push([id, initialRun]);
        },
        watchResearchRun: async function* () {
          yield run;
          await pending;
        },
        cancelResearchRun: async (...args: unknown[]) => { cancelled.push(args); },
      },
    });
    assert.deepEqual(result.imports, []);
    assert.deepEqual(followed, [[run.id, run]]);
    assert.equal(result.owners.size, 1);
    for (const stop of result.owners) stop();
    assert.deepEqual(cancelled, [[run.id, run.retryCount]]);
    finish();
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(result.owners.size, 0);
  }
});

test("ordinary replies and research handoffs keep identical search sources at the final sequence", async () => {
  const events = [
    { ...start("ws"), tool_name: "web_search" },
    { ...end("ws"), result: "Title: Docs\nURL: https://docs.unsloth.ai/\nSnippet: guide" },
    { ...start(), tool_name: "deep_research" },
    { ...end(), tool_name: "deep_research", result: "Deep Research has started" },
  ];
  const settings = { inferenceRequest: { model: "local" } };
  const ordinary = await recoverRun([], events.slice(0, 2), { researchSettings: settings });
  assert.deepEqual(ordinary.content.map((part) => part.type), ["tool-call", "source"]);
  for (const saved of ordinary.snapshots) {
    if (saved.metadata.generationSeq === 2) assert.deepEqual(saved.content, ordinary.content);
  }
  for (const cursor of [0, events.length]) {
    const recovered = await recoverRun(cursor ? ordinary.content : [], events, {
      cursor,
      researchSettings: settings,
      context: {
        getResearchThreadState: async () => ({ activeRun: null, hasRun: false }),
        createResearchRun: async () => ({ id: "research", lastEventSeq: 1 }),
      },
    });
    assert.equal(recovered.shownMetadata?.researchRunId, "research");
    assert.deepEqual(recovered.content.map((part) => part.type), ["tool-call", "source"]);
  }
});

test("approval cards after the research marker still reach the user without the acknowledgment", async () => {
  const result = await recoverRun([], [
    { ...start(), tool_name: "deep_research" },
    { ...end(), tool_name: "deep_research", result: "Deep Research has started" },
    { choices: [{ delta: { content: "Research started" } }] },
    { ...start("next"), awaiting_confirmation: true, approval_id: "approve-next" },
  ], { status: "running", researchSettings: { inferenceRequest: { model: "local" } } });
  assert.deepEqual(result.approvals, ["approve-next"]);
  assert.deepEqual(result.content.map((part) => part.type), ["tool-call"]);
  assert.equal(result.content[0].toolName, "edit_file");
});

test("a recovered tool completion refreshes changed files once in the saved session", async () => {
  const reads: string[][] = [];
  const { content } = await recoverRun(
    [],
    [
      { _toolEvent: start() },
      { _toolEvent: { ...end(), result: "Edited ./site/scene.glsl (1 replacement)" } },
      { ...start("call_1"), tool_name: "terminal" },
      { ...end("call_1"), result: 'ok\n__FILES__:[{"name":"notes.md","size":5}]' },
      { ...start("call_2"), tool_name: "other" },
      { ...end("call_2"), result: 'ok\n__FILES__:[{"name":"ignored.md","size":7}]' },
    ],
    { context: { refreshSandboxFileTabs: (...args: string[]) => reads.push(args) } },
  );
  assert.ok(content.some((part) => part.toolName === "edit_file" && part.result));
  assert.deepEqual(reads, [
    ["saved-session", "site/scene.glsl"],
    ["saved-session", "notes.md"],
  ]);
});
