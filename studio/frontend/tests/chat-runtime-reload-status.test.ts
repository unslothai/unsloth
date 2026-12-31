// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { isInterruptedGeneration, readIncompleteInfo, restoredAssistantStatus } = await import(
  "../src/features/chat/utils/continuation.ts"
);
const {
  generationChunkCountsTowardTiming,
  generationChunkHasSubstantiveDelta,
  generationIsSettled,
  generationNeedsRecovery,
  loadGenerationOverlaySnapshot,
  recoveredReasoningSummaryMetadata,
  recoveredGenerationFinalMetadata,
  generationRecoveryMetadata,
  shouldPreserveGenerationMetadata,
  subscribeGenerationRecoveryTriggers,
  usageCachedTokens,
  usageRateDetails,
} = await import("../src/features/chat/utils/chat-generation-recovery.ts");

const MARKERS = { messageCount: 2, revision: 0, estimatedTokens: 5 };

test("first-token recovery ignores role and control chunks", () => {
  assert.equal(
    generationChunkHasSubstantiveDelta({
      choices: [{ delta: { role: "assistant" } }],
    }),
    false,
  );
  assert.equal(
    generationChunkHasSubstantiveDelta({
      choices: [],
      usage: { completion_tokens: 1 },
    }),
    false,
  );
  assert.equal(
    generationChunkHasSubstantiveDelta({
      choices: [{ delta: { content: "token" } }],
    }),
    true,
  );
  assert.deepEqual(
    [
      { choices: [{ delta: { role: "assistant" } }] },
      { context_truncated: { checkpoint: true } },
      { choices: [], quote_cut: true },
      { choices: [], repeating: true },
      { token_limit: true },
      { choices: [], usage: { completion_tokens: 1 } },
      { choices: [{ delta: { content: "token" } }] },
    ].map(generationChunkCountsTowardTiming),
    [true, false, false, false, false, false, true],
  );
  assert.equal(
    generationChunkHasSubstantiveDelta({
      choices: [{ delta: { reasoning_content: "thought" } }],
    }),
    true,
  );
  assert.equal(
    generationChunkHasSubstantiveDelta({
      choices: [{ delta: { reasoning_details: [{ text: "thought" }] } }],
    }),
    true,
  );
});

test("reload recovery preserves server reasoning durations", () => {
  const metadata = recoveredReasoningSummaryMetadata(
    {
      reasoningDuration: 1,
      reasoningDurations: [1],
    },
    3200,
  );
  assert.equal(metadata.reasoningDuration, 3);
  assert.deepEqual(metadata.reasoningDurations, [1, 3]);
  assert.equal(recoveredReasoningSummaryMetadata(metadata, -1), metadata);
});

test("stored assistant status remains truthful after reload", () => {
  const interrupted = { custom: { incomplete: { reason: "interrupted" } } };
  assert.deepEqual(restoredAssistantStatus(interrupted), {
    type: "incomplete",
    reason: "error",
  });
  assert.deepEqual(readIncompleteInfo(interrupted), { reason: "interrupted" });

  const length = { custom: { incomplete: { reason: "length" } } };
  assert.deepEqual(restoredAssistantStatus(length), {
    type: "incomplete",
    reason: "length",
  });
  assert.deepEqual(readIncompleteInfo(length), { reason: "length" });

  assert.deepEqual(
    restoredAssistantStatus({
      custom: { incomplete: { reason: "cancelled" } },
    }),
    { type: "incomplete", reason: "cancelled" },
  );

  assert.deepEqual(restoredAssistantStatus({ custom: {} }), {
    type: "complete",
    reason: "unknown",
  });
  assert.deepEqual(restoredAssistantStatus(undefined), {
    type: "complete",
    reason: "unknown",
  });
});

test("terminal status settles only after the replay cursor catches up", () => {
  assert.equal(generationIsSettled("completed", 3, 5), false);
  assert.equal(generationIsSettled("completed", 5, 5), true);
  assert.equal(generationIsSettled("running", 5, 5), false);
});

test("active runs are read before messages so a concurrent create is visible", async () => {
  const calls: string[] = [];
  const stored = [{ id: "user-1" }];
  const snapshot = await loadGenerationOverlaySnapshot(
    "thread-1",
    () => {
      calls.push("runs");
      stored.push({ id: "assistant-1" });
      return Promise.resolve([{ assistantMessageId: "assistant-1" }]);
    },
    () => {
      calls.push("messages");
      return Promise.resolve([...stored]);
    },
  );
  assert.deepEqual(calls, ["runs", "messages"]);
  assert.equal(
    snapshot.messages.some(
      (message) => message.id === snapshot.activeRuns[0]?.assistantMessageId,
    ),
    true,
  );
});

test("terminal recovery reads cache writes from either provider's usage shape", () => {
  const writesFor = (usage: Record<string, unknown>) =>
    (
      recoveredGenerationFinalMetadata({
        current: {},
        run: {
          id: "run-1",
          requestPayload: { model: "m" },
          createdAt: 100,
          startedAt: 120,
          completedAt: 1120,
        },
        usage: { prompt_tokens: 8, completion_tokens: 2, total_tokens: 10, ...usage },
        totalChunks: 1,
        markers: MARKERS,
      }).contextUsage as { cacheWriteTokens: number }
    ).cacheWriteTokens;
  assert.equal(writesFor({ prompt_tokens_details: { cache_write_tokens: 5 } }), 5);
  assert.equal(
    writesFor({ cache_creation_input_tokens: 7, prompt_tokens_details: { cache_write_tokens: 5 } }),
    7,
  );
});

test("a reply keeps what is billed at a higher rate, and only then", () => {
  assert.deepEqual(
    usageRateDetails({
      speed: "fast",
      cache_creation: { ephemeral_1h_input_tokens: 9 },
      largest_prompt_tokens: 7,
    }),
    { cacheWriteHourTokens: 9, largestPromptTokens: 7, speed: "fast" },
  );
  assert.deepEqual(
    usageRateDetails({
      speed: "standard",
      cache_creation: { ephemeral_1h_input_tokens: 0 },
    }),
    {},
  );
});

test("terminal recovery prices a tool loop's context, not its summed completions", () => {
  const metadata = recoveredGenerationFinalMetadata({
    current: { generationSettled: true },
    run: {
      id: "run-tools",
      requestPayload: { model: "local/model" },
      createdAt: 100,
      startedAt: 120,
      completedAt: 1120,
    },
    usage: {
      prompt_tokens: 140,
      completion_tokens: 40,
      total_tokens: 180,
      context_tokens: 150,
    },
    timings: {},
    firstChunkAt: 220,
    totalChunks: 4,
    markers: MARKERS,
  });
  const usage = metadata.contextUsage as {
    totalTokens: number;
    contextTokens: number;
  };
  assert.equal(usage.contextTokens, 150);
  assert.equal(usage.totalTokens, 180);
});

test("recovered usage keeps the reasoning mode from its persisted request", () => {
  const metadata = recoveredGenerationFinalMetadata({
    current: { generationSettled: true },
    run: {
      id: "run-reasoning",
      requestPayload: {
        model: "local/model",
        thinking: { type: "enabled" },
        reasoning_effort: "high",
        preserve_thinking: false,
      },
      createdAt: 100,
      startedAt: 120,
      completedAt: 1120,
    },
    usage: { prompt_tokens: 140, completion_tokens: 40, total_tokens: 180 },
    totalChunks: 4,
    markers: MARKERS,
  });
  assert.equal(
    (metadata.contextUsage as { reasoningKey: string }).reasoningKey,
    '[true,"high",false]',
  );
});

test("recovery certifies usage only for a branch no edit could have revised", () => {
  const usageFor = (revision: number) =>
    recoveredGenerationFinalMetadata({
      current: { generationSettled: true },
      run: {
        id: "run-revised",
        requestPayload: { model: "local/model" },
        createdAt: 100,
        startedAt: 120,
        completedAt: 1120,
      },
      usage: { prompt_tokens: 140, completion_tokens: 40, total_tokens: 180 },
      totalChunks: 4,
      markers: { ...MARKERS, revision },
    }).contextUsage as { revision?: number; estimatedTokens?: number };
  assert.equal(usageFor(0).revision, 0);
  assert.equal(usageFor(1).revision, undefined);
  assert.equal(usageFor(1).estimatedTokens, MARKERS.estimatedTokens);
});

test("terminal recovery restores final local usage and timing metadata", () => {
  const metadata = recoveredGenerationFinalMetadata({
    current: { generationSettled: true },
    run: {
      id: "run-1",
      requestPayload: { model: "local/model" },
      createdAt: 100,
      startedAt: 120,
      completedAt: 1120,
    },
    usage: {
      prompt_tokens: 8,
      completion_tokens: 12,
      total_tokens: 20,
      prompt_tokens_details: { cached_tokens: 3 },
    },
    timings: { predicted_per_second: 12, prompt_ms: 25 },
    firstChunkAt: 220,
    totalChunks: 4,
    markers: MARKERS,
  });
  assert.deepEqual(metadata.contextUsage, {
    promptTokens: 8,
    completionTokens: 12,
    totalTokens: 20,
    cachedTokens: 3,
    cacheWriteTokens: 0,
    modelId: "local/model",
    reasoningKey: "[null,null,null]",
    ...MARKERS,
  });
  assert.deepEqual(metadata.serverTimings, {
    predicted_per_second: 12,
    prompt_ms: 25,
  });
  assert.deepEqual(metadata.timing, {
    streamStartTime: 120,
    firstTokenTime: 100,
    totalStreamTime: 1000,
    tokenCount: 12,
    tokensPerSecond: 12,
    totalChunks: 4,
    toolCallCount: 0,
  });
  assert.deepEqual(metadata.responseDetails, {
    modelId: "local/model",
    modelLabel: "local/model",
    responseModelId: "local/model",
    providerName: "Local model",
    providerType: "local",
    startedAt: 120,
    finishedAt: 1120,
    durationMs: 1000,
    cancelId: "run-1",
    toolCalls: [],
  });
});

test("recovery distinguishes interrupted runs from generic failures without hiding explicit errors", () => {
  const recover = (finishReason: string | null) => {
    const current = generationRecoveryMetadata({
      current: {},
      runId: "run-1",
      status: "failed",
      cursor: 4,
      lastEventSeq: 4,
      lengthLimited: false,
    });
    const custom = recoveredGenerationFinalMetadata({
      current,
      run: {
        id: "run-1",
        requestPayload: { model: "local/model" },
        createdAt: 100,
        startedAt: 120,
        completedAt: 1120,
        finishReason,
      },
      totalChunks: 2,
      markers: MARKERS,
    });
    return { custom };
  };
  const restart = recover("interrupted");
  const status = restoredAssistantStatus(restart);
  assert.equal(isInterruptedGeneration(restart, status), true);
  assert.equal(isInterruptedGeneration(restart, { type: "running" }), false);
  // The tab that watched the cut keeps the error it threw.
  assert.equal(
    isInterruptedGeneration(restart, {
      type: "incomplete",
      reason: "error",
      error: "Unsloth restarted during generation",
    }),
    true,
  );

  // Both cases carry the same incomplete reason. Only the run distinguishes them.
  const failure = recover(null);
  assert.deepEqual(failure.custom.incomplete, restart.custom.incomplete);
  assert.equal(isInterruptedGeneration(failure, restoredAssistantStatus(failure)), false);
});

test("reload, wake, and stale-tab recovery stays monotonic and truthful", () => {
  const apply = (
    status: "running" | "completed" | "failed" | "cancelled",
    cursor: number,
    lengthLimited = false,
  ) =>
    generationRecoveryMetadata({
      current: { generationRunId: "run-1" },
      runId: "run-1",
      status,
      cursor,
      lastEventSeq: 4,
      lengthLimited,
    });
  assert.deepEqual(
    [
      ["running", 2],
      ["completed", 2],
      ["completed", 2, true],
      ["completed", 4, true],
      ["failed", 4],
      ["cancelled", 4],
    ].map(([status, cursor, limited]) => {
      const metadata = apply(
        status as "running" | "completed" | "failed" | "cancelled",
        cursor as number,
        Boolean(limited),
      );
      return [generationNeedsRecovery(metadata), metadata.incomplete];
    }),
    [
      [true, { reason: "cancelled" }],
      [true, undefined],
      [true, { reason: "length" }],
      [false, { reason: "length" }],
      [false, { reason: "interrupted" }],
      [false, { reason: "cancelled" }],
    ],
  );

  const recovered = (
    lengthLimited: boolean,
    quoteCut: boolean,
    repeating = false,
    tokenLimit = false,
  ) =>
    generationRecoveryMetadata({
      current: { generationRunId: "run-1" },
      runId: "run-1",
      status: "completed",
      cursor: 4,
      lastEventSeq: 4,
      lengthLimited,
      quoteCut,
      repeating,
      tokenLimit,
    }).incomplete;
  assert.deepEqual(recovered(false, true), { reason: "quote_cut" });
  assert.deepEqual(recovered(true, true), { reason: "length" });
  assert.deepEqual(recovered(true, false, true), { reason: "repeating" });
  assert.deepEqual(recovered(true, false, false, true), { reason: "token_limit" });
  assert.equal(recovered(false, false), undefined);

  const windowTarget = new EventTarget();
  const documentTarget = Object.assign(new EventTarget(), {
    visibilityState: "hidden",
  });
  let recoveries = 0;
  const unsubscribe = subscribeGenerationRecoveryTriggers(
    windowTarget,
    documentTarget,
    () => {
      recoveries += 1;
    },
  );
  windowTarget.dispatchEvent(new Event("online"));
  windowTarget.dispatchEvent(new Event("pageshow"));
  documentTarget.dispatchEvent(new Event("visibilitychange"));
  documentTarget.visibilityState = "visible";
  documentTarget.dispatchEvent(new Event("visibilitychange"));
  unsubscribe();
  windowTarget.dispatchEvent(new Event("online"));
  assert.equal(recoveries, 3);

  const existing = {
    generationRunId: "run-1",
    generationSeq: 4,
    generationStatus: "completed",
    generationSettled: true,
    serverManaged: true,
  };
  const incoming = { ...existing };
  assert.deepEqual(
    [
      incoming,
      { ...incoming, generationSeq: 3 },
      { ...incoming, generationRunId: "run-2" },
      { ...incoming, generationStatus: "running" },
      { ...incoming, generationSettled: false },
    ].map((candidate) => shouldPreserveGenerationMetadata(existing, candidate)),
    [false, true, true, true, true],
  );
});

test("recovery persists recovered usage alongside the cursor it advanced", () => {
  const usage = { prompt_tokens: 8, completion_tokens: 12, total_tokens: 20 };
  const timings = { predicted_per_second: 12 };
  const midStream = generationRecoveryMetadata({
    current: { generationRunId: "run-1" },
    runId: "run-1",
    status: "running",
    cursor: 3,
    lastEventSeq: 5,
    lengthLimited: false,
    usage,
    timings,
  });
  assert.equal(midStream.generationSettled, false);
  assert.deepEqual(midStream.generationRecoveryUsage, usage);
  assert.deepEqual(midStream.generationRecoveryTimings, timings);

  const withoutUsage = generationRecoveryMetadata({
    current: { generationRunId: "run-1" },
    runId: "run-1",
    status: "running",
    cursor: 1,
    lastEventSeq: 5,
    lengthLimited: false,
  });
  assert.equal("generationRecoveryUsage" in withoutUsage, false);

  const settled = recoveredGenerationFinalMetadata({
    current: { generationSettled: true },
    run: {
      id: "run-1",
      requestPayload: { model: "local/model" },
      createdAt: 100,
      startedAt: 120,
      completedAt: 1120,
    },
    usage: midStream.generationRecoveryUsage as typeof usage,
    timings: midStream.generationRecoveryTimings as typeof timings,
    firstChunkAt: 220,
    totalChunks: 4,
    markers: MARKERS,
  });
  assert.deepEqual(settled.contextUsage, {
    promptTokens: 8,
    completionTokens: 12,
    totalTokens: 20,
    cachedTokens: 0,
    cacheWriteTokens: 0,
    modelId: "local/model",
    reasoningKey: "[null,null,null]",
    ...MARKERS,
  });
  assert.deepEqual(settled.serverTimings, timings);
});

test("recovery persists the replay prefix statistics it has applied", () => {
  const metadata = generationRecoveryMetadata({
    current: {
      generationRunId: "run-1",
      generationChunkCount: 4,
    },
    runId: "run-1",
    status: "running",
    cursor: 7,
    lastEventSeq: 9,
    lengthLimited: false,
    firstChunkAt: 220,
    totalChunks: 6,
  });
  assert.equal(metadata.generationFirstChunkAt, 220);
  assert.equal(metadata.generationChunkCount, 6);
});

test("a recovered connection reply names its connection, a local one stays local", () => {
  const detailsFor = (requestPayload: Record<string, unknown>) =>
    recoveredGenerationFinalMetadata({
      current: {},
      run: { id: "run-1", requestPayload, createdAt: 100, startedAt: 120, completedAt: 1120 },
      totalChunks: 1,
      markers: MARKERS,
    }).responseDetails as Record<string, unknown>;
  // The run a phone left behind: the connection's composite id plus its stored routing.
  const external = detailsFor({
    model: "external::conn-1::gpt-test",
    provider_id: "conn-1",
    provider_type: "openai",
    external_model: "gpt-test",
  });
  assert.equal(external.providerId, "conn-1");
  assert.equal(external.providerType, "openai");
  assert.equal(external.responseModelId, "gpt-test");
  assert.notEqual(external.providerName, "Local model");
  const local = detailsFor({ model: "unsloth/Qwen3-0.6B-GGUF" });
  assert.equal(local.providerName, "Local model");
  assert.equal(local.providerType, "local");
});

test("earlier GGUF prompts are kept separately from active context", () => {
  assert.deepEqual(
    usageRateDetails({ prior_tool_prompts: { input: 100, cached: 50 } }),
    { priorToolInput: 100, priorToolCache: 50 },
  );
  assert.deepEqual(usageRateDetails({ context_tokens: 150 }), {});
});

test("a saved reply keeps its charge and its calls", () => {
  const calls = [[10, 0, 0, 0, 5, 7]];
  assert.deepEqual(usageRateDetails({ cost_nano_usd: 7, calls }), {
    costNanoUsd: 7,
    calls,
  });
  assert.deepEqual(usageRateDetails({ cost_nano_usd: "7", calls: 1 }), {});
});

test("a cloud reply counts the cache of every tool step, not only the last", () => {
  const usage = { prompt_tokens_details: { cached_tokens: 74 } };
  assert.equal(usageCachedTokens(usage, 30, true), 74);
  assert.equal(usageCachedTokens({ cache_read_input_tokens: 74 }, 30, true), 74);
  assert.equal(usageCachedTokens({}, 30, true), 30);
  assert.equal(usageCachedTokens(usage, 30, false), 30);
  assert.equal(usageCachedTokens(usage, undefined, false), 74);
  assert.equal(usageCachedTokens(undefined, undefined, true), 0);
});
