// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface StreamServerMetadata<TUsage, TTimings> {
  usage?: TUsage;
  timings?: TTimings;
}

export interface StreamTimingState<TUsage, TTimings> {
  serverMetadata: StreamServerMetadata<TUsage, TTimings> | null;
  liveServerTimings: TTimings | undefined;
  latchedFinishTimings: TTimings | undefined;
}

export interface StreamTimingChunk<TUsage, TTimings> {
  usage?: TUsage;
  timings?: TTimings;
  choices?: Array<{
    finish_reason?: string | null;
    delta?: {
      tool_calls?: unknown;
    };
  }>;
}

export function createStreamTimingState<TUsage, TTimings>(): StreamTimingState<TUsage, TTimings> {
  return {
    serverMetadata: null,
    liveServerTimings: undefined,
    latchedFinishTimings: undefined,
  };
}

function isDiffusionTimings(timings: unknown): boolean {
  return (
    typeof timings === "object" &&
    timings !== null &&
    (timings as { diffusion?: unknown }).diffusion === true
  );
}

function isToolCallChunk<TUsage, TTimings>(chunk: StreamTimingChunk<TUsage, TTimings>): boolean {
  const firstChoice = chunk.choices?.[0];
  const finishReason = firstChoice?.finish_reason;
  if (finishReason === "tool_calls" || finishReason === "function_call") {
    return true;
  }
  const toolCalls = firstChoice?.delta?.tool_calls;
  return Array.isArray(toolCalls) && toolCalls.length > 0;
}

/**
 * Tracks SSE chunk timings and usage so native finish-chunk timings survive
 * when a trailing usage chunk omits `timings` or when no usage chunk arrives,
 * without leaking interim tool-call timings into the final text response.
 */
export function consumeServerTimingChunk<TUsage, TTimings>(
  state: StreamTimingState<TUsage, TTimings>,
  chunk: StreamTimingChunk<TUsage, TTimings>,
): void {
  const chunkTimings = chunk.timings;
  const toolCallChunk = isToolCallChunk(chunk);

  if (chunkTimings && !isDiffusionTimings(chunkTimings)) {
    state.liveServerTimings = chunkTimings;
  }

  if (toolCallChunk) {
    state.latchedFinishTimings = undefined;
  } else if (chunkTimings) {
    state.latchedFinishTimings = chunkTimings;
  }

  if (chunk.usage) {
    state.serverMetadata = {
      usage: chunk.usage,
      timings: chunkTimings ?? state.latchedFinishTimings,
    };
  }
}

export function resolveStreamServerTimings<TUsage, TTimings>(
  state: StreamTimingState<TUsage, TTimings>,
): TTimings | undefined {
  return state.serverMetadata?.timings ?? state.latchedFinishTimings;
}
