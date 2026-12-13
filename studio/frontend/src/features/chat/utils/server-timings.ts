// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface StreamTimingChunk<TUsage, TTimings> {
  usage?: TUsage;
  timings?: TTimings;
  choices?: Array<{
    finish_reason?: string | null;
    delta?: { tool_calls?: unknown; [key: string]: unknown };
  }>;
}

export interface StreamTimingState<TUsage, TTimings> {
  serverMetadata: { usage?: TUsage; timings?: TTimings } | null;
  liveServerTimings: TTimings | undefined;
  finishTimings: TTimings | undefined;
}

export function createStreamTimingState<TUsage, TTimings>(): StreamTimingState<
  TUsage,
  TTimings
> {
  return {
    serverMetadata: null,
    liveServerTimings: undefined,
    finishTimings: undefined,
  };
}

function isToolCallChunk(chunk: StreamTimingChunk<unknown, unknown>): boolean {
  const choice = chunk.choices?.[0];
  if (
    choice?.finish_reason === "tool_calls" ||
    choice?.finish_reason === "function_call"
  ) {
    return true;
  }
  const calls = choice?.delta?.tool_calls;
  return Array.isArray(calls) && calls.length > 0;
}

// Strata sends timings on the finish chunk and usage on the next one; without include_usage no usage chunk comes at all.
export function consumeServerTimingChunk<TUsage, TTimings>(
  state: StreamTimingState<TUsage, TTimings>,
  chunk: StreamTimingChunk<TUsage, TTimings>,
): void {
  const timings = chunk.timings;
  if (timings && (timings as { diffusion?: unknown }).diffusion !== true) {
    state.liveServerTimings = timings;
  }
  // A tool-call pass's timings are not the reply's.
  if (isToolCallChunk(chunk)) {
    state.finishTimings = undefined;
  } else if (timings) {
    state.finishTimings = timings;
  }
  if (chunk.usage) {
    state.serverMetadata = {
      usage: chunk.usage,
      timings: timings ?? state.finishTimings,
    };
  }
}

export function resolveStreamServerTimings<TUsage, TTimings>(
  state: StreamTimingState<TUsage, TTimings>,
): TTimings | undefined {
  return state.serverMetadata?.timings ?? state.finishTimings;
}
