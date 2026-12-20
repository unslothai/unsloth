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
  inToolPass: boolean;
  passEnded: boolean;
}

export function createStreamTimingState<TUsage, TTimings>(): StreamTimingState<
  TUsage,
  TTimings
> {
  return {
    serverMetadata: null,
    liveServerTimings: undefined,
    finishTimings: undefined,
    inToolPass: false,
    passEnded: false,
  };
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
  const choice = chunk.choices?.[0];
  const delta = choice?.delta;
  // Only the last provider pass's timings may stand for the reply.
  if (
    state.passEnded &&
    delta &&
    Object.values(delta).some((v) => v != null && v !== "")
  ) {
    state.finishTimings = undefined;
    state.inToolPass = false;
    state.passEnded = false;
  }
  const calls = delta?.tool_calls;
  if (Array.isArray(calls) && calls.length > 0) state.inToolPass = true;
  const finish = choice?.finish_reason;
  // llama.cpp and vLLM can end a tool pass with "stop": its timings are not the reply's.
  const toolPass =
    state.inToolPass || finish === "tool_calls" || finish === "function_call";
  if (toolPass) {
    state.finishTimings = undefined;
  } else if (timings) {
    state.finishTimings = timings;
  }
  if (typeof finish === "string") {
    state.inToolPass = false;
    state.passEnded = true;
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
