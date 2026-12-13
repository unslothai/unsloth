// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

const {
  consumeServerTimingChunk,
  createStreamTimingState,
  resolveStreamServerTimings,
} = await import("../src/features/chat/utils/server-timings.ts");
const { withPriorServerTimings } = await import(
  "../src/features/chat/utils/continued-timing.ts"
);

const finishTimings = {
  prompt_n: 5,
  cache_n: 26,
  prompt_ms: 17.3,
  prompt_per_token_ms: 3.46,
  prompt_per_second: 289.0,
  predicted_n: 2,
  predicted_ms: 25.7,
  predicted_per_token_ms: 12.85,
  predicted_per_second: 77.8,
};

const usagePayload = {
  prompt_tokens: 31,
  completion_tokens: 2,
  total_tokens: 33,
};

type Usage = typeof usagePayload;
type Timings = Partial<typeof finishTimings> & Record<string, unknown>;

const toolCallTimings = {
  prompt_n: 10,
  cache_n: 0,
  prompt_ms: 30.0,
  prompt_per_token_ms: 3.0,
  prompt_per_second: 333.3,
  predicted_n: 4,
  predicted_ms: 50.0,
  predicted_per_token_ms: 12.5,
  predicted_per_second: 80.0,
};

test("preserves finish-chunk timings when a later usage chunk omits timings", () => {
  const state = createStreamTimingState<Usage, Timings>();
  consumeServerTimingChunk(state, {
    choices: [{ delta: { content: "Hi" }, finish_reason: null }],
  });
  consumeServerTimingChunk(state, {
    choices: [{ delta: {}, finish_reason: "stop" }],
    timings: finishTimings,
  });
  consumeServerTimingChunk(state, {
    choices: [],
    usage: usagePayload,
  });

  assert.deepEqual(state.liveServerTimings, finishTimings);
  assert.deepEqual(state.serverMetadata, {
    usage: usagePayload,
    timings: finishTimings,
  });
  assert.deepEqual(resolveStreamServerTimings(state), finishTimings);
});

test("preserves finish-chunk timings when no usage chunk arrives", () => {
  const state = createStreamTimingState<Usage, Timings>();
  consumeServerTimingChunk(state, {
    choices: [{ delta: { content: "Hi" }, finish_reason: null }],
  });
  consumeServerTimingChunk(state, {
    choices: [{ delta: {}, finish_reason: "stop" }],
    timings: finishTimings,
  });

  assert.equal(state.serverMetadata, null);
  assert.deepEqual(state.liveServerTimings, finishTimings);
  assert.deepEqual(resolveStreamServerTimings(state), finishTimings);
});

test("prefers timings provided directly on the usage chunk", () => {
  const usageTimings = { ...finishTimings, predicted_per_second: 99.9 };
  const state = createStreamTimingState<Usage, Timings>();
  consumeServerTimingChunk(state, {
    choices: [{ delta: {}, finish_reason: "stop" }],
    timings: finishTimings,
  });
  consumeServerTimingChunk(state, {
    choices: [],
    usage: usagePayload,
    timings: usageTimings,
  });

  assert.deepEqual(state.serverMetadata?.timings, usageTimings);
  assert.deepEqual(resolveStreamServerTimings(state), usageTimings);
});

test("does not leak interim tool-call timings into a timing-less final text response", () => {
  const state = createStreamTimingState<Usage, Timings>();
  consumeServerTimingChunk(state, {
    choices: [
      {
        delta: { tool_calls: [{ index: 0, id: "call_1" }] },
        finish_reason: "tool_calls",
      },
    ],
    timings: toolCallTimings,
  });
  consumeServerTimingChunk(state, {
    choices: [{ delta: { content: "Done." }, finish_reason: "stop" }],
  });
  consumeServerTimingChunk(state, {
    choices: [],
    usage: usagePayload,
  });

  assert.equal(state.serverMetadata?.timings, undefined);
  assert.equal(resolveStreamServerTimings(state), undefined);
});

test("returns undefined when no chunk contains timings", () => {
  const state = createStreamTimingState<Usage, Timings>();
  consumeServerTimingChunk(state, {
    choices: [{ delta: { content: "Hi" }, finish_reason: null }],
  });
  consumeServerTimingChunk(state, {
    choices: [{ delta: {}, finish_reason: "stop" }],
  });
  consumeServerTimingChunk(state, {
    choices: [],
    usage: usagePayload,
  });

  assert.equal(state.liveServerTimings, undefined);
  assert.equal(state.serverMetadata?.timings, undefined);
  assert.equal(resolveStreamServerTimings(state), undefined);
});

test("preserves continued-reply timing merge with withPriorServerTimings", () => {
  const state = createStreamTimingState<Usage, Timings>();
  consumeServerTimingChunk(state, {
    choices: [{ delta: {}, finish_reason: "stop" }],
    timings: finishTimings,
  });
  consumeServerTimingChunk(state, {
    choices: [],
    usage: usagePayload,
  });

  const prior = {
    prompt_n: 40,
    prompt_ms: 100,
    prompt_per_second: 400,
    cache_n: 0,
    predicted_n: 128,
    predicted_ms: 3800,
    predicted_per_second: 127 / 3.8,
  };
  const merged = withPriorServerTimings(
    resolveStreamServerTimings(state),
    prior,
  );
  assert.ok(merged);
  assert.equal(merged.prompt_n, 45);
  assert.equal(merged.predicted_n, 130);
  assert.equal(merged.cache_n, 26);
});

test("keeps diffusion timings out of liveServerTimings and preserves diffusion handling", () => {
  const diffusionTimings = {
    diffusion: true,
    diffusion_steps: 8,
    diffusion_wall_ms: 1200,
  };
  const state = createStreamTimingState<Usage, Timings>();
  consumeServerTimingChunk(state, {
    choices: [{ delta: {}, finish_reason: "stop" }],
    timings: diffusionTimings,
  });
  consumeServerTimingChunk(state, {
    choices: [],
    usage: usagePayload,
  });

  assert.equal(state.liveServerTimings, undefined);
  assert.deepEqual(resolveStreamServerTimings(state), diffusionTimings);
  assert.deepEqual(
    withPriorServerTimings(resolveStreamServerTimings(state), {
      predicted_n: 5,
    }),
    diffusionTimings,
  );
});

test("drops a tool pass's timings when it ends with stop in a separate chunk", () => {
  const state = createStreamTimingState<Usage, Timings>();
  consumeServerTimingChunk(state, {
    choices: [{ delta: { tool_calls: [{ index: 0, id: "call_1" }] } }],
  });
  consumeServerTimingChunk(state, {
    choices: [{ delta: {}, finish_reason: "stop" }],
    timings: toolCallTimings,
  });
  consumeServerTimingChunk(state, {
    choices: [{ delta: { content: "Done." }, finish_reason: "stop" }],
  });
  consumeServerTimingChunk(state, { choices: [], usage: usagePayload });

  assert.equal(resolveStreamServerTimings(state), undefined);
});

test("keeps the answer pass timings after a tool pass that ended with stop", () => {
  const state = createStreamTimingState<Usage, Timings>();
  consumeServerTimingChunk(state, {
    choices: [{ delta: { tool_calls: [{ index: 0, id: "call_1" }] } }],
  });
  consumeServerTimingChunk(state, {
    choices: [{ delta: {}, finish_reason: "stop" }],
    timings: toolCallTimings,
  });
  consumeServerTimingChunk(state, {
    choices: [{ delta: { content: "Done." } }],
  });
  consumeServerTimingChunk(state, {
    choices: [{ delta: {}, finish_reason: "stop" }],
    timings: finishTimings,
  });

  assert.deepEqual(resolveStreamServerTimings(state), finishTimings);
});

test("drops an earlier prose pass's timings when the next pass sends none", () => {
  const state = createStreamTimingState<Usage, Timings>();
  consumeServerTimingChunk(state, {
    choices: [{ delta: { content: "I'll search." } }],
  });
  consumeServerTimingChunk(state, {
    choices: [{ delta: {}, finish_reason: "stop" }],
    timings: toolCallTimings,
  });
  consumeServerTimingChunk(state, {
    choices: [{ delta: { content: "Here is the answer." } }],
  });
  consumeServerTimingChunk(state, { choices: [], usage: usagePayload });

  assert.equal(resolveStreamServerTimings(state), undefined);
});
