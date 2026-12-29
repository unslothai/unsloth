// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Client = typeof import("../src/features/chat/voice/voice-models-client.ts");

function loadClient(respond: () => Response) {
  let calls = 0;
  const bodies: Record<string, unknown>[] = [];
  const client = loadWithStubs<Client>(
    new URL("../src/features/chat/voice/voice-models-client.ts", import.meta.url),
    {
      "@/features/auth": {
        authFetch: async (_url: string, init: { body: string }) => {
          calls++;
          bodies.push(JSON.parse(init.body));
          return respond();
        },
      },
      "@/features/chat/stores/chat-runtime-store": {
        useChatRuntimeStore: { getState: () => ({ activeThreadId: null, incognito: false }) },
      },
      "@/features/chat/utils/chat-history-storage": { isThreadIncognito: () => false },
      "@/features/settings/stores/voice-settings-store": {
        useVoiceSettingsStore: {
          getState: () => ({ voiceLogEnabled: false, voiceLogOptOutThreadIds: [] }),
        },
      },
      "./voice-decisions": {
        publishFillerDecision: () => {},
        publishInterjectDecision: () => {},
        publishTurnDecision: () => {},
      },
      "./voice-decide-model": { voiceSessionHeaders: () => ({}) },
      "./voice-trace": { voiceTrace: () => {} },
    },
  );
  return { client, calls: () => calls, bodies };
}

test("a judge still loading is asked again after its Retry-After, not a minute later", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now: 1_000_000 });
  let loading = true;
  const { client, calls } = loadClient(() =>
    loading
      ? new Response("loading", { status: 503, headers: { "Retry-After": "5" } })
      : Response.json({ p_complete: 0.9, finished: true, id: null }),
  );
  assert.equal(await client.judgeTurnComplete("hello there"), null);
  loading = false;
  t.mock.timers.tick(4_000);
  assert.equal(await client.judgeTurnComplete("hello there"), null);
  assert.equal(calls(), 1);
  t.mock.timers.tick(1_500);
  assert.deepEqual(await client.judgeTurnComplete("hello there"), { p: 0.9, finished: true, id: null });
  assert.equal(calls(), 2);
});

test("a judge that is not installed rests a minute", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now: 1_000_000 });
  const { client, calls } = loadClient(() => new Response("missing", { status: 503 }));
  await client.judgeTurnComplete("hello there");
  t.mock.timers.tick(59_000);
  await client.judgeTurnComplete("hello there");
  assert.equal(calls(), 1);
  t.mock.timers.tick(2_000);
  await client.judgeTurnComplete("hello there");
  assert.equal(calls(), 2);
});

test("the judge is told the bar the turn is held to, so its log records the same verdict", async () => {
  const { client, bodies } = loadClient(() => Response.json({ p_complete: 0.6, finished: true, id: null }));
  await client.judgeTurnComplete("hello there", 0.5);
  await client.judgeTurnComplete("hello there");
  assert.equal(bodies[0]?.threshold, 0.5);
  assert.ok(!("threshold" in (bodies[1] ?? {})));
  const loop = readSrc("features/chat/adapters/studio-voice-loop-adapter.ts");
  assert.ok(loop.includes("judgeTurnComplete(text, sounded?.judgeBar)"));
});
