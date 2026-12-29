// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

type Client = typeof import("../src/features/chat/voice/voice-models-client.ts");

test("a turn-model warm-up whose request stalls still settles at its deadline", async () => {
  const client = loadWithStubs<Client>(
    new URL("../src/features/chat/voice/voice-models-client.ts", import.meta.url),
    {
      "@/features/auth": {
        // Never answers; only the abort signal ends it.
        authFetch: (_url: string, init: RequestInit) =>
          new Promise((_resolve, reject) => {
            init.signal?.addEventListener("abort", () => reject(new Error("aborted")));
          }),
      },
      "@/features/chat/stores/chat-runtime-store": { useChatRuntimeStore: { getState: () => ({}) } },
      "@/features/chat/utils/chat-history-storage": { isThreadIncognito: () => false },
      "@/features/settings/stores/voice-settings-store": { useVoiceSettingsStore: { getState: () => ({}) } },
      "./voice-decisions": {},
      "./voice-decide-model": { voiceSessionHeaders: () => ({}) },
      "./voice-trace": { voiceTrace: () => {} },
    },
  );
  const settled = await Promise.race([
    client.warmTurnModel(() => true, 50).then(() => "settled"),
    new Promise((r) => setTimeout(() => r("stuck"), 2000)),
  ]);
  assert.equal(settled, "settled");
});
