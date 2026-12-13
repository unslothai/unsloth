// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { once } from "node:events";
import { register } from "node:module";
import test from "node:test";
import { isMainThread, parentPort, Worker, workerData } from "node:worker_threads";
import { installLocalStorageFake } from "./helpers/kit.ts";

if (isMainThread) {
  for (const [name, scenario, expected] of [
    ["adopting a resident model in a fresh chat keeps the saved global effort", "global", "low"],
    ["adopting Qwen4 uses High when a paired chat has no saved effort", "default", "high"],
    ["adopting Qwen4 keeps the saved thread effort", "thread", "low"],
    ["adopting Qwen4 keeps an effort edit made while pairing", "pending", "low"],
  ] as const) {
    test(name, async () => {
      const worker = new Worker(new URL(import.meta.url), { workerData: scenario });
      assert.equal((await once(worker, "message"))[0], expected);
    });
  }
} else {
  installLocalStorageFake().store.set("unsloth_chat_settings_imported_to_studio_db", "true");
  register("./store-settings-resolver.mjs", import.meta.url);
  const { settingsHttp } = await import("./helpers/store-stubs/settings-http.ts");
  const { beginThreadScopedPairing, useChatRuntimeStore } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  const { tryAdoptServerActiveModel } = await import("../src/features/chat/lib/apply-inference-status-to-store.ts");
  const store = useChatRuntimeStore.getState();
  if (workerData !== "global") store.setActiveThreadId("fresh");
  if (workerData === "global") settingsHttp.settings = { reasoningEffort: "low" };
  else if (workerData === "pending") {
    beginThreadScopedPairing("fresh");
    store.setReasoningEffort("low");
  } else store.applyThreadScopedSettings("fresh", workerData === "thread" ? { reasoningEffort: "low" } : {});
  await store.hydratePersistedSettings();
  assert.equal(await tryAdoptServerActiveModel({ status: {
    active_model: "unsloth/Qwen4-9B-GGUF", is_gguf: true, is_vision: false,
    loading: [], loaded: [], supports_reasoning: true,
    reasoning_style: "enable_thinking_effort", reasoning_effort_levels: ["low", "high", "xhigh"],
    reasoning_effort_default: "high", context_length: 8192,
  } }), true);
  parentPort?.postMessage(useChatRuntimeStore.getState().reasoningEffort);
}
