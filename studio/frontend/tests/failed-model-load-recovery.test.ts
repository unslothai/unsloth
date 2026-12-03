// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

const { store: localStorageFake } = installLocalStorageFake();
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);

const { useChatRuntimeStore } = await import(
  "../src/features/chat/stores/chat-runtime-store.ts"
);

test("failedModelLoad records a failed local load and clears when any model becomes active", () => {
  const store = useChatRuntimeStore.getState();
  assert.equal(store.failedModelLoad, null);

  const failed = {
    modelId: "unsloth/Qwen3-8B-GGUF",
    loadId: "/cache/models--unsloth--Qwen3-8B-GGUF/snapshots/rev",
    displayName: "Qwen3-8B-GGUF",
    ggufVariant: "Q4_K_M",
    isGguf: true,
    isLora: false,
    isDiffusion: false,
    source: "hub" as const,
    isDownloaded: true,
    nativePathToken: null,
    nativePathExpiresAtMs: null,
    error: "Couldn't allocate memory. Try lowering the context length.",
  };

  store.setFailedModelLoad(failed);
  assert.deepEqual(useChatRuntimeStore.getState().failedModelLoad, failed);

  // Loading a model clears the failed-load recovery state.
  useChatRuntimeStore
    .getState()
    .setCheckpoint("unsloth/Qwen3-8B-GGUF", "Q4_K_M");
  assert.equal(useChatRuntimeStore.getState().failedModelLoad, null);

  // Switching to an external model also clears a failed local load.
  useChatRuntimeStore.getState().setFailedModelLoad(failed);
  useChatRuntimeStore
    .getState()
    .setCheckpoint("external::openai::gpt-5.2", null);
  assert.equal(useChatRuntimeStore.getState().failedModelLoad, null);
});

test("OOM Adjust context action routes through each caller's own config surface", () => {
  const runtimeSource = readFileSync(
    new URL(
      "../src/features/chat/hooks/use-chat-model-runtime.ts",
      import.meta.url,
    ),
    "utf8",
  );
  assert.doesNotMatch(
    runtimeSource,
    /\brequestModelConfigHandoff\(/,
    "shared runtime must not hard-code the global Chat handoff store",
  );
  assert.match(runtimeSource, /onOpenModelConfigRef\.current\?\.\(/);

  const apiMonitorSource = readFileSync(
    new URL(
      "../src/features/api-monitor/api-monitor-page.tsx",
      import.meta.url,
    ),
    "utf8",
  );
  assert.match(
    apiMonitorSource,
    /useChatModelRuntime\(\{\s*onOpenModelConfig:\s*openFailedModelConfig,\s*\}\)/,
  );
  assert.match(
    apiMonitorSource,
    /openFailedModelConfig[\s\S]*?setConfigRequest\(request\)/,
  );

  const chatPageSource = readFileSync(
    new URL("../src/features/chat/chat-page.tsx", import.meta.url),
    "utf8",
  );
  assert.match(
    chatPageSource,
    /useChatModelRuntime\(\{\s*onOpenModelConfig:\s*openFailedModelConfig\s*\}\)/,
  );
});
