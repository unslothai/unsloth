// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

test("the api calls the desktop commands by name", async () => {
  const status = { release: false, available: true, restartRequired: true };
  const calls: unknown[] = [];
  const api = loadWithStubs<
    typeof import("../src/features/settings/api/nvidia-video-memory.ts")
  >(new URL("../src/features/settings/api/nvidia-video-memory.ts", import.meta.url), {
    "@tauri-apps/api/core": {
      invoke: async (...call: unknown[]) => (calls.push(call), status),
    },
  });
  assert.deepEqual(await api.loadNvidiaVideoMemory(), status);
  assert.deepEqual(await api.updateNvidiaVideoMemory(false), status);
  assert.deepEqual(calls, [
    ["get_nvidia_video_memory"],
    ["set_nvidia_video_memory", { release: false }],
  ]);
});
