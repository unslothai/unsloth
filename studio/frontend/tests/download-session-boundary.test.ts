// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified 2026-11-27: cover remote profile session storage boundaries.

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

register("./helpers/download-lifecycle-resolver.mjs", import.meta.url);

const PERSIST_KEY = "unsloth.studio.downloads";
const SESSION_CLEARED = "unsloth:auth-session-cleared";
const SESSION_MARK_KEY = "unsloth_auth_session_mark";
const SESSION_STORED = "unsloth:auth-session-stored";
const TOKEN_KEY = "unsloth_auth_token";

const { fireWindowEvent, store } = installLocalStorageFake();
Object.assign(globalThis.window, {
  setTimeout: globalThis.setTimeout.bind(globalThis),
  clearTimeout: globalThis.clearTimeout.bind(globalThis),
});

const controller = await import(
  "../src/features/hub/download-manager/download-manager-controller.ts"
);
const { getState, jobKeyOf, putJob, useDownloadManagerStore } = await import(
  "../src/features/hub/download-manager/download-manager-state.ts"
);
const { runtimeRegistry } = await import(
  "../src/features/hub/download-manager/runtime-registry.ts"
);
const { publishStagedQueue, useStagedDownloadQueues } = await import(
  "../src/features/hub/download-manager/staged-download-queue.ts"
);
const { resetApiBase } = await import(
  "../src/lib/api-base.ts"
);
const { setRemoteApiBase } = await import(
  "../src/lib/api-target.ts"
);
const {
  PROFILE_SESSION_STORAGE_PREFIX,
  writeProfileSession,
} = await import("../src/features/auth/profile-sessions.ts");

const boundaries: [
  string,
  string,
  Event | { key: string; newValue: string | null },
][] = [
  ["same-tab sign-out", SESSION_CLEARED, new Event(SESSION_CLEARED)],
  ["same-tab sign-in", SESSION_STORED, new Event(SESSION_STORED)],
  [
    "cross-tab session change",
    "storage",
    { key: SESSION_MARK_KEY, newValue: "next" },
  ],
  ["cross-tab sign-out", "storage", { key: TOKEN_KEY, newValue: null }],
];

for (const [name, eventType, event] of boundaries) {
  test(`${name} clears download state and pending persistence`, async () => {
    const key = jobKeyOf("model", "private-org/private-model", "Q4_K_M");
    putJob({
      key,
      kind: "model",
      repoId: "private-org/private-model",
      variant: "Q4_K_M",
      state: "running",
      downloadedBytes: 1_024,
      completedBytes: 0,
      completeOnDisk: false,
      expectedBytes: 4_096,
      fraction: 0.25,
      bytesPerSec: 0,
      etaSeconds: 0,
      error: null,
      startedAt: 1,
      transport: "http",
    });
    runtimeRegistry.pendingStartRepoKeys.add("model:private-org/private-model");
    // A media page stays mounted across a cross-tab sign-out, so its queue is not unpublished.
    publishStagedQueue("images", {
      scopeId: "diffusion",
      entries: [
        {
          repoId: "private-org/private-vae",
          files: ["vae.safetensors"],
          bytes: 1,
          checkpoint: false,
        },
      ],
    });
    store.set(PERSIST_KEY, "prior-session-downloads");
    const resets = useStagedDownloadQueues.getState().resets;

    try {
      fireWindowEvent(eventType, event);
      assert.deepEqual(getState().jobs, {});
      assert.equal(runtimeRegistry.pendingStartRepoKeys.size, 0);
      assert.equal(store.has(PERSIST_KEY), false);
      assert.deepEqual(useStagedDownloadQueues.getState().queues, {});
      // Mounted staging hooks watch this to drop the plans whose jobs just went away.
      assert.equal(useStagedDownloadQueues.getState().resets, resets + 1);
    } finally {
      controller.__resetDownloadManagerForTests();
      await useDownloadManagerStore.persist.clearStorage();
    }
  });
}

test("a remote session change clears downloads, but refresh and another profile do not", async () => {
  const profileKey = PROFILE_SESSION_STORAGE_PREFIX + JSON.stringify("hub-a");
  const otherKey = PROFILE_SESSION_STORAGE_PREFIX + JSON.stringify("hub-b");
  const job = {
    key: jobKeyOf("model", "private-org/private-model", "Q4_K_M"),
    kind: "model" as const,
    repoId: "private-org/private-model",
    variant: "Q4_K_M",
    state: "running" as const,
    downloadedBytes: 1_024,
    completedBytes: 0,
    completeOnDisk: false,
    expectedBytes: 4_096,
    fraction: 0.25,
    bytesPerSec: 0,
    etaSeconds: 0,
    error: null,
    startedAt: 1,
    transport: "http" as const,
  };
  setRemoteApiBase("hub-a", "https://a.example.com");
  try {
    writeProfileSession("hub-a", {
      accessToken: "a-access",
      refreshToken: "a-refresh",
      sessionMark: "a-mark",
    });
    writeProfileSession("hub-b", {
      accessToken: "b-access",
      refreshToken: "b-refresh",
      sessionMark: "b-mark",
    });
    putJob(job);
    const before = store.get(profileKey) ?? null;
    writeProfileSession("hub-a", {
      accessToken: "a-rotated-access",
      refreshToken: "a-rotated-refresh",
      sessionMark: "a-mark",
    });
    fireWindowEvent("storage", {
      key: profileKey,
      oldValue: before,
      newValue: store.get(profileKey),
    });
    assert.equal(getState().jobs[job.key]?.state, "running");

    fireWindowEvent("storage", {
      key: otherKey,
      oldValue: store.get(otherKey),
      newValue: null,
    });
    assert.equal(getState().jobs[job.key]?.state, "running");

    const rotated = store.get(profileKey) ?? null;
    writeProfileSession("hub-a", {
      accessToken: "a-next-access",
      refreshToken: "a-next-refresh",
      sessionMark: "a-next-mark",
    });
    fireWindowEvent("storage", {
      key: profileKey,
      oldValue: rotated,
      newValue: store.get(profileKey),
    });
    assert.deepEqual(getState().jobs, {});
  } finally {
    resetApiBase();
    controller.__resetDownloadManagerForTests();
    await useDownloadManagerStore.persist.clearStorage();
  }
});
