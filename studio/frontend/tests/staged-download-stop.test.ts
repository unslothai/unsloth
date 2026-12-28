// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { useStagedDownload } from "../src/features/hub/download-manager/use-staged-download.ts";
import * as staged from "../src/features/hub/download-manager/staged-run.ts";
import { open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Job = { key: string; state: string; startedAt: number; etaSeconds?: number };

/** A page with two files to get, whose start requests wait for `answer`. */
async function page() {
  const jobs: Record<string, Job> = {};
  const cancelled: string[] = [];
  const told: string[] = [];
  const waiting: (() => void)[] = [];
  const store = Object.assign((read: (state: unknown) => unknown) => read({ jobs }), {
    getState: () => ({ jobs }),
  });
  const pending = Object.assign(() => "", { getState: () => ({ starts: {} }) });
  const { useStagedDownload: use } = loadWithStubs<{ useStagedDownload: typeof useStagedDownload }>(
    new URL("../src/features/hub/download-manager/use-staged-download.ts", import.meta.url),
    {
      react,
      "zustand/react/shallow": { useShallow: (read: unknown) => read },
      "@/lib/toast": { toast: {} },
      "./constants": { DOWNLOAD_KIND: { MODEL: "model" } },
      "./api": { getDownloadTransportCapabilities: async () => ({ speed_limited: false }) },
      "./download-location": { downloadDirForRequest: () => null },
      "./download-manager-controller": {
        jobKeyOf: (_kind: string, repo: string) => repo,
        selectActiveJob: (_state: unknown, _kind: string, repo: string) => jobs[repo] ?? null,
        subscribeJobListeners: () => () => {},
        useDownloadManagerStore: store,
        downloadManager: {
          requestStart: ({ repoId }: { repoId: string }) =>
            new Promise((resolve) =>
              waiting.push(() => {
                jobs[repoId] = { key: repoId, state: "running", startedAt: 1 };
                resolve("started");
              }),
            ),
          cancel: async (key: string) => {
            cancelled.push(key);
            jobs[key].state = "cancelling";
          },
        },
      },
      "./download-manager-types": { scopedDownloadInventoryKind: () => "", scopedVariant: () => null },
      "./staged-download-queue": {
        publishStagedQueue: () => {},
        useStagedDownloadQueues: { subscribe: () => () => {} },
      },
      "./staged-download-progress": { stagedEntryTransferredBytes: () => 0 },
      "./staged-run": staged,
      "./pending-starts": { usePendingStarts: pending },
      "./transport-conflict": { scopedFileSetDiffers: () => false },
    },
  );
  let shown = {} as ReturnType<typeof useStagedDownload>;
  const view = open(() => {
    shown = use({
      scopeId: "audio",
      onReady: () => told.push("ready"),
      onCancelled: () => told.push("cancelled"),
    });
    return null;
  });
  await view.settle();
  const answer = async () => {
    for (const go of waiting.splice(0)) go();
    await view.settle();
  };
  return { jobs, cancelled, told, answer, settle: () => view.settle(), now: () => shown };
}

const FILES = ["a/one", "b/two"].map((repoId) => ({ repoId, files: ["model.gguf"], bytes: 5 }));

test("Stop ends every download of the model, once", async () => {
  const { cancelled, told, answer, settle, now } = await page();
  now().stage(FILES);
  await settle();
  await answer();
  now().cancel();
  await settle();
  assert.deepEqual([...cancelled].sort(), ["a/one", "b/two"]);
  assert.deepEqual(told, ["cancelled"]);
  assert.equal(now().staging, false);
});

test("Stop pressed before the download has begun still stops it", async () => {
  const { cancelled, told, answer, settle, now } = await page();
  now().stage(FILES);
  await settle();
  now().cancel();
  await settle();
  assert.deepEqual(told, ["cancelled"]);
  assert.equal(now().staging, false);
  await answer();
  assert.ok(cancelled.includes("a/one"));
  assert.deepEqual(told, ["cancelled"]);
});
