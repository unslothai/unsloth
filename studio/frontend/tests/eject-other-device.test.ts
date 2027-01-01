// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// One Studio, two devices: Eject and Stop on one leave the other's model and picture alone.

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import { handler } from "./helpers/page-code.ts";

register("./helpers/settings-api-resolver.mjs", import.meta.url);

const images = await import("../src/features/images/api.ts");
const video = await import("../src/features/video/api.ts");

type Sent = { url: string; body: unknown; run: string | null };

/** A Studio on which `loaded` is the load that is there now. */
function studio(loaded: string): { sent: Sent[]; unloads: () => number } {
  const sent: Sent[] = [];
  let unloads = 0;
  globalThis.fetch = (async (url: RequestInfo | URL, init?: RequestInit) => {
    const body = init?.body ? JSON.parse(String(init.body)) : null;
    sent.push({ url: String(url), body, run: new Headers(init?.headers).get("X-Unsloth-Run-Sequence") });
    const stale = body?.expected_load_id && body.expected_load_id !== loaded;
    if (!stale) unloads += 1;
    const answer = stale ? { unloaded: false, outcome: "superseded" } : { loaded: false, unloaded: true };
    return Response.json(answer);
  }) as typeof fetch;
  return { sent, unloads: () => unloads };
}

const PAGES = [
  ["features/images/images-page.tsx", images.unloadDiffusionModel, "unloadDiffusionModel", "images"],
  ["features/video/video-page.tsx", video.unloadVideoModel, "unloadVideoModel", "video"],
] as const;

for (const [path, unload, name, modality] of PAGES) {
  const eject = async (busy: string | null, shown: string) => {
    const seen = { errors: [] as string[], statuses: [] as unknown[], refreshed: 0, ok: false };
    const handleUnload = handler<(id?: string | null) => Promise<boolean>>(path, "handleUnload", {
      pendingUnload: { current: null },
      loadTrackingRestored: { current: false },
      pendingStart: { current: null },
      statusTicket: { current: 0 },
      [name]: unload,
      setStatusIfNewest: (_ticket: number, status: unknown) => seen.statuses.push(status),
      refreshStatus: async () => {
        seen.refreshed += 1;
      },
      toast: { error: (message: string) => seen.errors.push(message) },
    });
    const shownLoadId = handler<string | null | undefined>(path, "shownLoadId", {
      busy,
      status: { loaded: true, resident_load_id: shown },
    });
    await handler<() => Promise<void>>(path, "handleEject", {
      ejecting: { current: false },
      shownLoadId,
      handleUnload,
      ejectWithToast: async (_busy: unknown, run: () => Promise<boolean>) => {
        seen.ok = await run();
      },
    })();
    return seen;
  };

  test(`${modality}: Eject beside a model that another device replaced unloads nothing`, async () => {
    const server = studio("load-b");
    const seen = await eject(null, "load-a");
    assert.equal(server.unloads(), 0);
    assert.deepEqual(server.sent[0], {
      url: `/api/inference/${modality}/unload`,
      body: { expected_load_id: "load-a" },
      run: null,
    });
    assert.deepEqual(
      [seen.ok, seen.refreshed, seen.statuses.length, seen.errors.length],
      [false, 1, 0, 1],
      "the page reads the new state and says that nothing was unloaded",
    );
    assert.match(seen.errors[0], /Nothing was unloaded/);
  });

  test(`${modality}: Eject of the loaded model, and of one while this page loads another, still unloads`, async () => {
    const same = studio("load-a");
    assert.equal((await eject(null, "load-a")).ok, true);
    assert.equal(same.unloads(), 1);
    const loading = studio("load-b");
    assert.equal((await eject("loading", "load-a")).ok, true);
    assert.deepEqual([loading.unloads(), loading.sent[0].body], [1, null]);
  });
}

test("Stop names the run of this page; a run it only follows is stopped as before", async () => {
  for (const [run, expected] of [
    ["phone-run", "phone-run"],
    [null, null],
  ] as const) {
    const server = studio("load-a");
    await handler<() => Promise<void>>("features/images/images-page.tsx", "handleCancelGenerate", {
      isSecondClick: () => false,
      startedAt: { current: 0 },
      cancelRequested: { current: false },
      runToken: { current: 1 },
      cancelInFlight: { current: null },
      cancelAbort: { current: null },
      cancelAcked: { current: false },
      followingJob: { current: null },
      connectionRun: { current: null },
      ownRun: { current: run },
      cancelDiffusionGeneration: images.cancelDiffusionGeneration,
    })();
    assert.deepEqual(server.sent, [
      { url: "/api/inference/images/generate/cancel", body: null, run: expected },
    ]);
  }
});
