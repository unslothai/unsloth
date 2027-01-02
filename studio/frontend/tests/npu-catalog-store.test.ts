// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as zustand from "zustand";
import * as displayName from "../src/features/npu/display-name.ts";
import type * as NpuCatalogStore from "../src/features/npu/npu-catalog-store.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Progress = (event: { event: string; percent?: number }) => void;
type Pull = {
  id: string;
  follow: boolean;
  onProgress: Progress;
  finish: (error?: Error) => void;
};

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((r) => {
    resolve = r;
  });
  return { promise, resolve };
}

function harness() {
  const pulls: Pull[] = [];
  const listings: ReturnType<typeof deferred<{ id: string }[]>>[] = [];
  const toasts: string[] = [];
  const activity: boolean[] = [];
  const running: { model: string; percent: number | null }[] = [];
  const backend = { reachable: true };
  const cancelled: string[] = [];
  const panel: Record<string, {
    rows: number;
    percents: (number | null)[];
    ended: unknown[];
    shown: number;
    cancel: () => Promise<void>;
  }> = {};
  const cancelFails = { now: false };
  const session = { owner: true };
  const pull = (follow: boolean) => (id: string, onProgress: Progress) =>
    new Promise<void>((resolve, reject) => {
      pulls.push({
        id,
        follow,
        onProgress,
        finish: (error) => (error ? reject(error) : resolve()),
      });
    });
  const store = loadWithStubs<typeof NpuCatalogStore>(
    new URL("../src/features/npu/npu-catalog-store.ts", import.meta.url),
    {
      zustand,
      "@/features/audio/npu-speech": { npuTtsForDownload: () => null },
      "@/features/auth/account-session": { isAccountOwner: () => session.owner },
      "./display-name": displayName,
      "@/lib/toast": {
        toast: { error: (title: string) => toasts.push(title) },
      },
      "@/lib/downloads-activity": {
        reportDownloadsActive: (source: string, active: boolean) => {
          if (source === "npu") activity.push(active);
        },
      },
      "./npu-download-mirror": {
        mirrorNpuDownload: (id: string, _model: unknown, cancel: () => Promise<void>) => {
          const row = { rows: (panel[id]?.rows ?? 0) + 1, percents: [], ended: [], shown: 0, cancel } as (typeof panel)[string];
          panel[id] = row;
          return {
            sized: () => {},
            progress: (percent: number | null) => row.percents.push(percent),
            show: () => { row.shown += 1; },
            cancel: () => cancel().catch(() => undefined),
            finish: (outcome: string, error?: string) => row.ended.push(error ? [outcome, error] : outcome),
          };
        },
      },
      "./api": {
        NpuDownloadError,
        NpuDownloadCancelled,
        cancelNpuModelDownload: async (id: string) => {
          if (cancelFails.now) throw new Error("Failed to fetch");
          cancelled.push(id);
        },
        listNpuDownloads: async () => {
          if (!backend.reachable) throw new Error("Failed to fetch");
          return running;
        },
        downloadNpuModel: pull(false),
        followNpuModelDownload: pull(true),
        listNpuModels: () => {
          if (!backend.reachable) {
            return Promise.reject(new Error("Failed to fetch"));
          }
          const listing = deferred<{ id: string }[]>();
          listings.push(listing);
          return listing.promise;
        },
      },
    },
  );
  return {
    store,
    pulls,
    listings,
    toasts,
    activity,
    running,
    backend,
    cancelled,
    panel,
    session,
    cancelFails,
  };
}

const tick = () => new Promise((resolve) => setImmediate(resolve));

class NpuDownloadError extends Error {}
class NpuDownloadCancelled extends NpuDownloadError {}

type Clock = {
  enable: (options: { apis: "setTimeout"[] }) => void;
  tick: (ms: number) => void;
};

const settle = async () => {
  for (let i = 0; i < 20; i++) await tick();
};

async function until(condition: () => boolean, clock?: Clock): Promise<void> {
  for (let i = 0; i < 200 && !condition(); i++) {
    await tick();
    clock?.tick(1000);
  }
  assert.ok(condition());
}

function mockedClock(t: { mock: { timers: Clock } }): Clock {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  return t.mock.timers;
}

test("a broken stream follows the pull the backend still runs, and the quit warning holds", async (t) => {
  const clock = mockedClock(t);
  const { store, pulls, listings, toasts, activity, running } = harness();
  const job = store.followNpuDownload("qwen3.6-moe-35b-a3b-FLM");
  pulls[0].onProgress({ event: "progress", percent: 12 });
  running.push({ model: "qwen3.6-moe-35b-a3b-FLM", percent: 30 });
  pulls[0].finish(new Error("network error"));
  await until(() => pulls.length === 2, clock);
  assert.equal(pulls[1].follow, true);
  assert.deepEqual(toasts, []);
  assert.equal(activity.at(-1), true);
  assert.equal(
    store.useNpuCatalogStore.getState().progress["qwen3.6-moe-35b-a3b-FLM"],
    30,
  );
  pulls[1].finish();
  await tick();
  listings[0].resolve([
    { id: "qwen3.6-moe-35b-a3b-FLM", downloaded: true },
  ] as never);
  assert.equal(await job, true);
  assert.equal(activity.at(-1), false);
});

test("a backend that cannot be asked yet is followed again, not given up on", async (t) => {
  const clock = mockedClock(t);
  const { store, pulls, toasts, activity, backend } = harness();
  void store.followNpuDownload("qwen3-8b-FLM");
  backend.reachable = false;
  pulls[0].finish(new TypeError("Failed to fetch"));
  await until(() => pulls.length === 2, clock);
  assert.equal(pulls[1].follow, true);
  assert.deepEqual(toasts, []);
  assert.equal(activity.at(-1), true);
});

test("streams that keep breaking never end a pull the backend still runs", async (t) => {
  const clock = mockedClock(t);
  const { store, pulls, listings, toasts, activity, running } = harness();
  const id = "lfm2-1.2b-FLM";
  running.push({ model: id, percent: 25 });
  const job = store.followNpuDownload(id);
  pulls[0].finish(new Error("network error"));
  for (let i = 1; i <= 7; i++) {
    await until(() => pulls.length === i + 1, clock);
    assert.equal(
      store.useNpuCatalogStore.getState().progress[id],
      running[0].percent,
    );
    assert.equal(activity.at(-1), true);
    running[0].percent = Math.min(50, 25 + i * 5);
    pulls[i].finish(new Error("network error"));
  }
  await until(() => pulls.length === 9, clock);
  assert.deepEqual(toasts, []);
  assert.equal(store.useNpuCatalogStore.getState().progress[id], 50);
  running.length = 0;
  pulls[8].finish(new Error("network error"));
  await until(() => listings.length === 1, clock);
  listings[0].resolve([{ id, downloaded: true }] as never);
  assert.equal(await job, true);
  assert.equal(activity.at(-1), false);
});

test("a pull stalled on the backend is still followed, at most every 5 s", async (t) => {
  const clock = mockedClock(t);
  const { store, pulls, toasts, activity, running } = harness();
  const id = "gemma3-1b-FLM";
  running.push({ model: id, percent: 40 });
  void store.followNpuDownload(id);
  pulls[0].finish(new Error("network error"));
  for (let i = 1; i <= 7; i++) {
    await until(() => pulls.length === i + 1, clock);
    assert.equal(store.useNpuCatalogStore.getState().progress[id], 40);
    assert.equal(activity.at(-1), true);
    pulls[i].finish(new Error("network error"));
  }
  await settle();
  clock.tick(4999);
  await settle();
  assert.equal(pulls.length, 8);
  clock.tick(1);
  await settle();
  assert.equal(pulls.length, 9);
  assert.deepEqual(toasts, []);
});

test("an unreachable backend leaves the pull active and reconnecting until it answers", async (t) => {
  const clock = mockedClock(t);
  const { store, pulls, listings, toasts, activity, running, backend } =
    harness();
  const id = "qwen3-it-4b-FLM";
  running.push({ model: id, percent: 40 });
  const job = store.followNpuDownload(id);
  pulls[0].onProgress({ event: "progress", percent: 40 });
  backend.reachable = false;
  for (let i = 0; i < 8; i++) {
    await until(() => pulls.length === i + 1, clock);
    pulls[i].finish(new TypeError("Failed to fetch"));
    await settle();
    const state = store.useNpuCatalogStore.getState();
    assert.equal(state.progress[id], 40);
    assert.equal(id in state.reconnecting, true);
    assert.equal(activity.at(-1), true);
  }
  assert.deepEqual(toasts, []);
  // The first stream breaks before any event, so the listing alone must end reconnecting.
  backend.reachable = true;
  running[0].percent = 70;
  await until(() => pulls.length === 9, clock);
  pulls[8].finish(new Error("network error"));
  await settle();
  assert.equal(id in store.useNpuCatalogStore.getState().reconnecting, false);
  assert.equal(store.useNpuCatalogStore.getState().progress[id], 70);
  await until(() => pulls.length === 10, clock);
  pulls[9].onProgress({ event: "progress", percent: 72 });
  assert.equal(id in store.useNpuCatalogStore.getState().reconnecting, false);
  assert.equal(store.useNpuCatalogStore.getState().progress[id], 72);
  pulls[9].onProgress({ event: "complete", percent: 100 });
  pulls[9].finish();
  await until(() => listings.length === 1, clock);
  listings[0].resolve([]);
  assert.equal(await job, true);
  assert.equal(activity.at(-1), false);
  assert.deepEqual(store.useNpuCatalogStore.getState().reconnecting, {});
});

test("a pull lost while the backend was unreachable is reported when it answers", async (t) => {
  const clock = mockedClock(t);
  const { store, pulls, listings, toasts, activity, backend } = harness();
  const id = "deepseek-r1-8b-FLM";
  const job = store.followNpuDownload(id);
  backend.reachable = false;
  pulls[0].finish(new TypeError("Failed to fetch"));
  await until(() => pulls.length === 2, clock);
  backend.reachable = true;
  pulls[1].finish();
  await until(() => listings.length === 1, clock);
  listings[0].resolve([{ id, downloaded: false }] as never);
  assert.equal(await job, false);
  assert.deepEqual(toasts, [`Could not download ${id}`]);
  const state = store.useNpuCatalogStore.getState();
  assert.deepEqual(state.progress, {});
  assert.deepEqual(state.reconnecting, {});
  assert.equal(activity.at(-1), false);
});

test("a pull that finished while its stream was broken is not reported failed", async () => {
  const { store, pulls, listings, toasts } = harness();
  const job = store.followNpuDownload("phi4-mini-it-4b-FLM");
  pulls[0].finish(new Error("network error"));
  await until(() => listings.length === 1);
  listings[0].resolve([
    { id: "phi4-mini-it-4b-FLM", downloaded: true },
  ] as never);
  assert.equal(await job, true);
  assert.deepEqual(toasts, []);
});

test("a complete event counts even if the list refresh after it goes stale", async (t) => {
  const clock = mockedClock(t);
  const { store, pulls, listings, running } = harness();
  running.push({ model: "qwen3-4b-FLM", percent: 90 });
  const job = store.followNpuDownload("qwen3-4b-FLM");
  pulls[0].finish(new Error("network error"));
  await until(() => pulls.length === 2, clock);
  pulls[1].onProgress({ event: "complete", percent: 100 });
  pulls[1].finish();
  await until(() => listings.length === 1, clock);
  listings[0].resolve([]);
  assert.equal(await job, true);
});

test("a download the backend reports failed is not followed again", async () => {
  const { store, pulls, listings, toasts, running } = harness();
  running.push({ model: "gemma3-4b-FLM", percent: 50 });
  const job = store.followNpuDownload("gemma3-4b-FLM");
  pulls[0].finish(new NpuDownloadError("disk full"));
  await until(() => listings.length === 1);
  listings[0].resolve([]);
  assert.equal(await job, false);
  assert.equal(pulls.length, 1);
  assert.deepEqual(toasts, ["Could not download gemma3-4b-FLM"]);
});

test("progress outlives the picker and one stream serves every follower", async () => {
  const { store, pulls, listings } = harness();
  const first = store.followNpuDownload("qwen3-0.6b-FLM");
  assert.equal(store.followNpuDownload("qwen3-0.6b-FLM"), first);
  assert.equal(pulls.length, 1);
  assert.equal(pulls[0].follow, false);
  pulls[0].onProgress({ event: "progress", percent: 42 });
  assert.equal(
    store.useNpuCatalogStore.getState().progress["qwen3-0.6b-FLM"],
    42,
  );
  pulls[0].onProgress({ event: "complete", percent: 100 });
  pulls[0].finish();
  await tick();
  assert.equal(
    "qwen3-0.6b-FLM" in store.useNpuCatalogStore.getState().progress,
    true,
  );
  listings[0].resolve([{ id: "qwen3-0.6b-FLM" }]);
  assert.equal(await first, true);
  const state = store.useNpuCatalogStore.getState();
  assert.deepEqual(state.progress, {});
  assert.deepEqual(state.models, [{ id: "qwen3-0.6b-FLM" }]);
});

test("verifying and finishing show as phases, and progress clears them", async () => {
  const { store, pulls, listings } = harness();
  const id = "qwen3.6-moe-35b-a3b-FLM";
  const job = store.followNpuDownload(id);
  const phase = () => store.useNpuCatalogStore.getState().phases[id];
  pulls[0].onProgress({ event: "verifying", percent: 30 });
  assert.equal(phase(), "verifying");
  pulls[0].onProgress({ event: "progress", percent: 31 });
  assert.equal(phase(), undefined);
  pulls[0].onProgress({ event: "finishing", percent: 99 });
  assert.equal(phase(), "finishing");
  pulls[0].onProgress({ event: "complete", percent: 100 });
  pulls[0].finish();
  await until(() => listings.length === 1);
  listings[0].resolve([{ id, downloaded: true }] as never);
  assert.equal(await job, true);
  assert.deepEqual(store.useNpuCatalogStore.getState().phases, {});
});

test("a cancelled pull ends quietly and is not followed again", async () => {
  const { store, pulls, listings, toasts, activity, running, cancelled } =
    harness();
  const id = "gemma3-4b-FLM";
  running.push({ model: id, percent: 50 });
  const job = store.followNpuDownload(id);
  await store.cancelNpuDownload(id);
  assert.deepEqual(cancelled, [id]);
  pulls[0].finish(new NpuDownloadCancelled("The download was cancelled"));
  await until(() => listings.length === 1);
  listings[0].resolve([{ id, downloaded: false }] as never);
  assert.equal(await job, false);
  assert.equal(pulls.length, 1);
  assert.deepEqual(toasts, []);
  assert.equal(activity.at(-1), false);
});

test("a failed cancel names the model as the lists do", async () => {
  const { store, listings, toasts, cancelFails } = harness();
  const id = "qwen3.5-9b-FLM";
  const listed = store.refreshNpuModels();
  listings[0].resolve([{ id, hf_repo: "FastFlowLM/Qwen3.5-9B-NPU2" }] as never);
  await listed;
  cancelFails.now = true;
  await store.cancelNpuDownload(id);
  assert.deepEqual(toasts, ["Could not cancel Qwen3.5-9B-NPU2"]);
});

test("a cancel that lands while finishing never reports success, even if the model registered", async () => {
  const { store, pulls, listings, toasts } = harness();
  const id = "gemma3-4b-FLM";
  const job = store.followNpuDownload(id);
  await tick();
  pulls[0].onProgress({ event: "finishing", percent: 100 });
  pulls[0].finish(new NpuDownloadCancelled("The download was cancelled"));
  await until(() => listings.length === 1);
  listings[0].resolve([{ id, downloaded: true }] as never);
  assert.equal(await job, false);
  assert.deepEqual(toasts, []);
});

test("a repeated percent leaves the store untouched", () => {
  const { store, pulls } = harness();
  void store.followNpuDownload("gemma3-4b-FLM");
  pulls[0].onProgress({ event: "progress", percent: 7 });
  let notified = 0;
  const stop = store.useNpuCatalogStore.subscribe(() => notified++);
  pulls[0].onProgress({ event: "progress", percent: 7 });
  pulls[0].onProgress({ event: "progress" });
  stop();
  assert.equal(notified, 0);
});

test("following a backend pull never starts one and opens at its last percent", () => {
  const { store, pulls } = harness();
  void store.followNpuDownload("gemma3-4b-FLM", { follow: true, percent: 61 });
  assert.equal(pulls[0].follow, true);
  assert.equal(
    store.useNpuCatalogStore.getState().progress["gemma3-4b-FLM"],
    61,
  );
});

test("a followed pull that ended before its stream opened reports how it ended", async () => {
  const { store, pulls, listings } = harness();
  const failed = store.followNpuDownload("gemma3-4b-FLM", { follow: true });
  pulls[0].finish();
  await tick();
  listings[0].resolve([{ id: "gemma3-4b-FLM", downloaded: false }] as never);
  assert.equal(await failed, false);
  const finished = store.followNpuDownload("gemma3-4b-FLM", { follow: true });
  pulls[1].finish();
  await tick();
  listings[1].resolve([{ id: "gemma3-4b-FLM", downloaded: true }] as never);
  assert.equal(await finished, true);
});

test("a failed pull is reported once, clears its progress, and the next try streams anew", async () => {
  const { store, pulls, listings, toasts } = harness();
  const job = store.followNpuDownload("llama3.2-1b-FLM");
  void store.followNpuDownload("llama3.2-1b-FLM");
  pulls[0].finish(new Error("connection reset"));
  await until(() => listings.length === 1);
  listings[0].resolve([]);
  assert.equal(await job, false);
  assert.deepEqual(toasts, ["Could not download llama3.2-1b-FLM"]);
  assert.deepEqual(store.useNpuCatalogStore.getState().progress, {});
  void store.followNpuDownload("llama3.2-1b-FLM");
  assert.equal(pulls.length, 2);
});

test("an older list answer never overwrites a newer one", async () => {
  const { store, listings } = harness();
  const older = store.refreshNpuModels();
  const newer = store.refreshNpuModels();
  listings[1].resolve([{ id: "downloaded" }]);
  await newer;
  listings[0].resolve([]);
  await older;
  assert.deepEqual(store.useNpuCatalogStore.getState().models, [
    { id: "downloaded" },
  ]);
});

test("a listing reports whether it succeeded, so a failed one can re-read the status", async () => {
  const { store, listings, backend } = harness();
  const listed = store.refreshNpuModels();
  listings[0].resolve([]);
  assert.equal(await listed, true);
  backend.reachable = false;
  assert.equal(await store.refreshNpuModels(), false);
  assert.equal(store.useNpuCatalogStore.getState().listError, "Failed to fetch");
});

test("a running pull counts as a download for the desktop quit warning", async () => {
  const { store, pulls, listings, activity } = harness();
  const job = store.followNpuDownload("qwen3-0.6b-FLM");
  assert.equal(activity.at(-1), true);
  pulls[0].finish();
  await tick();
  listings[0].resolve([]);
  await job;
  assert.equal(activity.at(-1), false);
});

test("the downloads panel gets one row per pull, its progress, and how it ended", async () => {
  const { store, pulls, listings, panel } = harness();
  const id = "gemma3-4b-FLM";
  const end = async (event: { event: string } | null, error?: Error) => {
    const job = store.followNpuDownload(id, { percent: 20 });
    void store.followNpuDownload(id);
    assert.equal(panel[id].rows, pulls.length);
    const pull = pulls.at(-1)!;
    pull.onProgress({ event: "progress", percent: 45 });
    if (event) pull.onProgress(event);
    const listed = listings.length;
    pull.finish(error);
    await until(() => listings.length === listed + 1);
    listings[listed].resolve([]);
    await job;
    return panel[id].ended;
  };
  assert.deepEqual(await end({ event: "complete" }), ["complete"]);
  assert.deepEqual(panel[id].percents, [20, 45]);
  assert.deepEqual(await end(null, new NpuDownloadCancelled("stopped")), ["cancelled"]);
  assert.deepEqual(await end(null, new NpuDownloadError("disk full")), [["error", "disk full"]]);
});

test("the panel's cancel stops the pull, and hears about it when that fails", async () => {
  const { store, panel, cancelled, cancelFails, toasts } = harness();
  void store.followNpuDownload("gemma3-4b-FLM");
  await panel["gemma3-4b-FLM"].cancel();
  assert.deepEqual(cancelled, ["gemma3-4b-FLM"]);
  cancelFails.now = true;
  await assert.rejects(panel["gemma3-4b-FLM"].cancel());
  assert.deepEqual(toasts, ["Could not cancel gemma3-4b-FLM"]);
  await store.cancelNpuDownload("gemma3-4b-FLM");
});

test("pulls the backend still runs are followed after a reload, and none is started", async () => {
  const { store, pulls, running, panel, backend } = harness();
  running.push({ model: "gemma3-4b-FLM", percent: 61 });
  await store.followRunningNpuDownloads();
  assert.deepEqual(pulls.map((pull) => [pull.id, pull.follow]), [["gemma3-4b-FLM", true]]);
  assert.deepEqual(panel["gemma3-4b-FLM"].percents, [61]);
  backend.reachable = false;
  await store.followRunningNpuDownloads();
  assert.equal(pulls.length, 1);
});

test("a listing returned after sign-out does not restore a row", async () => {
  const { store, running, pulls, session } = harness();
  running.push({ model: "gemma3-4b-FLM", percent: 61 });
  const pending = store.followRunningNpuDownloads();
  session.owner = false;
  await pending;
  assert.equal(pulls.length, 0);
});

test("a cancel sent before the backend knew the pull is sent again once it runs", async () => {
  const { store, pulls, listings, cancelled, toasts, panel } = harness();
  const id = "gemma3-4b-FLM";
  const job = store.followNpuDownload(id);
  await panel[id].cancel();
  pulls[0].onProgress({ event: "progress", percent: 1 });
  pulls[0].onProgress({ event: "progress", percent: 2 });
  assert.deepEqual(cancelled, [id, id]);
  pulls[0].finish(new NpuDownloadCancelled("stopped"));
  await until(() => listings.length === 1);
  listings[0].resolve([]);
  assert.equal(await job, false);
  const next = store.followNpuDownload(id);
  pulls[1].onProgress({ event: "progress", percent: 3 });
  assert.equal(cancelled.length, 2, "the next download must not be cancelled");
  pulls[1].onProgress({ event: "complete" });
  pulls[1].finish();
  await until(() => listings.length === 2);
  listings[1].resolve([]);
  assert.equal(await next, true);
  assert.deepEqual(toasts, []);
});

test("a cancelled pull whose start never got through is not reported failed", async () => {
  const { store, pulls, listings, toasts, panel } = harness();
  const id = "gemma3-4b-FLM";
  const job = store.followNpuDownload(id);
  await panel[id].cancel();
  pulls[0].finish(new TypeError("Failed to fetch"));
  await until(() => listings.length === 1);
  listings[0].resolve([]);
  assert.equal(await job, false);
  assert.deepEqual([toasts, panel[id].ended], [[], ["cancelled"]]);
});

test("rejoining a followed pull puts its panel row back", async () => {
  const { store, running, pulls, panel } = harness();
  const id = "gemma3-4b-FLM";
  void store.followNpuDownload(id);
  running.push({ model: id, percent: 5 });
  await store.followRunningNpuDownloads();
  assert.deepEqual([pulls.length, panel[id].rows, panel[id].shown], [1, 1, 1]);
});
