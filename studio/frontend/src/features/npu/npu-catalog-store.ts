// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { reportDownloadsActive } from "@/lib/downloads-activity";
import { toast } from "@/lib/toast";
import { create } from "zustand";
import {
  NpuDownloadCancelled,
  NpuDownloadError,
  type NpuDownloadEvent,
  type NpuDownloadPhase,
  type NpuModel,
  cancelNpuModelDownload,
  downloadNpuModel,
  followNpuModelDownload,
  listNpuDownloads,
  listNpuModels,
} from "./api";
import { npuDisplayNameOf } from "./display-name";
import {
  type NpuDownloadMirror,
  type NpuDownloadOutcome,
  mirrorNpuDownload,
} from "./npu-download-mirror";

interface NpuCatalogState {
  models: NpuModel[] | null;
  listError: string | null;
  progress: Record<string, number | null>;
  reconnecting: Record<string, true>;
  phases: Record<string, NpuDownloadPhase>;
}

// Outside the picker, which unmounts on close, so a pull's progress outlives it.
export const useNpuCatalogStore = create<NpuCatalogState>(() => ({
  models: null,
  listError: null,
  progress: {},
  reconnecting: {},
  phases: {},
}));

useNpuCatalogStore.subscribe((state) =>
  reportDownloadsActive("npu", Object.keys(state.progress).length > 0),
);

let latestListing = 0;

/** Whether the listing succeeded. */
export async function refreshNpuModels(): Promise<boolean> {
  // Only the newest answer lands: an older one could still list a finished pull as missing.
  const listing = ++latestListing;
  try {
    const models = await listNpuModels();
    if (listing === latestListing) {
      useNpuCatalogStore.setState({ models, listError: null });
    }
    return true;
  } catch (error) {
    if (listing === latestListing) {
      useNpuCatalogStore.setState({
        listError: error instanceof Error ? error.message : String(error),
      });
    }
    return false;
  }
}

function setReconnecting(id: string, reconnecting: boolean): void {
  useNpuCatalogStore.setState((state) => {
    if (reconnecting === id in state.reconnecting) return state;
    const next = { ...state.reconnecting };
    if (reconnecting) {
      next[id] = true;
    } else {
      delete next[id];
    }
    return { reconnecting: next };
  });
}

function setProgress(id: string, percent: number | null): void {
  mirrors.get(id)?.progress(percent);
  useNpuCatalogStore.setState((state) =>
    state.progress[id] === percent
      ? state
      : { progress: { ...state.progress, [id]: percent } },
  );
}

function setPhase(id: string, phase: NpuDownloadPhase | undefined): void {
  useNpuCatalogStore.setState((state) => {
    if (state.phases[id] === phase) return state;
    const phases = { ...state.phases };
    if (phase) {
      phases[id] = phase;
    } else {
      delete phases[id];
    }
    return { phases };
  });
}

const cancelWanted = new Set<string>();

async function requestCancel(id: string): Promise<void> {
  if (following.has(id)) cancelWanted.add(id);
  try {
    await cancelNpuModelDownload(id);
  } catch (error) {
    cancelWanted.delete(id);
    toast.error(`Could not cancel ${id}`, {
      description: error instanceof Error ? error.message : String(error),
    });
    throw error;
  }
}

export async function cancelNpuDownload(id: string): Promise<void> {
  await requestCancel(id).catch(() => undefined);
}

const following = new Map<string, Promise<boolean>>();
const mirrors = new Map<string, NpuDownloadMirror>();
// Delay = RECONNECT_DELAY_MS x (1 + consecutive stalled reconnects), capped at MAX_BACKOFF.
const RECONNECT_DELAY_MS = 1000;
const MAX_BACKOFF = 5;

/** null if none, undefined if the backend could not be asked. */
async function runningPull(
  id: string,
): Promise<{ percent: number | null } | null | undefined> {
  try {
    const running = await listNpuDownloads();
    return running.find((download) => download.model === id) ?? null;
  } catch {
    return undefined;
  }
}

function listedDownloaded(id: string): boolean {
  return (
    useNpuCatalogStore.getState().models?.find((model) => model.id === id)
      ?.downloaded === true
  );
}

export function followNpuDownload(
  id: string,
  {
    follow = false,
    percent = null,
  }: { follow?: boolean; percent?: number | null } = {},
): Promise<boolean> {
  const current = following.get(id);
  if (current) {
    mirrors.get(id)?.show();
    return current;
  }
  const mirror = mirrorNpuDownload(
    id,
    useNpuCatalogStore.getState().models?.find((model) => model.id === id),
    () => requestCancel(id),
  );
  mirrors.set(id, mirror);
  setProgress(id, percent);
  // A pull that ends with no word was stopped elsewhere, as in another tab.
  let outcome: NpuDownloadOutcome = "cancelled";
  let failure: string | undefined;

  const run = async (): Promise<boolean> => {
    let joined = follow;
    let completed = false;
    // A followed stream replays earlier events, so only a higher percent is progress.
    let best = percent ?? -1;
    const advance = (next: number | null | undefined): boolean => {
      if (next == null || next <= best) return false;
      best = next;
      setProgress(id, next);
      return true;
    };
    let streamed = false;
    let opened = false;
    const onProgress = (event: NpuDownloadEvent) => {
      // A cancel sent before the backend knew the pull stopped nothing, so ask again now.
      if (!opened && cancelWanted.has(id)) void mirror.cancel();
      opened = true;
      mirror.sized(event);
      setReconnecting(id, false);
      // A followed stream replays in order, so the last event read names the phase.
      setPhase(
        id,
        event.event === "verifying" || event.event === "finishing"
          ? event.event
          : undefined,
      );
      completed ||= event.event === "complete";
      if (advance(event.percent)) streamed = true;
    };
    const fail = (description: string): false => {
      if (cancelWanted.has(id)) return false;
      outcome = "error";
      failure = description;
      const name =
        npuDisplayNameOf(useNpuCatalogStore.getState().models, id) ?? id;
      toast.error(`Could not download ${name}`, { description });
      return false;
    };
    let stalledReconnects = 0;
    let reconnected = false;
    let wasUnreachable = false;
    for (;;) {
      streamed = false;
      try {
        await (joined ? followNpuModelDownload : downloadNpuModel)(
          id,
          onProgress,
        );
        await refreshNpuModels();
        // A followed pull can end before its stream opens; the list says how.
        if (completed || listedDownloaded(id)) return true;
        if (reconnected) fail("The download ended without finishing.");
        return false;
      } catch (error) {
        if (!(error instanceof NpuDownloadError)) {
          const running = await runningPull(id);
          if (running !== null) {
            const unreachable = running === undefined;
            setReconnecting(id, unreachable);
            advance(running?.percent);
            stalledReconnects =
              streamed || (wasUnreachable && !unreachable)
                ? 0
                : stalledReconnects + 1;
            wasUnreachable = unreachable;
            reconnected = true;
            joined = true;
            const backoff = Math.min(stalledReconnects + 1, MAX_BACKOFF);
            await new Promise((resolve) =>
              setTimeout(resolve, RECONNECT_DELAY_MS * backoff),
            );
            continue;
          }
        }
        await refreshNpuModels();
        // A cancel that lands while finishing can still leave the model registered: the list
        // shows it, but the caller asked for nothing to happen (no model switch).
        if (error instanceof NpuDownloadCancelled) return false;
        if (listedDownloaded(id)) return true;
        return fail(error instanceof Error ? error.message : String(error));
      }
    }
  };

  const job = run().then((done) => {
    if (done) outcome = "complete";
    return done;
  }).finally(() => {
    following.delete(id);
    mirrors.delete(id);
    cancelWanted.delete(id);
    mirror.finish(outcome, failure);
    useNpuCatalogStore.setState((state) => {
      const progress = { ...state.progress };
      const reconnecting = { ...state.reconnecting };
      const phases = { ...state.phases };
      delete progress[id];
      delete reconnecting[id];
      delete phases[id];
      return { progress, reconnecting, phases };
    });
  });
  following.set(id, job);
  return job;
}

/** Picks up the pulls the backend still runs, as after a page reload. */
export async function followRunningNpuDownloads(): Promise<void> {
  const running = await listNpuDownloads().catch(() => []);
  for (const { model, percent } of running) {
    void followNpuDownload(model, { follow: true, percent });
  }
}
