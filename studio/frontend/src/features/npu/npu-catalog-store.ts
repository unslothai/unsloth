// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isAccountOwner } from "@/features/auth/account-session";
import { npuTtsForDownload } from "@/features/audio/npu-speech";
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
import { npuDisplayName } from "./display-name";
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

// Lives outside the picker so pull progress survives its close.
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

export async function refreshNpuModels(): Promise<boolean> {
  // Only the newest listing may land.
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

/** The catalog lists chat models only, so speech models are named here. */
function downloadInfo(id: string) {
  const speech = npuTtsForDownload(id);
  return speech
    ? { id, hf_repo: speech.id, size_gb: speech.bytes / 1e9 }
    : useNpuCatalogStore.getState().models?.find((model) => model.id === id);
}

function nameOf(id: string): string {
  const model = downloadInfo(id);
  return model ? npuDisplayName(model) : id;
}

async function requestCancel(id: string): Promise<void> {
  const pull = following.get(id);
  if (pull) pull.cancelWanted = true;
  try {
    await cancelNpuModelDownload(id);
  } catch (error) {
    if (pull) pull.cancelWanted = false;
    toast.error(`Could not cancel ${nameOf(id)}`, {
      description: error instanceof Error ? error.message : String(error),
    });
    throw error;
  }
}

export async function cancelNpuDownload(id: string): Promise<void> {
  await requestCancel(id).catch(() => undefined);
}

const following = new Map<string, {
  job: Promise<boolean>;
  mirror: NpuDownloadMirror;
  cancelWanted: boolean;
}>();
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
    current.mirror.show();
    return current.job;
  }
  const mirror = mirrorNpuDownload(
    id,
    downloadInfo(id),
    () => requestCancel(id),
  );
  const setProgress = (next: number | null) => {
    mirror.progress(next);
    useNpuCatalogStore.setState((state) => ({
      progress: { ...state.progress, [id]: next },
    }));
  };
  setProgress(percent);
  let outcome: NpuDownloadOutcome = "cancelled";
  let failure: string | undefined;

  const run = async (): Promise<boolean> => {
    let joined = follow;
    let completed = false;
    // Followed streams replay events, so only a higher percent is progress.
    let best = percent ?? -1;
    const advance = (next: number | null | undefined): boolean => {
      if (next == null || next <= best) return false;
      best = next;
      setProgress(next);
      return true;
    };
    let streamed = false;
    let opened = false;
    const onProgress = (event: NpuDownloadEvent) => {
      // A cancel sent before the backend knew the pull stopped nothing, so ask again now.
      if (!opened && following.get(id)?.cancelWanted) void mirror.cancel();
      opened = true;
      mirror.sized(event);
      setReconnecting(id, false);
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
      if (following.get(id)?.cancelWanted) return false;
      outcome = "error";
      failure = description;
      toast.error(`Could not download ${nameOf(id)}`, { description });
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
        // A cancel while finishing may leave the model listed; still return false.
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
  following.set(id, { job, mirror, cancelWanted: false });
  return job;
}

export async function followRunningNpuDownloads(): Promise<void> {
  const running = await listNpuDownloads().catch(() => []);
  if (!isAccountOwner()) return;
  for (const { model, percent } of running) {
    void followNpuDownload(model, { follow: true, percent });
  }
}
