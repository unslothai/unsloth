// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { InferenceStatusResponse } from "@/features/chat/types/api";

export const MODEL_EJECTED_EVENT = "unsloth:model-ejected";
export const MODEL_LIFECYCLE_EVENT = "unsloth:model-lifecycle";

export type EjectedModelRuntime = "image" | "video";

export type ModelRuntime = "chat" | "image" | "video" | "stt" | "tts" | "translate" | "character";

export type ModelLifecycle = {
  runtime: ModelRuntime;
  loading: boolean;
  model: string | null;
};

export function notifyModelEjected(runtime: EjectedModelRuntime): void {
  if (typeof window === "undefined") return;
  window.dispatchEvent(
    new CustomEvent(MODEL_EJECTED_EVENT, { detail: { runtime } }),
  );
}

export function subscribeModelEjected(
  runtime: EjectedModelRuntime,
  onEjected: () => void,
): () => void {
  if (typeof window === "undefined") return () => {};
  const handler = (event: Event) => {
    const detail = (event as CustomEvent<{ runtime?: string }>).detail;
    if (detail?.runtime === runtime) onEjected();
  };
  window.addEventListener(MODEL_EJECTED_EVENT, handler);
  return () => window.removeEventListener(MODEL_EJECTED_EVENT, handler);
}

export function notifyModelLifecycle(detail: ModelLifecycle): void {
  if (typeof window === "undefined") return;
  window.dispatchEvent(new CustomEvent(MODEL_LIFECYCLE_EVENT, { detail }));
}

export function subscribeModelLifecycle(
  onChange: (detail: ModelLifecycle) => void,
): () => void {
  if (typeof window === "undefined") return () => {};
  const handler = (event: Event) => {
    const detail = (event as CustomEvent<ModelLifecycle>).detail;
    if (detail?.runtime) onChange(detail);
  };
  window.addEventListener(MODEL_LIFECYCLE_EVENT, handler);
  return () => window.removeEventListener(MODEL_LIFECYCLE_EVENT, handler);
}

export const MODEL_DELETED_EVENT = "unsloth:model-deleted";

export function notifyModelDeleted(repoId: string): void {
  if (typeof window === "undefined") return;
  window.dispatchEvent(
    new CustomEvent(MODEL_DELETED_EVENT, { detail: { repoId } }),
  );
}

export function subscribeModelDeleted(
  onDeleted: (repoId: string) => void,
): () => void {
  if (typeof window === "undefined") return () => {};
  const handler = (event: Event) => {
    const repoId = (event as CustomEvent<{ repoId?: string }>).detail?.repoId;
    if (repoId) onDeleted(repoId);
  };
  window.addEventListener(MODEL_DELETED_EVENT, handler);
  return () => window.removeEventListener(MODEL_DELETED_EVENT, handler);
}

export async function withModelLoadNotice<T>(
  runtime: ModelRuntime,
  model: string | null,
  run: () => Promise<T>,
): Promise<T> {
  notifyModelLifecycle({ runtime, loading: true, model });
  try {
    return await run();
  } finally {
    notifyModelLifecycle({ runtime, loading: false, model });
  }
}

/** null is terminal once a load starts, even if cancelled or evicted; stop polling. */
export type LoadPhase =
  | "downloading"
  | "waiting_for_previous_load"
  | "finalizing"
  | "saving_chat_context"
  | "ready"
  | "error"
  | null;

export const BACKGROUND_LOAD_POLL_MS = 2000;
export const BACKGROUND_READ_TIMEOUT_MS = 10_000;
export const BACKGROUND_STALL_TIMEOUT_MS = 60 * 60 * 1000;

export type BackgroundLoadTiming = {
  pollMs?: number;
  readTimeoutMs?: number;
  stallMs?: number;
};

export async function withBackgroundLoadNotice<T>(
  runtime: ModelRuntime,
  model: string | null,
  start: () => Promise<T>,
  readPhase: (signal: AbortSignal) => Promise<LoadPhase>,
  timing: BackgroundLoadTiming = {},
): Promise<T> {
  notifyModelLifecycle({ runtime, loading: true, model });
  let started = false;
  try {
    const result = await start();
    started = true;
    // Re-announce: the GPU arbiter's eviction happens before the POST returns.
    notifyModelLifecycle({ runtime, loading: true, model });
    void settleWhenLoadEnds(runtime, model, readPhase, timing);
    return result;
  } finally {
    if (!started) notifyModelLifecycle({ runtime, loading: false, model });
  }
}

async function settleWhenLoadEnds(
  runtime: ModelRuntime,
  model: string | null,
  readPhase: (signal: AbortSignal) => Promise<LoadPhase>,
  timing: BackgroundLoadTiming,
): Promise<void> {
  const pollMs = timing.pollMs ?? BACKGROUND_LOAD_POLL_MS;
  const readTimeoutMs = timing.readTimeoutMs ?? BACKGROUND_READ_TIMEOUT_MS;
  const stallMs = timing.stallMs ?? BACKGROUND_STALL_TIMEOUT_MS;
  let lastHealthy = Date.now();
  try {
    for (;;) {
      await new Promise((resolve) => setTimeout(resolve, pollMs));
      // `undefined` is a failed read, not the terminal `null` phase.
      const phase = await boundedRead(readPhase, readTimeoutMs);
      if (phase === undefined) {
        if (Date.now() - lastHealthy >= stallMs) return;
        continue;
      }
      if (
        phase !== "downloading" &&
        phase !== "waiting_for_previous_load" &&
        phase !== "finalizing" &&
        phase !== "saving_chat_context"
      )
        return;
      lastHealthy = Date.now();
    }
  } finally {
    notifyModelLifecycle({ runtime, loading: false, model });
  }
}

/** Old WebKitGTK lacks AbortSignal.timeout. */
async function boundedRead(
  readPhase: (signal: AbortSignal) => Promise<LoadPhase>,
  readTimeoutMs: number,
): Promise<LoadPhase | undefined> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), readTimeoutMs);
  try {
    return await readPhase(controller.signal);
  } catch {
    return undefined;
  } finally {
    clearTimeout(timer);
  }
}

// Share successful inventory reads without caching model data across loads or accounts.
type StatusListener = (status: InferenceStatusResponse, started: number) => void;
const statusListeners = new Set<StatusListener>();

export function subscribeInferenceStatus(listener: StatusListener): () => void {
  statusListeners.add(listener);
  return () => statusListeners.delete(listener);
}

export function publishInferenceStatus(status: InferenceStatusResponse, started: number): void {
  for (const listener of statusListeners) listener(status, started);
}

/** With `loadId` (`resident_load_id` of the status) only that load is unloaded, never one another device started. */
export const unloadRequest = (loadId?: string | null): RequestInit => ({
  method: "POST",
  ...(loadId && {
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ expected_load_id: loadId }),
  }),
});

/** The server answers 200 `{unloaded: false}` when another load, or none, is there by now. */
export function statusAfterUnload<Status extends object>(answer: Status | { unloaded: false }): Status {
  if ("unloaded" in answer && answer.unloaded === false) {
    throw new Error("The model shown here is not the loaded one any more. Nothing was unloaded.");
  }
  return answer as Status;
}
