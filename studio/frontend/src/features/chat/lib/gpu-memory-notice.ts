// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ChatModelLoadedInput, chatModelLoaded } from "./chat-model-loaded.ts";

export const FIRST_CHECK_MS = 30_000;
export const NEXT_CHECK_MS = 15_000;

type RunningState = {
  runningByThreadId: Record<string, boolean>;
  modelLoading?: boolean;
  params?: { checkpoint?: string };
};

export type RunningStore = {
  getState(): RunningState;
  subscribe(listener: (next: RunningState) => void): () => void;
};

export type SqueezeCause = "other" | "own" | "left_over";

export type PictureCause = "other" | "own" | "no_room";

export type PictureMemory = {
  missing_mib: number;
  cause?: PictureCause | null;
  server?: number | null;
};

export type SqueezeStatus = {
  active_model?: string | null;
  gguf_variant?: string | null;
  gpu_memory_squeezed?: boolean | null;
  gpu_memory_squeeze_cause?: SqueezeCause | null;
  picture_memory?: PictureMemory | null;
};

// The notice does not name the model, so the chat's model must be the only one it can mean.
export function reloadsTheSlowModel(
  state: ChatModelLoadedInput & { loadedModels: readonly unknown[] },
): boolean {
  return (
    !state.isExternalModel &&
    state.loadedModels.length <= 1 &&
    chatModelLoaded(state)
  );
}

export function watchGpuMemory(
  store: RunningStore,
  readStatus: () => Promise<SqueezeStatus>,
  notify: (cause: SqueezeCause) => void,
  notifyPictures: (cause: PictureCause, missingMib: number) => void = () => {},
): () => void {
  let timer: ReturnType<typeof setTimeout> | null = null;
  let turn = 0;
  let running = false;
  let watched = true;
  let checkpoint: string | undefined;
  let toldFor: string | null = null;
  let toldCause: SqueezeCause = "other";
  let toldPicturesFor: number | null = null;

  const check = async (own: number) => {
    let status: SqueezeStatus | null = null;
    try {
      status = await readStatus();
    } catch {
      // The next check can answer.
    }
    if (own !== turn) return;
    if (status) {
      const pictures = status.picture_memory;
      watched = typeof status.gpu_memory_squeezed === "boolean" || Boolean(pictures);
      // Once per start of the server.
      if (pictures && pictures.missing_mib > 0 && toldPicturesFor !== (pictures.server ?? 0)) {
        toldPicturesFor = pictures.server ?? 0;
        notifyPictures(pictures.cause ?? "no_room", pictures.missing_mib);
      }
      const model = `${status.active_model ?? ""}:${status.gguf_variant ?? ""}`;
      const cause = status.gpu_memory_squeeze_cause ?? "other";
      // The text for "own" already names the reload.
      const nextStep = cause === "left_over" && toldCause === "other";
      if (status.gpu_memory_squeezed && (toldFor !== model || nextStep)) {
        toldFor = model;
        toldCause = cause;
        notify(cause);
      } else if (status.gpu_memory_squeezed === false) {
        toldFor = null;
      }
    }
    if (running && watched) schedule(NEXT_CHECK_MS);
  };
  const schedule = (ms: number) => {
    const own = turn;
    timer = setTimeout(() => void check(own), ms);
  };
  const onChange = (state: RunningState) => {
    // Another server may be one that the backend watches.
    if (state.modelLoading || state.params?.checkpoint !== checkpoint) watched = true;
    checkpoint = state.params?.checkpoint;
    const now = Object.values(state.runningByThreadId).some(Boolean);
    if (now === running) return;
    running = now;
    turn += 1;
    if (timer !== null) clearTimeout(timer);
    timer = null;
    // Before 30 s of work the backend still says false if the memory was free between two replies.
    if (now && toldFor !== null) void check(turn);
    else if (now) schedule(FIRST_CHECK_MS);
    else if (watched) void check(turn);
  };
  const unsubscribe = store.subscribe(onChange);
  onChange(store.getState());
  return () => {
    turn += 1;
    unsubscribe();
    if (timer !== null) clearTimeout(timer);
  };
}
