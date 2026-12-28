// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const FIRST_CHECK_MS = 30_000;
export const NEXT_CHECK_MS = 15_000;

type RunningState = { runningByThreadId: Record<string, boolean> };

export type RunningStore = {
  getState(): RunningState;
  subscribe(listener: (next: RunningState) => void): () => void;
};

export type SqueezeStatus = {
  active_model?: string | null;
  gguf_variant?: string | null;
  gpu_memory_squeezed?: boolean | null;
};

/** Asks the backend while a reply runs for more than 30 s and when it ends, and tells once until the memory is back. */
export function watchGpuMemory(
  store: RunningStore,
  readStatus: () => Promise<SqueezeStatus>,
  notify: () => void,
): () => void {
  let timer: ReturnType<typeof setTimeout> | null = null;
  // Each start and end of a run makes the checks of the one before stale.
  let turn = 0;
  let running = false;
  // False once the backend said that it does not watch: only Windows with an NVIDIA card.
  let watched = true;
  let toldFor: string | null = null;

  const check = async (own: number) => {
    let status: SqueezeStatus | null = null;
    try {
      status = await readStatus();
    } catch {
      // The next check can answer.
    }
    if (own !== turn) return;
    if (status) {
      watched = typeof status.gpu_memory_squeezed === "boolean";
      const model = `${status.active_model ?? ""}:${status.gguf_variant ?? ""}`;
      if (status.gpu_memory_squeezed && toldFor !== model) {
        toldFor = model;
        notify();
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
    const now = Object.values(state.runningByThreadId).some(Boolean);
    if (now === running) return;
    running = now;
    turn += 1;
    if (timer !== null) clearTimeout(timer);
    timer = null;
    if (now) schedule(FIRST_CHECK_MS);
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
