// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Pending Images/Video load: only the saving phase is current; ready or null is not the end.

export const SAVING_CHAT_CONTEXT = "saving_chat_context";

/** Video only: a load that was stopped before this one still holds its memory. */
export const WAITING_FOR_PREVIOUS_LOAD = "waiting_for_previous_load";

/** onSaving fires per saving tick; stop() is idempotent and drops an in-flight read. */
export function watchSavingPhase(
  read: (signal: AbortSignal) => Promise<{ phase: unknown }>,
  onSaving: () => void,
  opts: { intervalMs?: number; firstDelayMs?: number } = {},
): { stop(): void } {
  const intervalMs = opts.intervalMs ?? 1000;
  let stopped = false;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let inFlight: AbortController | null = null;

  const tick = async () => {
    if (stopped) return;
    const controller = new AbortController();
    inFlight = controller;
    try {
      const progress = await read(controller.signal);
      if (!stopped && progress?.phase === SAVING_CHAT_CONTEXT) onSaving();
    } catch {
      // A failed read says nothing about the save; try again next tick.
    }
    if (inFlight === controller) inFlight = null;
    if (!stopped) timer = setTimeout(() => void tick(), intervalMs);
  };

  timer = setTimeout(() => void tick(), opts.firstDelayMs ?? intervalMs);
  return {
    stop() {
      if (stopped) return;
      stopped = true;
      if (timer) clearTimeout(timer);
      inFlight?.abort();
    },
  };
}

/** Whether a load-progress phase is a load still running (every nonterminal phase, the chat-context save included). */
export function isLoadInFlightPhase(phase: unknown): boolean {
  return (
    phase === "downloading" ||
    phase === "finalizing" ||
    phase === SAVING_CHAT_CONTEXT ||
    phase === WAITING_FOR_PREVIOUS_LOAD
  );
}
