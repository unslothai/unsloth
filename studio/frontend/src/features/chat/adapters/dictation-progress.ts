// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type DictationPhase =
  | "recording"
  | "paused"
  | "transcribing"
  | "failed"
  | "ended";

export interface DictationProgressState {
  phase: DictationPhase;
  startedAt: number | null;
  stoppedAt: number | null;
}

export interface DictationProgress {
  get: () => DictationProgressState;
  subscribe: (listener: () => void) => () => void;
  start: () => void;
  resume: () => void;
  setPhase: (phase: Exclude<DictationPhase, "recording">) => void;
}

const recording = new Set<DictationProgress>();

export function dictationRecording(): boolean {
  return recording.size > 0;
}

export function createDictationProgress(
  now: () => number = Date.now,
): DictationProgress {
  let state: DictationProgressState = {
    phase: "recording",
    startedAt: null,
    stoppedAt: null,
  };
  const listeners = new Set<() => void>();
  const update = (next: Partial<DictationProgressState>) => {
    state = { ...state, ...next };
    for (const listener of [...listeners]) listener();
  };
  const progress: DictationProgress = {
    get: () => state,
    subscribe: (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    start: () => {
      if (state.phase !== "recording") return;
      const { startedAt, stoppedAt } = state;
      const recorded =
        startedAt !== null && stoppedAt !== null ? stoppedAt - startedAt : 0;
      update({ startedAt: now() - recorded, stoppedAt: null });
    },
    resume: () => {
      if (state.phase !== "paused") return;
      recording.add(progress);
      update({ phase: "recording" });
    },
    setPhase: (phase) => {
      if (state.phase === "ended" || state.phase === phase) return;
      recording.delete(progress);
      update({ phase, stoppedAt: state.stoppedAt ?? now() });
    },
  };
  recording.add(progress);
  return progress;
}
