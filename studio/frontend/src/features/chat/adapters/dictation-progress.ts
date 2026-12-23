// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { DictationAdapter } from "@assistant-ui/react";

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
const recordingStarts = new Set<() => void>();

function beginRecording(progress: DictationProgress): void {
  recording.add(progress);
  for (const listener of [...recordingStarts]) listener();
}

export function dictationRecording(): boolean {
  return recording.size > 0;
}

const subscribeTo =
  <T>(listeners: Set<T>) =>
  (listener: T) => {
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  };

// Starts and resumes are observable even when text generation has finished.
export const subscribeDictationStart = subscribeTo(recordingStarts);

export function createDictationEvents() {
  type OnResult = (result: DictationAdapter.Result) => void;
  const speechStart = new Set<() => void>();
  const speech = new Set<OnResult>();
  const speechEnd = new Set<OnResult>();
  const end = new Set<() => void>();
  return {
    ended: new Promise<void>((resolve) => end.add(resolve)),
    speechStarted: () => {
      for (const callback of speechStart) callback();
    },
    spoke: (transcript: string) => {
      for (const callback of speech) callback({ transcript, isFinal: true });
    },
    finish: (transcript: string) => {
      for (const callback of speechEnd) callback({ transcript });
      for (const callback of end) callback();
    },
    subscriptions: {
      onSpeechStart: subscribeTo(speechStart),
      onSpeech: subscribeTo(speech),
      onSpeechEnd: subscribeTo(speechEnd),
      onEnd: subscribeTo(end),
    },
  };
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
    subscribe: subscribeTo(listeners),
    start: () => {
      if (state.phase !== "recording") return;
      const { startedAt, stoppedAt } = state;
      const recorded =
        startedAt !== null && stoppedAt !== null ? stoppedAt - startedAt : 0;
      update({ startedAt: now() - recorded, stoppedAt: null });
    },
    resume: () => {
      if (state.phase !== "paused") return;
      beginRecording(progress);
      update({ phase: "recording" });
    },
    setPhase: (phase) => {
      if (state.phase === "ended" || state.phase === phase) return;
      recording.delete(progress);
      update({ phase, stoppedAt: state.stoppedAt ?? now() });
    },
  };
  beginRecording(progress);
  return progress;
}
