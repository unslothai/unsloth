// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { SpeechSynthesisAdapter } from "@assistant-ui/react";

// Each chat's runtime only knows its own playback, which goes on after the user leaves that chat.
let active: SpeechSynthesisAdapter.Utterance | null = null;
let stopButtons = 0;
const listeners = new Set<() => void>();

function changed(): void {
  for (const listener of [...listeners]) listener();
}

export function stopActiveSpeech(): void {
  const utterance = active;
  active = null;
  utterance?.cancel();
  if (utterance) changed();
}

export function trackedSpeechAdapter(
  adapter: SpeechSynthesisAdapter,
): SpeechSynthesisAdapter {
  return {
    speak: (text) => {
      // Before the new one starts: system voices share a synthesizer, so cancelling later stops both.
      stopActiveSpeech();
      const utterance = adapter.speak(text);
      if (utterance.status.type === "ended") return utterance;
      active = utterance;
      utterance.subscribe(() => {
        if (utterance.status.type !== "ended" || active !== utterance) return;
        active = null;
        changed();
      });
      changed();
      return utterance;
    },
  };
}

export function registerStopReadingButton(): () => void {
  stopButtons += 1;
  changed();
  return () => {
    stopButtons -= 1;
    changed();
  };
}

export function subscribeActiveSpeech(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function speechNeedsStopButton(): boolean {
  return active !== null && stopButtons === 0;
}
