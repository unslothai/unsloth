// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The approval chime, made with Web Audio so no sound file ships. No strings: the chat index
// exports it for the Settings preview without pulling approval-alert.ts's strings into startup.

// Two soft sine notes, A5 then E6, each fading out within a third of a second.
const CHIME_NOTES: readonly (readonly [frequency: number, offset: number])[] = [
  [880, 0],
  [1318.51, 0.12],
];
const CHIME_PEAK_GAIN = 0.12;
const CHIME_NOTE_SECONDS = 0.35;

let audio: AudioContext | null = null;
let chimes = 0;

type AudioContextConstructor = new () => AudioContext;

function audioContextConstructor(): AudioContextConstructor | null {
  if (typeof window === "undefined") return null;
  const scope = window as unknown as {
    AudioContext?: AudioContextConstructor;
    webkitAudioContext?: AudioContextConstructor;
  };
  return scope.AudioContext ?? scope.webkitAudioContext ?? null;
}

/** Play the approval chime. Also the preview when its switch turns on. */
export function playApprovalChime(): void {
  const Context = audioContextConstructor();
  if (!Context) return;
  try {
    audio ??= new Context();
    const context = audio;
    const chime = ++chimes;
    // Suspended after each chime so an idle context does not keep the audio device awake.
    if (context.state === "suspended") {
      void context.resume().catch(() => undefined);
    }
    const start = context.currentTime + 0.01;
    let last: OscillatorNode | null = null;
    for (const [frequency, offset] of CHIME_NOTES) {
      const at = start + offset;
      const oscillator = context.createOscillator();
      const gain = context.createGain();
      oscillator.type = "sine";
      oscillator.frequency.value = frequency;
      gain.gain.setValueAtTime(0.0001, at);
      gain.gain.exponentialRampToValueAtTime(CHIME_PEAK_GAIN, at + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, at + CHIME_NOTE_SECONDS);
      oscillator.connect(gain);
      gain.connect(context.destination);
      oscillator.start(at);
      oscillator.stop(at + CHIME_NOTE_SECONDS + 0.05);
      last = oscillator;
    }
    if (last) {
      last.onended = () => {
        // A newer chime still playing keeps the context running.
        if (chime === chimes) void context.suspend().catch(() => undefined);
      };
    }
  } catch {
    // Sound is a courtesy; a webview without Web Audio stays silent.
  }
}
