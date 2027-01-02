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
const MAX_UNLOCK_DELAY_MS = 500;

let audio: AudioContext | null = null;
let chimes = 0;
let pendingWakes = 0;
let previewVersion = 0;
let unlocked = false;

type AudioContextConstructor = new () => AudioContext;

function audioContextConstructor(): AudioContextConstructor | null {
  if (typeof window === "undefined") return null;
  const scope = window as unknown as {
    AudioContext?: AudioContextConstructor;
    webkitAudioContext?: AudioContextConstructor;
  };
  return scope.AudioContext ?? scope.webkitAudioContext ?? null;
}

// Turning the switch back on replaces a preview still waiting for audio.
// Actual approvals each supply their own independent pending check.
function latestPreview(): () => boolean {
  const version = ++previewVersion;
  return () => version === previewVersion;
}

export async function playApprovalChime(
  stillWanted = latestPreview(),
): Promise<void> {
  const Context = audioContextConstructor();
  if (!Context) return;
  try {
    audio ??= new Context();
    const context = audio;
    // Suspended after each chime so an idle context does not keep the audio device awake.
    // WebKit also reports "interrupted" while a call or another app holds the audio.
    if (context.state !== "running") {
      // Autoplay can hold resume() until a later gesture. The audio clock is
      // frozen meanwhile, so scheduling now would replay every missed chime.
      const ownSuspend = unlocked && context.state === "suspended";
      const requestedAt = Date.now();
      const beforeWake = chimes;
      pendingWakes++;
      try {
        await context.resume();
      } finally {
        pendingWakes--;
      }
      // Once unlocked, waking the device after our own suspend can be slow
      // (especially on WebKit) even when autoplay is allowed.
      const late = !ownSuspend && Date.now() - requestedAt > MAX_UNLOCK_DELAY_MS;
      if (late || !stillWanted()) {
        // Another request may still be waking or have started playing.
        if (pendingWakes === 0 && beforeWake === chimes) await context.suspend();
        return;
      }
    }
    unlocked = true;
    const chime = ++chimes;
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
