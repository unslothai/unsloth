// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The approval and reply chimes, made with Web Audio so no sound file ships. No strings: the chat
// index exports them for the Settings previews without pulling approval-alert.ts's into startup.

type Notes = readonly (readonly [frequency: number, offset: number])[];

// Two soft sine notes, each fading out within a third of a second: A5 then E6 rises like a
// question, and a finished reply falls back from E6 to A5.
const APPROVAL_NOTES: Notes = [
  [880, 0],
  [1318.51, 0.12],
];
const REPLY_NOTES: Notes = [
  [1318.51, 0],
  [880, 0.12],
];
const CHIME_PEAK_GAIN = 0.12;
const CHIME_NOTE_SECONDS = 0.35;
const MAX_UNLOCK_DELAY_MS = 500;

let audio: AudioContext | null = null;
let chimes = 0;
let pendingWakes = 0;
const previewVersion = { approval: 0, reply: 0 };
let unlocked = false;
let playing: { notes: Notes; firstEnded: Promise<void> } | null = null;

type AudioContextConstructor = new () => AudioContext;

function audioContextConstructor(): AudioContextConstructor | null {
  if (typeof window === "undefined") return null;
  const scope = window as unknown as {
    AudioContext?: AudioContextConstructor;
    webkitAudioContext?: AudioContextConstructor;
  };
  return scope.AudioContext ?? scope.webkitAudioContext ?? null;
}

// Turning a switch back on replaces only its own pending preview.
// Actual alerts each supply their own independent pending check.
function latestPreview(kind: keyof typeof previewVersion): () => boolean {
  const version = ++previewVersion[kind];
  return () => version === previewVersion[kind];
}

/** Play the approval chime. Also the preview when its switch turns on. */
export function playApprovalChime(
  stillWanted = latestPreview("approval"),
): Promise<void> {
  return playChime(APPROVAL_NOTES, stillWanted);
}

/** Play the finished reply's chime. Also the preview when its switch turns on. */
export function playReplyChime(
  stillWanted = latestPreview("reply"),
): Promise<void> {
  return playChime(REPLY_NOTES, stillWanted);
}

async function playChime(notes: Notes, stillWanted: () => boolean): Promise<void> {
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
    // Opposite patterns starting together sound like two identical chords.
    // Wait on the audio clock so a new run or a newer preview can still cancel
    // the second pattern before any of its notes are scheduled.
    while (playing && playing.notes !== notes) {
      await playing.firstEnded;
      if (!stillWanted()) return;
    }
    const chime = ++chimes;
    const start = context.currentTime + 0.01;
    let last: OscillatorNode | null = null;
    for (const [frequency, offset] of notes) {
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
      if (!last) {
        const firstEnded = new Promise<void>((resolve) => {
          oscillator.onended = () => {
            if (chime === chimes) playing = null;
            resolve();
          };
        });
        playing = { notes, firstEnded };
      }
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
