// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const BARGE_IN_RMS = 0.045;
// 3x needed a raised voice on speakers; the detector rejects bleed anyway.
const BARGE_OVER_BLEED = 2;
// A cough or dropped object decays inside ~300 ms and must not cut the reply.
const BARGE_IN_MS = 450;
// Inter-word dips up to this long keep a run going: one quiet frame used to zero it.
const BARGE_GAP_MS = 350;
// A run that is mostly quiet is echo spikes, not speech.
const BARGE_MIN_DUTY = 0.5;
// Frames this close to the bar may be speech: learning from them ran the bar away from the voice.
const BLEED_CEILING = 0.7;

export interface BargeGate {
  bleed: number;
  loudMs: number;
  spanMs: number;
  quietMs: number;
  holdMs: number;
  wasLoud: boolean;
}

export function createBargeGate(holdMs: number = BARGE_IN_MS): BargeGate {
  return { bleed: -1, loudMs: 0, spanMs: 0, quietMs: 0, holdMs, wasLoud: false };
}

export function resetBargeGate(gate: BargeGate): void {
  gate.loudMs = 0;
  gate.spanMs = 0;
  gate.quietMs = 0;
}

export function stepBargeGate(
  gate: BargeGate,
  rms: number,
  frameMs: number,
): boolean {
  const threshold = Math.max(BARGE_IN_RMS, gate.bleed * BARGE_OVER_BLEED);
  gate.wasLoud = rms >= threshold;
  if (gate.wasLoud) {
    gate.loudMs += frameMs;
    gate.spanMs += frameMs;
    gate.quietMs = 0;
    return gate.loudMs >= gate.holdMs;
  }
  if (gate.loudMs > 0) {
    gate.spanMs += frameMs;
    gate.quietMs += frameMs;
    if (gate.quietMs > BARGE_GAP_MS || gate.loudMs < gate.spanMs * BARGE_MIN_DUTY) {
      resetBargeGate(gate);
    }
  }
  // Under the fixed bar a level is always learnable: a loud leak must still lift the bar.
  if (rms >= Math.max(BARGE_IN_RMS, threshold * BLEED_CEILING)) return false;
  if (gate.bleed < 0) gate.bleed = rms;
  else gate.bleed += (rms - gate.bleed) * (rms < gate.bleed ? 0.3 : 0.05);
  return false;
}

/** Backs over short pauses to the lead-in words; the gate needs an unbroken loud run. */
export function bargeOnset(
  loud: readonly boolean[],
  maxGap: number,
  min: number,
): number {
  const floor = Math.max(0, loud.length - min);
  const last = loud.lastIndexOf(true);
  if (last < 0) return floor;
  let first = last;
  let gap = 0;
  for (let i = last - 1; i >= 0; i--) {
    if (loud[i]) {
      first = i;
      gap = 0;
    } else if (++gap > maxGap) break;
  }
  return Math.max(0, Math.min(first - 1, floor));
}
