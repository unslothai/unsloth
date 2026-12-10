// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// No heavy imports: the node test runner loads this file directly.

import { withHeldTurnAudio } from "./turn-audio.ts";

export interface FirstSend {
  text: string;
  audio: string | null;
  turn: number;
  threadId: string | null;
}

/** Joins a fragment heard while the first message attaches; false once that send can't take it. */
export function foldIntoFirstSend(
  pending: FirstSend | null,
  said: string,
  audio: string | null,
  now: { turn: number; threadId: string | null; messages: number },
): boolean {
  if (!pending || now.messages > 0 || now.turn !== pending.turn || now.threadId !== pending.threadId) {
    return false;
  }
  if (said && said !== pending.text) pending.text = `${pending.text} ${said}`;
  pending.audio = withHeldTurnAudio(pending.audio, audio);
  return true;
}

// The first send births the thread and remounts the engine; a clear then drops words still in STT.
const BIRTH_SEND_MS = 10_000;
let birthSendAt = Number.NEGATIVE_INFINITY;

export function noteBirthSend(now = Date.now()): void {
  birthSendAt = now;
}

export function birthKeepsTurn(now = Date.now()): boolean {
  return now - birthSendAt < BIRTH_SEND_MS;
}
