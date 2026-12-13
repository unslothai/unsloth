// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// No heavy imports: the node test runner loads this file directly.

import { withHeldTurnAudio } from "./turn-audio.ts";
import { isVoiceClip } from "./voice-clip.ts";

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

interface VoiceClipComposer {
  addAttachment(file: File): Promise<void>;
  getState(): { attachments: readonly { id: string; name: string; file?: File }[] };
  attachment(at: { id: string }): { remove(): Promise<void> };
}

/** Drops a voice clip from the composer: `file`'s own attachment, or the newest one when not given. */
export function removeVoiceClip(composer: VoiceClipComposer, file?: File): Promise<void> {
  const voice = [...composer.getState().attachments]
    .reverse()
    .find((a) => (file ? a.file === file : isVoiceClip(a)));
  return voice ? composer.attachment({ id: voice.id }).remove().catch(() => {}) : Promise.resolve();
}

/** Attaches a turn's clip; if the turn went stale while attaching, takes it back out and returns false. */
export async function attachVoiceClip(
  composer: VoiceClipComposer,
  file: File,
  stillWanted: () => boolean,
  onError: (error: unknown) => void = () => {},
): Promise<boolean> {
  let added = true;
  try {
    await composer.addAttachment(file);
  } catch (error) {
    added = false;
    onError(error);
  }
  if (stillWanted()) return true;
  if (added) await removeVoiceClip(composer, file);
  return false;
}
